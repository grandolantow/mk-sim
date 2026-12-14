"""Exact reference descent and structure-driven critical branch search."""
from collections import Counter, defaultdict
from dataclasses import replace
from time import perf_counter
from mk_sim.v6 import engine
from mk_sim.v6.evidence import digest
from .critical import analyze
from .moves import AdjacentExchange, change
from .regions import extract

HASHES = {
    "small":"4b1f36fd1283c42baec61f981bd21bdfad0f6227d6993bd5ac242df50bf4d2f1",
    "c8":"163f62894c3315700d7086d1893354243ae151b0a133daccf6b6b9ebe0670c27",
    "best":"8dc4f00b1bdd98734bdd733a1d5116b74f555f422616a60feb0aabea164ca545",
}


def differences(old, new):
    return [dict(lane=l, position=i, before=u, after=v)
            for l,(a,b) in enumerate(zip(old.lanes,new.lanes,strict=True))
            for i,(u,v) in enumerate(zip(a,b,strict=True)) if u!=v]


def descent(region, params, owner, allowed, *, sweeps=3, deadline=None):
    h = region.graph
    lanes = list(h.given_plan.lanes)
    best = initial = region.score(h.given_plan,params)
    count = rejected = accepted = 0
    for it in range(sweeps):
        old = best
        for lane in [owner]+[k for k in range(h.given_plan.cube) if k != owner]:
            z = chosen = lanes[lane]
            for k in range(len(z)-1):
                if not allowed(it,lane,k,z):
                    continue
                if deadline and perf_counter() >= deadline:
                    raise TimeoutError("regional search budget exhausted")
                lanes[lane] = z[:k]+(z[k+1],z[k])+z[k+2:]
                count += 1
                try:
                    y = region.score(replace(h.given_plan,lanes=tuple(lanes)),params)
                except ValueError:
                    rejected += 1
                    continue
                if y < best-.001:
                    best,chosen = y,lanes[lane]
            lanes[lane] = chosen
            accepted += int(chosen!=z)
        if best >= old-.001:
            break
    return replace(h.given_plan,lanes=tuple(lanes)), dict(
        trials=count, rejected=rejected, accepted=accepted, sweeps=it+1,
        baseline_us=initial, optimized_us=best, delta_us=best-initial)


def reference(ctx, deadline=None):
    g = ctx.graph
    q = g.given_plan
    initial = small = c8 = q
    owners = q.owners(len(g.tile_op))
    regions = []
    for i,op in enumerate(g.ops):
        if op.name != "indexer_decode_prepare_weights":
            continue
        u = g.tile_op.index(i)
        j, = owners[u]
        pos = q.lanes[j].index(u)
        if g.tile_op[q.lanes[j][pos+1]] != i+7:
            raise ValueError("index projection pattern changed")
        move = AdjacentExchange(j,pos)
        initial,small = move.apply(initial),move.apply(small)
        seq = small.lanes[j]
        if tuple(g.tile_op[v]-i for v in seq[pos+2:pos+4]) == (5,3):
            small = AdjacentExchange(j,pos+2).apply(small)
        region = extract(g,q,ctx.costs,i-4,i+16)
        offsets = [g.tile_op[t]-i for t in region.global_nodes]

        def allowed(it,l,k,z):
            if not 1 <= k < len(z)-2:
                return False
            a,b = offsets[z[k]],offsets[z[k+1]]
            return not ((it==0 and l==j and a!=0) or (a in (1,8,9) and l!=j) or (a,b)==(5,6))

        local,stats = descent(region,ctx.params,j,allowed,deadline=deadline)
        c8 = region.project(c8,local)
        regions.append(dict(site=i, owner=j, cuts=[i-4,i+16], **stats))
    return dict(initial=initial,small=small,c8=c8), regions


def critical_exchanges(g, plan, crit, comm=()):
    """Lift a critical adjacent inversion to sibling lanes of both ops."""
    path = set(crit.path)
    families = defaultdict(list)
    for l,row in enumerate(plan.lanes):
        for i,(u,v) in enumerate(zip(row,row[1:])):
            a,b = g.tile_op[u],g.tile_op[v]
            if a == b or u in comm or v in comm or g.ops[a].communication or g.ops[b].communication:
                continue
            if v in g.successors[u]:
                continue
            families[a,b].append((l,i,u,v))
    scored = []
    for pair,moves in families.items():
        if any(u in path and v in path for _,_,u,v in moves):
            slack = min(crit.slack[v] for _,_,u,v in moves)
            scored.append((slack,pair,moves))
    return sorted(scored)


def cross_region(ctx, plan):
    g = ctx.graph
    schedule = engine.compile_schedule(g,plan)
    base = ctx.run(plan,schedule=schedule)
    crit = analyze(g,plan,ctx.params,ctx.costs,schedule=schedule,result=base)
    trials = []
    best = base.rank_ms[0]
    out = plan
    for slack,(a,b),moves in critical_exchanges(g,plan,crit,ctx.planner_problem.comm):
        if not (g.ops[a].tiling[1]=="MIX" and g.ops[b].tiling[1]=="AIV" and a>b):
            continue
        candidate = out
        for l,i,u,v in moves:
            if candidate.lanes[l][i:i+2] != (u,v):
                break
            candidate = AdjacentExchange(l,i).apply(candidate)
        else:
            try:
                value = ctx.run(candidate).rank_ms[0]
            except ValueError:
                continue
            trials.append(dict(ops=[a,b],slack_us=slack,
                               exchanges=[[l,g.tile_local[u],g.tile_local[v]] for l,i,u,v in moves],
                               delta_us=(value-best)*1000))
            if value < best-1e-6:
                out,best = candidate,value
    return out,trials


def generic_search(graph, params, costs, *, plan=None, comm=(), seed=42, budget_s=180):
    """Find fork bottlenecks bounded by full-width MIX cuts, or scan a small DAG."""
    from random import Random
    rng = Random(seed)
    deadline = perf_counter()+budget_s
    original = plan or graph.given_plan
    schedule = engine.compile_schedule(graph,original)
    result = engine.simulate(graph,original,params,costs=costs,schedule=schedule)
    crit = analyze(graph,original,params,costs,schedule=schedule,result=result)
    cuts = [i for i,o in enumerate(graph.ops) if o.tiling==(original.cube,"MIX")]
    branches = []
    for u in crit.path:
        if not schedule.owners[u] or u in comm:
            continue
        i = graph.tile_op[u]
        if graph.ops[i].tiling != (1,"AIC"):
            continue
        left = max((x for x in cuts if x<i),default=None)
        right = min((x for x in cuts if x>i),default=None)
        if left is not None and right is not None:
            branches.append((crit.slack[u],left,right,u))
    candidate = original
    records = []
    for _,left,right,u in sorted(branches):
        if perf_counter() >= deadline:
            break
        region = extract(graph,candidate,costs,left,right)
        owner, = schedule.owners[u]
        h = region.graph
        anchor = region.global_nodes.index(u)

        def eligible(it,l,k,row):
            a,b = row[k:k+2]
            if any(region.global_nodes[t] in comm or h.ops[h.tile_op[t]].communication for t in (a,b)):
                return False
            if it==0 and l==owner:
                return a==anchor
            x,y = (h.ops[h.tile_op[t]] for t in (a,b))
            if x.tiling[1] == "MIX" and h.tile_op[a]==0 or h.tile_op[b]==len(h.ops)-1:
                return False
            # Keep independent narrow projections and the first wide issue
            # fixed off the bottleneck lane. Reject direct dependencies early.
            if l!=owner and (x.tiling[0]<original.cube and x.tiling[1]=="AIC" or k==1):
                return False
            return b not in h.successors[a]

        try:
            local,stats = descent(region,params,owner,eligible,deadline=deadline)
        except TimeoutError:
            break
        candidate = region.project(candidate,local)
        records.append(dict(node=u,cuts=[left,right],**stats))
    if not branches:
        # Arbitrary graphs need no model-specific symbols or MIX delimiters.
        # Scan adjacent candidates at a critical frontier. A full compile
        # rejects alternate paths, including dependencies via virtual joins.
        best = result.rank_ms[0]
        for _ in range(3):
            ranked = [(min(crit.slack[u],crit.slack[v]),rng.random(),l,k)
                      for l,row in enumerate(candidate.lanes) for k,(u,v) in enumerate(zip(row,row[1:]))
                      if u not in comm and v not in comm and v not in graph.successors[u]
                      and not any(graph.ops[graph.tile_op[t]].communication for t in (u,v))]
            count = 0
            old = best
            winner = candidate
            for _,_,l,k in sorted(ranked):
                if perf_counter() >= deadline:
                    break
                trial = AdjacentExchange(l,k).apply(candidate)
                count += 1
                try:
                    value = engine.simulate(graph,trial,params,costs=costs).rank_ms[0]
                except ValueError:
                    continue
                if value < best-1e-6:
                    winner,best = trial,value
            records.append(dict(trials=count,delta_us=(best-old)*1000))
            if winner is candidate:
                break
            candidate = winner
    return candidate,records


def discover(ctx, budget_s=240, seed=42, mode="both"):
    start = perf_counter()
    deadline = start+budget_s
    g = ctx.graph
    plans = {}
    coverage = dict(seed=seed,budget_s=budget_s,mode=mode)
    if mode in ("both","reference"):
        plans,regions = reference(ctx,deadline)
        plans["best"],cross = cross_region(ctx,plans["c8"])
        coverage.update(reference_regions=regions,regional_trials=sum(x["trials"] for x in regions),
                        cross_region=cross)
        if coverage["regional_trials"] != 5415 or len(regions)!=19:
            raise ValueError("reference trial count mismatch")
        for key,expected in HASHES.items():
            if digest(ctx.render(plans[key])) != expected:
                raise ValueError(f"reference hash mismatch {key}")
    if mode in ("both","generic"):
        auto,regions = generic_search(g,ctx.params,ctx.costs,comm=ctx.planner_problem.comm,
                                      seed=seed,budget_s=max(0,deadline-perf_counter()))
        plans["generic"],cross = cross_region(ctx,auto)
        coverage.update(generic_regions=regions,generic_cross_region=cross,
                        generic_before_cross_sha256=digest(ctx.render(auto)),
                        budget_exhausted=perf_counter()>=deadline)
    coverage["elapsed_s"] = perf_counter()-start
    return plans,coverage
