"""Fixed-owner priority search followed by guarded Track 4 regional exchanges."""
from copy import copy
from .capture import certify, require

STRESS = dict(nominal={}, qb_uncorrected=dict(qb=0), qb_low=dict(qb=6),
              link_low=dict(net=.8), link_high=dict(net=1.2),
              dispatch_heavy=dict(split=.6), return_heavy=dict(split=.2),
              short_fast=dict(factor=.8,gate=.8), short_slow=dict(factor=1.2,gate=1.2))


def regional(a,lanes,kind):
    out = [list(row) for row in lanes]
    op = a.ids
    prep = {i for i,name in enumerate(a.names) if name=="indexer_decode_prepare_weights"}
    for lane,row in enumerate(out):
        for j in range(len(row)-1):
            u,v = row[j:j+2]
            x,y = op[u],op[v]
            if u in a.q.comm or v in a.q.comm:
                continue
            if kind=="k16":
                swap = (lane>=32 and a.names[x]=="k16_proj_fp32_nz" and x>y
                        and len(a.q.lanes[v])==1 and v not in a.q.edges[u])
            elif kind=="prep":
                swap = (x in prep and y==x+7) or (y in prep and x==y+7)
            elif kind=="solo":
                swap = x in a.qb and y==x-2 and x-5 in prep and any(op[t]==x-5 for t in row[j-5:j])
            elif kind=="idx":
                swap = x-8 in prep and y==x-5 and any(op[t]==x-8 for t in row[j-5:j])
            else:
                swap = x in a.qb and y==x-2 and x-5 in prep
            if swap:
                row[j],row[j+1] = v,u
    return out


def distance(lanes,base):
    return sum(x!=y for a,b in zip(lanes,base,strict=True) for x,y in zip(a,b,strict=True))


def descent(a, lanes, allow_qb):
    """Try insertions on the single prep owner within each native C8 cut."""
    from dataclasses import replace
    from mk_sim.track4.regions import extract
    from mk_sim.v6 import engine
    plan = replace(a.stock,lanes=tuple(map(tuple,lanes)))
    services = [a.service(qb=x) for x in (4.5,0)]
    attempted = accepted = 0
    for i,name in enumerate(a.names):
        if name!="indexer_decode_prepare_weights":
            continue
        u, = a.q.by_op[i]
        lane, = a.q.lanes[u]
        r = extract(a.graph,plan,a.base,i-4,i+16)
        local = r.graph.given_plan
        seq = local.lanes[lane]
        offsets = [a.ids[r.global_nodes[v]]-i for v in seq]
        if 0 not in offsets or 7 not in offsets:
            continue
        args = [[x[v] for v in r.global_nodes] for x in (*services,a.dispatch,a.notify)]
        def score(candidate):
            s = engine.compile_schedule(r.graph,candidate)
            return [max(engine._timeline(s,x,args[2],args[3],a.params.wake_us,a.wake)[1])
                    for x in args[:2]]
        winner = local
        base = best = score(local)
        for j,d in enumerate(offsets):
            if d not in (0,3,7,8):
                continue
            for k,e in enumerate(offsets):
                if j==k or e not in (0,1,3,5,7,8):
                    continue
                if not allow_qb and 5 in offsets[min(j,k):max(j,k)+1]:
                    continue
                row = list(seq)
                row.insert(k,row.pop(j))
                rows = list(local.lanes)
                rows[lane] = tuple(row)
                candidate = replace(local,lanes=tuple(rows))
                attempted += 1
                try:
                    cost = score(candidate)
                except ValueError:
                    continue
                if cost[0]<best[0]-.01 and cost[1]<=base[1]+.01:
                    winner,best = candidate,cost
        if winner!=local:
            accepted += 1
            plan = r.project(plan,winner)
    return list(map(list,plan.lanes)),dict(attempted=attempted,accepted=accepted)



def search(p,a,stock):
    q = a.q
    # Same constraints as enforce_wave7_priority, installed once for all seeds.
    required = []
    p.wave7_lane_priority(q,q.stock,constraints=required)
    fixed = copy(q)
    fixed.can_migrate = False
    g = fixed.wait_graph = copy(q.wait_graph)
    g.edges = [row.copy() for row in g.edges]
    for u,v in required:
        g.edges[g.group_of[u]].add(g.group_of[v])
    g.pending,_ = p.wait_order(g.edges)
    costs = [max(l,r)+d+n for l,r,d,n in zip(a.service(),a.service(1),a.dispatch,a.notify)][:len(q.edges)]
    bottom,target,dist = p.priority_scores(q,costs)
    policies = dict(critical=[-b for b in bottom],
                    b8=[(t,-d,-b) for b,t,d in zip(bottom,target,dist)],
                    hybrid=[-b-.65*d for b,d in zip(bottom,dist)])
    trials = []
    seen = {}
    pool = []

    def consider(label,lanes,parent=None):
        key = tuple(map(tuple,lanes))
        if key in seen:
            trials.append(dict(label=label,same_as=seen[key]))
            return None
        seen[key] = label
        row = dict(label=label,changed=distance(lanes,q.stock))
        trials.append(row)
        try:
            p.wave7_lane_priority(q,lanes)
            sched = a.compile(lanes)
            value = a.replay(sched)
            row.update(us=value)
            if parent:
                row.update(parent=parent[1],gain_us=parent[0]-value,
                           edits=distance(lanes,parent[2]))
            entry = value,label,lanes
            pool.append(entry)
            return entry
        except ValueError as exc:
            row["reject"] = str(exc)
            return None

    for policy,scores in policies.items():
        consider(policy,p.schedule(fixed,costs,scores))
    start = min(pool)

    for allow_qb in (False,True):
        region,stats = descent(a,start[2],allow_qb)
        entry = consider("C8_solo" if allow_qb else "C8_guard",region,start)
        trials[-1].update(stats)

    for kind in ("prep","idx","k16","solo","wide"):
        entry = consider(kind,regional(a,start[2],kind),start)

    # Second variant even if two global priorities converge to the same order.
    if len(pool)<2:
        for kind in ("prep","k16","solo"):
            mod = regional(a,start[2],kind)
            if mod != start[2]:
                for l,(old,new) in enumerate(zip(start[2],mod)):
                    if old!=new:
                        partial = start[2].copy()
                        partial[l] = new
                        if consider("partial_"+kind,partial,start):
                            break
    base = {k:a.replay(stock,**kw) for k,kw in STRESS.items()}
    candidates = []
    for value,label,lanes in sorted(pool):
        if label=="wide":
            continue  # diagnostic only: do not propagate BONLY8 across all lanes
        try:
            raw,proof = certify(p,q,lanes)
        except ValueError as exc:
            trials.append(dict(label=label,reject=str(exc)))
            continue
        sched = a.compile(lanes)
        gains = {k:base[k]-a.replay(sched,**kw) for k,kw in STRESS.items()}
        proof.update(label=label,changed_positions=distance(lanes,q.stock),stress_gain_us=gains,
                     worst_gain_us=min(gains.values()),proxy_us=value)
        if min(gains.values())>0:
            candidates.append((raw,proof,lanes))
        if len(candidates)>=4:
            break
    require(len(candidates)>=2,"fewer than two distinct robust and valid plans")
    safe = [x for x in candidates if x[1]["label"] not in ("solo","partial_solo","C8_solo")]
    require(safe,"no guarded plan")
    full = next(x for x in candidates if any(y is not x for y in safe))
    conservative = max((x for x in safe if x is not full),
                       key=lambda x:(x[1]["worst_gain_us"],-x[1]["changed_positions"]))
    return dict(full=full,conservative=conservative), trials, start


