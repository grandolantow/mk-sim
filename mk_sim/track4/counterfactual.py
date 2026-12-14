"""Non-deployable sensitivities. No access to the plan exporter."""
from array import array
from collections import defaultdict
from dataclasses import replace
from mk_sim.v6 import engine
from mk_sim.v6.ir import CSR


def evaluate(ctx, g, costs, base, schedule=None):
    result = engine.simulate(g,g.given_plan,ctx.params,costs=costs,schedule=schedule)
    return dict(ms=result.rank_ms[0], delta_us=(result.rank_ms[0]-base.rank_ms[0])*1000,
                read_bytes=result.read_bytes,write_bytes=result.write_bytes,
                read_delta_bytes=result.read_bytes-base.read_bytes,write_delta_bytes=result.write_bytes-base.write_bytes)


def rewrite(g, lanes, mapping, *, added=(), memory=None, ops=None):
    """Quotient equal workers or delete inactive ones. Keep stable external node IDs."""
    ids, local = list(g.tile_op),list(g.tile_local)
    for u in mapping:
        ids[u] = local[u] = -1
    for oid,t in added:
        ids.append(oid)
        local.append(t)
    rows = [set() for _ in ids]
    wakes = set()
    for u in range(len(g.tile_op)):
        a = mapping.get(u,u)
        if a is None:
            continue
        for v in g.successors[u]:
            b = mapping.get(v,v)
            if b is None or b==a:
                continue
            rows[a].add(b)
            if (u,v) in g.counter_wakes:
                wakes.add((a,b))
    plan = replace(g.given_plan,lanes=tuple(map(tuple,lanes)),source_sha256=None)
    return replace(g,ops=tuple(ops or g.ops), tile_op=tuple(ids),tile_local=tuple(local),
                   successors=CSR.from_rows(rows),counter_wakes=frozenset(wakes),
                   memory_accesses=memory if memory is not None else g.memory_accesses,
                   given_plan=plan,stock_plan=plan,after_counters=None)


def fusion(ctx, factor):
    g = ctx.graph
    pairs = {i:i-1 for i,op in enumerate(g.ops) if i and op.name=="glm53_10t_kda_fbgb_panelnz_w8"
             and g.ops[i-1].name==op.name}
    mapping = {}
    memory = dict(g.memory_accesses)
    lanes = []
    for row in g.given_plan.lanes:
        queue = []
        for u in row:
            if g.tile_op[u] in pairs:
                a = queue[-1]
                if g.tile_op[a]!=pairs[g.tile_op[u]]:
                    raise ValueError("FB/GB workers not adjacent")
                mapping[u]=a
                memory[a] = tuple(memory[a])+tuple(memory.pop(u))
            else:
                queue.append(u)
        lanes.append(queue)
    costs = list(ctx.costs)
    for b,a in pairs.items():
        x,y = costs[a],costs[b]
        costs[a] = replace(x,compute_us=x.compute_us*factor,miss_bytes=x.miss_bytes+y.miss_bytes,
                           logical_bytes=x.logical_bytes+y.logical_bytes,write_bytes=x.write_bytes+y.write_bytes)
    return rewrite(g,lanes,mapping,memory=memory),costs,len(pairs)


def topk(ctx):
    g = ctx.graph
    removed = {u:None for u,i in enumerate(g.tile_op) if 0<=i<len(g.ops) and
               g.ops[i].name.endswith("li_m8_local_topk") and g.tile_local[u]>=64}
    if any(engine.worker_cost(ctx.costs,g,u).write_bytes or
           not engine.worker_cost(ctx.costs,g,u).source.endswith("skip_reuse") for u in removed):
        raise ValueError("active second wave")
    lanes = [[u for u in row if u not in removed] for row in g.given_plan.lanes]
    ops = [replace(o,tiling=(64,"AIV")) if o.name.endswith("li_m8_local_topk") else o for o in g.ops]
    return rewrite(g,lanes,removed,ops=ops),len(removed)


def retile(ctx,n):
    g = ctx.graph
    oid, = [i for i,o in enumerate(g.ops) if o.name=="k17_bf16_nz"]
    op = g.ops[oid]
    original = sorted((u for u,i in enumerate(g.tile_op) if i==oid),key=g.tile_local.__getitem__)
    old = len(original)
    cols = op.output_shapes[-1][-1]
    if cols%16 or not 0<n<=cols//16:
        raise ValueError("invalid N tiling")
    blocks,extra = divmod(cols//16,n)
    widths = [16*(blocks+(i<extra)) for i in range(n)]
    nodes = original[:n]+list(range(len(g.tile_op),len(g.tile_op)+max(0,n-old)))
    memory = dict(g.memory_accesses)
    template, = memory[original[0]]
    cost = ctx.costs[oid]
    offset = 0
    workers = []
    for u,width in zip(nodes,widths):
        share = width*old/cols
        size = int(round(template.nbytes*share))
        memory[u] = (replace(template,offset=offset,nbytes=size),)
        offset += size
        workers.append(replace(cost,compute_us=cost.compute_us*share,miss_bytes=size,logical_bytes=size,
                               write_bytes=cost.write_bytes*share))
    for u in original[n:]:
        memory.pop(u,None)
    if offset != template.nbytes*old:
        raise ValueError("K17 read conservation")
    costs = list(ctx.costs)
    costs[oid]=replace(cost,workers=tuple(workers))
    ops = list(g.ops)
    ops[oid]=replace(op,tiling=(n,"AIC"))
    lanes = [[u for u in row if g.tile_op[u]!=oid] for row in g.given_plan.lanes]
    start = next(l for l,row in enumerate(g.given_plan.lanes) if original[0] in row)
    for i,u in enumerate(nodes):
        lanes[(start+i)%g.given_plan.cube].append(u)
    h = rewrite(g,lanes,{u:None for u in original[n:]},added=[(oid,t) for t in range(old,n)],
                memory=memory,ops=ops)
    if n>old:
        rows = [set(h.successors[u]) for u in range(len(h.tile_op))]
        wakes = set(h.counter_wakes)
        first = original[0]
        for u,row in enumerate(rows):
            if first in row:
                row.update(nodes[old:])
                if (u,first) in wakes:
                    wakes.update((u,v) for v in nodes[old:])
        for u in nodes[old:]:
            rows[u].update(rows[first])
        h = replace(h,successors=CSR.from_rows(rows),counter_wakes=frozenset(wakes))
    return h,costs,widths


def wake(ctx,schedule,base,token=None,side="producer"):
    g = ctx.graph
    weights = array("B",schedule.edge_wake)
    edges = schedule.successors
    selected = {u for u,i in enumerate(g.tile_op) if 0<=i<len(g.ops) and
                (not token or token in g.ops[i].name)}
    joins = {j for u in selected for j in g.successors[u]}
    count = 0
    for u in range(len(edges)):
        for i in range(edges.offsets[u],edges.offsets[u+1]):
            if weights[i]>8 and (not token or (u in joins if side=="producer" else edges.edges[i] in selected)):
                weights[i]=8
                count+=1
    # L1 consumes edge_wake. L0 is deliberately not used for this sensitivity.
    return dict(edges_changed=count,**evaluate(ctx,g,ctx.costs,base,replace(schedule,edge_wake=weights)))


def partition_counters(g, schedule):
    """Split large joins by destination lane group via zero-cost virtual relays."""
    groups = defaultdict(list)
    for j,waiters in enumerate(schedule.wake_releases):
        if any(w>8 for _,w in waiters):
            for v in g.successors[j]:
                if (j,v) in g.counter_wakes and schedule.owners[v]:
                    groups[j,min(schedule.owners[v])//8].append(v)
    rows = [set(g.successors[u]) for u in range(len(g.tile_op))]
    wakes = set(g.counter_wakes)
    for (j,_),consumers in groups.items():
        relay = len(rows)
        rows[j].difference_update(consumers)
        rows[j].add(relay)
        rows.extend([{relay+1},set(consumers)])
        for v in consumers:
            wakes.remove((j,v))
            wakes.add((relay+1,v))
    extra = (-1,)*(len(rows)-len(g.tile_op))
    return replace(g,successors=CSR.from_rows(rows),tile_op=g.tile_op+extra,tile_local=g.tile_local+extra,
                   counter_wakes=frozenset(wakes),after_counters=None),len(groups)


def migrate(ctx, kind, lane_offset=0):
    g = ctx.graph
    lanes = [list(row) for row in g.given_plan.lanes]
    by_op = defaultdict(list)
    for u,i in enumerate(g.tile_op):
        by_op[i].append(u)
    for i,o in enumerate(g.ops):
        if kind=="prep" and o.name=="indexer_decode_prepare_weights":
            u, = by_op[i]
            src = next(l for l in range(32) if u in lanes[l])
            dst = (src+lane_offset)%32
            lanes[src].remove(u)
            j = next(k for k,v in enumerate(lanes[dst]) if g.tile_op[v]==i+1)
            lanes[dst].insert(j+1,u)
        elif kind=="select" and o.name.endswith("li_m8_local_topk"):
            active = [u for u in by_op[i] if engine.worker_cost(ctx.costs,g,u).source.endswith("select")]
            positions = [(l,k) for l in range(32,96) for k,v in enumerate(lanes[l])
                         if g.tile_op[v]==i and g.tile_local[v]<64]
            targets = [lanes[l][k] for l,k in positions]
            remaining = [v for v in targets if v not in active]
            for n,(l,k) in enumerate(positions):
                d = (n-lane_offset)%64
                lanes[l][k] = active[d//8] if d%8==0 else remaining.pop(0)
    plan = replace(g.given_plan,lanes=tuple(map(tuple,lanes)),source_sha256=None)
    return replace(g,given_plan=plan)


def prep_migration(ctx):
    from .regions import extract
    g = ctx.graph
    global_rows = [list(row) for row in g.given_plan.lanes]
    moves = []
    for i,op in enumerate(g.ops):
        if op.name!="indexer_decode_prepare_weights":
            continue
        region = extract(g,g.given_plan,ctx.costs,i-4,i+16)
        h = region.graph
        u = h.tile_op.index(4)
        p = h.given_plan
        src = next(l for l,row in enumerate(p.lanes) if u in row)
        best = region.score(p,ctx.params)
        winner = None
        for l,row in enumerate(p.lanes[:p.cube]):
            if l == src:
                continue
            for k in range(1,len(row)):
                if h.tile_op[row[k]]-4 in (6,12,16):
                    break
                trial = list(p.lanes)
                trial[src] = tuple(t for t in trial[src] if t!=u)
                trial[l] = row[:k]+(u,)+row[k:]
                try:
                    score = region.score(replace(p,lanes=tuple(trial)),ctx.params)
                except ValueError:
                    continue
                if score < best-.001:
                    best,winner = score,(l,region.global_nodes[row[k]])
        if winner:
            l,before = winner
            t = region.global_nodes[u]
            global_rows[src].remove(t)
            global_rows[l].insert(global_rows[l].index(before),t)
            moves.append(dict(op=i,src=src,dst=l,before=before))
    return replace(g,given_plan=replace(g.given_plan,lanes=tuple(map(tuple,global_rows)),source_sha256=None)),moves


def run(ctx,writer):
    g = ctx.graph
    schedule = engine.compile_schedule(g,g.given_plan)
    base = ctx.run(g.given_plan,schedule=schedule)

    def save(name,tier="Tier-2",**items):
        writer.write("what_if/"+name+".json",dict(tier=tier,deployable=False,
                     status="UNVERIFIED",baseline_ms=base.rank_ms[0],**items))

    h,moves = prep_migration(ctx)
    save("migration","Tier-1B",workspace_reuse="missing edges, owner migration uncertified",
         prep=dict(moves=moves,**evaluate(ctx,h,ctx.costs,base)),
         select_spread=dict(placement="first wave, AIV stride 8",
                            **evaluate(ctx,migrate(ctx,"select"),ctx.costs,base)))
    sensitivities = {key:wake(ctx,schedule,base,token,"consumer")
                     for key,token in (("global",None),("W13","w13"),("KDA_S0","kda_s0"),("K16","k16"))}
    h,groups = partition_counters(g,schedule)
    save("counter_fanout",wake_cost_sensitivity=sensitivities,
         counter_graph_rewrite=dict(model="zero-cost relays by 8 primary owner lanes, recompile qprune",
                                    groups=groups,**evaluate(ctx,h,ctx.costs,base)))
    cases = []
    for factor in (1.,1.5,2.):
        h,costs,n = fusion(ctx,factor)
        result = evaluate(ctx,h,costs,base)
        if result["read_delta_bytes"] or result["write_delta_bytes"]:
            raise ValueError("FB/GB byte conservation")
        cases.append(dict(factor=factor,pairs=n,**result))
    save("kda_fbgb_fusion",cases=cases)
    cases = {}
    for n in (55,32,64):
        h,costs,widths = retile(ctx,n)
        result = evaluate(ctx,h,costs,base)
        if result["read_delta_bytes"] or result["write_delta_bytes"] or (n==55 and (
                h.given_plan.lanes!=g.given_plan.lanes or abs(result["delta_us"])>1e-9)):
            raise ValueError("K17 identity or byte conservation")
        cases[str(n)] = dict(widths=widths,**result)
    save("k17_retile",cases=cases)
    h,count = topk(ctx)
    costs = [replace(c,compute_us=0.,serial_us=0.) if o.name=="mhc_boundary" else c
             for o,c in zip(g.ops,ctx.costs)]
    save("local_topk_retile",inactive_removed=count,topk=evaluate(ctx,h,ctx.costs,base),
         mhc_boundary=evaluate(ctx,g,costs,base,schedule))
