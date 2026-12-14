"""Conditional DT32 resource accounting and fixed-traffic L1 counterfactuals."""
from dataclasses import replace
from math import ceil,prod
from mk_sim.a5_theory_v7 import solver,sram_paths,vector_isa
from mk_sim.a5_theory_v7.sku_registry import REGISTRY
from mk_sim.v6 import engine
from mk_sim.v6.families import union
from . import backend
from .blind_guard import SEAL
from .catalog import service
from .reference import closed

# Geometry from the W8 construction contract. Absorption uses 64 batched heads.
MATRICES = {"K01":(8,24576,6144),"K02":(8,64,6144),"K03":(8,128,6144),"K04":(8,128,6144),
            "K07":(8,8192,128),"K08":(8,8192,128),"K14":(8,6144,8192),
            "C01":(8,2048,6144),"C04":(8,16384,2048),"C05":(64,8,512,256),
            "C06":(8,512,6144),"C16":(64,8,256,512),"C18":(8,6144,16384)}
VECTOR_MUL = {"K00":6144,"K05":128,"K06":128,"K12":8192,"K13":8192,"C00":6144,
              "C02":2048,"C03":2048,"C07":512,"C17":16384}


def theory_bound(hw,*,flops=0,mode="MXFP8",weight=0,activation=0,vector=0,workers=1,tiles=1):
    events = []
    if flops:
        events.append(solver.Event("matrix","CUBE_"+mode,flops,"FLOP"))
    if vector:
        if not vector_isa.lookup("Mul","fp32"):
            raise ValueError("unqualified ISA")
        events.append(solver.Event("multiply","VF/Mul/fp32",vector,"elements"))
    for name,n in (("weight",weight),("activation",activation)):
        if n:
            events.append(solver.Event(name,"HBM",n,"B"))
    kwargs = {}
    if flops:
        kwargs["cube_lanes"] = workers
    if vector:
        kwargs["vector_cores"] = workers
    result = solver.solve(hw,events,**kwargs)
    def us(ns):
        return None if ns is None else float(ns/1000)
    def hbm(n):
        return us(solver.time_ns(n,hw.rate("HBM"),hw,"HBM","B/s"))
    lower = us(result["lower_ns"])
    wave = None
    if flops and flops%tiles==0:
        wave = us(solver.wave_ns(hw,mode,tiles,flops//tiles,workers))
    resources = result["resources_ns"]
    return dict(t_theory_hw_us=lower,t_theory_abi_us=max(lower,wave or 0) if lower is not None else None,
                cube_us=us(resources.get("shared_Cube")),vec_us=us(resources.get("VF/Mul/fp32")),
                hbm_weight_us=hbm(weight),hbm_act_us=hbm(activation),hbm_combined_us=hbm(weight+activation),
                weight_bytes=weight,activation_bytes=activation,flops=flops,mode=mode if flops else None,
                vector_elements=vector,wave_us=wave,dominant_limiter=result.get("dominant",[]),
                status=result["status"],unknown=result["unknown"])


def geometry(op):
    code = op.id.split(".")[-1]
    return (8,320,6144) if op.kind=="K02-04 joint" else MATRICES.get(code)


def resources(p,i,hw):
    c = p.physical.candidate
    op,k = c.macro.ops[i],c.choices[i]
    code = op.id.split(".")[-1]
    shape = geometry(op)
    flops = 2*prod(shape) if shape else 0
    mode = "BF16" if shape and len(shape)==4 else "MXFP8"
    vector = 8*VECTOR_MUL.get(code,0) if k.role=="AIV" else 0
    if op.kind=="split":
        # Conditional dense QK and PV over selected keys only.
        flops,mode = 4*8*64*512*2048,"BF16"
    if op.kind=="combine":
        vector = 8*64*512*4
    rows = [p.ledger[t.id] for t in c.tiles if t.op_id==i]
    read,write = int(sum(x[2] for x in rows)),int(sum(x[3] for x in rows))
    weight = read if shape else 0
    if shape:
        expected = prod(shape[1:])*33//32 if mode=="MXFP8" else shape[0]*prod(shape[2:])*2
        if expected!=weight:
            raise ValueError("matrix traffic contract "+op.id)
    info = theory_bound(hw,flops=flops,mode=mode,weight=weight,activation=read-weight+write,
                        vector=vector,workers=k.active_workers,tiles=k.tile_count)
    info.update(shape=shape,tracked_read_bytes=sum(row[1] for row in rows),
                conditions=["declared cold anonymous reads + emitted stores, tracked partial reads resident",
                            "active worker ceiling, equal tile work for the wave term"])
    if vector:
        info["conditions"].append("conditional FP32 multiply stream only, not a full vector instruction trace")
    if not shape:
        info["unknown"].append("unmodeled instructions and ABI traffic beyond declared ledger")
    return info


def scale(cost,factor):
    if factor<0:
        raise ValueError("negative factor")
    if cost.sfa_stages or cost.strip_services:
        raise ValueError("unsupported staged service")
    def times(a):
        return tuple(x*factor for x in a) if a else a
    return replace(cost,compute_us=cost.compute_us*factor,serial_us=cost.serial_us*factor,
                   dependent_vector_us=cost.dependent_vector_us*factor,
                   side_envelope_us=times(cost.side_envelope_us),aiv_net_us=times(cost.aiv_net_us),
                   workers=tuple(scale(w,factor) for w in cost.workers))


def counterfactual(p,i,factor):
    return backend.evaluate(p,costs=p.costs[:i]+(scale(p.costs[i],factor),)+p.costs[i+1:])


def isolated(p,i):
    sub,_ = closed(p.graph,i,i)
    # The producer is outside this isolation cut. Reproduce its resident partials.
    accesses = {u:tuple(replace(a,cache_policy="l2_resident") if a.direction=="read" else a
                        for a in row) for u,row in sub.memory_accesses.items()}
    sub = replace(sub,memory_accesses=accesses)
    plan = sub.given_plan
    sched = engine.compile_schedule(sub,plan)
    def run(f):
        r = engine.simulate(sub,plan,backend.params(),"L1",schedule=sched,costs=(scale(p.costs[i],f),))
        return r.rank_ms[0]*1000
    return run


def invert(run,target):
    lo,hi = 0.,1.
    minimum,midpoint,original = run(lo),run(.5),run(hi)
    if not minimum<=midpoint<=original:
        return None,"NON_MONOTONE"
    if target<minimum:
        return 0.,"theory_target_unreachable_with_fixed_traffic"
    if target>=original:
        return 1.,"already_at_or_below_target_in_isolation"
    for _ in range(24):
        mid = (lo+hi)/2
        if run(mid)<=target:
            lo = mid
        else:
            hi = mid
    return lo,"reached"


def objective_cp(p,e):
    # Frozen traceback targets the last operation. Relabel the physical last
    # finisher as that op when the endpoint misses a later sink.
    g = p.graph
    u = max(range(len(p.physical.candidate.tiles)),key=e.result.body_end_us.__getitem__)
    i = g.tile_op[u]
    if i==len(g.ops)-1:
        return set(e.result.critical_path)
    order = list(range(len(g.ops)))
    order[i],order[-1] = order[-1],order[i]
    graph = replace(g,ops=tuple(g.ops[j] for j in order),
                    tile_op=tuple(order[j] if j>=0 else -1 for j in g.tile_op))
    replay = engine.simulate(graph,g.given_plan,backend.params(),"L1",schedule=p.schedule,
                             costs=tuple(p.costs[j] for j in order))
    if replay.body_end_us!=e.result.body_end_us:
        raise ValueError("traceback relabel changed timeline")
    return set(replay.critical_path)


def analyze_ops(p,e,hw):
    c = p.physical.candidate
    cp = objective_cp(p,e)
    r = e.result
    result = []
    for i,(op,k) in enumerate(zip(c.macro.ops,c.choices)):
        ts = [t.id for t in c.tiles if t.op_id==i]
        spans = [(r.body_start_us[t],r.body_end_us[t]) for t in ts]
        actual = max(v for u,v in spans)-min(u for u,v in spans)
        info = resources(p,i,hw)
        bound = info["t_theory_hw_us"]
        eta = bound/actual if actual and bound is not None else None
        iso = isolated(p,i)
        exposure = sum(r.body_end_us[t]-r.body_start_us[t] for t in ts if t in cp)
        info.update(id=op.id,kind="single_op",kernel=k.implementation,layout=k.layout,
                    t_actual_span_us=actual,isolated_us=iso(1),body_union_us=union(spans),
                    worker_sum_us=sum(v-u for u,v in spans),critical_path_us=exposure,
                    critical_path_share=exposure/e.us,eta=eta,bound_violation=eta is not None and eta>1,
                    elasticity=(e.us-counterfactual(p,i,.9).us)/(.1*e.us),source=p.costs[i].source,
                    numerical_contract=op.numerical_contract,graph_roi_reopt_us=None,
                    deployment_status="CAPABILITY_ONLY",uncertainty_us=None,
                    required_experiment=["matched W8 worker body and traffic, full-block parity and paired L1 replay"])
        if info["bound_violation"]:
            info["status"] = "BOUND_CONFLICT"
        for label in ("theory","50pct"):
            target = None if bound is None else bound if label=="theory" else (actual+bound)/2
            factor,status = (None,"unsupported resource contract") if target is None else invert(iso,target)
            info[label+"_target"] = dict(requested_us=target,factor=factor,status=status,
                                          achieved_us=iso(factor) if factor is not None else None)
            info["graph_roi_"+label+"_us"] = e.us-counterfactual(p,i,factor).us if factor is not None else None
        result.append(info)
    return result


def storage(hw,size,level="UB",cores=(0,)):
    step = ceil(size/32)*32
    buffers = [sram_paths.Buffer(level,lane,str(j),j,j+2,size,offset=j*step,last_consumer=j+1)
               for lane in cores for j in (0,1)]
    try:
        proof = sram_paths.validate(hw,buffers)
    except ValueError as error:
        return dict(valid=False,reason=str(error))
    return dict(valid=True,budget=sram_paths.budget(hw,level),per_buffer=size,proof=proof)


def merge(c,i,j):
    """Re-expand two equal-role full-fence operations to one grouped service.
    Preserve all independent inputs and outputs. No implicit intermediate credit.
    """
    a,b = c.macro.ops[i],c.macro.ops[j]
    x,y = c.choices[i],c.choices[j]
    if (j!=i+1 or x.role!=y.role or x.role=="MIX" or x.tile_count!=y.tile_count or
            a.outputs or b.outputs or a.inputs or b.inputs or a.effects or b.effects):
        raise ValueError("unsupported fusion contract")
    # Keep any side consumer. It waits for the entire grouped output.
    name = a.id+"+"+b.id
    parents = tuple(dict.fromkeys(k for k in a.after+b.after if k!=a.id))
    op = replace(a,id=name,kind="grouped",after=parents)
    def redirect(o):
        return replace(o,after=tuple(dict.fromkeys(name if v in (a.id,b.id) else v for v in o.after)))
    ops = c.macro.ops[:i]+(op,)+tuple(map(redirect,c.macro.ops[j+1:]))
    choices = c.choices[:i]+(replace(x,implementation=name,availability="HYPOTHETICAL"),)+c.choices[j+1:]
    other = [t.cost for t in c.tiles if t.op_id==j]
    ids,tiles = {},[]
    for t in c.tiles:
        if t.op_id==j:
            continue
        ids[t.id] = len(tiles)
        cost = t.cost
        if t.op_id==i:
            w = other[t.local_id]
            cost = service(cost.compute_us+w.compute_us,cost.miss_bytes+w.miss_bytes,
                           cost.write_bytes+w.write_bytes,"hypothetical grouped")
        tiles.append(replace(t,id=len(tiles),op_id=t.op_id-int(t.op_id>j),cost=cost))
    lanes = tuple(tuple(ids[u] for u in row if u in ids) for row in c.lane_queues)
    return replace(c,macro=replace(c.macro,ops=ops),choices=choices,tiles=tuple(tiles),lane_queues=lanes)


def wake_sum(p):
    params = backend.params()
    return sum(params.physical.wake_us+params.provenance["wake_per_lane_us"]*w
               for row in p.schedule.wake_releases for _,w in row)


def breakeven(run,base):
    points = [(f,run(f)) for f in (.5,.75,1.,1.25,1.5,2.,3.,4.)]
    if any(b[1]<a[1]-1e-8 for a,b in zip(points,points[1:])):
        return points,None,"NON_MONOTONE"
    if points[0][1]>base or points[-1][1]<=base:
        return points,None,"below 0.5" if points[0][1]>base else "at least 4"
    lo,hi = .5,4.
    while hi-lo>.005:
        mid = (lo+hi)/2
        if run(mid)<=base:
            lo = mid
        else:
            hi = mid
    return points,lo,[lo,hi]


def fusion(p,e,i,j,hw,forced_size=None,lanes=None):
    c = p.physical.candidate
    x,y = c.macro.ops[i],c.macro.ops[j]
    siblings = x.id not in y.after
    choice = c.choices[i]
    cores = sorted({p.schedule.owners[t.id][0]%32 if choice.role=="AIC" else p.schedule.owners[t.id][0]-32
                    for t in c.tiles if t.op_id==i})
    size = forced_size or (2*33792+2*8*128 if siblings else 8192*4)
    proof = storage(hw,size,"L1" if choice.role=="AIC" else "UB",cores)
    info = dict(id=x.id+"+"+y.id,kind="horizontal_group" if siblings else "adjacent",
                storage=proof,deployment_status="HYPOTHETICAL",logical_bytes_eliminated=0)
    if not proof["valid"]:
        return dict(info,deployment_status="INFEASIBLE")
    merged = merge(c,i,j)
    if lanes:
        from .rich import place
        merged = place(merged,{merged.macro.ops[i].id:range(lanes)})
    q = backend.prepare(merged)
    info["active_workers"] = merged.choices[i].active_workers
    def run(f):
        return counterfactual(q,i,f).us
    points,factor,bracket = breakeven(run,e.us)
    base = backend.evaluate(q)
    return dict(info,hbm_bytes_eliminated=e.result.bus_bytes-base.result.bus_bytes,
                sync_wake_eliminated_us=wake_sum(p)-wake_sum(q),
                sync_basis="sum of modeled visible waiter delays, not elapsed savings",
                breakeven_compute_factor=factor,bracket=bracket,
                samples=[dict(factor=f,us=t,gain_us=e.us-t) for f,t in points],
                assumptions="grouped sum of compute, all declared external traffic retained")


def analyze_fusions(p,e,hw):
    c = p.physical.candidate
    pairs,layouts = [],[]
    for i,op in enumerate(c.macro.ops):
        code = op.id.split(".")[-1]
        target = {"K07":"K08","K12":"K13","C02":"C03"}.get(code)
        if target and i+1<len(c.macro.ops) and c.macro.ops[i+1].id.split(".")[-1]==target:
            pairs.append(fusion(p,e,i,i+1,hw))
            if code=="K07":
                pairs.append(fusion(p,e,i,i+1,hw,lanes=24))
        if geometry(op) and c.choices[i].layout in ("ND","PanelNZ"):
            target = "ND" if c.choices[i].layout=="PanelNZ" else "PanelNZ"
            k = replace(c.choices[i],layout=target,availability="HYPOTHETICAL")
            alt = replace(c,choices=c.choices[:i]+(k,)+c.choices[i+1:])
            trial = backend.evaluate(alt)
            layouts.append(dict(id=op.id,target=target,graph_roi_us=e.us-trial.us,
                hbm_bytes_eliminated=e.result.bus_bytes-trial.result.bus_bytes,
                assumptions="layout-only efficiency sensitivity, prepacked, fixed compute and traffic"))
    return pairs,layouts


def analyze_graph(physical_graph,eval_result,sku="DT32"):
    p = physical_graph
    if not isinstance(p,backend.Prepared):
        p = backend.prepare(getattr(p,"candidate",p))
    hw = REGISTRY[sku]
    if hw.key!="DT32" or p.graph.given_plan.cube!=hw.aic:
        raise ValueError("W8 contract requires DT32")
    e = eval_result
    if abs(e.us-backend.evaluate(p).us)>1e-6:
        raise ValueError("unmodified replay discrepancy")
    ops = analyze_ops(p,e,hw)
    ranked = sorted((o for o in ops if o["graph_roi_theory_us"] is not None and not o["bound_violation"]),
                    key=lambda x:-x["graph_roi_theory_us"])
    # Same three alternative cyclic lane assignments for baseline and modified.
    from .rich import place
    for row in ranked[:5]:
        i = ops.index(row)
        c = p.physical.candidate
        owners = sorted({p.schedule.owners[t.id][0] for t in c.tiles if t.op_id==i})
        options = [p]
        for shift in range(1,min(len(owners),4)):
            try:
                options.append(backend.prepare(place(c,{row["id"]:owners[shift:]+owners[:shift]})))
            except ValueError as err:
                if "cycle" not in str(err):
                    raise
        factor = row["theory_target"]["factor"]
        row["graph_roi_reopt_us"] = min(backend.evaluate(q).us for q in options)-min(
            counterfactual(q,i,factor).us for q in options)
        row["repair_budget"] = len(options)
    pairs,layouts = analyze_fusions(p,e,hw)
    return dict(schema_version="track5_bottleneck_brief_v1",graph_sha256=p.keys()[0],plan_sha256=p.keys()[1],
                params_sha256=SEAL,sku=sku,evidence_status="SIMULATED",endpoint="physical_body_span",
                graph_us=e.us,opportunities=ranked,top_five=[x["id"] for x in ranked[:5]],
                operations=ops,fusions=pairs,layouts=layouts,
                limits="Conditional resource cuts, no certified full-op bounds. Unreachable targets use fixed-traffic floor.")
