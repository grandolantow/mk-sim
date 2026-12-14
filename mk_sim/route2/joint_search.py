"""Budgeted lazy search. All reported latencies are modeled CPU simulations."""
from dataclasses import asdict, replace
from math import ceil
from mk_sim.v6 import engine
from time import perf_counter

from .unified_ir import (Catalog, Choice, Dimensions, HardwareCapabilityManifest,
                         NumericalContract, screen_batch)


class Ridge:
    """Recursive least squares with identity ridge prior."""
    def __init__(self,n):
        self.beta = [0.]*n
        self.inv = [[float(i==j) for i in range(n)] for j in range(n)]

    def predict(self,x):
        return sum(a*b for a,b in zip(self.beta,x,strict=True))

    def add(self,x,y):
        ax = [sum(a*b for a,b in zip(row,x)) for row in self.inv]
        den = 1+sum(a*b for a,b in zip(ax,x))
        residual = y-self.predict(x)
        for i,a in enumerate(ax):
            self.beta[i] += a*residual/den
            for j,b in enumerate(ax):
                self.inv[i][j] -= a*b/den


def paired_risk(base,trial,alpha=.75):
    if not base or not 0<=alpha<1:
        raise ValueError("empty or invalid risk cohort")
    delta = sorted((v-u for u,v in zip(base,trial,strict=True)),reverse=True)
    n = ceil((1-alpha)*len(delta))
    cvar = sum(delta[:n])/n
    return dict(cvar_us=cvar,minimax_us=delta[0],promote=cvar<0 and delta[0]<=0)


def compute_reoptimized_roi(baseline,intervention,objective):
    """Re-minimize independently over two feasible schedule streams."""
    def best(domain):
        return min(((objective(s),s) for s in domain),key=lambda x:x[0])
    b,s = best(baseline)
    t,u = best(intervention)
    return dict(baseline_us=b,optimized_us=t,graph_roi_reopt_us=b-t,
                baseline_schedule=s,optimized_schedule=u)


def pareto(rows,width):
    remaining = sorted(rows,key=lambda r:r["us"])
    out = []
    while remaining and len(out)<width:
        frontier = []
        for r in remaining:
            if not any(a["traffic"]<=r["traffic"] and a["peak_ub"]<=r["peak_ub"] and
                       a["us"]<=r["us"] for a in frontier):
                frontier.append(r)
        out.extend(frontier[:width-len(out)])
        remaining = [r for r in remaining if r not in frontier]
    return out


def features(c):
    return [1,c.fusion,c.panels,c.split_k,c.split_s,c.layout=="ND",1/c.cap if c.cap else 0,
            c.placement,c.event_fusion,c.queue=="counter",c.queue=="bw",c.queue=="locality"]


def variants(c,axes):
    for field,values in axes.items():
        for value in values:
            if getattr(c,field)!=value:
                yield replace(c,**{field:value})


def write_volume(graph,costs,u):
    oid = graph.tile_op[u]
    if not 0<=oid<len(graph.ops):
        return 0
    op = graph.ops[oid]
    cost = engine.worker_cost(costs,graph,u)
    if op.indexed_writeback is not None:
        return sum(a.nbytes for a in graph.memory_accesses[u] if a.direction=="write")
    return cost.write_bytes_by_tile[graph.tile_local[u]] if cost.write_bytes_by_tile else cost.write_bytes


def rw_phase_gate(graph,costs,l2_bytes):
    volume = sum(write_volume(graph,costs,u) for u in range(len(graph.tile_op)))
    return dict(write_bytes=volume,ratio=volume/l2_bytes,enabled=volume>=l2_bytes)


def rw_phase_move(state,costs,l2_bytes,*,bypass=frozenset()):
    """Cluster writes or move a cold read earlier. A proven bypass incurs
    no dirty eviction. Accept only acyclic fixed-owner queue edits.
    """
    g = state.graph
    if not rw_phase_gate(g,costs,l2_bytes)["enabled"]:
        return None
    def classify(u):
        c = engine.worker_cost(costs,g,u)
        reads = [a for a in (g.memory_accesses or {}).get(u,()) if a.direction=="read"]
        cold = c.miss_bytes if u not in bypass and (not reads or any(
            a.cache_policy not in ("bypass","l2_resident") for a in reads)) else 0
        return write_volume(g,costs,u),cold
    candidates = []
    for l,q in enumerate(state.queues):
        values = list(map(classify,q))
        for i in range(len(q)-1):
            if len(state.owners[q[i]])!=1 or len(state.owners[q[i+1]])!=1:
                continue
            lo,hi = max(0,i-1),i+3
            old = values[lo:hi]
            new = old.copy()
            j = i-lo
            new[j],new[j+1] = new[j+1],new[j]
            def penalty(row):
                return sum(min(x[0],y[1],l2_bytes) for x,y in zip(row,row[1:]))
            gain = penalty(old)-penalty(new)
            if gain>0:
                candidates.append((-gain,l,i))
    for neg,l,i in sorted(candidates)[:128]:
        try:
            result = state.swap(l,i)
        except ValueError:
            continue
        return dict(lane=l,position=i,exposure_reduction_B=-neg,**result)
    return None


def critical_us(result):
    return max(result.rank_ms)*1000


def search(d,catalog,budget=64,*,disable_requests=None):
    if not 64<=budget<=128:
        raise ValueError("budget outside supported range")
    hw = catalog.hw
    initial = catalog.semantic(d,Choice())
    rw = rw_phase_gate(initial.graph,initial.costs,hw.l2_bytes)
    seeds = ("latency","bw","counter","locality")+(("rw_phase",) if rw["enabled"] else ())
    splits = (1,2,4,8,16)
    axes = dict(fusion=(True,False),panels=(1,2),split_k=(1,2,4),split_s=splits,
                layout=("PanelNZ","ND"),cap=(hw.aiv,16,8,4),event_fusion=(True,False),
                placement=(0,1,3),queue=seeds)
    rows,seen = [],set()
    ridge = Ridge(len(features(Choice())))
    screens = []
    calls = 0

    def bind(c):
        ir = catalog.semantic(d,c)
        requested = {(u,i) for u,row in (ir.graph.memory_accesses or {}).items()
                     for i,a in enumerate(row) if a.cache_policy=="DISABLE"}
        if requested-set(disable_requests or {}):
            return "INFEASIBLE"
        if disable_requests and ir.with_disable(disable_requests)=="INFEASIBLE":
            return "INFEASIBLE"
        if c.queue=="rw_phase":
            state = ir.l0()
            if rw_phase_move(state,ir.costs,hw.l2_bytes):
                ir = replace(ir,graph=replace(ir.graph,given_plan=state.plan()))
        return ir.with_disable(disable_requests) if disable_requests else ir

    def evaluate(c,stage):
        nonlocal calls
        if c in seen or calls>=budget-8:
            return
        ir = bind(c)
        seen.add(c)
        if ir=="INFEASIBLE":
            return
        estimate = screen_batch(tuple((x,) for x in ir.features()))[0]
        screens.append(ir.features())
        result = ir.l1()
        calls+=1
        us = critical_us(result)
        ridge.add(features(c),us-estimate)
        traffic = sum(k.read_bytes+k.write_bytes for k in ir.descriptors)
        peaks = [max(getattr(k,key) for k in ir.descriptors) for key in ("ub_bytes","l1_bytes")]
        rows.append(dict(stage=stage,choice=c,rank_ms=result.rank_ms,us=us,analytic_us=estimate,traffic=traffic,
                         peak_ub=peaks[0],peak_l1=peaks[1],critical=result.by_family_us))

    for seed in seeds:
        evaluate(Choice(queue=seed),"A")
    if not rows:
        return "INFEASIBLE"
    # Expand one axis at a time. Re-select a small frontier after each level.
    for field,values in axes.items():
        for r in pareto(rows,2):
            for c in variants(r["choice"],{field:values}):
                if calls>=budget-40:
                    break
                evaluate(c,"B")
    # Destroy the tiling and placement of the highest exposed projection
    # and attention regions jointly. Repair with legal divisors.
    for r in pareto(rows,4):
        critical = r["critical"]
        for k in sorted(("Down","GateUp","VF","Split-S"),key=lambda x:-critical.get(x,0)):
            if k not in critical or calls>=budget-33:
                continue
            c = r["choice"]
            changes = ({"split_k":2 if c.split_k==1 else 1} if k=="Down" else
                       {"fusion":not c.fusion} if k=="GateUp" else
                       {"split_s":splits[1] if c.split_s==1 and len(splits)>1 else 1})
            for placement in (1,3):
                if calls>=budget-33:
                    break
                evaluate(replace(c,placement=placement,cap=4 if c.cap!=4 else 16,**changes),"C")
    # Predict residuals on a bounded pool of two-coordinate mutations.
    pool = {}
    for r in pareto(rows,4):
        for i,c in enumerate(variants(r["choice"],axes)):
            if len(pool)>=48:
                break
            c = replace(c,queue=seeds[(i+1)%len(seeds)],placement=(i+1)%4)
            if c not in seen:
                pool[c] = catalog.screen_inputs(d,c)
    if pool:
        pool = dict(zip(pool,screen_batch(zip(*pool.values())),strict=True))
    while pool and calls<budget-26:
        proposal = min(pool,key=lambda c:pool[c]+ridge.predict(features(c)))
        pool.pop(proposal)
        evaluate(proposal,"D")

    # Controlled interventions. Only the named coordinate changes.
    # Reserve at most 18 calls for six graphs times three HEFT schedules.
    anchor = min(rows,key=lambda r:r["us"])["choice"]
    control = replace(anchor,fusion=True,split_k=1,split_s=1,cap=4,layout="PanelNZ")
    alternatives = {"control":control,"GateUp":replace(control,fusion=False),
                    "Down SK2":replace(control,split_k=2),
                    "Split-S":replace(control,split_s=max(splits[:2])),
                    "CounterCap":replace(control,cap=hw.aiv),
                    "PanelNZ":replace(control,layout="ND")}
    arms = {}
    for name,implementation in alternatives.items():
        arms[name] = []
        for queue,placement in (("latency",0),("bw",1),("counter",3)):
            c = replace(implementation,queue=queue,placement=placement)
            evaluate(c,"D")
            arms[name].extend(i for i,r in enumerate(rows) if r["choice"]==c)

    ranked = sorted(rows,key=lambda r:r["us"])
    def paired(r):
        nonlocal calls
        ir = bind(r["choice"])
        times = [r["us"]]
        for read,wake in ((.85,1.2),(1.15,.8),(.95,1.5),(1.05,.5)):
            p = ir.params.physical
            params = replace(ir.params,physical=replace(p,read_bytes_per_us=p.read_bytes_per_us*read,
                                                       wake_us=p.wake_us*wake))
            times.append(critical_us(ir.l1(params)))
            calls+=1
        return times

    reference = rows[0]
    challenger = next((r for r in ranked if r!=reference),reference)
    base,trial = paired(reference),paired(challenger)
    risk = dict(**paired_risk(base,trial),baseline=base,candidate=trial)
    winner = challenger if risk["promote"] else reference
    final = bind(winner["choice"])
    roi = {}
    for name,arm in arms.items():
        if name=="control":
            continue
        off,on = (arms["control"],arm) if name in ("Down SK2","Split-S") else (arm,arms["control"])
        if not off or not on:
            roi[name] = dict(status="INFEASIBLE",baseline_domain=off,optimized_domain=on)
            continue
        roi[name] = dict(**compute_reoptimized_roi(off,on,lambda i:rows[i]["us"]),
                         baseline_domain=off,optimized_domain=on)
    def describe(r):
        return dict(r,choice=asdict(r["choice"]))
    columns = tuple(list(x)*256 for x in zip(*screens))
    start = perf_counter()
    screening = screen_batch(columns)
    per_cfg = (perf_counter()-start)*1e6/len(screening)
    return dict(rw_phase=rw,dimensions=asdict(d),evaluations=calls,unique=len(rows),budget=budget,
                stages={s:sum(r["stage"]==s for r in rows) for s in "ABCD"},
                screen_us_per_prepared_cfg=per_cfg,illegal_ub=sum(r["peak_ub"]>hw.usable_ub_bytes for r in rows),
                winner=describe(winner),top=[describe(r) for r in ranked[:3]],risk=risk,
                tilings={k.family:[k.tiles//k.split,k.width,k.split] for k in final.descriptors},
                roi=roi,portfolio=[describe(r) for r in rows])


def qwen():
    hw = HardwareCapabilityManifest()
    catalog = Catalog(hw,NumericalContract("float32",("BF16 projection","BF16 residual"),
                                           ("attention add","FFN add")),legacy_geometry=True)
    return dict(scope="Legacy blind single-token decoder, byte weights, BF16 activations, full logits. "
                      "Analytic scenarios, no silicon calibration. ROI uses finite portfolio indices.",
                hw=asdict(hw),results=[search(Dimensions(3584,18944,28,4,128,152064,28,s),catalog)
                                       for s in (128,1024)])


WAVE2_LENGTHS = (128,512,640,656,672,688,704,720,736,752,768,896,1024)
WAVE2_CSV = "7e2c8163568979c52fc50e31c55c99ea9d41719f2aca60e8c608e96ebeafd583"
WAVE2_RAW = "040a9ee97969d07c4677355b025a566b1f830bc0caaf92318a64a45fd4669ee2"


def wave2_predictions(lengths=None):
    """No observations or fitted Qwen coefficients enter the four-arm replay."""
    from .unified_ir import VF_CHUNK_US
    hw = HardwareCapabilityManifest()
    catalog = Catalog(hw,NumericalContract("float32",("BF16 projection","BF16 residual"),
                                          ("attention add","FFN add")))
    choices = {f"{name}_{cap}":Choice(split_k=2,split_s=s,cap=cap,historical_rows=lengths is None)
               for name,s in (("vf",1),("sp16",16)) for cap in (4,8)}
    predictions = {}
    for seq in (WAVE2_LENGTHS if lengths is None else lengths):
        d = Dimensions(3584,18944,28,4,128,152064,28,seq,weight_bytes=2)
        predictions[str(seq)] = {}
        for name,c in choices.items():
            ir = catalog.qwen_wave2(d,c)
            predictions[str(seq)][name] = critical_us(ir.l1())
    return dict(choices={k:{a:b for a,b in asdict(v).items() if a not in ("policy","historical_rows","sw")} for k,v in choices.items()},weight_bytes=2,layers=28,
                min_w=8,record_floats=136,chunk_us=VF_CHUNK_US,chunk_tokens=64,
                step_28_layers_us=28*VF_CHUNK_US,latency_us=predictions,
                scope="Route 2 L1, first body through logits. Chunk overhead per head in addition to live-row work. "
                      "T2-A 64 B ledger, maximum exposed group cost per stage. Modeled FIFO graph, no runtime counter dump.")


def wave2_score(frozen,root):
    import csv
    import json
    from hashlib import sha256
    from statistics import fmean

    def pinned(path,digest):
        raw = (root/path).read_bytes()
        if sha256(raw).hexdigest()!=digest:
            raise ValueError("Wave 2 receipt drift: "+path)
        return raw.decode("utf8").splitlines()

    arms = {"VF-SP16":("vf_4","sp16_4"),"vf cap4-cap8":("vf_4","vf_8"),
            "sp16 cap4-cap8":("sp16_4","sp16_8")}
    raw_pairs = {}
    for sample in map(json.loads,pinned("crossover_dense/raw_paired_samples.jsonl",WAVE2_RAW)):
        if sample["kind"]!="paired":
            continue
        pair = "VF-SP16" if sample["phase"]=="fixed_cap" else sample["variant"]+" cap4-cap8"
        blocks = sample["blocks"]
        if len(blocks)!=24 or sample["cap"]!=(4 if pair=="VF-SP16" else [4,8]):
            raise ValueError("invalid paired geometry")
        # Wave 2 warm_us has already normalized BAAB to A,B,B,A.
        raw_pairs[pair,sample["seq"]] = [
            fmean((b["warm_us"][i]+b["warm_us"][j])/2 for b in blocks) for i,j in ((0,3),(1,2))]
    rows = []
    for row in csv.DictReader(pinned("dense_and_cap.csv",WAVE2_CSV)):
        seq,pair = int(row["seq"]),row["pair"]
        observed = raw_pairs.pop((pair,seq))
        actual,lo,hi = (float(row[k]) for k in ("mean_us","low95_us","high95_us"))
        if (abs(observed[0]-observed[1]-actual)>1e-8 or int(row["valid_blocks"])!=24
                or row["drift_pass"]!="True"):
            raise ValueError("paired timing mismatch")
        predicted = [frozen["latency_us"][str(seq)][key] for key in arms[pair]]
        delta = predicted[0]-predicted[1]
        rows.append(dict(pair=pair,seq=seq,arms=arms[pair],predicted_us=predicted,measured_us=observed,
                         predicted_delta_us=delta,measured_delta_us=actual,residual_us=delta-actual,
                         arm_residuals_us=[a-b for a,b in zip(predicted,observed)],
                         ci95_us=[lo,hi],covered=lo<=delta<=hi,decisive=lo>0 or hi<0,
                         sign_correct=delta*actual>0,regret_us=max(0.,actual if delta<=0 else -actual),
                         accuracy_rejections=row["accuracy_rejections"]))
    if raw_pairs or len(rows)!=19:
        raise ValueError("incomplete Wave 2 grid")

    def bracket(points):
        return [[a,b] for (a,x),(b,y) in zip(points,points[1:]) if x<0<=y]

    metrics = {}
    for name in arms:
        group = [r for r in rows if r["pair"]==name]
        decisive = [r for r in group if r["decisive"]]
        metrics[name] = dict(n=len(group),correct=sum(r["sign_correct"] for r in group),
            decisive=len(decisive),correct_decisive=sum(r["sign_correct"] for r in decisive),
            ci_hits=sum(r["covered"] for r in group),delta_mae_us=fmean(abs(r["residual_us"]) for r in group),
            signed_bias_us=fmean(r["residual_us"] for r in group),
            mean_selection_regret_us=fmean(r["regret_us"] for r in group),
            arm_mae_us=[fmean(abs(r["arm_residuals_us"][i]) for r in group) for i in (0,1)],
            arm_mape_pct=[100*fmean(abs(r["arm_residuals_us"][i])/r["measured_us"][i] for r in group)
                          for i in (0,1)])
    attn = sorted((r for r in rows if r["pair"]=="VF-SP16"),key=lambda r:r["seq"])
    return dict(csv_sha256=WAVE2_CSV,raw_sha256=WAVE2_RAW,metrics=metrics,rows=rows,
                predicted_crossover={str(cap):bracket([(s,frozen["latency_us"][str(s)][f"vf_{cap}"]-
                                                        frozen["latency_us"][str(s)][f"sp16_{cap}"])
                                                       for s in WAVE2_LENGTHS]) for cap in (4,8)},
                measured_cap4_decisive_bracket=bracket([(r["seq"],r["measured_delta_us"]) for r in attn if r["decisive"]]),
                inconclusive_cap4=[r["seq"] for r in attn if not r["decisive"]],
                cap_status="Pending live arm-swap control. No cap winner promoted.",
                scoring="Paired mean A-B in us. Residual = predicted minus measured. Regret uses the measured mean "
                        "of the predicted faster arm versus the best mean in the same pair. Timing only, including "
                        "accuracy-rejected rows. Empty crossover means no observed VF-to-SP16 sign change.")


def post_cap_queue_search(ctx, plan, policy, physics_v23, *, budget=8, seed=42, stress_cases=None):
    """Bounded first-improvement adjacent exchanges with fixed owners and strict paired wins."""
    from mk_sim.track4 import certification, critical, robustness, search as track_search
    from .counters import apply_to_schedule_and_costs
    from statistics import median

    graph = ctx.graph
    windows = ctx.params.provenance["G1_route_windows"]
    cases = tuple(robustness.cases(seed) if stress_cases is None else stress_cases)
    if not cases or not windows:
        raise ValueError("missing stress or coupled scenarios")

    def bind(candidate):
        certification.invariants(graph, candidate, ctx.planner_problem.comm)
        s = engine.compile_schedule(graph, candidate)
        applied = dict(ctx.bundle.applied, queue_tiles=[u for row in candidate.lanes for u in row])
        low = physics_v23.lower_graph_deltas(applied, policy, line_bytes=64,
                                             layout="compact_cacheline")
        if low.stats["unsplit"] or low.stats["remaining_edges"] < 0:
            raise ValueError("counter expansion exceeds budget")
        s, costs, _ = apply_to_schedule_and_costs(graph, s, ctx.costs, ctx.params, low)
        result = ctx.run(candidate, schedule=s, costs=costs)
        return s, costs, low, result

    def scores(candidate, binding):
        s, costs, low, _ = binding
        result = engine.simulate_windows(graph, candidate, ctx.params, windows, schedule=s, costs=costs)
        yield median(max(row["rank_ms"]) for row in result.windows)
        for _, factors in cases:
            _, perturbed, _ = apply_to_schedule_and_costs(
                graph, s, robustness.perturb(ctx, factors), ctx.params, low)
            yield ctx.run(candidate, schedule=s, costs=perturbed).rank_ms[0]

    current = bind(plan)
    baseline = None
    accepted = []
    tried = 0
    while tried < budget:
        s, costs, _, result = current
        crit = critical.analyze(graph, plan, ctx.params, costs, schedule=s, result=result)
        moves = track_search.critical_exchanges(graph, plan, crit, ctx.planner_problem.comm)
        for _, pair, exchanges in moves:
            if tried >= budget:
                break
            tried += 1
            candidate = plan
            try:
                for lane, pos, u, v in exchanges:
                    if candidate.lanes[lane][pos:pos+2] != (u, v):
                        raise ValueError("overlapping exchanges")
                    candidate = track_search.AdjacentExchange(lane, pos).apply(candidate)
                binding = bind(candidate)
            except ValueError:
                continue
            if baseline is None:
                baseline = tuple(scores(plan, current))
            trial = []
            for ref, value in zip(baseline, scores(candidate, binding), strict=True):
                if value >= ref:
                    break
                trial.append(value)
            else:
                proof = certification.certify(ctx, {"trial":candidate},
                    {"trial":{"L1_ms":binding[-1].rank_ms[0]}})["trial"]
                if proof["status"] == "STATIC_VALID" and len(proof["ranks"]) == 8:
                    accepted.append(dict(ops=pair, delta_us=(trial[0]-baseline[0])*1000,
                                         plan_sha256=proof["plan_sha256"]))
                    plan, current, baseline = candidate, binding, trial
                    break
        else:
            break
    return dict(plan=plan, tried=tried, accepted=accepted,
                status="STATIC_VALID" if accepted else "NO_POST_CAP_QUEUE_IMPROVEMENT")


from .joint_search_v2 import (  # noqa: E402, F401
    EvaluationRecord,
    FastAnalyticScreener,
    InnerScheduleConfig,
    JointCandidate,
    JointSearchV2,
    JointSearchV2Config,
    OuterCandidate,
    PairwiseRidgeSurrogate,
    ReoptROIRecord,
    build_layout_rewrite_candidates,
    extract_features,
    generate_candidate_pool,
    run_joint_search_v2,
)
