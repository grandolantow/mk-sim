"""Independent static P9-B scoring. No import from the isolated builder."""
from dataclasses import replace
import json

from mk_sim.v6 import engine
from mk_sim.v6.cost_model import FrozenParams
from mk_sim.v6.ir import GraphIR,CSR
from .blind import read_sealed,restore,write,NAMES
from .blind_guard import SEAL,seal
from . import backend,rich


def closed(g,first,last):
    """Induce a closed block. External inputs are ready at t=0, all internal
    producer joins, FIFO subsequences and tracked accesses retain native identity.
    """
    physical = {u for u,i in enumerate(g.tile_op) if first<=i<=last}
    outgoing = {v for u in physical for v in g.successors[u] if g.tile_op[v]<0}
    incoming = {u for u,v in g.counter_wakes if v in physical}
    internal = physical | (incoming & outgoing)
    nodes = sorted(internal)
    ids = {u:i for i,u in enumerate(nodes)}
    lanes = tuple(tuple(ids[u] for u in row if u in physical) for row in g.given_plan.lanes)
    key = seal([g.fingerprint,first,last,nodes])
    plan = replace(g.given_plan,lanes=lanes,fingerprint=key)
    rows = [[ids[v] for v in g.successors[u] if v in ids] for u in nodes]
    wakes = frozenset((ids[u],ids[v]) for u,v in g.counter_wakes if u in ids and v in ids)
    accesses = {ids[u]:a for u,a in (g.memory_accesses or {}).items() if u in physical}
    graph = GraphIR(g.impl,key,g.ops[first:last+1],
        tuple(g.tile_op[u]-first if u in physical else -1 for u in nodes),
        tuple(g.tile_local[u] if u in physical else -1 for u in nodes),
        CSR.from_rows(rows),wakes,plan,plan,memory_accesses=accesses)
    return graph,dict(external_input_joins=len(incoming-outgoing),internal_joins=len(incoming&outgoing),
                      physical=len(physical),first=first,last=last)


def span(g,params,costs):
    plan = g.given_plan
    sched = engine.compile_schedule(g,plan)
    e = engine.simulate(g,plan,params,"L1",schedule=sched,costs=costs)
    ids = [u for u,o in enumerate(sched.owners) if o]
    return max(e.body_end_us[u] for u in ids)-min(e.body_start_us[u] for u in ids)


def cuts(g,block):
    marker = "kda_fgb_splitk" if block=="kda" else "sfa_k14_split"
    middle = next(i for i,o in enumerate(g.ops) if marker in o.name)
    layer = g.ops[middle].layer
    first = next(i for i,o in enumerate(g.ops) if o.layer==layer and
                 ("k8_panelnz" if block=="kda" else "c8_cast_hidden") in o.name)
    last = next(i for i,o in enumerate(g.ops) if i>middle and o.layer==layer and
                "k8_panelnz" in o.name and o.output_shapes[0]==(8,6144))
    if not first<middle<last or (g.impl.rows,g.impl.context_rows,g.impl.tp)!=(8,8960,1):
        raise ValueError("reference boundary")
    return first,last


def scheduling(name,pred):
    timeline = pred["timeline"]
    def end(k):
        return timeline["0."+k]["end"]
    def start(k):
        return timeline["0."+k]["start"]
    def overlap(a,b):
        return max(0.,min(end(a),end(b))-max(start(a),start(b)))
    def lanes(k):
        return len(timeline["0."+k]["lanes"])
    if name=="kda":
        return dict(qkv_fb_gb_lanes=list(map(lanes,("K01","K07","K08"))),
                    qkv_fb_overlap_us=overlap("K01","K07"),qkv_gb_overlap_us=overlap("K01","K08"),
                    s0_proxy="K09-K13 decomposed state pipeline, not the native fused S0 kernel",
                    conv_gb_overlap_us=overlap("K09","K08"),state_publication_end_us=end("K15"))
    ends = dict(query=end("C05"),cache=end("C07"),indexer=end("C14"))
    return dict(qb_kv_li_index_lanes=list(map(lanes,("C04","C06","C12","C08"))),
                qb_kv_overlap_us=overlap("C04","C06"),ready_us=ends,limiter=max(ends,key=ends.get),
                sfa_first_body_us=start("C15.split"),k14_counters=pred["k14"],l2_hits=pred["L2_hits"],
                li_contract="fixed 8960 refresh prior, native early-return distribution not established")


def score(out):
    # Verify both complete seals before loading any reference topology.
    inputs = {name:read_sealed(out/name) for name in NAMES}
    replay = {name:restore(d) for name,d in inputs.items()}
    from mk_sim.v6 import evidence,frontends
    guard = evidence.SplitGuard()
    raw = evidence.RESULTS/"frozen_params.json"
    params = FrozenParams.from_payload(json.loads(raw.read_bytes())["payload"])
    if params.sha256!=SEAL:
        raise ValueError("parameter identity")
    g = frontends.lower(evidence.load_bundle("P9-B",guard))
    stock = frontends.lower(evidence.load_bundle("G0",guard))
    report = dict(source_plan=g.given_plan.source_sha256,source_graph=g.fingerprint,
                  params=SEAL,reads=guard.reads,holdout_timing_reads=guard.holdout_timing_reads,
                  boundary="cold isolated physical span, external tensors ready at zero, rank 0",
                  status="REFERENCE_NOT_COMPARABLE",blocks={})
    for name,d in inputs.items():
        p,e = replay[name]
        pred = d["nominal_prediction"]
        ref,contract = closed(g,*cuts(g,name))
        costs = engine.tile_costs(ref,params,stock)
        t = span(ref,params,costs)
        second = span(ref,params,costs)
        local = {}
        for arm,key in (("stock","stock_key"),("nominal","nominal_key"),("selected","selected")):
            graph = backend.prepare(rich.construction(NAMES[name],tuple(pred[key])))
            local[arm] = dict(full_us=backend.evaluate(graph).us,
                prequantized_us=span(closed(graph.graph,1,len(graph.costs)-1)[0],backend.params(),graph.costs[1:]))
        errors = [abs(t-second),abs(e.us-pred["span_us"])]
        errors.extend(abs(local[a]["full_us"]-pred[key]) for a,key in
                      (("stock","stock_us"),("nominal","nominal_us"),("selected","span_us")))
        if max(errors)>.001:
            raise ValueError("replay mismatch")
        report["blocks"][name] = dict(arms=local,reference_us=t,reference_cut=contract,
            scheduling=scheduling(name,pred),risk=d["uncertainty_prediction"]["vs_stock"],
            forbidden_reads=d["read_audit"]["forbidden_reads"],native_gap_pct=None,recovery_pct=None,
            improvement_pct=100*(1-e.us/pred["stock_us"]),replay_error_us=max(errors),
            reference_ops=[dict(symbol=o.name,tiling=o.tiling,source=c.source) for o,c in zip(ref.ops,costs)],
            prediction_seal=json.loads((out/name/"prediction_seal.json").read_bytes())["sha256"],
            reason="P9-B receives fused prequantized hidden input. Auxiliary prequantized replay excludes "
                   "local input quantization. Native state/indexer ABI parity and service calibration equivalence unproven.")
    write(out/"three_way.json",report)
    return report
