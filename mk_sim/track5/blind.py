"""Parent input preparation, isolated search, freeze, and reference-free replay."""
from dataclasses import asdict,replace
from pathlib import Path
import json
import subprocess
import sys

from mk_sim.v6.cost_model import FrozenParams,TileCost
from . import backend,blocks,optimizers,rich,risk
from .blind_guard import approved,digest,seal,staged_payload,OUT
from .ir import Candidate,KernelChoice,Tile,Slice,TensorSpec,MacroGraph,MacroOp,EffectSpec
from .fitter import Observation

NAMES = {"kda":"B2_Rich","c8":"B3_Rich"}
FILES = ("macro_graph","catalog_selection","physical_graph","counter_proofs","workspace_proofs",
         "schedule","cost_model","nominal_prediction","uncertainty_prediction","read_audit","manifest")


def semantic(block):
    if block=="kda":
        names = "MXQuant QKV Beta FA GA FAQuant GAQuant FB GB Conv Factors Recurrent GateNorm Quant Output Publish".split()
        parents = [(),(0,),(0,),(0,),(0,),(3,),(4,),(5,),(6,),(1,),(9,2,7),(10,),(11,8),(12,),(13,),(9,11)]
    else:
        names = ("MXQuant QA RMSNorm Quant QB QueryAbsorb KV CacheScatter IdxQ IdxPrep IdxCache "
                 "IdxQuant LIScore LocalTopK Merge SFA ValueAbsorb OutQuant Output").split()
        parents = [(),(0,),(1,),(2,),(3,),(4,),(0,),(6,),(2,),(0,),(9,),(8,10),
                   (11,),(12,),(13,),(5,7,14),(15,),(16,),(17,)]
    return dict(block=block,sku="DT32",rows=8,hidden=6144,tp=1,context=8960,refresh=block=="c8",
                boundary="closed cold physical_body_span",quant="MXFP8/32",
                ops=[dict(id=i,name=n,after=list(a)) for i,(n,a) in enumerate(zip(names,parents,strict=True))])


def validate_semantics(c,macro):
    # Map implementation regions back to untiled semantic IDs, including the
    # joint FGB epilogue and the split/combine expansion.
    covers = {}
    seen = set()
    for op in c.macro.ops:
        i = int(op.id[3:5])
        ids = {"K02-04 joint":(2,3,4),"K05-06 epilogue":(5,6)}.get(op.kind,(i,))
        required = set(op.after)
        if op.kind=="combine":
            required.add(op.id.removesuffix("combine")+"split")
        if op.kind=="K05-06 epilogue":
            required.add("0.K02")
        if not required<=seen:
            raise ValueError("missing region input")
        for j in ids:
            if op.kind!="combine" and not all(covers[a] in required for a in macro["ops"][j]["after"]):
                raise ValueError("unproven semantic dependency")
            covers[j] = op.id
        seen.add(op.id)
    if sorted(covers)!=list(range(len(macro["ops"]))):
        raise ValueError("incomplete semantic coverage")
    return covers


def write(path,obj):
    path.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf8")


def stage(block,path,seed=53):
    path.mkdir(parents=True,exist_ok=True)
    families = ("kda_o","kda_qkv") if block=="kda" else ("c8_o","c8_q_b","c8_q_a","c8_kv_a")
    data = dict(macro=semantic(block),catalog=dict(zip(rich.FIELDS[NAMES[block]],rich.SIZES[NAMES[block]])),
                calibration=staged_payload("RECONSTRUCTION"),
                observations=[asdict(o) for o in blocks.observations() if o.name in families])
    f = path/"inputs.json"
    write(f,data)
    key = str(f.resolve())
    return dict(schema="track5_blind_manifest_v1",block=block,seed=seed,mode="RECONSTRUCTION",
                allowed_files=[key],allowed_sha256={key:digest(f.read_bytes())},
                allowed_data_fields={key:sorted(data)},forbidden_categories=["plans","reference","owners","counters"])


def scenario(p,stress):
    family,factor = stress
    costs = []
    for op,c in zip(p.graph.ops,p.costs):
        if family=="all" or family==op.name:
            costs.append(replace(c,workers=tuple(replace(w,compute_us=w.compute_us*factor,
                                                serial_us=w.serial_us*factor) for w in c.workers)))
        else:
            costs.append(c)
    return backend.evaluate(p,costs=costs).us


def promote(candidates,baseline,seed):
    families = sorted({op.name for op in candidates[baseline].graph.ops if op.name.startswith(("kda_","c8_"))})
    levels = [(f,v) for f in ["all"]+families for v in (.90,1.10)]
    bank = risk.generate_scenarios(seed,levels,64)
    scores = {k:{s:scenario(p,s) for s in levels} for k,p in candidates.items()}
    nominal = {k:backend.evaluate(p).us for k,p in candidates.items()}
    ordered = sorted(candidates,key=lambda k:(optimizers.distance(k,baseline),nominal[k],k))
    def compare(b,k):
        return risk.incremental_gate(nominal[b],nominal[k],[scores[k][s]-scores[b][s] for s in bank],
                                     [scores[k][s]-scores[b][s] for s in levels],optimizers.distance(k,b))
    chosen,audit = risk.select_incumbent(ordered,compare)
    return chosen,dict(gate=audit,vs_stock=compare(baseline,chosen),samples=bank,
                       stress_us=[(s,scores[chosen][s]) for s in levels],
                       uncertainty="discrete shared compute stresses, not measured confidence")


def diagnostics(p,e):
    c = p.physical.candidate
    r = e.result
    timeline = {}
    for i,o in enumerate(c.macro.ops):
        ids = [t.id for t in c.tiles if t.op_id==i]
        timeline[o.id] = dict(start=min(r.body_start_us[u] for u in ids),end=max(r.body_end_us[u] for u in ids),
                              lanes=sorted({p.schedule.owners[u][0] for u in ids}),tiles=len(ids))
    joins = []
    for j in p.physical.counters:
        if c.macro.ops[c.tiles[j.consumers[0]].op_id].kind=="combine":
            joins.append(dict(producers=[c.tiles[u].local_id for u in j.producers],
                              consumers=[c.tiles[u].local_id for u in j.consumers],
                              w_phys=max((w for _,w in p.schedule.wake_releases[j.id]),default=0)))
    return dict(timeline=timeline,k14=joins,keys=p.keys(),L2_hits=r.l2_hits,span_us=e.us,endpoint_us=e.endpoint_us)


def build(manifest):
    # Only called inside the guarded child. No reference reader is imported.
    receipts = []
    data = approved(manifest["allowed_files"][0],manifest,receipts)
    name = NAMES[manifest["block"]]
    if data["catalog"]!=dict(zip(rich.FIELDS[name],rich.SIZES[name])) or data["macro"]!=semantic(manifest["block"]):
        raise ValueError("input contract")
    cal = data["calibration"]
    if seal(cal["payload"])!=cal["payload_sha256"]:
        raise ValueError("parameter seal")
    params = FrozenParams.from_payload(cal["payload"])
    rows = tuple(Observation(**dict(o,shape=tuple(o["shape"]))) for o in data["observations"])
    backend.params = lambda:params
    blocks.observations = lambda:rows
    seed = manifest["seed"]
    search = rich.RichSearch(name,256)
    search.decoder = rich.construction
    # Use HEFT as the starting incumbent, then polish within one total budget.
    optimizers.search(search,"O1",seed)
    nominal = optimizers.search(search,"O4",seed)
    stock = search.domain[0]
    shortlist = sorted(search.data,key=lambda k:(search.data[k]["us"],k))[:6]
    prepared = {k:backend.prepare(rich.construction(name,k)) for k in dict.fromkeys([stock]+shortlist)}
    chosen,uncertainty = promote(prepared,stock,seed)
    p = prepared[chosen]
    e = backend.evaluate(p)
    c = p.physical.candidate
    coverage = validate_semantics(c,data["macro"])
    return dict(manifest=manifest,macro_graph=data["macro"],catalog_selection=dict(key=chosen,coverage=coverage,
                choices=list(map(asdict,c.choices))),physical_graph=asdict(c),
                counter_proofs=list(map(asdict,p.physical.counters)),
                workspace_proofs=dict(allocations=list(p.physical.allocations.items()),peak=p.physical.peak),
                schedule=c.lane_queues,cost_model=dict(calibration=cal,costs=list(map(asdict,p.costs)),ledger=p.ledger),
                nominal_prediction=dict(stock_us=search.data[stock]["us"],nominal_us=search.data[nominal]["us"],
                    nominal_key=nominal,stock_key=stock,selected=chosen,evals=len(search.data),**diagnostics(p,e)),
                uncertainty_prediction=uncertainty,read_audit=dict(receipts=receipts))


def construct(block,out=OUT/"mvp1",seed=53):
    path = out/block
    manifest = stage(block,path,seed)
    write(path/"manifest.json",manifest)
    with (path/"manifest.json").open("rb") as stdin,(path/"child.json").open("wb") as stdout:
        subprocess.run([sys.executable,"-I","-S","-B",str(Path(__file__).with_name("isolated.py"))],
                       stdin=stdin,stdout=stdout,check=True)
    result = json.loads((path/"child.json").read_bytes())
    for f in FILES:
        write(path/(f+".json"),result[f])
    hashes = {f:digest((path/(f+".json")).read_bytes()) for f in FILES+("inputs",)}
    write(path/"prediction_seal.json",dict(files=hashes,sha256=seal(hashes)))
    return result["nominal_prediction"]


def read_sealed(path):
    anchor = json.loads((path/"prediction_seal.json").read_bytes())
    if set(anchor["files"])!=set(FILES+("inputs",)) or seal(anchor["files"])!=anchor["sha256"]:
        raise ValueError("incomplete prediction seal")
    data = {}
    for name,sha in anchor["files"].items():
        raw = (path/(name+".json")).read_bytes()
        if digest(raw)!=sha:
            raise ValueError("changed prediction artifact "+name)
        data[name] = json.loads(raw)
    return data


def restore(d):
    def tup(x):
        return tuple(map(tup,x)) if isinstance(x,list) else x
    def fields(obj):
        return {k:tup(v) for k,v in obj.items()}
    raw = d["physical_graph"]
    m = raw["macro"]
    macro = MacroGraph(tuple(TensorSpec(**fields(x)) for x in m["tensors"]),
        tuple(MacroOp(**dict(fields(x),effects=tuple(EffectSpec(**e) for e in x["effects"]))) for x in m["ops"]),
        tuple(m["outputs"]),tuple(m["execution_contract"]))
    tiles = tuple(Tile(t["id"],t["op_id"],t["local_id"],t["role"],
                       tuple(Slice(**x) for x in t["reads"]),tuple(Slice(**x) for x in t["writes"]),
                       TileCost(**fields(t["cost"])) if t["cost"] else None) for t in raw["tiles"])
    c = Candidate(macro,tuple(KernelChoice(**x) for x in raw["choices"]),tiles,tup(raw["lane_queues"]),
                  raw["counter_policy"],raw["workspace_limit"],raw["reuse"])
    p = backend.prepare(c)
    if list(p.keys())!=d["nominal_prediction"]["keys"] or seal(list(map(asdict,p.costs)))!=seal(d["cost_model"]["costs"]):
        raise ValueError("replay contract changed")
    e = backend.evaluate(p)
    if abs(e.us-d["nominal_prediction"]["span_us"])>.001:
        raise ValueError("replay discrepancy")
    return p,e
