"""The only physical timing path. Compiled schedules are independent of service perturbations."""
from dataclasses import dataclass, replace
from functools import lru_cache
from math import isfinite
from mk_sim.v6 import engine
from mk_sim.v6.ir import CSR, GraphIR, ImplementationSpec, OpSpec, SchedulePlan
from .blind_guard import calibration, digest, seal, SEAL
from .compiler import validate

params = lru_cache(None)(calibration)


def spec(op,k):
    name = k.implementation
    base = OpSpec(op.kind,name,None,(),(),k.layout,(k.tile_count,k.role),name,name,op.id,0)
    if not name.startswith("glm53_10t_sfa_k14_"):
        return base
    split = name.endswith("split4")
    if (name not in ("glm53_10t_sfa_k14_split4","glm53_10t_sfa_k14_combine4")
            or k.tile_count != 32 or k.role != ("MIX" if split else "AIV")
            or k.layout != "ND" or k.active_workers!=32):
        raise ValueError("unmatched anchor")
    q,cache,p = (8,1,64,512),(2049,128,1,528),(8,4,32896)
    return replace(base, family="sfa", shape=(q,cache,cache,p) if split else (p,q),
                   dtype=("torch.bfloat16","torch.uint8","torch.uint8","torch.float32")
                   if split else ("torch.float32","torch.bfloat16"),
                   input_count=3 if split else 1, traffic_bytes=8*2048*528 if split else 0,
                   sfa_geometry=(8,64,512,512,2048,528) if split else ())


def lower_v6(pg):
    c = pg.candidate
    ops = tuple(spec(o,k) for o,k in zip(c.macro.ops,c.choices))
    rows = [[] for _ in range(len(c.tiles)+len(pg.counters))]
    wakes = set()
    for j in pg.counters:
        for p in j.producers:
            rows[p].append(j.id)
        rows[j.id].extend(j.consumers)
        wakes.update((j.id,v) for v in j.consumers)
    key = digest(repr((c.macro,c.choices,pg.counters,pg.accesses)).encode())
    plan = SchedulePlan(key,c.lane_queues,32,"track5")
    r,h,tp,context = c.macro.execution_contract
    impl = ImplementationSpec("Track5",1,r,tp,1,h,"MXFP8",context,(0,0),(),"physical span",1)
    joins = (-1,)*len(pg.counters)
    return GraphIR(impl,key,ops,tuple(t.op_id for t in c.tiles)+joins,
                   tuple(t.local_id for t in c.tiles)+joins,CSR.from_rows(rows),
                   frozenset(wakes),plan,plan,memory_accesses=pg.accesses)


@lru_cache(None)
def anchor(op,impl):
    from types import SimpleNamespace
    if op.family != "sfa" or not op.name.startswith("glm53_10t_sfa_k14_"):
        raise ValueError("missing explicit service")
    return engine.tile_costs(SimpleNamespace(ops=(op,),impl=impl),params())[0]


def build_costs(pg,g):
    costs, ledger = [], []
    offset = 0
    for op in g.ops:
        workers = []
        for j in range(op.tiling[0]):
            u = offset+j
            cost = pg.candidate.tiles[u].cost
            if cost is None:
                t = pg.candidate.tiles[u]
                partial = t.writes if op.tiling[1]=="MIX" else t.reads
                expected = ([(j*131584,(j+1)*131584)] if op.tiling[1]=="MIX" else
                            [((4*(j//4)+s)*131584+(j%4)*32896,
                              (4*(j//4)+s)*131584+(j%4+1)*32896) for s in range(4)])
                if [(x.start,x.stop) for x in partial]!=expected:
                    raise ValueError("unsupported anchor slices")
                base = anchor(op,g.impl)
                cost = base.workers[j] if base.workers else base
            access = pg.accesses.get(u,())
            tracked = sum(a.nbytes for a in access if a.direction=="read")
            installs = sum(a.nbytes for a in access if a.direction=="write")
            writes = cost.write_bytes_by_tile[j] if cost.write_bytes_by_tile else cost.write_bytes
            reads = cost.logical_bytes or cost.miss_bytes
            if op.name == "glm53_10t_sfa_k14_combine4":
                reads = 4*32896
            if (not all(isfinite(x) and x>=0 for x in (reads,writes,cost.compute_us,cost.serial_us,cost.miss_bytes))
                    or not isfinite(cost.bandwidth) or cost.bandwidth <= 0 or installs>writes or tracked>reads
                    or max(cost.miss_bytes,tracked)!=reads or cost.workers):
                raise ValueError("unexplained service or byte discrepancy")
            ledger.append((reads,tracked,reads-tracked,writes,installs))
            workers.append(cost)
        costs.append(replace(workers[0],workers=tuple(workers)))
        offset += len(workers)
    return tuple(costs), tuple(ledger)


@dataclass
class Prepared:
    physical: object
    graph: GraphIR
    schedule: object
    costs: tuple
    ledger: tuple

    def keys(self,fidelity="L1",scenario="nominal",window=(),costs=None):
        graph = self.graph.fingerprint
        plan = seal([graph,self.graph.given_plan.lanes])
        cost = seal([graph,SEAL,repr(costs if costs is not None else self.costs),scenario])
        return graph,plan,cost,seal([graph,plan,cost,fidelity,window])


def prepare(c):
    pg = validate(c)
    g = lower_v6(pg)
    costs, ledger = build_costs(pg,g)
    return Prepared(pg,g,engine.compile_schedule(g,g.given_plan),costs,ledger)


@dataclass
class Evaluation:
    us: float
    endpoint_us: float
    result: object


def evaluate(p, fidelity="L1", costs=None):
    if not isinstance(p,Prepared):
        p = prepare(p)
    g = p.graph
    if costs is not None:
        if len(costs)!=len(g.ops) or any(len(k.workers)!=o.tiling[0] for k,o in zip(costs,g.ops)):
            raise ValueError("worker cardinality")
        for a,b in zip(costs,p.costs):
            if a is b:
                continue
            for w,ref in zip(a.workers,b.workers):
                if (not all(isfinite(v) and v>=0 for v in (w.compute_us,w.serial_us,w.dependent_vector_us))
                        or (w.miss_bytes,w.logical_bytes,w.write_bytes,w.write_bytes_by_tile,w.bandwidth)
                        !=(ref.miss_bytes,ref.logical_bytes,ref.write_bytes,ref.write_bytes_by_tile,ref.bandwidth)):
                    raise ValueError("scenario changes traffic or invalid service")
    r = engine.simulate(g,g.given_plan,params(),fidelity,schedule=p.schedule,
                        costs=p.costs if costs is None else costs)
    n = len(p.physical.candidate.tiles)
    span = max(r.body_end_us[:n])-min(r.body_start_us[:n])
    if not isfinite(span) or span<=0:
        raise ValueError("invalid duration")
    return Evaluation(span,r.rank_ms[0]*1000,r)


def evaluate_windows(p,windows):
    return engine.simulate_windows(p.graph,p.graph.given_plan,params(),windows,
                                   schedule=p.schedule,costs=p.costs)
