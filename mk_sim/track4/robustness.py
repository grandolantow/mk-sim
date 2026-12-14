"""Paired stress on modeled worker time. Traffic and routing remain identical."""
from dataclasses import replace
from random import Random
from math import ceil
from statistics import median
from mk_sim.v6 import engine

STATES = ("DISCOVERED","STATIC_VALID","MODEL_ROBUST","DEPLOYMENT_READY","SILICON_VERIFIED")
FACTORS = ("k11_qb","k11_other","kda_s0","mhc_reduce_mix","b8_combine","b8_combine_fast",
           "k16","index_prep","index_quant","index_projection","li")


def family(op):
    name = op.name
    if "k11_" in name:
        return "k11_qb" if op.input_shapes[0][-1] == 2048 else "k11_other"
    for key, token in (("kda_s0","kda_s0"),("mhc_reduce_mix","reduce_mix"),
                       ("b8_combine_fast","b8_combine_fast"),("b8_combine","b8_combine"),
                       ("k16","k16_"),("index_prep","prepare_weights"),("index_quant","indexer_quant"),
                       ("index_projection","matmul_lmheadA5"),("li","_li_m8_")):
        if token in name:
            return key


def scale(cost, factor):
    def pair(values):
        return tuple(x*factor for x in values) if values else values
    return replace(cost, compute_us=cost.compute_us*factor, serial_us=cost.serial_us*factor,
                   dependent_vector_us=cost.dependent_vector_us*factor,
                   side_envelope_us=pair(cost.side_envelope_us), aiv_net_us=pair(cost.aiv_net_us),
                   workers=tuple(scale(w,factor) for w in cost.workers))


def perturb(ctx, factors):
    return tuple(scale(cost, factors[key]) if (key:=family(op)) in factors else cost
                 for op,cost in zip(ctx.graph.ops,ctx.costs,strict=True))


def cases(seed, n=32):
    rng = Random(seed)
    for key in FACTORS:
        for factor in (.8,1.2):
            yield "R0", {key:factor}
    columns = {}
    for key in FACTORS:
        points = [.8+.4*(i+rng.random())/n for i in range(n)]
        rng.shuffle(points)
        columns[key] = points
    for i in range(n):
        yield "R1", {key:col[i] for key,col in columns.items()}


def paired_windows(base, trial):
    if [w["step"] for w in base] != [8,12,16,20]:
        raise ValueError("routing steps differ")
    return [dict(step=b["step"], baseline_rank_ms=b["rank_ms"], candidate_rank_ms=t["rank_ms"],
                 delta_us=(max(t["rank_ms"])-max(b["rank_ms"]))*1000)
            for b,t in zip(base,trial,strict=True)
            if _compatible(b,t)]


def _compatible(b,t):
    if b["step"] != t["step"] or len(t["rank_ms"]) != 8 or len(b["rank_ms"]) != 8:
        raise ValueError("unpaired routing windows")
    return True


def evaluate(ctx, plan, seed, nominal):
    original = ctx.graph.given_plan
    schedules = [engine.compile_schedule(ctx.graph, p) for p in (original, plan)]
    rows = {"R0":[], "R1":[]}
    for tier, factors in cases(seed):
        costs = perturb(ctx, factors)
        b,t = [ctx.run(p,costs=costs,schedule=s).rank_ms[0]
               for p,s in zip((original,plan),schedules)]
        rows[tier].append(dict(factors=factors, baseline_ms=b, candidate_ms=t, delta_us=(t-b)*1000))
    result = dict(seed=seed, nominal_us=nominal,
                  model="paired compute and serial service scaling, fixed memory, physical rates and route windows")
    for tier, tests in rows.items():
        ds = sorted(t["delta_us"] for t in tests)
        result[tier] = dict(cases=tests, count=len(ds), improvement_frequency=sum(d<0 for d in ds)/len(ds),
                            worst_delta_us=ds[-1], p95_delta_us=ds[ceil(.95*len(ds))-1],
                            median_delta_us=median(ds), worst_retention=ds[-1]/nominal if nominal<0 else None)
    stress = []
    for case in sorted(rows["R0"]+rows["R1"],key=lambda x:-x["delta_us"])[:2]:
        costs = perturb(ctx,case["factors"])
        windows = paired_windows(ctx.coupled(original,costs),ctx.coupled(plan,costs))
        stress.append(dict(single=case, windows=windows, worst_delta_us=max(w["delta_us"] for w in windows)))
    result["R2"] = stress
    result["robust"] = nominal<0 and all(result[t]["worst_delta_us"]<0 for t in rows) and all(
        r["worst_delta_us"]<0 for r in stress)
    return result
