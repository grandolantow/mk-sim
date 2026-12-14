"""CPU-only Track 4 differential benchmark."""
import argparse
import json
from time import perf_counter

from mk_sim.route2.fast_eval import Prepared, candidate, parallel_stress, quotient
from mk_sim.track4 import evidence, problem, robustness

OUT = evidence.ev.ROOT / "outputs/overnight-20261213/t0_cpu"


def timed(fn):
    start = perf_counter()
    return fn(), perf_counter()-start


def comparison(before, after, errors):
    error = max(errors)*1000
    if not error < 1e-6:
        raise ValueError(error)
    return dict(before_s=before, after_s=after, speedup=before/after, max_abs_us=error)


def bench():
    ctx, load_s = timed(problem.load)
    plan = candidate(ctx, evidence.OUT / "candidate_track4_best.plan")
    pair, prepare_s = timed(lambda: tuple(Prepared(ctx, p) for p in (ctx.graph.given_plan, plan)))
    proof, proof_s = timed(lambda: quotient(ctx, plan))
    if set(proof["hashes"]) != {pair[1].digest} or pair[0].digest != evidence.PLAN:
        raise ValueError("render drift")
    windows = ctx.params.provenance["G1_route_windows"]
    base, a = timed(lambda: ctx.coupled(plan))
    fast, b = timed(lambda: pair[1].coupled(windows))
    coupled = comparison(a,b,[abs(x-y) for u,v in zip(base, fast, strict=True)
                              for x,y in zip(u["rank_ms"],v["rank_ms"],strict=True)])
    coupled.update(windows=fast)
    print("coupled", a,b, flush=True)
    cases = list(robustness.cases(20261213))

    def serial():
        results = []
        for _, factors in cases:
            costs = robustness.perturb(ctx, factors)
            results.append([ctx.run(s.plan, costs=costs, schedule=s.schedule).rank_ms[0] for s in pair])
        return results

    ref,a = timed(serial)
    rows,b = timed(lambda: parallel_stress(pair, cases))
    stress = comparison(a,b,[abs(x-v[k]) for u,v in zip(ref,rows,strict=True)
                             for x,k in zip(u,("baseline_ms","candidate_ms"))])
    stress.update(seed=20261213, workers=3, cases=rows)
    payload = dict(load_s=load_s, prepare_s=prepare_s, quotient_s=proof_s, quotient=proof,
                   plans=[s.digest for s in pair], coupled=coupled, robustness=stress,
                   scope="Track4 best G1 vs prepared latency only. R0/R1 paired prepared schedules, pool startup included. No R2.")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"route2_speed_benchmark.json").write_text(json.dumps(payload,indent=2)+"\n",encoding="utf8")
    print("stress",a,b)


def rw_phase_report():
    from mk_sim.route2.joint_search import rw_phase_gate, rw_phase_move, qwen
    from mk_sim.route2.incremental_l0 import IncrementalL0
    ctx = problem.load()
    state = IncrementalL0(ctx.graph,ctx.graph.given_plan,ctx.params,ctx.costs)
    capacity = ctx.params.boundary["l2_bytes"]
    info = rw_phase_gate(ctx.graph,ctx.costs,capacity)
    info["before_us"] = state.latency_us
    info["move"] = rw_phase_move(state,ctx.costs,capacity)
    ref = ctx.run(state.plan(),"L0")
    if state.finish!=ref.finish_us:
        raise ValueError("rw_phase L0 drift")
    info["after_us"] = state.latency_us
    info["scope"] = "Acyclic local proposal. Exposure proxy only, not a deployment recommendation."
    return dict(p9b=info,qwen=qwen(),L2_bytes=capacity)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["bench","bench-inc-l0","joint-qwen","rw-phase"])
    command = parser.parse_args().command
    if command=="rw-phase":
        dest = OUT.parent/"t0_v81"
        dest.mkdir(parents=True,exist_ok=True)
        (dest/"rw_phase.json").write_text(json.dumps(rw_phase_report(),indent=2)+"\n",encoding="utf8")
    elif command=="bench":
        bench()
    else:
        if command=="joint-qwen":
            from mk_sim.route2.joint_search import qwen
            payload = qwen()
            name = "route2_joint_qwen"
        else:
            from mk_sim.route2.incremental_l0 import benchmark
            payload = benchmark()
            name = "route2_incremental_l0"
        OUT.mkdir(parents=True,exist_ok=True)
        path = OUT/(name+".json")
        path.write_text(json.dumps(payload,indent=2)+"\n",encoding="utf8")
        print(path)
