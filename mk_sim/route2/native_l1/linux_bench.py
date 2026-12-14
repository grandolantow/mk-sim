"""Run from the isolated benchmark directory with the verified input snapshot."""
from hashlib import sha256
import json
import os
from pathlib import Path
import pickle
import sys
import platform
import subprocess
from time import perf_counter as clock
from types import SimpleNamespace
from mk_sim.v6 import engine
from mk_sim.track4 import robustness


def inputs():
    if os.getenv("ASCEND_RT_VISIBLE_DEVICES")!="none" or not os.sched_getaffinity(0)<=set(range(64,80)):
        raise RuntimeError("expected CPU-only taskset 64-79")
    graph,params,costs,plans,raw = pickle.loads(Path("binding.pkl").read_bytes())
    hashes = []
    for plan,data in zip(plans,raw,strict=True):
        _,offsets,tiles = data.decode("ascii").splitlines()
        idx = list(map(int,offsets.split()))
        flat = tuple(map(int,tiles.split()))
        assert tuple(flat[i:j] for i,j in zip(idx,idx[1:]))==plan.lanes
        hashes.append(sha256(data).hexdigest())
    schedules = [engine.compile_schedule(graph,p) for p in plans]
    return SimpleNamespace(graph=graph,params=params,costs=costs,plans=plans,hashes=hashes,
                           windows=params.provenance["G1_route_windows"],schedules=schedules,
                           cases=list(robustness.cases(20261213)))


def reference(ctx):
    result = dict(hashes=ctx.hashes,steps=[w["step"] for w in ctx.windows],cases=ctx.cases,
                  input_sha256=sha256(Path("binding.pkl").read_bytes()).hexdigest())
    t = clock()
    coupled = []
    for plan,s in zip(ctx.plans,ctx.schedules):
        r = engine.simulate_windows(ctx.graph,plan,ctx.params,ctx.windows,schedule=s,costs=ctx.costs)
        coupled.append([v*1000 for w in r.windows for v in w["rank_ms"]])
    result.update(coupled=coupled,coupled_s=clock()-t)
    t = clock()
    stress = [[],[]]
    for tier,factors in ctx.cases:
        costs = robustness.perturb(ctx,factors)
        for i,(plan,s) in enumerate(zip(ctx.plans,ctx.schedules)):
            r = engine.simulate(ctx.graph,plan,ctx.params,schedule=s,costs=costs)
            stress[i].append(r.rank_ms[0]*1000)
    result.update(stress=stress,stress_s=clock()-t)
    Path("reference.json").write_text(json.dumps(result))
    print("v6 seconds",result["coupled_s"],result["stress_s"],result["hashes"])

def benchmark(ctx):
    from mk_sim.route2.native_l1_bridge import pack,PreparedNative,LIBRARY,prepare_windows_linux
    ref = json.loads(Path("reference.json").read_bytes())
    if (ctx.hashes!=ref["hashes"] or ref["input_sha256"]!=sha256(Path("binding.pkl").read_bytes()).hexdigest()
        or ref["cases"]!=[list(x) for x in ctx.cases]):
        raise ValueError("reference drift")
    result = dict(reference=ref,library_sha256=sha256(LIBRARY.read_bytes()).hexdigest(),
                  cpu=sorted(os.sched_getaffinity(0)),threads=os.getenv("OMP_NUM_THREADS"),
                  devices=os.getenv("ASCEND_RT_VISIBLE_DEVICES"),scope="same precompiled FIFO plans, us; separate one-time marshaling and resident batch including edge replacement")
    result.update(machine=platform.machine(),host=platform.node(),python=platform.python_version(),
                  gcc=subprocess.check_output(["g++","-dumpfullversion"],text=True).strip(),
                  source_sha256={f.name:sha256(f.read_bytes()).hexdigest() for f in
                                 (LIBRARY.with_name("route2_l1.cpp"),LIBRARY.with_name("build_linux.sh"),
                                  LIBRARY.parent.parent/"native_l1_bridge.py",Path(__file__),Path(engine.__file__))})
    def encode(i,w=None):
        return pack(ctx.graph,ctx.plans[i],ctx.params,ctx.costs,w,schedule=ctx.schedules[i])
    start = clock()
    edges = [encode(i) for i in range(2)]
    result["single_pack_s"] = clock()-start
    start = clock()
    windows = prepare_windows_linux(ctx.graph,ctx.plans[0],ctx.params,ctx.costs,ctx.windows,ctx.schedules[0])
    result["window_pack_s"] = clock()-start
    for physics in ["frozen_v6","calibrated_v2"]:
        t = clock()
        handles = [PreparedNative(b,ctx.graph,ctx.schedules[0],physics) for b in windows]
        row = result[physics] = dict(coupled_init_s=clock()-t)
        t = clock()
        single = PreparedNative(edges[0],ctx.graph,ctx.schedules[0],physics)
        single.update_tile_costs(edges[0])
        row["stress_init_s"] = clock()-t
        for name in ("coupled","stress"):
            actual = []
            t = clock()
            for edge in edges:
                if name=="coupled":
                    for h in handles:
                        h.update_edges(edge)
                    actual.append(PreparedNative.eval_coupled_batch(handles))
                else:
                    single.update_edges(edge)
                    actual.append(single.eval_stress_batch(ctx.cases))
            elapsed = clock()-t
            errors = [[abs(x-y) for x,y in zip(a,b,strict=True)] for a,b in zip(actual,ref[name],strict=True)]
            worst = max(map(max,errors))
            row[name] = dict(native_us=actual,seconds=elapsed,speedup=ref[name+"_s"]/elapsed,
                             max_abs_vs_v6_us=worst,comparisons=sum(map(len,errors)))
            cold = elapsed+result["single_pack_s"]+row[name+"_init_s"]
            if name=="coupled":
                cold += result["window_pack_s"]
            row[name].update(end_to_end_s=cold,end_to_end_speedup=ref[name+"_s"]/cold)
            print(physics,name,elapsed,ref[name+"_s"]/elapsed,worst,cold,ref[name+"_s"]/cold,flush=True)
        for h in handles+[single]:
            h.close()
    Path("linux_cpp_l1_benchmark.json").write_text(json.dumps(result,indent=2)+"\n")
    for k in ("coupled","stress"):
        assert result["frozen_v6"][k]["max_abs_vs_v6_us"]<.01
        assert result["frozen_v6"][k]["end_to_end_speedup"]>=10


if __name__=="__main__":
    ctx = inputs()
    if "--reference" in sys.argv:
        reference(ctx)
    benchmark(ctx)
