"""Track 5 CLI. All outputs stay beneath the Track 5 run directory."""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from mk_sim.track5 import benchmark as bench, fitter, risk
from mk_sim.track5.blind_guard import OUT,SEAL,seal
from mk_sim.track5.backend import params


def save(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def isolated(job):
    # File-based handoff also works on hosts with restricted named pipes.
    n,budget,seeds,algorithms,wall,out = job
    path = out/"instances"/n
    command = [sys.executable,"-B","-S",__file__,"benchmark","--out",str(path),
               "--instances",n,"--budget-evals",str(budget),"--seeds",",".join(map(str,seeds)),
               "--algorithms",",".join(algorithms)]
    if wall:
        command.extend(["--wall",str(wall)])
    subprocess.run(command,check=True,stdout=subprocess.DEVNULL)
    obj = json.loads((path/"benchmark_shootout.json").read_bytes())
    return n,obj["instances"][n],obj["runs"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command",choices=("inventory","fit","benchmark","sweep","verify","replay",
                    "rich","construct","score-blind","analyze","export-blade"))
    ap.add_argument("--block",choices=("kda","c8","all"),default="all")
    ap.add_argument("--mode",choices=("reconstruction",),default="reconstruction")
    ap.add_argument("--sku",choices=("DT32",),default="DT32")
    ap.add_argument("--seed",type=int,default=53)
    ap.add_argument("--instances",default="all")
    ap.add_argument("--algorithms",default="all")
    ap.add_argument("--seeds",default="11,23,37,53,71")
    ap.add_argument("--budget-evals",type=int,default=256)
    ap.add_argument("--wall",type=float)
    ap.add_argument("--workers",type=int,default=1)
    ap.add_argument("--out",type=Path,default=OUT)
    ap.add_argument("--budget",type=int,default=8)
    ap.add_argument("--protocol",default="loso,loto,active")
    args = ap.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(OUT.resolve()):
        ap.error("outside Stage A output root")
    out.mkdir(parents=True,exist_ok=True)
    if args.command=="rich":
        from mk_sim.track5.rich import shoot
        shoot(out,args.workers)
    elif args.command in ("construct","score-blind","analyze","export-blade"):
        from mk_sim.track5 import blind
        if out==OUT.resolve():
            out = out/"mvp1"
        if args.command=="score-blind":
            from mk_sim.track5.reference import score
            result = score(out)
            print(result["status"],{b:v["reference_us"] for b,v in result["blocks"].items()})
            return
        for block in blind.NAMES if args.block=="all" else [args.block]:
            if args.command=="construct":
                prediction = blind.construct(block,out,args.seed)
                print(block,prediction["span_us"])
                continue
            p,e = blind.restore(blind.read_sealed(out/block))
            if args.command=="analyze":
                from mk_sim.track5.bottleneck import analyze_graph
                brief = analyze_graph(p,e,args.sku)
                save(out/(block+"_bottleneck_brief.json"),brief)
                print(block,brief["top_five"])
            else:
                from mk_sim.track5.blade import recipe,reconcile
                obj = recipe(p)
                obj["reconciliation"] = reconcile(p,json.loads(json.dumps(obj)))
                if not obj["reconciliation"]["structural_match"]:
                    raise ValueError("structural mismatch")
                save(out/(block+"_blade_recipe.json"),obj)
                print(block,obj["status"])
    elif args.command=="replay":
        from mk_sim.track5.verification import replay
        result = replay(out/"benchmark_shootout.json")
        save(out/"replay.json",result)
        print({k:v for k,v in result.items() if k!="instances"})
    elif args.command=="verify":
        from mk_sim.track5.verification import report
        result = report()
        save(out/"checkpoint_proofs.json",result)
        for name in ("B1","B2","B3","B4"):
            print(name,result[name]["span_us"],result[name]["runtime"])
    elif args.command=="inventory":
        save(out/"inventory.json",fitter.load_observations()[1])
    elif args.command=="fit":
        report = fitter.report()
        save(out/"fitter_ci.json",report)
        print(report["loso"]["pooled"],report["loto"]["pooled"],report["active"]["combined"]["reduction_pct"])
    elif args.command=="sweep":
        rows = [o for o in fitter.load_observations()[0] if o.kind=="GEMM"]
        model = fitter.tuned(rows)
        batch = fitter.select_experiments(model,rows,args.budget)
        save(out/"sweep.json",dict(mode="repeat measured configurations",points=[o.identity for o in batch]))
    else:
        names = bench.NAMES if args.instances=="all" else args.instances.split(",")
        algorithms = bench.ALGORITHMS if args.algorithms=="all" else args.algorithms.split(",")
        seeds = tuple(map(int,args.seeds.split(",")))
        jobs = [(n,args.budget_evals,seeds,algorithms,args.wall) for n in names]
        start = perf_counter()
        report = dict(schema="track5_shootout_v1",calibration=SEAL,sanitized=seal(params().payload()),
                      budget=args.budget_evals,workers=args.workers,seeds=seeds,wall_limit=args.wall,
                      historical=risk.historical(),instances={},runs=[])
        if not set(names)<=set(bench.NAMES) or not set(algorithms)<=set(bench.ALGORITHMS):
            ap.error("unknown instance or algorithm")
        if args.workers>1:
            for name in names:
                path = out/"instances"/name
                if not path.resolve().is_relative_to(out):
                    ap.error("unsafe per-instance path")
                path.mkdir(parents=True,exist_ok=True)
        with ThreadPoolExecutor(args.workers) as pool:
            results = pool.map(isolated,[j+(out,) for j in jobs]) if args.workers>1 else map(bench.shoot,jobs)
            for n,meta,runs in results:
                print(n,len(runs),meta["ref_us"],flush=True)
                report["instances"][n] = meta
                report["runs"].extend(runs)
        report["elapsed_s"] = perf_counter()-start
        report["leaderboard"] = bench.leaderboard(report["runs"])
        save(out/"benchmark_shootout.json",report)
        md = bench.markdown(report)
        (out/"benchmark_shootout.md").write_text(md,encoding="utf-8")
        print(md)


if __name__=="__main__":
    main()
