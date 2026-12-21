"""Produce reproducible, graph-bound artifacts. Never apply a queue."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean, pstdev
from time import perf_counter

from mk_sim.track4.problem import load
from . import OUT, PROFILE
from .capture import bind, digest, require
from .model import Model, measured, router
from .search import search, STRESS


def fit(a,s,obs):
    target = obs["body_us"]
    a.extra = 0
    zero = mean(a.coupled(s))
    require(zero < target, "nonpositive link residual")
    prev,x,y = 0,40,zero
    for _ in range(6):
        a.extra = x
        predicted = a.coupled(s)
        current = mean(predicted)
        if abs(current-target)<.001:
            break
        require(current!=y,"unidentifiable link")
        prev,x,y = x,x+(target-current)*(x-prev)/(current-y),current
    require(abs(current-target)<.01 and a.extra>=0, "fit failed")
    # Estimate only centered rank offsets on windows 1..13, check on 14..26.
    first = mean(r["first13_us"] for r in obs["ranks"])
    last = mean(r["last13_us"] for r in obs["ranks"])
    a.bias = [r["first13_us"]-first for r in obs["ranks"]]
    centered = [x-(r["last13_us"]-last) for x,r in zip(a.bias,obs["ranks"])]
    predicted = [y+x for y,x in zip(predicted,a.bias)]
    errors = [v-r["body_us"] for v,r in zip(predicted,obs["ranks"],strict=True)]
    return dict(observations=obs, model="Wave3.2 L0 + peer joins", ep8_raw_us=a.ep8,
                ep8_target_us=25102, scale=a.scale, physical=asdict(a.params),
                wake_per_lane_us=a.wake, zero_extra_us=zero, extra_us=a.extra,
                incremental_us=dict(send=.22*a.extra,receive=.18*a.extra,combine=.6*a.extra),
                stock_router_us=router(a.params,0,a.reduce),
                router16_us=router(a.params,16,a.reduce),router32_us=router(a.params,32,a.reduce),
                predicted_us=current,delta_ep8_us=current-25102,rank_prediction_us=predicted,
                residual_us=current-target,rank_error_us=errors,rank_rmse_us=mean(e*e for e in errors)**.5,
                first13_us=first,last13_us=last,rank_offset_us=a.bias,
                last13_centered_rmse_us=mean(x*x for x in centered)**.5,
                measured_rank_std_us=pstdev(r["body_us"] for r in obs["ranks"]),predicted_rank_std_us=pstdev(predicted))


def budget(clean, gain_us):
    return [clean-gain_us/1000-sync for sync in (2.7,2.4)]


def scenarios(a,stock,full,base,clean):
    rows = []
    def run(label,s,reference,**options):
        result = mean(a.coupled(s,**options))
        rows.append(dict(scenario=label, assumptions=options, pk_ms=result/1000,
                         incremental_gain_us=reference-result, gain_us=base-result,
                         clean_itl_ms=budget(clean,base-result)))
        return result
    for n in (0,16,32):
        run(f"router {n or 'stock'}",stock,base,shards=n)
    for n in (16,32,64):
        run(f"Combine {n}",stock,base,fast=n)
    run("Send+Receive hide 50%",stock,base,split=.25,net=.8)
    owner = run("full",full,base)
    for name,opts in [
            ("K2-16",dict(shards=16)),("K2-32",dict(shards=32)),
            ("Combine 16",dict(fast=16)),("Combine 64",dict(fast=64)),
            ("counter cap 8",dict(cap=8)),("FB/GB 1x",dict(fusion=1)),
            ("FB/GB 1.5x",dict(fusion=1.5)),("FB/GB 2x",dict(fusion=2)),
            ("Send early 50%",dict(early=.5))]:
        run("full + "+name,full,owner,**opts)
    common = dict(shards=16,fast=64)
    run("A · full + K2-16 + Combine64",full,owner,**common)
    run("B · A + cap8",full,owner,**common,cap=8)
    run("C · B + FB/GB1.5 + early50%",full,owner,**common,cap=8,fusion=1.5,early=.5)
    run("D · C retain Combine32",full,owner,shards=16,fast=32,cap=8,fusion=1.5,early=.5)
    return rows


def destination(path):
    path = path.resolve()
    require(path.is_relative_to(OUT.resolve()) and OUT.resolve()==OUT,"outside EP16 output root")
    return path


def main(argv=None):
    start = perf_counter()
    cli = argparse.ArgumentParser()
    cli.add_argument("command",choices=["optimize"])
    cli.add_argument("--physical-dir",type=Path,default=PROFILE/"w8-physical")
    cli.add_argument("--out-dir",type=Path,default=OUT)
    args = cli.parse_args(argv)
    root = destination(args.out_dir)
    folder = args.physical_dir.resolve()
    ref = load()
    observations = measured()
    clean = observations["clean"]["mean"]
    baseline = PROFILE/"w8-physical"
    p,q,mapping,indices = bind(baseline,ref)
    a = Model(ref,q,mapping,indices)
    stock = a.compile(q.stock)
    calibration = fit(a,stock,observations)
    calibration["training_graph"] = q.evidence["ranks"][0]["quotient_sha256"]
    if folder!=baseline.resolve():
        del a,q,stock
        p,q,mapping,indices = bind(folder,ref)
        a = Model(ref,q,mapping,indices)
        a.extra = calibration["extra_us"]
        a.bias = calibration["rank_offset_us"]
        stock = a.compile(q.stock)
    base = mean(a.coupled(stock))
    results,log,_ = search(p,a,stock)
    artifacts = {}
    plans = {}
    for label,(raw,proof,lanes) in results.items():
        name = f"candidate_ep16_baseline_{label}.plan"
        sched = a.compile(lanes)
        if label=="full":
            full = sched
        prediction = a.coupled(sched)
        proof.update(path=name,pk_ms=mean(prediction)/1000,rank_us=prediction,
                     gain_us=base-mean(prediction),clean_itl_ms=budget(clean,base-mean(prediction)))
        require(proof["gain_us"]>0,"coupled regression")
        artifacts[name] = raw
        plans[label] = proof
    rows = scenarios(a,stock,full,base,clean)
    rows.insert(7,dict(scenario="conservative",assumptions={},pk_ms=plans["conservative"]["pk_ms"],
                       incremental_gain_us=plans["conservative"]["gain_us"],gain_us=plans["conservative"]["gain_us"],
                       clean_itl_ms=plans["conservative"]["clean_itl_ms"]))
    receipt = dict(physical_dir=str(folder),op_count=len(q.ops),node_count=len(q.nodes),
                   queue_tiles=len(q.graph["queue_tiles"]),block_dim=q.cube,fast_tiles=a.fast,
                   shards=a.shards,stock_us=base,params_sha256=ref.receipts["params_sha256"],
                   planner=q.evidence,calibration=calibration,plans=plans,stress=STRESS,
                   search=log,counterfactuals=rows)
    for i,row in enumerate(mapping):
        row.update(tiles=len(q.by_op[i]),p9b_id=indices[i],reference_service_us=a.base[i])
    def encode(data):
        return (json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode()
    artifacts.update({"calibration.json":encode(calibration),"op_map.json":encode(mapping),
                      "counterfactuals.json":encode(rows)})
    from .report import report
    receipt["elapsed_s"] = perf_counter()-start
    artifacts["ep16_sim_opt_report.md"] = report(receipt).encode()
    receipt["sha256"] = {k:digest(v) for k,v in artifacts.items()}
    artifacts["MANIFEST.json"] = encode(receipt)
    root.mkdir(exist_ok=True,parents=True)
    for name,data in artifacts.items():
        path = destination(root/name)
        tmp = destination(root/(name+".tmp"))
        with tmp.open("xb") as stream:
            stream.write(data)
        tmp.replace(path)
        require(path.read_bytes()==data,"readback mismatch")
    print(f"Static EP16 complete in {perf_counter()-start:.2f}s, stock {base:.3f} us")
    import os
    if os.getenv("MK_SIM_ADVISE") == "1":
        from mk_sim.cli import legacy_advice
        legacy_advice("ep16", {"is_cross_node": True}, plans)
    for label,plan in plans.items():
        print(label,plan["label"],plan["pk_ms"],plan["sha256"])
