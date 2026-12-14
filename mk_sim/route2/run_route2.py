"""Local in-sample Route 2 calibration and pre-T6 decisions."""
import argparse
from dataclasses import replace
from mk_sim.a5_theory_v8.certificate import write_artifacts
from mk_sim.a5_theory_v8.measured_envelope import t5_receipts,shmem_envelope,delay_envelope,T5_PINS
from .comm import CalibrationV21,TICKETS,collision,delay_score
from .counters import pass13_audit
from .bus_physics import warm_bypass_penalty


def reports():
    _,_,b,c = t5_receipts()
    shmem = shmem_envelope(b)
    model = CalibrationV21()
    intra = dict(grade="M",scope="T5 primary MTE NBI in-sample",fit=model.score(shmem["primary"]),
                 hbm_ratio=float(shmem["hbm_ratio"]),intra_mte_hbm_read_coupling=0,
                 outstanding_window_B=524288,window_grade="E",ceiling=shmem["ceiling"],
                 sensitivity=[dict(coupling=k,fit=replace(model,intra_mte_hbm_read_coupling=k).score(shmem["primary"]))
                              for k in (-.02,.02)])
    calibration = dict(version="2.1",pins=T5_PINS,intra_node=intra,
                       inter_node=dict(grade="U",scenario_only=True,parameters=None),
                       delay=delay_score(delay_envelope(c)),delay_scope="reduced T5-C calibration",
                       direct_copy="excluded",actual_t6=None)
    policies = pass13_audit()
    audit = dict(version="2.1",rank=0,policies=policies,incumbent="Policy A",test="Policy E",
                 historical_E_delta_us=64.72,ledger_scope="64 B layout, no overlap, caps 12/16 extrapolated",
                 guaranteed_savings_us=0,actual_t6=None,tickets=TICKETS,fastquiet_credit_us=0,
                 C24=dict(before_tiles=2336,after_tiles=1752,intra_workers=7,inter_workers=16),
                 collision_A16_P7=collision(16,7),warm_bypass=warm_bypass_penalty(64<<20),
                 A_binary="OPEN",endpoint="paired 16-rank Clean Worker itl_enter_steady_2_plus_ms")
    return dict(route2_v21_t5_calibration=calibration,route2_v21_pre_t6_audit=audit)


def report_v22():
    from hashlib import sha256
    from pathlib import Path
    from statistics import mean
    from mk_sim.a5_theory_v8 import measured_envelope as evidence
    from . import counters,comm,bus_physics as bus
    from .capabilities import validate_storage_plan
    prior = sha256(Path(__file__).with_name("route2_t8_prior.json").read_bytes()).hexdigest()
    if prior!="62b040b57d74de04b554a41d12525be440b5e3942cb0d66a973d2d336d9eb4eb":
        raise ValueError("T8 prior drift")
    raw = evidence.t7_receipts()
    rows = counters.cohorts(tuple(evidence.receipts())[1],
                            evidence.counter_extension(raw["t7b_countercap_ext.json"]))
    fit = counters.refit(rows)
    counter = dict(model=fit,combined=counters.score_stages(rows,fit.stage_us),
                   t7=counters.score_stages(rows[16:],fit.stage_us),
                   loo=counters.leave_geometry_out(rows),pw_bank=counters.pw_bank(rows[16:]),
                   policies=pass13_audit(fit),guaranteed_savings_us=0,incumbent="Policy A")
    _,_,b,c = t5_receipts()
    t5 = shmem_envelope(b)
    model = comm.CalibrationV22()
    grid = comm.frontier_v22()
    errors = []
    for curve in grid.values():
        for size in sorted(curve)[1:-1]:
            reduced = {k:v for k,v in curve.items() if k!=size}
            errors.append(abs(comm.interpolate_time(reduced,size)[0]/curve[size][0]-1))
    winners = [[min(range(7,57,7),key=lambda a:model.shmem_rtt_us(n<<20,7,a,m))
                for n in (1,4,8,16)] for m in (0,1)]
    hccs = dict(optima=winners,interior_mape_pct=100*mean(errors),ceiling="unknown",
                points=[dict(mode=m,A=a,B=n,rtt_us=t,quiet_us=q)
                        for (m,a),curve in grid.items() for n,(t,q) in curve.items()],
                t5=model.score(t5["primary"]),delay=delay_score(delay_envelope(c)))
    anchors = [dict(mode=m,load=l,TBs=h,overlap=o,measured=s,predicted=comm.hbm_slowdown(m,l,h,o))
               for (m,l),points in comm.coupling_knots().items() for h,o,s in points]
    h = float(t5["logical_read_GBs"])/1000
    anchors.append(dict(mode=1,load="read",TBs=h,overlap=float(t5["min_overlap"]),
                        measured=float(t5["hbm_ratio"]),predicted=comm.hbm_slowdown(1,"read",h,1)))
    def delta(n):
        return bus.transition_time_us(n<<20,"dirty_write","default")-bus.transition_time_us(n<<20,"dirty_write","disable")
    l2 = dict(crossover_MiB=64-32*delta(64)/(delta(96)-delta(64)),grade="E",
              knots=evidence.cache_curve(raw["t7a_bypass_curve.json"])["deltas"],
              arms=[dict(bytes=n,previous=arm[0],policy=arm[1],median_us=t)
                    for n,table in bus.transition_table().items()
                    for arm,t in table.items() if isinstance(arm,tuple)])
    ub = evidence.ub_runtime(raw["t7c_ub_runtime.json"])
    ub["direct_valid"] = [validate_storage_plan(n,ub_mode="direct_localtensor_verified")["valid"]
                          for n in (262144,262145)]
    return dict(version="2.2",t7_pins=evidence.T7_PINS,t5_pins=T5_PINS,t2_pins=evidence.PINS,
                prior_sha256=prior,counter=counter,l2=l2,hccs=hccs,hbm=anchors,ub=ub,
                coupling_scope="External traffic scenario, independent local timeline")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    version = parser.add_mutually_exclusive_group(required=True)
    version.add_argument("--v21",action="store_true")
    version.add_argument("--v22",action="store_true")
    if parser.parse_args().v22:
        from mk_sim.a5_theory_v8.certificate import OUT83
        report = report_v22()
        write_artifacts({"route2_v22_t7_calibration":report},OUT83)
        print(report["counter"]["combined"])
        raise SystemExit(0)
    import json
    from hashlib import sha256
    from .joint_search import wave2_predictions,wave2_score
    from mk_sim.a5_theory_v8.certificate import OUT82
    data = reports()
    # Seal the complete prediction grid before opening either Wave 2 receipt.
    frozen = wave2_predictions()
    write_artifacts({"route2_qwen_crossmodel_predictions":frozen})
    snapshot = (OUT82/"route2_qwen_crossmodel_predictions.json").read_bytes()
    data["route2_qwen_crossmodel_bench"] = dict(
        predictions_sha256=sha256(snapshot).hexdigest(),
        **wave2_score(json.loads(snapshot),OUT82.parent/"t3_qwen_wave2"))
    write_artifacts(data)
    print(data["route2_v21_t5_calibration"]["intra_node"]["fit"])
