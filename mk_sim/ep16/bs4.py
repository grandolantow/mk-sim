"""Analytical EP16 verify roofline, independent of capture files and measured ITL.

Run python -B -m mk_sim.ep16.bs4 from mk-sim. Per-peer links operate in
parallel. B8 covers dispatch only. Raw mk1255 directory calibration also emits an end-to-end scenario.
The bound is for modeled resources only, with perfect overlap between them.
"""
import argparse
import json
import math
import csv
from pathlib import Path
from statistics import median

from mk_sim.v6.cost_model import BOUNDARY, HCCS_BYTES_PER_US, HCCS_RTT_US, PhysicalParams
from .model import remote


def calibrate(stream, *, csv_format=False):
    """Read one rank's mk1158 BS1 kernel_details.csv or Chrome trace (us).

    Use the same long-kernel classifier as ep16.silicon. Short main launches
    may be S0, so never add them to the target or fit them as target graphs.
    """
    if csv_format:
        samples = [float(r[9]) for r in csv.reader(stream)
                   if len(r) >= 10 and r[4].strip() == "pk_static_main_0"]
    else:
        data = json.load(stream)
        events = data["traceEvents"] if isinstance(data, dict) else data
        devices = {e["pid"] for e in events if e.get("name") == "process_name"
                   and e.get("args", {}).get("name") == "Ascend Hardware"}
        if len(devices) > 1:
            raise ValueError("supply one BS1 rank at a time")
        samples = [float(e["dur"]) for e in events if e.get("ph") == "X"
                   and e.get("name") == "pk_static_main_0"
                   and (not devices or e.get("pid") in devices)]
    long = [x for x in samples if math.isfinite(x) and x > 10000]
    if not long:
        raise ValueError("no BS1 pk_static_main_0 target over 10 ms")
    return median(long)


def forecast(trace, a, b, physical, skew):
    """Allocate the fused target by service priors, then scale work by family.

    Only total W8 device time is identifiable. Scenario coefficients are
    explicit hypotheses, never per-operator measurements or fitted speedups.
    """
    bs1 = trace["clean_estimate_ms"]
    hbm = physical.read_bytes_per_us
    serial = BOUNDARY["unmeasured_serial_us"]
    # Units below are microseconds before normalization.
    def services(rows, phase, chunks):
        lanes = rows / 8
        launches = phase["launches"]
        experts = max(75*7*3*6144*4096/2/hbm,
                      75*rows*16*skew*2*3*6144*4096/(32*BOUNDARY["grouped_effective_flops_per_core_us"]))
        # Extra chunks each repeat receive, two GEMMs and scatter setup.
        return {
            "KDA": lanes*59*(2*64*128**2*4/hbm + 8*serial["kda_state"]),
            "C8_SMLA_LI": (phase["li_bytes"]+phase["sfa_bytes"])/launches/hbm
                          + lanes*19*8*(serial["sfa"]+serial["indexer"]),
            "K8_K13": (59*6144*32768 + 19*6144**2 + 75*3*4096*6144)/hbm
                      * (1 + (lanes-1)*0.10),
            "K2": 75*(physical.prolog_us + physical.bf16_k512_us + lanes*serial["router"]),
            "B8": phase["b8_us"]/launches + 75*(phase["max_peer_us"]
                  + rows*6144*2/HCCS_BYTES_PER_US + 2*chunks*physical.prolog_us),
            "W13_W2": experts + 75*2*chunks*physical.prolog_us,
            "LM_head": max(154880*6144*2/hbm, 2*rows*154880*6144/(32*BOUNDARY["cube_bf16_flops_per_core_us"])),
            "mHC_norm_misc": 78*4*serial["mhc"]*lanes,
        }

    base = services(8,a,1)
    fit = bs1["target"]/sum(base.values())
    families = {k:v*fit for k,v in base.items()}
    def estimate(phase, chunks, lane_factor=1., draft_factor=2., host_factor=1.):
        launches = phase["launches"]
        costs = {k:v*fit*launches for k,v in services(32//launches,phase,chunks).items()}
        for name in ("KDA","C8_SMLA_LI","mHC_norm_misc"):
            costs[name] *= lane_factor
        target = sum(costs.values())
        costs.update(draft=draft_factor*bs1["draft"], sampler_commit=4*bs1["pre_draft"],
                     residual=host_factor*bs1["residual"], s0=phase["s0_us"]/1000,
                     c8_copy=2*phase["c8_import_bytes"]/hbm/1000)
        return dict(target_ms=target, components_ms=costs, step_itl_ms=sum(costs.values()))

    replay, native = estimate(a,1), estimate(b,7)
    c = native["components_ms"]
    # Independent what-if deltas. Never stack changes that touch the same work.
    levers = {
        "coalesce_7_to_3_if_capacity_allows": native["step_itl_ms"]-estimate(b,3)["step_itl_ms"],
        "W13_W2_10pct": .10*c["W13_W2"],
        "B8_tiles_10pct": .10*c["B8"],
        "direct_stage_25pct_residual": .25*c["residual"],
        "overlap_S0_with_draft": min(c["s0"],c["draft"]),
        "draft_15pct": .15*c["draft"],
    }
    return dict(bs1_family_prior_ms=families, replay4x8=replay, w32=native,
                w32_sensitivity_ms=dict(optimistic=estimate(b,7,.75,1.5,.75)["step_itl_ms"],
                                        adverse=estimate(b,7,1.25,4,2)["step_itl_ms"]),
                independent_savings_ms=dict(sorted(levers.items(),key=lambda item:-item[1])))


def compare(*, context=254*1024, shared_prefix=29*8960, l2_reuse=1.0,
            zipf=0.0, rdma_gbps=200.0, latency_us=2.0, dense_bytes=0,
            accepted=4, dma_setup_us=0.05, c8_warm=True, s0=True,
            calibrate_from_profile=None, physical=PhysicalParams()):
    """Zipf exponent over destination ranks. Zero gives uniform top-16 traffic.

    dense_bytes optionally supplies non-expert MXFP8 weight bytes per pass.
    Seven local experts each read three packed FP4 6144 x 4096 matrices.
    Assume 32 cube cores and repeated cold weight reads across replays.
    """
    if (not 0 <= shared_prefix <= context or context <= 0 or not 0 <= l2_reuse <= 1
            or not 0 <= zipf <= 2 or not math.isfinite(rdma_gbps) or rdma_gbps <= 0
            or not math.isfinite(latency_us) or latency_us < 0 or dense_bytes < 0):
        raise ValueError("invalid EP16 context, reuse, traffic or routing parameters")
    if (type(accepted) is not int or not 1 <= accepted <= 8
            or not math.isfinite(dma_setup_us) or dma_setup_us < 0):
        raise ValueError("invalid acceptance or DMA startup")
    weights = [rank**(-zipf) for rank in range(1, 17)]
    skew = min(7.0, 16 / sum(weights))  # distinct top-k limits a destination to seven
    # LI consumes one 128-byte FP8 key and FP32 scale per closed Pool4 group.
    pool = context // 4
    shared = min(shared_prefix // 4, BOUNDARY["l2_bytes"] // 132)
    sfa_bytes = 32 * 19 * min(context, 2051) * 528
    expert_elements = 3 * 6144 * 4096
    expert_bytes = 75 * 7 * expert_elements // 2
    hbm = physical.read_bytes_per_us

    # 19 layers, 528 B MLA + one 132 B index entry per four tokens.
    # Only full scheduler blocks are shared. Cold startup pays one prefix fill.
    sealed = shared_prefix // 8960 * 8960
    prefix_bytes = 19 * (528*sealed + 132*(sealed//4))
    full = 19 * (528*context + 132*pool)
    imports = 4*(full-prefix_bytes) + (0 if c8_warm else prefix_bytes)
    heads = 4 * 59 * 64
    factors = heads * 8 * 3 * 128 * 4
    conv = 4 * 59 * 8 * 24576 * 2
    # Read and write one FP32 state. Detached factors and conv are copied
    # out, then factors are restored to the captured input before replay.
    replay_bytes = (2*heads*128**2*4 + factors*accepted//8 + 4*factors
                    + 2*conv + 2*conv*3//8) if s0 else 0
    replay_ops = 3*heads*128**2*accepted if s0 else 0
    replay_us = max(replay_bytes/hbm, replay_ops/(64*BOUNDARY["vector_effective_flops_per_core_us"]))
    trace = None
    profile_us = None
    if calibrate_from_profile is not None:
        path = Path(calibrate_from_profile)
        if path.is_dir():
            from .mk1255 import profile
            trace = profile(path)
            profile_us = 1000*trace["central_ms"]["target"]
        else:
            with path.open(encoding="utf-8-sig") as stream:
                profile_us = calibrate(stream, csv_format=path.suffix.lower() == ".csv")

    def phase(launches):
        rows = 32 // launches
        packet = 1408 + rows * 3264
        peak = math.ceil(rows * 16 * skew)
        li_bytes = math.ceil((4*pool - (4-launches)*shared*l2_reuse) * 132 * 19)
        # Each rank sends one fixed-width packet per peer. The slowest
        # incoming peer gates receive. Expert work scales with routed rows.
        def transfer(peer):
            if remote(0, peer):
                return latency_us + packet / (rdma_gbps * 125)
            return HCCS_RTT_US + packet / HCCS_BYTES_PER_US

        peer_us = max(map(transfer, range(1, 16)))
        # W32 sends a separate header and up to four eight-row DMAs.
        chunks = 1 if launches == 4 else 1 + math.ceil(rows/8)
        b8_us = launches * 75 * (peer_us + (chunks-1)*dma_setup_us)
        hbm_us = (li_bytes + sfa_bytes + launches*(expert_bytes + dense_bytes)) / hbm
        expert_flops = launches * peak * 75 * 2 * expert_elements
        cube_us = (expert_flops / BOUNDARY["grouped_effective_flops_per_core_us"]
                   + 64 * dense_bytes / BOUNDARY["cube_fp8_flops_per_core_us"]) / 32
        target_us = max(hbm_us, cube_us, b8_us)
        # Charge both sides of shadow copies. Sampling serializes replay.
        total_us = target_us + 2*imports/hbm + replay_us
        return dict(b8_dma_chunks=chunks, c8_import_bytes=imports, c8_unshared_bytes=4*full,
                    s0_bytes=replay_bytes, s0_flops=replay_ops, s0_us=replay_us,
                    target_us=target_us, launches=launches, rows_per_launch=rows, global_rows_per_launch=16*rows,
                    li_bytes=li_bytes, sfa_bytes=sfa_bytes, b8_packet_bytes=packet,
                    b8_bytes_per_peer_per_layer=launches*packet, max_peer_us=peer_us,
                    peak_routes_per_launch=peak, exceeds_m512=peak > 512,
                    hbm_us=hbm_us, cube_us=cube_us, b8_us=b8_us,
                    resource_floor_ms=total_us/1000)

    a, b = phase(4), phase(1)
    extra = {}
    if trace is not None:
        prediction = forecast(trace,a,b,physical,skew)
        extra.update(profile=trace, forecast=prediction)
        for phase,mode in ((a,"replay4x8"),(b,"w32")):
            phase["calibrated_target_ms"] = prediction[mode]["target_ms"]
            phase["step_itl_ms"] = prediction[mode]["step_itl_ms"]
    elif profile_us is not None:
        # Extrapolate target efficiency only. Imports and replay are separate.
        scale = 4*profile_us/a["target_us"]
        for row in (a, b):
            row["calibrated_target_ms"] = scale*row["target_us"]/1000
    return dict(bs1_profile_us=profile_us, accepted=accepted, context=context, shared_prefix=shared_prefix, l2_reuse=l2_reuse,
                rows_per_rank=32, global_rows=512, zipf=zipf, peak_to_mean=skew,
                phase1a=a, phase1b=b, **extra)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=int, default=254*1024)
    parser.add_argument("--shared-prefix", type=int, default=29*8960)
    parser.add_argument("--l2-reuse", type=float, default=1.0)
    parser.add_argument("--zipf", type=float, default=0.0)
    parser.add_argument("--rdma-gbps", type=float, default=200.0)
    parser.add_argument("--latency-us", type=float, default=2.0)
    parser.add_argument("--dense-bytes", type=int, default=0)
    parser.add_argument("--accepted", type=int, default=4)
    parser.add_argument("--dma-setup-us", type=float, default=0.05)
    parser.add_argument("--cold-c8", dest="c8_warm", action="store_false")
    parser.add_argument("--no-s0", dest="s0", action="store_false", help="exclude replay overhead")
    parser.add_argument("--calibrate-from-profile", type=Path, help="mk1255 run directory or single rank trace_view.json or kernel_details.csv")
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
