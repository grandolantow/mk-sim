"""Track 1 (Scenario Explorer): Heuristic operator-anchored sensitivity scenarios.

IMPORTANT METHODOLOGY DISTINCTION (post-Astra 2026-12-10 review):
- This module explores heuristic scheduling/fusion sensitivity scenarios (A0/A1/A2/B1/B2)
  parameterized by tile-streaming interpolation (`tile_stream_overlap`), uniform LI scaling
  (`1 - f * r_g`), and optional profiling-fitted pool assumptions.
- These scenario outputs are NOT strict, provable physical lower bounds L_A.
- For strict, auditable physical lower bounds L_A built from real captured-graph weights,
  SI decimal hardware peaks, and real routing/page-share ledgers, use
  `mk_sim.physical_audit` / `run_strict_bounds.py`.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

from mk_sim.schema import (
    CalibrationSpec,
    FamilyAblation,
    FusionSwitches,
    HardwareSpec,
    OpRecord,
    SegmentBound,
    UpperBoundReport,
)


def _stage_causal_chain_op_barrier_us(seg_ops: list[OpRecord]) -> float:
    """Critical causal path within one stage assuming op-level dependencies.

    Models known parallel branches within a Transformer/GLM layer while preserving
    true data dependencies:
    - In MoE FFN: `share_up -> share_down` runs in parallel with `gate -> topk -> dispatch -> moe_up -> moe_down -> combine`.
    - In DSA Attn: `dsv32_index_linear1 -> dsv32_index_linear2 -> kpool -> index_score -> topk`
      runs in parallel with `q_up_linear -> qk_rope` and `dsv32_kv_up_obsorb_proj` after `qkv_down`,
      then joins at `dsv32_FA_obs -> dsv32_o_proj`.
    - In KDA Attn: `la_in_proj -> la_conv_silu -> la_gdn_vector_all -> la_rsnorm -> la_out_proj`,
      with `la_in_alpha_beta` and `la_gate_silu` in parallel branches.
    """
    if not seg_ops:
        return 0.0
    stage = seg_ops[0].stage
    lkind = seg_ops[0].layer_kind
    by_name: dict[str, float] = defaultdict(float)
    for op in seg_ops:
        by_name[op.op_name] += op.exec_us

    if stage == "ffn" and lkind == "moe":
        pre = by_name["hc_pre"] + by_name["x_norm"]
        post = by_name["hc_post"]
        routed_branch = (
            by_name["gate_proj_act"]
            + by_name["e_topk_weight"]
            + by_name["allgather_moe_tp"]
            + by_name["dispatch"]
            + by_name["dispatch_comp"]
            + by_name["moe_up"]
            + by_name["moe_down"]
            + by_name["reduce_scatter_moe"]
            + by_name["combine"]
        )
        shared_branch = by_name["share_up"] + by_name["share_down"]
        return pre + max(routed_branch, shared_branch) + post

    if stage == "attn" and lkind == "dsa":
        pre = by_name["hc_pre"] + by_name["x_norm"] + by_name["allgatther_tp"] + by_name["allgather_tp"]
        qkv = by_name["qkv_down"]
        branch_q = by_name["q_up_linear"] + by_name["qk_rope"]
        branch_kv = by_name["dsv32_kv_up_obsorb_proj"]
        branch_idx = (
            by_name["dsv32_index_linear1"]
            + by_name["dsv32_index_linear2"]
            + by_name["dsv32_index_kpool"]
            + by_name["dsv32_index_score"]
            + by_name["dsv32_index_topk"]
        )
        sfa = by_name["dsv32_FA_obs"] + by_name["dsv32_fa_obs"] + by_name["dsv32_fa_obs_hit"] + by_name["dsv32_fa_obs_miss"]
        tail = by_name["mla_linear_gate"] + by_name["dsv32_o_proj"] + by_name["reduce_scatter"] + by_name["hc_post"]
        return pre + qkv + max(branch_q, branch_kv, branch_idx) + sfa + tail

    if stage == "attn" and lkind == "kda":
        pre = by_name["hc_pre"] + by_name["x_norm"] + by_name["allgatther_tp"] + by_name["allgather_tp"]
        in_p = by_name["la_in_proj"]
        main_branch = by_name["la_conv_silu"] + by_name["la_gdn_vector_all"] + by_name["la_rsnorm"]
        aux_branch = max(by_name["la_in_alpha_beta"], by_name["la_gate_silu"])
        tail = by_name["la_out_proj"] + by_name["reduce_scatter"] + by_name["hc_post"]
        return pre + in_p + max(main_branch, aux_branch) + tail

    # Default: sequential chain within segment
    return sum(op.exec_us for op in seg_ops)


def _stage_causal_chain_tile_stream_us(
    seg_ops: list[OpRecord],
    op_barrier_crit_us: float,
    switches: FusionSwitches,
) -> float:
    """Minimum causal path under ideal tile-level streaming within a stage.

    With fine-grained tile streaming (P tiles), adjacent producer-consumer stages
    overlap on all but startup/drain latency (~1/P of non-bottleneck ops), while
    unavoidable barriers (e.g., global TopK reduction, comm RTT) remain sequential.
    """
    if not seg_ops:
        return 0.0
    p = max(1, int(switches.stream_tiles))
    # Mandatory non-streamable floor inside the stage:
    # longest single op + comm RTTs + (1/P) startup/drain of remaining chain
    max_single_op = max(op.exec_us for op in seg_ops)
    total_rtt = sum(op.rtt_us for op in seg_ops)
    ideal_stream_floor = max(
        max_single_op + total_rtt,
        max_single_op + (op_barrier_crit_us - max_single_op) / p,
    )
    alpha = min(1.0, max(0.0, float(switches.tile_stream_overlap)))
    return (1.0 - alpha) * op_barrier_crit_us + alpha * ideal_stream_floor


def _apply_fusion_switches(
    ops: list[OpRecord],
    hw: HardwareSpec,
    switches: FusionSwitches,
) -> tuple[list[OpRecord], dict[str, float]]:
    """Produce a fused-mode copy of ops and itemized lever savings (in ms)."""
    fused_ops: list[OpRecord] = []
    # Use strict SI decimal TB/s (1e12 B/s) rather than binary 1024^4 TiB/s (+9.95% inflation).
    eff_bw_bytes_per_us = hw.mem_bw_tbs * hw.mem_bw_ratio * 1e12 / 1e6

    ub_hbm_saved_us = 0.0
    li_reuse_saved_us = 0.0

    li_factor = 1.0 - max(0.0, min(1.0, switches.li_page_reuse_ratio)) * max(
        0.0, min(1.0, switches.li_mem_sensitivity_f)
    )
    ub_ratio = max(0.0, min(1.0, switches.ub_act_elim_ratio))

    for op in ops:
        fop = replace(op)

        # Lever 1: UB/L2 fusion eliminating intermediate activation HBM traffic
        if not fop.is_comm and ub_ratio > 0.0 and fop.intermediate_act_bytes > 0.0 and fop.mem_bytes > 0.0:
            act_frac = min(1.0, (fop.intermediate_act_bytes * ub_ratio) / fop.mem_bytes)
            saved_hbm = min(fop.hbm_us, (fop.intermediate_act_bytes * ub_ratio) / eff_bw_bytes_per_us)
            # For calibrated pure-activation AIV ops (e.g. norm/hc/rope), also allow act_frac reduction
            if fop.calibrated and fop.family in ("mhc_norm", "kda_vec") and fop.hbm_us > 0:
                saved_hbm = max(saved_hbm, fop.hbm_us * act_frac * 0.5)
            fop.hbm_us = max(0.0, fop.hbm_us - saved_hbm)
            ub_hbm_saved_us += saved_hbm

            # If an op was purely intermediate-act HBM-bound (e.g. norm/hc/conv/rope),
            # fusing it onto UB shrinks its core occupancy down toward pure compute.
            if fop.op_role == "AIV" and fop.intermediate_act_bytes >= 0.8 * fop.mem_bytes:
                compute_floor = max(fop.vector_us, fop.exec_us * (1.0 - 0.7 * ub_ratio)) if fop.calibrated else max(fop.vector_us, fop.hbm_us)
                new_exec = min(fop.exec_us, max(fop.hbm_us, compute_floor))
                fop.exec_us = new_exec
                fop.aiv_occ_us = min(fop.aiv_occ_us, new_exec)
            elif fop.op_role == "AIC":
                new_exec = max(fop.cube_us, fop.hbm_us) if not fop.calibrated else max(0.0, fop.exec_us - saved_hbm)
                fop.exec_us = min(fop.exec_us, new_exec)
                fop.aic_occ_us = min(fop.aic_occ_us, fop.exec_us)

        # Lever 2: Shared-prefix K-page reuse for Lightning Indexer (Astra 1 - f * r_g)
        if fop.op_name == "dsv32_index_score" and li_factor < 1.0:
            old_exec = fop.exec_us
            new_exec = old_exec * li_factor
            li_reuse_saved_us += old_exec - new_exec
            fop.exec_us = new_exec
            fop.aic_occ_us *= li_factor
            fop.aiv_occ_us *= li_factor
            fop.hbm_us *= li_factor

        fused_ops.append(fop)

    # Lever 3: Eliminate first-dispatch cross-rank arrival skew (if present in calibration)
    skew_saved_us = 0.0
    if switches.remove_first_dispatch_skew_us > 0.0:
        for fop in fused_ops:
            if fop.op_name in ("dispatch", "dispatch_comp") and fop.comm_occ_us > 0:
                deduct = min(fop.comm_occ_us, switches.remove_first_dispatch_skew_us)
                fop.comm_occ_us -= deduct
                fop.exec_us = max(0.0, fop.exec_us - deduct)
                skew_saved_us = deduct
                break

    lever_savings_ms = {
        "ub_act_hbm_saved_ms": ub_hbm_saved_us / 1000.0,
        "li_shared_prefix_saved_ms": li_reuse_saved_us / 1000.0,
        "first_dispatch_skew_saved_ms": skew_saved_us / 1000.0,
    }
    return fused_ops, lever_savings_ms


def _dominant_pool(pools: dict[str, float]) -> str:
    return max(pools.items(), key=lambda kv: kv[1])[0]


def _evaluate_segments(
    sched_ops: list[OpRecord],
    fused_ops: list[OpRecord],
    switches: FusionSwitches,
) -> list[SegmentBound]:
    sched_by_seg: dict[int, list[OpRecord]] = defaultdict(list)
    fused_by_seg: dict[int, list[OpRecord]] = defaultdict(list)
    for sop, fop in zip(sched_ops, fused_ops, strict=True):
        sched_by_seg[sop.sync_segment_id].append(sop)
        fused_by_seg[fop.sync_segment_id].append(fop)

    segments: list[SegmentBound] = []
    for seg_id in sorted(sched_by_seg.keys()):
        s_ops = sched_by_seg[seg_id]
        f_ops = fused_by_seg[seg_id]
        first = s_ops[0]

        serial_us = sum(op.serial_us for op in s_ops)
        no_launch_us = sum(op.exec_us for op in s_ops)

        aic_s = sum(op.aic_occ_us for op in s_ops)
        aiv_s = sum(op.aiv_occ_us for op in s_ops)
        hbm_s = sum(op.hbm_us for op in s_ops)
        comm_s = sum(op.comm_occ_us for op in s_ops)

        crit_op_s = _stage_causal_chain_op_barrier_us(s_ops)
        crit_tile_s = _stage_causal_chain_tile_stream_us(s_ops, crit_op_s, switches)

        pools_op = {"AIC": aic_s, "AIV": aiv_s, "HBM": hbm_s, "Comm": comm_s, "CritPath": crit_op_s}
        pools_tile = {"AIC": aic_s, "AIV": aiv_s, "HBM": hbm_s, "Comm": comm_s, "CritPath": crit_tile_s}
        l_op_overlap = min(no_launch_us, max(pools_op.values()))
        l_tile_stream = min(l_op_overlap, max(pools_tile.values()))

        # Fused segment
        aic_f = sum(op.aic_occ_us for op in f_ops)
        aiv_f = sum(op.aiv_occ_us for op in f_ops)
        hbm_f = sum(op.hbm_us for op in f_ops)
        comm_f = sum(op.comm_occ_us for op in f_ops)
        crit_op_f = _stage_causal_chain_op_barrier_us(f_ops)
        crit_tile_f = _stage_causal_chain_tile_stream_us(f_ops, crit_op_f, switches)
        pools_f = {"AIC": aic_f, "AIV": aiv_f, "HBM": hbm_f, "Comm": comm_f, "CritPath": crit_tile_f}
        l_fused = min(l_tile_stream, sum(op.exec_us for op in f_ops), max(pools_f.values()))

        segments.append(
            SegmentBound(
                segment_id=seg_id,
                layer_idx=first.layer_idx,
                stage=first.stage,
                layer_kind=first.layer_kind,
                op_count=len(s_ops),
                serial_us=serial_us,
                no_launch_us=no_launch_us,
                aic_occ_us=aic_s,
                aiv_occ_us=aiv_s,
                hbm_us=hbm_s,
                comm_occ_us=comm_s,
                crit_path_op_barrier_us=crit_op_s,
                crit_path_tile_stream_us=crit_tile_s,
                l_sched_op_overlap_us=l_op_overlap,
                l_sched_tile_stream_us=l_tile_stream,
                l_fused_us=l_fused,
                dominant_pool_sched=_dominant_pool(pools_tile),
                dominant_pool_fused=_dominant_pool(pools_f),
            )
        )
    return segments


def _compute_family_ablations(
    ops: list[OpRecord],
    hw: HardwareSpec,
    switches: FusionSwitches,
    base_stage_ms: float,
    base_serial_ms: float,
) -> list[FamilyAblation]:
    by_family: dict[str, list[OpRecord]] = defaultdict(list)
    for op in ops:
        by_family[op.family].append(op)

    # Strict SI decimal TB/s (1e12 B/s)
    eff_bw_bytes_per_ms = hw.mem_bw_tbs * hw.mem_bw_ratio * 1e12 / 1e3
    peak_bw_bytes_per_ms = hw.mem_bw_tbs * 1e12 / 1e3

    ablations: list[FamilyAblation] = []
    for fam, fam_ops in sorted(by_family.items(), key=lambda kv: -sum(o.serial_us for o in kv[1])):
        llmsim_ms = sum(o.llmsim_cost_us for o in fam_ops) / 1000.0
        serial_ms = sum(o.serial_us for o in fam_ops) / 1000.0
        head_ms = sum(o.head_us for o in fam_ops) / 1000.0
        exec_ms = sum(o.exec_us for o in fam_ops) / 1000.0
        aic_ms = sum(o.aic_occ_us for o in fam_ops) / 1000.0
        aiv_ms = sum(o.aiv_occ_us for o in fam_ops) / 1000.0
        hbm_ms = sum(o.hbm_us for o in fam_ops) / 1000.0
        comm_ms = sum(o.comm_occ_us for o in fam_ops) / 1000.0
        mand_bytes = sum(o.mandatory_mem_bytes for o in fam_ops)
        mand_eff_ms = mand_bytes / eff_bw_bytes_per_ms
        mand_peak_ms = mand_bytes / peak_bw_bytes_per_ms

        # Counterfactual: zero ONLY this family inside the stage-level schedule bound
        zeroed = [
            replace(
                op,
                head_us=0.0,
                exec_us=0.0,
                aic_occ_us=0.0,
                aiv_occ_us=0.0,
                hbm_us=0.0,
                comm_occ_us=0.0,
                rtt_us=0.0,
            )
            if op.family == fam
            else op
            for op in ops
        ]
        segs_zero = _evaluate_segments(zeroed, zeroed, switches)
        zero_stage_ms = sum(s.l_sched_tile_stream_us for s in segs_zero) / 1000.0
        stage_saving = max(0.0, base_stage_ms - zero_stage_ms)

        ablations.append(
            FamilyAblation(
                family=fam,
                op_count=len(fam_ops),
                llmsim_ms=llmsim_ms,
                serial_ms=serial_ms,
                serial_share_pct=(100.0 * serial_ms / base_serial_ms) if base_serial_ms > 0 else 0.0,
                head_ms=head_ms,
                exec_ms=exec_ms,
                aic_occ_ms=aic_ms,
                aiv_occ_ms=aiv_ms,
                hbm_ms=hbm_ms,
                comm_occ_ms=comm_ms,
                stage_zero_saving_ms=stage_saving,
                stage_zero_saving_pct=(100.0 * stage_saving / base_stage_ms) if base_stage_ms > 0 else 0.0,
                serial_zero_saving_ms=serial_ms,
                serial_zero_saving_pct=(100.0 * serial_ms / base_serial_ms) if base_serial_ms > 0 else 0.0,
                mandatory_hbm_eff_ms=mand_eff_ms,
                mandatory_hbm_peak_ms=mand_peak_ms,
            )
        )
    return ablations


def _speedup_dict(ref_ms: float | None, bounds: dict[str, float]) -> dict[str, float]:
    if ref_ms is None or ref_ms <= 0:
        return {}
    return {k: (ref_ms / v if v > 0 else float("inf")) for k, v in bounds.items()}


def compute_upper_bounds(
    ops: list[OpRecord],
    hw: HardwareSpec,
    *,
    scenario_name: str,
    scope: str = "backbone",
    switches: FusionSwitches | None = None,
    calibration: CalibrationSpec | None = None,
) -> UpperBoundReport:
    """Compute progressive Track 1 theoretical upper bounds from OpRecords."""
    switches = switches or FusionSwitches()
    fused_ops, lever_savings_ms = _apply_fusion_switches(ops, hw, switches)
    segments = _evaluate_segments(ops, fused_ops, switches)

    t_llmsim_org_ms = sum(op.llmsim_cost_us for op in ops) / 1000.0
    t_llmsim_corrected_ms = t_llmsim_org_ms * hw.vector_cost_ratio
    t_native_serial_ms = sum(op.serial_us for op in ops) / 1000.0
    total_head_ms = sum(op.head_us for op in ops) / 1000.0
    total_dispatch_unhidden_ms = sum(op.llmsim_dispatch_hidden_us for op in ops) / 1000.0

    l_no_launch_ms = sum(op.exec_us for op in ops) / 1000.0
    l_sched_op_overlap_ms = sum(s.l_sched_op_overlap_us for s in segments) / 1000.0
    l_sched_stage_ms = sum(s.l_sched_tile_stream_us for s in segments) / 1000.0
    l_fused_stage_ms = sum(s.l_fused_us for s in segments) / 1000.0

    # Global cross-layer resource pools (absolute ceiling at current operator efficiency)
    pools_sched_ms = {
        "AIC": sum(op.aic_occ_us for op in ops) / 1000.0,
        "AIV": sum(op.aiv_occ_us for op in ops) / 1000.0,
        "HBM": sum(op.hbm_us for op in ops) / 1000.0,
        "Comm": sum(op.comm_occ_us for op in ops) / 1000.0,
    }
    pools_fused_ms = {
        "AIC": sum(op.aic_occ_us for op in fused_ops) / 1000.0,
        "AIV": sum(op.aiv_occ_us for op in fused_ops) / 1000.0,
        "HBM": sum(op.hbm_us for op in fused_ops) / 1000.0,
        "Comm": sum(op.comm_occ_us for op in fused_ops) / 1000.0,
    }
    # Compute pure 100%-hardware-peak mandatory floor (weights/KV/state only, SI decimal BW)
    # without artificial min() clamping to heuristic fused pools.
    mandatory_hbm_peak_ms = (
        sum(op.mandatory_mem_bytes * op.ep_scale for op in ops) / (hw.mem_bw_tbs * 1e12) * 1e3
    )
    pools_peak_ms = {
        "Cube_Peak": sum(op.peak_cube_us for op in ops) / 1000.0,
        "Vec_Peak": sum(op.peak_vector_us for op in ops) / 1000.0,
        "HBM_Peak_All": sum(op.peak_mem_us for op in ops) / 1000.0,
        "HBM_Peak_Mandatory": mandatory_hbm_peak_ms,
        "Comm_Peak": sum(op.peak_comm_us for op in ops) / 1000.0,
    }

    # Global ceiling vs stage-level scenario (report raw peak mandatory floor honestly)
    l_sched_global_ms = min(l_sched_stage_ms, max(pools_sched_ms.values()))
    l_fused_global_ms = min(l_fused_stage_ms, l_sched_global_ms, max(pools_fused_ms.values()))
    l_hw_peak_ref_ms = max(
        pools_peak_ms["Cube_Peak"],
        pools_peak_ms["Vec_Peak"],
        pools_peak_ms["HBM_Peak_Mandatory"],
        pools_peak_ms["Comm_Peak"],
    )

    # Stage-type rollups (kda_attn, dsa_attn, dense_ffn, moe_ffn, post_backbone)
    stage_summary: dict[str, dict[str, float]] = {}
    buckets: dict[str, list[SegmentBound]] = defaultdict(list)
    for seg in segments:
        key = f"{seg.layer_kind}_{seg.stage}" if seg.stage in ("attn", "ffn") else seg.stage
        buckets[key].append(seg)
    for key, segs in buckets.items():
        serial = sum(s.serial_us for s in segs) / 1000.0
        sched = sum(s.l_sched_tile_stream_us for s in segs) / 1000.0
        fused = sum(s.l_fused_us for s in segs) / 1000.0
        stage_summary[key] = {
            "segments": float(len(segs)),
            "serial_ms": serial,
            "no_launch_ms": sum(s.no_launch_us for s in segs) / 1000.0,
            "op_overlap_ms": sum(s.l_sched_op_overlap_us for s in segs) / 1000.0,
            "sched_stage_ms": sched,
            "fused_stage_ms": fused,
            "aic_occ_ms": sum(s.aic_occ_us for s in segs) / 1000.0,
            "aiv_occ_ms": sum(s.aiv_occ_us for s in segs) / 1000.0,
            "hbm_ms": sum(s.hbm_us for s in segs) / 1000.0,
            "comm_occ_ms": sum(s.comm_occ_us for s in segs) / 1000.0,
            "sched_saving_pct": (100.0 * (1.0 - sched / serial)) if serial > 0 else 0.0,
            "fused_saving_pct": (100.0 * (1.0 - fused / serial)) if serial > 0 else 0.0,
        }

    # Dominant pool across stage bounds (weighted by segment duration)
    dom_votes: dict[str, float] = defaultdict(float)
    for s in segments:
        dom_votes[s.dominant_pool_sched] += s.l_sched_tile_stream_us
    dominant_stage = _dominant_pool(dom_votes) if dom_votes else "HBM"

    bound_levels = {
        "no_launch": l_no_launch_ms,
        "sched_op_overlap": l_sched_op_overlap_ms,
        "sched_stage": l_sched_stage_ms,
        "sched_global": l_sched_global_ms,
        "fused_stage": l_fused_stage_ms,
        "fused_global": l_fused_global_ms,
        "hw_peak_ref": l_hw_peak_ref_ms,
    }
    speedups_serial = _speedup_dict(t_native_serial_ms, bound_levels)
    reduction_serial = {
        k: (100.0 * (1.0 - v / t_native_serial_ms) if t_native_serial_ms > 0 else 0.0)
        for k, v in bound_levels.items()
    }

    measured_refs: dict[str, float | None] = {
        "va_device_ms": calibration.measured_va_device_ms if calibration else None,
        "va_service_ms": calibration.measured_va_service_ms if calibration else None,
        "mk_device_ms": calibration.measured_mk_device_ms if calibration else None,
        "mk_service_ms": calibration.measured_mk_service_ms if calibration else None,
    }
    va_anchor = (
        measured_refs["va_device_ms"]
        if scope == "backbone" and measured_refs["va_device_ms"] is not None
        else measured_refs["va_service_ms"]
    )
    mk_anchor = (
        measured_refs["mk_device_ms"]
        if scope == "backbone" and measured_refs["mk_device_ms"] is not None
        else measured_refs["mk_service_ms"]
    )

    ablations = _compute_family_ablations(ops, hw, switches, l_sched_stage_ms, t_native_serial_ms)

    return UpperBoundReport(
        scenario_name=scenario_name,
        scope=scope,
        calibrated=calibration is not None,
        calibration_name=calibration.name if calibration else "uncalibrated_llmsim",
        hardware=hw,
        fusion_switches=switches,
        op_count=len(ops),
        t_llmsim_org_ms=t_llmsim_org_ms,
        t_llmsim_corrected_ms=t_llmsim_corrected_ms,
        t_native_serial_ms=t_native_serial_ms,
        total_head_ms=total_head_ms,
        total_dispatch_unhidden_ms=total_dispatch_unhidden_ms,
        l_no_launch_ms=l_no_launch_ms,
        l_sched_op_overlap_ms=l_sched_op_overlap_ms,
        l_sched_stage_ms=l_sched_stage_ms,
        l_sched_global_ms=l_sched_global_ms,
        l_fused_stage_ms=l_fused_stage_ms,
        l_fused_global_ms=l_fused_global_ms,
        l_hw_peak_ref_ms=l_hw_peak_ref_ms,
        pool_sums_sched_ms=pools_sched_ms,
        pool_sums_fused_ms=pools_fused_ms,
        pool_sums_peak_ms=pools_peak_ms,
        dominant_pool_stage=dominant_stage,
        dominant_pool_global=_dominant_pool(pools_sched_ms),
        dominant_pool_fused=_dominant_pool(pools_fused_ms),
        speedups_vs_serial=speedups_serial,
        reduction_pct_vs_serial=reduction_serial,
        measured_refs_ms=measured_refs,
        speedups_vs_measured_va=_speedup_dict(va_anchor, bound_levels),
        speedups_vs_measured_mk=_speedup_dict(mk_anchor, bound_levels),
        fusion_lever_savings_ms=lever_savings_ms,
        family_ablations=ablations,
        stage_summary_ms=stage_summary,
        segments=segments,
    )
