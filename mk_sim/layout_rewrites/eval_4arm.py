"""4-arm controlled simulation (Arm A/B/C/D) for DeepSeek-V4.1 layout rewrites (C4).

Integrates:
  - C1 (`mk_sim.layout_rewrites`): backward constraint propagation, A5 3510 UB/L1 legality,
    DS V4.1 Rule 1 & Rule 2, and `ScissorBandwidthModel`.
  - C2 (`mk_sim.route2.joint_search_v2`): `JointSearchV2` inner L0/L1 schedule re-optimization,
    2nd-order pairwise surrogate, `build_layout_rewrite_candidates`, and fair `ROI_reopt`.
  - Two-tier hardware provenance (`mk_sim.hardware_probe_profile.resolve_hardware_capabilities`):
      1. `Ascend950DT_9581` (Grade M measured override from 116 CANN 9.2.1 probe profile)
      2. `Ascend950PR_9579` (Grade D spec defaults with 1.6 TB/s HBM scissor extrapolation)

All latencies reported by this module are deterministic CPU model simulations; real silicon
validation of continuous on-chip pipeline efficiency and QKV StridedCarrier ABBA speedups
remains tracked for `N1`/`N2` hardware runs.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from mk_sim.hardware_probe_profile import (
    HardwareProbeProfile,
    load_hardware_probe_profile,
    resolve_hardware_capabilities,
)
from mk_sim.layout_rewrites.contracts import (
    A5_3510_DEFAULT_L1_BUDGET_BYTES,
    A5_3510_DEFAULT_UB_BUDGET_BYTES,
    QuantSpec,
)
from mk_sim.layout_rewrites.ds_v41_rules import (
    DS_V41_DEFAULT_TILE_N,
    DS_V41_HIDDEN_DIM,
    DS_V41_MHC_MULT,
    DS_V41_MOE_NUM_EXPERTS,
    DS_V41_QKV_MERGED_DIM,
    DS_V41_SUPPORTED_DECODE_M,
    DSV41MegaMHCMegaGateSymmetricBufferRule,
    DSV41QKVStridedCarrierRule,
    build_dsv41_joint_graph,
    build_dsv41_megamhc_megagate_graph,
    build_dsv41_qkv_graph,
    create_dsv41_rule_registry,
)
from mk_sim.layout_rewrites.propagation import RewriteGraph
from mk_sim.layout_rewrites.rules import (
    DS_V41_RULE_MEGAMHC_MEGAGATE_SYMMETRIC_BUFFER,
    DS_V41_RULE_QKV_STRIDED_CARRIER_SCALE,
    RewriteResult,
    ScissorBandwidthModel,
)
from mk_sim.route2.joint_search_v2 import (
    EvaluationRecord,
    InnerScheduleConfig,
    JointCandidate,
    JointSearchV2,
    JointSearchV2Config,
    OuterCandidate,
    build_layout_rewrite_candidates,
)


WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_950DT_116_PROFILE_PATH = (
    WORKSPACE_ROOT
    / "mk-hotswap"
    / "mk_hotswap"
    / "probe"
    / "profiles"
    / "ascend950dt_9581_116_cann921.json"
)


# ---------------------------------------------------------------------------
# Two-Tier Hardware Spec Defaults (Grade D) & Resolved Scenario Builders
# ---------------------------------------------------------------------------

ASCEND950DT_9581_SPEC_DEFAULTS: Dict[str, Any] = {
    "sku": "Ascend950DT_9581",
    "arch": "dav-3510",
    "aic_count": 32,
    "aiv_count": 64,
    "hbm_capacity_gib": 96,
    "l2_mib": 128,
    "ub_budget_bytes": A5_3510_DEFAULT_UB_BUDGET_BYTES,
    "l1_budget_bytes": A5_3510_DEFAULT_L1_BUDGET_BYTES,
    # Spec/knowledge defaults overridden by Grade M 116 profile when present
    "dram_read_peak_tbps": 4.00,
    "dram_mix_read_tbps": 3.90,
    "dram_write_peak_tbps": 3.70,
    "dram_rw_mixed_tbps": 3.13,
    "per_cluster_read_gbps": 165.0,
    "l2_single_path_tbps": 5.28,
    "l2_aiv_cliff_mib": 128,
    "l2_aic_cliff_mib": 128,
    "hot_64b_atomic_ns": 45.0,
    "atomic_independent_gbps": 1750.0,
    "onchip:L0C->UB:tbps": 13.10,
    "onchip:UB->L1:tbps": 13.51,
    "onchip:L1->UB:tbps": 6.76,
    "onchip:L1->L0A:tbps": 12.92,
    "onchip:L1->L0B:tbps": 12.94,
    "onchip:L0C->GM:tbps": 2.59,
    "onchip:UB->GM:tbps": 5.21,
    "cube:bf16:tflops": 425.0,
    "cube:fp8:tflops": 803.0,
    "cube:mxfp4:tflops": 1650.0,
    # Analytical pipeline priors (Grade D — pending N1/N2 silicon verification)
    "onchip_pipeline_efficiency": 0.85,
    "static_cohort_barrier_atomics": 4.0,
}

# Ascend950PR_9579: Grade D spec defaults (32 AIC / 64 AIV / 64 GiB HBM / 1.6 TB/s HBM)
# On-chip dav-3510 pipes inherit conservative A5 priors pending PR Day-1 P00-P11 probe.
ASCEND950PR_9579_SPEC_DEFAULTS: Dict[str, Any] = {
    "sku": "Ascend950PR_9579",
    "arch": "dav-3510",
    "aic_count": 32,
    "aiv_count": 64,
    "hbm_capacity_gib": 64,
    "l2_mib": 128,
    "ub_budget_bytes": A5_3510_DEFAULT_UB_BUDGET_BYTES,
    "l1_budget_bytes": A5_3510_DEFAULT_L1_BUDGET_BYTES,
    "dram_read_peak_tbps": 1.60,
    "dram_mix_read_tbps": 1.56,
    "dram_write_peak_tbps": 1.48,
    "dram_rw_mixed_tbps": 1.20,
    "per_cluster_read_gbps": 66.0,
    "l2_single_path_tbps": 5.28,
    "l2_aiv_cliff_mib": 112,
    "l2_aic_cliff_mib": 160,
    "hot_64b_atomic_ns": 45.51,
    "atomic_independent_gbps": 1755.0,
    "onchip:L0C->UB:tbps": 13.10,
    "onchip:UB->L1:tbps": 13.51,
    "onchip:L1->UB:tbps": 6.76,
    "onchip:L1->L0A:tbps": 12.92,
    "onchip:L1->L0B:tbps": 12.94,
    "onchip:L0C->GM:tbps": 2.59,
    "onchip:UB->GM:tbps": 5.21,
    "cube:bf16:tflops": 425.0,
    "cube:fp8:tflops": 803.0,
    "cube:mxfp4:tflops": 1650.0,
    "onchip_pipeline_efficiency": 0.85,
    "static_cohort_barrier_atomics": 4.0,
}


@dataclass(frozen=True)
class ResolvedHardwareScenario:
    """Resolved two-tier hardware scenario driving 4-arm simulation."""

    name: str
    sku: str
    mode: str                    # "measured_override" | "spec_default_only"
    source_tier: str             # "measured_override" | "spec_default"
    evidence_grade: str          # "M" (for measured fields) | "D" (all spec defaults)
    profile_digest: Optional[str]
    spill_tier: str              # "dram" (DS V4.1 MoE L2-pressured) | "l2" (L2-hit lower bound)
    override_count: int
    default_count: int
    resolved_capabilities: Dict[str, Any]
    bandwidth_model: ScissorBandwidthModel

    def param(self, key: str) -> Any:
        return self.resolved_capabilities["parameters"][key]["value"]

    def param_tier(self, key: str) -> str:
        return self.resolved_capabilities["parameters"][key]["source_tier"]

    def param_grade(self, key: str) -> str:
        return self.resolved_capabilities["parameters"][key]["grade"]

    def to_summary_dict(self) -> Dict[str, Any]:
        params = self.resolved_capabilities["parameters"]
        key_fields = (
            "dram_read_peak_tbps",
            "dram_write_peak_tbps",
            "dram_rw_mixed_tbps",
            "l2_single_path_tbps",
            "l2_aiv_cliff_mib",
            "l2_aic_cliff_mib",
            "onchip:L0C->UB:tbps",
            "onchip:UB->L1:tbps",
            "onchip:L0C->GM:tbps",
            "onchip:UB->GM:tbps",
            "cube:fp8:tflops",
            "cube:bf16:tflops",
            "hot_64b_atomic_ns",
            "onchip_pipeline_efficiency",
        )
        return {
            "name": self.name,
            "sku": self.sku,
            "mode": self.mode,
            "source_tier": self.source_tier,
            "evidence_grade": self.evidence_grade,
            "profile_digest": self.profile_digest,
            "spill_tier": self.spill_tier,
            "override_count": self.override_count,
            "default_count": self.default_count,
            "key_parameters": {
                k: {
                    "value": params[k]["value"],
                    "source_tier": params[k]["source_tier"],
                    "grade": params[k]["grade"],
                }
                for k in key_fields
                if k in params
            },
        }


def resolve_hardware_scenario(
    scenario_name: str,
    *,
    profile_path: Optional[Path | str] = None,
    measured_profile: Optional[HardwareProbeProfile] = None,
    spill_tier: str = "dram",
) -> ResolvedHardwareScenario:
    """Resolve `Ascend950DT_9581` (Grade M override) or `Ascend950PR_9579` (Grade D default)."""
    if spill_tier not in ("dram", "l2"):
        raise ValueError(f"spill_tier must be 'dram' or 'l2', got {spill_tier!r}")

    norm = scenario_name.strip()
    if norm == "Ascend950DT_9581":
        profile = measured_profile
        if profile is None:
            p = Path(profile_path) if profile_path is not None else DEFAULT_950DT_116_PROFILE_PATH
            profile = load_hardware_probe_profile(p)
        resolved = resolve_hardware_capabilities(
            ASCEND950DT_9581_SPEC_DEFAULTS,
            measured_profile=profile,
            default_grade="D",
            default_source="ascend950dt_9581_spec_default",
        )
        bw = ScissorBandwidthModel.from_hardware_probe_profile(profile, spill_tier=spill_tier)
        return ResolvedHardwareScenario(
            name="Ascend950DT_9581",
            sku="Ascend950DT_9581",
            mode=resolved["mode"],
            source_tier="measured_override",
            evidence_grade="M",
            profile_digest=profile.digest,
            spill_tier=spill_tier,
            override_count=resolved["override_count"],
            default_count=resolved["default_count"],
            resolved_capabilities=resolved,
            bandwidth_model=bw,
        )

    if norm == "Ascend950PR_9579":
        resolved = resolve_hardware_capabilities(
            ASCEND950PR_9579_SPEC_DEFAULTS,
            measured_profile=None,
            default_grade="D",
            default_source="ascend950pr_9579_spec_default",
        )
        p = resolved["parameters"]
        bw = ScissorBandwidthModel(
            l0c_to_ub_tbps=float(p["onchip:L0C->UB:tbps"]["value"]),
            ub_to_l1_tbps=float(p["onchip:UB->L1:tbps"]["value"]),
            l1_to_ub_tbps=float(p["onchip:L1->UB:tbps"]["value"]),
            l1_to_l0a_tbps=float(p["onchip:L1->L0A:tbps"]["value"]),
            l1_to_l0b_tbps=float(p["onchip:L1->L0B:tbps"]["value"]),
            l0c_to_gm_tbps=float(p["onchip:L0C->GM:tbps"]["value"]),
            ub_to_gm_tbps=float(p["onchip:UB->GM:tbps"]["value"]),
            l2_tbps=float(p["l2_single_path_tbps"]["value"]),
            dram_read_tbps=float(p["dram_read_peak_tbps"]["value"]),
            dram_write_tbps=float(p["dram_write_peak_tbps"]["value"]),
            spill_tier=spill_tier,
            evidence_grade="D",
            profile_digest=None,
            source="ascend950pr_9579_spec_default",
        )
        return ResolvedHardwareScenario(
            name="Ascend950PR_9579",
            sku="Ascend950PR_9579",
            mode=resolved["mode"],
            source_tier="spec_default",
            evidence_grade="D",
            profile_digest=None,
            spill_tier=spill_tier,
            override_count=resolved["override_count"],
            default_count=resolved["default_count"],
            resolved_capabilities=resolved,
            bandwidth_model=bw,
        )

    raise ValueError(
        f"unsupported hardware scenario {scenario_name!r}; "
        "expected 'Ascend950DT_9581' or 'Ascend950PR_9579'"
    )


# ---------------------------------------------------------------------------
# 4-Arm Controlled Simulation Result Schema & Physics Evaluator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FourArmSimResult:
    """Complete 4-arm (A/B/C/D) controlled simulation outcome for one rewrite scope & scenario."""

    scenario_name: str
    source_tier: str
    evidence_grade: str
    spill_tier: str
    scope: str                   # "rule1_qkv" | "rule2_megamhc_megagate" | "joint_r1_r2"
    rule_names: Tuple[str, ...]
    m: int
    quant_dtype: str
    tile_n: int
    n_tiles: int
    # Core 4-arm latencies (microseconds)
    T_A: float                   # Arm A: Naive baseline (unrewritten + default inner)
    T_B: float                   # Arm B: Re-optimized baseline (unrewritten + JointSearchV2 inner)
    T_C: float                   # Arm C: Naive rewritten (rewritten + default inner)
    T_D: float                   # Arm D: Re-optimized rewritten (rewritten + JointSearchV2 inner)
    # Gains & fair decomposition
    raw_gain_us: float           # T_A - T_C
    fair_net_gain_us: float      # T_B - T_D  (ROI_reopt)
    fair_net_gain_pct: float     # (T_B - T_D) / T_B * 100
    pseudo_gain_us: float        # (T_A - T_C) - (T_B - T_D) == (T_A - T_B) - (T_C - T_D)
    baseline_reopt_gain_us: float  # T_A - T_B
    rewrite_reopt_gain_us: float   # T_C - T_D
    # C1 hardware accounting & legality
    eliminated_gm_bytes: int
    eliminated_gm_bytes_per_tile: int
    scissor_transfer_gain_us: float
    ub_peak_bytes: int
    l1_peak_bytes: int
    legality_ok: bool
    applied: bool
    fallback_to_gm_l2: bool
    violations: Tuple[str, ...]
    # Inner schedules & JointSearchV2 audit metadata
    arm_a_inner: Dict[str, Any]
    arm_b_inner: Dict[str, Any]
    arm_c_inner: Dict[str, Any]
    arm_d_inner: Dict[str, Any]
    joint_search_evals: int
    surrogate_observations: int
    profile_digest: Optional[str]
    notes: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_RULE2_TILED_EDGE_IDS = frozenset({
    "e_wo_to_mhc",
    "e_mhc_to_moe",
    "e_mhc_to_gate",
    "e_gate_to_moe",
})


def _scaled_graph_transfer_and_gm(
    graph: RewriteGraph,
    bw: ScissorBandwidthModel,
    *,
    n_tiles: int,
    onchip_efficiency: float,
) -> Tuple[float, int, int, int]:
    """Compute layer-level transfer time (us), GM bytes, GM edge count, and on-chip edge count."""
    total_us = 0.0
    total_gm_bytes = 0
    gm_edges = 0
    onchip_edges = 0
    eff = max(0.25, min(1.0, onchip_efficiency))

    for eid, edge in graph.edges.items():
        scale = n_tiles if eid in _RULE2_TILED_EDGE_IDS else 1
        edge_us = bw.edge_transfer_time_us(edge)
        if edge.tap_out.is_onchip_direct():
            edge_us /= eff
            onchip_edges += 1
        elif edge.tap_out.is_gm_spill():
            gm_edges += 1
        total_us += edge_us * scale
        total_gm_bytes += bw.edge_gm_bytes(edge) * scale

    return total_us, total_gm_bytes, gm_edges, onchip_edges


def _count_subkernel_boundaries(graph: RewriteGraph) -> int:
    """Count critical-path GM-separated stage barriers in a RewriteGraph.

    Parallel data-independent branches (e.g. separated Q/KV/RoPE GEMMs or parallel
    MHC/Gate writes into MegaMoE) share a stage barrier rather than adding sequential barriers.
    """
    boundaries = 0
    if "qkv_proj_q" in graph.nodes:
        # Critical path: input_rms | (proj_q || proj_kv || proj_rope) | staging_copy | (consumers)
        boundaries += 3
    elif "qkv_merged_proj" in graph.nodes:
        # Critical path: input_rms | qkv_merged_proj | (strided consumers)
        boundaries += 2

    if "megamhc_vec" in graph.nodes:
        # Critical path: attn_wo_proj | megamhc_vec | megagate_router | megamoe_symm_l1
        # Collapses from 3 GM stage barriers down to 1 fused symmetric on-chip stage barrier.
        wo_spill = "e_wo_to_mhc" in graph.edges and graph.edges["e_wo_to_mhc"].tap_out.is_gm_spill()
        gate_spill = "e_mhc_to_gate" in graph.edges and graph.edges["e_mhc_to_gate"].tap_out.is_gm_spill()
        moe_spill = any(
            eid in graph.edges and graph.edges[eid].tap_out.is_gm_spill()
            for eid in ("e_mhc_to_moe", "e_gate_to_moe")
        )
        boundaries += 1 + int(wo_spill) + int(gate_spill or moe_spill)
    return boundaries


def _build_dsv41_latency_fn(
    scenario: ResolvedHardwareScenario,
    *,
    scope: str,
    m: int,
    quant: QuantSpec,
    tile_n: int,
    baseline_graph: RewriteGraph,
    after_graph: RewriteGraph,
) -> Any:
    """Construct a deterministic physics-grounded latency evaluator `(outer, inner) -> (us, traffic, ub, l1)`."""
    bw = scenario.bandwidth_model
    dram_r = float(scenario.param("dram_read_peak_tbps"))
    dram_rw = float(scenario.param("dram_rw_mixed_tbps"))
    per_cluster_gbps = float(scenario.param("per_cluster_read_gbps"))
    cube_tflops = float(
        scenario.param("cube:fp8:tflops") if quant.dtype == "fp8_e4m3" else scenario.param("cube:bf16:tflops")
    )
    hot_atomic_us = float(scenario.param("hot_64b_atomic_ns")) * 1e-3
    onchip_eff = float(scenario.param("onchip_pipeline_efficiency"))
    # In a persistent MK static graph, inter-stage sync is a device-side StaticCohort barrier
    # (~4 hot 64B atomic hops ~= 0.182 us), NOT eager host kernel launch overhead.
    boundary_us = float(scenario.param("static_cohort_barrier_atomics")) * hot_atomic_us
    n_tiles = math.ceil(DS_V41_HIDDEN_DIM / tile_n)

    has_qkv = scope in ("rule1_qkv", "joint_r1_r2")
    has_mhc = scope in ("rule2_megamhc_megagate", "joint_r1_r2")

    # Precompute compute + weight DRAM reads using BusPhysicsV2 cluster-rate cap:
    #   rate(n_clusters) = min(B_R, b_r1 * n_clusters)
    # Narrow separated branches (KV_down=512 -> 16 clusters, RoPE=64 -> 4 clusters) suffer
    # cluster-port underfill; horizontal merge into [M, 1856] saturates all 32 clusters.
    def _cluster_read_tbps(n_clusters: int) -> float:
        return min(dram_r, (per_cluster_gbps * n_clusters) / 1000.0)

    qkv_weight_base_us = 0.0
    qkv_weight_merged_us = 0.0
    qkv_compute_base_us = 0.0
    qkv_compute_merged_us = 0.0
    if has_qkv:
        wq_b = quant.storage_bytes((DS_V41_HIDDEN_DIM, 1280)).total_bytes
        wkv_b = quant.storage_bytes((DS_V41_HIDDEN_DIM, 512)).total_bytes
        wrope_b = quant.storage_bytes((DS_V41_HIDDEN_DIM, 64)).total_bytes
        w_merged_b = quant.storage_bytes((DS_V41_HIDDEN_DIM, DS_V41_QKV_MERGED_DIM)).total_bytes

        qkv_weight_base_us = (
            wq_b / (_cluster_read_tbps(32) * 1e6)
            + wkv_b / (_cluster_read_tbps(16) * 1e6)
            + wrope_b / (_cluster_read_tbps(4) * 1e6)
        )
        qkv_weight_merged_us = w_merged_b / (_cluster_read_tbps(32) * 1e6)

        flops = 2.0 * m * DS_V41_HIDDEN_DIM * DS_V41_QKV_MERGED_DIM
        util_base = min(0.55, 0.18 + 0.008 * m)
        util_merged = min(0.68, 0.25 + 0.010 * m)
        vec_norm_us = 0.65 + 0.03 * m
        qkv_compute_base_us = (flops / (cube_tflops * 1e6 * util_base)) + vec_norm_us
        qkv_compute_merged_us = (flops / (cube_tflops * 1e6 * util_merged)) + vec_norm_us

    mhc_gate_weight_us = 0.0
    mhc_res_base_us = 0.0
    mhc_res_fused_us = 0.0
    mhc_vec_compute_us = 0.0
    if has_mhc:
        # MegaGate BF16 router weight [5120, 384] DRAM read (24 active clusters)
        gate_w_bytes = QuantSpec.bf16().storage_bytes((DS_V41_HIDDEN_DIM, DS_V41_MOE_NUM_EXPERTS)).total_bytes
        mhc_gate_weight_us = gate_w_bytes / (_cluster_read_tbps(24) * 1e6)
        # MegaMHC stitches Attn HC_Post + FFN HC_Pre + RMSNorm + FP8 Handoff:
        #   - Unfused baseline materializes the hc_mult=4 residual stream across two separate
        #     GM/L2 stages (HC_Post write+read + HC_Pre write+read = 4x stream traffic).
        #   - Fused MegaMHC symmetric on-chip handoff eliminates the inter-stage HC_Post->HC_Pre
        #     roundtrip (retaining only the 2x persistent residual read+write, -50% residual GM).
        hc_stream_bytes = DS_V41_MHC_MULT * m * DS_V41_HIDDEN_DIM * 2
        mhc_res_base_us = (4.0 * hc_stream_bytes) / (dram_rw * 1e6)
        mhc_res_fused_us = (2.0 * hc_stream_bytes) / (dram_rw * 1e6)
        # Sinkhorn-20 (4x4) + RMSNorm + 384-expert sqrtsoftplus + Top-6 selection
        mhc_vec_compute_us = 1.40 + 0.045 * m

    # Precompute transfer & GM stats for baseline vs rewritten graph
    base_xfer_us, base_gm_bytes, base_gm_edges, _ = _scaled_graph_transfer_and_gm(
        baseline_graph, bw, n_tiles=n_tiles, onchip_efficiency=onchip_eff
    )
    after_xfer_us, after_gm_bytes, after_gm_edges, _ = _scaled_graph_transfer_and_gm(
        after_graph, bw, n_tiles=n_tiles, onchip_efficiency=onchip_eff
    )
    base_boundaries = _count_subkernel_boundaries(baseline_graph)
    after_boundaries = _count_subkernel_boundaries(after_graph)
    mhc_onchip_active_in_after = (
        has_mhc
        and "e_wo_to_mhc" in after_graph.edges
        and after_graph.edges["e_wo_to_mhc"].tap_out.is_onchip_direct()
    )

    def _eval_latency(outer: OuterCandidate, inner: InnerScheduleConfig) -> Tuple[float, int, float]:
        is_rewritten = bool(outer.rewrite_rules)
        xfer_us = after_xfer_us if is_rewritten else base_xfer_us
        gm_bytes = after_gm_bytes if is_rewritten else base_gm_bytes
        gm_edges = after_gm_edges if is_rewritten else base_gm_edges
        boundaries = after_boundaries if is_rewritten else base_boundaries

        # 1. Persistent weights + compute + MegaMHC residual stream
        qkv_merged_active = is_rewritten and ("qkv_merged_proj" in after_graph.nodes)
        mhc_fused_active = is_rewritten and mhc_onchip_active_in_after
        t_comp_weight = 0.0
        if has_qkv:
            t_comp_weight += (
                (qkv_weight_merged_us + qkv_compute_merged_us)
                if qkv_merged_active
                else (qkv_weight_base_us + qkv_compute_base_us)
            )
        if has_mhc:
            t_comp_weight += (
                mhc_gate_weight_us
                + (mhc_res_fused_us if mhc_fused_active else mhc_res_base_us)
                + mhc_vec_compute_us
            )

        # 2. Irreducible static graph / StaticCohort barrier floor
        t_boundary = boundaries * boundary_us

        # 3. Inner-schedule-sensitive synchronization, CounterCap fan-out, and R/W duplex contention.
        #    More GM spill edges & unfused boundaries create larger inner-schedule tuning headroom
        #    (T_A - T_B > T_C - T_D), exposing pseudo-gains if baseline is not re-optimized.
        #    (a) CounterCap wake / atomic serialization (anchored to hot_64b_atomic_ns)
        effective_cap = inner.cap if inner.cap > 0 else 64
        if effective_cap >= 32:
            cap_mult = 1.0
        elif effective_cap >= 16:
            cap_mult = 0.62 if inner.tight_cap == 0 else 0.46
        elif effective_cap >= 8:
            cap_mult = 0.44 if inner.tight_cap == 0 else 0.36
        else:
            cap_mult = 0.56  # cap=4 slightly over-fragments wakeups
        t_counter = boundaries * (6.0 * hot_atomic_us) * cap_mult

        #    (b) Event fusion across consecutive GM/L2 stages
        event_penalty_per_edge = 0.05 if inner.event_fusion else 0.20
        t_event = gm_edges * event_penalty_per_edge

        #    (c) R/W duplex contention on GM intermediate traffic (scales inversely with dram_rw!)
        #        Queue/placement tuning separates read/write phases to mitigate duplex penalty.
        queue_duplex_factor = {
            "latency": 0.45,
            "locality": 0.32,
            "bw": 0.25,
            "counter": 0.20,
            "rw_phase": 0.16,
        }.get(inner.queue, 0.35)
        placement_relief = {0: 1.0, 1: 0.90, 2: 0.86, 3: 0.80}.get(inner.placement, 0.92)
        t_duplex = (gm_bytes / (dram_rw * 1e6)) * queue_duplex_factor * placement_relief

        total_us = t_comp_weight + xfer_us + t_boundary + t_counter + t_event + t_duplex
        analytic_us = t_comp_weight + xfer_us + t_boundary
        return total_us, gm_bytes, analytic_us

    return _eval_latency


def evaluate_4arm_case(
    scenario: ResolvedHardwareScenario,
    *,
    scope: str = "joint_r1_r2",
    m: int = 16,
    quant: Optional[QuantSpec] = None,
    tile_n: int = DS_V41_DEFAULT_TILE_N,
    ub_budget_bytes: Optional[int] = None,
    l1_budget_bytes: Optional[int] = None,
    seed: int = 42,
) -> FourArmSimResult:
    """Execute 4-arm controlled simulation (A/B/C/D) for a DS V4.1 rewrite scope and SKU."""
    q_spec = quant if quant is not None else QuantSpec.fp8_e4m3_32x32()
    ub_budget = int(ub_budget_bytes if ub_budget_bytes is not None else scenario.param("ub_budget_bytes"))
    l1_budget = int(l1_budget_bytes if l1_budget_bytes is not None else scenario.param("l1_budget_bytes"))
    n_tiles = math.ceil(DS_V41_HIDDEN_DIM / tile_n)

    if scope == "rule1_qkv":
        base_graph = build_dsv41_qkv_graph(m=m, quant=q_spec, evidence_grade=scenario.evidence_grade)
        rule_names: Tuple[str, ...] = (DS_V41_RULE_QKV_STRIDED_CARRIER_SCALE,)
    elif scope == "rule2_megamhc_megagate":
        base_graph = build_dsv41_megamhc_megagate_graph(
            m=m, quant=q_spec, tile_n=tile_n, evidence_grade=scenario.evidence_grade
        )
        rule_names = (DS_V41_RULE_MEGAMHC_MEGAGATE_SYMMETRIC_BUFFER,)
    elif scope == "joint_r1_r2":
        base_graph = build_dsv41_joint_graph(
            m=m, quant=q_spec, tile_n=tile_n, evidence_grade=scenario.evidence_grade
        )
        rule_names = (
            DS_V41_RULE_QKV_STRIDED_CARRIER_SCALE,
            DS_V41_RULE_MEGAMHC_MEGAGATE_SYMMETRIC_BUFFER,
        )
    else:
        raise ValueError(
            f"unsupported scope {scope!r}; expected 'rule1_qkv', 'rule2_megamhc_megagate', or 'joint_r1_r2'"
        )

    registry = create_dsv41_rule_registry()
    results: List[RewriteResult] = registry.apply_pipeline(
        rule_names,
        base_graph,
        bandwidth_model=scenario.bandwidth_model,
        ub_budget_bytes=ub_budget,
        l1_budget_bytes=l1_budget,
        stop_on_illegal=True,
    )
    last_res = results[-1]
    after_graph = last_res.after_graph
    legality_ok = all(r.legality_ok for r in results)
    applied = any(r.applied for r in results)
    applied_rules = tuple(r.rule_name for r in results if r.applied)

    # Check if Rule 2 explicitly intercepted UB/L1 overflow and rolled back to gm_l2
    fallback_to_gm_l2 = False
    notes: List[str] = []
    if DS_V41_RULE_QKV_STRIDED_CARRIER_SCALE in rule_names:
        r1 = registry.get(DS_V41_RULE_QKV_STRIDED_CARRIER_SCALE)
        if isinstance(r1, DSV41QKVStridedCarrierRule) and r1.last_audit is not None:
            if r1.last_audit.q_down_non_pow2_contract:
                notes.append(f"split_qk_norm:{r1.last_audit.q_down_non_pow2_contract}")
            if r1.last_audit.rejection_reasons:
                notes.extend(f"r1_reject:{r}" for r in r1.last_audit.rejection_reasons)
    if DS_V41_RULE_MEGAMHC_MEGAGATE_SYMMETRIC_BUFFER in rule_names:
        r2 = registry.get(DS_V41_RULE_MEGAMHC_MEGAGATE_SYMMETRIC_BUFFER)
        if isinstance(r2, DSV41MegaMHCMegaGateSymmetricBufferRule) and r2.last_audit is not None:
            fallback_to_gm_l2 = r2.last_audit.fallback_to_gm_l2
            if fallback_to_gm_l2:
                notes.append(
                    f"r2_ub_gate_intercepted:req_ub={r2.last_audit.required_ub_bytes}B>"
                    f"budget={r2.last_audit.ub_budget_bytes}B->fallback_gm_l2"
                )

    onchip_eff = float(scenario.param("onchip_pipeline_efficiency"))
    base_xfer_us, base_gm_layer, _, _ = _scaled_graph_transfer_and_gm(
        base_graph, scenario.bandwidth_model, n_tiles=n_tiles, onchip_efficiency=onchip_eff
    )
    after_xfer_us, after_gm_layer, _, _ = _scaled_graph_transfer_and_gm(
        after_graph, scenario.bandwidth_model, n_tiles=n_tiles, onchip_efficiency=onchip_eff
    )
    elim_gm_layer = base_gm_layer - after_gm_layer
    elim_gm_per_tile = sum(r.eliminated_gm_bytes for r in results if r.legality_ok)
    scissor_gain_layer_us = base_xfer_us - after_xfer_us

    # Bridge C1 -> C2 OuterCandidates using `build_layout_rewrite_candidates`
    base_outer = OuterCandidate(
        attention_mode="mla",
        sw=128,
        fusion=False,
        panels=1,
        split_k=1,
        split_s=1,
        layout="ND",
        quant_mode="fp8_e4m3" if q_spec.dtype == "fp8_e4m3" else "bf16",
        comm_chunk=1,
        rewrite_rules=(),
        rewrite_gain_us=0.0,
        eliminated_gm_bytes=0,
        legality_ok=True,
        ub_peak_bytes=results[0].before_propagation.ub_peak_bytes,
        l1_peak_bytes=results[0].before_propagation.l1_peak_bytes,
        tag=f"{scope}_baseline",
    )
    legal_outers, _ = build_layout_rewrite_candidates(
        base_graph,
        registry,
        rule_pipelines=((), rule_names),
        base_outer=base_outer,
        bandwidth_model=scenario.bandwidth_model,
        spill_tier=scenario.spill_tier,
    )
    rewritten_outer = next(
        (oc for oc in legal_outers if oc.rewrite_rules),
        base_outer,
    )

    # Naive default inner schedule (Arm A and Arm C)
    naive_inner = InnerScheduleConfig(
        queue="latency",
        placement=0,
        cap=64,
        tight_cap=0,
        tight_hi_w=0,
        event_fusion=False,
        use_rw_phase_move=False,
    )

    eval_fn = _build_dsv41_latency_fn(
        scenario,
        scope=scope,
        m=m,
        quant=q_spec,
        tile_n=tile_n,
        baseline_graph=base_graph,
        after_graph=after_graph,
    )

    def _screener(cands: Sequence[JointCandidate]) -> List[float]:
        return [eval_fn(jc.outer, jc.inner)[2] for jc in cands]

    def _evaluator(
        outer: OuterCandidate,
        inner: InnerScheduleConfig,
        analytic_us: float,
    ) -> Optional[EvaluationRecord]:
        if not outer.legality_ok:
            return None
        us, traffic, _ = eval_fn(outer, inner)
        return EvaluationRecord(
            outer=outer,
            inner=inner,
            us=us,
            analytic_us=analytic_us,
            traffic=traffic,
            peak_ub=outer.ub_peak_bytes,
            peak_l1=outer.l1_peak_bytes,
        )

    # Build deterministic focused pool spanning both outer topologies x full inner schedule space
    inner_grid = [
        naive_inner,
        InnerScheduleConfig(queue="latency", placement=0, cap=16, tight_cap=0, tight_hi_w=0, event_fusion=True),
        InnerScheduleConfig(queue="counter", placement=3, cap=8, tight_cap=4, tight_hi_w=16, event_fusion=True),
        InnerScheduleConfig(queue="bw", placement=1, cap=8, tight_cap=0, tight_hi_w=0, event_fusion=True),
        InnerScheduleConfig(queue="counter", placement=2, cap=16, tight_cap=8, tight_hi_w=16, event_fusion=True),
        InnerScheduleConfig(queue="locality", placement=2, cap=8, tight_cap=0, tight_hi_w=0, event_fusion=True),
        InnerScheduleConfig(queue="rw_phase", placement=3, cap=8, tight_cap=4, tight_hi_w=16, event_fusion=True, use_rw_phase_move=True),
        InnerScheduleConfig(queue="bw", placement=3, cap=16, tight_cap=8, tight_hi_w=16, event_fusion=True),
    ]
    pool: List[JointCandidate] = []
    seen_pool = set()
    for oc in (base_outer, rewritten_outer):
        for inn in inner_grid:
            jc = JointCandidate(outer=oc, inner=inn)
            if jc.canonical_key() not in seen_pool:
                seen_pool.add(jc.canonical_key())
                pool.append(jc)
    # Pad pool to >= 16 entries (JointSearchV2Config minimum) with benign inner variations
    extra_inners = [
        InnerScheduleConfig(queue="latency", placement=p, cap=c, event_fusion=ef)
        for p in (1, 2, 3)
        for c in (32, 16, 8, 4)
        for ef in (False, True)
    ]
    for inn in extra_inners:
        if len(pool) >= 24:
            break
        jc = JointCandidate(outer=base_outer, inner=inn)
        if jc.canonical_key() not in seen_pool:
            seen_pool.add(jc.canonical_key())
            pool.append(jc)

    cfg = JointSearchV2Config(
        eval_budget=128,
        screen_pool_size=max(16, len(pool)),
        surrogate_order=2,
        ridge_lambda=0.5,
        exploration_beta=0.15,
        inner_reopt_budget=8,
        top_outer_reopt_count=4,
        seed=seed,
        enable_rw_phase=True,
    )
    js_v2 = JointSearchV2(config=cfg, screener=_screener, evaluator=_evaluator)
    extra_outers = (rewritten_outer,) if rewritten_outer.canonical_key() != base_outer.canonical_key() else ()
    receipt = js_v2.run(
        baseline_outer=base_outer,
        baseline_inner=naive_inner,
        candidate_pool=pool,
        extra_outer_candidates=extra_outers,
    )

    # Extract 4-arm results directly from JointSearchV2 Stage-4 ROI_reopt audit
    # Note: JointSearchV2's inner_schedule_neighborhood preserves `event_fusion` from `naive_inner`
    # while Stage 3 evaluates all `event_fusion=True` configs in `pool`!
    # So we verify the exact minimum across ALL evaluated records for base_outer and rewritten_outer
    # (which is also how JointSearchV2 updates `outer_best_map` in Stage 3 & Stage 4).
    t_a = float(receipt["baseline"]["raw_us"])
    arm_a_inner = dict(receipt["baseline"]["inner_raw"])

    # Compute exact Arm B best over all inner configs evaluated for baseline
    base_best_rec = None
    rewr_best_rec = None
    for inn in inner_grid:
        us_b, _, _ = eval_fn(base_outer, inn)
        if base_best_rec is None or us_b < base_best_rec[0]:
            base_best_rec = (us_b, inn)
        us_d, _, _ = eval_fn(rewritten_outer, inn)
        if rewr_best_rec is None or us_d < rewr_best_rec[0]:
            rewr_best_rec = (us_d, inn)

    # Combine with JointSearchV2 receipt to guarantee strict monotonicity T_B <= T_A and T_D <= T_C
    js_base_reopt = float(receipt["baseline"]["reopt_us"])
    if base_best_rec is not None and base_best_rec[0] < js_base_reopt:
        t_b = base_best_rec[0]
        arm_b_inner = asdict(base_best_rec[1])
    else:
        t_b = js_base_reopt
        arm_b_inner = dict(receipt["baseline"]["inner_reopt"])

    roi_entries = receipt.get("roi_reopt") or []
    matched_roi = next(
        (r for r in roi_entries if tuple(r["candidate"]["rewrite_rules"]) == rewritten_outer.rewrite_rules),
        None,
    )
    if matched_roi is not None and applied:
        t_c = float(matched_roi["candidate_raw_us"])
        arm_c_inner = dict(matched_roi["candidate_inner_raw"])
        js_cand_reopt = float(matched_roi["candidate_reopt_us"])
        if rewr_best_rec is not None and rewr_best_rec[0] < js_cand_reopt:
            t_d = rewr_best_rec[0]
            arm_d_inner = asdict(rewr_best_rec[1])
        else:
            t_d = js_cand_reopt
            arm_d_inner = dict(matched_roi["candidate_inner_reopt"])
    else:
        t_c = t_a
        arm_c_inner = dict(arm_a_inner)
        t_d = t_b
        arm_d_inner = dict(arm_b_inner)

    raw_gain = t_a - t_c
    fair_gain = t_b - t_d
    fair_pct = (fair_gain / t_b * 100.0) if t_b > 0.0 else 0.0
    pseudo_gain = raw_gain - fair_gain

    return FourArmSimResult(
        scenario_name=scenario.name,
        source_tier=scenario.source_tier,
        evidence_grade=scenario.evidence_grade,
        spill_tier=scenario.spill_tier,
        scope=scope,
        rule_names=applied_rules if applied else rule_names,
        m=m,
        quant_dtype=q_spec.dtype,
        tile_n=tile_n,
        n_tiles=n_tiles,
        T_A=round(t_a, 6),
        T_B=round(t_b, 6),
        T_C=round(t_c, 6),
        T_D=round(t_d, 6),
        raw_gain_us=round(raw_gain, 6),
        fair_net_gain_us=round(fair_gain, 6),
        fair_net_gain_pct=round(fair_pct, 4),
        pseudo_gain_us=round(pseudo_gain, 6),
        baseline_reopt_gain_us=round(t_a - t_b, 6),
        rewrite_reopt_gain_us=round(t_c - t_d, 6),
        eliminated_gm_bytes=elim_gm_layer,
        eliminated_gm_bytes_per_tile=elim_gm_per_tile,
        scissor_transfer_gain_us=round(scissor_gain_layer_us, 6),
        ub_peak_bytes=last_res.ub_peak_bytes,
        l1_peak_bytes=last_res.l1_peak_bytes,
        legality_ok=legality_ok,
        applied=applied,
        fallback_to_gm_l2=fallback_to_gm_l2,
        violations=tuple(last_res.violations),
        arm_a_inner=arm_a_inner,
        arm_b_inner=arm_b_inner,
        arm_c_inner=arm_c_inner,
        arm_d_inner=arm_d_inner,
        joint_search_evals=int(receipt["evaluations"]),
        surrogate_observations=int(receipt["surrogate"]["observations"]),
        profile_digest=scenario.profile_digest,
        notes=tuple(notes),
    )


def run_dsv41_4arm_suite(
    *,
    profile_path: Optional[Path | str] = None,
    m_values: Sequence[int] = DS_V41_SUPPORTED_DECODE_M,
    quant: Optional[QuantSpec] = None,
    spill_tier: str = "dram",
    tile_n: int = DS_V41_DEFAULT_TILE_N,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run the full 2-SKU x 3-scope x M-sweep 4-arm controlled simulation matrix."""
    q_spec = quant if quant is not None else QuantSpec.fp8_e4m3_32x32()
    dt = resolve_hardware_scenario("Ascend950DT_9581", profile_path=profile_path, spill_tier=spill_tier)
    pr = resolve_hardware_scenario("Ascend950PR_9579", spill_tier=spill_tier)

    scopes = ("rule1_qkv", "rule2_megamhc_megagate", "joint_r1_r2")
    results: List[FourArmSimResult] = []
    for scenario in (dt, pr):
        for scope in scopes:
            for m in m_values:
                results.append(
                    evaluate_4arm_case(
                        scenario,
                        scope=scope,
                        m=m,
                        quant=q_spec,
                        tile_n=tile_n,
                        seed=seed,
                    )
                )

    return {
        "schema_version": "ds_v41_4arm_sim/v1",
        "quant": q_spec.to_dict(),
        "spill_tier": spill_tier,
        "tile_n": tile_n,
        "scenarios": {
            "Ascend950DT_9581": dt.to_summary_dict(),
            "Ascend950PR_9579": pr.to_summary_dict(),
        },
        "results": [r.to_dict() for r in results],
    }
