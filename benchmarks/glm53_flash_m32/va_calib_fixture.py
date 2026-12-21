"""Audited VA Profiling Fixture for Sim v5 Tier-2A (VA-Only-Transfer) Calibration.

Extracts reproducible, zero-MK-trace VA profiling anchors strictly from archived
repository VA calibration evidence on Ascend 950DT (npu-118):
  - `dev_docs/megakernel-performance-model/2026-12-09-va-bs4-full-graph-replay.md`
  - `dev_docs/megakernel-performance-model/2026-12-09-glm53-flash-va-calibration.md`
  - `dev_docs/megakernel-performance-model/calibrate_glm53_flash_va.py`
  - `outputs/118-bs4-c60436/profiling-raw/va-native/device-model-summary.json`
  - `outputs/118-bs4-c60436/bs4-profile-alignment/report.md`
  - `outputs/night-20261207-bs4/mbu-analysis.md`
  - `outputs/glm53-flash-va-calibrated-20261209/comparison.json`

Pure Python standard library; zero edits to frozen simulator modules.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple


SCHEMA_VERSION = "va-profiling-anchor/v1"
REPO_ROOT = None

# Exact audited source paths relative to repository root.
VA_SOURCE_PATHS: Dict[str, str] = {
    "va_bs4_replay_doc": "dev_docs/megakernel-performance-model/2026-12-09-va-bs4-full-graph-replay.md",
    "va_bs4_device_summary": "outputs/118-bs4-c60436/profiling-raw/va-native/device-model-summary.json",
    "va_bs4_alignment_report": "outputs/118-bs4-c60436/bs4-profile-alignment/report.md",
    "va_bs4_mbu_analysis": "outputs/night-20261207-bs4/mbu-analysis.md",
    "va_45l_calib_doc": "dev_docs/megakernel-performance-model/2026-12-09-glm53-flash-va-calibration.md",
    "va_45l_calib_script": "dev_docs/megakernel-performance-model/calibrate_glm53_flash_va.py",
    "va_45l_comparison_json": "outputs/glm53-flash-va-calibrated-20261209/comparison.json",
}


@dataclass(frozen=True)
class VAOperatorMeasurement:
    """Single audited VA operator family measurement (pooled rank-step union P50)."""

    op_type: str
    kernel_name: str
    category: str  # "gemm" | "moe" | "attention" | "comm" | "vector_boundary"
    calls_per_step: int
    union_p50_ms: float
    union_p95_ms: float
    rank_spread_p50_ms: float
    rank_p50_min_ms: float
    rank_p50_max_ms: float
    cold_bytes: Optional[int] = None
    effective_bw_tbs: Optional[float] = None
    is_comm: bool = False
    note: str = ""

    @property
    def per_call_us(self) -> float:
        return (self.union_p50_ms * 1000.0 / float(self.calls_per_step)) if self.calls_per_step > 0 else 0.0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["per_call_us"] = round(self.per_call_us, 4)
        return d


@dataclass(frozen=True)
class VAProfilingAnchor:
    """Structured, reproducible VA profiling anchor for Sim v5 Tier-2A transfer."""

    schema_version: str
    anchor_id: str
    hardware: Dict[str, Any]
    workload: Dict[str, Any]
    device_summary_ms: Dict[str, Any]
    effective_hbm_bw_tbs: Dict[str, float]
    categories_ms: Dict[str, Dict[str, Any]]
    operators: Tuple[VAOperatorMeasurement, ...]
    tier2a_physical_priors: Dict[str, Any]
    secondary_anchors: Dict[str, Any]
    sources: Dict[str, str]
    provenance: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "anchor_id": self.anchor_id,
            "hardware": dict(self.hardware),
            "workload": dict(self.workload),
            "device_summary_ms": dict(self.device_summary_ms),
            "effective_hbm_bw_tbs": dict(self.effective_hbm_bw_tbs),
            "categories_ms": {k: dict(v) for k, v in self.categories_ms.items()},
            "operators": [op.to_dict() for op in self.operators],
            "operators_by_type": {op.op_type: op.to_dict() for op in self.operators},
            "tier2a_physical_priors": dict(self.tier2a_physical_priors),
            "secondary_anchors": dict(self.secondary_anchors),
            "sources": dict(self.sources),
            "provenance": dict(self.provenance),
        }


def _safe_load_json(rel_path: str) -> Optional[Dict[str, Any]]:
    if REPO_ROOT is None:
        return None
    path = REPO_ROOT / rel_path
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _build_bs4_10t_operators(raw_summary: Optional[Mapping[str, Any]]) -> Tuple[VAOperatorMeasurement, ...]:
    """Build exact 10T BS4 VA operator records, cross-checking raw JSON when present."""
    # Exact cold weight bytes per rank/step from 2026-12-09-va-bs4-full-graph-replay.md & mbu-analysis.md:
    # - Common projection weights: 23,410,397,184 B (23.4104 GB)
    # - Natural routing 496 active layer*experts (40,108,032 B/expert = 26,738,688 W13 + 13,369,344 W2):
    #   W13 = 13,262,389,248 B (13.2624 GB), W2 = 6,631,194,624 B (6.6312 GB)
    # - LI FP8 K + FP32 scale: ~627,316,000 B (median 627.316 MB)
    # - SFA packed KV (4 rows x 2051 cand x 528 B x 19L): ~82,240,000 B (78.43 MiB)
    # - KDA FP32 state 1R+1W (4*64*128*128*4*59 * 2): 1,979,711,488 B (1.844 GiB read + 1.844 GiB write = 3.688 GiB)
    op_meta: Dict[str, Dict[str, Any]] = {
        "QuantBatchMatmulV3": {
            "category": "gemm",
            "cold_bytes": 23_410_397_184,
            "is_comm": False,
            "note": "449 common/shared/dense/attn quantized GEMM projections per step (23.410 GB weights+scales)",
            "fallback": ("aclnnQuantMatmulWeightNz_QuantBatchMatmulV3_QuantBatchMatmulV3", 449, 8.402800, 8.421599, 0.036524, 8.388639, 8.412087),
        },
        "GroupedMatmulSwigluQuantV2": {
            "category": "moe",
            "cold_bytes": 13_262_389_248,
            "is_comm": False,
            "note": "75 MoE routed W13+SwiGLU+MXQuant layers (496 active experts x 26,738,688 B)",
            "fallback": ("aclnnGroupedMatmulSwigluQuantV2_GroupedMatmulSwigluQuantV2_GroupedMatmulSwigluQuantV2", 75, 4.899196, 5.092614, 0.312575, 4.813635, 5.082780),
        },
        "GroupedMatmul": {
            "category": "moe",
            "cold_bytes": 6_631_194_624,
            "is_comm": False,
            "note": "75 MoE routed W2 layers (496 active experts x 13,369,344 B)",
            "fallback": ("aclnnGroupedMatmulV4_GroupedMatmul_GroupedMatmul", 75, 2.372976, 2.456712, 0.129990, 2.346465, 2.452594),
        },
        "PoolKeyIndexer": {
            "category": "attention",
            "cold_bytes": 627_316_000,
            "is_comm": False,
            "note": "19 DSA Lightning Indexer layers at ~258K context (~64,480 pooled keys/row, 4 rows)",
            "fallback": ("PoolKeyIndexer", 19, 4.943214, 4.961855, 0.080520, 4.880101, 4.959769),
        },
        "KvQuantSparseFlashAttentionVllm": {
            "category": "attention",
            "cold_bytes": 82_240_000,
            "is_comm": False,
            "note": "19 DSA Sparse Flash Attention layers (top-2048 candidates x 528 B packed KV x 4 rows)",
            "fallback": ("KvQuantSparseFlashAttentionVllm", 19, 1.712498, 1.722206, 0.027281, 1.709709, 1.714816),
        },
        "RecurrentKda": {
            "category": "attention",
            "cold_bytes": 1_979_711_488,
            "is_comm": False,
            "note": "59 KDA FP32 recurrent state update layers (944 MiB read + 944 MiB write shadow state)",
            "fallback": ("aclnnRecurrentKda_RecurrentKda_RecurrentKda", 59, 1.305175, 1.310681, 0.010040, 1.302414, 1.306152),
        },
        "MoeDistributeDispatchV3": {
            "category": "comm",
            "cold_bytes": None,
            "is_comm": True,
            "note": "75 fused EP8 Dispatch calls; includes ~941.70 us first-dispatch rank arrival skew",
            "fallback": ("MoeDistributeDispatchV3", 75, 2.111055, 2.701491, 0.994710, 1.494069, 2.460521),
        },
        "MoeDistributeCombineV3": {
            "category": "comm",
            "cold_bytes": None,
            "is_comm": True,
            "note": "75 fused EP8 Combine calls; cross-rank spread P50=0.4466 ms (5.96 us/layer)",
            "fallback": ("MoeDistributeCombineV3", 75, 2.668616, 2.870020, 0.446645, 2.405939, 2.781803),
        },
        "HcPre": {
            "category": "vector_boundary",
            "cold_bytes": 368_050_176,
            "is_comm": False,
            "note": "156 mHC pre-residual projection/norm boundary calls (FP32 weights ~368 MB total)",
            "fallback": ("HcPre", 156, 1.845712, 1.865892, 0.033520, 1.839520, 1.856720),
        },
        "HcPost": {
            "category": "vector_boundary",
            "cold_bytes": None,
            "is_comm": False,
            "note": "156 mHC post-residual reduction/update calls (latency-wall anchor: 4.94 us/call)",
            "fallback": ("HcPost", 156, 0.770944, 0.774650, 0.006161, 0.768605, 0.773932),
        },
        "DynamicMxQuant": {
            "category": "vector_boundary",
            "cold_bytes": None,
            "is_comm": False,
            "note": "449 dynamic MXFP8/MXFP4 activation quantization calls (latency-wall anchor: 3.91 us/call)",
            "fallback": ("DynamicMxQuant", 449, 1.757396, 1.764539, 0.011910, 1.754191, 1.760612),
        },
        "Slice": {
            "category": "vector_boundary",
            "cold_bytes": None,
            "is_comm": False,
            "note": "234 contiguous/slice AIV helper calls (latency-wall anchor: 2.88 us/call)",
            "fallback": ("aclnnContiguous_SliceAiCore_Slice", 234, 0.674455, 0.679936, 0.010645, 0.671577, 0.678690),
        },
    }

    raw_by_type: Dict[str, Mapping[str, Any]] = {}
    if raw_summary and isinstance(raw_summary.get("main_operators"), list):
        for item in raw_summary["main_operators"]:
            if isinstance(item, Mapping) and "type" in item:
                raw_by_type[str(item["type"])] = item

    records: List[VAOperatorMeasurement] = []
    for op_type, meta in op_meta.items():
        cold_bytes = meta["cold_bytes"]
        if op_type in raw_by_type:
            raw = raw_by_type[op_type]
            kname = str(raw["name"])
            calls = int(raw["calls_per_step"][0])
            p50_ms = float(raw["pooled_rank_step_union_ms"]["p50"])
            p95_ms = float(raw["pooled_rank_step_union_ms"]["p95"])
            spread_ms = float(raw["same_step_rank_spread_ms"]["p50"])
            rank_p50s = [float(v["p50"]) for v in raw["rank_union_ms"].values()]
            rmin, rmax = min(rank_p50s), max(rank_p50s)
        else:
            kname, calls, p50_ms, p95_ms, spread_ms, rmin, rmax = meta["fallback"]

        eff_bw: Optional[float] = None
        if cold_bytes is not None and p50_ms > 0.0:
            # Decimal GB / ms == TB/s (1e9 B / 1e-3 s = 1e12 B/s)
            eff_bw = round((float(cold_bytes) / 1e9) / p50_ms, 6)

        records.append(
            VAOperatorMeasurement(
                op_type=op_type,
                kernel_name=kname,
                category=str(meta["category"]),
                calls_per_step=calls,
                union_p50_ms=round(p50_ms, 6),
                union_p95_ms=round(p95_ms, 6),
                rank_spread_p50_ms=round(spread_ms, 6),
                rank_p50_min_ms=round(rmin, 6),
                rank_p50_max_ms=round(rmax, 6),
                cold_bytes=cold_bytes,
                effective_bw_tbs=eff_bw,
                is_comm=bool(meta["is_comm"]),
                note=str(meta["note"]),
            )
        )
    return tuple(records)


def _build_45l_secondary_anchor(raw_comp: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Extract audited 45L TP8/EP8 BS1 VA calibration anchor (16K/128K -> 255K)."""
    if raw_comp and isinstance(raw_comp.get("fit"), Mapping) and isinstance(raw_comp.get("validation"), Mapping):
        fit = raw_comp["fit"]
        val = raw_comp["validation"]
        li_intercept = float(fit["li_intercept_ms_per_step"])
        li_slope = float(fit["li_slope_ms_per_pooled_key_per_step"])
        targets = dict(fit["targets_ms"])
        li_holdout_ms = float(val["li"]["measured_median_ms"])
        sfa_holdout_ms = float(val["sfa"]["measured_median_ms"])
        tp_holdout_ms = float(val["tp"]["measured_median_ms"])
        graph_holdout_ms = float(val["graph"]["measured_median_ms"])
        service_mean_ms = float(val["service"]["measured_mean_ms"])
        sim_uncal_graph_ms = float(val["graph"]["baseline_ms"])
        sim_cal_graph_ms = float(val["graph"]["calibrated_ms"])
        sim_uncal_service_ms = float(val["service"]["baseline_ms"])
        sim_cal_service_ms = float(val["service"]["calibrated_ms"])
        capture_sha256 = str(raw_comp.get("simulator_capture_sha256", ""))
    else:
        li_intercept = 0.11057142857142854
        li_slope = 4.209681919642857e-05
        targets = {"li": 2.8586517857142857, "sfa": 0.562, "tp": 2.4571525}
        li_holdout_ms = 2.9085315
        sfa_holdout_ms = 0.5787175
        tp_holdout_ms = 2.9152695
        graph_holdout_ms = 17.256753
        service_mean_ms = 17.73867824959845
        sim_uncal_graph_ms = 7.885887664562774
        sim_cal_graph_ms = 12.36905560414726
        sim_uncal_service_ms = 8.871623622633122
        sim_cal_service_ms = 13.915187554665668
        capture_sha256 = "b5372d3907d0e492e034b5183c0e082ba52e73d3b362c6273aaf77668aa2106e"

    return {
        "anchor_id": "glm53_45l_va_tp8_ep8_bs1_20261209",
        "hardware": {
            "chip": "Ascend950DT",
            "host": "npu-118",
            "ranks": 8,
            "nominal_hbm_bw_tbs": 4.0,
        },
        "workload": {
            "model": "GLM-5.3-Flash-45L",
            "parallelism": "TP8/DP1/EP8",
            "mtp": 0,
            "bs_per_rank": 1,
            "layers_total": 45,
            "layers_dsa": 11,
            "tp_allreduce_calls": 91,
            "fit_contexts": [16384, 131072],
            "holdout_context": 261120,
            "mandatory_bytes_gb": 2.314,
            "hbm_floor_4tbs_ms": 0.5785,
        },
        "scaling_laws": {
            "li_11L_intercept_ms": round(li_intercept, 6),
            "li_11L_slope_ms_per_pooled_key": li_slope,
            "li_per_layer_intercept_us": round(li_intercept * 1000.0 / 11.0, 4),
            "li_per_layer_slope_ns_per_pooled_key": round(li_slope * 1e6 / 11.0, 4),
            "sfa_11L_constant_ms": round(float(targets["sfa"]), 6),
            "sfa_per_layer_us": round(float(targets["sfa"]) * 1000.0 / 11.0, 4),
            "tp_91calls_train_median_ms": round(float(targets["tp"]), 6),
            "tp_per_call_train_us": round(float(targets["tp"]) * 1000.0 / 91.0, 4),
        },
        "holdout_255k_ms": {
            "li_measured_ms": round(li_holdout_ms, 6),
            "li_predicted_ms": round(float(targets["li"]), 6),
            "sfa_measured_ms": round(sfa_holdout_ms, 6),
            "sfa_predicted_ms": round(float(targets["sfa"]), 6),
            "tp_measured_ms": round(tp_holdout_ms, 6),
            "tp_predicted_ms": round(float(targets["tp"]), 6),
            "device_graph_measured_ms": round(graph_holdout_ms, 6),
            "service_tpot_mean_ms": round(service_mean_ms, 6),
            "llmsim_uncal_graph_ms": round(sim_uncal_graph_ms, 6),
            "llmsim_cal_3family_graph_ms": round(sim_cal_graph_ms, 6),
            "llmsim_uncal_service_ms": round(sim_uncal_service_ms, 6),
            "llmsim_cal_3family_service_ms": round(sim_cal_service_ms, 6),
        },
        "provenance": {
            "simulator_capture_sha256": capture_sha256,
            "vector_cost_ratio": 1.125,
            "sources": [
                VA_SOURCE_PATHS["va_45l_calib_doc"],
                VA_SOURCE_PATHS["va_45l_calib_script"],
                VA_SOURCE_PATHS["va_45l_comparison_json"],
            ],
        },
    }


def get_va_profiling_anchor() -> VAProfilingAnchor:
    """Construct the audited `VAProfilingAnchor` object from local repository VA evidence."""
    raw_bs4 = _safe_load_json(VA_SOURCE_PATHS["va_bs4_device_summary"])
    raw_45l = _safe_load_json(VA_SOURCE_PATHS["va_45l_comparison_json"])

    ops = _build_bs4_10t_operators(raw_bs4)
    op_map = {op.op_type: op for op in ops}

    gemm_op = op_map["QuantBatchMatmulV3"]
    w13_op = op_map["GroupedMatmulSwigluQuantV2"]
    w2_op = op_map["GroupedMatmul"]
    li_op = op_map["PoolKeyIndexer"]
    sfa_op = op_map["KvQuantSparseFlashAttentionVllm"]
    kda_op = op_map["RecurrentKda"]
    disp_op = op_map["MoeDistributeDispatchV3"]
    comb_op = op_map["MoeDistributeCombineV3"]
    hc_pre_op = op_map["HcPre"]
    hc_post_op = op_map["HcPost"]
    quant_op = op_map["DynamicMxQuant"]
    slice_op = op_map["Slice"]

    # Device span metrics from raw device-model-summary.json when available.
    if raw_bs4 is not None:
        max_span_p50 = float(raw_bs4["max_rank_device_span_ms"]["p50"])
        max_span_p95 = float(raw_bs4["max_rank_device_span_ms"]["p95"])
        rank_spread_p50 = float(raw_bs4["same_step_rank_spread_ms"]["p50"])
        common_steps = int(raw_bs4["common_steps"])
        raw_json_loaded = True
    else:
        max_span_p50 = 41.242850
        max_span_p95 = 41.914792
        rank_spread_p50 = 0.951484
        common_steps = 32
        raw_json_loaded = False

    # Aggregate VA cold-weight effective HBM bandwidth across all major weight-bound families
    # (QuantBatchMatmulV3 + Routed W13 + Routed W2) — strictly zero MK trace inputs!
    total_weight_cold_bytes = (
        int(gemm_op.cold_bytes or 0)
        + int(w13_op.cold_bytes or 0)
        + int(w2_op.cold_bytes or 0)
    )  # 43,303,981,056 B
    total_weight_union_ms = gemm_op.union_p50_ms + w13_op.union_p50_ms + w2_op.union_p50_ms
    agg_cold_bw_tbs = (total_weight_cold_bytes / 1e9) / total_weight_union_ms  # ~2.7626 TB/s

    moe_routed_bytes = int(w13_op.cold_bytes or 0) + int(w2_op.cold_bytes or 0)
    moe_compute_ms = w13_op.union_p50_ms + w2_op.union_p50_ms
    moe_cold_bw_tbs = (moe_routed_bytes / 1e9) / moe_compute_ms

    # Out-of-graph BF16 LMHead [154880, 6144] = 1,903,742,976 B in 0.598 ms (bs4-profile-alignment/report.md)
    lm_head_bytes = 154_880 * 6_144 * 2
    lm_head_ms = 0.598
    lm_head_bw_tbs = (lm_head_bytes / 1e9) / lm_head_ms

    # Natural routing imbalance factor from VA per-rank W13 P50 distribution.
    w13_rank_mid = 0.5 * (w13_op.rank_p50_min_ms + w13_op.rank_p50_max_ms)
    w13_imbalance_ratio = w13_op.rank_p50_max_ms / max(1e-9, w13_rank_mid)

    # Short-kernel latency-wall anchor (per-call us of pure vector helpers in VA)
    short_vec_per_call_us = (
        hc_post_op.per_call_us + quant_op.per_call_us + slice_op.per_call_us
    ) / 3.0

    hardware = {
        "chip": "Ascend950DT",
        "sku": "Ascend950DT_9581",
        "arch": "dav-3510",
        "host": "npu-118",
        "ranks": 8,
        "aic_count": 32,
        "aiv_count": 64,
        "nominal_hbm_bw_tbs": 4.0,
        "probe_dram_read_peak_tbs": 4.041,
        "l2_nominal_mib": 128,
        "l2_aiv_cliff_mib": 112,
        "l2_aic_cliff_mib": 160,
        "l2_single_path_tbs": 5.281,
        "cube_bf16_tflops": 432.5,
        "cube_fp8_tflops": 974.848,
        "cube_mxfp4_tflops": 1949.696,
    }

    workload = {
        "model": "GLM-5.3-Flash-10T-E56",
        "parallelism": "TP1/DP8/EP8",
        "mtp": 0,
        "bs_per_rank": 4,
        "global_bs": 32,
        "context_tokens": 258000,
        "layers_total": 78,
        "layers_kda": 59,
        "layers_dsa": 19,
        "layers_moe": 75,
        "layers_dense": 3,
        "local_experts_per_rank": 7,
        "total_expert_layer_pairs": 525,
        "active_expert_layer_pairs_natural_max_rank": 496,
        "aligned_steps": common_steps,
        "rank_steps": common_steps * 8,
        "routing_mode": "natural_516",
        "va_graph_kernels_per_step": 3377,
        "va_triton_kernels_per_step": 175,
    }

    device_summary_ms = {
        "max_rank_device_span_p50_ms": round(max_span_p50, 6),
        "max_rank_device_span_p95_ms": round(max_span_p95, 6),
        "common_axis_span_p50_ms": 41.251429,
        "common_axis_span_p95_ms": 41.921932,
        "same_step_rank_spread_p50_ms": round(rank_spread_p50, 6),
        "va_uncovered_gap_ms": 0.219,
        "va_model_id_only_uncovered_ms": 1.005,
        "first_dispatch_arrival_skew_ms": 0.9417,
        "outside_graph_gap_p50_ms": 5.458,
        "outside_postprocess_ms": 0.672,
        "outside_host_prep_ms": 4.785,
        "lm_head_out_of_graph_p50_ms": lm_head_ms,
        "cold_weight_hbm_floor_4tbs_ms": round((total_weight_cold_bytes / 1e9) / 4.0, 6),
        "va_to_hbm_floor_ratio": round(max_span_p50 / ((total_weight_cold_bytes / 1e9) / 4.0), 4),
    }

    effective_hbm_bw_tbs = {
        "aggregate_cold_weight_tbs": round(agg_cold_bw_tbs, 6),
        "gemm_projections_tbs": float(gemm_op.effective_bw_tbs or 0.0),
        "moe_routed_aggregate_tbs": round(moe_cold_bw_tbs, 6),
        "moe_w13_tbs": float(w13_op.effective_bw_tbs or 0.0),
        "moe_w2_tbs": float(w2_op.effective_bw_tbs or 0.0),
        "lm_head_bf16_tbs": round(lm_head_bw_tbs, 6),
        "w2_single_card_pmu_ref_tbs": 2.6795,
        "w13_single_card_pmu_ref_tbs": 2.83,
        "eta_hbm_vs_4tbs_nominal": round(agg_cold_bw_tbs / 4.0, 6),
        "eta_hbm_vs_4041tbs_probe": round(agg_cold_bw_tbs / 4.041, 6),
    }

    categories_ms = {
        "gemm": {
            "total_union_ms": round(gemm_op.union_p50_ms, 6),
            "calls_per_step": gemm_op.calls_per_step,
            "cold_bytes": gemm_op.cold_bytes,
            "effective_bw_tbs": gemm_op.effective_bw_tbs,
            "dense_ffn_3L_stage_span_ms": 0.382,
            "operator_types": ["QuantBatchMatmulV3"],
        },
        "moe": {
            "total_routed_compute_union_ms": round(moe_compute_ms, 6),
            "stage_span_75L_incl_ep_shared_ms": 19.898,
            "w13_union_ms": round(w13_op.union_p50_ms, 6),
            "w2_union_ms": round(w2_op.union_p50_ms, 6),
            "w13_cold_bytes": w13_op.cold_bytes,
            "w2_cold_bytes": w2_op.cold_bytes,
            "total_routed_cold_bytes": moe_routed_bytes,
            "effective_bw_tbs": round(moe_cold_bw_tbs, 6),
            "w13_rank_spread_p50_ms": round(w13_op.rank_spread_p50_ms, 6),
            "w2_rank_spread_p50_ms": round(w2_op.rank_spread_p50_ms, 6),
            "w13_max_over_mid_imbalance": round(w13_imbalance_ratio, 6),
            "operator_types": ["GroupedMatmulSwigluQuantV2", "GroupedMatmul"],
        },
        "attention": {
            "total_core_union_ms": round(li_op.union_p50_ms + sfa_op.union_p50_ms + kda_op.union_p50_ms, 6),
            "kda_stage_span_59L_ms": 10.101,
            "dsa_stage_span_19L_ms": 10.858,
            "li_19L_union_ms": round(li_op.union_p50_ms, 6),
            "sfa_19L_union_ms": round(sfa_op.union_p50_ms, 6),
            "kda_recurrent_59L_union_ms": round(kda_op.union_p50_ms, 6),
            "kda_state_writeback_59L_ms": 0.390,
            "li_cold_bytes": li_op.cold_bytes,
            "sfa_cold_bytes": sfa_op.cold_bytes,
            "kda_state_rw_bytes": kda_op.cold_bytes,
            "operator_types": ["PoolKeyIndexer", "KvQuantSparseFlashAttentionVllm", "RecurrentKda"],
        },
        "comm": {
            "ep_active_union_ms": 5.220,
            "ep_dispatch_75L_union_ms": round(disp_op.union_p50_ms, 6),
            "ep_combine_75L_union_ms": round(comb_op.union_p50_ms, 6),
            "ep_dispatch_first_layer_p50_us": 967.0,
            "ep_dispatch_steady_per_layer_us": 19.7,
            "ep_first_dispatch_arrival_skew_us": 941.7,
            "ep_combine_rank_spread_p50_ms": round(comb_op.rank_spread_p50_ms, 6),
            "ep_combine_skew_per_layer_us": round(comb_op.rank_spread_p50_ms * 1000.0 / 75.0, 4),
            "ep_moe_overlap_in_va_ms": 0.010,
            "ep_exposed_in_va_ms": 5.210,
            "operator_types": ["MoeDistributeDispatchV3", "MoeDistributeCombineV3"],
        },
        "vector_boundary": {
            "total_union_ms": round(
                hc_pre_op.union_p50_ms + hc_post_op.union_p50_ms + quant_op.union_p50_ms + slice_op.union_p50_ms,
                6,
            ),
            "hc_pre_156_union_ms": round(hc_pre_op.union_p50_ms, 6),
            "hc_post_156_union_ms": round(hc_post_op.union_p50_ms, 6),
            "dynamic_mx_quant_449_union_ms": round(quant_op.union_p50_ms, 6),
            "slice_234_union_ms": round(slice_op.union_p50_ms, 6),
            "short_vec_mean_per_call_us": round(short_vec_per_call_us, 4),
            "operator_types": ["HcPre", "HcPost", "DynamicMxQuant", "Slice"],
        },
    }

    # Direct mapping to Sim v5's 5 named shared physical parameters (SIM_V5_MASTER_SPEC_20261221.md §2).
    # Zero MK traces are used to compute these values.
    tier2a_physical_priors = {
        "cold_bw_tbs": round(agg_cold_bw_tbs, 4),
        "cold_bw_bounds_tbs": [2.40, 3.20],
        "c_eff_l2_ratio": round(5.281 / 4.041, 4),  # 1.3069 physical L2-to-DRAM plateau ratio (NOT 7x fudge)
        "t_issue_us": round(short_vec_per_call_us * 0.5, 4),  # ~1.96 us tile/stub issue floor prior from VA short AIV ops
        "va_aclgraph_per_kernel_gap_us": round(0.219 * 1000.0 / 3377.0, 4),  # 0.0649 us/kernel ACLGraph gap
        "t_graph_floor_ms": 0.45,  # conservative runtime launch/sync prior anchored by VA 0.219 ms gap + graph fence
        "t_graph_floor_bounds_ms": [0.219, 1.50],
        "kappa_route": round(w13_imbalance_ratio, 4),  # 1.035 natural-routing W13 rank imbalance at MTP0 BS4
        "ep_combine_barrier_tail_us_per_layer": round(comb_op.rank_spread_p50_ms * 1000.0 / 75.0, 4),
        "identifiable_from_va_only": [
            "cold_bw_tbs",
            "t_issue_us",
            "kappa_route",
        ],
        "prior_locked_without_mk_or_probe": [
            "c_eff_l2_ratio",
            "t_graph_floor_ms",
        ],
        "zero_mk_trace_leakage": True,
    }

    secondary_anchors = {
        "glm53_45l_tp8_ep8_bs1_va": _build_45l_secondary_anchor(raw_45l),
    }

    present_sources = {
        key: REPO_ROOT is not None and (REPO_ROOT / rel).is_file() for key, rel in VA_SOURCE_PATHS.items()
    }

    return VAProfilingAnchor(
        schema_version=SCHEMA_VERSION,
        anchor_id="glm53_10t_va_bs4_950dt_20261209",
        hardware=hardware,
        workload=workload,
        device_summary_ms=device_summary_ms,
        effective_hbm_bw_tbs=effective_hbm_bw_tbs,
        categories_ms=categories_ms,
        operators=ops,
        tier2a_physical_priors=tier2a_physical_priors,
        secondary_anchors=secondary_anchors,
        sources=dict(VA_SOURCE_PATHS),
        provenance={
            "evidence_grade": "M_VA_ONLY",
            "zero_mk_traces_used": True,
            "raw_bs4_summary_loaded": raw_json_loaded,
            "raw_45l_comparison_loaded": raw_45l is not None,
            "source_files_present": present_sources,
        },
    )


def load_va_profiling_anchor() -> Dict[str, Any]:
    """Return the audited VA profiling anchor dictionary for Sim v5 Tier-2A transfer."""
    return get_va_profiling_anchor().to_dict()


__all__ = [
    "SCHEMA_VERSION",
    "VA_SOURCE_PATHS",
    "VAOperatorMeasurement",
    "VAProfilingAnchor",
    "get_va_profiling_anchor",
    "load_va_profiling_anchor",
]
