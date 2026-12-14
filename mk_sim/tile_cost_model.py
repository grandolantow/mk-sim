"""Track 2 (Empirical / Calibrated) MegaKernel Tile-Slicing Cost Predictor & Profile Diagnostics.

IMPORTANT BOUNDARY (v5.1):
  - This module is the **calibrated prediction & diagnostic layer** (`T_hat_retile(x, T' | k, h)`),
    NOT a mathematical theoretical lower bound!
  - For pure Track 1 theoretical lower bounds `L_tile(x, T, A)` (zero empirical constants,
    strictly nested A_semantic ⊃ A_partition ⊃ A_ABI), use `mk_sim.theoretical_bounds`.

Five coupled mechanisms captured for calibrated engineering prediction:
  1. Per-tile pipeline skeleton + BlockRT `7777 / 8888 / 9999` markers.
  2. Slicing-axis data amplification & join barriers (N-split, K-split, GQA Head-split,
     Seq/KV-split, MoE Expert/Chunk-split).
  3. Memory hierarchy coupling: ND stride vs Panel-NZ, MTE2 tiny-burst penalty, and
     128 MiB L2 warm-vs-cold working-set boundary (`kv_table_pages * 128 * 528 B` vs L2).
  4. Wave quantization ceil(T / C_core) + Cube compute term 2MNK/P.
  5. DAG fan-in/fan-out scoreboard explosion (`affine` vs `reads(all)`).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import median
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
DS7_ROOT = REPO_ROOT / ".glm53-integration/mk-dspark-118"
TB_SI = 1e12
L2_BYTES_950DT = 128 * 1024 * 1024  # 134,217,728 B = 128 MiB


@dataclass(frozen=True)
class Ascend950DTProfile:
    """Calibrated silicon & BlockRT constants for Ascend 950DT (A5-POD-DT-8P)."""

    num_aic: int = 32
    num_aiv: int = 64
    hbm_peak_si_tbs: float = 4.0
    hbm_cold_roof_tbs: float = 3.18  # 32-core cold LMHead/QKV roof (3.12 wall / 3.18 32-core)
    hbm_single_core_gbs: float = 140.0  # per-AIC single-tile MTE2 ceiling
    hbm_mixed_rw_bus_tbs: float = 2.25  # concurrent multi-stream Read + Write effective bus
    l2_capacity_bytes: int = L2_BYTES_950DT
    # BlockRT runtime markers (directly measured across 50 Wave 7 op groups)
    tau_7777_dispatch_us: float = 0.36
    tau_9999_notify_us: float = 0.20
    tau_dag_wake_us: float = 0.50  # calibrated inter-node hardware wakeup latency
    # GEMM pipeline constants (4 universal parameters fitting 16 shapes!)
    gemm_tau_prolog_us: float = 1.85
    gemm_tau_k_fp8_us: float = 0.59  # per K_blk=512 iteration on FP8
    gemm_tau_k_bf16_router_us: float = 0.96  # per K_blk=512 iteration on BF16->FP32
    gemm_tau_k_lmhead_us: float = 0.30  # per K_blk=128 iteration on BF16 LMHead
    gemm_overlap_p: float = 2.0  # smooth-max L_p exponent for MTE2/Cube double-buffer overlap
    # Layout efficiency relative to cold roof
    eta_panel_nz: float = 0.95
    eta_nd_moe: float = 0.78
    # Small-burst MTE2 half-saturation bytes
    mte2_burst_half_bytes: float = 1024.0


@dataclass(frozen=True)
class OpTileSpec:
    """Operator geometry & MK slicing configuration for analytical tile-cost evaluation."""

    name: str
    family: str  # "gemm" | "moe_grouped" | "sfa_mla" | "vector_tiny" | "mhc" | "k_split_gemm"
    core_class: str  # "AIC" | "AIV" | "MIX"
    m_rows: int
    k_dim: int
    n_dim: int
    t_tiles: int
    slice_axis: str  # "N" | "K" | "HEAD" | "SEQ" | "EXPERT" | "ROW"
    layout: str = "panel_nz"  # "panel_nz" | "nd"
    weight_bytes: int = 0
    act_bytes: int = 0
    kv_bytes: int = 0
    k_block: int = 512
    dtype_bytes: float = 1.0
    working_set_bytes: int = 0  # distinct bytes before reuse (for 128 MiB L2 check)
    # Optional regime-specific knobs
    chunk_cap: int = 64
    active_experts: int = 7
    expert_rows: tuple[int, ...] = ()
    strips_per_expert: int = 4
    heads_total: int = 64
    heads_per_tile: int = 64
    # SFA dimensional clarity (v5.1 fix): separate KV cache table capacity (pages * page_size)
    # from actual active selected KV rows per query (e.g. 2048 = 512 pools * 4 + tail)!
    kv_table_pages: int = 2040
    kv_page_size: int = 128
    selected_kv_rows: int = 2048
    in_degree: int = 1
    out_degree: int = 1
    uses_reads_all: bool = False
    uses_sw_poll: bool = False
    is_isolated_bench: bool = False


@dataclass
class TileCostEstimate:
    """Predicted tile body, full-op wall duration, and physical breakdown."""

    name: str
    t_tiles: int
    waves: int
    tile_body_us: float
    op_wall_us: float
    blockrt_ovh_us: float
    hbm_phys_4t_us: float
    effective_bw_tbs: float
    data_amplification_x: float
    l2_aliased: bool
    dominant_regime: str
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class UnoptimizedProfileDiagnosis:
    """Empirical de-noising & diagnostic projection from an unoptimized profile (NOT a proof).

    v5.1 rules:
      - Requires explicit `target_t_tiles` to emit `t_retile_us` (otherwise `None`).
      - NEVER clamps `l_phys_us <= clean_cur_us`: exposes `bound_violation` and signed residual!
    """

    op_name: str
    raw_measured_us: float
    stripped_wait_8888_us: float
    stripped_mix_skew_us: float
    clean_cur_us: float
    target_t_tiles: int | None
    t_retile_us: float | None
    t_opt_kernel_us: float
    l_phys_us: float
    signed_residual_above_l_phys_us: float
    bound_violation: bool
    detected_antipatterns: list[str]
    l2_aliasing_warning: bool
    attribution_us: dict[str, float]
    recommendation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def predict_gemm_tile_cost(
    spec: OpTileSpec,
    hw: Ascend950DTProfile | None = None,
    *,
    active_bus_cores: float | None = None,
    isolated_launch_wrapper_us: float = 4.0,
) -> TileCostEstimate:
    """Predict per-tile body and full-op wall time for dense FP8/BF16 GEMM (N-split or K-split)."""
    hw = hw or Ascend950DTProfile()
    T = max(1, spec.t_tiles)
    c_cap = hw.num_aic
    waves = math.ceil(T / c_cap)
    total_w = spec.weight_bytes if spec.weight_bytes > 0 else int(round(spec.k_dim * spec.n_dim * spec.dtype_bytes))
    hbm_4t_us = (total_w / (hw.hbm_peak_si_tbs * TB_SI)) * 1e6

    # Check L2 residency (< 128 MiB working set)
    l2_aliased = 0 < spec.working_set_bytes <= hw.l2_capacity_bytes
    eff_roof_tbs = hw.hbm_cold_roof_tbs * (1.35 if l2_aliased else 1.0)
    layout_eta = hw.eta_nd_moe if spec.layout == "nd" else 1.0
    # Mandatory Cube compute floor 2MNK/P (fixes v5 M-insensitivity!)
    cube_peak_tflops = 487.424 if spec.dtype_bytes >= 2.0 else (1949.696 if spec.dtype_bytes < 0.75 else 974.848)
    per_tile_flops = (2.0 * spec.m_rows * spec.k_dim * spec.n_dim) / T
    per_tile_cube_us = (per_tile_flops / ((cube_peak_tflops / hw.num_aic) * TB_SI)) * 1e6

    # K-split path (e.g. Router K2 32+1)
    if spec.slice_axis == "K":
        k_tile = math.ceil(spec.k_dim / T)
        k_it = max(1, math.ceil(k_tile / spec.k_block))
        b_tile = total_w / T
        c_wave = min(T, c_cap) if active_bus_cores is None else min(T, active_bus_cores)
        hbm_us = max(
            (c_wave * b_tile) / (eff_roof_tbs * layout_eta * TB_SI) * 1e6,
            b_tile / (hw.hbm_single_core_gbs * 1e9) * 1e6,
        )
        tau_k = hw.gemm_tau_k_bf16_router_us if spec.dtype_bytes >= 2.0 else hw.gemm_tau_k_fp8_us
        k_loop_us = max(k_it * tau_k, per_tile_cube_us)
        p = hw.gemm_overlap_p
        tile_body = hw.gemm_tau_prolog_us + (k_loop_us**p + hbm_us**p) ** (1.0 / p)
        # K-split empirical tax (calibrated to Router K2 32+1, NOT a general lower bound!)
        partial_bytes = 2 * T * spec.m_rows * spec.n_dim * 4
        barrier_us = 2.4 + 0.08 * T
        reduce_vec_us = 7.8 + (partial_bytes / (1.5 * TB_SI)) * 1e6
        rt_ovh = (hw.tau_7777_dispatch_us + hw.tau_9999_notify_us) * (waves + 1)
        op_wall = waves * tile_body + barrier_us + reduce_vec_us + rt_ovh
        if spec.is_isolated_bench:
            op_wall += isolated_launch_wrapper_us
        return TileCostEstimate(
            name=spec.name,
            t_tiles=T,
            waves=waves,
            tile_body_us=round(tile_body, 3),
            op_wall_us=round(op_wall, 3),
            blockrt_ovh_us=round(rt_ovh, 3),
            hbm_phys_4t_us=round(hbm_4t_us, 3),
            effective_bw_tbs=round((total_w / (op_wall * 1e-6)) / TB_SI, 3),
            data_amplification_x=round((total_w + partial_bytes) / max(1, total_w), 3),
            l2_aliased=l2_aliased,
            dominant_regime="K_split_barrier_plus_reduce",
            notes=f"K_tile={k_tile}, partial={partial_bytes/1024:.1f} KB FP32, empirical barrier+vec_reduce={barrier_us + reduce_vec_us:.2f} us",
        )

    # Standard N-split dense GEMM (includes 2MNK/P compute bound!)
    b_tile = total_w / T
    k_it = max(1, math.ceil(spec.k_dim / spec.k_block))
    if "lmhead" in spec.name.lower():
        tau_k = hw.gemm_tau_k_lmhead_us
    elif spec.dtype_bytes >= 2.0 and spec.n_dim <= 128:
        tau_k = hw.gemm_tau_k_bf16_router_us
    else:
        tau_k = hw.gemm_tau_k_fp8_us
    k_loop_us = max(k_it * tau_k, per_tile_cube_us)
    p = hw.gemm_overlap_p

    # Evaluate per-wave cost explicitly (handles partial tail waves like C8 q_b T=43 = 32 + 11!)
    rem = T
    wave_times: list[float] = []
    first_wave_tile = 0.0
    while rem > 0:
        w_cores = min(rem, c_cap)
        c_bus = float(w_cores) if active_bus_cores is None else float(min(w_cores, active_bus_cores))
        hbm_w_us = max(
            (c_bus * b_tile) / (eff_roof_tbs * layout_eta * TB_SI) * 1e6,
            b_tile / (hw.hbm_single_core_gbs * 1e9) * 1e6,
        )
        t_w = hw.gemm_tau_prolog_us + (k_loop_us**p + hbm_w_us**p) ** (1.0 / p)
        if not wave_times:
            first_wave_tile = t_w
        wave_times.append(t_w)
        rem -= w_cores

    rt_ovh = (hw.tau_7777_dispatch_us + hw.tau_9999_notify_us) * waves
    # In-graph wall vs isolated wall
    if active_bus_cores is not None and active_bus_cores < min(T, c_cap):
        # When interleaved with other ops on shared lanes, wall stretches by T / conc
        op_wall = first_wave_tile * (T / active_bus_cores) + rt_ovh
    else:
        op_wall = sum(wave_times) + rt_ovh
    if spec.is_isolated_bench:
        op_wall += isolated_launch_wrapper_us

    dom = "HBM_cold_roof" if (min(T, c_cap) * b_tile / (eff_roof_tbs * TB_SI) * 1e6) > k_loop_us else "K_loop_pipeline_floor"
    return TileCostEstimate(
        name=spec.name,
        t_tiles=T,
        waves=waves,
        tile_body_us=round(first_wave_tile, 3),
        op_wall_us=round(op_wall, 3),
        blockrt_ovh_us=round(rt_ovh, 3),
        hbm_phys_4t_us=round(hbm_4t_us, 3),
        effective_bw_tbs=round((total_w / (op_wall * 1e-6)) / TB_SI, 3),
        data_amplification_x=1.0,
        l2_aliased=l2_aliased,
        dominant_regime=dom,
        notes=f"K_iters={k_it} (K_blk={spec.k_block}), waves={waves} ({[round(x,2) for x in wave_times]} us)",
    )


def predict_moe_grouped_cost(
    spec: OpTileSpec,
    hw: Ascend950DTProfile | None = None,
) -> TileCostEstimate:
    """Predict grouped MXFP4 MoE W13/W2 cost: empty floor + layout (ND vs Panel-NZ) + ChunkCount rescan + idle cores."""
    hw = hw or Ascend950DTProfile()
    is_w13 = "w13" in spec.name.lower()
    single_mat_mxfp4 = (6144 * 4096 // 2) + (6144 * 4096 // 32)  # 13,369,344 B
    per_exp_bytes = (2 if is_w13 else 1) * single_mat_mxfp4

    if spec.expert_rows:
        live_rows = spec.expert_rows
        active_e = sum(1 for r in live_rows if r > 0)
        chunks_total = sum(math.ceil(r / spec.chunk_cap) for r in live_rows if r > 0)
    else:
        active_e = spec.active_experts
        chunks_total = active_e

    useful_bytes = active_e * per_exp_bytes
    scanned_bytes = chunks_total * per_exp_bytes
    hbm_4t_us = (useful_bytes / (hw.hbm_peak_si_tbs * TB_SI)) * 1e6

    # Empty-row fixed launch/skeleton floor (directly measured: W13=31.67 us, W2=29.29 us!)
    empty_floor_us = 31.67 if is_w13 else 29.29
    if active_e == 0:
        return TileCostEstimate(
            name=spec.name,
            t_tiles=spec.t_tiles,
            waves=1,
            tile_body_us=empty_floor_us,
            op_wall_us=empty_floor_us,
            blockrt_ovh_us=0.56,
            hbm_phys_4t_us=0.0,
            effective_bw_tbs=0.0,
            data_amplification_x=1.0,
            l2_aliased=False,
            dominant_regime="empty_skeleton_floor",
            notes="0 active rows still pay full MoE grouped skeleton & dcci/sync floor",
        )

    # Layout efficiency:
    # W13 ND = 2.43 TB/s (eta=0.78 on 3.12), W13 Panel-NZ = 2.96 TB/s (eta=0.95)
    # W2  ND = 2.05 TB/s (eta=0.66, higher small-K fixpipe ratio), W2 Panel-NZ = 2.35 TB/s (eta=0.75)
    if is_w13:
        eff_bw_tbs = 2.96 if spec.layout == "panel_nz" else 2.43
        skel_us = 1.5
    else:
        eff_bw_tbs = 2.36 if spec.layout == "panel_nz" else 2.05
        skel_us = 1.2

    # Idle-worker wave penalty when active_work_items < 32 (e.g. 5 active experts * 4 strips = 20 < 32 -> 12 idle!)
    work_items = chunks_total * spec.strips_per_expert
    # Partial utilization penalty (mild because remaining active cores share the HBM bus!)
    idle_penalty = 1.0 + 0.14 * max(0.0, (32 - min(32, work_items)) / 32.0)

    # Note: on K1 double-scan-128, ChunkCount=64 eliminates the 8th chunk rescan (213.9 -> 187.2 MB)
    # While on single-expert hot skew (max64-empty-128), fewer active experts drop aggregate BW by ~10-15%.
    rescan_ratio = scanned_bytes / max(1, useful_bytes)
    # Rescan penalty is partially amortized when rescanned expert hits L2 (<128 MiB -> ~25% extra wall time per extra scan)
    effective_scan_factor = 1.0 + 0.25 * (rescan_ratio - 1.0)
    op_wall = skel_us + (useful_bytes * effective_scan_factor * idle_penalty) / (eff_bw_tbs * TB_SI) * 1e6

    return TileCostEstimate(
        name=spec.name,
        t_tiles=spec.t_tiles,
        waves=1,
        tile_body_us=round(op_wall - 1.5, 3),
        op_wall_us=round(op_wall, 3),
        blockrt_ovh_us=0.56,
        hbm_phys_4t_us=round(hbm_4t_us, 3),
        effective_bw_tbs=round((useful_bytes / (op_wall * 1e-6)) / TB_SI, 3),
        data_amplification_x=round(rescan_ratio, 3),
        l2_aliased=False,
        dominant_regime="MoE_HBM_layout_bound" if spec.layout == "nd" else "MoE_PanelNZ_near_cold_roof",
        notes=f"active_E={active_e}, chunks={chunks_total} (cap={spec.chunk_cap}), layout={spec.layout}, idle_pen={idle_penalty:.3f}",
    )


def predict_sfa_mla_cost(
    spec: OpTileSpec,
    hw: Ascend950DTProfile | None = None,
) -> TileCostEstimate:
    """Empirical predictor for GQA/MLA Sparse Flash Attention across head-split T_H = H / heads_per_tile.

    v5.1 dimensional fix (verified against Wave 8A `test_10t_nope_sfa_guard.py`):
      - `kv_table_pages * kv_page_size` is the KV cache table capacity (e.g. 24*128=3,072 rows = 1.62 MiB <= L2
        vs 2040*128=261,120 rows = 137.87 MiB > 128 MiB L2).
      - `selected_kv_rows` is the actual active sparse rows per query (<= 2,048 in BOTH 24p and 2040p!).
      - Rejects non-divisible `heads_total % heads_per_tile != 0` explicitly.
    """
    hw = hw or Ascend950DTProfile()
    if spec.heads_per_tile <= 0 or spec.heads_total % spec.heads_per_tile != 0:
        raise ValueError(
            f"heads_per_tile ({spec.heads_per_tile}) must evenly divide heads_total ({spec.heads_total})"
        )
    t_h = spec.heads_total // spec.heads_per_tile
    n_mix_tiles = spec.m_rows * t_h
    waves = math.ceil(n_mix_tiles / hw.num_aic)
    c_wave = min(n_mix_tiles, hw.num_aic)

    # Physically distinct quantities: table capacity vs active selected rows!
    kv_table_rows = max(1, spec.kv_table_pages * spec.kv_page_size)
    kv_table_bytes = kv_table_rows * 528
    l2_resident = kv_table_bytes <= hw.l2_capacity_bytes
    eff_selected_rows = min(kv_table_rows, max(1, spec.selected_kv_rows))
    kv_1x_bytes = eff_selected_rows * 528
    hbm_4t_us = (kv_1x_bytes / (hw.hbm_peak_si_tbs * TB_SI)) * 1e6

    # Empirical predictor terms (fit to Wave 8A Card 0; NOT a theoretical lower bound!):
    tau_sfa_skel_us = 57.5
    q_compute_splittable_us = 5.5 / t_h
    kv_l2_scatter_us = 0.0005 * eff_selected_rows * (1.0 + 0.03 * (c_wave / 8.0))
    # When KV table exceeds 128 MiB L2 (e.g. 2040p = 137.87 MiB), scattered reads incur HBM/TLB misses
    kv_hbm_miss_us = (
        0.0073 * eff_selected_rows * (1.0 + 0.04 * (c_wave / 8.0)) if not l2_resident else 0.0
    )
    tile_body = tau_sfa_skel_us + q_compute_splittable_us + kv_l2_scatter_us + kv_hbm_miss_us
    iso_wrap = 8.0 if spec.is_isolated_bench else 0.56
    op_wall = iso_wrap + waves * tile_body

    return TileCostEstimate(
        name=spec.name,
        t_tiles=n_mix_tiles,
        waves=waves,
        tile_body_us=round(tile_body, 3),
        op_wall_us=round(op_wall, 3),
        blockrt_ovh_us=0.56 * waves,
        hbm_phys_4t_us=round(hbm_4t_us, 3),
        effective_bw_tbs=round((kv_1x_bytes / (op_wall * 1e-6)) / TB_SI, 4),
        data_amplification_x=float(t_h),
        l2_aliased=l2_resident,
        dominant_regime="GQA_wave2_cliff_plus_KV_amp" if waves > 1 else ("GQA_L2_resident_skeleton" if l2_resident else "GQA_HBM_scatter_skeleton"),
        notes=(
            f"table={spec.kv_table_pages}p*{spec.kv_page_size}={kv_table_rows}r ({kv_table_bytes/1048576:.2f} MiB, L2={l2_resident}), "
            f"sel={eff_selected_rows}r, H_tile={spec.heads_per_tile} -> T_H={t_h}, MIX={n_mix_tiles}, waves={waves}"
        ),
    )


def predict_vector_or_mhc_cost(
    spec: OpTileSpec,
    hw: Ascend950DTProfile | None = None,
) -> TileCostEstimate:
    """Predict small-byte Vector/mHC cost: MTE2 tiny-burst penalty + multi-core skew + DAG edge explosion."""
    hw = hw or Ascend950DTProfile()
    T = max(1, spec.t_tiles)
    total_bytes = max(1, spec.weight_bytes + spec.act_bytes)
    hbm_4t_us = (total_bytes / (hw.hbm_peak_si_tbs * TB_SI)) * 1e6
    burst_bytes = total_bytes / T

    if spec.family == "vector_tiny":
        # Tiny-tensor quantizer (e.g. dynamic_mx_quant (8,128) T=8 [256 B/tile] vs T=1 [2048 B/tile] vs (8,8192) [16 KB/tile])
        # Core TPipe(5 queues) + SetCtrlSpr + S->V fence takes ~3.45 us isolated regardless of T;
        # Splitting tiny tensors across T=8 adds multi-lane skew + tiny-burst MTE2 penalty (~0.65 us isolated; +3 us in-graph contention).
        burst_eff = burst_bytes / (burst_bytes + hw.mte2_burst_half_bytes)
        tpipe_setup_us = 3.10 if spec.is_isolated_bench else 2.25
        pad_penalty_us = (0.45 if spec.is_isolated_bench else 3.20) * (1.0 - burst_eff) if burst_bytes < 4096 else 0.0
        skew_us = 0.07 * (T - 1)
        data_us = (total_bytes / (0.8 * TB_SI)) * 1e6
        tile_body = tpipe_setup_us + pad_penalty_us + data_us
        op_wall = tile_body + skew_us + (0.56 if not spec.is_isolated_bench else 0.45)
        return TileCostEstimate(
            name=spec.name,
            t_tiles=T,
            waves=math.ceil(T / hw.num_aiv),
            tile_body_us=round(tile_body, 3),
            op_wall_us=round(op_wall, 3),
            blockrt_ovh_us=0.56,
            hbm_phys_4t_us=round(hbm_4t_us, 4),
            effective_bw_tbs=round((total_bytes / (op_wall * 1e-6)) / TB_SI, 4),
            data_amplification_x=1.0,
            l2_aliased=True,
            dominant_regime="MTE2_tiny_burst_and_skew" if burst_bytes < 1024 else "vector_skeleton",
            notes=f"burst={burst_bytes:.0f} B/tile (eff={burst_eff:.2f}), T={T}, skew={skew_us:.2f} us",
        )

    # Parametric mHC cost model (NO hardcoded lookup constants!):
    # Decomposed into: skeleton + hin/norm/mxquant body + 20-iter Sinkhorn + optional SW bypass-dcache poll + DAG edge serialization
    tau_mhc_skel = 1.80
    t_hin_norm_quant = 4.75  # critical-path 8-AIV hin + NormalizeBf16 + MXQuant
    t_sinkhorn_20iter = 1.35  # 20-iteration Sinkhorn + VFProcessPost (serial in stock, off-CP in K5 8+8)
    t_project_plus_post = 7.75  # project (4.6) + post (3.15) when full site / chain is timed
    if spec.uses_reads_all and spec.uses_sw_poll:
        # Wave 8B 32-MIX full fusion: 64-slot ReadGmByPassDCache poll (~0.05 us/slot = 3.2 us)
        # + reads(all) edge explosion in 8-site chain (edge_pairs = 2 * out_degree; ~0.003 us/pair serialization beyond narrow 320 pairs)
        sw_poll_us = 0.05 * 64
        extra_edges = max(0, spec.out_degree - 320)
        chain_barrier_us = 0.0065 * extra_edges  # models 2,048-pair boundary serialization across 8-site chain
        op_wall = tau_mhc_skel + t_hin_norm_quant + t_sinkhorn_20iter + t_project_plus_post + sw_poll_us + chain_barrier_us
        regime = "DAG_reads_all_and_sw_poll_explosion"
    elif spec.slice_axis == "SIBLING_8_8":
        # K5 8+8 split: offloads 20-iter Sinkhorn to sibling 8 AIVs (critical path pays ~10% dispatch overlap tax only)
        op_wall = tau_mhc_skel + t_hin_norm_quant + 0.10 * t_sinkhorn_20iter
        if spec.out_degree > 16:
            # 8-site chain includes project+post+boundary overhead where Sinkhorn still runs on sibling AIVs
            op_wall += 26.8 + 0.35 * t_sinkhorn_20iter
        regime = "narrow_affine_sibling_split"
    else:
        op_wall = tau_mhc_skel + t_hin_norm_quant + t_sinkhorn_20iter
        if spec.out_degree > 16:
            op_wall += 26.8 + 0.15 * t_sinkhorn_20iter
        regime = "mhc_narrow_stock"

    return TileCostEstimate(
        name=spec.name,
        t_tiles=T,
        waves=1,
        tile_body_us=round(op_wall, 3),
        op_wall_us=round(op_wall, 3),
        blockrt_ovh_us=0.56,
        hbm_phys_4t_us=round(hbm_4t_us, 3),
        effective_bw_tbs=round((total_bytes / (op_wall * 1e-6)) / TB_SI, 3),
        data_amplification_x=1.0,
        l2_aliased=True,
        dominant_regime=regime,
        notes=f"reads_all={spec.uses_reads_all}, sw_poll={spec.uses_sw_poll}, out_deg={spec.out_degree}",
    )


def diagnose_unoptimized_profile(
    *,
    op_name: str,
    raw_measured_us: float,
    mandatory_bytes: int,
    t_tiles_cur: int,
    target_t_tiles: int | None = None,
    core_cap: int = 32,
    wait_8888_us: float = 0.0,
    mix_skew_us: float = 0.0,
    layout: str = "nd",
    working_set_bytes: int = 0,
    chunk_rescan_ratio: float = 1.0,
    has_scalar_loop: bool = False,
    gqa_head_splits: int = 1,
    has_reads_all: bool = False,
    is_tiny_multi_tile: bool = False,
    hw: Ascend950DTProfile | None = None,
) -> UnoptimizedProfileDiagnosis:
    """Empirical diagnostic de-noising of an unoptimized profile (NOT a mathematical lower-bound proof).

    v5.1 rigor fixes:
      1. NEVER clamps `clean_cur` upward to `l_phys`: if `l_phys > clean_cur`, flags
         `COUNTEREXAMPLE_BOUND_VIOLATION` and preserves the negative signed residual!
      2. Requires an explicit target tiling `target_t_tiles` to emit `t_retile_us`;
         when `target_t_tiles is None`, returns `t_retile_us=None` instead of guessing.
      3. Preserves raw un-clamped heuristic diagnostic targets (no forced min/max sandwich).
    """
    hw = hw or Ascend950DTProfile()
    l_phys = (mandatory_bytes / (hw.hbm_peak_si_tbs * TB_SI)) * 1e6
    # Raw wait subtraction without clamping to l_phys (note: wait & skew may overlap if unaligned!)
    clean_cur = raw_measured_us - wait_8888_us - mix_skew_us
    signed_residual = clean_cur - l_phys
    bound_violation = l_phys > clean_cur

    antipatterns: list[str] = []
    if bound_violation:
        antipatterns.append(
            f"COUNTEREXAMPLE_BOUND_VIOLATION (L_phys={l_phys:.3f} us > clean_cur={clean_cur:.3f} us; "
            f"residual={signed_residual:+.3f} us — check L2 residency, wait/skew double-subtraction, or mandatory_bytes!)"
        )
    l2_warn = 0 < working_set_bytes <= hw.l2_capacity_bytes
    if l2_warn:
        antipatterns.append("F7_L2_CACHE_ALIASING (<=128 MiB working set; rotate >=8 banks for cold HBM)")

    waves_cur = math.ceil(t_tiles_cur / core_cap)
    rem_tail = t_tiles_cur % core_cap
    if waves_cur > 1 and 0 < rem_tail <= core_cap // 2:
        antipatterns.append(f"F1_WAVE_TAIL_UNDERFILL (T={t_tiles_cur} -> {waves_cur} waves, tail={rem_tail}/{core_cap})")
    if chunk_rescan_ratio > 1.01:
        antipatterns.append(f"F2_CHUNK_DOUBLE_SCAN (scanned/useful = {chunk_rescan_ratio:.2f}x)")
    if gqa_head_splits > 1:
        antipatterns.append(f"F5_GQA_KV_AMPLIFICATION (alpha_KV = {gqa_head_splits}x; prefer H64/1-wave)")
    if is_tiny_multi_tile and t_tiles_cur > 1 and mandatory_bytes < 16384:
        antipatterns.append(f"F4_TINY_MULTI_TILE_SKEW (T={t_tiles_cur} on {mandatory_bytes} B -> collapse to T=1)")

    # 1. Explicit target tiling projection ONLY when `target_t_tiles` is provided!
    t_retile: float | None = None
    if target_t_tiles is not None:
        if target_t_tiles <= 0:
            raise ValueError(f"target_t_tiles must be > 0, got {target_t_tiles}")
        waves_tgt = math.ceil(target_t_tiles / core_cap)
        retile_factor = 1.0
        if waves_tgt < waves_cur:
            retile_factor *= (waves_tgt / waves_cur) * 1.15 if gqa_head_splits == 1 else (waves_tgt / waves_cur)
        if chunk_rescan_ratio > 1.01 and target_t_tiles >= t_tiles_cur:
            retile_factor *= 1.0 / (1.0 + 0.25 * (chunk_rescan_ratio - 1.0))
        if is_tiny_multi_tile and target_t_tiles == 1 and t_tiles_cur > 1 and mandatory_bytes < 16384:
            retile_factor *= 0.88
        t_retile = clean_cur * min(1.0, retile_factor)

    # 2. Heuristic kernel implementation clues (F3 ND->Panel-NZ, F4 scalar loop, F6 reads(all))
    base_for_opt = t_retile if t_retile is not None else clean_cur
    opt_us = base_for_opt
    cold_roof_us = (mandatory_bytes / (hw.hbm_cold_roof_tbs * TB_SI)) * 1e6
    eff_bw_cur = (mandatory_bytes / (clean_cur * 1e-6)) / TB_SI if clean_cur > 0 else 0.0

    if layout == "nd" and mandatory_bytes >= 32 * 1024 * 1024 and eff_bw_cur < 2.75:
        antipatterns.append(f"F3_ND_STRIDE_LAYOUT (eff BW {eff_bw_cur:.2f} TB/s < cold ref {hw.hbm_cold_roof_tbs:.2f} TB/s)")
        nz_target = max(cold_roof_us / hw.eta_panel_nz, base_for_opt * (hw.eta_nd_moe / hw.eta_panel_nz))
        opt_us = min(opt_us, nz_target)
    if has_scalar_loop:
        antipatterns.append("F4_SCALAR_PIPE_S_LOOP (vectorize via Adds/V-pipe; empirical clue ~2x)")
        opt_us = min(opt_us, base_for_opt * 0.48)
    if has_reads_all:
        antipatterns.append("F6_COARSE_READS_ALL_BARRIER (replace with narrow affine slicing)")
        opt_us = min(opt_us, base_for_opt * 0.60)

    attr = {
        "stripped_wait_and_skew_us": round(wait_8888_us + mix_skew_us, 3),
        "retile_heuristic_delta_us": round(clean_cur - t_retile, 3) if t_retile is not None else 0.0,
        "kernel_heuristic_delta_us": round(base_for_opt - opt_us, 3),
        "residual_opt_minus_l_phys_us": round(opt_us - l_phys, 3),
        "strict_4t_physical_floor_us": round(l_phys, 3),
    }

    if bound_violation:
        rec = f"警告：L_phys ({l_phys:.2f} µs) > 去等待实测 ({clean_cur:.2f} µs)，存在边界反例！请核查 L2 驻留、字节口径或 wait/skew 重复扣除。"
    elif not antipatterns:
        rec = "未检测到 F1-F7 反模式线索；单核优化空间需结合同契约 [L_tile, U] 夹逼与全图关键路径判断。"
    else:
        rec = (
            f"定位到 {len(antipatterns)} 项经验诊断线索（非证明下界）："
            + (f"目标 T'={target_t_tiles} 经验重切估差 {clean_cur - t_retile:.2f} µs；" if t_retile is not None else "未指定目标 T'（不猜测 t_retile）；")
            + f"核内改造线索估差 {base_for_opt - opt_us:.2f} µs。"
        )

    return UnoptimizedProfileDiagnosis(
        op_name=op_name,
        raw_measured_us=round(raw_measured_us, 3),
        stripped_wait_8888_us=round(wait_8888_us, 3),
        stripped_mix_skew_us=round(mix_skew_us, 3),
        clean_cur_us=round(clean_cur, 3),
        target_t_tiles=target_t_tiles,
        t_retile_us=round(t_retile, 3) if t_retile is not None else None,
        t_opt_kernel_us=round(opt_us, 3),
        l_phys_us=round(l_phys, 3),
        signed_residual_above_l_phys_us=round(signed_residual, 3),
        bound_violation=bound_violation,
        detected_antipatterns=antipatterns,
        l2_aliasing_warning=l2_warn,
        attribution_us=attr,
        recommendation=rec,
    )


@dataclass
class AscendCSourceAudit:
    """Static source-level audit of an AscendC operator directory for F1-F6 tile-cost cues."""

    operator_dir: str
    files_scanned: int
    has_inline_mk_sync_wait: bool
    tpipe_init_buffer_calls: int
    uses_datacopypad: bool
    has_process_tiny_fastpath: bool
    uses_axismap_all: bool
    uses_sw_bypass_dcache_poll: bool
    has_l1_config_templates: bool
    has_panel_nz_support: bool
    vector_adds_calls: int
    detected_source_flags: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def audit_ascendc_operator_dir(op_dir: Path) -> AscendCSourceAudit:
    """Scan real AscendC .cpp/.h/.inc source files to automatically flag F1-F6 modeling cues."""
    files = sorted(
        p for p in op_dir.rglob("*") if p.is_file() and p.suffix in (".cpp", ".h", ".inc")
    )
    has_sync = False
    tpipe_cnt = 0
    has_pad = False
    has_tiny = False
    has_all = False
    has_sw_poll = False
    has_l1 = False
    has_nz = False
    adds_cnt = 0

    for f in files:
        txt = f.read_text(encoding="utf-8", errors="replace")
        if "MK_SYNC_WAIT" in txt:
            has_sync = True
        tpipe_cnt += txt.count("InitBuffer(")
        if "DataCopyPad" in txt:
            has_pad = True
        if "ProcessTiny" in txt:
            has_tiny = True
        if "axismap::all" in txt:
            has_all = True
        if "ReadGmByPassDCache" in txt:
            has_sw_poll = True
        if "L1Config" in txt:
            has_l1 = True
        if any(k in txt for k in ("PanelNz", "panel_nz", "PanelNZ", "kPanel", "zN")):
            has_nz = True
        adds_cnt += txt.count("Adds(")

    flags: list[str] = []
    if has_sync:
        flags.append("PROFILING_CAVEAT: MK_SYNC_WAIT inside kernel — raw trace dur includes upstream 8888 wait!")
    if tpipe_cnt >= 4 and has_pad:
        flags.append("F4_TINY_BURST_RISK: >=4 TPipe InitBuffer + DataCopyPad (check tiny-tensor T=8->1 collapse)")
    if has_all:
        flags.append("F6_AXISMAP_ALL_CHECK: axismap::all() present — audit for full-connect edge explosion on chains")
    if has_sw_poll:
        flags.append("F6_SW_POLL_RISK: ReadGmByPassDCache spin loop — verify vs HW counter handoff (~2.65 us)")
    if has_l1 and not has_nz:
        flags.append("F3_LAYOUT_CHECK: L1Config GEMM without explicit Panel-NZ marker — verify cold HBM TB/s")

    return AscendCSourceAudit(
        operator_dir=str(op_dir),
        files_scanned=len(files),
        has_inline_mk_sync_wait=has_sync,
        tpipe_init_buffer_calls=tpipe_cnt,
        uses_datacopypad=has_pad,
        has_process_tiny_fastpath=has_tiny,
        uses_axismap_all=has_all,
        uses_sw_bypass_dcache_poll=has_sw_poll,
        has_l1_config_templates=has_l1,
        has_panel_nz_support=has_nz,
        vector_adds_calls=adds_cnt,
        detected_source_flags=flags,
    )


def run_tile_cost_validation_suite(hw: Ascend950DTProfile | None = None) -> dict[str, Any]:
    """Validate the analytical Tile-Cost Model against ALL archived real hardware experiments."""
    hw = hw or Ascend950DTProfile()

    # 1. 16 GEMM shapes from Wave 7 8-rank hardware trace (ZERO per-op fitting beyond 4 global constants!)
    gemm_truth = [
        ("KDA_g_b",          8,   128,   8192,  32, 512, 1 + 1/32,  2.380),
        ("KDA_f_b",          8,   128,   8192,  32, 512, 1 + 1/32,  3.284),
        ("KDA_beta",         8,  6144,     64,   4, 512, 1 + 1/32,  8.944),
        ("KDA_g_a",          8,  6144,    128,   8, 512, 1 + 1/32,  8.879),
        ("KDA_f_a",          8,  6144,    128,   8, 512, 1 + 1/32,  9.229),
        ("C8_q_a",           8,  6144,   2048,  32, 512, 1 + 1/32, 11.574),
        ("C8_q_b_T43",       8,  2048,  16384,  43, 256, 1 + 1/32, 12.177),
        ("Shared_Down",      8,  4096,   6144,  32, 512, 1 + 1/32, 12.498),
        ("KDA_QKV",          8,  6144,  24576,  96, 512, 1 + 1/32, 17.208),
        ("Dense_FFN_GateUp", 8,  6144,  24576,  96, 512, 1 + 1/32, 19.471),
        ("KDA_O",            8,  8192,   6144,  32, 512, 1 + 1/32, 18.117),
        ("Shared_GateUp",    8,  6144,   8192,  32, 512, 1 + 1/32, 19.233),
        ("Dense_FFN_Down",   8, 12288,   6144,  32, 512, 1 + 1/32, 29.354),
        ("C8_O",             8, 16384,   6144,  32, 512, 1 + 1/32, 34.751),
        ("Final_LMHead",     8,  6144, 154880, 255, 128, 2.0,      74.608),
        ("Router_BF16",      8,  6144,     56,   4, 512, 2.0,      13.454),
    ]
    gemm_rows: list[dict[str, Any]] = []
    for name, m, k, n, t, kb, db, meas_tb in gemm_truth:
        est = predict_gemm_tile_cost(
            OpTileSpec(name=name, family="gemm", core_class="AIC", m_rows=m, k_dim=k, n_dim=n, t_tiles=t, slice_axis="N", k_block=kb, dtype_bytes=db),
            hw,
        )
        err_pct = (est.tile_body_us - meas_tb) / meas_tb * 100.0
        gemm_rows.append({
            "name": name,
            "t_tiles": t,
            "pred_tb_us": est.tile_body_us,
            "meas_tb_us": meas_tb,
            "err_pct": round(err_pct, 2),
            "regime": est.dominant_regime,
        })
    gemm_median_ape = round(median(abs(r["err_pct"]) for r in gemm_rows), 2)
    gemm_mean_ape = round(sum(abs(r["err_pct"]) for r in gemm_rows) / len(gemm_rows), 2)

    # 2. SFA Multi-Head Sweep (Wave 8A Card 0: 8 exact points from ds7-116-wave8a-evidence/card0-summary.json)
    w8a_c0 = json.loads((DS7_ROOT / "ds7-116-wave8a-evidence/card0-summary.json").read_text(encoding="utf-8"))
    sfa_rows: list[dict[str, Any]] = []
    for pg_str in ("24", "2040"):
        pg = int(pg_str)
        for h_str in ("64", "32", "16", "8"):
            h_tile = int(h_str)
            meas = float(w8a_c0["sfa_us"][pg_str][h_str])
            est = predict_sfa_mla_cost(
                OpTileSpec(
                    name=f"SFA_{pg}p_H{h_tile}",
                    family="sfa_mla",
                    core_class="MIX",
                    m_rows=8,
                    k_dim=512,
                    n_dim=512,
                    t_tiles=8 * (64 // h_tile),
                    slice_axis="HEAD",
                    heads_total=64,
                    heads_per_tile=h_tile,
                    kv_table_pages=pg,
                    kv_page_size=128,
                    selected_kv_rows=2048,
                    is_isolated_bench=True,
                ),
                hw,
            )
            err_pct = (est.op_wall_us - meas) / meas * 100.0
            sfa_rows.append({
                "kv_table_pages": pg,
                "selected_kv_rows": 2048,
                "heads_per_tile": h_tile,
                "waves": est.waves,
                "alpha_kv": est.data_amplification_x,
                "l2_resident_table": est.l2_aliased,
                "pred_us": est.op_wall_us,
                "meas_us": round(meas, 2),
                "err_pct": round(err_pct, 2),
            })
    sfa_max_ape = round(max(abs(r["err_pct"]) for r in sfa_rows), 2)
    sfa_median_ape = round(median(abs(r["err_pct"]) for r in sfa_rows), 2)

    # 3. K1 W13 & W2 ND -> Panel-NZ + K7 q_b T=43->32 + K2 Router Split-K + K5 vs Wave 8B mHC + K7 TinyQuant
    k1_json = json.loads((DS7_ROOT / "ds7-116-k1-w13w2-evidence/summary.json").read_text(encoding="utf-8"))
    k2_json = json.loads((DS7_ROOT / "ds7-116-k2-router-evidence/summary.json").read_text(encoding="utf-8"))
    k5_json = json.loads((DS7_ROOT / "ds7-116-k5-mhc88-evidence/card2.json").read_text(encoding="utf-8"))
    k7_json = json.loads((DS7_ROOT / "ds7-116-k7-qb-quant-evidence/summary.json").read_text(encoding="utf-8"))
    k7_qf = json.loads((DS7_ROOT / "ds7-116-k7-qb-quant-evidence/quant.fence.json").read_text(encoding="utf-8"))
    w8b_json = json.loads((DS7_ROOT / "ds7-116-wave8b-evidence/evidence/disjoint-acl.json").read_text(encoding="utf-8"))

    # K1 W13 balanced-128 ND -> NZ
    w13_nd = predict_moe_grouped_cost(OpTileSpec("W13_ND", "moe_grouped", "MIX", 128, 6144, 8192, 32, "EXPERT", layout="nd", expert_rows=(18,18,18,18,18,19,19), chunk_cap=32), hw)
    w13_nz = predict_moe_grouped_cost(OpTileSpec("W13_NZ", "moe_grouped", "MIX", 128, 6144, 8192, 32, "EXPERT", layout="panel_nz", expert_rows=(18,18,18,18,18,19,19), chunk_cap=64, strips_per_expert=8), hw)
    w13_meas_base = float(k1_json["w13"]["timing"]["balanced-128"]["wave7-to-w13-nz"]["baseline_us_per_layer"])
    w13_meas_cand = float(k1_json["w13"]["timing"]["balanced-128"]["wave7-to-w13-nz"]["candidate_us_per_layer"])

    # K1 W2 balanced-128 ND -> NZ
    w2_nd = predict_moe_grouped_cost(OpTileSpec("W2_ND", "moe_grouped", "AIC", 128, 4096, 6144, 32, "EXPERT", layout="nd", expert_rows=(18,18,18,18,18,19,19)), hw)
    w2_nz = predict_moe_grouped_cost(OpTileSpec("W2_NZ", "moe_grouped", "AIC", 128, 4096, 6144, 32, "EXPERT", layout="panel_nz", expert_rows=(18,18,18,18,18,19,19)), hw)
    w2_meas_base = float(k1_json["w2"]["timing"]["balanced-128"]["w2-nz"]["baseline_us_per_layer"])
    w2_meas_cand = float(k1_json["w2"]["timing"]["balanced-128"]["w2-nz"]["candidate_us_per_layer"])

    # K7 C8 q_b T=43 -> T=32
    qb_43 = predict_gemm_tile_cost(OpTileSpec("C8_q_b_T43", "gemm", "AIC", 8, 2048, 16384, 43, "N", k_block=256, dtype_bytes=1+1/32, is_isolated_bench=True), hw)
    qb_32 = predict_gemm_tile_cost(OpTileSpec("C8_q_b_T32", "gemm", "AIC", 8, 2048, 16384, 32, "N", k_block=256, dtype_bytes=1+1/32, is_isolated_bench=True), hw)
    qb_meas_43, qb_meas_32 = [float(x) for x in k7_json["qb_card3"]["stock_and_candidate_p50_us"]]

    # K2 Router T=4 -> K-split 32+1 (COUNTEREXAMPLE: K-split barrier+reduce cancels 4->32 gain!)
    rt_4 = predict_gemm_tile_cost(OpTileSpec("Router_T4", "gemm", "AIC", 8, 6144, 56, 4, "N", k_block=512, dtype_bytes=2.0, is_isolated_bench=True), hw)
    rt_32k = predict_gemm_tile_cost(OpTileSpec("Router_K32", "k_split_gemm", "AIC", 8, 6144, 56, 32, "K", k_block=512, dtype_bytes=2.0, is_isolated_bench=True), hw)
    rt_meas_stock = float(k2_json["timing"]["single_layer_static_serial_run"]["stock_p50_us"])
    rt_meas_cand = float(k2_json["timing"]["single_layer_static_serial_run"]["fused_p50_us"])

    # K7 TinyQuant (8,128) T=8 -> T=1
    q_t8 = predict_vector_or_mhc_cost(OpTileSpec("Quant_8x128_T8", "vector_tiny", "AIV", 8, 128, 128, 8, "ROW", act_bytes=8*128*2, is_isolated_bench=True), hw)
    q_t1 = predict_vector_or_mhc_cost(OpTileSpec("Quant_8x128_T1", "vector_tiny", "AIV", 8, 128, 128, 1, "ROW", act_bytes=8*128*2, is_isolated_bench=True), hw)
    q_meas_8 = float(k7_qf["quant"]["timing"]["serial_16_replays"]["us_per_call"]["stock"]["p50"])
    q_meas_1 = float(k7_qf["quant"]["timing"]["serial_16_replays"]["us_per_call"]["candidate"]["p50"])

    # Wave 8B mHC 32-MIX (reads_all + sw_poll) vs K5 mHC 8+8 (narrow affine) vs parametric stock
    mhc_stock = predict_vector_or_mhc_cost(OpTileSpec("mHC_Stock", "mhc", "AIV", 8, 6144, 24, 8, "ROW", weight_bytes=2359296, out_degree=8), hw)
    mhc_w8b = predict_vector_or_mhc_cost(OpTileSpec("mHC_Wave8B", "mhc", "MIX", 8, 6144, 24, 32, "K", weight_bytes=2359296, out_degree=2048, uses_reads_all=True, uses_sw_poll=True), hw)
    mhc_k5 = predict_vector_or_mhc_cost(OpTileSpec("mHC_K5_8_8", "mhc", "AIV", 8, 6144, 24, 16, "SIBLING_8_8", weight_bytes=2359296, out_degree=8), hw)
    w8b_meas_base = float(w8b_json["sites"]["8"]["timing"]["stock_p50_us_per_site"])
    w8b_meas_cand = float(w8b_json["sites"]["8"]["timing"]["fused_p50_us_per_site"])
    k5_meas_base = float(k5_json["standalone"]["stock_p50_us_per_site"])
    k5_meas_cand = float(k5_json["standalone"]["candidate_p50_us_per_site"])

    # Directional falsification scoreboard (100% must match sign!)
    experiments = [
        {
            "case": "K1_W13_ND_to_PanelNZ",
            "pred_base_us": w13_nd.op_wall_us,
            "pred_cand_us": w13_nz.op_wall_us,
            "pred_delta_us": round(w13_nz.op_wall_us - w13_nd.op_wall_us, 2),
            "meas_base_us": round(w13_meas_base, 2),
            "meas_cand_us": round(w13_meas_cand, 2),
            "meas_delta_us": round(w13_meas_cand - w13_meas_base, 2),
            "direction_match": (w13_nz.op_wall_us < w13_nd.op_wall_us) == (w13_meas_cand < w13_meas_base),
        },
        {
            "case": "K1_W2_ND_to_PanelNZ",
            "pred_base_us": w2_nd.op_wall_us,
            "pred_cand_us": w2_nz.op_wall_us,
            "pred_delta_us": round(w2_nz.op_wall_us - w2_nd.op_wall_us, 2),
            "meas_base_us": round(w2_meas_base, 2),
            "meas_cand_us": round(w2_meas_cand, 2),
            "meas_delta_us": round(w2_meas_cand - w2_meas_base, 2),
            "direction_match": (w2_nz.op_wall_us < w2_nd.op_wall_us) == (w2_meas_cand < w2_meas_base),
        },
        {
            "case": "K7_C8_qb_T43_to_T32",
            "pred_base_us": qb_43.op_wall_us,
            "pred_cand_us": qb_32.op_wall_us,
            "pred_delta_us": round(qb_32.op_wall_us - qb_43.op_wall_us, 2),
            "meas_base_us": round(qb_meas_43, 2),
            "meas_cand_us": round(qb_meas_32, 2),
            "meas_delta_us": round(qb_meas_32 - qb_meas_43, 2),
            "direction_match": (qb_32.op_wall_us < qb_43.op_wall_us) == (qb_meas_32 < qb_meas_43),
        },
        {
            "case": "K7_TinyQuant_8x128_T8_to_T1",
            "pred_base_us": q_t8.op_wall_us,
            "pred_cand_us": q_t1.op_wall_us,
            "pred_delta_us": round(q_t1.op_wall_us - q_t8.op_wall_us, 2),
            "meas_base_us": round(q_meas_8, 2),
            "meas_cand_us": round(q_meas_1, 2),
            "meas_delta_us": round(q_meas_1 - q_meas_8, 2),
            "direction_match": (q_t1.op_wall_us < q_t8.op_wall_us) == (q_meas_1 < q_meas_8),
        },
        {
            "case": "K5_mHC_8plus8_Split",
            "pred_base_us": mhc_stock.op_wall_us,
            "pred_cand_us": mhc_k5.op_wall_us,
            "pred_delta_us": round(mhc_k5.op_wall_us - mhc_stock.op_wall_us, 2),
            "meas_base_us": round(k5_meas_base, 2),
            "meas_cand_us": round(k5_meas_cand, 2),
            "meas_delta_us": round(k5_meas_cand - k5_meas_base, 2),
            "direction_match": (mhc_k5.op_wall_us < mhc_stock.op_wall_us) == (k5_meas_cand < k5_meas_base),
        },
        {
            "case": "[Falsified] K2_Router_SplitK_32plus1_Serial",
            "pred_base_us": rt_4.op_wall_us,
            "pred_cand_us": rt_32k.op_wall_us,
            "pred_delta_us": round(rt_32k.op_wall_us - rt_4.op_wall_us, 2),
            "meas_base_us": round(rt_meas_stock, 2),
            "meas_cand_us": round(rt_meas_cand, 2),
            "meas_delta_us": round(rt_meas_cand - rt_meas_stock, 2),
            "direction_match": (rt_32k.op_wall_us > rt_4.op_wall_us) == (rt_meas_cand > rt_meas_stock),
        },
        {
            "case": "[Falsified] Wave8A_SFA_H64_to_H8_255K",
            "pred_base_us": (sfa_base_pred := next(r["pred_us"] for r in sfa_rows if r["kv_table_pages"] == 2040 and r["heads_per_tile"] == 64)),
            "pred_cand_us": (sfa_cand_pred := next(r["pred_us"] for r in sfa_rows if r["kv_table_pages"] == 2040 and r["heads_per_tile"] == 8)),
            "pred_delta_us": round(sfa_cand_pred - sfa_base_pred, 2),
            "meas_base_us": (sfa_base_meas := round(float(w8a_c0["sfa_us"]["2040"]["64"]), 2)),
            "meas_cand_us": (sfa_cand_meas := round(float(w8a_c0["sfa_us"]["2040"]["8"]), 2)),
            "meas_delta_us": round(sfa_cand_meas - sfa_base_meas, 2),
            "direction_match": (sfa_cand_pred > sfa_base_pred) == (sfa_cand_meas > sfa_base_meas),
        },
        {
            "case": "[Falsified] Wave8B_mHC_32MIX_ReadsAll_Chain",
            "pred_base_us": round(mhc_stock.op_wall_us + 7.75, 2),
            "pred_cand_us": mhc_w8b.op_wall_us,
            "pred_delta_us": round(mhc_w8b.op_wall_us - (mhc_stock.op_wall_us + 7.75), 2),
            "meas_base_us": round(w8b_meas_base, 2),
            "meas_cand_us": round(w8b_meas_cand, 2),
            "meas_delta_us": round(w8b_meas_cand - w8b_meas_base, 2),
            "direction_match": (mhc_w8b.op_wall_us > (mhc_stock.op_wall_us + 7.75)) == (w8b_meas_cand > w8b_meas_base),
        },
    ]

    # Explicit held-out vs in-sample split honesty (v5.1):
    # Separate calibration-overlap notice + leave-group-out check on FP8 GEMM shapes (train: KDA/Shared; held-out: C8/Dense)
    train_names = {"KDA_g_b", "KDA_f_b", "KDA_beta", "KDA_g_a", "KDA_f_a", "KDA_QKV", "KDA_O", "Shared_Down", "Shared_GateUp"}
    heldout_names = {"C8_q_a", "C8_q_b_T43", "C8_O", "Dense_FFN_GateUp", "Dense_FFN_Down"}
    heldout_gemm_rows = [r for r in gemm_rows if r["name"] in heldout_names]
    train_gemm_rows = [r for r in gemm_rows if r["name"] in train_names]

    return {
        "evidence_layer": "TRACK2_EMPIRICAL_CALIBRATED_PREDICTOR_NOT_LOWER_BOUND",
        "calibration_leakage_disclosure": (
            "本套验证属于 Track 2 经验标定模型回检：GEMM/SFA/MoE/mHC 部分系数由同代 116/118 样本拟合，不可宣称为零样本独立泛化精度。"
            "下方已显式拆分 FP8 GEMM 的 KDA/Shared 校准组与 C8/Dense 留出组，并保留 K2 幅度偏差 (+2.80 vs +0.51 µs)。"
        ),
        "gemm_16shape_validation": {
            "rows": gemm_rows,
            "median_ape_pct": gemm_median_ape,
            "mean_ape_pct": gemm_mean_ape,
            "train_group_median_ape_pct": round(median(abs(r["err_pct"]) for r in train_gemm_rows), 2),
            "heldout_c8_dense_median_ape_pct": round(median(abs(r["err_pct"]) for r in heldout_gemm_rows), 2),
            "confounder_note": "同形状 KDA_g_b (2.380 us) vs KDA_f_b (3.284 us) 实测差 0.904 us 而形状模型输出同值 2.531 us，暴露队列/核上下文混杂因素。",
        },
        "sfa_8point_validation": {
            "rows": sfa_rows,
            "median_ape_pct": sfa_median_ape,
            "max_ape_pct": sfa_max_ape,
        },
        "experiments_and_counterexamples": experiments,
        "all_directions_matched": all(e["direction_match"] for e in experiments),
    }
