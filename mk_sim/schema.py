"""Core data structures for Track 1 (upper bounds) and future Track 2 (DAG sim)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class HardwareSpec:
    """Hardware capacity specification (mirrors llm-sim hardware JSON)."""

    name: str
    num_aic: int = 32
    num_aiv: int = 64
    cube_fp32_tflops: float = 243.5
    cube_fp16_tflops: float = 487.0
    cube_fp8_tflops: float = 974.0
    cube_fp4_tflops: float = 1948.0
    vector_fp32_tflops: float = 30.0
    vector_fp16_tflops: float = 60.0
    mem_bw_tbs: float = 4.0
    cube_ratio: float = 0.75
    vector_ratio: float = 0.60
    mem_bw_ratio: float = 0.70
    intra_bw_gbs: float = 350.0
    intra_bw_ratio: float = 0.85
    head_time_us: float = 3.0
    rtt_us: float = 1.0
    vector_cost_ratio: float = 1.125


@dataclass
class OpRecord:
    """Single operator workload and timing record extracted from llm-sim or profiling.

    All durations are in microseconds (us); traffic in bytes; compute in FLOPs.
    """

    op_id: int
    module_name: str
    op_name: str
    family: str  # e.g. kda, li, sfa, attn_proj, moe_routed, moe_shared, ep_comm, tp_comm, mhc_norm, dense_ffn, post_backbone
    layer_idx: int  # -1 for pre/post backbone ops
    stage: str  # pre_backbone | attn | ffn | post_backbone
    layer_kind: str  # kda | dsa | dense | moe | boundary
    sync_segment_id: int  # contiguous segment between hard cross-rank / residual barriers
    op_role: str  # AIC | AIV | MIX | COMM
    is_comm: bool
    in_backbone: bool

    # Raw workloads
    cube_flops: float
    vector_flops: float
    mem_bytes: float
    mandatory_mem_bytes: float  # weights, KV cache, persistent state (cannot be UB-fused away)
    intermediate_act_bytes: float  # inter-op activation traffic potentially eliminated by UB/L2 fusion
    comm_bytes: float

    # Analytical effective times from llm-sim (already include hardware ratios & ep_ratio)
    head_us: float
    cube_us: float
    vector_us: float
    mem_us: float
    comm_us: float  # raw unhidden comm transfer + pre/post cost
    rtt_us: float
    llmsim_cost_us: float  # exact llm-sim op.get_cost_time() * 1e6 (for 1:1 parity)

    # Current-operator effective execution & hardware-pool occupancies (may be updated by calibration)
    exec_us: float  # active execution excluding head_us
    aic_occ_us: float  # AIC core-array occupancy at current op efficiency
    aiv_occ_us: float  # AIV core-array occupancy at current op efficiency
    hbm_us: float  # HBM bandwidth-time at current op efficiency
    comm_occ_us: float  # interconnect engine time (transfer + protocol/wait)

    # Pure 100%-hardware-peak reference times (undoing cube/vec/mem utilization ratios)
    peak_cube_us: float
    peak_vector_us: float
    peak_mem_us: float
    peak_comm_us: float

    # Provenance / calibration metadata
    calibrated: bool = False
    calibration_note: str = ""
    ep_scale: float = 1.0
    llmsim_dispatch_hidden_us: float = 0.0  # amount Op_dispatch subtracted internally

    @property
    def serial_us(self) -> float:
        """Unoverlapped native execution time including launch overhead."""
        return self.head_us + self.exec_us

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FusionSwitches:
    """Explicit, auditable dataflow/fusion levers for Level B (L_fused)."""

    # Fraction of intermediate inter-op activation HBM traffic eliminated by UB/L2 fusion [0, 1]
    ub_act_elim_ratio: float = 1.0
    # Shared-prefix K-page reuse for Lightning Indexer: effective time multiplier = 1 - f * r_g
    # Default disabled (0.0) unless explicitly configured (e.g., BS4 r_g=0.7488, f=0.50).
    li_page_reuse_ratio: float = 0.0
    li_mem_sensitivity_f: float = 0.50
    # Eliminate cross-rank first-dispatch arrival skew (us/step), e.g., 942 us on 10T BS4 VA
    remove_first_dispatch_skew_us: float = 0.0
    # Tile streaming overlap factor across causal chains within a stage [0, 1]:
    # 0.0 = strict op-level barrier chain, 1.0 = ideal fine-grained tile streaming (only single-tile
    # startup/drain latency remains on top of bottleneck resource pool).
    tile_stream_overlap: float = 0.85
    # Assumed number of streaming tiles along the streaming dimension (for startup/drain floor)
    stream_tiles: int = 8

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CalibrationEntry:
    """Calibration override for one operator family (or exact op_name set)."""

    target_family: str | None = None
    target_ops: list[str] = field(default_factory=list)
    layer_kind: str | None = None  # optional filter: kda | dsa | dense | moe
    measured_total_ms: float | None = None  # total active time across all matched ops
    measured_per_call_us: float | None = None  # override per op instance
    # Optional explicit resource occupancy fractions relative to measured duration.
    # When None, inferred conservatively from op_role (AIC/AIV/MIX/COMM).
    aic_occ_frac: float | None = None
    aiv_occ_frac: float | None = None
    hbm_frac: float | None = None
    comm_frac: float | None = None
    head_us: float | None = None  # optional override for launch overhead (e.g. measured gap)
    op_role: str | None = None  # optional role override (e.g. VA fused MIX vs MK split)
    note: str = ""


@dataclass
class CalibrationSpec:
    """Collection of profiling calibration entries plus measured reference anchor."""

    name: str
    description: str = ""
    source: str = ""
    measured_va_device_ms: float | None = None
    measured_va_service_ms: float | None = None
    measured_mk_device_ms: float | None = None
    measured_mk_service_ms: float | None = None
    measured_va_gap_ms: float | None = None
    first_dispatch_skew_us: float = 0.0
    entries: list[CalibrationEntry] = field(default_factory=list)


@dataclass
class SegmentBound:
    """Resource-pool and causal-path breakdown for one synchronization segment."""

    segment_id: int
    layer_idx: int
    stage: str
    layer_kind: str
    op_count: int
    serial_us: float
    no_launch_us: float
    aic_occ_us: float
    aiv_occ_us: float
    hbm_us: float
    comm_occ_us: float
    crit_path_op_barrier_us: float
    crit_path_tile_stream_us: float
    l_sched_op_overlap_us: float
    l_sched_tile_stream_us: float
    l_fused_us: float
    dominant_pool_sched: str
    dominant_pool_fused: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FamilyAblation:
    """Per-operator-family breakdown and scope-limited optimization ceilings."""

    family: str
    op_count: int
    llmsim_ms: float
    serial_ms: float
    serial_share_pct: float
    head_ms: float
    exec_ms: float
    aic_occ_ms: float
    aiv_occ_ms: float
    hbm_ms: float
    comm_occ_ms: float
    # If ONLY this family is reduced to 0 inside the stage-level schedule bound:
    stage_zero_saving_ms: float
    stage_zero_saving_pct: float
    # If ONLY this family is reduced to 0 relative to serial baseline:
    serial_zero_saving_ms: float
    serial_zero_saving_pct: float
    # Pure mandatory-HBM floor for this family (at effective BW vs peak BW):
    mandatory_hbm_eff_ms: float
    mandatory_hbm_peak_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class UpperBoundReport:
    """Complete Track 1 upper-bound analysis result."""

    scenario_name: str
    scope: str  # backbone | full
    calibrated: bool
    calibration_name: str
    hardware: HardwareSpec
    fusion_switches: FusionSwitches
    op_count: int

    # Baselines (all in ms)
    t_llmsim_org_ms: float
    t_llmsim_corrected_ms: float
    t_native_serial_ms: float
    total_head_ms: float
    total_dispatch_unhidden_ms: float

    # Progressive MegaKernel lower bounds (all in ms)
    l_no_launch_ms: float
    l_sched_op_overlap_ms: float  # Level A0: no launch + intra-stage AIC//AIV//Comm overlap (op barriers kept)
    l_sched_stage_ms: float  # Level A1: intra-stage overlap + tile-level streaming
    l_sched_global_ms: float  # Level A2: cross-layer global resource-pool ceiling
    l_fused_stage_ms: float  # Level B1: Level A1 + explicit fusion/reuse switches
    l_fused_global_ms: float  # Level B2: Level A2 + explicit fusion/reuse switches
    l_hw_peak_ref_ms: float  # Pure 100%-hardware-peak resource floor (for reference only)

    # Global resource pool sums (ms)
    pool_sums_sched_ms: dict[str, float]
    pool_sums_fused_ms: dict[str, float]
    pool_sums_peak_ms: dict[str, float]
    dominant_pool_stage: str
    dominant_pool_global: str
    dominant_pool_fused: str

    # Speedup ceilings relative to T_native_serial (and real measured VA/MK if provided)
    speedups_vs_serial: dict[str, float]
    reduction_pct_vs_serial: dict[str, float]
    measured_refs_ms: dict[str, float | None]
    speedups_vs_measured_va: dict[str, float]
    speedups_vs_measured_mk: dict[str, float]

    # Detailed breakdowns
    fusion_lever_savings_ms: dict[str, float]
    family_ablations: list[FamilyAblation]
    stage_summary_ms: dict[str, dict[str, float]]
    segments: list[SegmentBound]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
