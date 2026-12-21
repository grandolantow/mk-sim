"""Layer 1.5 Analytical 6-Pipe Micro-Roofline & Calibration Engine for Ascend A5 (dav-3510).

Pure standard-library incremental extension under `mk_sim.micro_roofline` (zero edits to any
frozen simulator module). Models intra-kernel concurrency across the 6 hardware execution pipes
plus Scalar/Sync:

    PIPE_MTE2  (GM/L2 -> L1 / UB, coupled to BusPhysicsV3 asymmetric L2 112/160 MiB cliff)
    PIPE_MTE1  (L1 -> L0A / L0B / UB / BT, anchored to npu-116 7 measured on-chip paths)
    PIPE_M     (Cube MMAD / MMAD_MX with fractal padding efficiency)
    PIPE_FIX   (FixPipe L0C -> GM / L0C -> UB)
    PIPE_V     (Vector AIV, ISA rates + shared UB port constraints + PIPE_V dep bubbles)
    PIPE_MTE3  (UB -> GM / UB -> L1)
    PIPE_S     (Scalar loop control, V<->S round-trips, N1 cross-core handshake tau_cc=297.3 ns)

Core steady-state initiation interval equation:

    II = max(ResMII, RecMII, BufferMII)
    T(N) = T_first + (N - 1) * II

Anchored to Grade-M Ascend 950DT silicon probes (`npu-116` 41-case & `npu-118` N1 on-chip
pipeline `eta=0.5010, tau_cc=297.3 ns`) and Grade-D Ascend 950PR derivation (`1.6 TB/s` HBM).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from mk_sim.route2.bus_physics_v3 import (
    ASCEND950PR_V3_SPEC_DEFAULTS,
    BusPhysicsV3,
    DEFAULT_V3_SPEC_DEFAULTS,
)

# Optional read-only ISA table reuse from frozen a5_theory_v7 (never modified).
try:
    from mk_sim.a5_theory_v7 import vector_isa as _VECTOR_ISA_MOD
except Exception:  # pragma: no cover - defensive fallback if fixture missing
    _VECTOR_ISA_MOD = None


# ---------------------------------------------------------------------------
# Canonical Pipe Names & Hardware Reference Constants (Ascend A5 / dav-3510)
# ---------------------------------------------------------------------------

PIPE_MTE2: str = "PIPE_MTE2"
PIPE_MTE1: str = "PIPE_MTE1"
PIPE_M: str = "PIPE_M"
PIPE_FIX: str = "PIPE_FIX"
PIPE_V: str = "PIPE_V"
PIPE_MTE3: str = "PIPE_MTE3"
PIPE_S: str = "PIPE_S"

EXECUTION_PIPES: Tuple[str, ...] = (
    PIPE_MTE2,
    PIPE_MTE1,
    PIPE_M,
    PIPE_FIX,
    PIPE_V,
    PIPE_MTE3,
)

ALL_PIPES: Tuple[str, ...] = EXECUTION_PIPES + (PIPE_S,)

# Map short blueprint / PMU pipe aliases to canonical pipe names
_PIPE_ALIASES: Dict[str, str] = {
    "PIPE_MTE2": PIPE_MTE2,
    "MTE2": PIPE_MTE2,
    "PIPE_MTE1": PIPE_MTE1,
    "MTE1": PIPE_MTE1,
    "PIPE_M": PIPE_M,
    "CUBE": PIPE_M,
    "MMAD": PIPE_M,
    "M": PIPE_M,
    "PIPE_FIX": PIPE_FIX,
    "FIX": PIPE_FIX,
    "FIXPIPE": PIPE_FIX,
    "PIPE_V": PIPE_V,
    "VEC": PIPE_V,
    "VECTOR": PIPE_V,
    "V": PIPE_V,
    "PIPE_MTE3": PIPE_MTE3,
    "MTE3": PIPE_MTE3,
    "PIPE_S": PIPE_S,
    "SYNC": PIPE_S,
    "SCALAR": PIPE_S,
    "S": PIPE_S,
}

KIB: int = 1024
MIB: int = 1 << 20

# Grade-M npu-116 measured 7 on-chip paths (TB/s aggregate across active cores)
A5_116_ONCHIP_PATHS_TBPS: Dict[str, float] = {
    "L1->L0A": 12.92,
    "L1->L0B": 12.94,
    "L1->UB": 6.76,
    "L0C->UB": 13.10,
    "L0C->GM": 2.59,
    "UB->L1": 13.51,
    "UB->GM": 5.21,
}

# Grade-M npu-116 Cube 4096^3 peak TFLOP/s (32 AIC @ 1.65 GHz)
A5_116_CUBE_TFLOPS: Dict[str, float] = {
    "bf16": 424.92,
    "fp16": 424.92,
    "fp8": 803.09,
    "fp8_e4m3": 803.09,
    "mxfp8": 803.09,
    "mxfp4": 1650.75,
    "mxfp4_e2m1": 1650.75,
}

# Fractal K block granularity k_f per dtype on dav-3510
A5_FRACTAL_K: Dict[str, int] = {
    "bf16": 16,
    "fp16": 16,
    "fp8": 32,
    "fp8_e4m3": 32,
    "mxfp8": 32,
    "mxfp4": 64,
    "mxfp4_e2m1": 64,
}

# Storage bytes per element (including MX block scales for MXFP8 33/32 and MXFP4 17/32)
DTYPE_STORAGE_BYTES: Dict[str, float] = {
    "fp32": 4.0,
    "bf16": 2.0,
    "fp16": 2.0,
    "int8": 1.0,
    "fp8": 1.0,
    "fp8_e4m3": 1.0,
    "mxfp8": 33.0 / 32.0,
    "mxfp4": 17.0 / 32.0,
    "mxfp4_e2m1": 17.0 / 32.0,
}

# Grade-M npu-118 N1 continuous on-chip pipeline calibration constants
N1_PIPELINE_ETA: float = 0.5010
N1_HANDSHAKE_NS: float = 297.3
N1_GM_L2_US: float = 1.5373
N1_SINGLE_BUF_US: float = 0.9064
N1_DOUBLE_BUF_US: float = 0.4528

# Default A5 microarchitectural latency / SRAM constants (matching sram_paths.py & blueprint)
A5_SRAM_LIMITS_KIB: Dict[str, int] = {
    "L1": 512,
    "L0A": 64,
    "L0B": 64,
    "L0C": 256,
    "UB_USER": 248,  # usable UB = (248 - dcache_kib) KiB; default dcache=32 -> 216 KiB
    "BT": 4,
    "FB0": 4,
    "FB1": 2,
}
A5_VALID_DCACHE_KIB: Tuple[int, ...] = (0, 32, 64, 128)
A5_DEFAULT_CLK_GHZ: float = 1.65
A5_VECTOR_VL_BYTES: int = 256
A5_BURST_BYTES: int = 32
A5_TAU_VS_NS: float = 55.0
A5_TAU_PIPEV_CYCLES: float = 6.0
A5_TAU_NDDMA_NS: float = 15.0
A5_DEFAULT_INTRA_OVERLAP_ETA: float = 0.92

# Grade-M npu-116 calibrated physical microarchitecture constants (W3/W3b/W4c)
A5_STANDALONE_LAUNCH_FLOOR_US: float = 5.0
A5_BATCHED_STREAM_GAP_US: float = 0.45
A5_GM_DMA_READ_LAT_US: float = 0.30
A5_GM_DMA_WRITE_LAT_US: float = 0.22
A5_SCALAR_PROLOGUE_AIV_US: float = 0.78
A5_SCALAR_PROLOGUE_MIX_US: float = 2.60
A5_PIPEV_BARRIER_CYCLES: float = 36.0
A5_CATLASS_L0_STEP_SCALAR_US: float = 0.095
A5_ND_TO_NZ_MTE2_EFF: float = 0.78
A5_PIPE_S_NON_OVERLAP_RATIO: float = 0.45
A5_PIPE_ALL_TILE_PENALTY_US: float = 0.55

LAUNCH_MODE_IN_GRAPH: str = "in_graph"
LAUNCH_MODE_STANDALONE: str = "standalone"
LAUNCH_MODE_BATCHED_STREAM: str = "batched_stream"
VALID_LAUNCH_MODES: Tuple[str, ...] = (
    LAUNCH_MODE_IN_GRAPH,
    LAUNCH_MODE_STANDALONE,
    LAUNCH_MODE_BATCHED_STREAM,
)

PARTITION_N_SPLIT: str = "n_split"
PARTITION_ROW_SPLIT: str = "row_split"
VALID_PARTITION_MODES: Tuple[str, ...] = (
    PARTITION_N_SPLIT,
    PARTITION_ROW_SPLIT,
)


def canonical_pipe_name(pipe: str) -> str:
    """Normalize any pipe alias (`CUBE`, `VEC`, `SYNC`, `PIPE_M`, ...) to canonical `PIPE_*`."""
    key = str(pipe).strip().upper()
    if key not in _PIPE_ALIASES:
        raise ValueError(f"Unknown pipe identifier: {pipe!r}")
    return _PIPE_ALIASES[key]


def _pos_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be numeric, got {type(val).__name__}")
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {val!r}")
    return f


def _nonneg_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be numeric, got {type(val).__name__}")
    f = float(val)
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
    return f


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b if a > 0 else 0


# ---------------------------------------------------------------------------
# Hardware Spec (Grade-M 950DT & Grade-D 950PR, coupled to BusPhysicsV3)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MicroHardwareSpec:
    """Ascend A5 hardware spec anchoring Layer 1.5 pipes to Grade-M 116/118 & BusPhysicsV3."""

    sku: str = "Ascend950DT_9581"
    arch: str = "dav-3510"
    grade: str = "M"
    aic_count: int = 32
    aiv_count: int = 64
    clk_ghz: float = A5_DEFAULT_CLK_GHZ
    # 7 measured npu-116 on-chip paths (aggregate TB/s)
    l1_to_l0a_tbps: float = A5_116_ONCHIP_PATHS_TBPS["L1->L0A"]
    l1_to_l0b_tbps: float = A5_116_ONCHIP_PATHS_TBPS["L1->L0B"]
    l1_to_ub_tbps: float = A5_116_ONCHIP_PATHS_TBPS["L1->UB"]
    l0c_to_ub_tbps: float = A5_116_ONCHIP_PATHS_TBPS["L0C->UB"]
    l0c_to_gm_tbps: float = A5_116_ONCHIP_PATHS_TBPS["L0C->GM"]
    ub_to_l1_tbps: float = A5_116_ONCHIP_PATHS_TBPS["UB->L1"]
    ub_to_gm_tbps: float = A5_116_ONCHIP_PATHS_TBPS["UB->GM"]
    # Cube peak TFLOP/s (32 AIC)
    cube_bf16_tflops: float = A5_116_CUBE_TFLOPS["bf16"]
    cube_fp8_tflops: float = A5_116_CUBE_TFLOPS["fp8"]
    cube_mxfp4_tflops: float = A5_116_CUBE_TFLOPS["mxfp4"]
    # Vector peak TFLOP/s (64 AIV)
    vec_fp16_tflops: float = 54.0
    vec_fp32_tflops: float = 27.0
    # L2 / HBM / BusPhysicsV3 parameters (GB/s & MiB)
    l2_single_path_gbps: float = 5281.0
    l2_aiv_cliff_mib: float = 112.0
    l2_aic_cliff_mib: float = 160.0
    dram_aic_read_gbps: float = 4041.0
    dram_aiv_read_gbps: float = 4012.0
    dram_mix_read_gbps: float = 3977.0
    dram_write_gbps: float = 3770.0
    dram_rw_mixed_gbps: float = 3025.0
    per_cluster_read_gbps: float = 164.84
    # N1 1:2 MIX calibration & microarchitectural overheads
    n1_eta: float = N1_PIPELINE_ETA
    tau_cc_ns: float = N1_HANDSHAKE_NS
    tau_vs_ns: float = A5_TAU_VS_NS
    tau_pipev_cycles: float = A5_TAU_PIPEV_CYCLES
    tau_nddma_ns: float = A5_TAU_NDDMA_NS
    intra_overlap_eta: float = A5_DEFAULT_INTRA_OVERLAP_ETA
    # Calibrated standalone launch, DMA startup, and PIPE_S physical parameters (Grade-M npu-116)
    standalone_launch_floor_us: float = A5_STANDALONE_LAUNCH_FLOOR_US
    batched_stream_gap_us: float = A5_BATCHED_STREAM_GAP_US
    gm_dma_read_lat_us: float = A5_GM_DMA_READ_LAT_US
    gm_dma_write_lat_us: float = A5_GM_DMA_WRITE_LAT_US
    scalar_prologue_aiv_us: float = A5_SCALAR_PROLOGUE_AIV_US
    scalar_prologue_mix_us: float = A5_SCALAR_PROLOGUE_MIX_US
    pipev_barrier_cycles: float = A5_PIPEV_BARRIER_CYCLES
    catlass_l0_step_scalar_us: float = A5_CATLASS_L0_STEP_SCALAR_US
    nd_to_nz_mte2_eff: float = A5_ND_TO_NZ_MTE2_EFF
    pipe_s_non_overlap_ratio: float = A5_PIPE_S_NON_OVERLAP_RATIO
    pipe_all_tile_penalty_us: float = A5_PIPE_ALL_TILE_PENALTY_US
    # Optional live BusPhysicsV3 instance for exact L2 curve interpolation
    bus_v3: Optional[BusPhysicsV3] = field(default=None, repr=False, compare=False)

    @classmethod
    def ascend_950dt(cls, bus_v3: Optional[BusPhysicsV3] = None) -> "MicroHardwareSpec":
        """Grade-M Ascend 950DT (`Ascend950DT_9581`) anchored to npu-116 + npu-118 N1."""
        if bus_v3 is not None:
            return cls.from_bus_physics_v3(bus_v3, grade="M")
        # Construct BusPhysicsV3 with Grade-M 116/118 reference values
        spec_overrides = dict(DEFAULT_V3_SPEC_DEFAULTS)
        spec_overrides.update(
            {
                "dram_read_peak_tbps": 4.041,
                "dram_aic_read_tbps": 4.041,
                "dram_aiv_read_tbps": 4.012,
                "dram_mix_read_tbps": 3.977,
                "dram_write_peak_tbps": 3.770,
                "dram_rw_mixed_tbps": 3.025,
                "per_cluster_read_gbps": 164.84,
                "l2_single_path_tbps": 5.281,
                "l2_aic_plateau_tbps": 5.281,
                "l2_aiv_plateau_tbps": 5.281,
                "l2_aiv_cliff_mib": 112,
                "l2_aic_cliff_mib": 160,
                "onchip:L1->L0A:tbps": 12.92,
                "onchip:L1->L0B:tbps": 12.94,
                "onchip:L1->UB:tbps": 6.76,
                "onchip:L0C->UB:tbps": 13.10,
                "onchip:L0C->GM:tbps": 2.59,
                "onchip:UB->L1:tbps": 13.51,
                "onchip:UB->GM:tbps": 5.21,
                "onchip_pipeline_efficiency": N1_PIPELINE_ETA,
                "cross_core_handshake_ns": N1_HANDSHAKE_NS,
            }
        )
        bv3 = BusPhysicsV3.from_hardware_profile(spec_defaults=spec_overrides)
        return cls(bus_v3=bv3)

    @classmethod
    def ascend_950pr(cls, bus_v3: Optional[BusPhysicsV3] = None) -> "MicroHardwareSpec":
        """Grade-D Ascend 950PR (`Ascend950PR_9579`, 1.6 TB/s HBM, dav-3510 on-chip)."""
        if bus_v3 is not None:
            return cls.from_bus_physics_v3(bus_v3, grade="D")
        bv3 = BusPhysicsV3.from_hardware_profile(spec_defaults=dict(ASCEND950PR_V3_SPEC_DEFAULTS))
        return cls.from_bus_physics_v3(bv3, grade="D")

    @classmethod
    def from_bus_physics_v3(
        cls,
        bus_v3: BusPhysicsV3,
        *,
        grade: Optional[str] = None,
        clk_ghz: float = A5_DEFAULT_CLK_GHZ,
    ) -> "MicroHardwareSpec":
        cfg = bus_v3.config
        resolved_grade = grade or ("M" if cfg.measured_profile_digest else "D")
        return cls(
            sku=cfg.sku,
            arch=cfg.arch,
            grade=resolved_grade,
            aic_count=cfg.aic_count,
            aiv_count=cfg.aiv_count,
            clk_ghz=clk_ghz,
            l1_to_l0a_tbps=cfg.l1_to_l0a_tbps,
            l1_to_l0b_tbps=cfg.l1_to_l0b_tbps,
            l1_to_ub_tbps=cfg.l1_to_ub_tbps,
            l0c_to_ub_tbps=cfg.l0c_to_ub_tbps,
            l0c_to_gm_tbps=cfg.l0c_to_gm_tbps,
            ub_to_l1_tbps=cfg.ub_to_l1_tbps,
            ub_to_gm_tbps=cfg.ub_to_gm_tbps,
            cube_bf16_tflops=cfg.cube_bf16_tflops,
            cube_fp8_tflops=cfg.cube_fp8_tflops,
            cube_mxfp4_tflops=cfg.cube_mxfp4_tflops,
            l2_single_path_gbps=cfg.l2_single_path_gbps,
            l2_aiv_cliff_mib=cfg.l2_aiv_cliff_mib,
            l2_aic_cliff_mib=cfg.l2_aic_cliff_mib,
            dram_aic_read_gbps=cfg.dram_aic_read_gbps,
            dram_aiv_read_gbps=cfg.dram_aiv_read_gbps,
            dram_mix_read_gbps=cfg.dram_mix_read_gbps,
            dram_write_gbps=cfg.dram_write_gbps,
            dram_rw_mixed_gbps=cfg.dram_rw_mixed_gbps,
            per_cluster_read_gbps=cfg.per_cluster_read_gbps,
            n1_eta=cfg.onchip_pipeline_efficiency,
            tau_cc_ns=cfg.cross_core_handshake_ns,
            bus_v3=bus_v3,
        )

    @property
    def tau_cc_us(self) -> float:
        return self.tau_cc_ns / 1000.0

    @property
    def tau_vs_us(self) -> float:
        return self.tau_vs_ns / 1000.0

    @property
    def tau_pipev_us(self) -> float:
        return self.tau_pipev_cycles / (self.clk_ghz * 1000.0)

    def cube_core_tflops(self, dtype: str) -> float:
        dt = dtype.lower()
        if dt in ("bf16", "fp16"):
            agg = self.cube_bf16_tflops
        elif dt in ("fp8", "fp8_e4m3", "mxfp8"):
            agg = self.cube_fp8_tflops
        elif dt in ("mxfp4", "mxfp4_e2m1"):
            agg = self.cube_mxfp4_tflops
        else:
            raise ValueError(f"Unsupported cube dtype {dtype!r}")
        return agg / float(self.aic_count)

    def onchip_core_gbps(self, path_name: str) -> float:
        """Per-core on-chip path bandwidth in GB/s (AIC paths /32, AIV paths /64)."""
        if path_name == "L1->L0A":
            return (self.l1_to_l0a_tbps * 1000.0) / self.aic_count
        if path_name == "L1->L0B":
            return (self.l1_to_l0b_tbps * 1000.0) / self.aic_count
        if path_name == "L1->UB":
            return (self.l1_to_ub_tbps * 1000.0) / self.aiv_count
        if path_name == "L0C->UB":
            return (self.l0c_to_ub_tbps * 1000.0) / self.aic_count
        if path_name == "L0C->GM":
            return (self.l0c_to_gm_tbps * 1000.0) / self.aic_count
        if path_name == "UB->L1":
            return (self.ub_to_l1_tbps * 1000.0) / self.aiv_count
        if path_name == "UB->GM":
            return (self.ub_to_gm_tbps * 1000.0) / self.aiv_count
        raise ValueError(f"Unknown on-chip path {path_name!r}")

    def effective_read_gbps(
        self,
        core_type: str,
        working_set_mib: Optional[float],
        active_cores: int,
        *,
        concurrent_write: bool = False,
    ) -> Tuple[float, float]:
        """Return `(aggregate_read_gbps, l2_hit_fraction)` coupled to BusPhysicsV3 asymmetric cliff."""
        ct = core_type.lower()
        if ct not in ("aic", "aiv", "mix"):
            raise ValueError(f"core_type must be 'aic', 'aiv', or 'mix', got {core_type!r}")
        if active_cores <= 0:
            return 0.0, 0.0
        clusters = min(self.aic_count, active_cores if ct == "aic" else _ceil_div(active_cores, 2))
        if self.bus_v3 is not None:
            if working_set_mib is None:
                ceiling = (
                    self.dram_aic_read_gbps
                    if ct == "aic"
                    else (self.dram_aiv_read_gbps if ct == "aiv" else self.dram_mix_read_gbps)
                )
                l2_hit = 0.0
            else:
                ceiling = self.bus_v3.effective_l2_read_gbps(working_set_mib, ct)
                l2_hit = self.bus_v3.l2_hit_fraction(working_set_mib, ct)
            agg = min(ceiling, self.per_cluster_read_gbps * clusters)
            if concurrent_write:
                eff = self.bus_v3.bus_efficiency()
                agg = min(agg, self.bus_v3.reconciled_b_dup_gbps(working_set_mib, ct))
                agg = max(agg * 0.5, min(agg, ceiling * eff)) if agg <= 0.0 else agg
            return agg, l2_hit

        # Analytical fallback matching BusPhysicsV3 asymmetric cliff when bus_v3 is None
        dram_r = (
            self.dram_aic_read_gbps
            if ct == "aic"
            else (self.dram_aiv_read_gbps if ct == "aiv" else self.dram_mix_read_gbps)
        )
        if working_set_mib is None:
            l2_hit = 0.0
            ceiling = dram_r
        else:
            cliff = self.l2_aic_cliff_mib if ct == "aic" else (
                self.l2_aiv_cliff_mib if ct == "aiv" else 0.5 * (self.l2_aic_cliff_mib + self.l2_aiv_cliff_mib)
            )
            onset = 0.85 * cliff
            full_spill = max(256.0, 1.6 * cliff)
            if working_set_mib <= onset:
                l2_hit = 1.0
            elif working_set_mib >= full_spill:
                l2_hit = 0.0
            else:
                l2_hit = 1.0 - (working_set_mib - onset) / (full_spill - onset)
            ceiling = dram_r + l2_hit * max(0.0, self.l2_single_path_gbps - dram_r)
        agg = min(ceiling, self.per_cluster_read_gbps * clusters)
        if concurrent_write:
            eff = min(1.0, self.dram_rw_mixed_gbps / max(1e-6, self.dram_aic_read_gbps))
            b_dup = self.dram_rw_mixed_gbps + l2_hit * max(0.0, self.l2_single_path_gbps * eff - self.dram_rw_mixed_gbps)
            agg = min(agg, b_dup)
        return agg, l2_hit

    def effective_write_gbps(
        self,
        core_type: str,
        working_set_mib: Optional[float],
        active_cores: int,
        *,
        concurrent_read: bool = False,
    ) -> float:
        """Return aggregate write bandwidth (GB/s) coupled to BusPhysicsV3."""
        if active_cores <= 0:
            return 0.0
        ct = core_type.lower()
        if self.bus_v3 is not None:
            agg = self.bus_v3.write_rate(
                active_cores if ct != "aic" else min(self.aiv_count, active_cores * 2),
                working_set_mib=working_set_mib,
                core_type=ct,
            )
            if concurrent_read:
                agg = min(agg, self.bus_v3.reconciled_b_dup_gbps(working_set_mib, ct))
            return agg
        _, l2_hit = self.effective_read_gbps(ct, working_set_mib, active_cores)
        l2_w = min(self.ub_to_gm_tbps * 1000.0, self.l2_single_path_gbps)
        ceiling = self.dram_write_gbps + l2_hit * max(0.0, l2_w - self.dram_write_gbps)
        agg = min(ceiling, 211.0 * active_cores)
        if concurrent_read:
            agg = min(agg, self.dram_rw_mixed_gbps + l2_hit * max(0.0, ceiling - self.dram_rw_mixed_gbps))
        return agg

    def l2_spill_risk(self, working_set_mib: Optional[float], role: str) -> bool:
        """True if working set crosses A5 asymmetric L2 cliff (AIV > 112 MiB or AIC > 160 MiB)."""
        if working_set_mib is None:
            return False
        r = role.upper()
        if r == "AIC":
            return working_set_mib > self.l2_aic_cliff_mib
        # AIV and MIX both suffer AIV 112 MiB asymmetric L2 cliff first
        return working_set_mib > self.l2_aiv_cliff_mib

    def ub_budget_bytes(self, dcache_kib: int = 32) -> int:
        if dcache_kib not in A5_VALID_DCACHE_KIB:
            raise ValueError(f"dcache_kib must be in {A5_VALID_DCACHE_KIB}, got {dcache_kib}")
        return (A5_SRAM_LIMITS_KIB["UB_USER"] - dcache_kib) * KIB


# ---------------------------------------------------------------------------
# Pure Physical Primitives: Fractal Eff, Strided DMA Factor, ISA Lookup, SRAM
# ---------------------------------------------------------------------------


def fractal_efficiency(m0: int, n0: int, k0: int, dtype: str = "bf16") -> float:
    """Compute Cube fractal packing efficiency in (0, 1] for `(m0, n0, k0)`."""
    if m0 <= 0 or n0 <= 0 or k0 <= 0:
        return 1.0
    dt = dtype.lower()
    if dt not in A5_FRACTAL_K:
        raise ValueError(f"Unsupported cube dtype {dtype!r}")
    kf = A5_FRACTAL_K[dt]
    m_pad = _ceil_div(m0, 16) * 16
    n_pad = _ceil_div(n0, 16) * 16
    k_pad = _ceil_div(k0, kf) * kf
    return (m0 / m_pad) * (n0 / n_pad) * (k0 / k_pad)


def strided_transfer_factor(
    row_bytes: int,
    stride_bytes: int,
    core_bw_gbps: float,
    *,
    rows_per_dma: int = 1,
    burst_bytes: int = A5_BURST_BYTES,
    tau_nddma_ns: float = A5_TAU_NDDMA_NS,
) -> float:
    """Compute 2D strided DMA efficiency multiplier `phi_stride >= 1.0` (1.0 = contiguous).

    Models both 32B burst alignment overfetch (`DataCopyPad`) and per-descriptor 2D NDDMA
    stepping overhead (`tau_nddma_ns`).
    """
    if row_bytes <= 0 or stride_bytes <= row_bytes:
        return 1.0
    _pos_float(core_bw_gbps, "core_bw_gbps")
    aligned_row = _ceil_div(row_bytes, burst_bytes) * burst_bytes
    align_factor = aligned_row / float(row_bytes)
    dma_bytes = float(row_bytes * max(1, rows_per_dma))
    t_dma_ns = dma_bytes / core_bw_gbps  # bytes / (GB/s) == ns
    step_factor = 1.0 + (tau_nddma_ns / max(1e-9, t_dma_ns))
    return align_factor * step_factor


# Fast cached Vector ISA lookup (avoids Fraction overhead inside hot <5 us loop)
_ISA_RATE_CACHE: Dict[Tuple[str, str, str, str], float] = {}


def lookup_vector_elems_per_cycle(
    op: str,
    src_dtype: str = "fp16",
    dst_dtype: Optional[str] = None,
    mode: str = "default",
) -> float:
    """Return effective elements/cycle (elements_per_cycle * issue_slots) for one AIV core.

    Uses `a5_theory_v7.vector_isa.lookup` when available, with exact A5 Regbase fallbacks.
    Strided `LoadAlign` degrades cleanly to `128B / 1-slot` (1/4 of continuous `256B / 2-slot`).
    """
    src = "fp16" if src_dtype.lower() == "bf16" else src_dtype.lower()
    dst = src if dst_dtype is None else ("fp16" if dst_dtype.lower() == "bf16" else dst_dtype.lower())
    key = (op, src, dst, mode)
    cached = _ISA_RATE_CACHE.get(key)
    if cached is not None:
        return cached

    rate_val: Optional[float] = None
    if _VECTOR_ISA_MOD is not None:
        try:
            r = _VECTOR_ISA_MOD.lookup(op, src, dst, mode=mode)
            if r is not None:
                rate_val = float(r.elements_per_cycle) * float(r.slots)
        except Exception:
            rate_val = None

    if rate_val is None:
        width = 4.0 if (src == "fp32" or dst == "fp32") else (1.0 if src in ("fp8", "int8") else 2.0)
        if op == "LoadAlign" and mode == "strided":
            rate_val = (128.0 / width) * 1.0  # 1/4 of continuous 256B x 2 slots
        elif op == "LoadAlign":
            rate_val = (256.0 / width) * 2.0
        elif op == "StoreAlign":
            rate_val = (256.0 / width) * 1.0
        elif op == "Gather":
            rate_val = (128.0 / width) * 1.0
        elif op in ("Rsqrt", "Recip", "Exp", "Sqrt", "Log"):
            # Nonlinear transcendentals run at lower throughput (~1/4-1/2 of FMA)
            rate_val = (256.0 / width) * 0.25
        elif op in ("ReduceSum", "ReduceMax", "ReduceMin", "WholeReduceSum"):
            rate_val = (256.0 / width) * 0.5
        else:
            rate_val = (256.0 / width) * 1.0

    _ISA_RATE_CACHE[key] = rate_val
    return rate_val


def ub_port_cycles(read_vl: int, write_vl: int, reg_writes: int = 0) -> int:
    """Shared AIV UB port cycle floor: `R + W <= 2 VL/cycle`, `W <= 1 VL/cycle`, `G <= 2/cycle`."""
    r = max(0, int(read_vl))
    w = max(0, int(write_vl))
    g = max(0, int(reg_writes))
    return max(_ceil_div(r + w, 2), w, _ceil_div(g, 2))


def validate_sram_footprint(
    *,
    l1_bytes: int = 0,
    l0a_bytes: int = 0,
    l0b_bytes: int = 0,
    l0c_bytes: int = 0,
    ub_bytes: int = 0,
    dcache_kib: int = 32,
) -> Tuple[bool, Tuple[str, ...]]:
    """Validate 5-level SRAM footprint against Ascend A5 (`dav-3510`) hard capacities."""
    violations: List[str] = []
    if dcache_kib not in A5_VALID_DCACHE_KIB:
        violations.append(f"invalid dcache_kib={dcache_kib} (allowed {A5_VALID_DCACHE_KIB})")
        ub_cap = (A5_SRAM_LIMITS_KIB["UB_USER"] - 32) * KIB
    else:
        ub_cap = (A5_SRAM_LIMITS_KIB["UB_USER"] - dcache_kib) * KIB

    checks = (
        ("L1", l1_bytes, A5_SRAM_LIMITS_KIB["L1"] * KIB),
        ("L0A", l0a_bytes, A5_SRAM_LIMITS_KIB["L0A"] * KIB),
        ("L0B", l0b_bytes, A5_SRAM_LIMITS_KIB["L0B"] * KIB),
        ("L0C", l0c_bytes, A5_SRAM_LIMITS_KIB["L0C"] * KIB),
        ("UB", ub_bytes, ub_cap),
    )
    for level, used, cap in checks:
        if used < 0:
            violations.append(f"{level} bytes must be >= 0, got {used}")
        elif used > cap:
            violations.append(f"{level} overflow: {used} B > {cap} B ({cap // KIB} KiB)")
    return (len(violations) == 0), tuple(violations)


# ---------------------------------------------------------------------------
# Layer 1.5 Core Data Structures & Initiation Interval (ResMII, RecMII, BufferMII)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VectorOpSpec:
    """Single Vector ISA operation within one AIV iteration."""

    op: str
    elements: int
    dtype: str = "fp16"
    dst_dtype: Optional[str] = None
    mode: str = "default"


@dataclass(frozen=True)
class RecurrenceEdge:
    """Loop-carried dependence edge `src -> dst` with latency `latency_us` and iteration `distance`."""

    src: str
    dst: str
    latency_us: float
    distance: int = 1

    def __post_init__(self) -> None:
        _nonneg_float(self.latency_us, "latency_us")
        if self.distance < 0:
            raise ValueError(f"distance must be >= 0, got {self.distance}")


@dataclass(frozen=True)
class BufferLifecycle:
    """Multi-buffered SRAM slot descriptor for `BufferMII = live_us / slots` & peak SRAM checks."""

    name: str
    level: str  # "L1" | "L0A" | "L0B" | "L0C" | "UB"
    bytes_per_slot: int
    slots: int = 2
    live_us: float = 0.0
    alignment_bytes: int = 32

    def __post_init__(self) -> None:
        if self.bytes_per_slot < 0 or self.slots < 1:
            raise ValueError(f"Invalid BufferLifecycle {self!r}")
        _nonneg_float(self.live_us, "live_us")

    @property
    def aligned_slot_bytes(self) -> int:
        return _ceil_div(self.bytes_per_slot, self.alignment_bytes) * self.alignment_bytes

    @property
    def total_bytes(self) -> int:
        return self.aligned_slot_bytes * self.slots

    @property
    def buffer_mii_us(self) -> float:
        return self.live_us / float(self.slots)


@dataclass(frozen=True)
class MicroKernelWorkload:
    """Complete per-tile iteration workload for Layer 1.5 6-pipe micro-roofline evaluation."""

    op_id: str = "micro_op"
    role: str = "MIX"  # "AIC" | "AIV" | "MIX"
    n_iter: int = 1
    n_tiles: int = 1
    active_aic: int = 32
    active_aiv: int = 64
    # Pipe 1 (PIPE_M): Cube tile dimensions per iteration
    m0: int = 0
    n0: int = 0
    k0: int = 0
    cube_dtype: str = "bf16"
    # Pipe 2 (PIPE_V): Vector ops / flops + shared UB port traffic + PIPE_V dep bubbles
    vec_ops: Tuple[VectorOpSpec, ...] = ()
    vec_flops_per_aiv: float = 0.0
    vec_dtype: str = "fp16"
    ub_read_vl: int = 0
    ub_write_vl: int = 0
    reg_writes: int = 0
    dep_v_barriers: int = 0
    # Pipe 3 (PIPE_MTE1): on-chip L1 -> L0A/L0B/UB bytes per active core per iter
    l1_to_l0a_bytes: int = 0
    l1_to_l0b_bytes: int = 0
    l1_to_ub_bytes: int = 0
    # Pipe 4 (PIPE_MTE2): GM/L2 -> L1 (AIC) & GM/L2 -> UB (AIV) bytes per active core per iter
    gm_to_l1_bytes: int = 0
    gm_to_ub_bytes: int = 0
    row_bytes: int = 0
    row_stride_bytes: int = 0
    rows_per_dma: int = 1
    working_set_mib: Optional[float] = None
    # Pipe 5 (PIPE_MTE3): UB -> GM & UB -> L1 bytes per active AIV per iter
    ub_to_gm_bytes: int = 0
    ub_to_l1_bytes: int = 0
    # Pipe 6 (PIPE_FIX): L0C -> GM & L0C -> UB bytes per active AIC per iter
    l0c_to_gm_bytes: int = 0
    l0c_to_ub_bytes: int = 0
    # Pipe 7 (PIPE_S): Scalar / Sync
    scalar_loop_us: float = 0.0
    vs_roundtrips: int = 0
    cross_core_handshakes: int = 0
    # Pipeline scheduling & buffering
    double_buffer_stages: int = 2
    pipe_all_in_loop: bool = False
    recurrences: Tuple[RecurrenceEdge, ...] = ()
    buffers: Tuple[BufferLifecycle, ...] = ()
    # Explicit SRAM totals (merged with `buffers` via max per level)
    l1_bytes: int = 0
    l0a_bytes: int = 0
    l0b_bytes: int = 0
    l0c_bytes: int = 0
    ub_bytes: int = 0
    dcache_kib: int = 32
    # Fixed launch/dispatch overhead & prologue/epilogue override
    dispatch_fix_us: float = 0.0
    extra_first_iter_us: float = 0.0
    # Calibrated physical modeling fields (neutral defaults preserve raw legacy behavior)
    launch_mode: str = LAUNCH_MODE_IN_GRAPH
    standalone_launch_floor_us: Optional[float] = None
    scalar_prologue_us: float = 0.0
    pipe_s_non_overlap_ratio: float = 0.0
    gm_read_txns: int = 0
    gm_write_txns: int = 0
    mte2_layout_eff: float = 1.0
    pipev_barrier_cycles: Optional[float] = None
    vec_tail_us: float = 0.0


@dataclass(frozen=True)
class PipeBreakdown:
    """Service time (microseconds) per iteration for all 6 execution pipes + PIPE_S."""

    pipe_mte2_us: float
    pipe_mte1_us: float
    pipe_m_us: float
    pipe_fix_us: float
    pipe_v_us: float
    pipe_mte3_us: float
    pipe_s_us: float

    def as_dict(self) -> Dict[str, float]:
        return {
            PIPE_MTE2: self.pipe_mte2_us,
            PIPE_MTE1: self.pipe_mte1_us,
            PIPE_M: self.pipe_m_us,
            PIPE_FIX: self.pipe_fix_us,
            PIPE_V: self.pipe_v_us,
            PIPE_MTE3: self.pipe_mte3_us,
            PIPE_S: self.pipe_s_us,
        }

    @property
    def execution_max_us(self) -> float:
        return max(
            self.pipe_mte2_us,
            self.pipe_mte1_us,
            self.pipe_m_us,
            self.pipe_fix_us,
            self.pipe_v_us,
            self.pipe_mte3_us,
        )

    @property
    def execution_sum_us(self) -> float:
        return (
            self.pipe_mte2_us
            + self.pipe_mte1_us
            + self.pipe_m_us
            + self.pipe_fix_us
            + self.pipe_v_us
            + self.pipe_mte3_us
        )

    @property
    def total_serial_us(self) -> float:
        return self.execution_sum_us + self.pipe_s_us

    @property
    def dominant_pipe(self) -> str:
        items = (
            (PIPE_MTE2, self.pipe_mte2_us),
            (PIPE_MTE1, self.pipe_mte1_us),
            (PIPE_M, self.pipe_m_us),
            (PIPE_FIX, self.pipe_fix_us),
            (PIPE_V, self.pipe_v_us),
            (PIPE_MTE3, self.pipe_mte3_us),
            (PIPE_S, self.pipe_s_us),
        )
        return max(items, key=lambda kv: kv[1])[0]


@dataclass(frozen=True)
class InitiationIntervalResult:
    """Modulo-scheduled steady-state initiation interval `II = max(ResMII, RecMII, BufferMII)`."""

    res_mii_us: float
    rec_mii_us: float
    buffer_mii_us: float
    ii_us: float
    ii_limiter: str  # "ResMII" | "RecMII" | "BufferMII"
    dominant_pipe: str


@dataclass(frozen=True)
class MicroRooflineResult:
    """Complete Layer 1.5 evaluation output for one workload."""

    op_id: str
    sku: str
    role: str
    pipes: PipeBreakdown
    ii: InitiationIntervalResult
    t_first_us: float
    t_steady_us: float
    t_tile_us: float
    waves: int
    t_kernel_us: float
    t_serial_us: float
    cycles_per_iter: float
    total_cycles: float
    overlap_factor: float
    dominant_pipe: str
    fractal_efficiency: float
    stride_factor: float
    l2_hit_fraction: float
    l2_spill_risk: bool
    sram_legality_ok: bool
    sram_violations: Tuple[str, ...]
    sram_totals_bytes: Dict[str, int]
    evidence_tier: str
    # Explicit separation of pure kernel body vs standalone single-op launch floor
    pure_body_us: float = 0.0
    standalone_launch_floor_us: float = A5_STANDALONE_LAUNCH_FLOOR_US
    launch_overhead_us: float = 0.0
    t_standalone_us: float = 0.0
    launch_mode: str = LAUNCH_MODE_IN_GRAPH

    def to_dict(self) -> Dict[str, Any]:
        return {
            "op_id": self.op_id,
            "sku": self.sku,
            "role": self.role,
            "pipes_us": self.pipes.as_dict(),
            "ii": asdict(self.ii),
            "t_first_us": round(self.t_first_us, 6),
            "t_steady_us": round(self.t_steady_us, 6),
            "t_tile_us": round(self.t_tile_us, 6),
            "waves": self.waves,
            "pure_body_us": round(self.pure_body_us, 6),
            "standalone_launch_floor_us": round(self.standalone_launch_floor_us, 6),
            "launch_overhead_us": round(self.launch_overhead_us, 6),
            "t_standalone_us": round(self.t_standalone_us, 6),
            "launch_mode": self.launch_mode,
            "t_kernel_us": round(self.t_kernel_us, 6),
            "t_serial_us": round(self.t_serial_us, 6),
            "cycles_per_iter": round(self.cycles_per_iter, 2),
            "total_cycles": round(self.total_cycles, 2),
            "overlap_factor": round(self.overlap_factor, 4),
            "dominant_pipe": self.dominant_pipe,
            "fractal_efficiency": round(self.fractal_efficiency, 4),
            "stride_factor": round(self.stride_factor, 4),
            "l2_hit_fraction": round(self.l2_hit_fraction, 4),
            "l2_spill_risk": self.l2_spill_risk,
            "sram_legality_ok": self.sram_legality_ok,
            "sram_violations": list(self.sram_violations),
            "sram_totals_bytes": dict(self.sram_totals_bytes),
            "evidence_tier": self.evidence_tier,
        }


def compute_launch_overhead_us(
    pure_body_us: float,
    *,
    launch_mode: str = LAUNCH_MODE_IN_GRAPH,
    standalone_launch_floor_us: float = A5_STANDALONE_LAUNCH_FLOOR_US,
    batched_stream_gap_us: float = A5_BATCHED_STREAM_GAP_US,
) -> float:
    """Compute physical launch overhead added on top of `pure_body_us`.

    - `in_graph`: 0.0 us (fused inside persistent static graph; only `dispatch_fix_us` applies).
    - `standalone`: full `standalone_launch_floor_us` (~5.0 us unpipelined ACL/graph enqueue tax).
    - `batched_stream`: back-to-back stream-pipelined benchmark (`inner_iters >= 32`), where host
      launch latency hides behind the previous kernel body, leaving
      `max(0.0, standalone_launch_floor_us - pure_body_us) + batched_stream_gap_us`.
    """
    mode = str(launch_mode).strip().lower()
    if mode not in VALID_LAUNCH_MODES:
        raise ValueError(f"launch_mode must be in {VALID_LAUNCH_MODES}, got {launch_mode!r}")
    floor_us = max(0.0, float(standalone_launch_floor_us))
    gap_us = max(0.0, float(batched_stream_gap_us))
    if mode == LAUNCH_MODE_IN_GRAPH:
        return 0.0
    if mode == LAUNCH_MODE_STANDALONE:
        return floor_us
    # LAUNCH_MODE_BATCHED_STREAM
    return max(0.0, floor_us - max(0.0, float(pure_body_us))) + gap_us


def compute_rec_mii(edges: Sequence[RecurrenceEdge]) -> float:
    """Compute exact `RecMII = max_cycle (sum d_e / sum distance_e)` across dependence cycles.

    Handles both direct self-loops (`distance >= 1`) and multi-node elementary cycles.
    Zero-distance cycles are treated as intra-iteration serial chains (`distance = 1` fallback
    if a zero-distance cycle is encountered).
    """
    if not edges:
        return 0.0
    adj: Dict[str, List[Tuple[str, float, int]]] = {}
    nodes: List[str] = []
    seen_nodes = set()
    for e in edges:
        adj.setdefault(e.src, []).append((e.dst, e.latency_us, e.distance))
        for n in (e.src, e.dst):
            if n not in seen_nodes:
                seen_nodes.add(n)
                nodes.append(n)

    max_ratio = 0.0
    node_idx = {n: i for i, n in enumerate(nodes)}

    # DFS over elementary cycles starting from each node (graph has <= ~12 stages -> <1 us)
    for start in nodes:
        s_i = node_idx[start]
        stack: List[Tuple[str, float, int, Tuple[str, ...]]] = [(start, 0.0, 0, (start,))]
        while stack:
            cur, lat_sum, dist_sum, path = stack.pop()
            for nxt, w_lat, w_dist in adj.get(cur, ()):
                if nxt == start:
                    total_lat = lat_sum + w_lat
                    total_dist = dist_sum + w_dist
                    if total_dist > 0:
                        ratio = total_lat / float(total_dist)
                    elif total_lat > 0.0:
                        ratio = total_lat
                    else:
                        ratio = 0.0
                    if ratio > max_ratio:
                        max_ratio = ratio
                elif node_idx[nxt] > s_i and nxt not in path:
                    stack.append((nxt, lat_sum + w_lat, dist_sum + w_dist, path + (nxt,)))
    return max_ratio


def compute_initiation_interval(
    pipes: PipeBreakdown,
    *,
    recurrences: Sequence[RecurrenceEdge] = (),
    buffers: Sequence[BufferLifecycle] = (),
    double_buffer_stages: int = 2,
    pipe_all_in_loop: bool = False,
    intra_overlap_eta: float = A5_DEFAULT_INTRA_OVERLAP_ETA,
    pipe_s_non_overlap_ratio: float = 0.0,
) -> InitiationIntervalResult:
    """Compute steady-state `II = max(ResMII, RecMII, BufferMII)` for one tile loop."""
    if pipe_all_in_loop or double_buffer_stages <= 1:
        # PIPE_ALL or single-buffer collapses concurrent pipe overlap into a serial loop body
        serial_body = pipes.total_serial_us
        res_mii = max(pipes.execution_max_us, pipes.pipe_s_us)
        rec_mii = compute_rec_mii(recurrences)
        buf_mii = max(
            [serial_body] + [b.buffer_mii_us for b in buffers]
        )
        ii_us = max(res_mii, rec_mii, buf_mii)
        limiter = "BufferMII" if buf_mii >= max(res_mii, rec_mii) else (
            "RecMII" if rec_mii >= res_mii else "ResMII"
        )
        return InitiationIntervalResult(
            res_mii_us=res_mii,
            rec_mii_us=rec_mii,
            buffer_mii_us=buf_mii,
            ii_us=ii_us,
            ii_limiter=limiter,
            dominant_pipe=pipes.dominant_pipe,
        )

    # Multi-buffered software pipeline (S >= 2, fine-grained HardEvent sync)
    max_exec = pipes.execution_max_us
    non_max_exec = max(0.0, pipes.execution_sum_us - max_exec)
    eta = max(0.0, min(1.0, float(intra_overlap_eta)))
    # Realistic intra-core overlap factor (eta_intra ~ 0.92 for mature CATLASS/Ping-Pong)
    overlap_res = max_exec + (1.0 - eta) * non_max_exec
    # Continuous, monotone non-decreasing PIPE_S non-overlap penalty:
    # during the overlapped window min(pipe_s, max_exec), fraction alpha_s cannot hide behind execution pipes.
    alpha_s = max(0.0, min(1.0, float(pipe_s_non_overlap_ratio)))
    if alpha_s > 0.0:
        overlap_res += alpha_s * min(pipes.pipe_s_us, max_exec)
    res_mii = max(overlap_res, pipes.pipe_s_us)

    rec_mii = compute_rec_mii(recurrences)
    explicit_buf_mii = max((b.buffer_mii_us for b in buffers), default=0.0)
    # Implicit b-slot buffer reuse bound across the active execution chain
    implicit_buf_mii = pipes.execution_sum_us / float(max(1, double_buffer_stages))
    # Only enforce implicit buffer bound when no explicit buffer lifecycles were supplied
    buf_mii = explicit_buf_mii if buffers else min(implicit_buf_mii, pipes.total_serial_us)

    ii_us = max(res_mii, rec_mii, buf_mii)
    if res_mii >= rec_mii and res_mii >= buf_mii:
        limiter = "ResMII"
    elif rec_mii >= buf_mii:
        limiter = "RecMII"
    else:
        limiter = "BufferMII"

    dom = PIPE_S if pipes.pipe_s_us >= max_exec else pipes.dominant_pipe
    return InitiationIntervalResult(
        res_mii_us=res_mii,
        rec_mii_us=rec_mii,
        buffer_mii_us=buf_mii,
        ii_us=ii_us,
        ii_limiter=limiter,
        dominant_pipe=dom,
    )


def evaluate_micro_roofline(
    workload: MicroKernelWorkload,
    hw: Optional[MicroHardwareSpec] = None,
) -> MicroRooflineResult:
    """Evaluate Layer 1.5 6-pipe micro-roofline + `II = max(ResMII, RecMII, BufferMII)`.

    Designed for `< 5 us` pure-Python evaluation latency in search inner loops.
    """
    spec = hw if hw is not None else MicroHardwareSpec.ascend_950dt()
    role = workload.role.upper()
    if role not in ("AIC", "AIV", "MIX"):
        raise ValueError(f"role must be 'AIC', 'AIV', or 'MIX', got {workload.role!r}")

    active_aic = max(0, min(spec.aic_count, workload.active_aic))
    active_aiv = max(0, min(spec.aiv_count, workload.active_aiv))
    if role == "AIC":
        active_engines = max(1, active_aic)
    elif role == "AIV":
        active_engines = max(1, active_aiv)
    else:
        # 1:2 MIX cluster count = min(active_aic, ceil(active_aiv / 2))
        active_engines = max(1, min(active_aic or 1, _ceil_div(active_aiv or 2, 2)))

    # 1. PIPE_M (Cube MMAD / MMAD_MX)
    f_eff = fractal_efficiency(workload.m0, workload.n0, workload.k0, workload.cube_dtype)
    if workload.m0 > 0 and workload.n0 > 0 and workload.k0 > 0:
        cube_flops = 2.0 * float(workload.m0) * float(workload.n0) * float(workload.k0)
        # FLOPs / (TFLOP/s * 1e6) == microseconds
        t_cube = cube_flops / (spec.cube_core_tflops(workload.cube_dtype) * 1e6 * f_eff)
    else:
        t_cube = 0.0

    # 2. PIPE_V (Vector ISA + shared UB port constraint + PIPE_V dep bubbles)
    clk_mhz = spec.clk_ghz * 1000.0  # cycles per microsecond
    t_vec_isa = 0.0
    if workload.vec_ops:
        cycles_isa = 0.0
        for vop in workload.vec_ops:
            if vop.elements <= 0:
                continue
            rate = lookup_vector_elems_per_cycle(vop.op, vop.dtype, vop.dst_dtype, vop.mode)
            cycles_isa += float(vop.elements) / max(1e-9, rate)
        t_vec_isa = cycles_isa / clk_mhz
    elif workload.vec_flops_per_aiv > 0.0:
        v_peak = spec.vec_fp32_tflops if workload.vec_dtype.lower() == "fp32" else spec.vec_fp16_tflops
        v_core_tflops = v_peak / float(spec.aiv_count)
        t_vec_isa = workload.vec_flops_per_aiv / (v_core_tflops * 1e6)

    t_vec_ports = ub_port_cycles(workload.ub_read_vl, workload.ub_write_vl, workload.reg_writes) / clk_mhz
    pipev_lat_us = (
        (float(workload.pipev_barrier_cycles) / clk_mhz)
        if workload.pipev_barrier_cycles is not None
        else spec.tau_pipev_us
    )
    t_vec = (
        max(t_vec_isa, t_vec_ports)
        + float(max(0, workload.dep_v_barriers)) * pipev_lat_us
        + max(0.0, float(workload.vec_tail_us))
    )

    # 3. PIPE_MTE1 (L1 -> L0A / L0B / UB)
    t_mte1 = 0.0
    if workload.l1_to_l0a_bytes > 0:
        t_mte1 += workload.l1_to_l0a_bytes / (1000.0 * spec.onchip_core_gbps("L1->L0A"))
    if workload.l1_to_l0b_bytes > 0:
        t_mte1 += workload.l1_to_l0b_bytes / (1000.0 * spec.onchip_core_gbps("L1->L0B"))
    if workload.l1_to_ub_bytes > 0:
        t_mte1 += workload.l1_to_ub_bytes / (1000.0 * spec.onchip_core_gbps("L1->UB"))

    # 4. PIPE_MTE2 (GM/L2 -> L1 / UB with asymmetric L2 cliff, B_dup, ND->NZ eff, and phi_stride)
    has_gm_write = (workload.ub_to_gm_bytes > 0) or (workload.l0c_to_gm_bytes > 0)
    t_mte2 = 0.0
    l2_hit = 0.0
    phi_stride = 1.0
    layout_eff = max(1e-3, min(1.0, float(workload.mte2_layout_eff)))
    if workload.gm_to_l1_bytes > 0 and active_aic > 0:
        agg_r_aic, hit_aic = spec.effective_read_gbps(
            "aic", workload.working_set_mib, active_aic, concurrent_write=has_gm_write
        )
        per_aic_r = min(agg_r_aic / float(active_aic), spec.per_cluster_read_gbps * layout_eff)
        t_mte2 += workload.gm_to_l1_bytes / (1000.0 * max(1e-6, per_aic_r))
        l2_hit = hit_aic
    if workload.gm_to_ub_bytes > 0 and active_aiv > 0:
        agg_r_aiv, hit_aiv = spec.effective_read_gbps(
            "aiv", workload.working_set_mib, active_aiv, concurrent_write=has_gm_write
        )
        per_aiv_r = agg_r_aiv / float(active_aiv)
        phi_stride = strided_transfer_factor(
            workload.row_bytes,
            workload.row_stride_bytes,
            per_aiv_r,
            rows_per_dma=workload.rows_per_dma,
            tau_nddma_ns=spec.tau_nddma_ns,
        )
        t_mte2 += (workload.gm_to_ub_bytes * phi_stride) / (1000.0 * max(1e-6, per_aiv_r))
        l2_hit = hit_aiv if workload.gm_to_l1_bytes == 0 else 0.5 * (l2_hit + hit_aiv)
    elif workload.working_set_mib is not None and (workload.ub_to_gm_bytes > 0 or workload.l0c_to_gm_bytes > 0):
        _, l2_hit = spec.effective_read_gbps(
            role.lower(),
            workload.working_set_mib,
            active_aiv if role == "AIV" else max(1, active_aic),
        )
    if workload.gm_read_txns > 0:
        t_mte2 += float(workload.gm_read_txns) * spec.gm_dma_read_lat_us

    # 5. PIPE_MTE3 (UB -> GM / UB -> L1)
    has_gm_read = (workload.gm_to_l1_bytes > 0) or (workload.gm_to_ub_bytes > 0)
    t_mte3 = 0.0
    if workload.ub_to_gm_bytes > 0 and active_aiv > 0:
        agg_w_aiv = spec.effective_write_gbps(
            "aiv", workload.working_set_mib, active_aiv, concurrent_read=has_gm_read
        )
        per_aiv_w = min(agg_w_aiv / float(active_aiv), spec.onchip_core_gbps("UB->GM"))
        t_mte3 += workload.ub_to_gm_bytes / (1000.0 * max(1e-6, per_aiv_w))
    if workload.ub_to_l1_bytes > 0:
        t_mte3 += workload.ub_to_l1_bytes / (1000.0 * spec.onchip_core_gbps("UB->L1"))
    if workload.gm_write_txns > 0:
        t_mte3 += float(workload.gm_write_txns) * spec.gm_dma_write_lat_us

    # 6. PIPE_FIX (L0C -> GM / L0C -> UB)
    t_fix = 0.0
    if workload.l0c_to_gm_bytes > 0 and active_aic > 0:
        agg_w_aic = spec.effective_write_gbps(
            "aic", workload.working_set_mib, active_aic, concurrent_read=has_gm_read
        )
        per_aic_fix = min(spec.onchip_core_gbps("L0C->GM"), agg_w_aic / float(active_aic))
        t_fix += workload.l0c_to_gm_bytes / (1000.0 * max(1e-6, per_aic_fix))
    if workload.l0c_to_ub_bytes > 0:
        t_fix += workload.l0c_to_ub_bytes / (1000.0 * spec.onchip_core_gbps("L0C->UB"))

    # 7. PIPE_S (Scalar loop + V<->S roundtrips + N1 cross-core handshake tau_cc)
    t_sync = (
        max(0.0, workload.scalar_loop_us)
        + float(max(0, workload.vs_roundtrips)) * spec.tau_vs_us
        + float(max(0, workload.cross_core_handshakes)) * spec.tau_cc_us
    )

    pipes = PipeBreakdown(
        pipe_mte2_us=t_mte2,
        pipe_mte1_us=t_mte1,
        pipe_m_us=t_cube,
        pipe_fix_us=t_fix,
        pipe_v_us=t_vec,
        pipe_mte3_us=t_mte3,
        pipe_s_us=t_sync,
    )

    ii = compute_initiation_interval(
        pipes,
        recurrences=workload.recurrences,
        buffers=workload.buffers,
        double_buffer_stages=workload.double_buffer_stages,
        pipe_all_in_loop=workload.pipe_all_in_loop,
        intra_overlap_eta=spec.intra_overlap_eta,
        pipe_s_non_overlap_ratio=workload.pipe_s_non_overlap_ratio,
    )

    # Finite-iteration timing: T(N) = T_first + (N - 1) * II
    # First iteration must fill and drain through the active stages -> T_first >= serial_body
    # (for N=1 decode small experts, double buffering yields no steady-state amortization!)
    n_iter = max(0, int(workload.n_iter))
    t_first = pipes.total_serial_us + max(0.0, workload.extra_first_iter_us)
    if n_iter == 0:
        t_tile = 0.0
    else:
        t_tile = t_first + float(n_iter - 1) * ii.ii_us

    waves = _ceil_div(max(0, int(workload.n_tiles)), active_engines) if workload.n_tiles > 0 else 0
    scalar_prologue = max(0.0, float(workload.scalar_prologue_us))
    pure_body_us = float(waves) * t_tile + scalar_prologue + max(0.0, workload.dispatch_fix_us)

    # Explicit physical separation: pure_body_us vs standalone_launch_floor_us (~5.0 us)
    launch_floor_us = (
        max(0.0, float(workload.standalone_launch_floor_us))
        if workload.standalone_launch_floor_us is not None
        else spec.standalone_launch_floor_us
    )
    launch_overhead_us = compute_launch_overhead_us(
        pure_body_us,
        launch_mode=workload.launch_mode,
        standalone_launch_floor_us=launch_floor_us,
        batched_stream_gap_us=spec.batched_stream_gap_us,
    )
    t_standalone_us = pure_body_us + launch_floor_us
    t_kernel = pure_body_us + launch_overhead_us
    t_serial = float(waves * n_iter) * pipes.total_serial_us + scalar_prologue + max(0.0, workload.dispatch_fix_us) + launch_overhead_us
    overlap_factor = (t_serial / t_kernel) if t_kernel > 0.0 else 1.0

    # Kernel-level dominant pipe includes non-overlapping scalar prologue when present
    if scalar_prologue > 0.0 and waves > 0 and n_iter > 0:
        total_iters = float(waves * n_iter)
        pipe_totals = (
            (PIPE_MTE2, total_iters * pipes.pipe_mte2_us),
            (PIPE_MTE1, total_iters * pipes.pipe_mte1_us),
            (PIPE_M, total_iters * pipes.pipe_m_us),
            (PIPE_FIX, total_iters * pipes.pipe_fix_us),
            (PIPE_V, total_iters * pipes.pipe_v_us),
            (PIPE_MTE3, total_iters * pipes.pipe_mte3_us),
            (PIPE_S, total_iters * pipes.pipe_s_us + scalar_prologue),
        )
        dominant_pipe = max(pipe_totals, key=lambda kv: kv[1])[0]
    else:
        dominant_pipe = ii.dominant_pipe

    # Aggregate SRAM totals (buffers + explicit fields) and validate hard caps
    buf_by_level: Dict[str, int] = {"L1": 0, "L0A": 0, "L0B": 0, "L0C": 0, "UB": 0}
    for b in workload.buffers:
        lvl = b.level.upper()
        if lvl in buf_by_level:
            buf_by_level[lvl] += b.total_bytes
    sram_totals = {
        "L1": max(workload.l1_bytes, buf_by_level["L1"]),
        "L0A": max(workload.l0a_bytes, buf_by_level["L0A"]),
        "L0B": max(workload.l0b_bytes, buf_by_level["L0B"]),
        "L0C": max(workload.l0c_bytes, buf_by_level["L0C"]),
        "UB": max(workload.ub_bytes, buf_by_level["UB"]),
    }
    sram_ok, sram_violations = validate_sram_footprint(
        l1_bytes=sram_totals["L1"],
        l0a_bytes=sram_totals["L0A"],
        l0b_bytes=sram_totals["L0B"],
        l0c_bytes=sram_totals["L0C"],
        ub_bytes=sram_totals["UB"],
        dcache_kib=workload.dcache_kib,
    )

    cycles_per_iter = ii.ii_us * clk_mhz
    total_cycles = t_kernel * clk_mhz
    evidence = "LAYER15_ROOFLINE_GRADE_M" if spec.grade.upper() == "M" else "LAYER15_ROOFLINE_GRADE_D"

    return MicroRooflineResult(
        op_id=workload.op_id,
        sku=spec.sku,
        role=role,
        pipes=pipes,
        ii=ii,
        t_first_us=t_first,
        t_steady_us=ii.ii_us,
        t_tile_us=t_tile,
        waves=waves,
        t_kernel_us=t_kernel,
        t_serial_us=t_serial,
        cycles_per_iter=cycles_per_iter,
        total_cycles=total_cycles,
        overlap_factor=overlap_factor,
        dominant_pipe=dominant_pipe,
        fractal_efficiency=f_eff,
        stride_factor=phi_stride,
        l2_hit_fraction=l2_hit,
        l2_spill_risk=spec.l2_spill_risk(workload.working_set_mib, role),
        sram_legality_ok=sram_ok,
        sram_violations=sram_violations,
        sram_totals_bytes=sram_totals,
        evidence_tier=evidence,
        pure_body_us=pure_body_us,
        standalone_launch_floor_us=launch_floor_us,
        launch_overhead_us=launch_overhead_us,
        t_standalone_us=t_standalone_us,
        launch_mode=workload.launch_mode,
    )


# ---------------------------------------------------------------------------
# Specialized Estimator 1: Strided RMSNorm (M1_STRIDED_VEC) Cycle Estimator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StridedRMSNormEstimate:
    """Layer 1.5 cycle & latency breakdown for native Strided RMSNorm (`M1_STRIDED_VEC`)."""

    roofline: MicroRooflineResult
    rows: int
    cols: int
    row_stride_elems: int
    rows_per_tile: int
    ub_stages: int
    vs_batch_rows: int
    fuse_quant: Optional[str]
    dual_slice: bool
    ub_total_bytes: int
    ub_budget_bytes: int
    cycles_per_row: float
    total_cycles: float
    aclnn_contiguous_fallback_us: float
    native_strided_gain_us: float

    @property
    def pure_body_us(self) -> float:
        return self.roofline.pure_body_us

    @property
    def standalone_launch_floor_us(self) -> float:
        return self.roofline.standalone_launch_floor_us

    @property
    def t_standalone_us(self) -> float:
        return self.roofline.t_standalone_us


def estimate_strided_rmsnorm(
    *,
    rows: int,
    cols: int,
    row_stride_elems: Optional[int] = None,
    dtype: str = "bf16",
    rows_per_tile: int = 4,
    ub_stages: int = 2,
    vs_batch_rows: int = 8,
    fuse_quant: Optional[str] = None,
    dual_slice: bool = False,
    active_aiv: int = 64,
    pipe_all_in_loop: bool = False,
    dcache_kib: int = 32,
    working_set_mib: Optional[float] = None,
    dispatch_fix_us: Optional[float] = None,
    launch_mode: str = LAUNCH_MODE_IN_GRAPH,
    calibrated: bool = True,
    fallback_copy_dispatch_us: float = 28.0,
    hw: Optional[MicroHardwareSpec] = None,
    op_id: str = "m1_strided_rmsnorm",
) -> StridedRMSNormEstimate:
    """Estimate cycles and latency for `M1_STRIDED_VEC` native Strided RMSNorm (+ optional Quant).

    Captures:
    - 2D strided DMA `phi_stride(row_bytes, stride_bytes)` + GM/L2 DMA startup latency floor
    - Batched vector `Rsqrt` (`vs_batch_rows`) eliminating `glm53_rms_row.h` per-row `V->S->V` stall
    - AIV `PIPE_S` scalar prologue + full `PipeBarrier<PIPE_V>` drain (`calibrated=True`)
    - Explicit separation of `pure_body_us` vs `standalone_launch_floor_us` (`~5.0 us`)
    - Exact UB double-buffer footprint gate (`<= (248 - dcache_kib) KiB`)
    - Comparison against `aclnnContiguous` fallback (reproducing N2 `M>=8` copy/launch tax)
    """
    if rows <= 0 or cols <= 0 or rows_per_tile <= 0 or ub_stages <= 0 or vs_batch_rows <= 0:
        raise ValueError("rows, cols, rows_per_tile, ub_stages, vs_batch_rows must be positive")
    spec = hw if hw is not None else MicroHardwareSpec.ascend_950dt()

    stride_elems = cols if row_stride_elems is None else max(cols, row_stride_elems)
    elem_bytes = int(round(DTYPE_STORAGE_BYTES.get(dtype.lower(), 2.0)))
    row_bytes = cols * elem_bytes
    stride_bytes = stride_elems * elem_bytes
    out_elem_bytes = (
        DTYPE_STORAGE_BYTES.get(fuse_quant.lower(), 1.0)
        if fuse_quant is not None
        else float(elem_bytes)
    )
    out_row_bytes = int(math.ceil(cols * out_elem_bytes))

    # Effective cores per slice when dual-slice co-launches two slices across 64 AIV
    aiv_used = max(1, min(spec.aiv_count, active_aiv // 2 if dual_slice else active_aiv))
    eff_rpt = min(rows, rows_per_tile)
    n_tiles = _ceil_div(rows, eff_rpt)
    # Each tile processes eff_rpt rows in 1..N micro-iterations (split across tiles when n_tiles > aiv_used)
    tiles_per_core = _ceil_div(n_tiles, aiv_used)
    # Model inner pipeline loop iterations per active AIV core
    n_iter = max(1, tiles_per_core)
    active_cores_real = min(aiv_used, n_tiles)

    in_slot_bytes = _ceil_div(eff_rpt * row_bytes, 32) * 32
    out_slot_bytes = _ceil_div(eff_rpt * out_row_bytes, 32) * 32
    gamma_bytes = _ceil_div(row_bytes, 32) * 32
    # FP32 intermediate workspace (x_fp32 + sq_fp32 + inv_rms buffer)
    fp32_work_bytes = _ceil_div(eff_rpt * cols * 4 * 2 + eff_rpt * 64, 32) * 32
    ub_total_bytes = ub_stages * (in_slot_bytes + out_slot_bytes) + gamma_bytes + fp32_work_bytes

    # Vector ISA sequence per iteration (eff_rpt * cols elements):
    # Cast(bf16->fp32) -> Mul(sq) -> ReduceSum -> Rsqrt(batched) -> Mul(norm) -> Mul(gamma) -> Cast(fp32->out)
    elems_tile = eff_rpt * cols
    vec_ops_list = [
        VectorOpSpec("Cast", elems_tile, "fp16", "fp32"),
        VectorOpSpec("Mul", elems_tile, "fp32", "fp32"),
        VectorOpSpec("ReduceSum", elems_tile, "fp32", "fp32"),
        VectorOpSpec("Rsqrt", max(64, eff_rpt), "fp32", "fp32"),
        VectorOpSpec("Mul", elems_tile, "fp32", "fp32"),
        VectorOpSpec("Mul", elems_tile, "fp32", "fp32"),
        VectorOpSpec("Cast", elems_tile, "fp32", "fp16"),
    ]
    if fuse_quant is not None:
        vec_ops_list.extend(
            [
                VectorOpSpec("Abs", elems_tile, "fp32", "fp32"),
                VectorOpSpec("ReduceMax", elems_tile, "fp32", "fp32"),
                VectorOpSpec("Mul", elems_tile, "fp32", "fp32"),
                VectorOpSpec("Cast", elems_tile, "fp32", "fp16"),
            ]
        )

    # Shared UB port vector loads/stores (VL = 256 B)
    vl_fp32 = _ceil_div(elems_tile * 4, A5_VECTOR_VL_BYTES)
    vl_io = _ceil_div(elems_tile * elem_bytes, A5_VECTOR_VL_BYTES)
    ub_read_vl = vl_io + 4 * vl_fp32 + (2 * vl_fp32 if fuse_quant else 0)
    ub_write_vl = vl_io + 3 * vl_fp32 + (vl_fp32 if fuse_quant else 0)

    # Batched Rsqrt eliminates per-row V->S->V roundtrip (1 roundtrip per `vs_batch_rows` rows)
    vs_rt = 0 if vs_batch_rows >= eff_rpt else _ceil_div(eff_rpt, vs_batch_rows)
    if vs_batch_rows == 1:
        vs_rt = eff_rpt  # legacy glm53_rms_row.h per-row scalar stall

    ws_mib = working_set_mib
    if ws_mib is None:
        ws_mib = float(rows * (stride_bytes + out_row_bytes) + row_bytes) / float(MIB)

    # Physical calibrated parameters vs legacy uncalibrated baseline (`calibrated=False`)
    if calibrated:
        eff_dispatch = 0.0 if dispatch_fix_us is None else float(dispatch_fix_us)
        dep_v = 9 if fuse_quant is None else 12
        pipev_cyc: Optional[float] = spec.pipev_barrier_cycles
        vec_tail = 0.25  # WholeReduceSum + Rsqrt + Brcb vector pipeline tail
        scalar_prologue = spec.scalar_prologue_aiv_us
        gm_r_txns = 2 if n_iter == 1 else 1  # PreloadGamma + strided X tile
        gm_w_txns = 1
        extra_first = 0.0
    else:
        eff_dispatch = 1.2 if dispatch_fix_us is None else float(dispatch_fix_us)
        dep_v = 5 if fuse_quant is None else 8
        pipev_cyc = None
        vec_tail = 0.0
        scalar_prologue = 0.0
        gm_r_txns = 0
        gm_w_txns = 0
        extra_first = 0.08 * max(0, ub_stages - 1) if n_iter == 1 else 0.0

    workload = MicroKernelWorkload(
        op_id=op_id,
        role="AIV",
        n_iter=n_iter,
        n_tiles=active_cores_real,
        active_aic=0,
        active_aiv=active_cores_real,
        vec_ops=tuple(vec_ops_list),
        ub_read_vl=ub_read_vl,
        ub_write_vl=ub_write_vl,
        reg_writes=ub_write_vl,
        dep_v_barriers=dep_v,
        gm_to_ub_bytes=eff_rpt * row_bytes + (row_bytes if n_iter == 1 else 0),
        ub_to_gm_bytes=eff_rpt * out_row_bytes,
        row_bytes=row_bytes,
        row_stride_bytes=stride_bytes,
        rows_per_dma=eff_rpt,
        working_set_mib=ws_mib,
        scalar_loop_us=0.03,
        vs_roundtrips=vs_rt,
        double_buffer_stages=ub_stages,
        pipe_all_in_loop=pipe_all_in_loop,
        ub_bytes=ub_total_bytes,
        dcache_kib=dcache_kib,
        dispatch_fix_us=eff_dispatch,
        extra_first_iter_us=extra_first,
        launch_mode=launch_mode,
        scalar_prologue_us=scalar_prologue,
        gm_read_txns=gm_r_txns,
        gm_write_txns=gm_w_txns,
        pipev_barrier_cycles=pipev_cyc,
        vec_tail_us=vec_tail,
    )
    rf = evaluate_micro_roofline(workload, spec)

    # Model fallback when stride > cols and kernel lacks native strided view (implicit aclnnContiguous)
    if stride_elems > cols:
        agg_r, _ = spec.effective_read_gbps("aiv", ws_mib, aiv_used, concurrent_write=True)
        agg_w = spec.effective_write_gbps("aiv", ws_mib, aiv_used, concurrent_read=True)
        copy_bytes = float(rows * row_bytes)
        copy_bw_gbps = max(1e-6, min(agg_r, agg_w))
        copy_xfer_us = (2.0 * copy_bytes) / (1000.0 * copy_bw_gbps)
        # Fallback pays extra aclnnContiguous launch/sync + contiguous copy + contiguous norm
        contiguous_norm = evaluate_micro_roofline(
            MicroKernelWorkload(
                op_id=f"{op_id}_contig",
                role="AIV",
                n_iter=n_iter,
                n_tiles=active_cores_real,
                active_aic=0,
                active_aiv=active_cores_real,
                vec_ops=tuple(vec_ops_list),
                ub_read_vl=ub_read_vl,
                ub_write_vl=ub_write_vl,
                reg_writes=ub_write_vl,
                dep_v_barriers=dep_v,
                gm_to_ub_bytes=eff_rpt * row_bytes,
                ub_to_gm_bytes=eff_rpt * out_row_bytes,
                row_bytes=row_bytes,
                row_stride_bytes=row_bytes,
                rows_per_dma=eff_rpt,
                working_set_mib=ws_mib,
                scalar_loop_us=0.03,
                vs_roundtrips=vs_rt,
                double_buffer_stages=ub_stages,
                pipe_all_in_loop=pipe_all_in_loop,
                ub_bytes=ub_total_bytes,
                dcache_kib=dcache_kib,
                dispatch_fix_us=eff_dispatch,
                launch_mode=launch_mode,
                scalar_prologue_us=scalar_prologue,
                gm_read_txns=gm_r_txns,
                gm_write_txns=gm_w_txns,
                pipev_barrier_cycles=pipev_cyc,
                vec_tail_us=vec_tail,
            ),
            spec,
        )
        fallback_us = contiguous_norm.t_kernel_us + copy_xfer_us + fallback_copy_dispatch_us
    else:
        fallback_us = rf.t_kernel_us

    return StridedRMSNormEstimate(
        roofline=rf,
        rows=rows,
        cols=cols,
        row_stride_elems=stride_elems,
        rows_per_tile=eff_rpt,
        ub_stages=ub_stages,
        vs_batch_rows=vs_batch_rows,
        fuse_quant=fuse_quant,
        dual_slice=dual_slice,
        ub_total_bytes=ub_total_bytes,
        ub_budget_bytes=spec.ub_budget_bytes(dcache_kib),
        cycles_per_row=rf.total_cycles / float(rows),
        total_cycles=rf.total_cycles,
        aclnn_contiguous_fallback_us=fallback_us,
        native_strided_gain_us=fallback_us - rf.t_kernel_us,
    )


# ---------------------------------------------------------------------------
# Specialized Estimator 2: M1_MIX CvSlot 1:2 AIC:AIV Cycle Estimator (N1-anchored)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MixCvSlotEstimate:
    """Layer 1.5 cycle & latency estimator for `M1_MIX` `CvSlot<Slot>` 1:2 AIC:AIV kernels."""

    roofline: MicroRooflineResult
    chain_mode: str  # "OneWay_GM" | "TwoWay_L1"
    subblock_mode: str  # "SplitM" | "SplitN" | "Replicated"
    ping_pong_slots: int
    n_iter: int
    t_aic_us: float
    t_aiv_us: float
    t_mix_single_us: float
    t_mix_double_us: float
    t_iter_us: float
    t_kernel_us: float
    cycles_per_iter: float
    total_cycles: float
    handshake_bound: bool
    split_m_even_ok: bool
    legality_ok: bool
    violations: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "op_id": self.roofline.op_id,
            "sku": self.roofline.sku,
            "chain_mode": self.chain_mode,
            "subblock_mode": self.subblock_mode,
            "ping_pong_slots": self.ping_pong_slots,
            "n_iter": self.n_iter,
            "t_aic_us": round(self.t_aic_us, 6),
            "t_aiv_us": round(self.t_aiv_us, 6),
            "t_mix_single_us": round(self.t_mix_single_us, 6),
            "t_mix_double_us": round(self.t_mix_double_us, 6),
            "t_iter_us": round(self.t_iter_us, 6),
            "t_kernel_us": round(self.t_kernel_us, 6),
            "cycles_per_iter": round(self.cycles_per_iter, 2),
            "total_cycles": round(self.total_cycles, 2),
            "dominant_pipe": self.roofline.dominant_pipe,
            "handshake_bound": self.handshake_bound,
            "split_m_even_ok": self.split_m_even_ok,
            "legality_ok": self.legality_ok,
            "violations": list(self.violations),
            "sram_totals_bytes": dict(self.roofline.sram_totals_bytes),
        }


def estimate_m1_mix_cvslot(
    *,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    n_iter: int = 8,
    n_tiles: int = 32,
    cube_dtype: str = "bf16",
    vec_ops_per_elem: int = 6,
    chain_mode: str = "TwoWay_L1",
    subblock_mode: str = "SplitM",
    ping_pong_slots: int = 2,
    active_clusters: int = 32,
    pipe_all_in_loop: bool = False,
    stage_overhead_us: float = 0.0,
    dcache_kib: int = 32,
    working_set_mib: Optional[float] = None,
    dispatch_fix_us: float = 0.0,
    launch_mode: str = LAUNCH_MODE_IN_GRAPH,
    hw: Optional[MicroHardwareSpec] = None,
    op_id: str = "m1_mix_cvslot",
) -> MixCvSlotEstimate:
    """Estimate `M1_MIX_1_2` `CvSlot<Slot>` 1:2 AIC-AIV cycles anchored to `npu-118` N1.

    Implements:
    - Split-M even-row guard (`tile_m % 2 == 0`, matching `glm53_mx_w13.cpp` & N1 `dualDstCtl=1`)
    - Exact 6-pipe breakdown across 1 AIC (`MTE2/MTE1/M/FIX`) + 2 AIV (`V/MTE3`) + `PIPE_S` (`tau_cc=297.3 ns`)
    - N1-calibrated 1:2 MIX Ping-Pong equations:
        T_mix(S=1) = T_aic + T_aiv + tau_cc + stage_overhead
        T_mix(S=2) = max(T_aic, T_aiv, tau_cc, (1 - eta_N1) * T_mix(S=1))
    - Finite-iteration `T(N) = T_first + (N - 1) * II` so `N=1` decode small experts can prefer S=1!
    """
    if tile_m <= 0 or tile_n <= 0 or tile_k <= 0 or n_iter <= 0 or n_tiles <= 0:
        raise ValueError("tile_m, tile_n, tile_k, n_iter, n_tiles must be positive")
    if chain_mode not in ("OneWay_GM", "TwoWay_L1"):
        raise ValueError(f"chain_mode must be 'OneWay_GM' or 'TwoWay_L1', got {chain_mode!r}")
    if subblock_mode not in ("SplitM", "SplitN", "Replicated"):
        raise ValueError(f"subblock_mode must be 'SplitM', 'SplitN', or 'Replicated', got {subblock_mode!r}")
    if ping_pong_slots not in (1, 2):
        raise ValueError(f"ping_pong_slots must be 1 or 2, got {ping_pong_slots!r}")

    spec = hw if hw is not None else MicroHardwareSpec.ascend_950dt()
    clusters = max(1, min(spec.aic_count, active_clusters))
    aiv_used = min(spec.aiv_count, clusters * 2)

    violations: List[str] = []
    split_m_even_ok = (tile_m % 2 == 0) if subblock_mode == "SplitM" else True
    if not split_m_even_ok:
        violations.append(
            f"SplitM requires even tile_m for 1:2 CvSlot dualDstCtl distribution, got tile_m={tile_m}"
        )

    bpe = DTYPE_STORAGE_BYTES.get(cube_dtype.lower(), 2.0)
    a_bytes = int(math.ceil(tile_m * tile_k * bpe))
    b_bytes = int(math.ceil(tile_k * tile_n * bpe))
    c_fp32_bytes = tile_m * tile_n * 4
    # In 1:2 MIX, each of the 2 AIV subblocks processes half the output tile (unless Replicated)
    aiv_elems = (tile_m * tile_n) if subblock_mode == "Replicated" else _ceil_div(tile_m * tile_n, 2)
    aiv_in_bytes = aiv_elems * 4  # L0C fp32 -> UB
    aiv_out_bytes = int(math.ceil(aiv_elems * min(2.0, bpe)))

    # SRAM residency across ping_pong_slots
    l1_bytes = ping_pong_slots * (_ceil_div(a_bytes + b_bytes, 32) * 32)
    if chain_mode == "TwoWay_L1":
        l1_bytes += ping_pong_slots * (_ceil_div(aiv_out_bytes * 2, 32) * 32)
    l0a_bytes = _ceil_div(a_bytes, 512) * 512
    l0b_bytes = _ceil_div(b_bytes, 512) * 512
    l0c_bytes = ping_pong_slots * (_ceil_div(c_fp32_bytes, 64) * 64)
    ub_bytes = ping_pong_slots * (_ceil_div(aiv_in_bytes + aiv_out_bytes, 32) * 32) + _ceil_div(aiv_in_bytes, 32) * 32

    vec_ops = tuple(
        VectorOpSpec("Mul" if i % 2 == 0 else "Add", aiv_elems, "fp32", "fp32")
        for i in range(max(1, vec_ops_per_elem))
    )
    vl_aiv = _ceil_div(aiv_in_bytes, A5_VECTOR_VL_BYTES)

    workload = MicroKernelWorkload(
        op_id=op_id,
        role="MIX",
        n_iter=n_iter,
        n_tiles=n_tiles,
        active_aic=clusters,
        active_aiv=aiv_used,
        m0=tile_m,
        n0=tile_n,
        k0=tile_k,
        cube_dtype=cube_dtype,
        vec_ops=vec_ops,
        ub_read_vl=vl_aiv * 2,
        ub_write_vl=vl_aiv,
        reg_writes=vl_aiv,
        dep_v_barriers=max(1, vec_ops_per_elem // 2),
        l1_to_l0a_bytes=a_bytes,
        l1_to_l0b_bytes=b_bytes,
        gm_to_l1_bytes=a_bytes + b_bytes,
        l0c_to_ub_bytes=c_fp32_bytes,
        ub_to_l1_bytes=aiv_out_bytes if chain_mode == "TwoWay_L1" else 0,
        ub_to_gm_bytes=aiv_out_bytes if chain_mode == "OneWay_GM" else 0,
        working_set_mib=working_set_mib,
        cross_core_handshakes=1,
        double_buffer_stages=ping_pong_slots,
        pipe_all_in_loop=pipe_all_in_loop,
        l1_bytes=l1_bytes,
        l0a_bytes=l0a_bytes,
        l0b_bytes=l0b_bytes,
        l0c_bytes=l0c_bytes,
        ub_bytes=ub_bytes,
        dcache_kib=dcache_kib,
        dispatch_fix_us=dispatch_fix_us,
    )
    rf = evaluate_micro_roofline(workload, spec)
    violations.extend(rf.sram_violations)

    p = rf.pipes
    # AIC half-stage (MTE2 || MTE1 || Cube || FixPipe) and AIV half-stage (Vector || MTE3)
    if pipe_all_in_loop:
        t_aic = p.pipe_mte2_us + p.pipe_mte1_us + p.pipe_m_us + p.pipe_fix_us
        t_aiv = p.pipe_v_us + p.pipe_mte3_us
    else:
        t_aic = max(p.pipe_mte2_us, p.pipe_mte1_us, p.pipe_m_us, p.pipe_fix_us)
        t_aiv = max(p.pipe_v_us, p.pipe_mte3_us)

    tau_cc = spec.tau_cc_us
    t_mix_single = t_aic + t_aiv + tau_cc + max(0.0, stage_overhead_us)
    t_mix_double = max(
        t_aic,
        t_aiv,
        tau_cc,
        (1.0 - spec.n1_eta) * t_mix_single,
    )

    if ping_pong_slots == 1 or pipe_all_in_loop:
        t_steady = t_mix_single
        t_first = t_mix_single
    else:
        t_steady = t_mix_double
        # First CvSlot fill cannot hide initial AIC+AIV serial latency; S=2 adds ~1 extra sync drain
        t_first = t_mix_single + 0.05 * tau_cc

    t_tile = t_first + float(n_iter - 1) * t_steady
    waves = _ceil_div(n_tiles, clusters)
    pure_body_us = float(waves) * t_tile + max(0.0, dispatch_fix_us)
    launch_overhead_us = compute_launch_overhead_us(
        pure_body_us,
        launch_mode=launch_mode,
        standalone_launch_floor_us=spec.standalone_launch_floor_us,
        batched_stream_gap_us=spec.batched_stream_gap_us,
    )
    t_standalone_us = pure_body_us + spec.standalone_launch_floor_us
    t_kernel = pure_body_us + launch_overhead_us
    handshake_bound = (tau_cc >= max(t_aic, t_aiv)) and (ping_pong_slots == 2) and (not pipe_all_in_loop)

    dom_pipe = PIPE_S if handshake_bound else rf.dominant_pipe
    clk_mhz = spec.clk_ghz * 1000.0
    cycles_per_iter = t_steady * clk_mhz
    total_cycles = t_kernel * clk_mhz

    updated_ii = InitiationIntervalResult(
        res_mii_us=max(t_aic, t_aiv, tau_cc),
        rec_mii_us=rf.ii.rec_mii_us,
        buffer_mii_us=t_mix_single if (ping_pong_slots == 1 or pipe_all_in_loop) else (1.0 - spec.n1_eta) * t_mix_single,
        ii_us=t_steady,
        ii_limiter="ResMII" if max(t_aic, t_aiv, tau_cc) >= ((1.0 - spec.n1_eta) * t_mix_single) else "BufferMII",
        dominant_pipe=dom_pipe,
    )
    updated_rf = MicroRooflineResult(
        op_id=rf.op_id,
        sku=rf.sku,
        role=rf.role,
        pipes=rf.pipes,
        ii=updated_ii,
        t_first_us=t_first,
        t_steady_us=t_steady,
        t_tile_us=t_tile,
        waves=waves,
        t_kernel_us=t_kernel,
        t_serial_us=float(waves * n_iter) * t_mix_single + max(0.0, dispatch_fix_us) + launch_overhead_us,
        cycles_per_iter=cycles_per_iter,
        total_cycles=total_cycles,
        overlap_factor=(float(waves * n_iter) * t_mix_single / t_kernel) if t_kernel > 0.0 else 1.0,
        dominant_pipe=dom_pipe,
        fractal_efficiency=rf.fractal_efficiency,
        stride_factor=rf.stride_factor,
        l2_hit_fraction=rf.l2_hit_fraction,
        l2_spill_risk=rf.l2_spill_risk,
        sram_legality_ok=rf.sram_legality_ok and split_m_even_ok,
        sram_violations=tuple(violations),
        sram_totals_bytes=rf.sram_totals_bytes,
        evidence_tier=rf.evidence_tier,
        pure_body_us=pure_body_us,
        standalone_launch_floor_us=spec.standalone_launch_floor_us,
        launch_overhead_us=launch_overhead_us,
        t_standalone_us=t_standalone_us,
        launch_mode=launch_mode,
    )

    return MixCvSlotEstimate(
        roofline=updated_rf,
        chain_mode=chain_mode,
        subblock_mode=subblock_mode,
        ping_pong_slots=ping_pong_slots,
        n_iter=n_iter,
        t_aic_us=t_aic,
        t_aiv_us=t_aiv,
        t_mix_single_us=t_mix_single,
        t_mix_double_us=t_mix_double,
        t_iter_us=t_steady,
        t_kernel_us=t_kernel,
        cycles_per_iter=cycles_per_iter,
        total_cycles=total_cycles,
        handshake_bound=handshake_bound,
        split_m_even_ok=split_m_even_ok,
        legality_ok=(len(violations) == 0),
        violations=tuple(violations),
    )


# ---------------------------------------------------------------------------
# Specialized Estimator 3: M1_MIX GEMM + Epilogue (Row-Split vs N-Split + PIPE_S)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MixGemmEpilogueEstimate:
    """Calibrated Layer 1.5 estimator for `M1_MIX` GEMM + RMSNorm/Epilogue kernels.

    Explicitly models:
    - Weight partitioning traffic: `row_split` (every worker replicates full `B[K, N]`) vs
      `n_split` (each worker reads `1/W` weight slice `B[K, N/W]`).
    - Layout-transform MTE2 efficiency: `ND->NZ` (`SetMMLayoutTransform(true)`) vs `PanelNZ`.
    - `PIPE_S` scalar prologue + per-L0-step CATLASS `BlockMmadTla` loop issue + non-overlap stall.
    - Pure on-device body (`pure_body_us`) vs standalone launch floor (`standalone_launch_floor_us`).
    """

    roofline: MicroRooflineResult
    partition_mode: str  # "row_split" | "n_split"
    m: int
    n: int
    k: int
    tile_m: int
    tile_n: int
    tile_k: int
    l0_k: int
    workers: int
    panel_nz: bool
    weight_bytes_per_aic: int
    activation_bytes_per_aic: int
    weight_replication_factor: int
    total_l0_k_steps: int
    t_mte2_us: float
    t_scalar_loop_us: float
    t_aiv_epilogue_us: float
    pure_body_us: float
    standalone_launch_floor_us: float
    launch_overhead_us: float
    t_standalone_us: float
    t_kernel_us: float
    dominant_pipe: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "op_id": self.roofline.op_id,
            "sku": self.roofline.sku,
            "partition_mode": self.partition_mode,
            "shape": [self.m, self.n, self.k],
            "tiles": [self.tile_m, self.tile_n, self.tile_k, self.l0_k],
            "workers": self.workers,
            "panel_nz": self.panel_nz,
            "weight_bytes_per_aic": self.weight_bytes_per_aic,
            "activation_bytes_per_aic": self.activation_bytes_per_aic,
            "weight_replication_factor": self.weight_replication_factor,
            "total_l0_k_steps": self.total_l0_k_steps,
            "t_mte2_us": round(self.t_mte2_us, 6),
            "t_scalar_loop_us": round(self.t_scalar_loop_us, 6),
            "t_aiv_epilogue_us": round(self.t_aiv_epilogue_us, 6),
            "pure_body_us": round(self.pure_body_us, 6),
            "standalone_launch_floor_us": round(self.standalone_launch_floor_us, 6),
            "launch_overhead_us": round(self.launch_overhead_us, 6),
            "t_standalone_us": round(self.t_standalone_us, 6),
            "t_kernel_us": round(self.t_kernel_us, 6),
            "dominant_pipe": self.dominant_pipe,
        }


def estimate_m1_mix_gemm_epilogue(
    *,
    m: int,
    n: int,
    k: int,
    tile_m: int = 16,
    tile_n: int = 128,
    tile_k: int = 128,
    l0_k: int = 32,
    workers: int = 32,
    partition_mode: str = PARTITION_N_SPLIT,
    cube_dtype: str = "bf16",
    panel_nz: bool = False,
    launch_mode: str = LAUNCH_MODE_IN_GRAPH,
    calibrated: bool = True,
    working_set_mib: Optional[float] = None,
    hw: Optional[MicroHardwareSpec] = None,
    op_id: str = "m1_mix_gemm_epilogue",
) -> MixGemmEpilogueEstimate:
    """Estimate `M1_MIX` GEMM + Vector RMSNorm/Epilogue with row-split vs N-split weight traffic."""
    if m <= 0 or n <= 0 or k <= 0 or tile_m <= 0 or tile_n <= 0 or tile_k <= 0 or l0_k <= 0 or workers <= 0:
        raise ValueError("m, n, k, tile_m, tile_n, tile_k, l0_k, workers must be positive")
    pmode = str(partition_mode).strip().lower()
    if pmode not in VALID_PARTITION_MODES:
        raise ValueError(f"partition_mode must be in {VALID_PARTITION_MODES}, got {partition_mode!r}")

    spec = hw if hw is not None else MicroHardwareSpec.ascend_950dt()
    active_aic = max(1, min(spec.aic_count, int(workers)))
    active_aiv = min(spec.aiv_count, active_aic * 2)
    bpe = DTYPE_STORAGE_BYTES.get(cube_dtype.lower(), 2.0)

    if pmode == PARTITION_ROW_SPLIT:
        # Row-split partitions M across workers: EVERY active worker scans full weight B[K, N]
        m_local = _ceil_div(m, active_aic)
        m_tiles_per_worker = _ceil_div(m_local, tile_m)
        n_col_tiles = _ceil_div(n, tile_n)
        n_local = n_col_tiles * tile_n
        weight_rep = active_aic
    else:
        # N-split partitions output columns/heads across workers: each reads only 1/W of B
        m_local = m
        m_tiles_per_worker = _ceil_div(m_local, tile_m)
        total_n_tiles = _ceil_div(n, tile_n)
        n_col_tiles = _ceil_div(total_n_tiles, active_aic)
        n_local = min(n, n_col_tiles * tile_n)
        weight_rep = 1

    k_l1_steps = _ceil_div(k, tile_k)
    k_l0_steps = _ceil_div(k, l0_k)
    total_l1_steps = m_tiles_per_worker * n_col_tiles * k_l1_steps
    total_l0_steps = m_tiles_per_worker * n_col_tiles * k_l0_steps

    # Unique working set governs L2 hit rate; per-AIC bytes govern individual AIC MTE2 service time
    ws_mib = working_set_mib
    if ws_mib is None:
        ws_mib = float(m * k * bpe + k * n * bpe + m * n * bpe) / float(MIB)

    weight_bytes_per_aic = int(math.ceil(k * n_local * bpe * m_tiles_per_worker))
    act_bytes_per_aic = int(math.ceil(m_local * k * bpe))
    gm_bytes_per_aic = weight_bytes_per_aic + act_bytes_per_aic

    agg_r, l2_hit = spec.effective_read_gbps("aic", ws_mib, active_aic, concurrent_write=True)
    mte2_eff = 1.0 if (panel_nz or not calibrated) else spec.nd_to_nz_mte2_eff
    per_aic_r = min(agg_r / float(active_aic), spec.per_cluster_read_gbps * mte2_eff)

    t_mte2 = gm_bytes_per_aic / (1000.0 * max(1e-6, per_aic_r))
    t_mte1 = gm_bytes_per_aic / (1000.0 * spec.onchip_core_gbps("L1->L0B"))
    f_eff = fractal_efficiency(min(m_local, tile_m), tile_n, l0_k, cube_dtype)
    t_cube = (2.0 * float(m_local) * float(n_local) * float(k)) / (
        spec.cube_core_tflops(cube_dtype) * 1e6 * f_eff
    )
    t_fix = float(m_local * n_local * 4) / (1000.0 * spec.onchip_core_gbps("L0C->UB"))

    clk_mhz = spec.clk_ghz * 1000.0
    aiv_elems = _ceil_div(m_local * n_local, 2)
    vec_cycles = (
        float(aiv_elems) / lookup_vector_elems_per_cycle("Cast", "fp16", "fp32")
        + 3.0 * float(aiv_elems) / lookup_vector_elems_per_cycle("Mul", "fp32", "fp32")
        + float(aiv_elems) / lookup_vector_elems_per_cycle("ReduceSum", "fp32", "fp32")
        + float(aiv_elems) / lookup_vector_elems_per_cycle("Cast", "fp32", "fp16")
    )
    agg_w_aiv = spec.effective_write_gbps("aiv", ws_mib, active_aiv, concurrent_read=True)
    per_aiv_w = min(agg_w_aiv / float(active_aiv), spec.onchip_core_gbps("UB->GM"))
    t_mte3 = float(aiv_elems * 2) / (1000.0 * max(1e-6, per_aiv_w))

    if calibrated:
        t_vec = (vec_cycles + 9.0 * spec.pipev_barrier_cycles) / clk_mhz
        t_aiv_epilogue = t_vec + spec.scalar_prologue_aiv_us + spec.gm_dma_write_lat_us + t_mte3
        t_scalar_loop = float(total_l0_steps) * spec.catlass_l0_step_scalar_us
        t_scalar_total = spec.scalar_prologue_mix_us + t_scalar_loop + float(n_col_tiles * m_tiles_per_worker) * spec.tau_cc_us
        # Finite L1 K-pipeline fill/drain + continuous, strictly monotone non-overlapping PIPE_S stall:
        # during the overlapped region min(t_scalar_loop, t_exec), fraction alpha_s cannot overlap with execution pipes;
        # taking max(t_exec + alpha_s * min(t_scalar_loop, t_exec), t_scalar_loop) guarantees continuity and
        # monotonicity in every positive hardware cost parameter (no threshold drop when t_scalar_loop crosses t_mte2).
        t_k_drain = (t_mte1 + t_cube) / float(max(1, k_l1_steps))
        t_exec = max(t_mte2, t_mte1, t_cube)
        alpha_s = max(0.0, min(1.0, float(spec.pipe_s_non_overlap_ratio)))
        t_steady_total = max(t_exec + alpha_s * min(t_scalar_loop, t_exec), t_scalar_loop) + t_k_drain
        pure_body_us = spec.scalar_prologue_mix_us + t_steady_total + t_fix + t_aiv_epilogue + spec.tau_cc_us
        if t_scalar_loop >= t_exec:
            dom_pipe = PIPE_S
        elif t_mte2 >= max(t_mte1, t_cube):
            dom_pipe = PIPE_MTE2
        elif t_mte1 >= t_cube:
            dom_pipe = PIPE_MTE1
        else:
            dom_pipe = PIPE_M
    else:
        # Legacy uncalibrated baseline: pure 6-pipe max without scalar prologue/L0-step penalty
        t_vec = (vec_cycles + 5.0 * spec.tau_pipev_cycles) / clk_mhz
        t_aiv_epilogue = max(t_vec, t_mte3)
        t_scalar_loop = float(total_l1_steps) * spec.tau_cc_us
        t_scalar_total = t_scalar_loop
        pure_body_us = max(t_mte2, t_mte1, t_cube, t_scalar_loop) + t_fix + t_aiv_epilogue
        dom_pipe = PIPE_S if t_scalar_loop >= t_mte2 else PIPE_MTE2

    launch_overhead_us = compute_launch_overhead_us(
        pure_body_us,
        launch_mode=launch_mode,
        standalone_launch_floor_us=spec.standalone_launch_floor_us,
        batched_stream_gap_us=spec.batched_stream_gap_us,
    )
    t_standalone_us = pure_body_us + spec.standalone_launch_floor_us
    t_kernel_us = pure_body_us + launch_overhead_us

    steps_f = float(max(1, total_l1_steps))
    pipes = PipeBreakdown(
        pipe_mte2_us=t_mte2 / steps_f,
        pipe_mte1_us=t_mte1 / steps_f,
        pipe_m_us=t_cube / steps_f,
        pipe_fix_us=t_fix / steps_f,
        pipe_v_us=t_vec / steps_f,
        pipe_mte3_us=t_mte3 / steps_f,
        pipe_s_us=t_scalar_total / steps_f,
    )
    ii_us = pure_body_us / steps_f
    ii = InitiationIntervalResult(
        res_mii_us=ii_us,
        rec_mii_us=0.0,
        buffer_mii_us=ii_us,
        ii_us=ii_us,
        ii_limiter="ResMII",
        dominant_pipe=dom_pipe,
    )
    t_serial_us = t_mte2 + t_mte1 + t_cube + t_fix + t_vec + t_mte3 + t_scalar_total + launch_overhead_us
    rf = MicroRooflineResult(
        op_id=op_id,
        sku=spec.sku,
        role="MIX",
        pipes=pipes,
        ii=ii,
        t_first_us=pure_body_us,
        t_steady_us=ii_us,
        t_tile_us=pure_body_us,
        waves=1,
        t_kernel_us=t_kernel_us,
        t_serial_us=t_serial_us,
        cycles_per_iter=ii_us * clk_mhz,
        total_cycles=t_kernel_us * clk_mhz,
        overlap_factor=(t_serial_us / t_kernel_us) if t_kernel_us > 0.0 else 1.0,
        dominant_pipe=dom_pipe,
        fractal_efficiency=f_eff,
        stride_factor=1.0,
        l2_hit_fraction=l2_hit,
        l2_spill_risk=spec.l2_spill_risk(ws_mib, "MIX"),
        sram_legality_ok=True,
        sram_violations=(),
        sram_totals_bytes={"L1": 0, "L0A": 0, "L0B": 0, "L0C": 0, "UB": 0},
        evidence_tier="LAYER15_ROOFLINE_GRADE_M" if spec.grade.upper() == "M" else "LAYER15_ROOFLINE_GRADE_D",
        pure_body_us=pure_body_us,
        standalone_launch_floor_us=spec.standalone_launch_floor_us,
        launch_overhead_us=launch_overhead_us,
        t_standalone_us=t_standalone_us,
        launch_mode=launch_mode,
    )
    return MixGemmEpilogueEstimate(
        roofline=rf,
        partition_mode=pmode,
        m=m,
        n=n,
        k=k,
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        l0_k=l0_k,
        workers=active_aic,
        panel_nz=panel_nz,
        weight_bytes_per_aic=weight_bytes_per_aic,
        activation_bytes_per_aic=act_bytes_per_aic,
        weight_replication_factor=weight_rep,
        total_l0_k_steps=total_l0_steps,
        t_mte2_us=t_mte2,
        t_scalar_loop_us=t_scalar_loop,
        t_aiv_epilogue_us=t_aiv_epilogue,
        pure_body_us=pure_body_us,
        standalone_launch_floor_us=spec.standalone_launch_floor_us,
        launch_overhead_us=launch_overhead_us,
        t_standalone_us=t_standalone_us,
        t_kernel_us=t_kernel_us,
        dominant_pipe=dom_pipe,
    )


# ---------------------------------------------------------------------------
# Specialized Estimator 4: MoE Grouped PanelNZ GEMM (e.g. W13 MXFP4 Multi-Wave)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MoeGroupedGemmEstimate:
    """Calibrated multi-wave Layer 1.5 estimator for MoE Grouped PanelNZ GEMM (e.g., W13 MXFP4).

    Models uneven expert-strip waves across active AICs:
    - Wave 1..k (full chip): all `active_aic` share aggregate HBM bandwidth (`dram_aic_read_gbps / 32`).
    - Tail wave (partial chip, e.g. `hot33x2` 36 strips -> 4 overflow workers): active tail workers
      scale up to single-cluster `per_cluster_read_gbps` (`164.84 GB/s` for PanelNZ).
    - Separates `pure_body_us` vs `standalone_launch_floor_us` (`~5.0 us`) and `pipe_all_in_loop` cost.
    """

    roofline: MicroRooflineResult
    num_experts: int
    total_strips: int
    tiles_per_strip: int
    critical_worker_tiles: int
    tail_wave_workers: int
    total_weight_bytes: int
    critical_worker_bytes: int
    panel_nz: bool
    pipe_all_in_loop: bool
    t_hbm_floor_us: float
    t_mte2_us: float
    pure_body_us: float
    standalone_launch_floor_us: float
    launch_overhead_us: float
    t_standalone_us: float
    t_kernel_us: float
    dominant_pipe: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "op_id": self.roofline.op_id,
            "sku": self.roofline.sku,
            "num_experts": self.num_experts,
            "total_strips": self.total_strips,
            "tiles_per_strip": self.tiles_per_strip,
            "critical_worker_tiles": self.critical_worker_tiles,
            "tail_wave_workers": self.tail_wave_workers,
            "total_weight_bytes": self.total_weight_bytes,
            "critical_worker_bytes": self.critical_worker_bytes,
            "panel_nz": self.panel_nz,
            "pipe_all_in_loop": self.pipe_all_in_loop,
            "t_hbm_floor_us": round(self.t_hbm_floor_us, 6),
            "t_mte2_us": round(self.t_mte2_us, 6),
            "pure_body_us": round(self.pure_body_us, 6),
            "standalone_launch_floor_us": round(self.standalone_launch_floor_us, 6),
            "launch_overhead_us": round(self.launch_overhead_us, 6),
            "t_standalone_us": round(self.t_standalone_us, 6),
            "t_kernel_us": round(self.t_kernel_us, 6),
            "dominant_pipe": self.dominant_pipe,
        }


def estimate_moe_grouped_gemm(
    *,
    expert_row_counts: Sequence[int],
    k: int = 6144,
    n: int = 8192,
    chunk_rows: int = 64,
    strips_per_chunk: int = 8,
    tiles_per_strip: int = 2,
    cube_dtype: str = "mxfp4",
    active_aic: int = 32,
    panel_nz: bool = True,
    pipe_all_in_loop: bool = True,
    cold_hbm: bool = True,
    launch_mode: str = LAUNCH_MODE_IN_GRAPH,
    calibrated: bool = True,
    hw: Optional[MicroHardwareSpec] = None,
    op_id: str = "w13_moe_grouped_gemm",
) -> MoeGroupedGemmEstimate:
    """Estimate multi-wave MoE Grouped GEMM (e.g., GLM-5.3 W13 MXFP4 PanelNZ) with overflow cliffs."""
    if k <= 0 or n <= 0 or chunk_rows <= 0 or strips_per_chunk <= 0 or tiles_per_strip <= 0 or active_aic <= 0:
        raise ValueError("k, n, chunk_rows, strips_per_chunk, tiles_per_strip, active_aic must be positive")
    spec = hw if hw is not None else MicroHardwareSpec.ascend_950dt()
    aics = max(1, min(spec.aic_count, int(active_aic)))
    bpe = DTYPE_STORAGE_BYTES.get(cube_dtype.lower(), 17.0 / 32.0)

    active_chunks = sum(_ceil_div(max(0, int(r)), chunk_rows) for r in expert_row_counts if int(r) > 0)
    num_active_experts = sum(1 for r in expert_row_counts if int(r) > 0)
    total_strips = active_chunks * strips_per_chunk
    bytes_per_chunk = int(round(k * n * bpe))
    bytes_per_strip = bytes_per_chunk // strips_per_chunk
    total_weight_bytes = active_chunks * bytes_per_chunk

    full_waves = total_strips // aics
    rem_strips = total_strips % aics
    critical_strips = full_waves + (1 if rem_strips > 0 else 0)
    critical_worker_tiles = critical_strips * tiles_per_strip
    critical_worker_bytes = critical_strips * bytes_per_strip

    ws_mib: Optional[float] = None if cold_hbm else float(total_weight_bytes) / float(MIB)
    mte2_eff = 1.0 if panel_nz else spec.nd_to_nz_mte2_eff
    # HBM conservation: each expert chunk's MXFP8 activations are read once from HBM and shared in L2 across strips
    total_rows = sum(max(0, int(r)) for r in expert_row_counts)
    avg_rows_per_chunk = max(1, _ceil_div(total_rows, max(1, active_chunks)))
    act_bytes_per_chunk = int(math.ceil(min(avg_rows_per_chunk, chunk_rows) * k * DTYPE_STORAGE_BYTES["mxfp8"]))
    strip_read_bytes = bytes_per_strip + _ceil_div(act_bytes_per_chunk, strips_per_chunk)

    # Full waves run with all `aics` sharing MIX HBM read BW; partial tail wave runs with `rem_strips` AICs
    # Note: `effective_read_gbps("mix", ..., active_cores)` maps clusters = ceil(active_cores / 2).
    t_mte2 = 0.0
    l2_hit = 0.0
    if full_waves > 0:
        agg_full, l2_hit = spec.effective_read_gbps("mix", ws_mib, aics * 2, concurrent_write=False)
        per_aic_full = min(agg_full / float(aics), spec.per_cluster_read_gbps * mte2_eff)
        t_mte2 += float(full_waves * strip_read_bytes) / (1000.0 * max(1e-6, per_aic_full))
    if rem_strips > 0:
        agg_rem, l2_hit_rem = spec.effective_read_gbps("mix", ws_mib, rem_strips * 2, concurrent_write=False)
        per_aic_rem = min(agg_rem / float(rem_strips), spec.per_cluster_read_gbps * mte2_eff)
        t_mte2 += float(strip_read_bytes) / (1000.0 * max(1e-6, per_aic_rem))
        if full_waves == 0:
            l2_hit = l2_hit_rem

    t_hbm_floor = float(total_weight_bytes) / (1000.0 * spec.dram_aic_read_gbps)
    t_mte1 = float(critical_worker_bytes) / (1000.0 * spec.onchip_core_gbps("L1->L0B"))
    f_eff = fractal_efficiency(min(avg_rows_per_chunk, chunk_rows), n // strips_per_chunk, 64, cube_dtype)
    t_cube = (2.0 * float(min(avg_rows_per_chunk, chunk_rows)) * float(n // strips_per_chunk) * float(k) * float(critical_strips)) / (
        spec.cube_core_tflops(cube_dtype) * 1e6 * f_eff
    )

    if calibrated:
        pipe_all_pen = float(critical_worker_tiles) * spec.pipe_all_tile_penalty_us if pipe_all_in_loop else 0.0
        # Branch-free per-tile non-overlapping K-loop scalar issue (custom C++ loop ~0.25 us/tile)
        k_l1_steps_per_tile = _ceil_div(k, 256)
        per_tile_scalar_non_overlap = spec.pipe_s_non_overlap_ratio * float(k_l1_steps_per_tile) * 0.023
        t_extra = (
            spec.scalar_prologue_mix_us
            + pipe_all_pen
            + float(critical_worker_tiles) * per_tile_scalar_non_overlap
            + spec.scalar_prologue_aiv_us
            + spec.gm_dma_write_lat_us
            + spec.tau_cc_us
        )
        pure_body_us = max(t_mte2, t_mte1, t_cube) + t_extra
    else:
        pure_body_us = t_hbm_floor

    launch_overhead_us = compute_launch_overhead_us(
        pure_body_us,
        launch_mode=launch_mode,
        standalone_launch_floor_us=spec.standalone_launch_floor_us,
        batched_stream_gap_us=spec.batched_stream_gap_us,
    )
    t_standalone_us = pure_body_us + spec.standalone_launch_floor_us
    t_kernel_us = pure_body_us + launch_overhead_us
    dom_pipe = PIPE_MTE2 if t_mte2 >= max(t_mte1, t_cube) else (PIPE_MTE1 if t_mte1 >= t_cube else PIPE_M)

    clk_mhz = spec.clk_ghz * 1000.0
    tiles_f = float(max(1, critical_worker_tiles))
    pipes = PipeBreakdown(
        pipe_mte2_us=t_mte2 / tiles_f,
        pipe_mte1_us=t_mte1 / tiles_f,
        pipe_m_us=t_cube / tiles_f,
        pipe_fix_us=0.0,
        pipe_v_us=0.0,
        pipe_mte3_us=spec.gm_dma_write_lat_us / tiles_f,
        pipe_s_us=(spec.scalar_prologue_mix_us + spec.tau_cc_us) / tiles_f,
    )
    ii_us = pure_body_us / tiles_f
    ii = InitiationIntervalResult(
        res_mii_us=ii_us,
        rec_mii_us=0.0,
        buffer_mii_us=ii_us,
        ii_us=ii_us,
        ii_limiter="ResMII",
        dominant_pipe=dom_pipe,
    )
    rf = MicroRooflineResult(
        op_id=op_id,
        sku=spec.sku,
        role="MIX",
        pipes=pipes,
        ii=ii,
        t_first_us=pure_body_us,
        t_steady_us=ii_us,
        t_tile_us=pure_body_us,
        waves=critical_strips,
        t_kernel_us=t_kernel_us,
        t_serial_us=t_mte2 + t_mte1 + t_cube + launch_overhead_us,
        cycles_per_iter=ii_us * clk_mhz,
        total_cycles=t_kernel_us * clk_mhz,
        overlap_factor=1.0,
        dominant_pipe=dom_pipe,
        fractal_efficiency=f_eff,
        stride_factor=1.0,
        l2_hit_fraction=l2_hit,
        l2_spill_risk=(float(total_weight_bytes) / float(MIB)) > spec.l2_aic_cliff_mib,
        sram_legality_ok=True,
        sram_violations=(),
        sram_totals_bytes={"L1": 0, "L0A": 0, "L0B": 0, "L0C": 0, "UB": 0},
        evidence_tier="LAYER15_ROOFLINE_GRADE_M" if spec.grade.upper() == "M" else "LAYER15_ROOFLINE_GRADE_D",
        pure_body_us=pure_body_us,
        standalone_launch_floor_us=spec.standalone_launch_floor_us,
        launch_overhead_us=launch_overhead_us,
        t_standalone_us=t_standalone_us,
        launch_mode=launch_mode,
    )
    return MoeGroupedGemmEstimate(
        roofline=rf,
        num_experts=num_active_experts,
        total_strips=total_strips,
        tiles_per_strip=tiles_per_strip,
        critical_worker_tiles=critical_worker_tiles,
        tail_wave_workers=rem_strips,
        total_weight_bytes=total_weight_bytes,
        critical_worker_bytes=critical_worker_bytes,
        panel_nz=panel_nz,
        pipe_all_in_loop=pipe_all_in_loop,
        t_hbm_floor_us=t_hbm_floor,
        t_mte2_us=t_mte2,
        pure_body_us=pure_body_us,
        standalone_launch_floor_us=spec.standalone_launch_floor_us,
        launch_overhead_us=launch_overhead_us,
        t_standalone_us=t_standalone_us,
        t_kernel_us=t_kernel_us,
        dominant_pipe=dom_pipe,
    )


def estimate_n1_onchip_reference(
    payload_bytes: int = MIB,
    *,
    double_buffered: bool = True,
    hw: Optional[MicroHardwareSpec] = None,
) -> Dict[str, float]:
    """Direct N1 `L0C->UB->Vec->UB->L1` calibration check against `npu-118` Grade-M anchor."""
    spec = hw if hw is not None else MicroHardwareSpec.ascend_950dt()
    p = float(payload_bytes)
    l0c_ub_us = p / (spec.l0c_to_ub_tbps * 1e6)
    ub_l1_us = p / (spec.ub_to_l1_tbps * 1e6)
    # Calibrated on-chip stage overhead matching BusPhysicsV3 (0.45 us @ 1 MiB)
    stage_ovh_us = 0.4545 * (p / float(MIB))
    t_single = l0c_ub_us + ub_l1_us + stage_ovh_us + spec.tau_cc_us
    t_half_aic = l0c_ub_us + 0.5 * stage_ovh_us
    t_half_aiv = ub_l1_us + 0.5 * stage_ovh_us
    t_double = max(t_half_aic, t_half_aiv, spec.tau_cc_us, (1.0 - spec.n1_eta) * t_single)
    pred = t_double if double_buffered else t_single
    return {
        "payload_bytes": float(payload_bytes),
        "t_single_us": t_single,
        "t_double_us": t_double,
        "predicted_us": pred,
        "tau_cc_us": spec.tau_cc_us,
        "eta_n1": spec.n1_eta,
    }


# ---------------------------------------------------------------------------
# Headroom Attribution & Global_ROI_Score Macro-Guidance
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HeadroomAttribution:
    """Four-way orthogonal decomposition of `Headroom = max(0, T_meas - T_6pipe_floor)`."""

    t_measured_us: float
    t_current_model_us: float
    t_6pipe_floor_us: float
    headroom_us: float
    delta_boundary_us: float
    delta_tiling_us: float
    delta_pipeline_us: float
    delta_residual_us: float
    recommended_action: str


def compute_headroom_attribution(
    t_measured_us: float,
    t_6pipe_floor_us: float,
    *,
    t_current_model_us: Optional[float] = None,
    boundary_spill_us: float = 0.0,
    tiling_gap_us: float = 0.0,
) -> HeadroomAttribution:
    """Decompose `Headroom = boundary + tiling + pipeline + residual` to route M1 vs M2."""
    meas = _nonneg_float(t_measured_us, "t_measured_us")
    floor = _nonneg_float(t_6pipe_floor_us, "t_6pipe_floor_us")
    headroom = max(0.0, meas - floor)
    curr = floor if t_current_model_us is None else _nonneg_float(t_current_model_us, "t_current_model_us")

    d_boundary = min(headroom, max(0.0, boundary_spill_us))
    rem = max(0.0, headroom - d_boundary)
    d_tiling = min(rem, max(0.0, tiling_gap_us if tiling_gap_us > 0.0 else max(0.0, curr - floor)))
    rem2 = max(0.0, rem - d_tiling)
    # Excess of measured time over modeled current config = intra-kernel pipeline stalls/bubbles
    d_pipeline = min(rem2, max(0.0, meas - curr - d_boundary))
    d_residual = max(0.0, rem2 - d_pipeline)

    if headroom <= 1e-6:
        action = "AT_FLOOR"
    elif d_boundary >= max(d_tiling, d_pipeline, d_residual):
        action = "LAYOUT_MIX_FUSION"
    elif d_tiling >= max(d_pipeline, d_residual):
        action = "TIER_M1_TILING"
    else:
        action = "TIER_M2_PMU_EVOLVE"

    return HeadroomAttribution(
        t_measured_us=meas,
        t_current_model_us=curr,
        t_6pipe_floor_us=floor,
        headroom_us=headroom,
        delta_boundary_us=d_boundary,
        delta_tiling_us=d_tiling,
        delta_pipeline_us=d_pipeline,
        delta_residual_us=d_residual,
        recommended_action=action,
    )


@dataclass(frozen=True)
class GlobalROIScore:
    """Macro-guided micro-optimization priority score with critical-path pruning."""

    op_id: str
    freq: int
    s_cp: float
    t_measured_us: float
    t_6pipe_floor_us: float
    headroom_us: float
    delta_t_l2_bus_us: float
    expected_step_gain_us: float
    cost_tier: float
    r_acc: float
    lambda_risk: float
    score: float
    stop_loss_threshold_us: float
    admitted: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_global_roi_score(
    op_id: str,
    *,
    freq: int,
    s_cp: float,
    t_measured_us: float,
    t_6pipe_floor_us: float,
    delta_t_l2_bus_us: float = 0.0,
    cost_tier: float = 1.0,
    r_acc: float = 0.0,
    lambda_risk: float = 1.0,
    graph_itl_us: Optional[float] = None,
    min_abs_gain_us: float = 50.0,
    min_rel_itl: float = 0.005,
) -> GlobalROIScore:
    """Compute blueprint `Global_ROI_Score(i)` and stop-loss admission gate.

        Global_ROI_Score(i) = freq_i * [S_CP(i) * (T_meas(i) - T_6pipe_floor(i)) + dT_L2_bus(i)]
                              / (Cost_tier(i) * (1 + lambda_risk * R_acc(i)))
    """
    if freq < 0:
        raise ValueError(f"freq must be >= 0, got {freq}")
    s_cp_clamped = max(0.0, min(1.0, float(s_cp)))
    meas = _nonneg_float(t_measured_us, "t_measured_us")
    floor = _nonneg_float(t_6pipe_floor_us, "t_6pipe_floor_us")
    ct = _pos_float(cost_tier, "cost_tier")
    ra = max(0.0, min(1.0, float(r_acc)))
    lr = _nonneg_float(lambda_risk, "lambda_risk")

    headroom = max(0.0, meas - floor)
    per_layer_gain = s_cp_clamped * headroom + float(delta_t_l2_bus_us)
    step_gain = float(freq) * per_layer_gain
    denom = ct * (1.0 + lr * ra)
    score = step_gain / denom

    threshold = min_abs_gain_us
    if graph_itl_us is not None and graph_itl_us > 0.0:
        threshold = max(threshold, min_rel_itl * float(graph_itl_us))
    admitted = step_gain >= threshold

    return GlobalROIScore(
        op_id=op_id,
        freq=freq,
        s_cp=s_cp_clamped,
        t_measured_us=meas,
        t_6pipe_floor_us=floor,
        headroom_us=headroom,
        delta_t_l2_bus_us=float(delta_t_l2_bus_us),
        expected_step_gain_us=step_gain,
        cost_tier=ct,
        r_acc=ra,
        lambda_risk=lr,
        score=score,
        stop_loss_threshold_us=threshold,
        admitted=admitted,
    )


# ---------------------------------------------------------------------------
# W3 MicroKernelReceipt & MicroDiagnosticCard Consumers + Calibration Tracker
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MicroDiagnosticCard:
    """Structured Profile-Arm diagnostic card (`mk-micro-diag/v1`) from msprof + disasm lint."""

    schema_version: str = "mk-micro-diag/v1"
    op_id: str = ""
    t_measured_us: float = 0.0
    t_6pipe_floor_us: float = 0.0
    eff: float = 0.0
    dominant_pipe: str = PIPE_S
    headroom_breakdown_us: Dict[str, float] = field(default_factory=dict)
    msprof_ratios: Dict[str, float] = field(default_factory=dict)
    auto_diagnosis: Tuple[str, ...] = ()
    code_size_bytes: int = 0
    pipe_all_in_loop_count: int = 0
    vs_roundtrip_in_loop_count: int = 0
    strided_load_align_128b: int = 0
    gm_stack_spill_detected: bool = False
    expected_a5_isa_present: Dict[str, bool] = field(default_factory=dict)

    @property
    def sum_active_pipe_ratios(self) -> float:
        if "sum_active_pipe_ratios" in self.msprof_ratios:
            return float(self.msprof_ratios["sum_active_pipe_ratios"])
        return sum(
            float(v)
            for k, v in self.msprof_ratios.items()
            if k.endswith("_ratio") and "miss" not in k and "hit" not in k
        )

    @property
    def diagnostic_flags(self) -> Tuple[str, ...]:
        flags = list(self.auto_diagnosis)
        if self.pipe_all_in_loop_count > 0:
            flags.append(f"PIPE_ALL_IN_LOOP({self.pipe_all_in_loop_count})")
        if self.vs_roundtrip_in_loop_count > 0:
            flags.append(f"VS_ROUNDTRIP_IN_LOOP({self.vs_roundtrip_in_loop_count})")
        if self.strided_load_align_128b > 0:
            flags.append(f"STRIDED_LOAD_ALIGN_128B({self.strided_load_align_128b})")
        if self.gm_stack_spill_detected:
            flags.append("GM_STACK_SPILL")
        if self.code_size_bytes > 32 * KIB:
            flags.append(f"ICACHE_PRESSURE({self.code_size_bytes}B)")
        # Preserve order, deduplicate
        return tuple(dict.fromkeys(flags))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MicroDiagnosticCard":
        l15 = data.get("layer15_roofline") or {}
        pmu = data.get("msprof_op_profile_arm") or data.get("profile_arm") or {}
        lint = data.get("disasm_static_lint") or data.get("static_lint") or {}

        raw_pipe = l15.get("dominant_pipe") or data.get("dominant_pipe") or PIPE_S
        dom = canonical_pipe_name(str(raw_pipe))

        def _count_items(val: Any) -> int:
            if isinstance(val, int):
                return val
            if isinstance(val, list):
                return sum(int(x.get("count", 1)) if isinstance(x, Mapping) else 1 for x in val)
            return 0

        ratios = {
            k: float(v)
            for k, v in pmu.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
        return cls(
            schema_version=str(data.get("schema_version", "mk-micro-diag/v1")),
            op_id=str(data.get("op_id", "")),
            t_measured_us=float(l15.get("t_measured_us", data.get("t_measured_us", 0.0))),
            t_6pipe_floor_us=float(l15.get("t_6pipe_floor_us", data.get("t_6pipe_floor_us", 0.0))),
            eff=float(l15.get("eff", data.get("eff", 0.0))),
            dominant_pipe=dom,
            headroom_breakdown_us={
                str(k): float(v) for k, v in (l15.get("headroom_breakdown_us") or {}).items()
            },
            msprof_ratios=ratios,
            auto_diagnosis=tuple(str(x) for x in (pmu.get("auto_diagnosis") or ())),
            code_size_bytes=int(lint.get("code_size_bytes", 0)),
            pipe_all_in_loop_count=_count_items(lint.get("pipe_all_in_loop", 0)),
            vs_roundtrip_in_loop_count=_count_items(lint.get("vs_roundtrip_in_loop", 0)),
            strided_load_align_128b=int(lint.get("strided_load_align_128b", 0)),
            gm_stack_spill_detected=bool(lint.get("gm_stack_spill_detected", False)),
            expected_a5_isa_present={
                str(k): bool(v) for k, v in (lint.get("expected_a5_isa_present") or {}).items()
            },
        )


@dataclass(frozen=True)
class MicroKernelReceipt:
    """Clean-Arm sealed micro-kernel receipt (`mk-micro-receipt/v1`) from W3 Micro-Tuner."""

    schema_version: str = "mk-micro-receipt/v1"
    op_id: str = ""
    family: str = "M1_STRIDED_VEC"
    role: str = "AIV"
    sku: str = "Ascend950DT_9581"
    # Clean Arm timing evidence
    new_service_us: float = 0.0
    baseline_service_us: float = 0.0
    abba_ci95_delta_us: Tuple[float, float] = (0.0, 0.0)
    abba_valid_blocks: int = 0
    t_6pipe_floor_us: float = 0.0
    roofline_efficiency: float = 0.0
    dominant_pipe: str = PIPE_V
    # Physical SRAM & bus deltas
    ub_bytes: int = 0
    l1_bytes: int = 0
    l0a_bytes: int = 0
    l0b_bytes: int = 0
    l0c_bytes: int = 0
    dcache_kib: int = 32
    gm_read_bytes_delta: int = 0
    gm_write_bytes_delta: int = 0
    l2_working_set_mib: float = 0.0
    l2_spill_risk: bool = False
    # Binary & accuracy sealing
    edge_contracts_sha256: Tuple[str, ...] = ()
    object_path: str = ""
    sha256: str = ""
    code_size_bytes: int = 0
    abi_symbol: str = ""
    ulp_pass: bool = True
    max_ulp: int = 0
    rms_rel: float = 0.0
    accuracy_contract_version: str = "v3.5"
    pmu_profile_arm_ref: Optional[str] = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MicroKernelReceipt":
        if not isinstance(data, Mapping):
            raise ValueError("MicroKernelReceipt payload must be a mapping")
        new_us = float(
            data.get("new_service_us", data.get("measured_us", data.get("candidate_us", 0.0)))
        )
        base_us = float(
            data.get("baseline_service_us", data.get("baseline_us", new_us))
        )
        floor_us = float(data.get("t_6pipe_floor_us", data.get("floor_us", 0.0)))
        eff = float(
            data.get(
                "roofline_efficiency",
                (floor_us / new_us) if (floor_us > 0.0 and new_us > 0.0) else 0.0,
            )
        )
        ci_raw = data.get("abba_ci95_delta_us", data.get("ci95_delta_us", (0.0, 0.0)))
        if isinstance(ci_raw, (list, tuple)) and len(ci_raw) == 2:
            ci95 = (float(ci_raw[0]), float(ci_raw[1]))
        else:
            ci95 = (0.0, 0.0)
        dom_raw = data.get("dominant_pipe", PIPE_V)
        dom = canonical_pipe_name(str(dom_raw))
        role = str(data.get("role", "AIV")).upper()
        ws_mib = float(data.get("l2_working_set_mib", data.get("working_set_mib", 0.0)))
        spill_default = (ws_mib > 160.0) if role == "AIC" else (ws_mib > 112.0)
        return cls(
            schema_version=str(data.get("schema_version", "mk-micro-receipt/v1")),
            op_id=str(data.get("op_id", "")),
            family=str(data.get("family", "M1_STRIDED_VEC")),
            role=role,
            sku=str(data.get("sku", "Ascend950DT_9581")),
            new_service_us=new_us,
            baseline_service_us=base_us,
            abba_ci95_delta_us=ci95,
            abba_valid_blocks=int(data.get("abba_valid_blocks", data.get("valid_blocks", 0))),
            t_6pipe_floor_us=floor_us,
            roofline_efficiency=eff,
            dominant_pipe=dom,
            ub_bytes=int(data.get("ub_bytes", 0)),
            l1_bytes=int(data.get("l1_bytes", 0)),
            l0a_bytes=int(data.get("l0a_bytes", 0)),
            l0b_bytes=int(data.get("l0b_bytes", 0)),
            l0c_bytes=int(data.get("l0c_bytes", 0)),
            dcache_kib=int(data.get("dcache_kib", 32)),
            gm_read_bytes_delta=int(data.get("gm_read_bytes_delta", data.get("gm_read_delta_bytes", 0))),
            gm_write_bytes_delta=int(data.get("gm_write_bytes_delta", data.get("gm_write_delta_bytes", 0))),
            l2_working_set_mib=ws_mib,
            l2_spill_risk=bool(data.get("l2_spill_risk", spill_default)),
            edge_contracts_sha256=tuple(str(x) for x in (data.get("edge_contracts_sha256") or ())),
            object_path=str(data.get("object_path", "")),
            sha256=str(data.get("sha256", "")),
            code_size_bytes=int(data.get("code_size_bytes", 0)),
            abi_symbol=str(data.get("abi_symbol", "")),
            ulp_pass=bool(data.get("ulp_pass", True)),
            max_ulp=int(data.get("max_ulp", 0)),
            rms_rel=float(data.get("rms_rel", 0.0)),
            accuracy_contract_version=str(data.get("accuracy_contract_version", "v3.5")),
            pmu_profile_arm_ref=data.get("pmu_profile_arm_ref"),
        )

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["abba_ci95_delta_us"] = list(self.abba_ci95_delta_us)
        d["edge_contracts_sha256"] = list(self.edge_contracts_sha256)
        return d


def load_micro_kernel_receipt(
    source: Union[MicroKernelReceipt, Mapping[str, Any], Path, str],
) -> MicroKernelReceipt:
    """Load a `MicroKernelReceipt` from an object, dict, JSON string, or file path."""
    if isinstance(source, MicroKernelReceipt):
        return source
    if isinstance(source, Mapping):
        return MicroKernelReceipt.from_dict(source)
    if isinstance(source, Path):
        return MicroKernelReceipt.from_dict(json.loads(source.read_text(encoding="utf-8")))
    if isinstance(source, str):
        stripped = source.strip()
        if stripped.startswith("{"):
            return MicroKernelReceipt.from_dict(json.loads(stripped))
        return MicroKernelReceipt.from_dict(json.loads(Path(source).read_text(encoding="utf-8")))
    raise TypeError(f"Unsupported receipt source type: {type(source).__name__}")


def load_micro_diagnostic_card(
    source: Union[MicroDiagnosticCard, Mapping[str, Any], Path, str],
) -> MicroDiagnosticCard:
    """Load a `MicroDiagnosticCard` from an object, dict, JSON string, or file path."""
    if isinstance(source, MicroDiagnosticCard):
        return source
    if isinstance(source, Mapping):
        return MicroDiagnosticCard.from_dict(source)
    if isinstance(source, Path):
        return MicroDiagnosticCard.from_dict(json.loads(source.read_text(encoding="utf-8")))
    if isinstance(source, str):
        stripped = source.strip()
        if stripped.startswith("{"):
            return MicroDiagnosticCard.from_dict(json.loads(stripped))
        return MicroDiagnosticCard.from_dict(json.loads(Path(source).read_text(encoding="utf-8")))
    raise TypeError(f"Unsupported diagnostic card source type: {type(source).__name__}")


# ---------------------------------------------------------------------------
# Signed Calibration Residual Tracker (unclamped `measured - predicted`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CalibrationResidualEntry:
    """Single unclamped signed calibration residual comparing Layer 1.5 vs silicon receipt."""

    op_id: str
    sku: str
    family: str
    predicted_us: float
    measured_us: float
    signed_residual_us: float  # measured_us - predicted_us (unclamped; >0 => silicon slower)
    abs_error_us: float
    rel_error: float  # signed_residual_us / measured_us
    abs_pct_error: float
    predicted_dominant_pipe: str
    observed_dominant_pipe: str
    dominant_pipe_match: bool
    diagnostic_flags: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "op_id": self.op_id,
            "sku": self.sku,
            "family": self.family,
            "predicted_us": round(self.predicted_us, 6),
            "measured_us": round(self.measured_us, 6),
            "signed_residual_us": round(self.signed_residual_us, 6),
            "abs_error_us": round(self.abs_error_us, 6),
            "rel_error": round(self.rel_error, 6),
            "abs_pct_error": round(self.abs_pct_error, 4),
            "predicted_dominant_pipe": self.predicted_dominant_pipe,
            "observed_dominant_pipe": self.observed_dominant_pipe,
            "dominant_pipe_match": self.dominant_pipe_match,
            "diagnostic_flags": list(self.diagnostic_flags),
        }


class CalibrationResidualTracker:
    """Tracks unclamped signed calibration residuals (`measured - predicted`) over W3 receipts."""

    def __init__(self) -> None:
        self._entries: List[CalibrationResidualEntry] = []

    @property
    def entries(self) -> Tuple[CalibrationResidualEntry, ...]:
        return tuple(self._entries)

    def record(
        self,
        *,
        predicted: Union[MicroRooflineResult, float],
        receipt: Optional[MicroKernelReceipt] = None,
        diagnostic_card: Optional[MicroDiagnosticCard] = None,
        op_id: Optional[str] = None,
        measured_us: Optional[float] = None,
        predicted_dominant_pipe: Optional[str] = None,
        observed_dominant_pipe: Optional[str] = None,
        sku: Optional[str] = None,
        family: Optional[str] = None,
    ) -> CalibrationResidualEntry:
        """Record one unclamped signed residual `(measured_us - predicted_us)`."""
        if isinstance(predicted, MicroRooflineResult):
            pred_us = predicted.t_kernel_us
            pred_pipe = predicted.dominant_pipe
            resolved_op = op_id or predicted.op_id
            resolved_sku = sku or predicted.sku
        else:
            pred_us = _nonneg_float(predicted, "predicted")
            pred_pipe = canonical_pipe_name(predicted_dominant_pipe or PIPE_V)
            resolved_op = op_id or ""
            resolved_sku = sku or "Ascend950DT_9581"

        if receipt is not None:
            resolved_op = resolved_op or receipt.op_id
            resolved_sku = receipt.sku or resolved_sku
            resolved_family = family or receipt.family
            meas_us = receipt.new_service_us if measured_us is None else float(measured_us)
            obs_pipe = canonical_pipe_name(observed_dominant_pipe or receipt.dominant_pipe)
        elif diagnostic_card is not None:
            resolved_op = resolved_op or diagnostic_card.op_id
            resolved_family = family or "M2_DIAG"
            meas_us = diagnostic_card.t_measured_us if measured_us is None else float(measured_us)
            obs_pipe = canonical_pipe_name(observed_dominant_pipe or diagnostic_card.dominant_pipe)
        else:
            if measured_us is None:
                raise ValueError("Must supply receipt, diagnostic_card, or explicit measured_us")
            resolved_family = family or "UNKNOWN"
            meas_us = float(measured_us)
            obs_pipe = canonical_pipe_name(observed_dominant_pipe or pred_pipe)

        flags = diagnostic_card.diagnostic_flags if diagnostic_card is not None else ()
        signed_res = meas_us - pred_us
        abs_err = abs(signed_res)
        rel_err = (signed_res / meas_us) if meas_us > 0.0 else 0.0
        ape = abs(rel_err) * 100.0

        entry = CalibrationResidualEntry(
            op_id=resolved_op,
            sku=resolved_sku,
            family=resolved_family,
            predicted_us=pred_us,
            measured_us=meas_us,
            signed_residual_us=signed_res,
            abs_error_us=abs_err,
            rel_error=rel_err,
            abs_pct_error=ape,
            predicted_dominant_pipe=pred_pipe,
            observed_dominant_pipe=obs_pipe,
            dominant_pipe_match=(pred_pipe == obs_pipe),
            diagnostic_flags=flags,
        )
        self._entries.append(entry)
        return entry

    def summary(self) -> Dict[str, Any]:
        """Aggregate signed bias, MAE, MAPE, pipe-match rate, and per-family residuals."""
        n = len(self._entries)
        if n == 0:
            return {
                "count": 0,
                "signed_bias_us": 0.0,
                "mae_us": 0.0,
                "mape_pct": 0.0,
                "max_abs_error_us": 0.0,
                "dominant_pipe_match_rate": 0.0,
                "by_family": {},
                "entries": [],
            }
        bias = sum(e.signed_residual_us for e in self._entries) / float(n)
        mae = sum(e.abs_error_us for e in self._entries) / float(n)
        mape = sum(e.abs_pct_error for e in self._entries) / float(n)
        max_abs = max(e.abs_error_us for e in self._entries)
        pipe_rate = sum(1 for e in self._entries if e.dominant_pipe_match) / float(n)

        by_family: Dict[str, Dict[str, Any]] = {}
        for fam in sorted({e.family for e in self._entries}):
            f_entries = [e for e in self._entries if e.family == fam]
            fn = float(len(f_entries))
            by_family[fam] = {
                "count": len(f_entries),
                "signed_bias_us": round(sum(e.signed_residual_us for e in f_entries) / fn, 6),
                "mape_pct": round(sum(e.abs_pct_error for e in f_entries) / fn, 4),
            }

        return {
            "count": n,
            "signed_bias_us": round(bias, 6),
            "mae_us": round(mae, 6),
            "mape_pct": round(mape, 4),
            "max_abs_error_us": round(max_abs, 6),
            "dominant_pipe_match_rate": round(pipe_rate, 4),
            "by_family": by_family,
            "entries": [e.to_dict() for e in self._entries],
        }


# ---------------------------------------------------------------------------
# Receipt Consumer Helper (Clean Delta Estimate without Touching Frozen Modules)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MicroReceiptDeltaEstimate:
    """Clean, non-invasive delta estimate computed from a W3 `MicroKernelReceipt` JSON."""

    op_id: str
    sku: str
    family: str
    role: str
    baseline_service_us: float
    new_service_us: float
    solo_delta_us: float  # baseline - new (positive = speedup)
    context_bw_adjustment_us: float  # [F(BW_shared) - F(BW_solo)] incremental non-double-counted delta
    context_delta_us: float
    step_delta_us: float  # freq * s_cp * context_delta_us
    predicted_us: float
    t_6pipe_floor_us: float
    roofline_efficiency: float
    signed_calibration_residual_us: float  # new_service_us - predicted_us (unclamped)
    gm_read_bytes_delta: int
    gm_write_bytes_delta: int
    l2_spill_risk: bool
    sram_legality_ok: bool
    gate_admitted: bool
    gate_violations: Tuple[str, ...]
    diagnostic_flags: Tuple[str, ...]
    receipt_sha256: str
    evidence_tier: str = "VERIFIED_MICRO_RECEIPT"

    def to_kernel_descriptor_patch(self) -> Dict[str, Any]:
        """Non-invasive patch dict to feed into `mk-sim` `ROI_reopt` without mutating frozen code."""
        return {
            "op_id": self.op_id,
            "role": self.role,
            "service_us": round(self.new_service_us, 6),
            "delta_us": round(self.context_delta_us, 6),
            "gm_read_bytes_delta": self.gm_read_bytes_delta,
            "gm_write_bytes_delta": self.gm_write_bytes_delta,
            "l2_spill_risk": self.l2_spill_risk,
            "sram_legality_ok": self.sram_legality_ok,
            "gate_admitted": self.gate_admitted,
            "receipt_sha256": self.receipt_sha256,
            "evidence_tier": self.evidence_tier if self.gate_admitted else "REJECTED_MICRO_RECEIPT",
        }

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def consume_micro_kernel_receipt(
    receipt_source: Union[MicroKernelReceipt, Mapping[str, Any], Path, str],
    *,
    predicted: Optional[Union[MicroRooflineResult, float]] = None,
    workload: Optional[MicroKernelWorkload] = None,
    diagnostic_card: Optional[Union[MicroDiagnosticCard, Mapping[str, Any], Path, str]] = None,
    hw: Optional[MicroHardwareSpec] = None,
    freq: int = 1,
    s_cp: float = 1.0,
    bw_solo_gbps: Optional[float] = None,
    bw_shared_gbps: Optional[float] = None,
    min_abba_blocks: int = 12,
    require_positive_ci95: bool = False,
    tracker: Optional[CalibrationResidualTracker] = None,
) -> MicroReceiptDeltaEstimate:
    """Consume a W3 `MicroKernelReceipt` JSON and compute a clean, non-double-counted delta estimate.

    - Never touches any frozen simulator module.
    - Applies V0 incremental bandwidth context formula:
        T_k^context = T_k^solo + [F_k(BW_shared) - F_k(BW_solo)]
      where `F_k(BW) = |gm_delta_bytes| / (1000 * BW)` preserves bandwidth conservation.
    - Records the unclamped signed residual (`measured - predicted`) into `tracker` when supplied.
    """
    receipt = load_micro_kernel_receipt(receipt_source)
    card = load_micro_diagnostic_card(diagnostic_card) if diagnostic_card is not None else None
    spec = hw if hw is not None else (
        MicroHardwareSpec.ascend_950pr()
        if "950PR" in receipt.sku.upper()
        else MicroHardwareSpec.ascend_950dt()
    )

    rf_result: Optional[MicroRooflineResult] = None
    if isinstance(predicted, MicroRooflineResult):
        rf_result = predicted
        pred_us = rf_result.t_kernel_us
        floor_us = receipt.t_6pipe_floor_us if receipt.t_6pipe_floor_us > 0.0 else rf_result.t_kernel_us
    elif workload is not None:
        rf_result = evaluate_micro_roofline(workload, spec)
        pred_us = rf_result.t_kernel_us
        floor_us = receipt.t_6pipe_floor_us if receipt.t_6pipe_floor_us > 0.0 else rf_result.t_kernel_us
    elif predicted is not None:
        pred_us = _nonneg_float(predicted, "predicted")
        floor_us = receipt.t_6pipe_floor_us if receipt.t_6pipe_floor_us > 0.0 else pred_us
    else:
        floor_us = receipt.t_6pipe_floor_us
        pred_us = floor_us if floor_us > 0.0 else receipt.new_service_us

    # Clean-Arm gating checks (ULP, ABBA blocks, SRAM hard caps, asymmetric L2 cliff)
    sram_ok, sram_viol = validate_sram_footprint(
        l1_bytes=receipt.l1_bytes,
        l0a_bytes=receipt.l0a_bytes,
        l0b_bytes=receipt.l0b_bytes,
        l0c_bytes=receipt.l0c_bytes,
        ub_bytes=receipt.ub_bytes,
        dcache_kib=receipt.dcache_kib,
    )
    gate_violations: List[str] = list(sram_viol)
    if not receipt.ulp_pass:
        gate_violations.append(f"ULP_FAIL(max_ulp={receipt.max_ulp})")
    if receipt.abba_valid_blocks > 0 and receipt.abba_valid_blocks < min_abba_blocks:
        gate_violations.append(f"ABBA_BLOCKS_LOW({receipt.abba_valid_blocks}<{min_abba_blocks})")
    if require_positive_ci95 and receipt.abba_ci95_delta_us[0] <= 0.0:
        gate_violations.append(f"ABBA_CI95_NONPOSITIVE({receipt.abba_ci95_delta_us})")

    solo_delta_us = receipt.baseline_service_us - receipt.new_service_us
    # V0 incremental bandwidth context correction (eliminates double-counting GM savings)
    # gm_bytes_delta < 0 means eliminated GM traffic; under tighter BW_shared < BW_solo,
    # eliminating GM traffic yields additional shared-bus relief: -delta_bytes * (1/BW_shared - 1/BW_solo).
    ctx_adj_us = 0.0
    net_gm_delta_bytes = receipt.gm_read_bytes_delta + receipt.gm_write_bytes_delta
    if (
        bw_solo_gbps is not None
        and bw_shared_gbps is not None
        and bw_solo_gbps > 0.0
        and bw_shared_gbps > 0.0
        and net_gm_delta_bytes != 0
    ):
        f_shared = float(net_gm_delta_bytes) / (1000.0 * bw_shared_gbps)
        f_solo = float(net_gm_delta_bytes) / (1000.0 * bw_solo_gbps)
        # Positive ctx_adj_us means extra time added to new kernel; subtract it from speedup delta
        ctx_adj_us = f_shared - f_solo
    context_delta_us = solo_delta_us - ctx_adj_us
    step_delta_us = float(max(0, freq)) * max(0.0, min(1.0, float(s_cp))) * context_delta_us

    eff = (floor_us / receipt.new_service_us) if (floor_us > 0.0 and receipt.new_service_us > 0.0) else receipt.roofline_efficiency
    signed_res = receipt.new_service_us - pred_us
    l2_risk = receipt.l2_spill_risk or spec.l2_spill_risk(receipt.l2_working_set_mib, receipt.role)

    if tracker is not None:
        tracker.record(
            predicted=rf_result if rf_result is not None else pred_us,
            receipt=receipt,
            diagnostic_card=card,
            op_id=receipt.op_id,
            sku=receipt.sku,
            family=receipt.family,
        )

    return MicroReceiptDeltaEstimate(
        op_id=receipt.op_id,
        sku=receipt.sku,
        family=receipt.family,
        role=receipt.role,
        baseline_service_us=receipt.baseline_service_us,
        new_service_us=receipt.new_service_us,
        solo_delta_us=solo_delta_us,
        context_bw_adjustment_us=ctx_adj_us,
        context_delta_us=context_delta_us,
        step_delta_us=step_delta_us,
        predicted_us=pred_us,
        t_6pipe_floor_us=floor_us,
        roofline_efficiency=eff,
        signed_calibration_residual_us=signed_res,
        gm_read_bytes_delta=receipt.gm_read_bytes_delta,
        gm_write_bytes_delta=receipt.gm_write_bytes_delta,
        l2_spill_risk=l2_risk,
        sram_legality_ok=sram_ok,
        gate_admitted=(len(gate_violations) == 0),
        gate_violations=tuple(gate_violations),
        diagnostic_flags=card.diagnostic_flags if card is not None else (),
        receipt_sha256=receipt.sha256,
    )
