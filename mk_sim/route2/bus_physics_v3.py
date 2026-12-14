"""Grade M BusPhysicsV3: two-tier provenance, asymmetric L2 cliff, B_dup reconciliation, and N1 on-chip pipeline.

Pure-additive, 100% backward-compatible upgrade over `BusPhysicsV2` (`mk_sim/route2/bus_physics.py`)
calibrated with real Grade M Ascend 950DT silicon measurements from:
  1. `npu-116` 41-case hardware probe (`mk-hardware-profile/v1`, CANN 9.2.1):
     - DRAM Read: 32 AIC 4.041 TB/s, 64 AIV 4.012 TB/s, MIX 3.977 TB/s
     - DRAM Write: 3.770 TB/s; 50:50 RW Mixed: 3.025 TB/s
     - Cluster scaling: 164.84 GB/s/cluster (R^2 = 0.99999975)
     - L2 single-path ceiling: 5.281 TB/s (32 x 165 GB/s, replacing idealistic 13.52 TB/s spec)
     - Asymmetric L2 working-set cliff: AIV 112 MiB vs AIC 160 MiB
     - 7 on-chip paths: L1->L0A 12.92T, L1->L0B 12.94T, L1->UB 6.76T,
       L0C->UB 13.10T, L0C->GM 2.59T, UB->L1 13.51T, UB->GM 5.21T
     - Atomic: independent 1755.19 GB/s, hot 64B 45.51 ns
     - Cube 4096^3: BF16 424.92T, FP8 803.09T, MXFP4 1650.75T
  2. `npu-118` N1 continuous on-chip pipeline (`L0C->UB->Vector->UB->L1`, 1 MiB vector payload):
     - Arm A GM/L2 split: 1.5373 us/iter
     - Arm B On-Chip Single-Buffer: 0.9064 us/iter (1.694x, scissor 0.6301 us/MiB)
     - Arm B On-Chip Double-Buffer: 0.4528 us/iter (3.398x, scissor 1.0846 us/MiB)
     - Double vs Single: 2.004x, onchip_pipeline_efficiency = 0.5010 (1 - T_double/T_single)
     - Cross-core round-trip handshake_only: 297.3 ns/iter

Zero external dependencies; zero edits to frozen simulator modules or `BusPhysicsV2`.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from mk_sim.hardware_probe_profile import (
    HardwareProbeProfile,
    canonical_sha256,
    load_hardware_probe_profile,
    resolve_hardware_capabilities,
    to_route2_bus_params,
    to_track1_onchip_bounds,
)
from mk_sim.layout_rewrites.rules import ScissorBandwidthModel
from mk_sim.route2.bus_physics import BusPhysicsV2


# ---------------------------------------------------------------------------
# Reference Constants & Two-Tier Spec Defaults (Grade D)
# ---------------------------------------------------------------------------

LEGACY_SPEC_L2_CEILING_TBPS: float = 13.52
LEGACY_SPEC_L2_CEILING_GBPS: float = LEGACY_SPEC_L2_CEILING_TBPS * 1000.0
BYTES_PER_MIB: int = 1 << 20

# Grade D spec defaults for Ascend 950DT (pre-probe analytical priors).
# Note: `l2_single_path_tbps = 13.52` reflects the pre-116 idealistic L2 ceiling
# so two-tier override with the real 116 profile explicitly records the 13.52 -> 5.28 TB/s
# correction without double-penalizing `B_dup`.
DEFAULT_V3_SPEC_DEFAULTS: Dict[str, Any] = {
    "sku": "Ascend950DT_9581",
    "arch": "dav-3510",
    "aic_count": 32,
    "aiv_count": 64,
    "l2_mib": 128,
    # DRAM physics (aligned to BusPhysicsV2 baseline)
    "dram_read_peak_tbps": 3.88,
    "dram_aic_read_tbps": 3.88,
    "dram_aiv_read_tbps": 3.88,
    "dram_mix_read_tbps": 3.88,
    "dram_write_peak_tbps": 3.65,
    "dram_rw_mixed_tbps": 3.13,
    "per_cluster_read_gbps": 165.0,
    "per_port_write_gbps": 211.0,
    "write_port_intercept_gbps": 340.0,
    "write_port_slope_gbps": 63.0,
    # L2 physics (pre-116 symmetric nominal spec defaults)
    "l2_single_path_tbps": LEGACY_SPEC_L2_CEILING_TBPS,
    "l2_aic_plateau_tbps": LEGACY_SPEC_L2_CEILING_TBPS,
    "l2_aiv_plateau_tbps": LEGACY_SPEC_L2_CEILING_TBPS,
    "l2_aiv_cliff_mib": 128,
    "l2_aic_cliff_mib": 128,
    # On-chip 7 paths (Grade D analytical priors)
    "onchip:L1->L0A:tbps": 13.52,
    "onchip:L1->L0B:tbps": 13.52,
    "onchip:L1->UB:tbps": 6.76,
    "onchip:L0C->UB:tbps": 13.52,
    "onchip:L0C->GM:tbps": 2.60,
    "onchip:UB->L1:tbps": 13.52,
    "onchip:UB->GM:tbps": 5.28,
    # Atomic & Cube priors
    "atomic_independent_gbps": 1750.0,
    "hot_64b_atomic_ns": 45.0,
    "cube:bf16:tflops": 425.0,
    "cube:fp8:tflops": 803.0,
    "cube:mxfp4:tflops": 1650.0,
    # N1 on-chip pipeline priors (Grade D — overridden by Grade M 118 N1)
    "onchip_pipeline_efficiency": 0.50,
    "cross_core_handshake_ns": 300.0,
    "onchip_stage_overhead_us": 0.45,
    "gm_l2_stage_overhead_us": 0.84,
}

# Grade D speculative defaults for unseen SKU Ascend 950PR_9579 (1.6 TB/s HBM, dav-3510 on-chip)
ASCEND950PR_V3_SPEC_DEFAULTS: Dict[str, Any] = {
    "sku": "Ascend950PR_9579",
    "arch": "dav-3510",
    "aic_count": 32,
    "aiv_count": 64,
    "l2_mib": 128,
    "dram_read_peak_tbps": 1.60,
    "dram_aic_read_tbps": 1.60,
    "dram_aiv_read_tbps": 1.60,
    "dram_mix_read_tbps": 1.56,
    "dram_write_peak_tbps": 1.48,
    "dram_rw_mixed_tbps": 1.20,
    "per_cluster_read_gbps": 66.0,
    "per_port_write_gbps": 86.0,
    "write_port_intercept_gbps": 140.0,
    "write_port_slope_gbps": 26.0,
    "l2_single_path_tbps": 5.28,
    "l2_aic_plateau_tbps": 5.28,
    "l2_aiv_plateau_tbps": 5.28,
    "l2_aiv_cliff_mib": 112,
    "l2_aic_cliff_mib": 160,
    "onchip:L1->L0A:tbps": 12.92,
    "onchip:L1->L0B:tbps": 12.94,
    "onchip:L1->UB:tbps": 6.76,
    "onchip:L0C->UB:tbps": 13.10,
    "onchip:L0C->GM:tbps": 2.59,
    "onchip:UB->L1:tbps": 13.51,
    "onchip:UB->GM:tbps": 5.21,
    "atomic_independent_gbps": 1755.0,
    "hot_64b_atomic_ns": 45.51,
    "cube:bf16:tflops": 425.0,
    "cube:fp8:tflops": 803.0,
    "cube:mxfp4:tflops": 1650.0,
    "onchip_pipeline_efficiency": 0.50,
    "cross_core_handshake_ns": 300.0,
    "onchip_stage_overhead_us": 0.45,
    "gm_l2_stage_overhead_us": 0.84,
}


# ---------------------------------------------------------------------------
# Validation Helpers & N1 Calibration Loader
# ---------------------------------------------------------------------------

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


def _norm_core_type(core_type: str) -> str:
    ct = core_type.strip().lower()
    if ct not in ("aic", "aiv", "mix"):
        raise ValueError(f"core_type must be 'aic', 'aiv', or 'mix', got {core_type!r}")
    return ct


@dataclass(frozen=True)
class N1PipelineCalibration:
    """Validated Grade M calibration from N1 continuous on-chip pipeline (`paired.json`)."""

    gm_l2_us: float
    onchip_single_us: float
    onchip_double_us: float
    handshake_ns: float
    onchip_pipeline_efficiency: float
    payload_bytes: int
    rounds_count: int
    digest: str
    source_path: Optional[str] = None
    source_tag: str = "n1_onchip_pipeline:grade_m"

    def __post_init__(self) -> None:
        _pos_float(self.gm_l2_us, "gm_l2_us")
        _pos_float(self.onchip_single_us, "onchip_single_us")
        _pos_float(self.onchip_double_us, "onchip_double_us")
        _nonneg_float(self.handshake_ns, "handshake_ns")
        if not (0.0 <= self.onchip_pipeline_efficiency < 1.0):
            raise ValueError(
                f"onchip_pipeline_efficiency must be in [0, 1), got {self.onchip_pipeline_efficiency!r}"
            )
        if isinstance(self.payload_bytes, bool) or not isinstance(self.payload_bytes, int) or self.payload_bytes <= 0:
            raise ValueError(f"payload_bytes must be a positive int, got {self.payload_bytes!r}")

    @property
    def handshake_us(self) -> float:
        return self.handshake_ns / 1000.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "gm_l2_us": self.gm_l2_us,
            "onchip_single_us": self.onchip_single_us,
            "onchip_double_us": self.onchip_double_us,
            "handshake_ns": self.handshake_ns,
            "onchip_pipeline_efficiency": self.onchip_pipeline_efficiency,
            "payload_bytes": self.payload_bytes,
            "rounds_count": self.rounds_count,
            "digest": self.digest,
            "source_path": self.source_path,
            "source_tag": self.source_tag,
        }


def validate_n1_calibration(
    data: Mapping[str, Any],
    *,
    source_path: Optional[str] = None,
) -> N1PipelineCalibration:
    """Validate an N1 `paired.json` dict (or pre-extracted flat dict) into `N1PipelineCalibration`."""
    if not isinstance(data, Mapping):
        raise ValueError("N1 calibration payload must be a mapping")

    if isinstance(data.get("median"), Mapping):
        med = data["median"]
        gm_l2_us = _pos_float(med.get("A"), "median.A")
        onchip_single_us = _pos_float(med.get("single"), "median.single")
        onchip_double_us = _pos_float(med.get("double"), "median.double")
        handshake_us = _nonneg_float(med.get("handshake"), "median.handshake")
        handshake_ns = handshake_us * 1000.0
        eta = med.get("onchip_pipeline_efficiency")
        if eta is None:
            eta = 1.0 - (onchip_double_us / onchip_single_us)
        eta_val = _nonneg_float(eta, "median.onchip_pipeline_efficiency")
        payload_mib = _pos_float(data.get("vector_payload_MiB", 1.0), "vector_payload_MiB")
        payload_bytes = int(round(payload_mib * BYTES_PER_MIB))
        rounds = data.get("rounds")
        rounds_count = len(rounds) if isinstance(rounds, list) else 1
    else:
        gm_l2_us = _pos_float(data.get("gm_l2_us"), "gm_l2_us")
        onchip_single_us = _pos_float(data.get("onchip_single_us"), "onchip_single_us")
        onchip_double_us = _pos_float(data.get("onchip_double_us"), "onchip_double_us")
        if "handshake_ns" in data:
            handshake_ns = _nonneg_float(data["handshake_ns"], "handshake_ns")
        else:
            handshake_ns = _nonneg_float(data.get("handshake_us", 0.0), "handshake_us") * 1000.0
        eta_val = _nonneg_float(
            data.get("onchip_pipeline_efficiency", 1.0 - (onchip_double_us / onchip_single_us)),
            "onchip_pipeline_efficiency",
        )
        payload_bytes = int(data.get("payload_bytes", BYTES_PER_MIB))
        rounds_count = int(data.get("rounds_count", 1))

    digest = canonical_sha256(dict(data))
    tag = f"n1_onchip_pipeline:{digest[:12]}"
    return N1PipelineCalibration(
        gm_l2_us=gm_l2_us,
        onchip_single_us=onchip_single_us,
        onchip_double_us=onchip_double_us,
        handshake_ns=handshake_ns,
        onchip_pipeline_efficiency=eta_val,
        payload_bytes=payload_bytes,
        rounds_count=rounds_count,
        digest=digest,
        source_path=source_path,
        source_tag=tag,
    )


def load_n1_calibration(path: Path | str) -> N1PipelineCalibration:
    """Load and validate an N1 `paired.json` file from disk."""
    p = Path(path)
    try:
        raw = json.loads(p.read_bytes().decode("utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {p}: {exc}") from exc
    return validate_n1_calibration(raw, source_path=str(p))


# ---------------------------------------------------------------------------
# Structured Output Dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BDupReconciliation:
    """Explicit decomposition of physical ceiling vs runtime duplex contention (`B_dup`).

    Guarantees that replacing the pre-116 idealistic 13.52 TB/s L2 ceiling with the real
    5.28 TB/s single-path L2 ceiling never double-penalizes `B_dup`.
    """

    working_set_mib: Optional[float]
    core_type: str
    physical_read_ceiling_gbps: float
    physical_write_ceiling_gbps: float
    bus_efficiency: float
    reconciled_b_dup_gbps: float
    dram_b_dup_gbps: float
    l2_b_dup_gbps: float
    legacy_spec_l2_gbps: float
    measured_l2_single_path_gbps: float
    l2_ceiling_compression_factor: float
    naive_double_penalized_b_dup_gbps: float
    v3_over_v2_dram_read_ratio: float
    v3_over_v2_dram_write_ratio: float
    v3_over_v2_dram_duplex_ratio: float
    double_penalization_avoided: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "working_set_mib": self.working_set_mib,
            "core_type": self.core_type,
            "physical_read_ceiling_gbps": round(self.physical_read_ceiling_gbps, 4),
            "physical_write_ceiling_gbps": round(self.physical_write_ceiling_gbps, 4),
            "bus_efficiency": round(self.bus_efficiency, 6),
            "reconciled_b_dup_gbps": round(self.reconciled_b_dup_gbps, 4),
            "dram_b_dup_gbps": round(self.dram_b_dup_gbps, 4),
            "l2_b_dup_gbps": round(self.l2_b_dup_gbps, 4),
            "legacy_spec_l2_gbps": round(self.legacy_spec_l2_gbps, 4),
            "measured_l2_single_path_gbps": round(self.measured_l2_single_path_gbps, 4),
            "l2_ceiling_compression_factor": round(self.l2_ceiling_compression_factor, 4),
            "naive_double_penalized_b_dup_gbps": round(self.naive_double_penalized_b_dup_gbps, 4),
            "v3_over_v2_dram_read_ratio": round(self.v3_over_v2_dram_read_ratio, 6),
            "v3_over_v2_dram_write_ratio": round(self.v3_over_v2_dram_write_ratio, 6),
            "v3_over_v2_dram_duplex_ratio": round(self.v3_over_v2_dram_duplex_ratio, 6),
            "double_penalization_avoided": self.double_penalization_avoided,
        }


@dataclass(frozen=True)
class OnChipChainBreakdown:
    """Detailed latency breakdown of the continuous `L0C->UB->Vector->UB->L1` on-chip chain."""

    payload_bytes: int
    double_buffered: bool
    include_handshake: bool
    l0c_to_ub_us: float
    ub_to_l1_us: float
    transfer_serialized_us: float
    transfer_bottleneck_us: float
    stage_overhead_us: float
    handshake_us: float
    single_buffered_us: float
    total_us: float
    pipeline_efficiency: float
    handshake_floor_applied: bool
    transfer_floor_applied: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "payload_bytes": self.payload_bytes,
            "double_buffered": self.double_buffered,
            "include_handshake": self.include_handshake,
            "l0c_to_ub_us": round(self.l0c_to_ub_us, 6),
            "ub_to_l1_us": round(self.ub_to_l1_us, 6),
            "transfer_serialized_us": round(self.transfer_serialized_us, 6),
            "transfer_bottleneck_us": round(self.transfer_bottleneck_us, 6),
            "stage_overhead_us": round(self.stage_overhead_us, 6),
            "handshake_us": round(self.handshake_us, 6),
            "single_buffered_us": round(self.single_buffered_us, 6),
            "total_us": round(self.total_us, 6),
            "pipeline_efficiency": round(self.pipeline_efficiency, 6),
            "handshake_floor_applied": self.handshake_floor_applied,
            "transfer_floor_applied": self.transfer_floor_applied,
        }


@dataclass(frozen=True)
class ScissorComparison:
    """GM/L2 split vs On-Chip continuous pipeline scissor comparison."""

    payload_bytes: int
    working_set_mib: float
    core_type: str
    double_buffered: bool
    gm_l2_us: float
    onchip_us: float
    onchip_single_us: float
    onchip_double_us: float
    scissor_gain_us: float
    scissor_gain_us_per_mib: float
    speedup: float
    single_speedup: float
    double_speedup: float
    double_vs_single_speedup: float
    effective_pipeline_efficiency: float
    gm_transfer_us: float
    onchip_transfer_us: float
    effective_read_bw_tbps: float
    effective_write_bw_tbps: float
    l2_hit_fraction: float

    def __float__(self) -> float:
        return float(self.scissor_gain_us)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "payload_bytes": self.payload_bytes,
            "working_set_mib": self.working_set_mib,
            "core_type": self.core_type,
            "double_buffered": self.double_buffered,
            "gm_l2_us": round(self.gm_l2_us, 6),
            "onchip_us": round(self.onchip_us, 6),
            "onchip_single_us": round(self.onchip_single_us, 6),
            "onchip_double_us": round(self.onchip_double_us, 6),
            "scissor_gain_us": round(self.scissor_gain_us, 6),
            "scissor_gain_us_per_mib": round(self.scissor_gain_us_per_mib, 6),
            "speedup": round(self.speedup, 6),
            "single_speedup": round(self.single_speedup, 6),
            "double_speedup": round(self.double_speedup, 6),
            "double_vs_single_speedup": round(self.double_vs_single_speedup, 6),
            "effective_pipeline_efficiency": round(self.effective_pipeline_efficiency, 6),
            "gm_transfer_us": round(self.gm_transfer_us, 6),
            "onchip_transfer_us": round(self.onchip_transfer_us, 6),
            "effective_read_bw_tbps": round(self.effective_read_bw_tbps, 6),
            "effective_write_bw_tbps": round(self.effective_write_bw_tbps, 6),
            "l2_hit_fraction": round(self.l2_hit_fraction, 6),
        }


# ---------------------------------------------------------------------------
# BusPhysicsV3Config (Resolved Two-Tier Parameters + Provenance)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BusPhysicsV3Config:
    """Immutable resolved physical parameters and per-field provenance for `BusPhysicsV3`."""

    sku: str
    arch: str
    aic_count: int
    aiv_count: int
    l2_nominal_mib: float

    # DRAM ceilings (decimal GB/s)
    dram_read_peak_gbps: float
    dram_aic_read_gbps: float
    dram_aiv_read_gbps: float
    dram_mix_read_gbps: float
    dram_write_gbps: float
    dram_rw_mixed_gbps: float
    per_cluster_read_gbps: float
    per_port_write_gbps: float
    write_port_intercept_gbps: float
    write_port_slope_gbps: float

    # L2 ceilings & asymmetric working-set cliffs
    l2_single_path_gbps: float
    l2_aic_plateau_gbps: float
    l2_aiv_plateau_gbps: float
    l2_aiv_cliff_mib: float
    l2_aic_cliff_mib: float
    l2_sweep_curve: Tuple[Tuple[float, float, float], ...]  # (mib, aic_gbps, aiv_gbps)

    # On-chip 7 paths (decimal TB/s)
    l1_to_l0a_tbps: float
    l1_to_l0b_tbps: float
    l1_to_ub_tbps: float
    l0c_to_ub_tbps: float
    l0c_to_gm_tbps: float
    ub_to_l1_tbps: float
    ub_to_gm_tbps: float

    # Atomic & Cube
    atomic_independent_gbps: float
    hot_64b_atomic_ns: float
    cube_bf16_tflops: float
    cube_fp8_tflops: float
    cube_mxfp4_tflops: float

    # N1 Continuous On-Chip Pipeline parameters
    onchip_pipeline_efficiency: float
    cross_core_handshake_ns: float
    onchip_stage_overhead_us: float
    gm_l2_stage_overhead_us: float

    # Provenance metadata
    mode: str  # "measured_override" | "spec_default_only"
    measured_profile_digest: Optional[str]
    n1_calibration_digest: Optional[str]
    field_provenance: Mapping[str, Dict[str, Any]]

    def __post_init__(self) -> None:
        if self.aic_count <= 0 or self.aiv_count <= 0:
            raise ValueError("aic_count and aiv_count must be positive")
        for attr in (
            "l2_nominal_mib",
            "dram_read_peak_gbps",
            "dram_aic_read_gbps",
            "dram_aiv_read_gbps",
            "dram_mix_read_gbps",
            "dram_write_gbps",
            "dram_rw_mixed_gbps",
            "per_cluster_read_gbps",
            "per_port_write_gbps",
            "l2_single_path_gbps",
            "l2_aic_plateau_gbps",
            "l2_aiv_plateau_gbps",
            "l2_aiv_cliff_mib",
            "l2_aic_cliff_mib",
            "l1_to_l0a_tbps",
            "l1_to_l0b_tbps",
            "l1_to_ub_tbps",
            "l0c_to_ub_tbps",
            "l0c_to_gm_tbps",
            "ub_to_l1_tbps",
            "ub_to_gm_tbps",
            "atomic_independent_gbps",
            "hot_64b_atomic_ns",
            "cube_bf16_tflops",
            "cube_fp8_tflops",
            "cube_mxfp4_tflops",
        ):
            _pos_float(getattr(self, attr), attr)
        _nonneg_float(self.cross_core_handshake_ns, "cross_core_handshake_ns")
        _nonneg_float(self.onchip_stage_overhead_us, "onchip_stage_overhead_us")
        _nonneg_float(self.gm_l2_stage_overhead_us, "gm_l2_stage_overhead_us")
        if not (0.0 <= self.onchip_pipeline_efficiency < 1.0):
            raise ValueError(
                f"onchip_pipeline_efficiency must be in [0, 1), got {self.onchip_pipeline_efficiency!r}"
            )


# ---------------------------------------------------------------------------
# BusPhysicsV3 Engine
# ---------------------------------------------------------------------------

class BusPhysicsV3:
    """Grade M calibrated bus, asymmetric L2 cliff, atomic, and N1 on-chip pipeline physics engine.

    Backward-compatible superset of `BusPhysicsV2` (`read_rate`, `write_rate`, `duration`, `score`)
    with explicit separation of physical ceilings vs runtime contention (`reconcile_b_dup`)
    and calibrated N1 continuous on-chip pipeline estimation (`estimate_onchip_chain_us`,
    `estimate_gm_vs_onchip_scissor_us`).
    """

    def __init__(self, config: Optional[BusPhysicsV3Config] = None) -> None:
        if config is None:
            built = self.from_hardware_profile(DEFAULT_V3_SPEC_DEFAULTS)
            self.config = built.config
        else:
            self.config = config

    @classmethod
    def from_hardware_profile(
        cls,
        spec_defaults: Optional[Mapping[str, Any]] = None,
        measured_profile: Optional[HardwareProbeProfile] = None,
        n1_calibration: Optional[N1PipelineCalibration | Mapping[str, Any] | Path | str] = None,
        *,
        default_grade: str = "D",
        default_source: str = "spec_or_knowledge_default",
    ) -> "BusPhysicsV3":
        """Build `BusPhysicsV3` with two-tier provenance (`spec_default` + Grade M `measured_override`).

        Parameters
        ----------
        spec_defaults:
            Grade D/S specification defaults for the target SKU (e.g., `DEFAULT_V3_SPEC_DEFAULTS`
            or `ASCEND950PR_V3_SPEC_DEFAULTS`). Missing optional keys fall back to
            `DEFAULT_V3_SPEC_DEFAULTS`.
        measured_profile:
            Optional validated Grade M `HardwareProbeProfile` (`npu-116` 41-case probe).
            Overrides every measured field with `source_tier="measured_override"` and `grade="M"`.
        n1_calibration:
            Optional Grade M N1 pipeline calibration (`N1PipelineCalibration`, raw `paired.json`
            mapping, or path to `paired.json`). Overrides `onchip_pipeline_efficiency`,
            `cross_core_handshake_ns`, and N1 stage overheads with Grade `M` provenance.
        """
        merged_defaults: Dict[str, Any] = dict(DEFAULT_V3_SPEC_DEFAULTS)
        if spec_defaults is not None:
            merged_defaults.update(spec_defaults)
            # Keep per-core read / L2 plateau defaults coherent when caller overrides top-level scalars
            if "dram_read_peak_tbps" in spec_defaults:
                merged_defaults.setdefault("dram_aic_read_tbps", spec_defaults["dram_read_peak_tbps"])
                if "dram_aic_read_tbps" not in spec_defaults:
                    merged_defaults["dram_aic_read_tbps"] = spec_defaults["dram_read_peak_tbps"]
                if "dram_aiv_read_tbps" not in spec_defaults:
                    merged_defaults["dram_aiv_read_tbps"] = spec_defaults["dram_read_peak_tbps"]
            if "l2_single_path_tbps" in spec_defaults:
                if "l2_aic_plateau_tbps" not in spec_defaults:
                    merged_defaults["l2_aic_plateau_tbps"] = spec_defaults["l2_single_path_tbps"]
                if "l2_aiv_plateau_tbps" not in spec_defaults:
                    merged_defaults["l2_aiv_plateau_tbps"] = spec_defaults["l2_single_path_tbps"]

        resolved_bundle = resolve_hardware_capabilities(
            merged_defaults,
            measured_profile=measured_profile,
            default_grade=default_grade,
            default_source=default_source,
        )
        params: Dict[str, Dict[str, Any]] = {
            k: dict(v) for k, v in resolved_bundle["parameters"].items()
        }

        def _val(key: str) -> Any:
            return params[key]["value"]

        def _set_override(key: str, value: Any, source: str, grade: str = "M") -> None:
            default_val = merged_defaults.get(key)
            pct_diff = None
            if (
                isinstance(default_val, (int, float))
                and not isinstance(default_val, bool)
                and isinstance(value, (int, float))
                and not isinstance(value, bool)
                and default_val != 0
            ):
                pct_diff = round((float(value) - float(default_val)) / float(default_val) * 100.0, 4)
            params[key] = {
                "value": value,
                "source_tier": "measured_override",
                "grade": grade,
                "source": source,
                "default_value": default_val,
                "delta_vs_default_pct": pct_diff,
            }

        sweep_curve: Tuple[Tuple[float, float, float], ...] = ()
        sku = str(merged_defaults.get("sku", "Ascend950DT_9581"))
        arch = str(merged_defaults.get("arch", "dav-3510"))
        aic_count = int(merged_defaults.get("aic_count", 32))
        aiv_count = int(merged_defaults.get("aiv_count", 64))
        l2_nominal_mib = float(merged_defaults.get("l2_mib", 128))

        if measured_profile is not None:
            r2 = to_route2_bus_params(measured_profile)
            t1 = to_track1_onchip_bounds(measured_profile)
            hw = measured_profile.hardware
            src_prefix = f"{measured_profile.schema_version}:{hw['device']}:{measured_profile.digest[:12]}"

            sku = str(hw.get("device", sku))
            arch = str(hw.get("arch", arch))
            aic_count = int(hw.get("aic_count", aic_count))
            aiv_count = int(hw.get("aiv_count", aiv_count))
            l2_nominal_mib = float(hw.get("l2_mib", l2_nominal_mib))

            _set_override("dram_aic_read_tbps", float(r2["aic_read_peak_tbps"]), f"{src_prefix}:B1 AIC read")
            _set_override("dram_aiv_read_tbps", float(r2["aiv_read_peak_tbps"]), f"{src_prefix}:B1 AIV read")
            _set_override("l2_aic_plateau_tbps", float(t1["l2"]["aic_plateau_tbps"]), f"{src_prefix}:B2 AIC plateau")
            _set_override("l2_aiv_plateau_tbps", float(t1["l2"]["aiv_plateau_tbps"]), f"{src_prefix}:B2 AIV plateau")

            sweep_curve = tuple(
                (float(pt["mib"]), float(pt["aic_tbps"]) * 1000.0, float(pt["aiv_tbps"]) * 1000.0)
                for pt in t1["l2"]["sweep_curve"]
            )

        # Resolve N1 calibration if provided
        n1_obj: Optional[N1PipelineCalibration] = None
        if n1_calibration is not None:
            if isinstance(n1_calibration, N1PipelineCalibration):
                n1_obj = n1_calibration
            elif isinstance(n1_calibration, (Path, str)):
                n1_obj = load_n1_calibration(n1_calibration)
            elif isinstance(n1_calibration, Mapping):
                n1_obj = validate_n1_calibration(n1_calibration)
            else:
                raise TypeError(
                    "n1_calibration must be N1PipelineCalibration, Mapping, Path, str, or None"
                )

            l0c_ub_tbps = float(_val("onchip:L0C->UB:tbps"))
            ub_l1_tbps = float(_val("onchip:UB->L1:tbps"))
            l0c_gm_tbps = float(_val("onchip:L0C->GM:tbps"))
            ub_gm_tbps = float(_val("onchip:UB->GM:tbps"))
            l2_aic_tbps = float(_val("l2_aic_plateau_tbps"))
            l2_aiv_tbps = float(_val("l2_aiv_plateau_tbps"))

            # Compute N1 anchor pure-bandwidth components at N1's 1 MiB L2-resident operating point
            p0 = float(n1_obj.payload_bytes)
            ref_onchip_xfer_us = (p0 / (l0c_ub_tbps * 1e6)) + (p0 / (ub_l1_tbps * 1e6))
            onchip_stage_overhead_us = max(
                0.0,
                n1_obj.onchip_single_us - ref_onchip_xfer_us - n1_obj.handshake_us,
            )
            # N1 Arm A stages: 0.5 MiB L0C->GM, 1.0 MiB GM->UB, 1.0 MiB UB->GM, 0.5 MiB GM->L1
            ref_gm_xfer_us = (
                (0.5 * p0) / (l0c_gm_tbps * 1e6)
                + (1.0 * p0) / (l2_aiv_tbps * 1e6)
                + (1.0 * p0) / (ub_gm_tbps * 1e6)
                + (0.5 * p0) / (l2_aic_tbps * 1e6)
            )
            gm_l2_stage_overhead_us = max(0.0, n1_obj.gm_l2_us - ref_gm_xfer_us)

            _set_override(
                "onchip_pipeline_efficiency",
                n1_obj.onchip_pipeline_efficiency,
                f"{n1_obj.source_tag}:onchip_pipeline_efficiency",
            )
            _set_override(
                "cross_core_handshake_ns",
                n1_obj.handshake_ns,
                f"{n1_obj.source_tag}:handshake_only",
            )
            _set_override(
                "onchip_stage_overhead_us",
                onchip_stage_overhead_us,
                f"{n1_obj.source_tag}:single_stage_overhead",
            )
            _set_override(
                "gm_l2_stage_overhead_us",
                gm_l2_stage_overhead_us,
                f"{n1_obj.source_tag}:gm_l2_stage_overhead",
            )

        has_any_override = (measured_profile is not None) or (n1_obj is not None)
        cfg = BusPhysicsV3Config(
            sku=sku,
            arch=arch,
            aic_count=aic_count,
            aiv_count=aiv_count,
            l2_nominal_mib=l2_nominal_mib,
            dram_read_peak_gbps=float(_val("dram_read_peak_tbps")) * 1000.0,
            dram_aic_read_gbps=float(_val("dram_aic_read_tbps")) * 1000.0,
            dram_aiv_read_gbps=float(_val("dram_aiv_read_tbps")) * 1000.0,
            dram_mix_read_gbps=float(_val("dram_mix_read_tbps")) * 1000.0,
            dram_write_gbps=float(_val("dram_write_peak_tbps")) * 1000.0,
            dram_rw_mixed_gbps=float(_val("dram_rw_mixed_tbps")) * 1000.0,
            per_cluster_read_gbps=float(_val("per_cluster_read_gbps")),
            per_port_write_gbps=float(_val("per_port_write_gbps")),
            write_port_intercept_gbps=float(_val("write_port_intercept_gbps")),
            write_port_slope_gbps=float(_val("write_port_slope_gbps")),
            l2_single_path_gbps=float(_val("l2_single_path_tbps")) * 1000.0,
            l2_aic_plateau_gbps=float(_val("l2_aic_plateau_tbps")) * 1000.0,
            l2_aiv_plateau_gbps=float(_val("l2_aiv_plateau_tbps")) * 1000.0,
            l2_aiv_cliff_mib=float(_val("l2_aiv_cliff_mib")),
            l2_aic_cliff_mib=float(_val("l2_aic_cliff_mib")),
            l2_sweep_curve=sweep_curve,
            l1_to_l0a_tbps=float(_val("onchip:L1->L0A:tbps")),
            l1_to_l0b_tbps=float(_val("onchip:L1->L0B:tbps")),
            l1_to_ub_tbps=float(_val("onchip:L1->UB:tbps")),
            l0c_to_ub_tbps=float(_val("onchip:L0C->UB:tbps")),
            l0c_to_gm_tbps=float(_val("onchip:L0C->GM:tbps")),
            ub_to_l1_tbps=float(_val("onchip:UB->L1:tbps")),
            ub_to_gm_tbps=float(_val("onchip:UB->GM:tbps")),
            atomic_independent_gbps=float(_val("atomic_independent_gbps")),
            hot_64b_atomic_ns=float(_val("hot_64b_atomic_ns")),
            cube_bf16_tflops=float(_val("cube:bf16:tflops")),
            cube_fp8_tflops=float(_val("cube:fp8:tflops")),
            cube_mxfp4_tflops=float(_val("cube:mxfp4:tflops")),
            onchip_pipeline_efficiency=float(_val("onchip_pipeline_efficiency")),
            cross_core_handshake_ns=float(_val("cross_core_handshake_ns")),
            onchip_stage_overhead_us=float(_val("onchip_stage_overhead_us")),
            gm_l2_stage_overhead_us=float(_val("gm_l2_stage_overhead_us")),
            mode="measured_override" if has_any_override else "spec_default_only",
            measured_profile_digest=measured_profile.digest if measured_profile is not None else None,
            n1_calibration_digest=n1_obj.digest if n1_obj is not None else None,
            field_provenance=params,
        )
        return cls(cfg)

    @classmethod
    def from_files(
        cls,
        spec_defaults: Optional[Mapping[str, Any]] = None,
        *,
        profile_path: Optional[Path | str] = None,
        n1_path: Optional[Path | str] = None,
        default_grade: str = "D",
        default_source: str = "spec_or_knowledge_default",
    ) -> "BusPhysicsV3":
        """Convenience constructor loading Grade M hardware profile and/or N1 `paired.json` from disk."""
        profile = load_hardware_probe_profile(profile_path) if profile_path is not None else None
        n1 = load_n1_calibration(n1_path) if n1_path is not None else None
        return cls.from_hardware_profile(
            spec_defaults=spec_defaults,
            measured_profile=profile,
            n1_calibration=n1,
            default_grade=default_grade,
            default_source=default_source,
        )

    # -----------------------------------------------------------------------
    # Provenance Inspection
    # -----------------------------------------------------------------------

    def provenance(self, field_name: str) -> Dict[str, Any]:
        """Return two-tier provenance record (`source_tier`, `grade`, `value`, `source`) for a field."""
        if field_name not in self.config.field_provenance:
            raise KeyError(f"unknown provenance field {field_name!r}")
        return dict(self.config.field_provenance[field_name])

    def provenance_summary(self) -> Dict[str, Any]:
        """Summarize how many fields are Grade M `measured_override` vs `spec_default`."""
        overrides = sorted(
            k for k, v in self.config.field_provenance.items() if v.get("source_tier") == "measured_override"
        )
        defaults = sorted(
            k for k, v in self.config.field_provenance.items() if v.get("source_tier") != "measured_override"
        )
        return {
            "sku": self.config.sku,
            "mode": self.config.mode,
            "measured_profile_digest": self.config.measured_profile_digest,
            "n1_calibration_digest": self.config.n1_calibration_digest,
            "override_count": len(overrides),
            "default_count": len(defaults),
            "override_fields": overrides,
            "default_fields": defaults,
        }

    # -----------------------------------------------------------------------
    # Asymmetric L2 Working-Set Cliff Model (AIV 112 MiB vs AIC 160 MiB)
    # -----------------------------------------------------------------------

    def _dram_read_ceiling_gbps(self, core_type: str) -> float:
        ct = _norm_core_type(core_type)
        if ct == "aic":
            return self.config.dram_aic_read_gbps
        if ct == "aiv":
            return self.config.dram_aiv_read_gbps
        return self.config.dram_mix_read_gbps

    def _l2_plateau_gbps(self, core_type: str) -> float:
        ct = _norm_core_type(core_type)
        if ct == "aic":
            return self.config.l2_aic_plateau_gbps
        if ct == "aiv":
            return self.config.l2_aiv_plateau_gbps
        return self.config.l2_single_path_gbps

    def _effective_single_side_l2_read_gbps(self, working_set_mib: float, side: str) -> float:
        """Evaluate effective L2->DRAM read ceiling (GB/s) for a single side (`aic` or `aiv`)."""
        ws = _nonneg_float(working_set_mib, "working_set_mib")
        plateau = self._l2_plateau_gbps(side)
        dram = self._dram_read_ceiling_gbps(side)
        if plateau <= dram:
            return dram

        # 1. Exact piecewise-linear interpolation on Grade M measured sweep curve when available
        curve = self.config.l2_sweep_curve
        if curve:
            idx = 1 if side == "aic" else 2
            if ws <= curve[0][0]:
                return plateau
            if ws >= curve[-1][0]:
                return dram
            for (m0, aic0, aiv0), (m1, aic1, aiv1) in zip(curve, curve[1:]):
                if m0 <= ws <= m1:
                    v0 = aic0 if idx == 1 else aiv0
                    v1 = aic1 if idx == 1 else aiv1
                    frac = (ws - m0) / (m1 - m0)
                    bw = v0 + frac * (v1 - v0)
                    # Clamp gracefully within [min(dram, v0, v1), max(plateau, v0, v1)]
                    return max(dram, min(plateau, bw))
            return dram

        # 2. Analytical asymmetric cliff fallback (Grade D / unseen SKU such as Ascend 950PR)
        cliff = self.config.l2_aic_cliff_mib if side == "aic" else self.config.l2_aiv_cliff_mib
        onset = 0.85 * cliff
        full_spill = max(2.0 * self.config.l2_nominal_mib, 1.6 * cliff)
        if ws <= onset:
            return plateau
        if ws >= full_spill:
            return dram
        frac = (ws - onset) / (full_spill - onset)
        return plateau - frac * (plateau - dram)

    def effective_l2_read_gbps(self, working_set_mib: float, core_type: str = "mix") -> float:
        """Return effective GM/L2 read bandwidth ceiling (GB/s) at `working_set_mib` for `core_type`.

        Models the Grade M asymmetric L2 working-set cliff (`AIV 112 MiB` vs `AIC 160 MiB`)
        transitioning from single-path L2 ceiling (`5.28 TB/s`) to DRAM (`3.977–4.041 TB/s`).
        """
        ct = _norm_core_type(core_type)
        ws = _nonneg_float(working_set_mib, "working_set_mib")
        if ct in ("aic", "aiv"):
            return self._effective_single_side_l2_read_gbps(ws, ct)
        # MIX concurrent AIC+AIV: blend hit fractions and map onto [dram_mix_read, l2_single_path]
        h_mix = self.l2_hit_fraction(ws, "mix")
        dram_mix = self.config.dram_mix_read_gbps
        l2_peak = self.config.l2_single_path_gbps
        if l2_peak <= dram_mix:
            return dram_mix
        return dram_mix + h_mix * (l2_peak - dram_mix)

    def l2_hit_fraction(self, working_set_mib: float, core_type: str = "mix") -> float:
        """Return effective L2 residency fraction in `[0.0, 1.0]` at `working_set_mib`."""
        ct = _norm_core_type(core_type)
        ws = _nonneg_float(working_set_mib, "working_set_mib")
        if ct == "mix":
            h_aic = self.l2_hit_fraction(ws, "aic")
            h_aiv = self.l2_hit_fraction(ws, "aiv")
            return 0.5 * (h_aic + h_aiv)
        plateau = self._l2_plateau_gbps(ct)
        dram = self._dram_read_ceiling_gbps(ct)
        if plateau <= dram:
            return 0.0
        eff = self._effective_single_side_l2_read_gbps(ws, ct)
        return max(0.0, min(1.0, (eff - dram) / (plateau - dram)))

    def effective_write_ceiling_gbps(
        self,
        working_set_mib: Optional[float] = None,
        core_type: str = "aiv",
    ) -> float:
        """Return effective write ceiling (GB/s): DRAM when `working_set_mib is None`, else L2-aware."""
        dram_w = self.config.dram_write_gbps
        if working_set_mib is None:
            return dram_w
        h = self.l2_hit_fraction(working_set_mib, core_type)
        # L2-resident write ceiling is bounded by UB->GM (5.21 TB/s) and L2 single-path (5.28 TB/s)
        l2_w = min(self.config.ub_to_gm_tbps * 1000.0, self.config.l2_single_path_gbps)
        if l2_w <= dram_w:
            return dram_w
        return dram_w + h * (l2_w - dram_w)

    # -----------------------------------------------------------------------
    # B_dup Decomposition & Conservation (Zero Double-Penalization)
    # -----------------------------------------------------------------------

    def bus_efficiency(self) -> float:
        """Runtime duplex efficiency `B_dup_dram / B_R_dram` in `(0, 1]`.

        Explicitly anchored to the physical DRAM ceiling rather than the defunct 13.52 TB/s L2
        spec, so lowering the L2 ceiling to 5.28 TB/s never double-penalizes `B_dup`.
        """
        eff = self.config.dram_rw_mixed_gbps / self.config.dram_read_peak_gbps
        return max(1e-6, min(1.0, eff))

    def reconciled_b_dup_gbps(
        self,
        working_set_mib: Optional[float] = None,
        core_type: str = "mix",
    ) -> float:
        """Compute reconciled duplex bandwidth ceiling (GB/s) without double-penalizing L2 ceiling.

        - DRAM-bound (`working_set_mib is None` or `l2_hit_fraction == 0`):
          equals `dram_rw_mixed_gbps` (`3025.1 GB/s` on 116 Grade M).
        - L2-resident (`l2_hit_fraction > 0`):
          scales cleanly from `dram_rw_mixed_gbps` up to `l2_ceiling * bus_efficiency`,
          strictly bounded within `[dram_rw_mixed_gbps, l2_single_path_gbps]`.
        """
        dram_dup = self.config.dram_rw_mixed_gbps
        if working_set_mib is None:
            return dram_dup
        h = self.l2_hit_fraction(working_set_mib, core_type)
        l2_ceiling = self._l2_plateau_gbps(core_type)
        l2_dup = min(l2_ceiling, max(dram_dup, l2_ceiling * self.bus_efficiency()))
        return dram_dup + h * (l2_dup - dram_dup)

    def reconcile_b_dup(
        self,
        working_set_mib: Optional[float] = None,
        core_type: str = "mix",
        *,
        baseline_v2: Optional[BusPhysicsV2] = None,
    ) -> BDupReconciliation:
        """Audit physical ceiling vs runtime contention and verify zero double-penalization."""
        v2 = baseline_v2 if baseline_v2 is not None else BusPhysicsV2()
        ct = _norm_core_type(core_type)

        if working_set_mib is None:
            phys_r = self._dram_read_ceiling_gbps(ct)
            phys_w = self.config.dram_write_gbps
        else:
            phys_r = self.effective_l2_read_gbps(working_set_mib, ct)
            phys_w = self.effective_write_ceiling_gbps(working_set_mib, ct)

        eff = self.bus_efficiency()
        dram_dup = self.config.dram_rw_mixed_gbps
        l2_peak = self.config.l2_single_path_gbps
        l2_dup = min(l2_peak, max(dram_dup, l2_peak * eff))
        rec_dup = self.reconciled_b_dup_gbps(working_set_mib, ct)

        compression = LEGACY_SPEC_L2_CEILING_GBPS / l2_peak
        naive_double_pen = float(v2.B_dup) * (l2_peak / LEGACY_SPEC_L2_CEILING_GBPS)

        # Representative 256 MiB DRAM-bound traffic comparison against BusPhysicsV2
        ref_bytes = 256 * BYTES_PER_MIB
        n_full = self.config.aic_count
        m_full = self.config.aiv_count
        v3_r_us = self.duration(ref_bytes, 0, n_full, 0, working_set_mib=None, core_type="aic")
        v2_r_us = v2.duration(ref_bytes, 0, min(n_full, 32), 0)
        v3_w_us = self.duration(0, ref_bytes, 0, m_full, working_set_mib=None, core_type="aiv")
        v2_w_us = v2.duration(0, ref_bytes, 0, min(m_full, 64))
        v3_dup_us = self.duration(ref_bytes, ref_bytes, n_full, m_full, working_set_mib=None, core_type="mix")
        v2_dup_us = v2.duration(ref_bytes, ref_bytes, min(n_full, 32), min(m_full, 64))

        r_ratio = v3_r_us / v2_r_us
        w_ratio = v3_w_us / v2_w_us
        dup_ratio = v3_dup_us / v2_dup_us

        # Conservation check:
        # 1. Reconciled L2 duplex sits cleanly in [dram_dup, l2_peak] and strictly above naive double-penalized
        # 2. DRAM duplex duration does not exhibit pathological 2.5x over-prediction relative to physical ceiling
        no_double_pen = (
            (dram_dup <= l2_dup <= l2_peak + 1e-6)
            and (rec_dup >= dram_dup - 1e-6)
            and (rec_dup <= l2_peak + 1e-6)
            and (rec_dup > 1.5 * naive_double_pen or l2_peak >= 0.9 * LEGACY_SPEC_L2_CEILING_GBPS or dram_dup < naive_double_pen)
            and (abs(v3_dup_us - (2.0 * ref_bytes) / (1000.0 * dram_dup)) / v3_dup_us < 0.05)
        )

        return BDupReconciliation(
            working_set_mib=working_set_mib,
            core_type=ct,
            physical_read_ceiling_gbps=phys_r,
            physical_write_ceiling_gbps=phys_w,
            bus_efficiency=eff,
            reconciled_b_dup_gbps=rec_dup,
            dram_b_dup_gbps=dram_dup,
            l2_b_dup_gbps=l2_dup,
            legacy_spec_l2_gbps=LEGACY_SPEC_L2_CEILING_GBPS,
            measured_l2_single_path_gbps=l2_peak,
            l2_ceiling_compression_factor=compression,
            naive_double_penalized_b_dup_gbps=naive_double_pen,
            v3_over_v2_dram_read_ratio=r_ratio,
            v3_over_v2_dram_write_ratio=w_ratio,
            v3_over_v2_dram_duplex_ratio=dup_ratio,
            double_penalization_avoided=no_double_pen,
        )

    # -----------------------------------------------------------------------
    # Backward-Compatible Route 2 Bus Interface (Superset of BusPhysicsV2)
    # -----------------------------------------------------------------------

    def read_rate(
        self,
        aic_ids: Sequence[int],
        aiv_ids: Sequence[int] = (),
        *,
        working_set_mib: Optional[float] = None,
    ) -> float:
        """Aggregate read bandwidth (GB/s) for active AIC/AIV IDs with cluster scaling `b_r1`."""
        aic_set = set(aic_ids)
        aiv_clusters = {v // 2 for v in aiv_ids}
        clusters = aic_set | aiv_clusters
        if any(not 0 <= i < self.config.aic_count for i in clusters):
            raise ValueError("DT32 cluster")
        if not clusters:
            return 0.0
        if aic_set and aiv_clusters:
            ct = "mix"
        elif aic_set:
            ct = "aic"
        else:
            ct = "aiv"
        ceiling = (
            self._dram_read_ceiling_gbps(ct)
            if working_set_mib is None
            else self.effective_l2_read_gbps(working_set_mib, ct)
        )
        return min(ceiling, self.config.per_cluster_read_gbps * len(clusters))

    def write_rate(
        self,
        m: int,
        *,
        working_set_mib: Optional[float] = None,
        core_type: str = "aiv",
    ) -> float:
        """Aggregate write bandwidth (GB/s) for `m` active AIV write ports."""
        if m < 0:
            raise ValueError("m must be >= 0")
        if m == 0:
            return 0.0
        ceiling = self.effective_write_ceiling_gbps(working_set_mib, core_type)
        # Port saturation scales smoothly when L2-resident (higher ceiling than DRAM)
        scale = ceiling / self.config.dram_write_gbps
        linear_cap = self.config.per_port_write_gbps * m
        port_curve = (self.config.write_port_intercept_gbps + self.config.write_port_slope_gbps * m) * max(1.0, scale)
        return min(ceiling, linear_cap, port_curve)

    def duration(
        self,
        read: int,
        write: int,
        n: int,
        m: int,
        *,
        working_set_mib: Optional[float] = None,
        core_type: str = "mix",
    ) -> float:
        """Estimate bus transfer duration (microseconds) for `read` and `write` bytes across `n` clusters and `m` AIVs.

        When `working_set_mib is None`, models steady DRAM streaming (backward-compatible with
        `BusPhysicsV2.duration`). When `working_set_mib` is specified, applies the Grade M
        asymmetric L2 working-set cliff (`AIV 112 MiB` / `AIC 160 MiB`) and reconciled `B_dup`.
        """
        if min(read, write, n, m) < 0 or (read and not n) or (write and not m):
            raise ValueError("missing active ports")
        if read == 0 and write == 0:
            return 0.0

        ct = _norm_core_type(core_type)
        read_ceiling = (
            self._dram_read_ceiling_gbps(ct)
            if working_set_mib is None
            else self.effective_l2_read_gbps(working_set_mib, ct)
        )
        eff_read_gbps = min(read_ceiling, self.config.per_cluster_read_gbps * n) if read else 0.0
        r = read / (1000.0 * eff_read_gbps) if read else 0.0

        eff_write_gbps = self.write_rate(m, working_set_mib=working_set_mib, core_type=ct) if write else 0.0
        w = write / (1000.0 * eff_write_gbps) if write else 0.0

        if not (read and write):
            return r + w

        # Contention/duplication model using reconciled B_dup (no L2-ceiling double-penalization)
        pressure = max(0.0, min(1.0, (min(n, m) - 1.0) / 7.0))
        share = write / (read + write)
        b_dup_eff = self.reconciled_b_dup_gbps(working_set_mib, ct)
        mixed = (read + write) / (1000.0 * b_dup_eff)
        return max(
            r * (1.0 + pressure * (share ** 2)),
            w * (1.0 + 0.2 * pressure),
            mixed * (1.0 + 0.32 * pressure * max(0.0, 1.0 - n / 24.0)),
        )

    def score(
        self,
        receipt: Mapping[str, Any],
        *,
        working_set_mib: Optional[float] = None,
        core_type: str = "mix",
    ) -> Dict[str, Any]:
        """Evaluate MAPE against a T2-B steady-duplex receipt (identical contract to `BusPhysicsV2.score`)."""
        points = []
        for x in receipt["steady_duplex"]:
            if not x["active_AIC"] or not x["active_AIV"]:
                continue
            size = x["MiB"] << 20
            read = size * int(x["ratio"].split(":")[0]) // 100
            predicted = self.duration(
                read,
                size - read,
                x["active_AIC"],
                x["active_AIV"],
                working_set_mib=working_set_mib,
                core_type=core_type,
            )
            actual = x["us"]["median"]
            points.append(
                dict(
                    n=x["AIC"],
                    m=x["AIV"],
                    ratio=x["ratio"],
                    predicted_us=predicted,
                    measured_us=actual,
                    ape=abs(predicted / actual - 1.0),
                )
            )
        if len(points) != 40:
            raise ValueError("incomplete mixed cohort")
        return dict(points=points, mape_pct=100.0 * mean(p["ape"] for p in points))

    # -----------------------------------------------------------------------
    # Atomic Contention & Synchronization Model (`B4`)
    # -----------------------------------------------------------------------

    def estimate_atomic_sync_us(
        self,
        num_atomics: int,
        *,
        hot_contended: bool = True,
        payload_bytes: int = 64,
        total_bytes: Optional[int] = None,
    ) -> float:
        """Estimate atomic synchronization latency (microseconds) from Grade M `B4` measurements.

        - `hot_contended=True`: serialized hot 64B cache-line contention (`45.51 ns/atomic`).
        - `hot_contended=False`: independent disjoint atomics bounded by `1755.19 GB/s`.
        """
        if isinstance(num_atomics, bool) or not isinstance(num_atomics, int) or num_atomics < 0:
            raise ValueError(f"num_atomics must be a non-negative int, got {num_atomics!r}")
        if num_atomics == 0:
            return 0.0
        hot_us = self.config.hot_64b_atomic_ns / 1000.0
        if hot_contended:
            return num_atomics * hot_us
        nbytes = total_bytes if total_bytes is not None else num_atomics * payload_bytes
        if nbytes < 0:
            raise ValueError(f"total_bytes must be >= 0, got {nbytes!r}")
        bw_us = nbytes / (1000.0 * self.config.atomic_independent_gbps)
        return max(hot_us, bw_us)

    # -----------------------------------------------------------------------
    # N1 Continuous On-Chip Pipeline Model (`L0C->UB->Vector->UB->L1`)
    # -----------------------------------------------------------------------

    def estimate_onchip_chain_breakdown(
        self,
        payload_bytes: int,
        *,
        double_buffered: bool = True,
        include_handshake: bool = True,
        stage_scales: Tuple[float, float] = (1.0, 1.0),
        extra_compute_us: float = 0.0,
    ) -> OnChipChainBreakdown:
        """Compute per-stage latency breakdown of the `L0C->UB->Vector->UB->L1` on-chip chain.

        Calibrated to Grade M `npu-116` on-chip bandwidths (`L0C->UB 13.10 TB/s`,
        `UB->L1 13.51 TB/s`) and `npu-118` `N1` (`onchip_pipeline_efficiency = 0.5010`,
        `cross_core_handshake_ns = 297.3 ns`). Under double buffering, the cross-core
        handshake is properly overlapped and acts as a physical floor (never naively
        subtracted or double-counted).
        """
        if isinstance(payload_bytes, bool) or not isinstance(payload_bytes, (int, float)) or payload_bytes < 0:
            raise ValueError(f"payload_bytes must be >= 0, got {payload_bytes!r}")
        if len(stage_scales) != 2 or any(s < 0.0 for s in stage_scales):
            raise ValueError(f"stage_scales must be a 2-tuple of non-negative floats, got {stage_scales!r}")
        extra_us = _nonneg_float(extra_compute_us, "extra_compute_us")

        s_l0c_ub, s_ub_l1 = float(stage_scales[0]), float(stage_scales[1])
        p = float(payload_bytes)
        l0c_to_ub_us = (s_l0c_ub * p) / (self.config.l0c_to_ub_tbps * 1e6)
        ub_to_l1_us = (s_ub_l1 * p) / (self.config.ub_to_l1_tbps * 1e6)
        transfer_serialized_us = l0c_to_ub_us + ub_to_l1_us
        transfer_bottleneck_us = max(l0c_to_ub_us, ub_to_l1_us)

        stage_overhead_us = self.config.onchip_stage_overhead_us + extra_us
        handshake_us = (self.config.cross_core_handshake_ns / 1000.0) if include_handshake else 0.0

        single_us = transfer_serialized_us + stage_overhead_us + handshake_us

        if not double_buffered:
            return OnChipChainBreakdown(
                payload_bytes=int(payload_bytes),
                double_buffered=False,
                include_handshake=include_handshake,
                l0c_to_ub_us=l0c_to_ub_us,
                ub_to_l1_us=ub_to_l1_us,
                transfer_serialized_us=transfer_serialized_us,
                transfer_bottleneck_us=transfer_bottleneck_us,
                stage_overhead_us=stage_overhead_us,
                handshake_us=handshake_us,
                single_buffered_us=single_us,
                total_us=single_us,
                pipeline_efficiency=0.0,
                handshake_floor_applied=False,
                transfer_floor_applied=False,
            )

        eta = self.config.onchip_pipeline_efficiency
        overlapped_raw_us = (1.0 - eta) * single_us
        # Physical lower bounds: cannot run faster than the slowest on-chip hop OR
        # the unhideable cross-core round-trip handshake floor when handshake is enabled.
        total_us = max(overlapped_raw_us, transfer_bottleneck_us, handshake_us)
        handshake_floor_applied = include_handshake and (handshake_us > overlapped_raw_us) and (handshake_us >= transfer_bottleneck_us)
        transfer_floor_applied = (transfer_bottleneck_us > overlapped_raw_us) and (transfer_bottleneck_us > handshake_us)
        eff_eta = (1.0 - total_us / single_us) if single_us > 0.0 else 0.0

        return OnChipChainBreakdown(
            payload_bytes=int(payload_bytes),
            double_buffered=True,
            include_handshake=include_handshake,
            l0c_to_ub_us=l0c_to_ub_us,
            ub_to_l1_us=ub_to_l1_us,
            transfer_serialized_us=transfer_serialized_us,
            transfer_bottleneck_us=transfer_bottleneck_us,
            stage_overhead_us=stage_overhead_us,
            handshake_us=handshake_us,
            single_buffered_us=single_us,
            total_us=total_us,
            pipeline_efficiency=eff_eta,
            handshake_floor_applied=handshake_floor_applied,
            transfer_floor_applied=transfer_floor_applied,
        )

    def estimate_onchip_chain_us(
        self,
        payload_bytes: int,
        double_buffered: bool = True,
        include_handshake: bool = True,
        *,
        stage_scales: Tuple[float, float] = (1.0, 1.0),
        extra_compute_us: float = 0.0,
    ) -> float:
        """Estimate continuous on-chip chain latency (microseconds) for `L0C->UB->Vector->UB->L1`."""
        return self.estimate_onchip_chain_breakdown(
            payload_bytes=payload_bytes,
            double_buffered=double_buffered,
            include_handshake=include_handshake,
            stage_scales=stage_scales,
            extra_compute_us=extra_compute_us,
        ).total_us

    def estimate_gm_vs_onchip_scissor_us(
        self,
        payload_bytes: int,
        working_set_mib: float = 16.0,
        core_type: str = "aiv",
        double_buffered: bool = True,
        *,
        include_handshake: bool = True,
        gm_stage_scales: Tuple[float, float, float, float] = (0.5, 1.0, 1.0, 0.5),
        onchip_stage_scales: Tuple[float, float] = (1.0, 1.0),
        extra_compute_us: float = 0.0,
    ) -> ScissorComparison:
        """Compare GM/L2 split path (`L0C->GM->UB->GM->L1`) vs continuous on-chip pipeline.

        Accurately reproduces `npu-118` `N1` at `payload_bytes=1 MiB`, L2-resident working set:
          - GM/L2 split: `~1.537 us`
          - On-Chip Single-Buffer: `~0.906 us` (`1.696x`, scissor `~0.631 us/MiB`)
          - On-Chip Double-Buffer: `~0.452 us` (`3.399x`, scissor `~1.085 us/MiB`)
        and generalizes across arbitrary `payload_bytes`, `working_set_mib` (respecting the
        asymmetric AIV `112 MiB` / AIC `160 MiB` L2 cliff), `core_type`, and SKU (including 950PR).
        """
        if isinstance(payload_bytes, bool) or not isinstance(payload_bytes, (int, float)) or payload_bytes < 0:
            raise ValueError(f"payload_bytes must be >= 0, got {payload_bytes!r}")
        if len(gm_stage_scales) != 4 or any(s < 0.0 for s in gm_stage_scales):
            raise ValueError(f"gm_stage_scales must be a 4-tuple of non-negative floats, got {gm_stage_scales!r}")
        ws = _nonneg_float(working_set_mib, "working_set_mib")
        ct = _norm_core_type(core_type)
        extra_us = _nonneg_float(extra_compute_us, "extra_compute_us")

        # Resolve effective GM/L2 hop bandwidths (TB/s) at (working_set_mib, core_type)
        h_l2 = self.l2_hit_fraction(ws, ct)
        dram_w_tbps = self.config.dram_write_gbps / 1000.0
        l0c_gm_l2_tbps = self.config.l0c_to_gm_tbps
        l0c_gm_dram_tbps = min(self.config.l0c_to_gm_tbps, dram_w_tbps)
        l0c_gm_eff_tbps = l0c_gm_dram_tbps + h_l2 * (l0c_gm_l2_tbps - l0c_gm_dram_tbps)

        ub_gm_eff_tbps = self.effective_write_ceiling_gbps(ws, ct) / 1000.0

        if ct == "mix":
            gm_to_ub_tbps = self.effective_l2_read_gbps(ws, "aiv") / 1000.0
            gm_to_l1_tbps = self.effective_l2_read_gbps(ws, "aic") / 1000.0
            eff_read_tbps = self.effective_l2_read_gbps(ws, "mix") / 1000.0
        else:
            eff_read_tbps = self.effective_l2_read_gbps(ws, ct) / 1000.0
            gm_to_ub_tbps = eff_read_tbps
            gm_to_l1_tbps = eff_read_tbps

        p = float(payload_bytes)
        s0, s1, s2, s3 = (float(x) for x in gm_stage_scales)
        gm_transfer_us = (
            (s0 * p) / (l0c_gm_eff_tbps * 1e6)
            + (s1 * p) / (gm_to_ub_tbps * 1e6)
            + (s2 * p) / (ub_gm_eff_tbps * 1e6)
            + (s3 * p) / (gm_to_l1_tbps * 1e6)
        )
        gm_l2_us = gm_transfer_us + self.config.gm_l2_stage_overhead_us + extra_us

        single_bd = self.estimate_onchip_chain_breakdown(
            payload_bytes=int(payload_bytes),
            double_buffered=False,
            include_handshake=include_handshake,
            stage_scales=onchip_stage_scales,
            extra_compute_us=extra_us,
        )
        double_bd = self.estimate_onchip_chain_breakdown(
            payload_bytes=int(payload_bytes),
            double_buffered=True,
            include_handshake=include_handshake,
            stage_scales=onchip_stage_scales,
            extra_compute_us=extra_us,
        )
        active_bd = double_bd if double_buffered else single_bd
        scissor_gain_us = gm_l2_us - active_bd.total_us
        payload_mib = p / float(BYTES_PER_MIB)
        scissor_per_mib = (scissor_gain_us / payload_mib) if payload_mib > 0.0 else 0.0
        speedup = (gm_l2_us / active_bd.total_us) if active_bd.total_us > 0.0 else float("inf")
        single_speedup = (gm_l2_us / single_bd.total_us) if single_bd.total_us > 0.0 else float("inf")
        double_speedup = (gm_l2_us / double_bd.total_us) if double_bd.total_us > 0.0 else float("inf")
        d_vs_s = (single_bd.total_us / double_bd.total_us) if double_bd.total_us > 0.0 else float("inf")

        return ScissorComparison(
            payload_bytes=int(payload_bytes),
            working_set_mib=ws,
            core_type=ct,
            double_buffered=double_buffered,
            gm_l2_us=gm_l2_us,
            onchip_us=active_bd.total_us,
            onchip_single_us=single_bd.total_us,
            onchip_double_us=double_bd.total_us,
            scissor_gain_us=scissor_gain_us,
            scissor_gain_us_per_mib=scissor_per_mib,
            speedup=speedup,
            single_speedup=single_speedup,
            double_speedup=double_speedup,
            double_vs_single_speedup=d_vs_s,
            effective_pipeline_efficiency=double_bd.pipeline_efficiency,
            gm_transfer_us=gm_transfer_us,
            onchip_transfer_us=active_bd.transfer_serialized_us,
            effective_read_bw_tbps=eff_read_tbps,
            effective_write_bw_tbps=ub_gm_eff_tbps,
            l2_hit_fraction=h_l2,
        )

    # -----------------------------------------------------------------------
    # Optional Drop-In Bridges to BusPhysicsV2 & C1/C4 ScissorBandwidthModel
    # -----------------------------------------------------------------------

    def to_bus_physics_v2(self) -> BusPhysicsV2:
        """Export DRAM-tier parameters as a backward-compatible `BusPhysicsV2` instance."""
        return BusPhysicsV2(
            B_R=self.config.dram_read_peak_gbps,
            B_W=self.config.dram_write_gbps,
            b_r1=self.config.per_cluster_read_gbps,
            b_w1=self.config.per_port_write_gbps,
            B_dup=self.config.dram_rw_mixed_gbps,
        )

    def to_scissor_bandwidth_model(
        self,
        *,
        working_set_mib: Optional[float] = None,
        core_type: str = "mix",
        spill_tier: str = "l2",
    ) -> ScissorBandwidthModel:
        """Create a drop-in C1/C4 `ScissorBandwidthModel` backed by `BusPhysicsV3` ceilings."""
        ct = _norm_core_type(core_type)
        l2_tbps = (
            self.config.l2_single_path_gbps / 1000.0
            if working_set_mib is None
            else self.effective_l2_read_gbps(working_set_mib, ct) / 1000.0
        )
        grade = "M" if self.config.measured_profile_digest is not None else "D"
        source = f"bus_physics_v3:{self.config.sku}:{self.config.mode}"
        return ScissorBandwidthModel(
            l0c_to_ub_tbps=self.config.l0c_to_ub_tbps,
            ub_to_l1_tbps=self.config.ub_to_l1_tbps,
            l1_to_ub_tbps=self.config.l1_to_ub_tbps,
            l1_to_l0a_tbps=self.config.l1_to_l0a_tbps,
            l1_to_l0b_tbps=self.config.l1_to_l0b_tbps,
            l0c_to_gm_tbps=self.config.l0c_to_gm_tbps,
            ub_to_gm_tbps=self.config.ub_to_gm_tbps,
            l2_tbps=l2_tbps,
            dram_read_tbps=self._dram_read_ceiling_gbps(ct) / 1000.0,
            dram_write_tbps=self.config.dram_write_gbps / 1000.0,
            spill_tier=spill_tier,
            evidence_grade=grade,
            profile_digest=self.config.measured_profile_digest,
            source=source,
        )
