"""Pure-stdlib Grade M HardwareProfile loader and bridge for simulator/mk-sim.

Connects real single-card probe profiles emitted by `mk_hotswap.probe`
(`schema_version == "mk-hardware-profile/v1"`) into:
  - Track 1 (`a5_theory_v8`): `to_track1_onchip_bounds(profile)`
  - Route 2 (`route2/bus_physics.py`): `to_route2_bus_params(profile)`

Zero external dependencies and zero edits to frozen simulator modules.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

from mk_sim.route2.bus_physics import BusPhysicsV2, L2 as ROUTE2_L2_BYTES


HARDWARE_PROFILE_SCHEMA_VERSION = "mk-hardware-profile/v1"
REQUIRED_ONCHIP_ROUTES: Tuple[str, ...] = (
    "L1->L0A",
    "L1->L0B",
    "L1->UB",
    "L0C->UB",
    "L0C->GM",
    "UB->L1",
    "UB->GM",
)
VALID_STATUSES = frozenset({"measured", "unsupported_in_sdk", "not_run"})
_HEX_CHARS = frozenset("0123456789abcdef")


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in _HEX_CHARS for c in value.lower())


def _pos_num(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return val


def _nonneg_num(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return val


def _pos_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def _validate_rate_stats(stats: Any, label: str, expected_median: Optional[float] = None) -> None:
    if not isinstance(stats, Mapping):
        raise ValueError(f"{label} must be an object")
    med = _pos_num(stats.get("median"), f"{label}.median")
    mn = _pos_num(stats.get("min"), f"{label}.min")
    mx = _pos_num(stats.get("max"), f"{label}.max")
    _nonneg_num(stats.get("iqr"), f"{label}.iqr")
    if mn > med + 1e-9 or med > mx + 1e-9:
        raise ValueError(f"{label} violates min <= median <= max ({mn}, {med}, {mx})")
    if not isinstance(stats.get("unit"), str) or not stats["unit"]:
        raise ValueError(f"{label}.unit must be a non-empty string")
    if expected_median is not None and abs(med - expected_median) > max(1e-6, 1e-5 * abs(expected_median)):
        raise ValueError(f"{label}.median ({med}) disagrees with scalar value ({expected_median})")


@dataclass(frozen=True)
class HardwareProbeProfile:
    """Validated immutable wrapper around a Grade M HardwareProfile JSON payload."""
    schema_version: str
    digest: str
    hardware: Dict[str, Any]
    dram: Dict[str, Any]
    l2: Dict[str, Any]
    onchip: Dict[str, Dict[str, Any]]
    atomic: Dict[str, Any]
    cube: Dict[str, Any]
    provenance: Dict[str, Any]
    raw: Dict[str, Any]
    source_path: Optional[str] = None


def validate_hardware_probe_profile(
    data: Mapping[str, Any],
    *,
    expected_digest: Optional[str] = None,
    source_path: Optional[str] = None,
) -> HardwareProbeProfile:
    """Strictly validate schema_version, Grade M provenance, integrity, and physical legality."""
    if not isinstance(data, Mapping):
        raise ValueError("HardwareProfile JSON root must be an object")

    schema_version = data.get("schema_version")
    if schema_version != HARDWARE_PROFILE_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported schema_version {schema_version!r}; "
            f"expected {HARDWARE_PROFILE_SCHEMA_VERSION!r}"
        )

    for section in ("hardware", "dram", "l2", "onchip", "atomic", "cube", "provenance"):
        if not isinstance(data.get(section), Mapping):
            raise ValueError(f"missing or invalid required section {section!r}")

    # --- Provenance & Grade M integrity ---
    prov = dict(data["provenance"])
    if prov.get("evidence_grade") != "M":
        raise ValueError(f"evidence_grade must be 'M', got {prov.get('evidence_grade')!r}")
    for flag in ("disasm_verified", "mxfp4_disasm_verified", "sha256_manifest_verified", "physical_device_verified"):
        if not isinstance(prov.get(flag), bool):
            raise ValueError(f"provenance.{flag} must be a bool")
    elf_sha = prov.get("elf_sha256")
    if elf_sha is not None and not _is_hex64(elf_sha):
        raise ValueError(f"provenance.elf_sha256 must be 64-char hex, got {elf_sha!r}")
    manifest = prov.get("sha256_manifest")
    if not isinstance(manifest, Mapping):
        raise ValueError("provenance.sha256_manifest must be an object")
    for k, v in manifest.items():
        if not isinstance(k, str) or not k or not _is_hex64(v):
            raise ValueError(f"invalid sha256_manifest entry {k!r}: {v!r}")
    sha_cnt = prov.get("sha256_file_count")
    if isinstance(sha_cnt, bool) or not isinstance(sha_cnt, int) or sha_cnt != len(manifest):
        raise ValueError(
            f"provenance.sha256_file_count ({sha_cnt!r}) != len(sha256_manifest) ({len(manifest)})"
        )
    case_cnt = _pos_int(prov.get("case_count"), "provenance.case_count")
    meas_cnt = prov.get("measured_case_count")
    if isinstance(meas_cnt, bool) or not isinstance(meas_cnt, int) or meas_cnt < 0 or meas_cnt > case_cnt:
        raise ValueError(f"invalid provenance.measured_case_count={meas_cnt!r} for case_count={case_cnt}")

    # --- Hardware geometry ---
    hw = dict(data["hardware"])
    for key in ("device", "arch", "cann_version", "compiler"):
        if not isinstance(hw.get(key), str) or not hw[key]:
            raise ValueError(f"hardware.{key} must be a non-empty string")
    _pos_int(hw.get("aic_count"), "hardware.aic_count")
    _pos_int(hw.get("aiv_count"), "hardware.aiv_count")
    l2_hw_mib = _pos_int(hw.get("l2_mib"), "hardware.l2_mib")
    _pos_int(hw.get("configured_max_mhz"), "hardware.configured_max_mhz")
    _pos_int(hw.get("observed_mhz"), "hardware.observed_mhz")

    # --- DRAM physics ---
    dram = dict(data["dram"])
    aic_r = _pos_num(dram.get("aic_read_tbps"), "dram.aic_read_tbps")
    aiv_r = _pos_num(dram.get("aiv_read_tbps"), "dram.aiv_read_tbps")
    mix_r = _pos_num(dram.get("mix_read_tbps"), "dram.mix_read_tbps")
    mix_aic = _pos_num(dram.get("mix_aic_tbps"), "dram.mix_aic_tbps")
    mix_aiv = _pos_num(dram.get("mix_aiv_tbps"), "dram.mix_aiv_tbps")
    if abs((mix_aic + mix_aiv) - mix_r) > 0.02 * mix_r:
        raise ValueError(
            f"dram mix_aic ({mix_aic}) + mix_aiv ({mix_aiv}) inconsistent with mix_read_tbps ({mix_r})"
        )
    wr = _pos_num(dram.get("write_tbps"), "dram.write_tbps")
    rw = _pos_num(dram.get("rw_mixed_tbps"), "dram.rw_mixed_tbps")
    rw_r = _pos_num(dram.get("rw_read_tbps"), "dram.rw_read_tbps")
    rw_w = _pos_num(dram.get("rw_write_tbps"), "dram.rw_write_tbps")
    if abs((rw_r + rw_w) - rw) > 0.02 * rw:
        raise ValueError(
            f"dram rw_read ({rw_r}) + rw_write ({rw_w}) inconsistent with rw_mixed_tbps ({rw})"
        )
    _pos_num(dram.get("per_cluster_read_gbps"), "dram.per_cluster_read_gbps")
    r2 = _nonneg_num(dram.get("per_cluster_fit_r2"), "dram.per_cluster_fit_r2")
    if r2 > 1.000001:
        raise ValueError(f"dram.per_cluster_fit_r2 must be <= 1.0, got {r2}")
    _pos_int(dram.get("per_cluster_fit_points"), "dram.per_cluster_fit_points")
    _validate_rate_stats(dram.get("aic_read_stats"), "dram.aic_read_stats", aic_r)
    _validate_rate_stats(dram.get("aiv_read_stats"), "dram.aiv_read_stats", aiv_r)
    _validate_rate_stats(dram.get("mix_read_stats"), "dram.mix_read_stats", mix_r)
    _validate_rate_stats(dram.get("write_stats"), "dram.write_stats", wr)
    _validate_rate_stats(dram.get("rw_mixed_stats"), "dram.rw_mixed_stats", rw)

    # --- L2 sweep & cliffs ---
    l2 = dict(data["l2"])
    l2_nom = _pos_int(l2.get("nominal_mib"), "l2.nominal_mib")
    if l2_nom != l2_hw_mib:
        raise ValueError(f"l2.nominal_mib ({l2_nom}) != hardware.l2_mib ({l2_hw_mib})")
    _pos_num(l2.get("single_path_peak_tbps"), "l2.single_path_peak_tbps")
    _pos_num(l2.get("aic_plateau_tbps"), "l2.aic_plateau_tbps")
    _pos_num(l2.get("aiv_plateau_tbps"), "l2.aiv_plateau_tbps")
    for cliff_key in ("aiv_cliff_mib", "aic_cliff_mib"):
        val = l2.get(cliff_key)
        if val is not None:
            _pos_int(val, f"l2.{cliff_key}")
    sweep = l2.get("sweep_curve")
    if not isinstance(sweep, list) or not sweep:
        raise ValueError("l2.sweep_curve must be a non-empty list")
    prev_mib = 0
    for pt in sweep:
        if not isinstance(pt, Mapping):
            raise ValueError("l2.sweep_curve entry must be an object")
        mib = _pos_int(pt.get("mib"), "l2.sweep_curve.mib")
        if mib <= prev_mib:
            raise ValueError(f"l2.sweep_curve mib must be strictly ascending (got {mib} after {prev_mib})")
        prev_mib = mib
        _pos_num(pt.get("aic_tbps"), f"l2.sweep[{mib}].aic_tbps")
        _pos_num(pt.get("aiv_tbps"), f"l2.sweep[{mib}].aiv_tbps")

    # --- On-chip 7 paths ---
    onchip_raw = data["onchip"]
    missing = [r for r in REQUIRED_ONCHIP_ROUTES if r not in onchip_raw]
    if missing:
        raise ValueError(f"onchip missing required routes: {missing}")
    extra = [r for r in onchip_raw if r not in REQUIRED_ONCHIP_ROUTES]
    if extra:
        raise ValueError(f"onchip contains unexpected routes: {extra}")
    onchip: Dict[str, Dict[str, Any]] = {}
    for route in REQUIRED_ONCHIP_ROUTES:
        entry = onchip_raw[route]
        if not isinstance(entry, Mapping):
            raise ValueError(f"onchip.{route} must be an object")
        if entry.get("route") != route:
            raise ValueError(f"onchip.{route}.route mismatch: {entry.get('route')!r}")
        status = entry.get("status")
        if status not in VALID_STATUSES:
            raise ValueError(f"onchip.{route}.status invalid: {status!r}")
        _pos_int(entry.get("cores"), f"onchip.{route}.cores")
        if status == "measured":
            med = _pos_num(entry.get("median_tbps"), f"onchip.{route}.median_tbps")
            mn = _pos_num(entry.get("min_tbps"), f"onchip.{route}.min_tbps")
            mx = _pos_num(entry.get("max_tbps"), f"onchip.{route}.max_tbps")
            _nonneg_num(entry.get("iqr_tbps"), f"onchip.{route}.iqr_tbps")
            _pos_num(entry.get("b_cycle_core"), f"onchip.{route}.b_cycle_core")
            if mn > med + 1e-9 or med > mx + 1e-9:
                raise ValueError(f"onchip.{route} violates min <= median <= max")
        onchip[route] = dict(entry)

    # --- Atomic ---
    atomic = dict(data["atomic"])
    ind_gbps = _pos_num(atomic.get("independent_gbps"), "atomic.independent_gbps")
    hot_ns = _pos_num(atomic.get("hot_64b_ns"), "atomic.hot_64b_ns")
    _validate_rate_stats(atomic.get("independent_stats"), "atomic.independent_stats", ind_gbps)
    _validate_rate_stats(atomic.get("hot_64b_stats"), "atomic.hot_64b_stats", hot_ns)

    # --- Cube ---
    cube = dict(data["cube"])
    if not isinstance(cube.get("mxfp4_native_isa"), bool):
        raise ValueError("cube.mxfp4_native_isa must be bool")
    _pos_int(cube.get("matrix_dim", 4096), "cube.matrix_dim")
    for fmt in ("bf16", "fp8", "mxfp4"):
        st_val = cube.get(f"{fmt}_status", "measured" if cube.get(f"{fmt}_tflops") is not None else "not_run")
        if st_val not in VALID_STATUSES:
            raise ValueError(f"cube.{fmt}_status invalid: {st_val!r}")
        if st_val == "measured":
            tflops = _pos_num(cube.get(f"{fmt}_tflops"), f"cube.{fmt}_tflops")
            if cube.get(f"{fmt}_stats") is not None:
                _validate_rate_stats(cube[f"{fmt}_stats"], f"cube.{fmt}_stats", tflops)

    raw_dict = dict(data)
    digest = canonical_sha256(raw_dict)
    if expected_digest is not None and digest != expected_digest.lower():
        raise ValueError(f"HardwareProfile digest mismatch: expected {expected_digest}, got {digest}")

    return HardwareProbeProfile(
        schema_version=schema_version,
        digest=digest,
        hardware=hw,
        dram=dram,
        l2=l2,
        onchip=onchip,
        atomic=atomic,
        cube=cube,
        provenance=prov,
        raw=raw_dict,
        source_path=source_path,
    )


def load_hardware_probe_profile(
    path: Path | str,
    *,
    expected_digest: Optional[str] = None,
    expected_file_sha256: Optional[str] = None,
) -> HardwareProbeProfile:
    """Load and validate a Grade M HardwareProfile JSON file from disk."""
    p = Path(path)
    raw_bytes = p.read_bytes()
    if expected_file_sha256 is not None:
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        if actual_sha != expected_file_sha256.lower():
            raise ValueError(
                f"file SHA256 mismatch for {p.name}: expected {expected_file_sha256}, got {actual_sha}"
            )
    try:
        data = json.loads(raw_bytes.decode("utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {p}: {exc}") from exc
    return validate_hardware_probe_profile(
        data,
        expected_digest=expected_digest,
        source_path=str(p),
    )


def _source_tag(profile: HardwareProbeProfile, item: str) -> str:
    hw = profile.hardware
    return f"{profile.schema_version}:{hw['device']}:{profile.digest[:12]}:{item}"


def to_track1_onchip_bounds(profile: HardwareProbeProfile) -> Dict[str, Any]:
    """Export Grade M on-chip pipe, Cube (BF16/FP8/MXFP4), L2, and Atomic bounds for `a5_theory_v8`."""
    hw = profile.hardware
    prov = profile.provenance

    onchip_pipes: Dict[str, Dict[str, Any]] = {}
    for route in REQUIRED_ONCHIP_ROUTES:
        m = profile.onchip[route]
        measured = m["status"] == "measured" and m.get("median_tbps") is not None
        tbps = float(m["median_tbps"]) if measured else None
        onchip_pipes[route] = {
            "route": route,
            "pipe": str(m["pipe"]),
            "case_name": str(m["case_name"]),
            "status": str(m["status"]),
            "grade": "M" if measured else "U",
            "cores": int(m["cores"]),
            "bw_tbps": tbps,
            "bw_gbps": tbps * 1000.0 if tbps is not None else None,
            "bw_bytes_per_s": tbps * 1e12 if tbps is not None else None,
            "min_tbps": float(m["min_tbps"]) if measured else None,
            "max_tbps": float(m["max_tbps"]) if measured else None,
            "iqr_tbps": float(m["iqr_tbps"]) if measured else None,
            "b_cycle_core": float(m["b_cycle_core"]) if measured else None,
            "source": _source_tag(profile, m["case_name"]),
        }

    cube_bounds: Dict[str, Dict[str, Any]] = {}
    for fmt, label in (("bf16", "BF16"), ("fp8", "FP8"), ("mxfp4", "MXFP4")):
        st_val = profile.cube.get(f"{fmt}_status", "measured" if profile.cube.get(f"{fmt}_tflops") is not None else "not_run")
        measured = st_val == "measured" and profile.cube.get(f"{fmt}_tflops") is not None
        tflops = float(profile.cube[f"{fmt}_tflops"]) if measured else None
        stats = profile.cube.get(f"{fmt}_stats") or {}
        entry: Dict[str, Any] = {
            "precision": label,
            "status": st_val,
            "grade": "M" if measured else "U",
            "tflops": tflops,
            "flops_per_s": tflops * 1e12 if tflops is not None else None,
            "min_tflops": float(stats["min"]) if measured and "min" in stats else None,
            "max_tflops": float(stats["max"]) if measured and "max" in stats else None,
            "iqr_tflops": float(stats["iqr"]) if measured and "iqr" in stats else None,
            "matrix_dim": int(profile.cube.get("matrix_dim", 4096)),
            "source": _source_tag(profile, f"B5 {fmt}"),
        }
        if fmt == "mxfp4":
            entry["native_isa"] = bool(profile.cube["mxfp4_native_isa"])
            entry["isa_instruction"] = profile.cube.get("mxfp4_isa_instruction")
            entry["tiling_key"] = profile.cube.get("mxfp4_tiling_key")
            entry["kernel_name"] = profile.cube.get("mxfp4_kernel_name")
        cube_bounds[label] = entry

    l2 = profile.l2
    aiv_cliff = l2.get("aiv_cliff_mib")
    aic_cliff = l2.get("aic_cliff_mib")
    l2_bounds = {
        "grade": "M",
        "nominal_mib": int(l2["nominal_mib"]),
        "single_path_peak_tbps": float(l2["single_path_peak_tbps"]),
        "single_path_peak_gbps": float(l2["single_path_peak_tbps"]) * 1000.0,
        "aic_plateau_tbps": float(l2["aic_plateau_tbps"]),
        "aiv_plateau_tbps": float(l2["aiv_plateau_tbps"]),
        "aiv_cliff_mib": aiv_cliff,
        "aic_cliff_mib": aic_cliff,
        "asymmetric_cliff": (aiv_cliff is not None and aic_cliff is not None and aiv_cliff != aic_cliff),
        "sweep_curve": list(l2["sweep_curve"]),
        "source": _source_tag(profile, "B2 L2 sweep"),
    }

    atomic = profile.atomic
    atomic_bounds = {
        "grade": "M",
        "independent_gbps": float(atomic["independent_gbps"]),
        "hot_64b_ns": float(atomic["hot_64b_ns"]),
        "payload_bytes_per_hot_op": int(atomic.get("payload_bytes_per_hot_op", 64)),
        "cores": int(atomic["cores"]),
        "source": _source_tag(profile, "B4 atomic"),
    }

    return {
        "grade": "M",
        "schema_version": profile.schema_version,
        "profile_digest": profile.digest,
        "hardware": {
            "device": hw["device"],
            "arch": hw["arch"],
            "aic_count": int(hw["aic_count"]),
            "aiv_count": int(hw["aiv_count"]),
            "l2_mib": int(hw["l2_mib"]),
            "observed_mhz": int(hw["observed_mhz"]),
            "configured_max_mhz": int(hw["configured_max_mhz"]),
            "cann_version": hw["cann_version"],
            "driver_version": hw.get("driver_version", ""),
            "compiler": hw["compiler"],
        },
        "onchip_pipes": onchip_pipes,
        "cube": cube_bounds,
        "l2": l2_bounds,
        "atomic": atomic_bounds,
        "provenance": {
            "evidence_grade": prov["evidence_grade"],
            "source_dir": prov.get("source_dir", ""),
            "source_path": profile.source_path,
            "date": hw.get("date", ""),
            "endpoint": hw.get("endpoint", ""),
            "disasm_verified": bool(prov["disasm_verified"]),
            "mxfp4_disasm_verified": bool(prov["mxfp4_disasm_verified"]),
            "sha256_manifest_verified": bool(prov["sha256_manifest_verified"]),
            "sha256_file_count": int(prov["sha256_file_count"]),
            "elf_sha256": prov.get("elf_sha256"),
        },
    }


def _diff_item(measured: Optional[float], baseline: float, unit: str, notes: str = "") -> Dict[str, Any]:
    if measured is None:
        return {
            "measured": None,
            "baseline": baseline,
            "delta": None,
            "pct_diff": None,
            "unit": unit,
            "notes": notes,
        }
    delta = measured - baseline
    pct = (delta / baseline * 100.0) if baseline != 0 else None
    return {
        "measured": round(measured, 6),
        "baseline": round(baseline, 6),
        "delta": round(delta, 6),
        "pct_diff": round(pct, 4) if pct is not None else None,
        "unit": unit,
        "notes": notes,
    }


def to_route2_bus_params(
    profile: HardwareProbeProfile,
    *,
    baseline: Optional[BusPhysicsV2] = None,
) -> Dict[str, Any]:
    """Export Route 2 bus physics parameters and item-by-item diff against `BusPhysicsV2`."""
    bus = baseline if baseline is not None else BusPhysicsV2()
    dram = profile.dram
    l2 = profile.l2
    atomic = profile.atomic
    hw = profile.hardware

    per_cluster_read_gbps = float(dram["per_cluster_read_gbps"])
    aic_read_peak_tbps = float(dram["aic_read_tbps"])
    aiv_read_peak_tbps = float(dram["aiv_read_tbps"])
    read_peak_tbps = max(aic_read_peak_tbps, aiv_read_peak_tbps)
    mix_read_tbps = float(dram["mix_read_tbps"])
    write_peak_tbps = float(dram["write_tbps"])
    rw_mixed_tbps = float(dram["rw_mixed_tbps"])
    l2_single_path_tbps = float(l2["single_path_peak_tbps"])
    l2_aiv_cliff_mib = l2.get("aiv_cliff_mib")
    l2_aic_cliff_mib = l2.get("aic_cliff_mib")
    hot_64b_atomic_ns = float(atomic["hot_64b_ns"])

    # Evaluate BusPhysicsV2 full duplex duration model at equal 256 MiB read + 256 MiB write
    half_aiv = max(1, int(hw["aiv_count"]) // 2)
    half_clusters = max(1, (half_aiv + 1) // 2)
    rw_bytes = 256 << 20
    bus_rw_us = bus.duration(rw_bytes, rw_bytes, half_clusters, half_aiv)
    bus_rw_model_tbps = (2.0 * rw_bytes) / bus_rw_us / 1e6

    baseline_l2_mib = float(ROUTE2_L2_BYTES // (1 << 20))

    diff_vs_bus = {
        "b_r1_per_cluster_read": _diff_item(
            per_cluster_read_gbps, float(bus.b_r1), "GB/s/cluster",
            "unsaturated cluster read slope vs BusPhysicsV2.b_r1",
        ),
        "B_R_aic_peak": _diff_item(
            aic_read_peak_tbps * 1000.0, float(bus.B_R), "GB/s",
            "full AIC read peak vs BusPhysicsV2.B_R",
        ),
        "B_R_aiv_peak": _diff_item(
            aiv_read_peak_tbps * 1000.0, float(bus.B_R), "GB/s",
            "full AIV read peak vs BusPhysicsV2.B_R",
        ),
        "B_R_mix_peak": _diff_item(
            mix_read_tbps * 1000.0, float(bus.B_R), "GB/s",
            "MIX concurrent AIC+AIV read vs BusPhysicsV2.B_R",
        ),
        "B_W_write_peak": _diff_item(
            write_peak_tbps * 1000.0, float(bus.B_W), "GB/s",
            "full AIV write peak vs BusPhysicsV2.B_W",
        ),
        "B_dup_parameter": _diff_item(
            rw_mixed_tbps * 1000.0, float(bus.B_dup), "GB/s",
            "50:50 RW mixed aggregate vs BusPhysicsV2.B_dup parameter",
        ),
        "B_dup_duration_model": _diff_item(
            rw_mixed_tbps * 1000.0, bus_rw_model_tbps * 1000.0, "GB/s",
            f"50:50 RW mixed aggregate vs BusPhysicsV2.duration(256MiB,256MiB,n={half_clusters},m={half_aiv})",
        ),
        "L2_aiv_cliff_mib": _diff_item(
            None if l2_aiv_cliff_mib is None else float(l2_aiv_cliff_mib),
            baseline_l2_mib,
            "MiB",
            "AIV L2 bandwidth drop-off vs route2 nominal L2 capacity",
        ),
        "L2_aic_cliff_mib": _diff_item(
            None if l2_aic_cliff_mib is None else float(l2_aic_cliff_mib),
            baseline_l2_mib,
            "MiB",
            "AIC L2 bandwidth drop-off vs route2 nominal L2 capacity",
        ),
    }

    return {
        "grade": "M",
        "schema_version": profile.schema_version,
        "profile_digest": profile.digest,
        "source": _source_tag(profile, "B1/B2/B4 route2"),
        "per_cluster_read_gbps": per_cluster_read_gbps,
        "read_peak_tbps": read_peak_tbps,
        "aic_read_peak_tbps": aic_read_peak_tbps,
        "aiv_read_peak_tbps": aiv_read_peak_tbps,
        "mix_read_tbps": mix_read_tbps,
        "write_peak_tbps": write_peak_tbps,
        "rw_mixed_tbps": rw_mixed_tbps,
        "l2_single_path_tbps": l2_single_path_tbps,
        "l2_aiv_cliff_mib": l2_aiv_cliff_mib,
        "l2_aic_cliff_mib": l2_aic_cliff_mib,
        "hot_64b_atomic_ns": hot_64b_atomic_ns,
        "bus_physics_v2_candidate": {
            "B_R": round(read_peak_tbps * 1000.0, 4),
            "B_W": round(write_peak_tbps * 1000.0, 4),
            "b_r1": round(per_cluster_read_gbps, 4),
            "B_dup": round(rw_mixed_tbps * 1000.0, 4),
        },
        "diff_vs_bus_physics_v2": diff_vs_bus,
    }


def resolve_hardware_capabilities(
    spec_defaults: Mapping[str, Any],
    measured_profile: Optional[HardwareProbeProfile] = None,
    *,
    default_grade: str = "D",
    default_source: str = "spec_or_knowledge_default",
) -> Dict[str, Any]:
    """Resolve hardware parameters using two-tier precedence:
    1. Material/knowledge defaults (`spec_defaults`, Grade D/S) when no silicon measurement exists.
    2. Field-level override with Grade M measured values from `measured_profile` whenever available.

    Any field not measured (or marked `unsupported_in_sdk`) transparently falls back to
    `spec_defaults` with explicit provenance so planning is never blocked yet never confuses
    defaults with measured silicon facts.
    """
    measured_map: Dict[str, Tuple[Any, str]] = {}
    if measured_profile is not None:
        t1 = to_track1_onchip_bounds(measured_profile)
        r2 = to_route2_bus_params(measured_profile)

        scalar_measured = {
            "dram_read_peak_tbps": (r2["read_peak_tbps"], "B1 dram read peak"),
            "dram_mix_read_tbps": (r2["mix_read_tbps"], "B1c MIX concurrent read"),
            "dram_write_peak_tbps": (r2["write_peak_tbps"], "B1d write peak"),
            "dram_rw_mixed_tbps": (r2["rw_mixed_tbps"], "B1d 50:50 RW mixed"),
            "per_cluster_read_gbps": (r2["per_cluster_read_gbps"], "B1 per-cluster slope"),
            "l2_single_path_tbps": (r2["l2_single_path_tbps"], "B2 L2 single-path peak"),
            "l2_aiv_cliff_mib": (r2["l2_aiv_cliff_mib"], "B2 L2 AIV cliff"),
            "l2_aic_cliff_mib": (r2["l2_aic_cliff_mib"], "B2 L2 AIC cliff"),
            "hot_64b_atomic_ns": (r2["hot_64b_atomic_ns"], "B4 hot 64B atomic"),
            "atomic_independent_gbps": (t1["atomic"]["independent_gbps"], "B4 independent atomic"),
        }
        for k, (val, tag) in scalar_measured.items():
            if val is not None:
                measured_map[k] = (val, _source_tag(measured_profile, tag))

        for route, info in t1["onchip_pipes"].items():
            key = f"onchip:{route}:tbps"
            if info.get("status") == "measured" and info.get("bw_tbps") is not None:
                measured_map[key] = (info["bw_tbps"], info["source"])

        for dtype, info in t1["cube"].items():
            key = f"cube:{dtype.lower()}:tflops"
            if info.get("status") == "measured" and info.get("tflops") is not None:
                measured_map[key] = (info["tflops"], info["source"])

    resolved: Dict[str, Dict[str, Any]] = {}
    all_keys = sorted(set(spec_defaults.keys()) | set(measured_map.keys()))
    override_count = 0
    default_count = 0

    for key in all_keys:
        has_default = key in spec_defaults
        default_val = spec_defaults.get(key)
        if key in measured_map:
            m_val, m_src = measured_map[key]
            pct_diff = None
            if (
                has_default
                and isinstance(default_val, (int, float))
                and not isinstance(default_val, bool)
                and isinstance(m_val, (int, float))
                and not isinstance(m_val, bool)
                and default_val != 0
            ):
                pct_diff = round((float(m_val) - float(default_val)) / float(default_val) * 100.0, 4)
            resolved[key] = {
                "value": m_val,
                "source_tier": "measured_override",
                "grade": "M",
                "source": m_src,
                "default_value": default_val if has_default else None,
                "delta_vs_default_pct": pct_diff,
            }
            override_count += 1
        else:
            resolved[key] = {
                "value": default_val,
                "source_tier": "spec_default",
                "grade": default_grade,
                "source": default_source,
                "default_value": default_val,
                "delta_vs_default_pct": 0.0 if isinstance(default_val, (int, float)) else None,
            }
            default_count += 1

    return {
        "mode": "measured_override" if measured_profile is not None else "spec_default_only",
        "measured_profile_digest": measured_profile.digest if measured_profile is not None else None,
        "override_count": override_count,
        "default_count": default_count,
        "parameters": resolved,
    }
