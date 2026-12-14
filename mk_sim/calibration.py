"""Profiling calibration loader and applicator for OpRecord lists."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from mk_sim.schema import CalibrationEntry, CalibrationSpec, OpRecord


def load_calibration_spec(path: str | Path) -> CalibrationSpec:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = [CalibrationEntry(**item) for item in data.get("entries", [])]
    return CalibrationSpec(
        name=data["name"],
        description=data.get("description", ""),
        source=data.get("source", ""),
        measured_va_device_ms=data.get("measured_va_device_ms"),
        measured_va_service_ms=data.get("measured_va_service_ms"),
        measured_mk_device_ms=data.get("measured_mk_device_ms"),
        measured_mk_service_ms=data.get("measured_mk_service_ms"),
        measured_va_gap_ms=data.get("measured_va_gap_ms"),
        first_dispatch_skew_us=float(data.get("first_dispatch_skew_us", 0.0)),
        entries=entries,
    )


def _matches(op: OpRecord, entry: CalibrationEntry) -> bool:
    if entry.layer_kind is not None and op.layer_kind != entry.layer_kind:
        return False
    if entry.target_ops:
        return op.op_name in entry.target_ops
    if entry.target_family is not None:
        return op.family == entry.target_family
    return False


def apply_calibration(ops: list[OpRecord], spec: CalibrationSpec) -> list[OpRecord]:
    """Return a calibrated copy of OpRecords without mutating the input list.

    Key invariant:
    - If `measured_va_gap_ms` is given (e.g., ACL-Graph replay gap 0.219 ms across
      the entire VA graph), per-op `head_us` for non-comm ops is calibrated to
      distribute that real measured gap rather than llm-sim's 3.0 us eager launch
      overhead, avoiding inflated 'launch elimination' savings on graph-captured VA.
    - When an entry overrides a family's total active duration, each matched op's
      active duration and hardware-pool occupancies (AIC/AIV/HBM/COMM) are updated
      consistently with its physical op_role (or explicit PMU occupancy fractions).
    """
    calibrated = [copy.copy(op) for op in ops]

    if spec.measured_va_gap_ms is not None:
        non_comm = [op for op in calibrated if not op.is_comm]
        if non_comm:
            per_op_gap_us = (spec.measured_va_gap_ms * 1000.0) / len(non_comm)
            for op in non_comm:
                op.head_us = per_op_gap_us

    for entry in spec.entries:
        matched = [op for op in calibrated if _matches(op, entry)]
        if not matched:
            continue

        # Compute target exec_us per matched op
        if entry.measured_per_call_us is not None:
            targets_us = [float(entry.measured_per_call_us)] * len(matched)
        elif entry.measured_total_ms is not None:
            total_target_us = float(entry.measured_total_ms) * 1000.0
            # Special case: if calibrating EP dispatch with known first-dispatch arrival skew,
            # place the skew on the first dispatch layer and distribute the steady-state remainder.
            if (
                spec.first_dispatch_skew_us > 0.0
                and len(matched) > 1
                and all(op.op_name in ("dispatch", "dispatch_comp") for op in matched)
                and total_target_us > spec.first_dispatch_skew_us
            ):
                steady_us = total_target_us - spec.first_dispatch_skew_us
                raw_weights = [max(op.exec_us, 1e-6) for op in matched]
                raw_sum = sum(raw_weights)
                targets_us = [steady_us * (w / raw_sum) for w in raw_weights]
                targets_us[0] += spec.first_dispatch_skew_us
            else:
                raw_weights = [max(op.exec_us, 1e-6) for op in matched]
                raw_sum = sum(raw_weights)
                targets_us = [total_target_us * (w / raw_sum) for w in raw_weights]
        else:
            targets_us = [op.exec_us for op in matched]

        for op, target_exec_us in zip(matched, targets_us, strict=True):
            old_exec_us = max(op.exec_us, 1e-9)
            scale = target_exec_us / old_exec_us
            role = entry.op_role or op.op_role
            op.op_role = role
            op.exec_us = target_exec_us
            if entry.head_us is not None:
                op.head_us = float(entry.head_us)

            if role == "COMM":
                op.comm_occ_us = target_exec_us * (entry.comm_frac if entry.comm_frac is not None else 1.0)
                op.comm_us = max(0.0, op.comm_occ_us - op.rtt_us)
                op.aic_occ_us = target_exec_us * (entry.aic_occ_frac or 0.0)
                op.aiv_occ_us = target_exec_us * (entry.aiv_occ_frac or 0.0)
                op.hbm_us = target_exec_us * (entry.hbm_frac or 0.0)
            elif role == "MIX":
                op.aic_occ_us = target_exec_us * (entry.aic_occ_frac if entry.aic_occ_frac is not None else 1.0)
                op.aiv_occ_us = target_exec_us * (entry.aiv_occ_frac if entry.aiv_occ_frac is not None else 1.0)
                op.hbm_us = (
                    target_exec_us * entry.hbm_frac
                    if entry.hbm_frac is not None
                    else min(target_exec_us, op.hbm_us * scale)
                )
                op.comm_occ_us = target_exec_us * (entry.comm_frac or 0.0)
            elif role == "AIC":
                op.aic_occ_us = target_exec_us * (entry.aic_occ_frac if entry.aic_occ_frac is not None else 1.0)
                op.aiv_occ_us = (
                    target_exec_us * entry.aiv_occ_frac
                    if entry.aiv_occ_frac is not None
                    else min(target_exec_us, op.aiv_occ_us * scale)
                )
                op.hbm_us = (
                    target_exec_us * entry.hbm_frac
                    if entry.hbm_frac is not None
                    else min(target_exec_us, op.hbm_us * scale)
                )
                op.comm_occ_us = target_exec_us * (entry.comm_frac or 0.0)
            else:  # AIV
                op.aic_occ_us = target_exec_us * (entry.aic_occ_frac or 0.0)
                op.aiv_occ_us = target_exec_us * (entry.aiv_occ_frac if entry.aiv_occ_frac is not None else 1.0)
                op.hbm_us = (
                    target_exec_us * entry.hbm_frac
                    if entry.hbm_frac is not None
                    else min(target_exec_us, op.hbm_us * scale)
                )
                op.comm_occ_us = target_exec_us * (entry.comm_frac or 0.0)

            op.calibrated = True
            op.calibration_note = entry.note or spec.name

    return calibrated
