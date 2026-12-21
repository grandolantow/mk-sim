"""Independent review proposals. No admission queue or automatic model edits."""
from hashlib import sha256
import json
from pathlib import Path
import re

from .cards import mapping, number
from .ledger import external_dir


def _value(obj, key):
    if number(obj):
        return obj
    data = mapping(obj)
    if "raw_prediction" in data:
        return _value(data["raw_prediction"], key)
    value = data.get(key)
    if not number(value):
        raise ValueError(f"missing or invalid {key}")
    return value


def record_silicon_observation(pred, observed, context, *, emit=True, state_dir=None):
    """Compare in ms. Only qualified, non-noise observations write review files."""
    ctx = mapping(context)
    ctx = {**(ctx.get("features") or {}), **ctx}
    metric = ctx.get("metric", "main_graph_ms")
    if metric not in ("main_graph_ms", "step_itl_ms", "delta_main_graph_ms", "outside_ms"):
        raise ValueError("unsupported timing boundary")
    a, b = _value(pred, metric), _value(observed, metric)
    residual = b - a
    epsilon = ctx.get("noise_ms", 0.01)
    if not number(epsilon) or epsilon < 0 or not number(residual):
        raise ValueError("invalid residual or noise margin")
    if ctx.get("physics_violation") or ctx.get("missing_dependency") or ctx.get("floor_violation"):
        kind = "physics_gap"
    elif abs(residual) <= epsilon:
        kind = "noise"
    elif ctx.get("calibration_drift") or (ctx.get("reference_drift") and ctx.get("same_sign_runs", 0) >= 3):
        kind = "calibration_drift"
    else:
        kind = "new_experience"

    gates = []
    digest = ctx.get("receipt_sha256", "")
    if not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest):
        gates.append("missing_receipt_hash")
    if ctx.get("endpoint_match") is not True:
        gates.append("unverified_endpoint")
    if not number(pred) and not number(observed):
        before, after = mapping(pred), mapping(observed)
        if "raw_prediction" in before and not number(before["raw_prediction"]):
            before = mapping(before["raw_prediction"])
        for key in ("endpoint_contract", "workload", "metric", "unit", "plan_sha256"):
            if key in before and key in after and before[key] != after[key]:
                gates.append("mismatch_" + key)
        if any(after.get(k) for k in ("fallback", "oom", "nonfinite", "warmup", "pure_eager")):
            gates.append("invalid_receipt")
    if ctx.get("changed_knobs", 1) != 1:
        gates.append("confounded")
    if ctx.get("valid") is not True or any(ctx.get(k) for k in ("fallback", "oom", "nonfinite", "warmup")):
        gates.append("invalid_run")
    if ctx.get("parity_passed") is False or ctx.get("native_elf_sha_changed") is False:
        gates.append("failed_identity_or_parity")
    if kind == "noise":
        gates.append("within_margin")
    row = dict(classification=kind, metric=metric, predicted_ms=a, observed_ms=b,
               residual_ms=residual, noise_ms=epsilon, gates=gates, receipt_sha256=digest,
               status="blocked" if gates else "review_required", auto_apply=False,
               family=ctx.get("family", ""), ticket=ctx.get("ticket_id"))
    if not gates and emit and state_dir is not None:
        proposals = external_dir(state_dir) / "proposals"
        payload = json.dumps(row, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
        name = sha256(payload.encode()).hexdigest() + ".jsonl"
        proposals.mkdir(exist_ok=True)
        if proposals.is_symlink() or proposals.resolve() != proposals:
            raise ValueError("unsafe proposals directory")
        path = proposals / name
        try:
            with path.open("xb") as f:
                f.write(payload.encode())
        except FileExistsError:
            if path.is_symlink() or path.read_bytes() != payload.encode():
                raise ValueError("proposal conflict")
        row["proposal"] = name
    return row
