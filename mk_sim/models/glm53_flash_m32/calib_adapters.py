"""Explicit source boundaries. No implicit archive or benchmark reads."""
from __future__ import annotations

from dataclasses import replace
from math import exp, fsum, hypot, isfinite, log, sqrt
from pathlib import Path
from typing import Any, Mapping, Sequence

from .schema import CalibrationResultV5, HardwareProfileV5, PARAMETER_NAMES
from .roofline_cold_weight import K8_BYTES, W13_BYTES, W2_BYTES


def _positive(x):
    if isinstance(x, bool) or not isfinite(float(x)) or float(x) <= 0:
        raise ValueError("expected positive finite measurement")
    return float(x)


def calibrate_tier0_analytical() -> CalibrationResultV5:
    return CalibrationResultV5("tier0", HardwareProfileV5(cold_bw_tbs=4.),
                               notes=("Spec roof only. No measured graph floor.",))


def calibrate_tier1_hw_probe(probe_json: Mapping | str | Path, *,
                             allow_synthetic_dry_run: bool = False) -> CalibrationResultV5:
    from mk_sim.probes.probe_schema import validate_probe
    if isinstance(probe_json, str) and not probe_json.lstrip().startswith("{"):
        probe_json = Path(probe_json)
    probe = validate_probe(probe_json)
    chosen = probe["values"]
    if not probe["measured"]:
        if allow_synthetic_dry_run is not True:
            raise ValueError("dry-run cannot calibrate silicon")
        return CalibrationResultV5("tier1_synthetic", HardwareProfileV5(**chosen),
                                   notes=("Synthetic schema test only. No hardware observations.",))
    return CalibrationResultV5("tier1", HardwareProfileV5(**chosen), PARAMETER_NAMES[:4],
                               calibration_points=len(PARAMETER_NAMES[:4]), notes=("Card-0 wrapper prior. No multi-rank observation.",))


def jacobian_svd(jacobian: Sequence[Sequence[float]]) -> tuple[tuple[float, ...], float]:
    """Small (<=5 columns) one-sided Jacobi SVD of the data-only log Jacobian."""
    rows = [list(map(float, row)) for row in jacobian]
    n = len(rows[0]) if rows else 0
    if not 1 <= n <= 5 or len(rows) < n or any(len(r) != n for r in rows):
        raise ValueError("underdetermined Jacobian")
    if not all(isfinite(x) for r in rows for x in r):
        raise ValueError("non-finite Jacobian")
    cols = list(zip(*rows))
    for _ in range(64):
        changed = False
        for j in range(n):
            for i in range(j):
                a, b = cols[i], cols[j]
                aa, bb = fsum(x*x for x in a), fsum(y*y for y in b)
                ab = fsum(x*y for x, y in zip(a, b))
                if abs(ab) <= 1e-14 * sqrt(aa * bb):
                    continue
                tau = (bb - aa) / (2 * ab)
                t = (1 if tau >= 0 else -1) / (abs(tau) + hypot(1, tau))
                c = 1 / hypot(1, t)
                cols[i] = tuple(c * (x - t*y) for x, y in zip(a, b))
                cols[j] = tuple(c * (t*x + y) for x, y in zip(a, b))
                changed = True
        if not changed:
            break
    singular = tuple(sorted((hypot(*col) for col in cols), reverse=True))
    if singular[-1] < .05 or singular[0] > 30 * singular[-1]:
        raise ValueError(f"unidentifiable Jacobian, singular values={singular}")
    return singular, singular[0] / singular[-1]


def _log_map(prior: HardwareProfileV5, observations: Mapping[str, list[float]]):
    """Independent lognormal likelihoods and one equal-precision prior per free coordinate.

    Cold union time = bytes / bandwidth, vector boundary = issue + retire,
    and routing spread = max / central service. Thus log sensitivities are
    -1, +1, +1 respectively. Invert the measured sufficient statistics first.
    No prior rows may contribute to the identifiability check.
    """
    active = tuple(k for k, vals in observations.items() if vals)
    jac = []
    fitted = {}
    for k in active:
        vals = observations[k]
        derivative = -1. if k == "cold_bw_tbs" else 1.
        jac.extend([[derivative if p == k else 0. for p in active] for _ in vals])
        values = [getattr(prior, k), *vals]
        fitted[k] = exp(fsum(log(_positive(v)) for v in values) / len(values))
    singular, condition = jacobian_svd(jac)
    return replace(prior, **fitted), active, singular, condition


def calibrate_tier2_va_transfer(va_anchor_dict: Mapping[str, Any]) -> CalibrationResultV5:
    d = va_anchor_dict
    if d.get("provenance", {}).get("zero_mk_traces_used") is False:
        raise ValueError("VA-only transfer excludes MK sources")
    p = d.get("tier2a_physical_priors", {})
    cat = d.get("categories_ms", {})
    prior = HardwareProfileV5(c_eff_l2_ratio=p.get("c_eff_l2_ratio", 1.),
                              t_graph_floor_ms=p.get("t_graph_floor_ms", 0.))
    obs = {"cold_bw_tbs": [], "t_issue_us": [], "kappa_route": []}
    if cat:
        g, m = cat["gemm"], cat["moe"]
        for group, b, t in ((g, "cold_bytes", "total_union_ms"),
                            (m, "w13_cold_bytes", "w13_union_ms"),
                            (m, "w2_cold_bytes", "w2_union_ms")):
            obs["cold_bw_tbs"].append(_positive(group[b]) / 1e9 / _positive(group[t]))
        obs["t_issue_us"].append(_positive(cat["vector_boundary"]["short_vec_mean_per_call_us"]) / 2)
        obs["kappa_route"].append(_positive(m["w13_max_over_mid_imbalance"]))
    else:
        for k in obs:
            if k in d:
                obs[k].append(_positive(d[k]))
    profile, active, singular, cond = _log_map(prior, obs)
    anchor = {}
    if cat and "attention" in cat and "comm" in cat:
        # Transfer service demand, not VA graph span, launch gaps or dispatch skew.
        a, c = cat["attention"], cat["comm"]
        anchor["va"] = dict(
            context=_positive(d["workload"]["context_tokens"]),
            rows=_positive(d["workload"]["bs_per_rank"]),
            state_ms=_positive(a["kda_recurrent_59L_union_ms"]),
            index_ms=_positive(a["li_19L_union_ms"]),
            sfa_ms=_positive(a["sfa_19L_union_ms"]),
            dispatch_us=_positive(c["ep_dispatch_steady_per_layer_us"]),
            combine_ms=_positive(c["ep_combine_75L_union_ms"]),
            vector_ms=_positive(cat["vector_boundary"]["total_union_ms"]))
    return CalibrationResultV5("tier2_va", profile, active, cond, singular,
                               ("L2 and graph floor prior-locked. No MK trace.",), anchor, sum(map(len, obs.values())))


def _mean(value):
    return float(value["mean"] if isinstance(value, Mapping) else value)


def calibrate_tier2_single_mk_trace(bs4_trace_metrics: Mapping[str, Any]) -> CalibrationResultV5:
    """Accept one Arm B BS4 case (04_astra_metrics.cases format), never a grid."""
    d = bs4_trace_metrics
    case = d.get("case", "").lower()
    if (d.get("arm", "B") != "B" or d.get("bs", 4) != 4 or d.get("M", 32) != 32
            or d.get("concurrency", 32) != 32 or "cases" in d or "route_grid" in d
            or any(key in case for key in ("bs1", "bs2", "bs3", "hetero", "single1", "arm_a"))):
        raise ValueError("requires only balanced BS4")
    cp, union = {}, {}
    for name, row in {**d.get("ops", {}), **d.get("w2", {})}.items():
        cp[name] = _mean(row.get("cp", row.get("cp_ms", 0.)))
        union[name] = _mean(row.get("union", row.get("union_ms", cp[name])))
    if not cp and "cp" in d:
        cp = {k: float(v) for k, v in d["cp"].items()}
        union = {**cp, **d.get("observed_union", {})}
    if not cp or any(not isfinite(v) or v < 0 for v in (*cp.values(), *union.values())):
        raise ValueError("expected a finite BS4 operator breakdown")
    weights = {"K8": K8_BYTES, "W13": 75 * 7 * W13_BYTES, "W2": 75 * 7 * W2_BYTES}
    if "W2" not in union:
        union["W2"] = sum(union.get(k, 0.) for k in ("W2_A", "W2_B", "W2_raw"))
    bw = [size / 1e9 / union[f] for f, size in weights.items() if union.get(f)]
    if not bw:
        raise ValueError("no cold weight observations")
    hw, active, singular, cond = _log_map(HardwareProfileV5(), {"cold_bw_tbs": bw})
    # A shared saturation ceiling must serve the fastest observed stream.
    # Slower streams can include vector, pipeline and synchronization time.
    hw = replace(hw, cold_bw_tbs=max(hw.cold_bw_tbs, *bw))
    if "W2" in cp and not all(k in union for k in ("W2_A", "W2_B", "W2_raw")):
        # Only aggregate W2 present: split by the static M128 weight ownership.
        for k, experts in (("W2_A", 73 * 4), ("W2_B", 73 * 3), ("W2_raw", 2 * 7)):
            union[k] = union["W2"] * experts / (75 * 7)
    anchor = {"cp": cp, "union": union}
    notes = []
    if "counter_ms" in d:
        anchor["counter_ms"] = float(d["counter_ms"])
    elif "physical_ms" in d and "physical_bare_ms" in d:
        anchor["counter_ms"] = d["physical_ms"] - d["physical_bare_ms"]
    else:
        notes.append("No paired physical replay. ISO total reported as serial scenario only.")
    if "v24_iso_us" in d:
        anchor["v24_iso_us"] = _positive(d["v24_iso_us"])
    if "t_graph_floor_ms" in d:
        hw = replace(hw, t_graph_floor_ms=float(d["t_graph_floor_ms"]))
    elif "counter_ms" in anchor and "main_graph_ms" in d and "bare" in d:
        if abs(d.get("physical_bare_ms", d["bare"]) - d["bare"]) > 1e-6:
            raise ValueError("bare and physical DAG boundaries differ")
        floor = _positive(d["main_graph_ms"]) - _positive(d["bare"]) - anchor["counter_ms"]
        if floor < 0:
            raise ValueError("inconsistent graph and counter boundaries")
        hw = replace(hw, t_graph_floor_ms=floor)
        notes.append("BS4 residual after exposed counters is a conditional graph floor estimate.")
    if "counter_ms" in anchor and (not isfinite(anchor["counter_ms"]) or anchor["counter_ms"] < 0):
        raise ValueError("invalid exposed ISO")
    return CalibrationResultV5("tier2_mk", hw, active, cond, singular, tuple(notes), anchor, len(bw))


def calibrate_from_tier(tier: str, data=None) -> CalibrationResultV5:
    if tier == "tier0":
        return calibrate_tier0_analytical()
    adapters = {"tier1": calibrate_tier1_hw_probe, "tier2_va": calibrate_tier2_va_transfer,
                "tier2_mk": calibrate_tier2_single_mk_trace}
    if tier not in adapters:
        raise ValueError(f"unknown calibration tier {tier}")
    return adapters[tier](data)
