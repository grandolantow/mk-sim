"""Classify the frozen directional claim before interpreting possible causes."""
import math

from .contracts import load, require

ENDPOINT = {"implementation", "boundary", "timing", "workload", "aggregation", "identity"}


def compare(prior, observation):
    contract = prior.get("endpoint_contract", {})
    if (set(contract) != ENDPOINT or not all(contract.values())
            or observation.get("endpoint_contract") != contract):
        return "ENDPOINT_INCOMPATIBLE", None
    if prior["metric"] == "selected_minus_reference":
        pair = observation.get("delta_us", {})
        if not {"T4-Best", "T4-Small"} <= pair.keys():
            return "INCONCLUSIVE", None
        delta = round(pair["T4-Best"] - pair["T4-Small"], 10)
    else:
        delta = observation.get(prior["metric"])
    if type(delta) not in (int, float) or not math.isfinite(delta):
        return "INCONCLUSIVE", None
    require(prior["predicted_sign"] in (-1, 1) and prior["margin_us"] >= 0, "direction")
    if abs(delta) <= prior["margin_us"]:
        return "INCONCLUSIVE", delta
    return ("CONFIRMED" if delta*prior["predicted_sign"] > 0 else "REFUTED"), delta


def reflect(snapshot, observation):
    prior = snapshot["prediction"]["supplied_historical_prior"]
    state, delta = compare(prior, observation)
    search = prior["metric"] == "selected_minus_reference"
    classes = load("playbook/reasoning_policy.json")["failure_classes"]
    result = dict(classification=state, observed_contrast_us=delta, observed=observation,
                  considered=classes, attribution="UNRESOLVED",
                  strongest_competing_explanation=("负载漂移可能改变真实排序" if search else
                                                   "共享争用也可能产生类似握手的延迟"))
    if state == "REFUTED":
        result.update(failure_class="SELECTION_BIAS" if search else "REGIME_MISMATCH",
                      failed_hypothesis=prior["prediction"], inference="观测方向与历史先验相反，需缩小适用域。")
    else:
        result["inference"] = {"CONFIRMED": "方向一致，仍需排除误差抵消。",
                               "ENDPOINT_INCOMPATIBLE": "端点契约不一致，暂停比较。",
                               "INCONCLUSIVE": "未超过冻结边际或缺少观测。"}[state]
    return result
