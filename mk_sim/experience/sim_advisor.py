"""Read-only middleware. Input and result stay separate from all advice."""
import argparse
from collections.abc import Mapping
from dataclasses import is_dataclass
import json
import math

if __package__:
    from .cards import load_cards, mapping, match_cards, number
else:
    from cards import load_cards, mapping, match_cards, number


def _snapshot(context, raw, entrypoint):
    data = mapping(raw) if is_dataclass(raw) or isinstance(raw, Mapping) else {}
    ctx = mapping(context)
    features = mapping(ctx.get("features") or {})
    result = {}
    for source in (data, features, ctx):
        for key in ("workload", "scaling", "op", "lever", "plan", "model", "bench"):
            value = source.get(key)
            if isinstance(value, Mapping) or is_dataclass(value):
                result.update(mapping(value))
        result.update({k: v for k, v in source.items() if v is not None and not (isinstance(v, str) and not v)})
    family = next((result[k] for k in ("op_family", "family", "op_name", "lever", "op")
                   if isinstance(result.get(k), str) and result[k]), "")
    name = family.upper().replace("KDA_S0", "S0")
    for prefix in ("K13_SHARED", "W2_B", "W13", "W2", "K8", "MHC", "S0", "COMBINE_A", "COMBINE_B"):
        if name.startswith(prefix + "_"):
            name = prefix
            break
    result["family"] = name
    if name == "BONUS_S1_SA_BEFORE_COMBA":
        result["family"] = "COMBINE_A"
    result["entrypoint"] = entrypoint
    if result.get("task") == "search_plan":
        result["entrypoint"] = "search_plan"
    concurrency = result.get("concurrency")
    result["bs"] = result.get("target_bs", result.get("bs", {8: 1, 16: 2, 24: 3, 32: 4}.get(concurrency)))
    for key in ("bs", "target_bs", "base_bs"):
        if result.get(key) in ("BS1", "BS2", "BS3", "BS4"):
            result[key] = int(result[key][-1])
    result.setdefault("single1", concurrency == 1)
    result["natural"] = (result.get("natural") is True or result.get("arm") in ("A", "Arm A") or
                         result.get("routing_mode") in ("natural", "arm_a") or result.get("brp") == 0)
    result.setdefault("calibration_tier", result.get("tier"))
    if result.get("calibration_tier") == "tier2_va":
        result["calibration_tier"] = "2A"
    if "main_graph_ms" in data:
        result["main_graph_ms"] = data["main_graph_ms"]
    return result


def _interval(ctx):
    # Only externally frozen, independent, endpoint-matched calibration groups.
    residuals = ctx.get("calibration_residuals_ms", ())
    value = ctx.get("main_graph_ms")
    if (ctx["entrypoint"] != "predict_scaling" or ctx.get("calibration_matched") is not True
            or ctx.get("dependencies_changed") or not number(value)
            or not isinstance(residuals, (list, tuple)) or len(residuals) < 20
            or not all(number(x) for x in residuals)):
        return None
    q = sorted(map(abs, residuals))[math.ceil(.9 * (len(residuals) + 1)) - 1]
    return [max(0, value - q), value + q]


class SimAdvisor:
    def __init__(self, *, playbook=None, top_k=4, domain="glm53_flash_m32", ledger=None):
        self.domain = domain
        self.ledger = ledger
        self.cards = load_cards(domain=domain) if playbook is None else load_cards(playbook)
        self.top_k = min(4, max(1, top_k))

    def _advise(self, context, raw, entrypoint):
        ctx = _snapshot(context, raw, entrypoint)
        domain = ctx.get("model_family", ctx.get("domain", self.domain))
        hits = match_cards(ctx, self.cards, self.top_k) if domain == self.domain else []
        warnings = []
        quarantined = self.ledger.quarantined(self.domain) if self.ledger else set()
        for c in hits:
            level = "INFO" if ctx.get("dependencies_changed") else c["severity"]
            if c["id"] in quarantined:
                level = "INFO"
                c = dict(c, title="[QUARANTINED] " + c["title"])
            warnings.append({"id": c["id"], "severity": level, "title": c["title"],
                             "warning": c["physics_mechanism"], "check": c["actionable_guidance"]})
        return {"raw_prediction": raw, "warnings": warnings, "summary": [w["id"] for w in warnings[:self.top_k]],
                "verification_checks": [w["check"] for w in warnings],
                "confidence_interval_90_ms": _interval(ctx),
                "discount_guidance": ("Revalidate environment before transfer." if ctx.get("dependencies_changed")
                                      else "Verify paired main-graph deltas. Do not discount raw values."
                                      if hits else "No applicable discount.")}

    def advise_prediction(self, context_snapshot, raw_prediction):
        return self._advise(context_snapshot, raw_prediction, "predict_scaling")

    def advise_lever(self, context_snapshot, lever_result):
        return self._advise(context_snapshot, lever_result, "rank_levers")

    def advise_hotswap(self, context_snapshot, card0_delta):
        return self._advise(context_snapshot, card0_delta, "eval_hotswap")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--mode", choices=("prediction", "lever", "hotswap"), default="prediction")
    parser.add_argument("--context", type=json.loads, help="JSON context object")
    parser.add_argument("--raw", type=json.loads, help="JSON result or delta")
    args = parser.parse_args(argv)
    advisor = SimAdvisor()
    if args.demo:
        out = advisor.advise_hotswap({"family": "K8_v2"}, {"delta_ms": -0.1177})
    elif args.context is not None and args.raw is not None:
        out = getattr(advisor, "advise_" + args.mode)(args.context, args.raw)
    else:
        parser.error("supply --demo or --context and --raw")
    print(json.dumps(out, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
