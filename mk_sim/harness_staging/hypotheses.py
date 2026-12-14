"""Execute declared terms and checklists with bounded, offline authority."""
from typing import Protocol

from .contracts import digest, load, require
from .experiment_design import assess
from .fixture_wheel import read
from .retrieval import retrieve
from .validation import check_procedure, evaluate


class ReasoningProvider(Protocol):
    def predict(self, problem, prior, cards): ...
    def propose(self, episode): ...


class RecordedReasoningProvider:
    def predict(self, problem, prior, cards):
        return {"grade": "RETROSPECTIVE_RECONSTRUCTION", "claim": prior["prediction"],
                "supplied_historical_prior": prior, "v0_playbook_decision": decision(cards, problem),
                "baseline": digest(cards)}

    def propose(self, episode):
        if episode["reflection"]["classification"] != "REFUTED":
            return None
        return read(episode["episode"], "recorded_delta")


def terms(model, inputs):
    return {t["name"]: evaluate(t["expression"], inputs) for t in model["terms"]}


def execute_card(card, inputs, *, requested_action=None):
    """Evaluate an eligible card. Only the outer decision route may select a card."""
    authority = card["decision_authority"]
    require(authority in ("INFORM", "REQUEST_CHECK", "RECOMMEND"), "forbidden authority")
    require(requested_action in (None, authority), "action exceeds authority")
    check_procedure(card)
    proc, model = card["decision_procedure"], card["model"]
    condition = proc.get("when", {})
    directive = (condition["directive"] if condition and inputs.get(condition["field"]) is True
                 else proc["directive"])
    result = dict(pattern=card["id"], action=authority, directive=directive, value=None,
                  probe=card["falsification_probe"]["intervention"],
                  alternative=card["alternatives"][0], terms={}, checks=[])
    if authority == "RECOMMEND":
        scope = card.get("verified_scope")
        require(not card.get("fresh_evidence_required"), "fresh prospective review required")
        require(scope in ("LOCAL_PROBE", "END_TO_END"), "unverified recommendation")
        result.update(verified_scope=scope, reversible=True)
        if scope == "LOCAL_PROBE":
            result["caveat"] = "仅局部探针有效，整图耦合、共享争用与 ITL 收益仍需复核。"
    facts = dict(inputs)
    if card["identifiability"]["free_params"]:
        identification = assess(card, observed_evidence=inputs.get("observed_evidence"))
        result["identifiability"] = identification
        facts["observed_identifiable"] = identification["status"] == "OBSERVED_IDENTIFIABLE"
    for check in proc["checks"]:
        passed = facts.get(check["field"]) is True
        result["checks"].append(dict(field=check["field"], passed=passed,
                                     instruction=check["instruction"]))
    if proc["checks"]:
        result["outstanding"] = [s["instruction"] for s in result["checks"] if not s["passed"]]
        result["assessment"] = "BLOCKED" if result["outstanding"] else "CHECKS_SATISFIED"
    missing = sorted(model["variables"].keys() - inputs.keys())
    if authority == "RECOMMEND":
        reason = None
        if card["identifiability"]["free_params"] and not facts["observed_identifiable"]:
            reason = "ATTRIBUTABLE_OBSERVED_IDENTIFICATION_REQUIRED"
        elif result.get("outstanding") or missing:
            reason = "INCOMPLETE_CHECKS_OR_BINDINGS"
        if reason:
            result.update(action="REQUEST_CHECK", directive="REQUEST_EVIDENCE",
                          interpretation="DIAGNOSTIC_ONLY", reason=reason)
            for key in ("verified_scope", "reversible", "caveat"):
                result.pop(key, None)
    if missing:
        result["missing"] = missing
        result["action"] = "REQUEST_EVIDENCE" if authority == "INFORM" else "REQUEST_CHECK"
        return result
    result["terms"] = terms(model, inputs)
    if result.get("interpretation") == "DIAGNOSTIC_ONLY":
        return result
    if result["terms"] and result.get("identifiability", {}).get("status") in (
            "UNIDENTIFIED", "ILL_CONDITIONED"):
        result.update(action="REQUEST_CHECK", interpretation="DIAGNOSTIC_ONLY")
        return result
    quantity = model["output"]["quantity"]
    result["value"] = result["terms"].get(quantity)
    if model["form"] == "WIDTH_SWEEP" and "widths" in inputs:
        # Bind physical lanes for each trial. All timing math lives in the card.
        curve = {}
        for width in inputs["widths"]:
            require(type(width) is int and width > 0, "invalid width")
            bound = dict(inputs, workers=min(width, inputs["workers"]))
            curve[width] = terms(model, bound)[quantity]
        require(curve, "empty sweep")
        result["estimates"] = {str(k): v for k, v in curve.items()}
        result["value"] = min(curve, key=curve.get)
        result["interpretation"] = "ESTIMATED_MINIMUM_ONLY"
    return result


def decision(cards, problem, environment=None):
    if environment is None:
        environment = load("fixtures/dependencies.json")
    view = retrieve(cards, problem["features"], environment, history=problem.get("history", []),
                    query=problem.get("query", ""))
    if not view["items"]:
        return {"action": "REQUEST_EVIDENCE", "missing": sorted(view["request_evidence"]),
                "escape": load("playbook/reasoning_policy.json")["escape"]}
    item = view["items"][0]
    if item["validity"] != "CURRENT":
        return {"action": "REVALIDATION_REQUIRED", "pattern": item["id"]}
    card = next(c for c in cards if c["id"] == item["id"])
    return execute_card(card, problem["inputs"])
