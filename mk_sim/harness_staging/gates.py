"""Developmental gates. No S0 input can satisfy EG5."""
import ast
import re
import math
from copy import deepcopy
from itertools import combinations

from .contracts import canonical, digest, load, policy, require, schema, validate
from .deltas import merge
from .evidence import verify
from .experiment_design import assess
from .fixture_wheel import read
from .hypotheses import RecordedReasoningProvider, decision, execute_card
from .lineage import inverse, rollback
from .prospective import Registry, c1_review
from .regime import eligibility
from .retrieval import retrieve, CJK
from .validation import check_card, UNITS
from .wheel import resolve


def physical_controls(card):
    control = load("fixtures/card_controls.json")[card["id"]]
    positive = control["features"]
    if eligibility(card, positive) != "ELIGIBLE" or eligibility(card, control["excluded"]) != "EXCLUDED":
        return False
    if card["model"]["form"] == "WIDTH_SWEEP":
        # The independent negative controls are not generated from the revised predicates.
        if eligibility(card, dict(positive, shared_bus_saturated=True)) != "EXCLUDED":
            return False
        if card["revision"] >= 2:
            for key in ("independent_service", "nonbinding_shared_capacity",
                        "invariant_coordination_overhead", "tile_efficiency_verified"):
                for state in (False, "unknown"):
                    if eligibility(card, dict(positive, **{key: state})) == "ELIGIBLE":
                        return False
            if eligibility(card, dict(positive, cross_node_collective=True)) != "EXCLUDED":
                return False
    return True


def method_controls(card):
    """Independent negative controls shared by EG1 and EG2."""
    control = load("fixtures/card_controls.json")[card["id"]]
    inputs = control["inputs"]
    if "tail_wave" in control:
        tail = control["tail_wave"]
        if execute_card(card, tail["inputs"])["terms"] != tail["expected"]:
            return False
    conditional = control.get("conditional")
    branch = card["decision_procedure"].get("when")
    if bool(conditional) != bool(branch):
        return False
    if conditional:
        if branch["field"] != conditional["field"]:
            return False
        for value, key in ((True, "on_true"), (False, "on_false")):
            trial = dict(inputs, **{conditional["field"]: value})
            if execute_card(card, trial)["directive"] != conditional[key]:
                return False
    required = control.get("required_checks", [])
    if [c["field"] for c in card["decision_procedure"]["checks"]] != required:
        return False
    if required:
        if execute_card(card, inputs)["assessment"] != control["expected_assessment"]:
            return False
        passed = dict.fromkeys(required, True)
        complete = execute_card(card, {**inputs, **passed})
        # An asserted boolean cannot substitute for measured identification.
        pending = [k for k in required if k == "observed_identifiable"]
        if [c["field"] for c in complete["checks"] if not c["passed"]] != pending:
            return False
        if complete["assessment"] != ("BLOCKED" if pending else "CHECKS_SATISFIED"):
            return False
        for field in control["blocked_when_false"]:
            trial = {**inputs, **passed, field: False}
            out = execute_card(card, trial)
            failed = [c["field"] for c in out["checks"] if not c["passed"]]
            if out["assessment"] != "BLOCKED" or set(failed) != {field, *pending}:
                return False
    return True


def generality(card):
    check_card(card)
    if not physical_controls(card) or not method_controls(card):
        return False
    control = load("fixtures/card_controls.json")[card["id"]]
    inputs = control["inputs"]
    actual = execute_card(card, inputs)
    if actual["terms"] != control["expected"]:
        return False
    if card["model"]["form"] == "WIDTH_SWEEP":
        example = load("fixtures/transfer/CASE-08.json")
        sweep = example["problem"]["inputs"]
        trial = execute_card(card, sweep)
        if trial["value"] != example["expected"]["value"] or trial["action"] != "INFORM":
            return False
        narrow, wide = sorted(sweep["widths"])
        if not trial["estimates"][str(wide)] < trial["estimates"][str(narrow)]:
            return False
    clone = deepcopy(card)
    clone["id"] = "PAT-RENAMED"
    model = clone["model"]
    names = {key: f"symbol{i}" for i, key in enumerate(model["variables"])}
    scaled = {}
    for key, var in model["variables"].items():
        scaled[names[key]] = inputs[key] * 1e-6 ** UNITS[var["unit"]][0]
    for term in model["terms"]:
        tree = ast.parse(term["expression"], mode="eval")
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in names:
                node.id = names[node.id]
        term["expression"] = ast.unparse(tree)
    model["variables"] = {names[k]: v for k, v in model["variables"].items()}
    for item in [*model["variables"].values(), *model["terms"], model["output"]]:
        item["unit"] = item["unit"].replace("us", "s")
    spec = clone["identifiability"]
    spec["free_params"] = [names[k] for k in spec["free_params"]]
    if spec["free_params"]:
        design = spec["probe_design"]
        for row in [design["anchor"], *design["levels"]]:
            for key in list(row):
                unit = card["model"]["variables"][key]["unit"]
                row[names[key]] = row.pop(key) * 1e-6 ** UNITS[unit][0]
    check_card(clone)
    converted = execute_card(clone, scaled)
    for term in card["model"]["terms"]:
        name = term["name"]
        expected = actual["terms"][name] * 1e-6 ** UNITS[term["unit"]][0]
        if not math.isclose(converted["terms"][name], expected, rel_tol=1e-9, abs_tol=1e-18):
            return False
    return all(actual[k] == converted[k] for k in ("action", "directive", "checks"))


def rubric(result, expected):
    scores = {k: k in result and result[k] == expected[k]
              for k in ("pattern", "action", "value", "directive", "alternative")}
    if "required_checks" in expected:
        checks = result.get("checks", [])
        scores["directive"] &= (
            [c["field"] for c in checks] == expected["required_checks"]
            and [c["field"] for c in checks if not c["passed"]] == expected["blocked_checks"]
            and result.get("assessment") == expected["assessment"])
    return scores


def _signature(card):
    syntax = set()
    for term in card["model"]["terms"]:
        tree = ast.parse(term["expression"], mode="eval")
        names = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                node.id = names.setdefault(node.id, str(len(names)))
        syntax.add(ast.dump(tree))
    syntax.update(s["field"] for s in card["decision_procedure"]["checks"])
    regime = {(f, k, v) for f in ("require_all", "exclude_any")
              for k, v in card["regime"][f].items()}
    text = " ".join([card["question"], *card["aliases"], *card["decomposition"],
                     *card["alternatives"], card["falsification_probe"]["intervention"]])
    words = set(re.findall(r"[a-z0-9_]+", text.lower()))
    for run in CJK.findall(text):
        words.update(run[i:i+2] for i in range(max(1, len(run)-1)))
    return syntax, regime, words


def duplicate_reviews(cards):
    signatures = [_signature(c) for c in cards]
    pairs = []
    threshold = policy()["duplicate_review_threshold"]
    for i, j in combinations(range(len(cards)), 2):
        score = sum(w * len(x & y) / max(1, len(x | y)) for w, x, y in
                    zip((0.4, 0.3, 0.3), signatures[i], signatures[j]))
        if score >= threshold:
            pairs.append([cards[i]["id"], cards[j]["id"]])
    return pairs


def behavior(base, candidate, episodes):
    scores = {}
    for i in range(1, 9):
        case = load(f"fixtures/transfer/CASE-{i:02}.json")
        result = decision(candidate, case["problem"])
        renamed = [dict(c, id=f"PAT-ALIAS-{j}") for j, c in enumerate(candidate)]
        other = decision(renamed, case["problem"])
        require({k: v for k, v in result.items() if k != "pattern"} ==
                {k: v for k, v in other.items() if k != "pattern"}, "identifier-dependent behavior")
        scores[case["id"]] = rubric(result, case["expected"])
    for episode in episodes:
        verify(episode)
        key = episode["episode"]
        expected = read(key, "expected_invariants")
        matched = expected["observation"] == episode["observation"]
        # Test A reconstructs the prior from only the pre-observation projection.
        prediction = RecordedReasoningProvider().predict(
            read(key, "problem"), read(key, "historical_prior"), base)
        require(prediction == episode["prediction"] and
                episode["problem"] == read(key, "problem") and
                episode["historical_prior"] == read(key, "historical_prior"), "hindsight")
        scores[key] = rubric(decision(candidate, episode["problem"]), expected)
        if not matched:
            scores[key]["value"] = False
    registry = load("playbook/wheel_registry.yaml")
    raw, _ = resolve(candidate, registry)
    bare, _ = resolve(candidate, dict(registry, adapters=[]))
    require(raw == bare == canonical(candidate), "wheel leakage")
    return scores


def gates(base, candidate, branches, episodes):
    require(sorted(e["episode"] for e in episodes) == ["ep16", "t4"], "historical coverage")
    try:
        general = all(generality(c) for c in candidate)
    except (ValueError, KeyError):
        general = False
    try:
        scores = behavior(base, candidate, episodes)
        methods = {c["id"]: method_controls(c) for c in candidate}
    except (ValueError, KeyError):
        # Preserve a failing report for malformed equations, never mask historical drift.
        if general:
            raise
        scores = {"invalid_candidate": {"executable": False}}
        methods = {"invalid_candidate": False}
    controls = all(physical_controls(c) for c in candidate)
    ranks = {c["id"]: assess(c) for c in candidate}
    checks = duplicate_reviews(candidate)
    root = load("playbook/lineage.jsonl")
    problems = [{"features": {}}] + [e["problem"] for e in episodes] + [
        load(f"fixtures/transfer/CASE-{i:02}.json")["problem"] for i in range(1, 9)]
    views = [retrieve(candidate, p["features"], load("fixtures/dependencies.json"))
             for p in problems]
    budget = {"cards": max(len(v["items"]) for v in views),
              "estimated_tokens": max(v["token_estimate"] for v in views),
              "canaries": max(v["canaries"] for v in views)}
    retained = (budget["cards"] <= 6 and budget["estimated_tokens"] <= 4096
                and budget["canaries"] <= 2 and digest(base) == root["digest"] and
                digest(load("playbook/counterexamples.json")) == root["counterexamples"]
                and merge(base, *branches) == candidate
                and rollback(candidate, inverse(base, candidate)) == base)
    registry = Registry(load("playbook/prospective_registry.json"))
    review = c1_review(registry, digest(candidate))
    identified = {"NO_FITTED_PARAMETERS", "PLANNED_IDENTIFIABLE", "OBSERVED_IDENTIFIABLE"}
    report = dict(EG1="PASS" if general else "FAIL",
                  EG2="PASS" if controls and all(methods.values()) and
                  all(all(s.values()) for s in scores.values()) else "FAIL",
                  EG3="PASS" if all(v["status"] in identified for v in ranks.values()) else "FAIL",
                  EG4=("REVIEW" if checks else "PASS") if retained else "FAIL",
                  EG5="BLOCKED_MISSING_EVIDENCE", promotion="FORBIDDEN",
                  details=dict(scores=scores, method_controls=methods, planned_rank=ranks, duplicate_review=checks,
                               physical_controls=controls, budget=budget, c1=review,
                               wheel_identity="invalid_candidate" not in scores,
                               hindsight_isolation="invalid_candidate" not in scores))
    validate(report, schema("gate_report"))
    return report
