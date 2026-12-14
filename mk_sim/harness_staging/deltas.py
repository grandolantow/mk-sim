"""Compose proposed cards, narrowings, guardrail changes and assumption appends."""
from copy import deepcopy

from .contracts import digest, require, schema, validate
from .validation import check_card


def curate(episode, base):
    from .hypotheses import RecordedReasoningProvider
    from .evidence import verify
    from .reflection import reflect
    verify(episode)
    require(episode["prediction"]["baseline"] == digest(base), "prediction baseline")
    episode = dict(episode, reflection=reflect(episode, episode["observation"]))
    record = RecordedReasoningProvider().propose(episode)
    if record is None:
        return {"base": digest(base), "operations": []}
    card = record["card"]
    operations = [
        dict(op="ADD_CARD", target=card["id"], value=card),
        dict(op="APPEND_ASSUMPTION", target="PAT-HYBRID-SILICON-TOPO-SIM-COMB",
             value=record["assumption"])]
    if "narrow" in record:
        operations.append(dict(op="NARROW_REGIME", target="PAT-LINEAR-STRIPING",
                               value=record["narrow"]))
    return {"base": digest(base), "operations": operations}


def merge(base, *branches):
    parent = digest(base)
    original = {c["id"]: c for c in base}
    require(len(original) == len(base), "duplicate parent")
    additions, appends, revisions = {}, {}, {}
    for branch in branches:
        require(branch["base"] == parent, "stale branch")
        for op in branch["operations"]:
            validate(op, schema("delta"))
            target, value = op["target"], op["value"]
            if op["op"] == "ADD_CARD":
                require(target == value["id"] and target not in original and
                        value["revision"] == 1 and value["deployment_status"] == "PROPOSED"
                        and value["decision_authority"] in ("INFORM", "REQUEST_CHECK")
                        and value["scientific_maturity"] == "HYPOTHESIS", "unsafe addition")
                require(additions.setdefault(target, value) == value, "conflicting additions")
            elif op["op"] == "APPEND_ASSUMPTION":
                require(target in original, "missing target")
                require(value not in original[target]["model"]["assumptions"], "no-op")
                appends.setdefault(target, set()).add(value)
            else:
                require(target in original and revisions.setdefault(target, op) == op,
                        "missing target or conflicting revision")
    cards = deepcopy(original)
    for key, op in revisions.items():
        card, value = cards[key], op["value"]
        if op["op"] == "NARROW_REGIME":
            r = card["regime"]
            for field in ("require_all", "exclude_any"):
                require(r[field].items() <= value[field].items(), "regime widened")
            require(any(len(value[f]) > len(r[f]) for f in ("require_all", "exclude_any")),
                    "no narrowing")
            require(not (value["require_all"].items() & value["exclude_any"].items()),
                    "contradictory predicates")
            r.update(deepcopy(value))
        else:
            card.update(decision_authority="REQUEST_CHECK",
                        deployment_status="ARCHIVED" if op["op"] == "QUARANTINE" else "SHADOW")
            card.pop("verified_scope", None)
            card["decision_procedure"]["directive"] = "REQUEST_EVIDENCE"
            card["decision_procedure"].pop("when", None)
            card["fresh_evidence_required"] = True
        card["revision"] += 1
    for key, values in appends.items():
        cards[key]["revision"] += 1
        cards[key]["model"]["assumptions"].extend(sorted(values))
    for key in sorted(additions):
        cards[key] = deepcopy(additions[key])
    for key in set(appends) | set(additions) | set(revisions):
        check_card(cards[key])
    return list(cards.values())
