"""Initial context only. Full cards stay addressable outside this projection."""
import math
import re
from collections import defaultdict
from copy import deepcopy

from .contracts import canonical, policy, load, require
from .regime import eligibility, validity

CJK = re.compile(r"[\u3400-\u9fff]+")


def cjk_aware_token_estimate(value):
    """Fallback heuristic, not provider tokenization. Count CJK by character."""
    text = value if isinstance(value, str) else canonical(value).decode()
    rest = CJK.sub("", text)
    words = re.findall(r"[A-Za-z0-9]+|[^\s]", rest)
    return len(text) - len(rest) + sum(math.ceil(len(word)/4) for word in words)


def canary_review(unsuccessful, outcomes, severe_l0=False):
    cfg = policy()
    harmful, window = map(int, cfg["harmful_quarantine_ratio"].split("/"))
    if severe_l0 or (len(outcomes) >= window and outcomes[-window:].count("HARMFUL") >= harmful):
        return "QUARANTINE"
    return "REVIEW" if unsuccessful >= cfg["canary_review_hits"] else "CONTINUE"


def encounters(history):
    """One feedback record per eligible independent decision, in encounter order."""
    seen = set()
    for event in history:
        key = (event["card_id"], event["episode_id"])
        if event.get("eligible") and event.get("feedback") and key not in seen:
            seen.add(key)
            yield event


def archive_lru(cards, last_used):
    """Only co-eligible candidates with an explicit incompatible assumption compete."""
    result = deepcopy(cards)
    groups = defaultdict(list)
    for c in result:
        if c["deployment_status"] == "CANARY":
            for conflict in c["regime"]["conflicts_with"]:
                groups[conflict].append(c)
    limit = policy()["max_canary_per_conflict_group"]
    for group in groups.values():
        active = [c for c in group if c["deployment_status"] == "CANARY"]
        active.sort(key=lambda c: last_used.get(c["id"], -1))
        for c in active[:-limit]:
            c["deployment_status"] = "ARCHIVED"
    return result


def retrieve(cards, features, environment=None, score=None, last_used=None, history=(), query=""):
    space = load("playbook/regime_map.json")
    for k, v in features.items():
        require(k in space["features"] and (type(v) is bool or v == "unknown"), "invalid feature")
    limits = policy()
    eligible, missing, topics = [], set(), set()
    for card in cards:
        if card["deployment_status"] == "ARCHIVED":
            continue
        state = eligibility(card, features)
        if state == "ELIGIBLE":
            eligible.append(card)
        elif state == "REQUEST_EVIDENCE":
            r = card["regime"]
            missing.update(k for k in (*r["require_all"], *r["exclude_any"])
                           if features.get(k, "unknown") == "unknown")
    recent = dict(last_used or {})
    feedback = defaultdict(list)
    for index, event in enumerate(encounters(history)):
        recent[event["card_id"]] = index
        feedback[event["card_id"]].append(event["feedback"])
    pool = [c for c in archive_lru(eligible, recent) if c["deployment_status"] != "ARCHIVED"]
    view = dict(items=[], warnings=[], request_evidence={}, canaries=0,
                token_estimate=0, estimator="CJK_HEURISTIC")
    budget = limits["initial_token_budget"]

    def fits():
        # Reserve space for the final estimate field itself.
        view["token_estimate"] = budget
        return cjk_aware_token_estimate(view) <= budget

    def ranking(c):
        relevance = score(c) if score else sum(a.casefold() in query.casefold() for a in c["aliases"])
        return (relevance, c["regime"]["topic_group"] not in topics,
                c["decision_procedure"]["priority"], recent.get(c["id"], -1))

    while pool and len(view["items"]) < limits["max_cards_per_task"]:
        c = max(pool, key=ranking)
        pool.remove(c)
        canary = c["deployment_status"] == "CANARY"
        if c["deployment_status"] == "ARCHIVED" or (canary and view["canaries"] >= limits["max_canary_per_task"]):
            continue
        item = {k: c[k] for k in ("id", "revision", "question", "decision_authority", "aliases")}
        item["validity"] = validity(c, environment or {})
        warnings = []
        if item["validity"] != "CURRENT":
            item["decision_authority"] = "INFORM"
            warnings.append(c["id"] + " 依赖变化，暂停定量使用")
        if canary:
            outcomes = feedback[c["id"]]
            status = canary_review(sum(x != "SUCCESS" for x in outcomes), outcomes,
                                   "SEVERE_L0" in outcomes)
            if status != "CONTINUE":
                warnings.append(c["id"] + " " + status)
            if status == "QUARANTINE":
                view["warnings"].extend(warnings)
                if not fits():
                    del view["warnings"][-len(warnings):]
                continue
        view["warnings"].extend(warnings)
        view["items"].append(item)
        view["canaries"] += canary
        if fits():
            topics.add(c["regime"]["topic_group"])
        else:
            view["items"].pop()
            view["canaries"] -= canary
            if warnings:
                del view["warnings"][-len(warnings):]
    for key in sorted(missing):
        view["request_evidence"][key] = space["recognition"][key]["next_probe"]
        if not fits():
            del view["request_evidence"][key]
    require(fits(), "initial projection exceeds budget")
    view["token_estimate"] = cjk_aware_token_estimate(view)
    return view
