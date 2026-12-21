"""Closed, typed predicate language for the V5 playbook."""
from dataclasses import fields, is_dataclass
import json
import math
from pathlib import Path, PurePosixPath
import re
from collections.abc import Mapping

BOOKS = Path(__file__).with_name("playbooks")
DOMAINS = ("glm53_flash_m32", "ep16", "track4")
OPS = {"eq", "ne", "in", "contains", "gt", "gte", "lt", "lte", "exists"}
LEVEL = {"INFO": 0, "WARN": 1, "ADJUST": 2, "BLOCK": 3}
CATEGORIES = {"roofline_floor", "dag_skew", "card0_bias", "comm_barrier",
              "calibration_trap", "hotswap_boundary", "va_transfer"}
MISSING = object()


def mapping(obj):
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: getattr(obj, f.name) for f in fields(obj)}
    if isinstance(obj, Mapping):
        return dict(obj)
    raise TypeError("expected a mapping or dataclass")


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _require(test, message):
    if not test:
        raise ValueError(message)


def _scalar(v):
    return type(v) in (str, bool) or number(v)


def validate_predicate(node, depth=0):
    _require(type(node) is dict and depth <= 8, "predicate depth/type")
    for key in ("any_of", "all_of"):
        if key in node:
            children = node[key]
            _require(len(node) == 1 and type(children) is list and 0 < len(children) <= 32,
                     "invalid connective")
            for child in children:
                validate_predicate(child, depth + 1)
            return
    op, field = node.get("op"), node.get("field")
    _require(type(op) is str and op in OPS and isinstance(field, str)
             and re.fullmatch(r"[A-Za-z][\w]*(?:\.[A-Za-z][\w]*)*", field), "predicate leaf")
    _require(set(node) == {"field", "op", "value"} or
             (op == "exists" and set(node) == {"field", "op"}), "predicate keys")
    v = node.get("value", True)
    if op == "in":
        _require(type(v) is list and v and all(_scalar(x) for x in v), "in requires list")
    elif op == "exists":
        _require(type(v) is bool, "exists requires boolean")
    elif op in {"gt", "gte", "lt", "lte"}:
        _require(number(v), "numeric comparison")
    else:
        _require(_scalar(v), "invalid scalar")


def _equal(a, b):
    return (type(a) is type(b) or (number(a) and number(b))) and a == b


def _matches(node, ctx):
    for key, fn in (("all_of", all), ("any_of", any)):
        if key in node:
            return fn(_matches(child, ctx) for child in node[key])
    x = ctx
    for name in node["field"].split("."):
        if is_dataclass(x):
            x = mapping(x)
        x = x.get(name, MISSING) if isinstance(x, Mapping) else MISSING
    op, v = node["op"], node.get("value", True)
    if op == "exists":
        return (x is not MISSING and x is not None) == v
    if x is MISSING or x is None:
        return False
    if op == "contains":
        if isinstance(x, str):
            return isinstance(v, str) and v in x
        return isinstance(x, (tuple, list, set, Mapping)) and any(_equal(i, v) for i in x)
    if not _scalar(x):
        return False
    if op == "in":
        return any(_equal(x, i) for i in v)
    if op in ("eq", "ne"):
        return _equal(x, v) == (op == "eq")
    return number(x) and {"gt": x > v, "gte": x >= v, "lt": x < v, "lte": x <= v}[op]


def evaluate_predicate(predicate, context):
    validate_predicate(predicate)
    return _matches(predicate, mapping(context))


def validate_card(card):
    for name in ("id", "title", "physics_mechanism", "actionable_guidance",
                 "falsification_criteria", "regime_scope"):
        _require(isinstance(card.get(name), str) and card[name].strip(), name)
    _require(re.fullmatch(r"EXP-\d{3}", card["id"]), "card id")
    _require(card.get("category") in CATEGORIES and card.get("severity") in LEVEL, "category/severity")
    _require(card.get("status") in {"verified", "provisional", "retired"}, "status")
    _require(number(card.get("confidence")) and 0 <= card["confidence"] <= 1, "confidence")
    validate_predicate(card.get("trigger_conditions"))
    ev = card.get("empirical_evidence")
    _require(type(ev) is list and ev, "missing evidence")
    for ref in ev:
        path = ref.get("path", "")
        _require(path and not PurePosixPath(path).is_absolute() and ".." not in path.split("/")
                 and "\\" not in path and ":" not in path and ref.get("selector")
                 and re.fullmatch("[0-9a-f]{64}", ref.get("sha256", "")), "bad evidence")
    return card


def _unique(pairs):
    d = dict(pairs)
    _require(len(d) == len(pairs), "duplicate JSON key")
    return d


def load_cards(path=None, *, domain="glm53_flash_m32"):
    if path is None:
        _require(domain in DOMAINS, "unknown model family")
        path = BOOKS / (domain + ".jsonl")
    cards = [validate_card(json.loads(line, object_pairs_hook=_unique))
             for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    _require(cards and len({c["id"] for c in cards}) == len(cards), "empty or duplicate card")
    return cards


def match_cards(context, cards=None, top_k=4):
    ctx = mapping(context)
    pool = load_cards() if cards is None else cards
    hits = [c for c in pool if c["status"] != "retired" and _matches(c["trigger_conditions"], ctx)]
    # General BS1 scaling needs both cold floors before secondary overlap advice.
    scaling = ctx.get("entrypoint") == "predict_scaling" and ctx.get("bs") == 1 and not ctx.get("family")
    hits.sort(key=lambda c: (-LEVEL[c["severity"]], -(scaling and c["category"] == "roofline_floor"),
                             -c["confidence"], c["id"]))
    required = {"EXP-001", "EXP-006", "EXP-011"} if scaling else set()
    summary = hits[:max(0, min(top_k, 4))]
    return [c for c in hits if c in summary or c["severity"] == "BLOCK" or c["id"] in required]
