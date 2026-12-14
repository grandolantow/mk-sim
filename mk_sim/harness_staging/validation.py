"""Interpret a bounded math grammar without executing Python code."""
import ast
import math
import operator
from fractions import Fraction
import re

from .contracts import digest, load, require, schema, validate

LEAK = re.compile(
    r"(?i)(?:[a-f0-9]{8,}|(?:\d{1,3}\.){3}\d{1,3}|remote[-_ ]?\d+|"
    r"ep[-_ ]?\d+|track[-_ ]?\d+|pass[-_ ]?\d+|t4[-_ ]?(small|best)|"
    r"\b(?:a[356]|tp\d+|npu\d+)\b|(?:host|machine|node|gpu)[-_ ]?\d+|"
    r"\.(?:py|sh|ps1|cpp|json|yaml)\b|[\\:]\\|(?:^|\s)/\w|"
    r"all[_ -]?(?:reduce|to[_ -]?all)|matmul|rmsnorm|flashattention|"
    r"deepseek|swiglu|torch\.|aclnn|moe_dispatch|softmax|compressor|"
    r"(?:plan|machine|op|script)[_-](?:id|hash|name)|[a-z]:[/\\]|"
    r"(?:^|\s)(?:\.\.?/|~/)|\b(?:server|worker)[-_]\d+)")
UNITS = {"us": (1, 0), "s": (1, 0), "B": (0, 1), "1": (0, 0),
         "B/us": (-1, 1), "B/s": (-1, 1)}


def lint(value):
    if isinstance(value, dict):
        for key, item in value.items():
            lint(key)
            lint(item)
    elif isinstance(value, list):
        for item in value:
            lint(item)
    elif isinstance(value, str):
        require(not LEAK.search(value), "non-general identifier: " + value)


UNITS.update({"us2": (2, 0), "s2": (2, 0), "us/B": (1, -1), "s/B": (1, -1),
              "KiB": (0, 1), "MiB": (0, 1)})
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv}
FUNCS = {"min": min, "max": max, "ceil": math.ceil, "floor": math.floor, "abs": abs}


def _interpret(expression, variables, dimensional):
    require(len(expression) <= 512 and "#" not in expression, "non-math content")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError("invalid expression") from exc
    require(sum(1 for _ in ast.walk(tree)) <= 96, "expression size")

    def visit(node):
        if isinstance(node, ast.Name):
            require(node.id in variables and not node.id.startswith("_"), "unknown symbol")
            value = variables[node.id]
            require(dimensional or (type(value) in (float, int, Fraction) and math.isfinite(value)),
                    "invalid binding")
            return value
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            require(math.isfinite(node.value), "literal")
            if not dimensional:
                return node.value
            return None if node.value == 0 else (0, 0)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            x = visit(node.operand)
            return x if dimensional else -x
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            a, b = visit(node.left), visit(node.right)
            if not dimensional:
                return OPS[type(node.op)](a, b)
            if isinstance(node.op, (ast.Add, ast.Sub)):
                require(a == b or None in (a, b), "incompatible sum")
                return a or b
            if isinstance(node.op, (ast.Mult, ast.Div)) and a and b:
                sign = 1 if isinstance(node.op, ast.Mult) else -1
                return tuple(u + sign * v for u, v in zip(a, b))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            fn = node.func.id
            require(fn in FUNCS and (len(node.args) >= 2 if fn in ("min", "max")
                                     else len(node.args) == 1), "function or arity")
            args = [visit(child) for child in node.args]
            if not dimensional:
                return FUNCS[fn](*args)
            dims = set(args) - {None}
            require(len(dims) <= 1, "incompatible extrema")
            result = next(iter(dims), None)
            require(fn not in ("ceil", "floor") or result in (None, (0, 0)), "rounding units")
            return result
        raise ValueError("forbidden math syntax")
    return visit(tree.body)


def dimension(expression, variables):
    return _interpret(expression, variables, True)


def evaluate(expression, bindings):
    try:
        result = _interpret(expression, bindings, False)
        require(math.isfinite(result), "non-finite result")
        return result
    except ArithmeticError as exc:
        raise ValueError("arithmetic domain") from exc


def check_procedure(card):
    """Use the admission schema at runtime, including the unselected branch."""
    spec = schema("modeling_pattern")
    validate(card["decision_procedure"], spec["properties"]["decision_procedure"])
    for rule in spec["allOf"]:
        validate(card, rule)


def observation_digest(card, source_ref, probe_rows):
    """Seal the measured sensitivity rows to this exact model and review scope."""
    return digest(dict(source_ref=source_ref, probe_rows=probe_rows, card_id=card["id"],
                       revision=card["revision"], scope=card.get("verified_scope"),
                       model=card["model"], design=card["identifiability"],
                       dependencies=card["validity_dependencies"]))


def verified_probe_rows(card, evidence):
    """A caller-supplied hash alone never establishes provenance."""
    if not isinstance(evidence, dict):
        return None
    ref = evidence.get("source_ref")
    if not isinstance(ref, str):
        return None
    record = load("playbook/evidence_registry.json").get(ref, {})
    if (record.get("type") != "PROSPECTIVE_VALIDATION" or record.get("stance") != "SUPPORTS"
            or record.get("endpoint_scope") != card.get("verified_scope")):
        return None
    rows = evidence.get("probe_rows")
    width = len(card["identifiability"]["free_params"])
    if not isinstance(rows, list) or not rows or not all(
            isinstance(row, list) and len(row) == width and
            all(type(v) in (int, float) and math.isfinite(v) for v in row) for row in rows):
        return None
    seal = observation_digest(card, ref, rows)
    if seal == evidence.get("observation_sha256") == record.get("observation_sha256"):
        return rows
    return None


def check_card(card):
    validate(card, schema("modeling_pattern"))
    lint(card)
    require(set(card["evidence_refs"]) <= load("playbook/evidence_registry.json").keys(),
            "unresolved evidence")
    model = card["model"]
    variables = model["variables"]
    require(all(k.isascii() and k.isidentifier() and k not in FUNCS and not k.startswith("_") and v["unit"] in UNITS
                for k, v in variables.items()), "variable contract")
    require(card["decision_authority"] != "DEFAULT", "empirical default forbidden")
    if card["decision_authority"] == "RECOMMEND":
        require(card.get("verified_scope") in ("LOCAL_PROBE", "END_TO_END"), "missing scope")
    require(card["kind"] == "model" or card["decision_procedure"]["checks"], "empty procedure")
    terms = model["terms"]
    require(terms or model["form"] == "CHECKLIST", "missing equation")
    require(len({t["name"] for t in terms}) == len(terms), "duplicate terms")
    if terms:
        require(model["output"] == dict(quantity=terms[0]["name"], unit=terms[0]["unit"]),
                "output contract")
    dims = {k: UNITS[v["unit"]] for k, v in variables.items()}
    for term in terms:
        require(term["unit"] in UNITS and
                dimension(term["expression"], dims) == UNITS[term["unit"]], "output dimension")
