"""Canonical wire format and the small JSON Schema vocabulary used by S0."""
import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4] / "dev_docs/megakernel-performance-model/self-evolving-harness-staging"
BOOK = ROOT / "playbook"


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def policy():
    return load("HARNESS_POLICY.yaml")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def constitution():
    path = ROOT / "constitution/constitution.sha256"
    actual = digest(load("constitution/constitution.json"))
    require(actual == path.read_text().strip(), "constitution changed")
    return actual


def schema(name):
    return load(f"schemas/{name}.schema.json")


def validate(x, spec, path="$"):
    for constraint in spec.get("allOf", []):
        validate(x, constraint, path)
    if "oneOf" in spec:
        count = 0
        for option in spec["oneOf"]:
            try:
                validate(x, option, path)
                count += 1
            except ValueError:
                continue
        require(count == 1, path + " oneOf")
        return
    if "enum" in spec:
        require(any(type(x) is type(v) and x == v for v in spec["enum"]), path)
        return
    types = {"object": (dict,), "array": (list,), "string": (str,),
             "boolean": (bool,), "integer": (int,), "number": (int, float)}
    require(type(x) in types[spec["type"]], path + " type")
    if isinstance(x, dict):
        require(len(x) >= spec.get("minProperties", 0), path)
        require(set(spec.get("required", [])) <= x.keys(), path + " missing field")
        for key, value in x.items():
            if "propertyNames" in spec:
                validate(key, spec["propertyNames"], path)
            child = spec.get("properties", {}).get(key, spec.get("additionalProperties", True))
            require(child is not False, path + "." + key)
            if child is not True:
                validate(value, child, path + "." + key)
    elif isinstance(x, list):
        require(len(x) >= spec["minItems"], path)
        for item in x:
            validate(item, spec["items"], path + "[]")
    elif isinstance(x, str):
        require(len(x.strip()) >= spec["minLength"] and
                re.search(spec.get("pattern", ""), x), path)
    elif type(x) in (int, float):
        require(math.isfinite(x) and x >= spec.get("minimum", -math.inf), path)
