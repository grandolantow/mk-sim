"""Three-valued physical predicates. An explicit contradiction wins."""


def eligibility(card, features):
    r = card["regime"]
    missing = False
    for field, required in (("require_all", True), ("exclude_any", False)):
        for key, expected in r[field].items():
            value = features.get(key, "unknown")
            if value == "unknown":
                missing = True
            elif type(value) is not bool or (value == expected) != required:
                return "EXCLUDED"
    return r["unknown_action"] if missing else "ELIGIBLE"


def validity(card, environment):
    deps = card["validity_dependencies"]
    for key, expected in deps.items():
        if key not in ("on_dependency_change", "dependency_scope") and environment.get(key) != expected:
            return deps["on_dependency_change"]
    return "CURRENT"
