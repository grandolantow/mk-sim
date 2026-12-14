"""No plugin loader. Capabilities describe methods independently of adapters."""
from .contracts import canonical, policy, require


def fixture_only(name):
    require(name == "fixture" and policy()["allowed_wheels"] == ["fixture"],
            "fixture only")


def resolve(cards, registry):
    for adapter in registry["adapters"]:
        fixture_only(adapter)
    routes = {}
    for c in cards:
        for slot in c["required_capabilities"]:
            fallback = registry["slots"][slot]["zero_wheel_fallback"]
            require(fallback["output_grade"] in registry["grades"] and
                    fallback["on_insufficient_evidence"] == "REQUEST_PROBE" and
                    all(fallback[k] for k in ("method", "procedure", "required_inputs",
                                              "cannot_establish")), "missing fallback")
            routes[slot] = "fixture" if registry["adapters"] else fallback
    return canonical(cards), routes
