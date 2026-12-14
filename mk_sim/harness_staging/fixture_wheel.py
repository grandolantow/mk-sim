from .contracts import digest, load, require
from .wheel import fixture_only

CASES = {"ep16": "ep16_pass3a", "t4": "track4_small_best"}


def read(case, part):
    require(part in ("problem", "historical_prior",
                     "expected_invariants", "recorded_delta"), "unknown fixture")
    return load(f"fixtures/{CASES[case]}/{part}.json")


def observe(snapshot, freeze_sha256, wheel="fixture"):
    fixture_only(wheel)
    require(snapshot.get("prediction") and digest(snapshot) == freeze_sha256,
            "missing or stale freeze")
    return load(f"fixtures/{CASES[snapshot['episode']]}/observation.json")
