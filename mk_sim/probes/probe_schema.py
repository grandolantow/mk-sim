"""Wire contract and reproducible derivation for hw_probe_950dt.json."""
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

SCHEMA = "mk-950dt-light/v1"
POOL_BYTES = 512 << 20
MAX_BYTES = 1_700_000_000
SIZES = (8, 32, 64, 128)  # MiB
STRIPS = (16, 64, 256)  # KiB per reduction row
ROWS = (8, 16, 24, 32)
K1, K2 = 4, 16
REPS = 7


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def _require(condition, msg):
    if not condition:
        raise ValueError(msg)


def _positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def _samples(row, key, count=REPS):
    a = row[key]
    _require(isinstance(a, list) and len(a) == count and all(_positive(x) for x in a), key)
    return a


def _derive(p):
    _require(p["schema_version"] == SCHEMA and p["device"] == "npu:0" and
             p["soc"] == "950DT" and p["pool_bytes"] == POOL_BYTES, "unsupported device/pool")
    _require(type(p["measured"]) is bool and p["mode"] == ("silicon" if p["measured"] else "dry_run"),
             "invalid provenance")
    _require(type(p["peak_bytes"]) is int and POOL_BYTES <= p["peak_bytes"] < MAX_BYTES
             and _positive(p["elapsed_s"]) and p["elapsed_s"] < 55, "budget")
    if p["measured"]:
        _require(type(p["physical_id"]) is int and p["physical_id"] == 0
                 and type(p["visible_count"]) is int and p["visible_count"] == 1
                 and p["golden"] is True and isinstance(p["runtime"], dict)
                 and all(p["runtime"].get(k) for k in ("torch", "torch_npu")), "device proof")
    _require(p["protocol"] == "read_only_ring/ABBA" and
             p["parameter_sources"]["kappa_route"] == "prior only, no collective", "protocol")
    expected = {(size, strip) for size in SIZES for strip in STRIPS}
    rates = []
    for row in p["p1"]:
        key = row["size_mib"], row["strip_kib"]
        _require(key in expected, "duplicate/invalid P1 cell")
        expected.remove(key)
        # Each graph covers every byte of the pool once, including small segments.
        rate = POOL_BYTES / (median(_samples(row, "ring_us")) * 1e6)
        _require(0 < rate <= 4, "impossible sustained HBM rate")
        if key[0] >= 64:
            rates.append(rate)
    _require(not expected, "incomplete P1")
    pair = p["p2"]
    _require(pair["dtype"] in ("bf16", "fp8") and pair["shape"] == [32, 4096, 8192]
             and pair["banks"] == (8 if pair["dtype"] == "bf16" else 16), "P2 geometry")
    hot = _samples(pair, "same_us")
    cold = _samples(pair, "rotating_us")
    ratio = median(c / h for c, h in zip(cold, hot))
    _require(set(p["p3"]) == set(map(str, ROWS)), "incomplete P3")
    for m in ROWS:
        _samples(p["p3"], str(m))
    floor = p["p4"]
    _require([floor["k1"], floor["k2"]] == [K1, K2], "invalid differential")
    short, long = (_samples(floor, key) for key in ("short_us", "long_us"))
    s_wall, l_wall = (_samples(floor, key) for key in ("short_wall_us", "long_wall_us"))
    _samples(floor, "sync_us")
    issue = median((b - a) / (K2 - K1) for a, b in zip(short, long))
    wrapper = median((K2 * a - K1 * b) / (K2 - K1) for a, b in zip(s_wall, l_wall))
    _require(_positive(issue) and _positive(wrapper) and _positive(ratio), "unstable P2/P4")
    # No counter graph or peers in the probe. A ratio below unity gives no warm credit.
    return dict(cold_bw_tbs=median(rates), c_eff_l2_ratio=max(1., ratio),
                t_issue_us=issue, t_graph_floor_ms=wrapper / 1000., kappa_route=1.)


def finalize_probe(p):
    """Seal only complete results. Hash covers the raw samples and the five values."""
    result = dict(p, values=_derive(p))
    return dict(result, source_sha256=digest(result))


def validate_probe(probe_json):
    if isinstance(probe_json, Path):
        probe_json = probe_json.read_text(encoding="utf-8")
    if isinstance(probe_json, str):
        probe_json = json.loads(probe_json)
    if is_dataclass(probe_json):
        probe_json = asdict(probe_json)
    _require(isinstance(probe_json, Mapping), "expected a probe object")
    p = dict(probe_json)
    try:
        checksum = p.pop("source_sha256")
        _require(checksum == digest(p), "probe digest mismatch")
        _require(digest(p["values"]) == digest(_derive(p)), "tier1 parameters do not match samples")
    except (TypeError, KeyError, OverflowError) as exc:
        raise ValueError("malformed probe") from exc
    return dict(p, source_sha256=checksum)


def probe_to_tier1_params(probe_json, *, allow_synthetic_dry_run: bool = False,
                          allow_dry_run: bool = False):
    """Explicit smoke-test opt-in. Keep allow_dry_run for run_blind_validation."""
    p = validate_probe(probe_json)
    _require(p["measured"] or allow_synthetic_dry_run is True or allow_dry_run is True,
             "dry-run cannot calibrate silicon")
    return dict(p["values"])
