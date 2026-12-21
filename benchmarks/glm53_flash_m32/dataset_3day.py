"""Read-only Sim v5 evaluation labels. Never import into prediction/calibration.

All APIs return fresh dictionaries. Times are ms, deltas are after minus before.
Clean graph, replay sensitivities and CP changes have distinct target fields.
Standalone self-test: python -B dataset_3day.py (from this directory).
Record source ids resolve to (repository path, SHA256) through SOURCES.
The metrics source supplies all trace-derived values and op breakdowns.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

_ROOT = None
FIXTURES = {
    "bs4": "342067f3b0e9a2cb1fc6b061f55556caeb22f47aaf2e2dc191f47834e052adf7",
    "labels": "5d3cf4b5f4f3351c7197cb82141164be0737ac72261e8d67220a8f6601a40e8a",
    "panels": "534dc3431bf4f80c359d9ed5e4661e768362c2a7c96adcc8260bd51658b49475",
    "queue": "f00c07b8749b3b0b768332f08bd43ee3a97614ab7e597d3e41d749f03d988802",
    "va": "02a09f5770dcdb7574ca5c97dc1a8b3da0f4f79133fdfc961e679eae1f152f43"
}


def fixture(name):
    path = Path(__file__).resolve().parents[2] / "tests/fixtures" / (name + ".json")
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    _check(hashlib.sha256(raw).hexdigest() == FIXTURES[name], f"SHA256 mismatch: {name}")
    return json.loads(raw)



_TIMES = ("main_graph_ms", "outside_ms", "step_itl_ms")
_LOADS = (32, 24, 16, 8, 12, 5, 1)

# Pin the exact input snapshot, including compressed Day 2 receipts. No discovery
# by newest run, remote fallback, on-disk extraction, or unverified cached labels.
SOURCES = {
    "metrics": (
        "dev_docs/megakernel-performance-model/sim_v5_upgrade_20261221/04_astra_metrics.json",
        "87bde6899b692106053c22dcd79c5b22ebd4f3332aeb75f74b5234355c8dca09",
    ),
    "day1": (
        "dev_docs/megakernel-performance-model/sim_vs_real_archive/2026-12-19_m32_dspark7/calibration_dataset.json",
        "287c6d40b882d01d1fd9f3b9a30e1a22aad4184a044a5bcc3203f399049e1087",
    ),
    "k8": (
        "worktrees/m32-dspark7-bs4/overnight_unified_20261221/card0_u2_receipts.json",
        "245e8a96c2b0a41ce4479e6a0af17635fa4a63f0a72174a551bd8a2e5941804f",
    ),
    "w3": (
        "worktrees/m32-dspark7-bs4/overnight_unified_20261221/wave3a_results.json",
        "c4b9764c2add685105482f9706ea4ab38a8c7400c5dc0a58be2c3a5ac75e89dc",
    ),
    "w4": (
        "worktrees/m32-dspark7-bs4/overnight_unified_20261221/wave4b_results.json",
        "a97995b74c7b4922e66a0ea3bdb2211e50e6320d7b50a4679dc3153f09fa6cb5",
    ),
    "arm_b": (
        "worktrees/m32-dspark7-bs4/overnight_unified_20261221/wave5c_champion_results.json",
        "909b735497bedfc6a820fb468b795807149c7b8b20de64bcee809b8fff097936",
    ),
    "arm_a": (
        "worktrees/m32-dspark7-bs4/overnight_unified_20261221/wave5d_arm_a_and_release.json",
        "300e56fa9971084712e5a523236f280786d2a90b38bb3076cb2f0374c29ea9aa",
    ),
    "origin": (
        "dev_docs/megakernel-performance-model/sim_vs_real_archive/2026-12-21_unified_m32_true_kda_traces/wave4b/server/profile32/0/origin-device0-1883918-d5ff75f0074e40b5a6a876c3d9120926.json",
        "67578368a2ab1d7cb7c5c9b958db1de2fa186e9e7875234b5d12d7ecee03edd7",
    ),
    "plan": (
        "dev_docs/megakernel-performance-model/sim_vs_real_archive/2026-12-21_v4_m32_calibration_archive/true_kda_wave4b/true_kda_sim_summary.json",
        "138e1fb12bb305c04c7a2c53c0fc3ef37b536ca37ff2e560982ecbbc10efd3ff",
    ),
    "k13": (
        "dev_docs/megakernel-performance-model/sim_vs_real_archive/2026-12-21_v4_m32_calibration_archive/outputs/predictions_unified_and_levers.json",
        "7d785ee36de413c73b3182315d84f1e1c73734131d2f71415347bcd84efadd52",
    ),
    "wave4a.tar.gz": (
        "dev_docs/megakernel-performance-model/sim_vs_real_archive/2026-12-20_m32_dspark7_v4_traces/wave4a.tar.gz",
        "3cbc7bb85bd56cd41c402ef0b7948516551cd411f420539f4d693f675e89edea",
    ),
    "wave4d.tar.gz": (
        "dev_docs/megakernel-performance-model/sim_vs_real_archive/2026-12-20_m32_dspark7_v4_traces/wave4d.tar.gz",
        "d9b809da07e6263cac7383069a36114c19cfa151c4dc5d733a00a6a1f4c9e2aa",
    ),
    "wave5_b24.tar.gz": (
        "dev_docs/megakernel-performance-model/sim_vs_real_archive/2026-12-20_m32_dspark7_v4_traces/wave5_b24.tar.gz",
        "088b626235eafcdc10208179bf9d9ef73a417e319ac19174db5e38225ca882a4",
    ),
    "wave5_b32.tar.gz": (
        "dev_docs/megakernel-performance-model/sim_vs_real_archive/2026-12-20_m32_dspark7_v4_traces/wave5_b32.tar.gz",
        "89ac06629e86893dc13aa870158cecd10f776e0d0a1576f01ee6a9d9d83a8a70",
    ),
    "wave5b_w5b_nosampler.tar.gz": (
        "dev_docs/megakernel-performance-model/sim_vs_real_archive/2026-12-20_m32_dspark7_v4_traces/wave5b_w5b_nosampler.tar.gz",
        "4e28edc91934de8178bd8f2bd964a7ae11e9be4e8853346e6b82ae876f417487",
    ),
    "wave5b_w5b_pin.tar.gz": (
        "dev_docs/megakernel-performance-model/sim_vs_real_archive/2026-12-20_m32_dspark7_v4_traces/wave5b_w5b_pin.tar.gz",
        "5c0d53d030c2c5c3cc4e23f02d2f1eab62121a6fb566fb1abb0db025128c7114",
    ),
}

# Public case id -> metric key. Champion is the balanced arm.
_DAY3 = {
    f"{name}_bs{bs}": f"{archive}_BS{bs}"
    for name, archive in (
        ("wave4b", "wave4b"),
        ("wave5c_arm_b", "wave5c_champion"),
        ("wave5c_arm_a", "wave5c_arm_a"),
    )
    for bs in (4, 1)
}
_RECEIPTS = {
    "wave4a_arm_b": ("wave4a.tar.gz", "wave4a/receipts/wave4a_arm_b_balanced_clean.json"),
    "wave4a_arm_a": ("wave4a.tar.gz", "wave4a/arm_a_sealed/receipts/wave4a_arm_a_clean.json"),
    "wave4d_arm_b": ("wave4d.tar.gz", "wave4d/default/receipts/wave4d_arm_b_clean.json"),
    "wave4d_arm_a": ("wave4d.tar.gz", "wave4d/receipts/wave4d_arm_a_clean.json"),
    "wave5_b24": ("wave5_b24.tar.gz", "wave5/run/b24/receipts/wave5_arm_b_clean.json"),
    "wave5_b32": ("wave5_b32.tar.gz", "wave5/run/b32/receipts/wave5_arm_b_clean.json"),
    "wave5b_nosampler": ("wave5b_w5b_nosampler.tar.gz", "wave5b/run/w5b_nosampler/receipts/wave5_arm_b_clean.json"),
    "wave5b_pin": ("wave5b_w5b_pin.tar.gz", "wave5b/run/w5b_pin/receipts/wave5_arm_b_clean.json"),
}


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _same(actual, expected, label):
    _check(math.isclose(actual, expected, rel_tol=0, abs_tol=1e-8),
           f"{label}: {actual} != {expected}")


def _verified(source):
    path, expected = SOURCES[source]
    if _ROOT is None:
        raise ValueError("Full dataset requires an explicit evidence root")
    data = (_ROOT / path).read_bytes()
    _check(hashlib.sha256(data).hexdigest() == expected, f"SHA256 mismatch: {path}")
    return data


def _json(source):
    return json.loads(_verified(source))


def _clean(row, label):
    _check(row["profile"] is False and row["trace"] is False, f"profiled: {label}")
    for key in ("DS7_DIAG_PROBE", "diagnostic_probe", "oom", "oom_count", "pure_eager", "full32_eager"):
        _check(row.get(key, 0) in (0, "0"), f"{label}: {key}")
    times = {key: row[key] for key in _TIMES}
    _check(all(math.isfinite(t) and t > 0 for t in times.values()), label)
    return times


def _day2_times(receipt, case):
    """Match the V4 median of rank medians, including paired outside per rep."""
    times = _clean(receipt, case)
    reps = receipt["clean_reps"]
    _check(len(reps) == 3, case)
    samples = []
    for rep in reps:
        ranks = rep["rank_stats"]
        if isinstance(ranks, dict):
            ranks = list(ranks.values())
        _check(len(ranks) == 8 and {int(r["rank"]) for r in ranks} == set(range(8)), case)
        step = median(float(r["step_median_ms"]) for r in ranks)
        graph = median(float(r["graph_median_ms"]) for r in ranks)
        samples.append((graph, step - graph, step))
    for key, values in zip(_TIMES, zip(*samples)):
        # Some receipts report outside as the difference of final medians.
        value = median(values)
        if key != "outside_ms":
            _same(value, times[key], case + key)
        times[key] = value
    return times


def _day2(include_pin, raw_hashes=None):
    by_archive = defaultdict(dict)
    for case, (archive, member) in _RECEIPTS.items():
        if case != "wave5b_pin" or include_pin:
            by_archive[archive][member] = case
    result = {}
    for archive, members in by_archive.items():
        with tarfile.open(fileobj=io.BytesIO(_verified(archive)), mode="r|gz") as tar:
            for item in tar:
                case = members.get(item.name)
                if case:
                    _check(item.isfile() and case not in result, case)
                    row = _day2_times(json.load(tar.extractfile(item)), case)
                    result[case] = dict(row, source=archive, member=item.name)
                if raw_hashes is not None:
                    path = SOURCES[archive][0] + "!" + item.name
                    if path in raw_hashes:
                        digest = hashlib.sha256(tar.extractfile(item).read()).hexdigest()
                        _check(digest == raw_hashes.pop(path), path)
    _check(len(result) == sum(map(len, by_archive.values())), "missing clean member")
    return result


def load_unified_14_regimes() -> dict:
    """Keyed by (arm, concurrency). groups holds seven cumulative expert ends.

    group_counts holds the seven differences. No synthetic natural routing data.
    """
    result = {}
    for arm, source, brp in (("B", "arm_b", 2), ("A", "arm_a", 0)):
        doc = _json(source)
        clean = (doc["arm_b"] if arm == "B" else doc)["clean"]
        _check(set(clean) == set(map(str, _LOADS)), source)
        for count in _LOADS:
            receipt = clean[str(count)]
            label = f"{source}/clean/{count}"
            row = _clean(receipt, label)
            reps = receipt["reps"]
            _check(len(reps) == 3, label)
            for key in _TIMES:
                _same(row[key], median(r[key] for r in reps), label + key)
            if arm == "B":
                ranks = receipt["groups"]
                ends, = ranks[0]["first"]
                _check(len(ranks) == 8 and all(
                    r["counts_ok"] and r["first"] == [ends] and r["valid_steps"] > 0
                    for r in ranks), label)
                expected_end = count * clean["1"]["group_end"]
                _check(len(ends) == 7 and ends[-1] == receipt["group_end"] == expected_end, label)
                counts = [b - a for a, b in zip([0] + ends, ends)]
                _check(min(counts) >= 0, label)
                row.update(groups=ends, group_counts=counts)
            result[arm, count] = dict(row, arm=arm, brp=brp, concurrency=count, source=source)
    return result


def load_clean_controls(*, include_pin: bool = False) -> dict:
    """13 paired cases keyed by id. Opt in to the clean-only wave5b_pin holdout."""
    return _controls(_json("metrics"), include_pin)


def _controls(metrics, include_pin, raw_hashes=None):
    rows = _day2(include_pin, raw_hashes)
    evidence = _json("w4")["evidence"]
    for name, key in (("wave4b_bs4", "T1_summary32"), ("wave4b_bs1", "U_summary8")):
        rows[name] = dict(_clean(evidence[key], key), source="w4", member=key)
    regimes = load_unified_14_regimes()
    for arm in ("B", "A"):
        for bs in (4, 1):
            regime = regimes[arm, bs * 8]
            name = f"wave5c_arm_{arm.lower()}_bs{bs}"
            rows[name] = {key: regime[key] for key in (*_TIMES, "source")}
    cases = metrics["cases"]
    expected = (set(_RECEIPTS) - {"wave5b_pin"}) | set(_DAY3.values())
    _check(set(cases) == expected, "case coverage")
    for name, row in rows.items():
        if name == "wave5b_pin":
            row.update(bare_dag_ms=None, v24_iso_ms=None, residual_ms=None, trace_count=0)
            continue
        key = _DAY3.get(name, name)
        case = cases[key]
        for field in _TIMES:
            _same(row[field], case[field], name + field)
        traces = [t for t in metrics["traces"] if t["case"] == key]
        _check(len(traces) == case["n"] and
               {t["rank"] for t in traces} == set(range(case["n"])), name)
        bare = mean(t["bare"] for t in traces)
        iso = metrics["counters"][key]["v24_iso_us"]
        residual = row["main_graph_ms"] - bare
        _same(bare, case["bare"], name)
        _same(iso, case["v24_iso_us"], name)
        _same(residual, case["res"], name)
        row.update(bare_dag_ms=bare, v24_iso_ms=iso / 1000, residual_ms=residual,
                   trace_count=len(traces), metrics_case=key)
    return rows


def load_op_breakdowns() -> dict:
    """Return per-class work, union and CP in ms without fitting body labels.

    cases[case][op] is the rank mean. scaling[version][op] contains BS4 and
    BS1 values and ratios. routing_delta[bs][op] is natural minus balanced.
    CP sums to bare, never to clean. Work and union are not additive graph costs.
    """
    metrics = _json("metrics")
    cases = {}
    by_case = defaultdict(list)
    for trace in metrics["traces"]:
        by_case[trace["case"]].append(trace)
    names = set(metrics["cases"]["wave4b_BS4"]["ops"])
    _check(len(names) == 25 and set(by_case) == set(metrics["cases"]), "op coverage")
    fields = ("work", "union", "cp")
    for name, summary in metrics["cases"].items():
        traces = by_case[name]
        _check(len(traces) == summary["n"] and set(summary["ops"]) == names, name)
        for trace in traces:
            _check(set(trace["ops"]) == names, name)
            _same(sum(op["cp"] for op in trace["ops"].values()), trace["bare"], name)
        ops = {}
        for op in sorted(names):
            ops[op] = {}
            for field in fields:
                value = mean(t["ops"][op][field] for t in traces)
                _same(value, summary["ops"][op][field]["mean"], name + op + field)
                ops[op][field] = value
        cases[name] = ops

    scaling = {}
    routing = {}
    for version in ("wave4b", "wave5c_arm_b", "wave5c_arm_a"):
        bs4, bs1 = (_DAY3[f"{version}_bs{bs}"] for bs in (4, 1))
        stored = metrics["scaling"][bs4[:-1]]
        _check(set(stored) == names, version)
        scaling[version] = {}
        for op, values in stored.items():
            # Keep the measurements, exclude the audit's causal hypotheses.
            for field in fields:
                for bs, case in ((4, bs4), (1, bs1)):
                    _same(values[f"{field}_bs{bs}"], cases[case][op][field], op)
            scaling[version][op] = {k: v for k, v in values.items() if k != "hypothesis"}
    for bs in (4, 1):
        a, b = (cases[_DAY3[f"wave5c_arm_{arm}_bs{bs}"]] for arm in ("a", "b"))
        delta = metrics["routing_delta"][str(bs)]
        _check(set(delta["ops"]) == names, "routing coverage")
        for op, values in delta["ops"].items():
            for field in fields:
                _same(a[op][field] - b[op][field], values[field], op + field)
        _same(sum(v["cp"] for v in delta["ops"].values()), delta["bare"], "routing CP")
        _same(delta["bare"] + delta["res"], delta["clean"], "routing residual")
        routing[bs] = delta["ops"]
    public = {archive: name for name, archive in _DAY3.items()}
    return {"cases": {public.get(k, k): v for k, v in cases.items()},
            "scaling": scaling, "routing_delta": routing}


def _cold_k8_delta():
    # Weight the Card-0 panel deltas by actual captured invocation counts.
    variants = _json("k8")["verified_u2_manifest.json"]["variants"]
    probe = variants["k8_hybrid_tn384_v2"]["metrics"]
    panels = Counter()
    for op in _json("origin"):
        if op["op"] == "glm53_10t_k8_panelnz_w8":
            m, k = op["inputs"][0][0]
            n = op["outputs"][0][0][1]
            panels[f"N{n}K{k}/m{m}_0/pressure384"] += 1
    _check(len(panels) == 3, "K8 panel coverage")
    total = 0.0
    for panel, count in panels.items():
        row = probe[panel]
        _same(row["B_us"] - row["A_us"], row["delta_us"], panel)
        total += count * row["delta_us"]
    return total / 1000, dict(panels)


def load_lever_benchmarks() -> dict:
    """Six lever families. KDA_S0 contains two cross-wave graph contrasts.

    Only graph contrasts carry main_graph_delta_ms. A replay or a change in
    critical-path attribution must not be scored as a measured intervention.
    """
    w3 = _json("w3")["evidence"]
    w4 = _json("w4")["evidence"]

    def graph_delta(start, before, end, after):
        left = _clean(start[before], before)["main_graph_ms"]
        right = _clean(end[after], after)["main_graph_ms"]
        return {"before": before, "after": after, "before_ms": left,
                "after_ms": right, "main_graph_delta_ms": right - left}

    k8 = graph_delta(w3, "B0_summary32", w3, "B1_summary32")
    cold, panels = _cold_k8_delta()
    k8.update(kind="clean_graph", sources=["w3", "k8", "origin"],
              pressure384_delta_ms=cold, panel_counts=panels)
    w13 = graph_delta(w4, "T0_summary32", w4, "T1_summary32")
    w13.update(kind="clean_graph", sources=["w4"])

    cases = _json("metrics")["cases"]
    s0 = {"kind": "cross_wave_graph", "sources": ["w3", "w4", "metrics"]}
    for bs, before, after in ((4, "A_summary32", "T1_summary32"), (1, "A_summary8", "U_summary8")):
        row = graph_delta(w3, before, w4, after)
        case = cases[f"wave4b_BS{bs}"]
        _same(row["after_ms"], case["main_graph_ms"], after)
        row["cp_ms"] = case["ops"]["KDA_S0"]["cp"]["mean"]
        s0[f"bs{bs}"] = row
    s0["early_exit_cp_delta_ms"] = s0["bs1"]["cp_ms"] - s0["bs4"]["cp_ms"]

    def shift(family, metric, group="ops"):
        def value(bs):
            return cases[f"wave4b_BS{bs}"][group][family][metric]["mean"]
        return value(1) - value(4)

    handoff = dict(kind="cross_batch_cp", sources=["metrics"],
                   cp_delta_ms=shift("W2", "cp"), union_delta_ms=shift("W2", "union"),
                   w2_b_cp_delta_ms=shift("W2_B", "cp", "w2"),
                   combine_a_cp_delta_ms=shift("Combine_A", "cp"))
    bonus = "bonus_s1_sa_before_combA"
    plan, = (p for p in _json("plan")["plans"]
             if p["queue"] == bonus and p["policy"] == "c24_t6_p17_hi0")
    _check(plan["status"] == "STATIC_VALID" and plan["before_raw"], bonus)
    replay = plan["median_delta_ms"]["BS1"]
    _same(cases["wave4b_BS1"]["main_graph_ms"] + replay, plan["projected_ms"]["BS1"], bonus)
    ranking = _json("k13")["prediction_2_bs4_under_28_5ms"]["single_lever_ranking"]
    shared, = (r for r in ranking if r["id"] == "k13_shared_minus25")
    exposed = shared["dag_exposed_delta_ms"]
    naive = shared["naive_union_delta_ms"]
    hidden = 100 * (1 - exposed / naive)
    _same(hidden, shared["overlap_shrinkage_pct"], "K13 hidden gain")
    return {
        "K8_hybrid_tn384_v2": k8,
        "W13_v4b": w13,
        "KDA_S0": s0,
        "W2_B / Combine_A": handoff,
        bonus: dict(kind="dag_replay", sources=["plan", "metrics"], bs=1,
                    replay_delta_ms=replay, plan_sha256=plan["plan_sha256"]),
        "K13_shared": dict(kind="dag_replay", sources=["k13"], bs=4,
                           intervention=shared["id"], replay_delta_ms=-exposed,
                           naive_union_delta_ms=-naive, hidden_gain_pct=hidden),
    }


def self_test() -> dict:
    """Verify pinned receipts and all 76 underlying raw hashes without extraction."""
    metrics = _json("metrics")
    # Day 1 L1 is a different boundary. Keep it out of the 13 bare DAG controls.
    day1 = _json("day1")
    for name, row in metrics["day1"]["comparisons"].items():
        graph = "pure_v3" if name.startswith("pure_v3") else "baseline_r7"
        clean = day1["silicon"][name]["main_graph_ms"]
        l1 = day1["actual_graph_replay"][graph]["L1_ms"]
        _same(clean - l1, row["gap"], name)

    raw = {t["path"].replace("\\", "/"): t["sha256"] for t in metrics["traces"]}
    _check(len(raw) == len(set(raw.values())) == len(metrics["traces"]) == 76, "trace coverage")
    controls = _controls(metrics, True, raw)
    _check(len(raw) == 48, "Day 2 raw coverage")
    for path, expected in raw.items():
        _check(hashlib.sha256((_ROOT / path).read_bytes()).hexdigest() == expected, path)
    _check(len(controls) == 14 and controls["wave5b_pin"]["trace_count"] == 0, "pin")
    paired = {k for k, v in controls.items() if v["trace_count"]}
    regimes = load_unified_14_regimes()
    levers = load_lever_benchmarks()
    breakdowns = load_op_breakdowns()
    _check(paired == set(breakdowns["cases"]) and len(paired) == 13, "paired controls")
    _check(len(regimes) == 14 and len(levers) == 6, "benchmark coverage")
    return dict(controls=len(paired), clean_only=len(controls) - len(paired),
                regimes=len(regimes), levers=len(levers), traces=len(metrics["traces"]),
                op_classes=len(next(iter(breakdowns["cases"].values()))),
                scaling=len(breakdowns["scaling"]), routing=len(breakdowns["routing_delta"]))


if __name__ == "__main__":
    print("PASS", json.dumps(self_test(), sort_keys=True))
