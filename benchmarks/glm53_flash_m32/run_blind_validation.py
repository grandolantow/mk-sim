"""Local evaluation only. Run from simulator/mk-sim with python -B -m
benchmarks.glm53_flash_m32.run_blind_validation
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from mk_sim.replay.trace_loader import graph_ticks
from . import _find_workspace_root, va_calib_fixture
from mk_sim.models.glm53_flash_m32.calib_adapters import (
    calibrate_tier0_analytical, calibrate_tier1_hw_probe,
    calibrate_tier2_single_mk_trace, calibrate_tier2_va_transfer,
)
from mk_sim.models.glm53_flash_m32.counter_launch_floor import replay_counters
from mk_sim.models.glm53_flash_m32.roofline_cold_weight import K8_PANELS, classify_op
from mk_sim.models.glm53_flash_m32.v5_physics_engine import V5PhysicsSimulator
from mk_sim.probes.probe_schema import probe_to_tier1_params
from mk_sim.models.glm53_flash_m32.schema import LABELS, PARAMETER_NAMES, REGIMES
from . import dataset_3day as ds
from .va_calib_fixture import load_va_profiling_anchor

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parents[1] / "mk_sim"
ARCHIVE = Path("dev_docs/megakernel-performance-model/sim_vs_real_archive")
DAY3 = ARCHIVE / "2026-12-21_unified_m32_true_kda_traces"
BONUS = "bonus_s1_sa_before_combA"
BS4 = "wave5c_champion_BS4"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.] * len(order)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and values[order[start]] == values[order[stop]]:
            stop += 1
        for i in order[start:stop]:
            result[i] = (start + stop + 1) / 2
        start = stop
    return result


def spearman(x, y):
    a, b = ranks(x), ranks(y)
    ma, mb = mean(a), mean(b)
    cov = sum((u - ma) * (v - mb) for u, v in zip(a, b, strict=True))
    norm = math.sqrt(sum((u - ma)**2 for u in a) * sum((v - mb)**2 for v in b))
    return cov / norm if norm else None


def point(name, predicted, actual):
    return dict(name=name, pred=predicted, actual=actual, error=predicted - actual)


def score(rows):
    return dict(n=len(rows), mae=mean(abs(r["error"]) for r in rows),
                rho=spearman([r["pred"] for r in rows], [r["actual"] for r in rows]),
                rows=rows)


def gate(result, **checks):
    result.update(checks=checks, verdict="PASS" if all(checks.values()) else "MISS")
    return result


def key(arm, n):
    return f"{arm}/{LABELS[n]}"


def grid(sim):
    rows = sim.predict_all_regimes()
    result = {key(p.arm, p.concurrency): p for p in rows}
    if len(rows) != 14 or len(result) != 14:
        raise ValueError("incomplete regime grid")
    return result


def evaluate(pred, labels, arms=("B", "A"), counts=REGIMES):
    return score([point(key(a, n), pred[key(a, n)].main_graph_ms, labels[a, n]["main_graph_ms"])
                  for a in arms for n in counts])


def bs4_input():
    """Exactly one workload point. Do not pass a grid, residuals or outside times."""
    metrics = ds._json("metrics")
    row = metrics["cases"][BS4]
    anchor = {k: row[k] for k in ("main_graph_ms", "bare", "ops", "w2", "v24_iso_us")}
    replays = []
    for trace in metrics["traces"]:
        if trace["case"] == BS4:
            root = ds._ROOT / DAY3 / "wave5c_champion/profile32" / str(trace["rank"])
            graph, us = graph_ticks(root, trace["sha256"])
            replay = replay_counters(graph, us)
            ds._same(replay.bare_ms, trace["bare"], "BS4 replay boundary")
            replays.append(replay)
    if len(replays) != 8:
        raise ValueError("missing BS4 rank")
    return dict(anchor, arm="B", case=BS4, concurrency=32,
                physical_bare_ms=mean(r.bare_ms for r in replays),
                physical_ms=mean(r.with_iso_ms for r in replays))


def queue_predictions(sim):
    """Paired replay diagnostic only. Never feed BS1 tile measurements into training."""
    folder = ds._ROOT / ARCHIVE / "2026-12-21_v4_m32_calibration_archive/true_kda_wave4b"
    plans = {}
    hashes = {}
    for name in ("live", BONUS):
        data = (folder / (name + ".plan")).read_bytes()
        hashes[name] = hashlib.sha256(data).hexdigest()
        header, offsets, flat = data.splitlines()
        plans[name] = dict(queue_offsets=list(map(int, offsets.split())),
                           queue_tiles=list(map(int, flat.split())))
    metrics = ds._json("metrics")
    deltas = []
    for tr in metrics["traces"]:
        if tr["case"] != "wave4b_BS1":
            continue
        graph, us = graph_ticks(ds._ROOT / DAY3 / "wave4b/server/profile8" / str(tr["rank"]), tr["sha256"])
        for field, value in plans["live"].items():
            if graph[field] != value:
                raise ValueError("live FIFO mismatch")
        pair = tuple(replay_counters({**graph, **plan}, us) for plan in plans.values())
        ds._same(pair[0].bare_ms, tr["bare"], "BS1 reference replay")
        deltas.append(sim.predict_lever(BONUS, 8, plan_pair=pair).delta_ms)
    if len(deltas) != 8:
        raise ValueError("missing queue rank")
    return dict(plan_sha256=hashes, rank_delta_ms=deltas, median_ms=median(deltas))


def cold_panels():
    """Read the pinned Card-0 probe without opening intervention labels."""
    variants = ds._json("k8")["verified_u2_manifest.json"]["variants"]
    metrics = variants["k8_hybrid_tn384_v2"]["metrics"]
    deltas = []
    for _, n, k in K8_PANELS:
        name = f"N{n}K{k}/m32_0/pressure384"
        row = metrics[name]
        ds._same(row["B_us"] - row["A_us"], row["delta_us"], name)
        deltas.append(row["delta_us"])
    return tuple(deltas)


def lever_predictions(sim, panels):
    calls = {
        "W13_v4b": ("W13_v4b", 32),
        "S0_BS4": ("KDA_S0", 32), "S0_BS1": ("KDA_S0", 8),
        "early_exit": ("s0_early_exit", 8), "W2": ("w2_handoff", 8),
        "K13_shared": ("K13_shared", 32),
    }
    values = {name: sim.predict_lever(op, n).delta_ms for name, (op, n) in calls.items()}
    values["K8_v2"] = sim.predict_lever("K8_v2", 32, panel_delta_us=panels).delta_ms
    return values


def advisor_checks(sim, predictions, panels):
    from mk_sim.experience import SimAdvisor
    advisor = SimAdvisor()
    checks = {}
    jobs = [
        ("W13_rotation", "W13", "lever", "B/BS4", ["EXP-002"]),
        ("K8_v2", "K8", "hotswap", "B/BS4", ["EXP-004"]),
        ("K13_shared", "K13_shared", "lever", "B/BS4", ["EXP-003"]),
        ("BS1", "", "prediction", "B/BS1", ["EXP-001", "EXP-006", "EXP-011"]),
        ("Arm_A", "", "prediction", "A/BS4", ["EXP-010"]),
    ]
    for name, family, mode, case, required in jobs:
        pred = predictions[case]
        if mode == "prediction":
            raw = pred
        elif name == "K8_v2":
            raw = sim.predict_lever(name, pred.workload, panel_delta_us=panels)
        else:
            raw = sim.predict_lever(name, pred.workload)
        context = sim.build_context_snapshot(pred, family)
        before = digest(raw.to_dict())
        result = getattr(advisor, "advise_" + mode)(context, raw)
        ids = [w["id"] for w in result["warnings"]]
        checks[name] = dict(ids=ids, required=required, fired=set(required).issubset(ids),
                            unchanged=before == digest(raw.to_dict()) == digest(result["raw_prediction"].to_dict()),
                            raw_sha256=before)
    return checks


def probe_pipeline():
    proc = subprocess.run([sys.executable, "-B", str(PACKAGE / "probes/probe_950dt_lightweight.py"),
                           "--dry-run"], check=True, capture_output=True, timeout=60)
    probe = json.loads(proc.stdout)
    if probe["measured"]:
        raise ValueError("dry run incorrectly tagged as measured")
    for adapter in (probe_to_tier1_params, calibrate_tier1_hw_probe):
        try:
            adapter(probe)
        except ValueError as exc:
            if "dry-run" not in str(exc):
                raise
        else:
            raise ValueError(f"{adapter.__name__} accepted synthetic data by default")
    mapped = probe_to_tier1_params(probe, allow_synthetic_dry_run=True)
    cal = calibrate_tier1_hw_probe(probe, allow_synthetic_dry_run=True)
    rows = grid(V5PhysicsSimulator(cal))
    complete = cal.parameters == mapped and cal.tier == "tier1_synthetic" and all(
        p.tier == cal.tier and math.isfinite(p.main_graph_ms) for p in rows.values())
    return dict(measured=False, mapped=mapped, source_sha256=probe["source_sha256"],
                tier=cal.tier, default_rejected=True, pipeline_complete=complete,
                count=len(rows), synthetic_ms={k: p.main_graph_ms for k, p in rows.items()})


def anti_cancellation(prediction, actual, control):
    """The observed non-body label exists only for the entire graph."""
    cp = defaultdict(float)
    for family, row in prediction.ops.items():
        cp["W2" if family.startswith("W2_") else family] += row.cp_ms
    if cp.keys() != actual.keys():
        raise ValueError(f"op mismatch {cp.keys() ^ actual.keys()}")
    ops = [point(f, cp[f], actual[f]["cp"]) for f in sorted(cp)]
    groups = []
    for group in sorted({classify_op(f) for f in cp}):
        members = [r for r in ops if classify_op(r["name"]) == group]
        groups.append(point(group, sum(r["pred"] for r in members), sum(r["actual"] for r in members)))
    body = point("body", prediction.body_ms, control["bare_dag_ms"])
    non = point("non_body", prediction.non_body_ms, control["residual_ms"])
    total = point("graph", prediction.main_graph_ms, control["main_graph_ms"])
    ds._same(sum(r["error"] for r in groups), body["error"], "group closure")
    ds._same(body["error"] + non["error"], total["error"], "boundary closure")
    return dict(ops=ops, groups=groups, body=body, non_body=non, graph=total,
                op_gross_ms=sum(abs(r["error"]) for r in ops),
                group_gross_ms=sum(abs(r["error"]) for r in groups),
                boundary_offset_ms=abs(body["error"]) + abs(non["error"]) - abs(total["error"]))


def lever_score(preds, queue, truth):
    targets = {
        "K8_v2": truth["K8_hybrid_tn384_v2"]["main_graph_delta_ms"],
        "W13_v4b": truth["W13_v4b"]["main_graph_delta_ms"],
        "S0_BS4": truth["KDA_S0"]["bs4"]["main_graph_delta_ms"],
        "S0_BS1": truth["KDA_S0"]["bs1"]["main_graph_delta_ms"],
        "early_exit": truth["KDA_S0"]["early_exit_cp_delta_ms"],
        "W2": truth["W2_B / Combine_A"]["cp_delta_ms"],
        BONUS: truth[BONUS]["replay_delta_ms"],
        "K13_shared": truth["K13_shared"]["replay_delta_ms"],
    }
    if queue["plan_sha256"][BONUS] != truth[BONUS]["plan_sha256"]:
        raise ValueError("queue plan mismatch")
    values = dict(preds, **{BONUS: queue["median_ms"]})
    rows = [point(k, values[k], target) for k, target in targets.items()]
    result = score(rows)
    # Equal weight per lever. Never average signed errors within the S0 family.
    errors = {r["name"]: abs(r["error"]) for r in rows}
    family_errors = {k: errors[k] for k in ("K8_v2", "W13_v4b", "W2", BONUS, "K13_shared")}
    family_errors["KDA_S0"] = mean(errors[k] for k in ("S0_BS4", "S0_BS1", "early_exit"))
    result["family_mae"] = mean(family_errors.values())
    result["by_family"] = family_errors
    result["graph_only"] = score(rows[:4])
    result["core_mae"] = mean(errors[k] for k in ("K8_v2", "W13_v4b"))
    return gate(result, family_mae=result["family_mae"] <= .25, core=result["core_mae"] <= .05,
                k8=errors["K8_v2"] <= .05, w13=abs(values["W13_v4b"]) < .15)


def validate(evidence_root=None):
    if evidence_root is None:
        return _validate()
    root = _find_workspace_root(evidence_root)
    try:
        ds._ROOT = va_calib_fixture.REPO_ROOT = root
        result = _validate()
        if not all(result["va_provenance"][key] for key in
                   ("raw_bs4_summary_loaded", "raw_45l_comparison_loaded")):
            raise ValueError("missing VA source")
        result["archive"] = ds.self_test()
        from mk_sim.experience.cards import DOMAINS, load_cards
        refs = [ref for d in DOMAINS for c in load_cards(domain=d) for ref in c["empirical_evidence"]]
        for ref in refs:
            path = root / ref["path"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != ref["sha256"]:
                raise ValueError(f"Card evidence mismatch {path}")
        result["archive"]["references"] = len(refs)
        return result
    finally:
        ds._ROOT = va_calib_fixture.REPO_ROOT = None


def _validate():
    offline = ds._ROOT is None
    # Freeze the two zero-MK grids before any access to MK receipts.
    tier0 = V5PhysicsSimulator(calibrate_tier0_analytical())
    zero = grid(tier0)
    va_source = ds.fixture("va") if offline else load_va_profiling_anchor()
    if va_source["provenance"]["zero_mk_traces_used"] is not True:
        raise ValueError("MK source passed to VA")
    va = V5PhysicsSimulator(calibrate_tier2_va_transfer(va_source))
    transferred = grid(va)
    panels = ds.fixture("panels") if offline else cold_panels()
    primary = lever_predictions(tier0, panels)
    anchor = ds.fixture("bs4") if offline else bs4_input()
    mk = V5PhysicsSimulator(calibrate_tier2_single_mk_trace(anchor))
    projected = grid(mk)
    conditioned = lever_predictions(mk, panels)
    predictions = {name: {k: v.to_dict() for k, v in g.items()} for name, g in
                   (("tier0", zero), ("mk", projected), ("va", transferred))}
    frozen = dict(predictions=predictions, primary=primary, conditioned=conditioned, panel_delta_us=panels)
    fingerprint = digest(frozen)
    queue = ds.fixture("queue") if offline else queue_predictions(tier0)
    advisor = advisor_checks(mk, projected, panels)
    probe = probe_pipeline()

    if offline:
        held_out = ds.fixture("labels")
        labels = {(a, n): {"main_graph_ms": t} for a, n, t in held_out["labels"]}
        controls = held_out["controls"]
        truth = held_out["truth"]
        breakdowns = held_out["breakdowns"]
        metrics = held_out["metrics"]
    else:
        labels = ds.load_unified_14_regimes()
        controls = ds.load_clean_controls()
        truth = ds.load_lever_benchmarks()
        breakdowns = ds.load_op_breakdowns()
        metrics = ds._json("metrics")
    old = metrics["old_model"]["old"]
    s0 = evaluate(zero, labels)
    s0.update(verdict="N/A", old_bs1=point("old", old, labels["B", 8]["main_graph_ms"]))
    s1 = evaluate(projected, labels, ("B",), REGIMES[1:])
    branches = {}
    for n in (32, 8):
        p = projected[key("B", n)]
        ref = metrics["cases"][f"wave5c_champion_BS{n//8}"]
        branches[p.workload.regime] = dict(
            wins=p.diagnostics["w2_b_wins"], observed_wins=ref["join"]["w2_wins"],
            pairs=p.diagnostics["split_pairs"], w2_b_cp=p.ops["W2_B"].cp_ms,
            observed_w2_b_cp=ref["w2"]["W2_B"]["cp"]["mean"],
            shared_cp=p.ops["K13_shared"].cp_ms, shared_union=p.ops["K13_shared"].union_ms,
            observed_shared_cp=ref["ops"]["K13_shared"]["cp"]["mean"],
            observed_shared_union=ref["ops"]["K13_shared"]["union"]["mean"])
    b4, b1 = branches["BS4"], branches["BS1"]
    s1.update(branches=branches, stretch=s1["mae"] <= .8)
    gate(s1, mae=s1["mae"] <= .195, rho=s1["rho"] == 1,
         w2_surfacing=b1["wins"] > b4["wins"] and b1["w2_b_cp"] > b4["w2_b_cp"],
         k13_hidden=all(b["shared_cp"] == 0 and b["shared_union"] > 0 for b in (b1, b4)))
    s2 = evaluate(projected, labels, ("A",))
    deltas = [point(LABELS[n], projected[key("A", n)].main_graph_ms - projected[key("B", n)].main_graph_ms,
                    labels["A", n]["main_graph_ms"] - labels["B", n]["main_graph_ms"]) for n in REGIMES]
    s2["deltas"] = deltas
    gate(s2, mae=s2["mae"] <= .295, rho=s2["rho"] == 1,
         sign=deltas[0]["pred"] > 0 > deltas[-1]["pred"])
    s3 = lever_score(primary, queue, truth)
    s3.update(conditional=lever_score(conditioned, queue, truth), queue=queue, targets=truth)
    s4 = evaluate(transferred, labels)
    s4["w2_b_wins"] = {k: p.diagnostics["w2_b_wins"] for k, p in transferred.items()}
    s4["arms"] = {a: evaluate(transferred, labels, (a,)) for a in ("B", "A")}
    gate(s4, rho=s4["rho"] is not None and s4["rho"] >= .85, mae=s4["mae"] <= 2.5, svd=va.calibration.condition_number <= 30)
    errors = {}
    for a, n in (("B", 32), ("B", 8), ("A", 32), ("A", 8)):
        case = f"wave5c_arm_{a.lower()}_bs{n//8}"
        errors[key(a, n)] = anti_cancellation(projected[key(a, n)], breakdowns["cases"][case], controls[case])
    s5 = score([dict(v["graph"], name=k) for k, v in errors.items() if k != "B/BS4"])
    s5.update(boundaries=errors, advisor=advisor, probe=probe)
    gate(s5, budget=len(PARAMETER_NAMES) <= 5, accounting=True,
         svd=all(c.condition_number <= 30 for c in (mk.calibration, va.calibration)),
         cards=all(v["fired"] and v["unchanged"] for v in advisor.values()),
         pipeline=probe["pipeline_complete"])
    if digest(frozen) != fingerprint:
        raise ValueError("prediction changed during scoring")
    calibrations = {name: sim.calibration.to_dict() for name, sim in
                    (("tier0", tier0), ("va", va), ("mk", mk))}
    return dict(mode="fixtures" if offline else "archive", suites=[s0, s1, s2, s3, s4, s5], calibration=calibrations,
                bs4_input_sha256=digest(anchor), va_provenance=va_source["provenance"],
                va_input_sha256=digest(va_source), frozen_sha256=fingerprint, frozen=frozen,
                dataset_sources=ds.SOURCES)


def report(result):
    s0, s1, s2, s3, s4, s5 = suites = result["suites"]
    names = ("Tier-0", "留出 B 六档", "留出 A 七档", "杠杆八端点", "VA-only", "分账及集成")
    lines = []
    add = lines.append

    def table(header, rows):
        def fmt(x):
            if x is None:
                return "—"
            return f"{x:.6f}" if isinstance(x, float) else str(x)
        def row(cells):
            return "|" + "|".join(map(fmt, cells)) + "|"
        add(row(header.split()))
        add(row(["---"] * len(header.split())))
        lines.extend(row(r) for r in rows)
        add("")

    add("# Sim v5 本地留出验证 · 2026-12-21\n")
    add("误差为预测减实测或对照值，单位 ms。ρ 为带并列平均秩的 Spearman 相关。"
        "主图只对 clean main_graph_ms 评分。未用 Step ITL、outside 或接受率修正预测。\n")
    table("套件 样本 MAE ρ 结论", [[f"{i} {names[i]}", s["n"], s["mae"], s["rho"], s["verdict"]]
                                 for i, s in enumerate(suites)])
    add("套件 0 无预注册通过线。套件 3 展示八个端点的描述统计，门槛按六类等权。"
        "套件 5 的误差只统计有逐算子对照的三个留出主图，结论还要求管线完整和告警覆盖。\n")
    if result["mode"] == "fixtures":
        add("本轮使用精简夹具。BS4 和队列使用归档回放摘要，未重读原始 trace。")
    add("## 验证边界\n")
    add("使用已经实现的物理模型、默认种子和参数。先生成 Tier-0 与 VA-only 两个网格，再从 "
        "dataset_3day 校验的 metrics 只选 wave5c_champion_BS4，限 32 并发。"
        "逐 rank 重放 96 条 FIFO，首个 Receive 限 11 µs，对八个 rank 取平均，"
        "把同一输入下有无物理 counter 的时间传给原适配器。套件 1、2 共用这一次校准。"
        "未传入目标端的专家分布、outside 或标签。Arm A 使用引擎内置合成路由。\n")
    add("这是同一批历史数据的输入隔离复验。开发时已经研究过这些归档。"
        "Tier-0 主图运行时未读硬件 trace。K8 杠杆单独显式传入经 SHA 校验的 Card-0 pressure384。"
        "本次属于历史数据复验，不能宣称通过独立前瞻盲测。"
        "生成主预测后才做 BS1 队列回放、告警与评分。预测快照 SHA-256 为 "
        f"`{result['frozen_sha256']}`。源文件、夹具与输入摘要见 JSON。\n")
    add("## 参数与可辨识性\n")
    table("模式 " + " ".join(PARAMETER_NAMES) + " κ",
          [[k, *(v["profile"][f] for f in PARAMETER_NAMES), v["condition_number"]]
           for k, v in result["calibration"].items()])
    for k, v in result["calibration"].items():
        if v["fitted"]:
            add(f"- {k} 的数据 Jacobian 仅覆盖 {', '.join(v['fitted'])}，奇异值为 "
                + ", ".join(f"{x:.6f}" for x in v["singular_values"]) + "。")
    add("\nVA 的 L2 比与图底噪锁定为先验。κ ≤ 30 只验证自由坐标。"
        "单点 MK 锚还保留了各类 CP 与 union 服务观测，图底噪由 BS4 残差扣除暴露 counter 得出。"
        "五个共享物理参数不能等同于只观察了五个标量。\n")
    add("## 0、1、2、4 · 主图逐例对比\n")
    frozen = result["frozen"]["predictions"]
    rows = []
    for r in s0["rows"]:
        name = r["name"]
        times = [frozen[k][name]["main_graph_ms"] for k in ("tier0", "mk", "va")]
        rows.append([name, r["actual"], *(x for t in times for x in (t, t - r["actual"]))])
    table("场景 clean Tier0 误差 单点MK 误差 VA 误差", rows)
    old = s0["old_bs1"]
    zero = frozen["tier0"]["B/BS1"]["main_graph_ms"]
    add(f"Arm B BS1 旧预测 {old['pred']:.6f}，误差 {old['error']:+.6f}。"
        f"Tier-0 为 {zero:.6f}，误差 {zero-old['actual']:+.6f}。"
        "单点列 B/BS4 为校准点，未纳入套件 1。\n")
    table("VA分组 MAE ρ MAE≤2.50", [[k, v["mae"], v["rho"], v["mae"] <= 2.5]
                                 for k, v in s4["arms"].items()])
    add("套件 4 按 14 档总体 MAE ≤ 2.50 评判。每臂另列。"
        f"VA-only B/BS1 的 W2_B 胜出 {s4['w2_b_wins']['B/BS1']}/584。\n")
    table("批量 W2_B胜出 实际胜出 W2_B预测CP 实际CP K13预测CP 实际CP K13预测union 实际union",
          [[k, f"{v['wins']}/{v['pairs']}", f"{v['observed_wins']}/{v['pairs']}", v["w2_b_cp"],
            v["observed_w2_b_cp"], v["shared_cp"], v["observed_shared_cp"],
            v["shared_union"], v["observed_shared_union"]] for k, v in s1["branches"].items()])
    add("套件 1 检查 W2_B 胜出数及 CP 上升、两档 K13 有服务但未赢得模型分支。"
        "真实胜出数按原始末事件比较，CP 按 DAG 回溯。分支方向正确并不代表逐层完全吻合。"
        f"MAE ≤ 0.195、ρ = 1，伸展线 0.80 的结果为 {s1['stretch']}。\n")
    table("A−B 预测 实际 误差", [[r[k] for k in ("name", "pred", "actual", "error")] for r in s2["deltas"]])
    add(f"套件 2 检查 MAE ≤ 0.295、ρ = 1 和 BS4 正、Single1 负，端点符号通过为 {s2['checks']['sign']}。\n")
    add("## 3 · 六类杠杆\n")
    extra = s3["conditional"]
    table("杠杆 边界 对照 主预测 误差 BS4条件预测 条件误差",
          [[r["name"], kind, r["actual"], r["pred"], r["error"], c["pred"], c["error"]]
           for r, c, kind in zip(s3["rows"], extra["rows"], ["图", "图", "跨波图", "跨波图",
                                                               "跨批CP", "跨批CP", "回放", "回放"], strict=True)])
    add(f"主列为 Tier-0 下的 predict_lever，K8 显式传入冷态面板差 {list(result['frozen']['panel_delta_us'])} µs。S0 恢复为跨版本 clean 差，"
        "早退为 S0 CP 变化。W2 是归因迁移。K13 为缩短 25% 服务的 DAG 对照。"
        "队列项按 Wave4b BS1 实测节点时长和固定物理通道更换 FIFO，八个 rank 分别执行 "
        "predict_lever 后取中位数，属于配对复验。另列 BS4 条件结果，因其已见 S0 服务，不用来替代主列。\n")
    table("口径 六类MAE 八端点MAE 四个图端点MAE 核心MAE 结论",
          [[name, d["family_mae"], d["mae"], d["graph_only"]["mae"], d["core_mae"], d["verdict"]]
           for name, d in (("主测", s3), ("BS4条件", extra))])
    add("六类等权，S0 三项先取绝对误差均值。核心按有同轮 clean 对照的 K8 和 W13 计。"
        "八端点 ρ 混合了不同物理边界，仅用于描述。门槛依次为六类 MAE ≤ 0.25、核心 ≤ 0.05、"
        f"K8 误差绝对值 ≤ 0.05、W13 预测绝对值 < 0.15。主测结果为 `{s3['checks']}`。\n")
    add("## 5 · 反抵消与集成\n")
    add("Body 对照为 25 类 CP 求和。W2 三段合并，按引擎 classify_op 分组，sync 包含图内通信。"
        "Non-Body 对照为 clean−bare。仅整图可观测，无法逐算子拆出 counter 和 launch 的真实误差。"
        "组绝对和与算子绝对和保留相互抵消前的误差。B/BS4 只作校准诊断。\n")
    table("场景 dense attention moe sync Body Non-Body 总误差 组绝对和 算子绝对和",
          [[k, *({r["name"]: r["error"] for r in v["groups"]}[f] for f in ("dense", "attention", "moe", "sync")),
            v["body"]["error"], v["non_body"]["error"], v["graph"]["error"], v["group_gross_ms"], v["op_gross_ms"]]
           for k, v in s5["boundaries"].items()])
    table("场景 默认返回卡片 缺失检查项 数值未变",
          [[k, ", ".join(v["ids"]), ", ".join(sorted(set(v["required"]) - set(v["ids"]))) or "—", v["unchanged"]]
           for k, v in s5["advisor"].items()])
    add("默认 top-4 检查只使用模拟器快照，BS1 同时检查专家、分支与稠密权重三类提示。"
        "未将卡片反馈给物理预测。\n")
    probe = s5["probe"]
    add(f"探针 CLI --dry-run 的 measured={probe['measured']}。显式允许合成映射，得到 `{probe['mapped']}`。"
        f"两个接口默认拒绝合成数据。显式启用测试后校准层为 {probe['tier']}。"
        f"经校准的预测数为 {probe.get('count', 0)}。不修改 measured 标记。\n")
    add(f"套件 5 的逐项检查为 `{s5['checks']}`。分账闭合只验证可审计性，不代表误差消失。\n")
    add("## 复现\n")
    add("在 simulator/mk-sim 下运行下列命令。测试验证实现与分账，精度门槛另见上表。\n")
    add("```powershell\npython -B -m benchmarks.glm53_flash_m32.run_blind_validation\n"
        "python -B -m unittest tests.test_sim_unification_ci "
        "tests.test_experience "
        "mk_sim.harness_staging.tests.test_isolation\n```")
    return "\n".join(lines) + "\n"



def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-root", type=Path)
    args = parser.parse_args(argv)
    result = validate(args.evidence_root)
    print("Evidence", result.get("archive", "compact fixtures"), result["frozen_sha256"])
    for i, suite in enumerate(result["suites"]):
        print(i, suite["n"], suite["mae"], suite["rho"], suite["verdict"], suite.get("checks", {}))
    print(result["suites"][3]["by_family"], result["suites"][5]["advisor"]["BS1"])
    # Regression gates differ from historical accuracy targets. Preserve both verdicts.
    _, bs1, arm, levers, va, integrated = result["suites"]
    passed = (all(s["verdict"] == "PASS" for s in (bs1, arm, integrated))
              and levers["checks"]["core"] and va["checks"]["rho"] and va["checks"]["svd"]
              and va["mae"] <= 3.584411)
    print("Regression", "PASS" if passed else "FAIL")
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
