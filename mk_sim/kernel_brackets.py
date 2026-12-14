"""AscendC operator implementation bracket & BS1 DSpark-7 progression engine (Track 1 v5).

Implements the two-sided bracket framework agreed with Astra (2026-12-11, thread 01a25995):

    L_chip <= L_A <= T_A* <= U <= T_cur
    ==>  [T_cur - U,  T_cur - L_A]

where:
- T_cur: measured same-contract baseline latency (stock MK or VA)
- U:     fastest PROVEN complete, bit-exact implementation with identical input/output contract
         (proxy microbenchmarks like pure weight reads are disclosed separately, never as U!)
- L_A:   auditable physical/implementation-class lower bound (SI hardware peaks + mandatory bytes/FLOPs)
- [T_cur - U, T_cur - L_A]:
         left endpoint  = proven achievable saving (zero speculation)
         right endpoint = maximum remaining ceiling under allowed scope A

Track 1 v5 integrates the full 116 8-card BS1 DSpark-7 progression through Wave P4 Full
(33.677 ms 2-row ITL / 30.750 ms pure graph, beating VA+MegaMoE 34.039 ms by -0.362 ms),
the real 8-rank 1ns Wave 7 hardware trace breakdown (30.285 ms steady span), and newly
verified Dec 10-11 AscendC / Draft positive & negative counterexample brackets — all parsed
directly from archived JSONs/CSVs/logs in this repository.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
DS7_ROOT = REPO_ROOT / ".glm53-integration/mk-dspark-118"
TB_SI = 1e12


@dataclass
class KernelBracketEntry:
    """One same-contract operator bracket row: L_A <= T_A* <= U <= T_cur."""

    entry_id: str
    scenario: str  # "10T_W8_DSpark7" | "10T_BS4" | "45L_BS1"
    operator: str
    role: str  # "narrow_ceiling" | "proven_gain" | "falsified_counterexample" | "impl_gap_clue"
    contract_scope: str  # exact shape, routing/page table, input->output endpoints
    unit: str  # "us" | "ms"
    t_cur: float  # baseline measured (stock / VA)
    u_proven: float | None  # fastest complete bit-exact same-contract impl (None if no faster impl yet)
    paired_delta_proven: float | None  # paired (candidate - baseline) median if directly measured
    l_bound: float | None  # strict lower bound L_A in same unit
    l_bound_driver: str  # e.g. "HBM 4.0 TB/s (187.17 MB)" or "Cube FP8 974 TFLOP/s (4.26 GFLOP)"
    proven_saving: float | None  # T_cur - U (or -paired_delta_proven); negative means regression!
    remaining_max_above_l: float | None  # min(T_cur, U) - L_A (max room left from current best to L_A)
    max_speedup_from_best: float | None  # min(T_cur, U) / L_A
    empty_or_proxy_note: str  # empty launch floor / proxy diagnostic / regression corner cases
    diagnosis: str
    provenance: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DSpark7EightCardStage:
    """Real 116 8-card BS1 DSpark-7 progression row parsed directly from archived logs/JSONs."""

    arm: str
    dir_name: str
    ops_count: int | None
    includes_lmhead: bool
    parity_tier: str  # "D2_exact" | "10T_zero_sync" | "VA_reference"
    graph_device_p50_ms: float | None
    itl_2row_p50_ms: float
    itl_2row_p95_ms: float | None
    itl_2row_n: int | None
    itl_8row_p50_ms: float | None
    itl_8row_p95_ms: float | None
    itl_8row_n: int | None
    offgraph_2row_ms: float | None
    offgraph_8row_ms: float | None
    per_tok_a2_ms: float
    per_tok_a8_ms: float | None
    key_change: str
    is_reference: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Wave7TraceFamilyRow:
    """One operator family from the real 116 8-rank 1ns Wave 7 applied trace."""

    family: str
    layers: int
    sum_layer_p50_ms: float
    steady_exclusive_p50_ms: float
    wave5_exclusive_p50_ms: float
    delta_vs_wave5_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_wave7_applied_trace() -> dict[str, Any]:
    """Parse real 116 8-rank 1ns Wave 7 applied trace (2,511 ops, 30.285 ms steady span)."""
    tdir = DS7_ROOT / "ds7-116-wave7-applied-trace"
    comp = json.loads((tdir / "comparison.json").read_text(encoding="utf-8"))
    w7 = comp["wave7"]
    w5 = comp["wave5"]

    families: list[Wave7TraceFamilyRow] = []
    with (tdir / "op-family-comparison.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            layers = int(row["wave7_layers"])
            w7_excl = float(row["wave7_steady_exclusive_p50_ns"]) / 1e6
            w5_excl = float(row["wave5_steady_exclusive_p50_ns"]) / 1e6
            if layers == 0 and w7_excl == 0.0:
                continue
            families.append(
                Wave7TraceFamilyRow(
                    family=row["family"],
                    layers=layers,
                    sum_layer_p50_ms=round(float(row["wave7_sum_layer_p50_ns"]) / 1e6, 3),
                    steady_exclusive_p50_ms=round(w7_excl, 3),
                    wave5_exclusive_p50_ms=round(w5_excl, 3),
                    delta_vs_wave5_ms=round(w7_excl - w5_excl, 3),
                )
            )

    return {
        "plan_sha256": w7["plan_sha256"],
        "graph_device_reference_ms": float(w7["graph_device_reference_ms"]),
        "steady_span_p50_ms": round(float(w7["span_ns"]["p50"]) / 1e6, 3),
        "wave5_steady_span_p50_ms": round(float(w5["span_ns"]["p50"]) / 1e6, 3),
        "idle_p50_ms": round(float(w7["idle_ns"]["p50"]) / 1e6, 3),
        "overlap_p50_ms": round(float(w7["overlap_ns"]["p50"]) / 1e6, 3),
        "single_family_p50_ms": round(float(w7["single_family_ns"]["p50"]) / 1e6, 3),
        "kda_side_late_count": int(w7["kda_side_lag"]["either_ns"]["late"]),
        "kda_side_observations": int(w7["kda_side_lag"]["either_ns"]["observations"]),
        "kda_side_signed_median_us": round(float(w7["kda_side_lag"]["either_ns"]["signed_median_ns"]) / 1e3, 3),
        "idle_top5": [
            {
                "boundary": item["boundary"],
                "p50_ms": round(float(item["p50"]) / 1e6, 3),
            }
            for item in w7["idle_top10"][:5]
        ],
        "mhc_last_pub_to_reducer_us": round(float(w7["mhc"]["steady"]["last_publisher_to_reducer_ns"]["p50"]) / 1e3, 3),
        "mhc_reducer_body_us": round(float(w7["mhc"]["steady"]["reducer_body_ns"]["p50"]) / 1e3, 3),
        "families": families,
    }


def _iter_json_lines(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                out.append(json.loads(s))
            except json.JSONDecodeError:
                continue
    return out


def _parse_li_m8_v4_255k(log_path: Path) -> tuple[float, float, float]:
    """Parse exact long-255k ABBA medians from li_m8_v4_full.log."""
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    marker = '"case": "long-255k"'
    idx = txt.rfind(marker)
    assert idx != -1, f"long-255k timing block not found in {log_path}"
    block = txt[idx : idx + 600]
    vals: dict[str, float] = {}
    for key in (
        "baseline_median_us",
        "candidate_median_us",
        "paired_candidate_minus_baseline_median_us",
    ):
        for line in block.splitlines():
            if f'"{key}"' in line:
                vals[key] = float(line.split(":", 1)[1].strip().rstrip(","))
                break
    assert len(vals) == 3, f"Incomplete long-255k timing parse: {vals}"
    return (
        vals["baseline_median_us"],
        vals["candidate_median_us"],
        vals["paired_candidate_minus_baseline_median_us"],
    )


def _parse_wave7a_shared_t32(log_path: Path) -> tuple[float, float, float]:
    """Parse exact packed_tiles=32 H=4096 ABBA medians from wave7a log."""
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    marker = '"packed_tiles": 32'
    idx = txt.find(marker)
    assert idx != -1, f"packed_tiles=32 block not found in {log_path}"
    block = txt[idx : idx + 500]
    vals: dict[str, float] = {}
    for key in (
        "baseline_median_us",
        "candidate_median_us",
        "paired_candidate_minus_baseline_median_us",
    ):
        for line in block.splitlines():
            if f'"{key}"' in line:
                vals[key] = float(line.split(":", 1)[1].strip().rstrip(","))
                break
    assert len(vals) == 3, f"Incomplete wave7a timing parse: {vals}"
    return (
        vals["baseline_median_us"],
        vals["candidate_median_us"],
        vals["paired_candidate_minus_baseline_median_us"],
    )


def _parse_dspark7_clock_itl(arm_dir: Path) -> tuple[float, int, float, int]:
    """Parse exact 2-row and 8-row round ITL P50 directly from clock/dp-*.jsonl."""
    clks = sorted((arm_dir / "clock").glob("dp-*.jsonl"))
    assert clks, f"No clock/dp-*.jsonl in {arm_dir}"
    r2: list[float] = []
    r8: list[float] = []
    for cf in clks:
        rows = [json.loads(l) for l in cf.read_text(encoding="utf-8").splitlines() if l.strip()]
        for i in range(1, len(rows)):
            prev, cur = rows[i - 1], rows[i]
            if (
                cur.get("request") == prev.get("request")
                and "sample_return_ns" in cur
                and "sample_return_ns" in prev
            ):
                dt = (cur["sample_return_ns"] - prev["sample_return_ns"]) / 1e6
                c = cur.get("mk_w8_committed")
                if c == 2:
                    r2.append(dt)
                elif c == 8:
                    r8.append(dt)
    assert r2 and r8, f"Missing 2-row or 8-row rounds in {arm_dir}"
    return float(median(r2)), len(r2), float(median(r8)), len(r8)


def _parse_diag_graph_device_p50(diag_dir: Path) -> tuple[float, dict[str, float]]:
    """Parse exact graph_device P50 & off-graph stage medians from diag service.log."""
    slog = diag_dir / "result/service.log"
    rows: list[dict[str, Any]] = []
    for line in slog.read_text(encoding="utf-8", errors="replace").splitlines():
        if "DSpark W8 timing {" in line:
            rows.append(json.loads(line[line.index("{") :]))
    assert rows, f"No DSpark W8 timing entries in {slog}"
    keys = sorted({k for r in rows for k in r.get("ms", {})})
    meds = {k: float(median(r["ms"][k] for r in rows if k in r["ms"])) for k in keys}
    return meds["graph_device"], meds


def build_dspark7_eight_card_progression() -> tuple[list[DSpark7EightCardStage], dict[str, float]]:
    """Build complete 116 8-card BS1 DSpark-7 progression (D2 -> old P3 -> Wave 7 -> P2 -> Wave P4 Full vs VA)."""
    d116 = REPO_ROOT / "outputs/dspark/116-wave9abcd-20261209"

    # Legacy Dec 9-10 early Wave 9ABCD runs (2,734 ops)
    g_opt, _ = _parse_diag_graph_device_p50(d116 / "diag-opt-unpacked")
    g_old_p3, _ = _parse_diag_graph_device_p50(d116 / "diag-p3-unpacked")

    def _from_clock(
        arm: str,
        dname: str,
        ops_count: int,
        inc_head: bool,
        gdev: float,
        desc: str,
    ) -> DSpark7EightCardStage:
        i2, n2, i8, n8 = _parse_dspark7_clock_itl(d116 / dname)
        return DSpark7EightCardStage(
            arm=arm,
            dir_name=dname,
            ops_count=ops_count,
            includes_lmhead=inc_head,
            parity_tier="D2_exact",
            graph_device_p50_ms=round(gdev, 3),
            itl_2row_p50_ms=round(i2, 3),
            itl_2row_p95_ms=None,
            itl_2row_n=n2,
            itl_8row_p50_ms=round(i8, 3),
            itl_8row_p95_ms=None,
            itl_8row_n=n8,
            offgraph_2row_ms=round(i2 - gdev, 3),
            offgraph_8row_ms=round(i8 - gdev, 3),
            per_tok_a2_ms=round(i2 / 2.0, 2),
            per_tok_a8_ms=round(i8 / 8.0, 2),
            key_change=desc,
        )

    def _from_json_metrics(
        arm: str,
        dname: str,
        ops_count: int,
        parity_tier: str,
        gdev: float,
        r2: dict[str, Any],
        r8: dict[str, Any],
        desc: str,
    ) -> DSpark7EightCardStage:
        i2 = float(r2["p50_ms"])
        i8 = float(r8["p50_ms"])
        return DSpark7EightCardStage(
            arm=arm,
            dir_name=dname,
            ops_count=ops_count,
            includes_lmhead=True,
            parity_tier=parity_tier,
            graph_device_p50_ms=round(gdev, 3),
            itl_2row_p50_ms=round(i2, 3),
            itl_2row_p95_ms=round(float(r2["p95_ms"]), 3) if r2.get("p95_ms") is not None else None,
            itl_2row_n=int(r2["count"]),
            itl_8row_p50_ms=round(i8, 3),
            itl_8row_p95_ms=round(float(r8["p95_ms"]), 3) if r8.get("p95_ms") is not None else None,
            itl_8row_n=int(r8["count"]),
            offgraph_2row_ms=round(i2 - gdev, 3),
            offgraph_8row_ms=round(i8 - gdev, 3),
            per_tok_a2_ms=round(i2 / 2.0, 2),
            per_tok_a8_ms=round(i8 / 8.0, 2),
            key_change=desc,
        )

    # New Dec 10-11 Wave 7 -> P0/P1 -> Phase 1 (TQ=0) -> Phase 2 -> Wave P2.5 -> Wave P3 -> Wave P4a -> Wave P4 Full (2,511 ops)
    p0p1 = json.loads((DS7_ROOT / "ds7-116-p0p1-evidence/summary.json").read_text(encoding="utf-8"))
    p2_sum = json.loads((DS7_ROOT / "ds7-116-p2-evidence/summary.json").read_text(encoding="utf-8"))
    zs_sum = json.loads((DS7_ROOT / "ds7-116-zero-sync-evidence/summary.json").read_text(encoding="utf-8"))
    p3_meas = json.loads((DS7_ROOT / "ds7-116-p3-evidence/measure-summary.json").read_text(encoding="utf-8"))
    p3_diag = json.loads((DS7_ROOT / "ds7-116-p3-evidence/diag-r2-summary.json").read_text(encoding="utf-8"))
    p4a_sum = json.loads((DS7_ROOT / "ds7-116-p4a-stage-graph-8card-evidence/summary.json").read_text(encoding="utf-8"))
    p4f_sum = json.loads((DS7_ROOT / "ds7-116-p4-full-8card-evidence/summary.json").read_text(encoding="utf-8"))

    w7_base = p0p1["wave7_baseline"]
    p0_m = p0p1["p0"]["measure"]
    p1_m = p0p1["p1"]["measure"]
    p0_g = float(p0_m["itl_2_rows"]["p50_ms"]) - float(p0_m["exposed_off_graph_ms"])
    p1_g = float(p1_m["itl_2_rows"]["p50_ms"]) - float(p1_m["exposed_off_graph_ms"])

    ph1_base = p2_sum["phase1_vs_p2"]["baseline"]
    ph2_cand = p2_sum["phase1_vs_p2"]["candidate"]
    zs_g = float(zs_sum["diag"]["trial1_traces_ms"]["graph_device"]["p50_ms"])
    p3_g = float(p3_diag["trial1_traces_ms"]["graph_device"]["p50_ms"])
    p4a_g = float(p4a_sum["diag"]["trial1_traces_ms"]["graph_device"]["p50_ms"])
    p4f_g = float(p4f_sum["diag"]["trial1_traces_ms"]["graph_device"]["p50_ms"])

    stages: list[DSpark7EightCardStage] = [
        _from_clock(
            "Arm D2 (历史基线, 无 lm_head)",
            "d2-unpacked",
            5804,
            False,
            45.075,
            "W8 离线队列 w8-owner.plan (5,804 ops, lm_head 在图外; 逐位一致参考)",
        ),
        _from_clock(
            "Waves 1–9D fix1 (早期核弹图)",
            "measure-fix1-unpacked",
            2734,
            True,
            g_opt,
            "2,734 ops/0 Triton 含 lm_head + conv 别名去重 (D2 逐位一致)",
        ),
        _from_clock(
            "Wave 9ABCD 旧 P3 (早期图外瘦身)",
            "measure-p3-unpacked",
            2734,
            True,
            g_old_p3,
            "prepare 缓存 + early_commit + 热路径减负 (D2 逐位一致)",
        ),
        _from_json_metrics(
            "Wave 7 图内 G1+G4 (纯图破 31 ms)",
            "ds7-116-p0p1-evidence/wave7-baseline",
            2511,
            "D2_exact",
            float(w7_base["graph_device_p50_ms"]),
            w7_base["itl_2_rows"],
            w7_base["itl_8_rows"],
            "自适应 W13 + KDA S0 v3 + KDA 队列优先 + G1 B8融合 + G4直读 Finalize (纯图 -6.77 ms)",
        ),
        _from_json_metrics(
            "Wave P0 (Wave 7 + Wave 8 C++ SHM)",
            "ds7-116-p0p1-evidence/p0",
            2511,
            "D2_exact",
            p0_g,
            p0_m["itl_2_rows"],
            p0_m["itl_8_rows"],
            "合流 C++17 POSIX-SHM DP/select (334×) + PREWARM_S0_COUNTS (8行 P95 -393 ms)",
        ),
        _from_json_metrics(
            "Wave P1 (+4 项宿主快赢包)",
            "ds7-116-p0p1-evidence/p1",
            2511,
            "D2_exact",
            p1_g,
            p1_m["itl_2_rows"],
            p1_m["itl_8_rows"],
            "C++ DP 直通 + forward_context 复用 + 同块 Mamba 跳过 (D2 逐位一致)",
        ),
        _from_json_metrics(
            "Phase 1 (TASK_QUEUE_ENABLE=0)",
            "ds7-116-numa-evidence",
            2511,
            "D2_exact",
            float(ph1_base["graph_device"]["p50_ms"]),
            ph1_base["2_rows"],
            ph1_base["8_rows"],
            "根除 116 宿主机 FIA update 2.1–2.9 ms 阻塞 (-2.25 ms, 纯图 30.61 ms, D2 逐位一致)",
        ),
        _from_json_metrics(
            "Phase 2 (D2 逐位一致最优)",
            "ds7-116-p2-evidence",
            2511,
            "D2_exact",
            float(ph2_cand["graph_device"]["p50_ms"]),
            ph2_cand["2_rows"],
            ph2_cand["8_rows"],
            "单核融合 ids+meta + C++ WarmOwnerWitness + mc2_mask 复用 (2,048/2,048 D2 逐位一致最优!)",
        ),
        _from_json_metrics(
            "Wave P2.5 (10T 零同步提前草稿)",
            "ds7-116-zero-sync-evidence",
            2511,
            "10T_zero_sync",
            zs_g,
            zs_sum["measure"]["2_rows"],
            zs_sum["measure"]["8_rows"],
            "10T opt-in 设备态长度草稿 + 延迟 commit 读回，草稿 100% 藏入主图 (-1.82 ms, avg_acc=2.42)",
        ),
        _from_json_metrics(
            "Wave P3 (宿主屏障/缓存/C++ 精修)",
            "ds7-116-p3-evidence",
            2511,
            "10T_zero_sync",
            p3_g,
            p3_meas["2_rows"],
            p3_meas["8_rows"],
            "跳过冗余 SHMEM barrier (69×) + stage_prior 缓存 (93.5%) + 快速 C++ witness (首次反超 VA!)",
        ),
        _from_json_metrics(
            "Wave P4a (+热阶段 NPUGraph)",
            "ds7-116-p4a-stage-graph-8card-evidence",
            2511,
            "10T_zero_sync",
            p4a_g,
            p4a_sum["measure"]["2_rows"],
            p4a_sum["measure"]["8_rows"],
            "stage_enqueue 0.336->0.132 ms；但跨请求 32 次冷抓图拉高 P95 至 48.57 ms",
        ),
        _from_json_metrics(
            "Wave P4 Full (当前 116 最优)",
            "ds7-116-p4-full-8card-evidence",
            2511,
            "10T_zero_sync",
            p4f_g,
            p4f_sum["measure"]["2_rows"],
            p4f_sum["measure"]["8_rows"],
            "持久化单图热阶段 (0 冷捕, 776/776 命中) + Compact FIA + Fused Prep/Markov (反超 VA -0.362 ms!)",
        ),
        DSpark7EightCardStage(
            arm="VA+MegaMoE 目标基线 (对照锚点)",
            dir_name="10t-930-va-megamoe-ref",
            ops_count=None,
            includes_lmhead=True,
            parity_tier="VA_reference",
            graph_device_p50_ms=31.633,
            itl_2row_p50_ms=34.039,
            itl_2row_p95_ms=None,
            itl_2row_n=89,
            itl_8row_p50_ms=None,
            itl_8row_p95_ms=None,
            itl_8row_n=None,
            offgraph_2row_ms=2.407,
            offgraph_8row_ms=None,
            per_tok_a2_ms=round(34.039 / 2.0, 2),
            per_tok_a8_ms=None,
            key_change="10t-930 VA ACLGraph + MegaMoE (--async-scheduling, 3L eager SWA draft; 纯图 31.633 + 图外 2.407 ms)",
            is_reference=True,
        ),
    ]

    p4f_timing = {
        k: round(float(v["p50_ms"]), 4)
        for k, v in p4f_sum["diag"]["timing_ms"].items()
        if isinstance(v, dict) and "p50_ms" in v
    }
    p4f_timing["commit_cache_submit"] = round(
        float(p4f_sum["diag"]["trial1_traces_ms"]["commit_cache_submit"]["p50_ms"]), 4
    )
    p4f_timing["postprocess_sampled_host"] = round(
        float(p4f_sum["diag"]["trial1_postprocess_sampled_host_ms"]["p50_ms"]), 4
    )
    return stages, p4f_timing


def build_all_kernel_brackets() -> list[KernelBracketEntry]:
    """Parse real raw logs/JSONs to construct the Track 1 v4 AscendC Kernel Bracket Table."""
    wdir = REPO_ROOT / "outputs/dspark/118-night/waves-20261209"
    entries: list[KernelBracketEntry] = []

    # =========================================================================
    # GROUP A: LIVE BS1 DSpark-7 (10T E56 W8) AscendC Kernels (118 Card 0 ABBA)
    # =========================================================================

    # A1. W8 W13 Cube-UB v2 (balanced-128, 7 active experts)
    w13_rows = _iter_json_lines(wdir / "w13_cube_ub_v2.log")
    w13_bal = next(r for r in w13_rows if r["case"] == "balanced-128" and r["baseline"] == "stock")
    w13_emp = next(r for r in w13_rows if r["case"] == "empty" and r["baseline"] == "stock")
    w13_one = next(r for r in w13_rows if r["case"] == "one" and r["baseline"] == "stock")
    w13_m257 = next(r for r in w13_rows if r["case"] == "m257" and r["baseline"] == "stock")
    w13_7exp_bytes = 7 * 2 * ((6144 * 4096 // 2) + (6144 * 4096 // 32))  # 187,170,816 B = 178.5 MiB
    w13_l_us = (w13_7exp_bytes / (4.0 * TB_SI)) * 1e6  # 46.7927 us
    w13_cur = float(w13_bal["baseline_median_us"])
    w13_u = float(w13_bal["v2_median_us"])
    w13_pair = float(w13_bal["paired_v2_minus_baseline_median_us"])
    entries.append(
        KernelBracketEntry(
            entry_id="w8_w13_cube_ub_v2",
            scenario="10T_W8_DSpark7",
            operator="W13 MXFP4 Cube-UB v2 (75L, balanced-128, 7 活专家)",
            role="narrow_ceiling",
            contract_scope="118 Card 0, 100 对 ABBA, 7 专家 128 行均衡, MXFP4 W13 + SwiGLU + MXFP4 量化输出逐位一致",
            unit="us",
            t_cur=round(w13_cur, 3),
            u_proven=round(w13_u, 3),
            paired_delta_proven=round(w13_pair, 3),
            l_bound=round(w13_l_us, 3),
            l_bound_driver=f"HBM 4.0 TB/s ({w13_7exp_bytes / 1e6:.2f} MB 权重+scale)",
            proven_saving=round(-w13_pair, 3),
            remaining_max_above_l=round(w13_u - w13_l_us, 3),
            max_speedup_from_best=round(w13_u / w13_l_us, 3),
            empty_or_proxy_note=(
                f"0 行 empty 固定底噪 {w13_emp['v2_median_us']:.2f} µs；"
                f"偏斜反例 one/m257 配对反慢 +{w13_one['paired_v2_minus_baseline_median_us']:.1f}/+{w13_m257['paired_v2_minus_baseline_median_us']:.1f} µs"
            ),
            diagnosis="Cube-UB 融合消去 BF16 HBM 落盘已实证省 23.75 µs/层；v2 距 4 TB/s 物理底线仅剩 <=23.43 µs (<=1.50×, 75L <=1.76 ms)，继续压空间已很窄",
            provenance="outputs/dspark/118-night/waves-20261209/w13_cube_ub_v2.log",
        )
    )

    # A2. W8 W2 MXFP4 v2 (balanced-128-7, 7 active experts)
    w2_rows = _iter_json_lines(wdir / "w2_mxfp4_v2_m64.log")
    w2_bal7 = next(r for r in w2_rows if r.get("case") == "balanced-128-7")
    w2_emp = [r for r in w2_rows if r.get("case") == "empty"][-1]
    w2_7exp_bytes = 7 * ((6144 * 4096 // 2) + (6144 * 4096 // 32))  # 93,585,408 B = 89.25 MiB
    w2_l_us = (w2_7exp_bytes / (4.0 * TB_SI)) * 1e6  # 23.3964 us
    w2_cur = float(w2_bal7["stock_p50_us"])
    w2_u = float(w2_bal7["candidate_p50_us"])
    w2_pair = float(w2_bal7["paired_candidate_minus_stock_p50_us"])
    entries.append(
        KernelBracketEntry(
            entry_id="w8_w2_mxfp4_v2",
            scenario="10T_W8_DSpark7",
            operator="W2 MXFP4 v2 (75L, balanced-128-7, 7 活专家)",
            role="narrow_ceiling",
            contract_scope="118 Card 0, 100 对 ABBA, 7 专家 128 行均衡, MXFP4 W2 -> BF16 逐位一致",
            unit="us",
            t_cur=round(w2_cur, 3),
            u_proven=round(w2_u, 3),
            paired_delta_proven=round(w2_pair, 3),
            l_bound=round(w2_l_us, 3),
            l_bound_driver=f"HBM 4.0 TB/s ({w2_7exp_bytes / 1e6:.2f} MB 权重+scale)",
            proven_saving=round(-w2_pair, 3),
            remaining_max_above_l=round(w2_u - w2_l_us, 3),
            max_speedup_from_best=round(w2_u / w2_l_us, 3),
            empty_or_proxy_note=(
                f"0 行 empty 底噪 {w2_emp['candidate_p50_us']:.2f} µs；"
                "118 单卡 W2 panel_nz 纯读代理 (2.741 TB/s) 为 34.14 µs（仅搬运诊断，非完整核 U）"
            ),
            diagnosis="W2 v2 已实证省 11.85 µs/层 (75L -0.89 ms)；距 4 TB/s 底线剩余 <=19.93 µs/层 (<=1.85×)，且已接近 29.3 µs 空核+34.1 µs 读代理尺度",
            provenance="outputs/dspark/118-night/waves-20261209/w2_mxfp4_v2_m64.log",
        )
    )

    # A3. W8 KDA S0 Direct (59L, BS1 W8, 64 heads, FP32 norm)
    kda_rows = _iter_json_lines(wdir / "kda_s0_direct.log")
    kda_f32 = next(r for r in kda_rows if r.get("norm_weight_dtype") == "torch.float32")
    kda_abba = kda_f32["main_abba"]["glm53_10t_kda_full_norm_v2 vs glm53_10t_kda_s0_factors"]
    kda_state_1r1w_bytes = 2 * 64 * 128 * 128 * 4  # 8,388,608 B = 8.0 MiB/layer
    kda_l_us = (kda_state_1r1w_bytes / (4.0 * TB_SI)) * 1e6  # 2.0972 us
    kda_cur = float(kda_abba["baseline_p50_us"])
    kda_u = float(kda_abba["candidate_p50_us"])
    kda_pair = float(kda_abba["paired_delta_p50_us"])
    entries.append(
        KernelBracketEntry(
            entry_id="w8_kda_s0_direct",
            scenario="10T_W8_DSpark7",
            operator="KDA S0 Direct 递推+Norm (59L, BS1 W8, 64H FP32)",
            role="proven_gain",
            contract_scope="118 Card 0, 100 对 ABBA, 64 heads 满铺 64 AIV, Conv+8步递推+GatedNorm+直写状态逐位一致",
            unit="us",
            t_cur=round(kda_cur, 3),
            u_proven=round(kda_u, 3),
            paired_delta_proven=round(kda_pair, 3),
            l_bound=round(kda_l_us, 3),
            l_bound_driver="HBM 4.0 TB/s (8.39 MB 1R+1W 状态; 不含 8 步时序 Vector 串行依赖)",
            proven_saving=round(-kda_pair, 3),
            remaining_max_above_l=round(kda_u - kda_l_us, 3),
            max_speedup_from_best=round(kda_u / kda_l_us, 2),
            empty_or_proxy_note="BF16 norm 权重版 148.95 -> 62.21 µs (-86.74 µs)；中间步 s2_factors 为 87.38 µs",
            diagnosis="已靠 64-AIV 满铺+直写狠砍 86.85 µs/层 (59L -5.12 ms！)；剩余 65.42 µs 远高于 2.10 µs HBM 墙，主导项是 8 步时序串行递推的 Vector 指令与 UB 同步延迟",
            provenance="outputs/dspark/118-night/waves-20261209/kda_s0_direct.log",
        )
    )

    # A4. W8 LI M8 v4 (19L, 255K, 8-row shared prefix) -> NOTE: FP8 Cube > 1x shared HBM!
    li_cur, li_u, li_pair = _parse_li_m8_v4_255k(wdir / "li_m8_v4_full.log")
    n_pool_255k = 259840 // 4  # 64,960
    li_hbm_1x_us = (n_pool_255k * 132 / (4.0 * TB_SI)) * 1e6  # 2.1437 us
    li_cube_fp8_us = (8 * 32 * n_pool_255k * 128 * 2.0 / (974.0 * TB_SI)) * 1e6  # 4.3709 us!
    li_l_us = max(li_hbm_1x_us, li_cube_fp8_us)  # 4.3709 us (Cube dominates over 1x shared HBM!)
    entries.append(
        KernelBracketEntry(
            entry_id="w8_li_m8_v4",
            scenario="10T_W8_DSpark7",
            operator="LI M8 v4 共享前缀评分 (19L, 255K = 64,960 pooled keys)",
            role="proven_gain",
            contract_scope="118 Card 0, 100 对 ABBA, 255K 8 行共享前缀完整评分+TopK 逐位一致",
            unit="us",
            t_cur=round(li_cur, 3),
            u_proven=round(li_u, 3),
            paired_delta_proven=round(li_pair, 3),
            l_bound=round(li_l_us, 3),
            l_bound_driver=f"Cube FP8 974 TFLOP/s ({li_cube_fp8_us:.2f} µs > 1× 共享 HBM {li_hbm_1x_us:.2f} µs!)",
            proven_saving=round(-li_pair, 3),
            remaining_max_above_l=round(li_u - li_l_us, 3),
            max_speedup_from_best=round(li_u / li_l_us, 2),
            empty_or_proxy_note="注意：8 行共享 K 后，FP8 Cube 峰值 (4.37 µs) 首次反超 1× HBM 读 (2.14 µs)！",
            diagnosis="已实证省 39.92 µs/层 (-44.9%, 19L -0.76 ms)；当前 51.72 µs 距 4.37 µs 峰值仍有 11.8×，瓶颈在碎片页表寻址、TopK merge 与小 shard 流水",
            provenance="outputs/dspark/118-night/waves-20261209/li_m8_v4_full.log",
        )
    )

    # A5. W8 Packed Shared FFN (75L, M=8, H=4096, T=32)
    sh_cur, sh_u, sh_pair = _parse_wave7a_shared_t32(wdir / "wave7a-swiglu-mxfp8-packed-w8-card0-20261209.log")
    sh_bytes = 3 * (4096 * 6144 + (4096 * 6144) // 32)  # 77,856,768 B = 74.25 MiB
    sh_l_us = (sh_bytes / (4.0 * TB_SI)) * 1e6  # 19.4642 us
    entries.append(
        KernelBracketEntry(
            entry_id="w8_packed_shared_ffn",
            scenario="10T_W8_DSpark7",
            operator="Shared FFN Packed W8 (75L, M=8, H=4096, T=32)",
            role="proven_gain",
            contract_scope="118 Card 0, 100 对 ABBA, Gate/Up 打包 + SwiGLU + MXFP8 量化 + Down 逐位一致",
            unit="us",
            t_cur=round(sh_cur, 3),
            u_proven=round(sh_u, 3),
            paired_delta_proven=round(sh_pair, 3),
            l_bound=round(sh_l_us, 3),
            l_bound_driver=f"HBM 4.0 TB/s ({sh_bytes / 1e6:.2f} MB MXFP8+scale)",
            proven_saving=round(-sh_pair, 3),
            remaining_max_above_l=round(sh_u - sh_l_us, 3),
            max_speedup_from_best=round(sh_u / sh_l_us, 3),
            empty_or_proxy_note="Dense 3L (H=12288, T=96) 同步实测 109.32 -> 98.30 µs (配对 -11.07 µs)",
            diagnosis="打包融合已实证省 10.75 µs/层 (75L -1.28 ms)；距 4 TB/s 权重底线 19.46 µs 剩余 <=22.39 µs/层 (<=2.15×)",
            provenance="outputs/dspark/118-night/waves-20261209/wave7a-swiglu-mxfp8-packed-w8-card0-20261209.log",
        )
    )

    # A6. W8 mHC Pre+Norm+MXQuant (Wave 8A, 156 calls)
    w8a = json.loads((wdir / "wave8a_118_card0.json").read_bytes())["end_to_end_timing"]
    mhc_bytes = 24 * 24576 * 4  # 2,359,296 B = 2.25 MiB FP32
    mhc_l_us = (mhc_bytes / (4.0 * TB_SI)) * 1e6  # 0.5898 us
    w8a_cur = float(w8a["baseline_p50_us"])
    w8a_u = float(w8a["candidate_p50_us"])
    w8a_pair = float(w8a["paired_candidate_minus_baseline_p50_us"])
    entries.append(
        KernelBracketEntry(
            entry_id="w8_mhc_pre_norm_quant",
            scenario="10T_W8_DSpark7",
            operator="mHC Pre + Norm + MXQuant (Wave 8A, 156 处)",
            role="proven_gain",
            contract_scope="118 Card 0, 100 对 ABBA, 端到端 5 路输出 0 mismatched_bytes",
            unit="us",
            t_cur=round(w8a_cur, 3),
            u_proven=round(w8a_u, 3),
            paired_delta_proven=round(w8a_pair, 3),
            l_bound=round(mhc_l_us, 3),
            l_bound_driver=f"HBM 4.0 TB/s ({mhc_bytes / 1e6:.2f} MB FP32 权重)",
            proven_saving=round(-w8a_pair, 3),
            remaining_max_above_l=round(w8a_u - mhc_l_us, 3),
            max_speedup_from_best=round(w8a_u / mhc_l_us, 1),
            empty_or_proxy_note="Wave 8B (mHC Post W8, 156 处) 另测 28.21 -> 26.60 µs (配对 -0.82 µs)",
            diagnosis="三合一融合已实证省 5.10 µs/处 (156 处 -0.80 ms)；但 2.36 MB 权重实耗仍达 31.61 µs (53× 峰值)，证明纯小字节多核同步延迟墙",
            provenance="outputs/dspark/118-night/waves-20261209/wave8a_118_card0.json",
        )
    )

    # A7. W8 MoE Finalize W8 (75L, cap=128)
    fin_rows = _iter_json_lines(wdir / "moe_finalize_w8.log")
    fin_d = next(r for r in fin_rows if "operator_local_us" in r)["operator_local_us"]
    fin_cur = float(fin_d["stock_finalize_plus_add"]["p50"])
    fin_u = float(fin_d["candidate"]["p50"])
    fin_pair = float(fin_d["paired_candidate_minus_stock"]["p50"])
    fin_bytes = (128 + 8 + 8) * 6144 * 2  # ~1.77 MB BF16 routed+shared+out
    fin_l_us = (fin_bytes / (4.0 * TB_SI)) * 1e6  # 0.442 us
    entries.append(
        KernelBracketEntry(
            entry_id="w8_moe_finalize",
            scenario="10T_W8_DSpark7",
            operator="MoE Finalize + Shared Add W8 (75L, cap=128)",
            role="proven_gain",
            contract_scope="118 Card 0, 100 对 ABBA, 128 路由归约+BF16 舍入+Shared 相加逐位一致",
            unit="us",
            t_cur=round(fin_cur, 3),
            u_proven=round(fin_u, 3),
            paired_delta_proven=round(fin_pair, 3),
            l_bound=round(fin_l_us, 3),
            l_bound_driver="HBM 4.0 TB/s (1.77 MB BF16 激活读写)",
            proven_saving=round(-fin_pair, 3),
            remaining_max_above_l=round(fin_u - fin_l_us, 3),
            max_speedup_from_best=round(fin_u / fin_l_us, 1),
            empty_or_proxy_note="纯向量尾融合核：当前 25.34 µs 几乎全为启动与跨行归约固定开销",
            diagnosis="融合已省 4.27 µs/层 (75L -0.32 ms)；继续压必须与 W2 合并（跨核消同步）而非单抠 finalize 带宽",
            provenance="outputs/dspark/118-night/waves-20261209/moe_finalize_w8.log",
        )
    )

    # A8. W8 NEGATIVE COUNTEREXAMPLE: KDA FGB Packing (PACK_KDA_FGB=1)
    neg_d = json.loads((REPO_ROOT / "outputs/dspark/116-w8-review/post-h64-single-card-summary.json").read_bytes())["kda_fgb"]
    fgb_loc = neg_d["operator_local_us"]
    fgb_pair = float(fgb_loc["paired_candidate_minus_stock"]["p50"])
    entries.append(
        KernelBracketEntry(
            entry_id="w8_kda_fgb_pack_falsified",
            scenario="10T_W8_DSpark7",
            operator="[反例] KDA beta/F_a/G_a 三合一打包 (PACK_KDA_FGB=1)",
            role="falsified_counterexample",
            contract_scope="116 单卡, 100 对 ABBA, 3 组输入 5 路中间结果逐位一致",
            unit="us",
            t_cur=36.772,
            u_proven=36.772,  # U is fastest known correct impl (stock stays best; candidate regressed to 38.123 us!)
            paired_delta_proven=round(fgb_pair, 3),
            l_bound=None,
            l_bound_driver="同 tile 数反增 3 次 gather，候选 38.123 µs 直接证伪",
            proven_saving=round(-fgb_pair, 3),  # -1.094 us (regression!)
            remaining_max_above_l=None,
            max_speedup_from_best=None,
            empty_or_proxy_note="同系列另一反例：Wave 9C-2 Overlap C8 Commit (40.5 µs 核) 跨流+双 Event 反慢 +30.3~+33.5 µs",
            diagnosis="反例铁证：3 个 GEMM 合并后仍占 20 个 N16 tile 且多 3 次 gather，候选 38.123 µs 配对反慢 +1.094 µs（U 维持 stock 36.772 µs）；证明小核打包若不减波次反会劣化",
            provenance="outputs/dspark/116-w8-review/post-h64-single-card-summary.json",
        )
    )

    # A9. W8 Wave 8A C8 expand_pool vectorized (116 Card 0, 255K)
    w8a_c0 = json.loads((DS7_ROOT / "ds7-116-wave8a-evidence/card0-summary.json").read_text(encoding="utf-8"))
    exp_old = float(w8a_c0["expand"]["255K"]["old_us"])
    exp_new = float(w8a_c0["expand"]["255K"]["new_us"])
    entries.append(
        KernelBracketEntry(
            entry_id="w8_expand_pool_wave8a",
            scenario="10T_W8_DSpark7",
            operator="C8 expand_pool 向量化 (Wave 8A, 19L, 255K)",
            role="proven_gain",
            contract_scope="116 Card 0, 删 2,048 次标量 PIPE_S 改 8 轮向量 Adds, I32 逐位一致",
            unit="us",
            t_cur=round(exp_old, 3),
            u_proven=round(exp_new, 3),
            paired_delta_proven=round(exp_new - exp_old, 3),
            l_bound=0.050,
            l_bound_driver="极小索引读写 (<0.05 µs @ 4 TB/s, 纯发射/向量延迟墙)",
            proven_saving=round(exp_old - exp_new, 3),
            remaining_max_above_l=round(exp_new - 0.050, 3),
            max_speedup_from_best=None,
            empty_or_proxy_note=(
                f"短窗 {w8a_c0['expand']['short']['old_us']:.2f}->{w8a_c0['expand']['short']['new_us']:.2f} µs (2.34×)；"
                "但 8 卡整图合并后仅省 -0.011 ms（被并行算子掩盖）"
            ),
            diagnosis="单核 2.22× 提速干净落地，但也证明非独占/被重叠小核的单核收益不能线性乘以 19 层外推整图",
            provenance=".glm53-integration/mk-dspark-118/ds7-116-wave8a-evidence/card0-summary.json",
        )
    )

    # A10. W8 K5 mHC 8+8 Sibling Split (116 Card 2, 100-pair ABBA — JUST VERIFIED!)
    k5 = json.loads((DS7_ROOT / "ds7-116-k5-mhc88-evidence/card2.json").read_text(encoding="utf-8"))
    k5_st = k5["standalone"]
    k5_ch = k5["chain"]
    k5_cur = float(k5_st["stock_p50_us_per_site"])
    k5_u = float(k5_st["candidate_p50_us_per_site"])
    k5_pair_gain = float(k5_st["paired_p50_speedup_us_per_site"])
    k5_chain_gain_ms = float(k5["projected_chain_gain_ms_148_sites"])
    entries.append(
        KernelBracketEntry(
            entry_id="w8_k5_mhc_split88",
            scenario="10T_W8_DSpark7",
            operator="mHC 8+8 兄妹拆分 (K5, 148 稳态站点, 116 Card 2)",
            role="proven_gain",
            contract_scope="116 Card 2, 100 对 ABBA/BAAB, 保留窄依赖 project，拆分 8-AIV hin/norm/mxquant || 8-AIV post/Sinkhorn，5 路输出 0 字节差",
            unit="us",
            t_cur=round(k5_cur, 3),
            u_proven=round(k5_u, 3),
            paired_delta_proven=round(-k5_pair_gain, 3),
            l_bound=round(mhc_l_us, 3),
            l_bound_driver=f"HBM 4.0 TB/s ({mhc_bytes / 1e6:.2f} MB 权重; 0 额外 HBM workspace)",
            proven_saving=round(k5_pair_gain, 3),
            remaining_max_above_l=round(k5_u - mhc_l_us, 3),
            max_speedup_from_best=round(k5_u / mhc_l_us, 1),
            empty_or_proxy_note=(
                f"8 站点链实测 {k5_ch['stock_p50_us_per_site']:.2f}->{k5_ch['candidate_p50_us_per_site']:.2f} µs/site "
                f"(配对 -{k5_ch['paired_p50_speedup_us_per_site']:.3f} µs/site，148 站折算 -{k5_chain_gain_ms:.3f} ms，低于原乐观预期 -0.28~-0.42 ms)"
            ),
            diagnosis="相比 Wave 8B 32-MIX 全融合惨败 (+14.31 µs)，8+8 拆出 Sinkhorn 干净拿到真收益；同时链式实测把整图收益真实收敛在 ~0.12 ms",
            provenance=".glm53-integration/mk-dspark-118/ds7-116-k5-mhc88-evidence/card2.json",
        )
    )

    # A11. W8 Wave P4 Draft Compact 18-Page FIA + Fused Prep (118 Card 0, 255K)
    fia_sum = json.loads((DS7_ROOT / "ds7-118-p4-draft-fia-evidence/summary.json").read_text(encoding="utf-8"))
    fia_255k = fia_sum["compact"]["abba"]["255000"]["metrics"]["device_ms"]
    fia_8968 = fia_sum["compact"]["abba"]["8968"]["metrics"]["device_ms"]
    prep_prod = fia_sum["pre_replay"]["production_fused"]["device_ms"]
    fia_cur = float(fia_255k["baseline_p50"])
    fia_u = float(fia_255k["candidate_p50"])
    fia_gain = float(fia_255k["paired_gain_p50"])
    entries.append(
        KernelBracketEntry(
            entry_id="w8_p4_draft_compact_fia",
            scenario="10T_W8_DSpark7",
            operator="Wave P4 3L Draft 紧凑 18 页 FIA + 融合 Prep (118 Card 0)",
            role="proven_gain",
            contract_scope="118 Card 0, 100 组 ABBA, 真实 3 层 Qwen3DSparkModel ACLGraph, 128..255K 25 次变长回放 0 字节差",
            unit="ms",
            t_cur=round(fia_cur, 3),
            u_proven=round(fia_u, 3),
            paired_delta_proven=round(-fia_gain, 3),
            l_bound=None,
            l_bound_driver="3L Draft 整图 (含 BF16 lm_head 356 µs + MLP 315 µs + QKV 182 µs)",
            proven_saving=round(fia_gain, 3),
            remaining_max_above_l=None,
            max_speedup_from_best=None,
            empty_or_proxy_note=(
                f"8,968 KV ({fia_8968['baseline_p50']:.3f}->{fia_8968['candidate_p50']:.3f} ms) 与 255K 完全长度无关；"
                f"另含 Fused Prep 设备 {prep_prod['baseline_p50']:.3f}->{prep_prod['candidate_p50']:.3f} ms (-{prep_prod['paired_gain_p50']:.3f} ms)"
            ),
            diagnosis="彻底消灭 FlashAttnMetadata/Cummax/clamp 为 0 µs；且实证 Draft Compact FIA 在 8K 与 255K 完全等价",
            provenance=".glm53-integration/mk-dspark-118/ds7-118-p4-draft-fia-evidence/summary.json",
        )
    )

    # A12. W8 Wave P4 Draft Fused Markov Sample (118 Card 1) + L2 Artifact Warning
    mk_sum = json.loads((DS7_ROOT / "ds7-118-p4-markov-evidence/summary.json").read_text(encoding="utf-8"))
    mk_iso = mk_sum["validation"]["isolated_abba"]
    mk_full = mk_sum["validation"]["full_draft_abba"]
    mk_cur = float(mk_iso["native_p50_us"])
    mk_u = float(mk_iso["fused_p50_us"])
    mk_gain = float(mk_iso["paired_gain_p50_us"])
    entries.append(
        KernelBracketEntry(
            entry_id="w8_p4_draft_fused_markov",
            scenario="10T_W8_DSpark7",
            operator="Wave P4 Draft 融合 Markov 采样 (118 Card 1, 7× 投影链)",
            role="proven_gain",
            contract_scope="118 Card 1, 100 组 ABBA, 2 阶段 Triton 融合 Add+NotEqual+MaskedFill+ArgMaxV2 (核数 49->35), 0/196 token 差",
            unit="us",
            t_cur=round(mk_cur, 3),
            u_proven=round(mk_u, 3),
            paired_delta_proven=round(-mk_gain, 3),
            l_bound=126.050,
            l_bound_driver="7× BF16 Markov 投影实测 126.05 µs (79.3 MB × 7 命中 128 MiB L2 = 4.40 TB/s，非 HBM 超频!)",
            proven_saving=round(mk_gain, 3),
            remaining_max_above_l=round(mk_u - 126.050, 3),
            max_speedup_from_best=round(mk_u / 126.050, 2),
            empty_or_proxy_note=(
                f"整图 Draft ABBA {mk_full['native_p50_us']:.1f}->{mk_full['fused_p50_us']:.1f} µs (-{mk_full['paired_gain_p50_us']:.1f} µs)；"
                "重要辟谣：4.404 TB/s 是 75.6 MiB 权重重复读 7 次命中 128 MiB L2，不可误作冷 HBM 上限"
            ),
            diagnosis="14 次 Triton 发射气泡仍留 ~72 µs (197.9 vs 126.1 µs)，单持久核可再切 ~50–70 µs；且拆穿 4.40 TB/s L2 误判",
            provenance=".glm53-integration/mk-dspark-118/ds7-118-p4-markov-evidence/summary.json",
        )
    )

    # A13. W8 NEGATIVE COUNTEREXAMPLE: C8 SFA Multi-Head Split (116 Card 0, 255K)
    sfa_255k = w8a_c0["sfa_us"]["2040"]
    sfa_h64 = float(sfa_255k["64"])
    sfa_h16 = float(sfa_255k["16"])
    sfa_h8 = float(sfa_255k["8"])
    entries.append(
        KernelBracketEntry(
            entry_id="w8_sfa_multihead_falsified",
            scenario="10T_W8_DSpark7",
            operator="[反例] C8 SFA W8 多头拆分 (H64->H16/H8, 255K 2,040 页)",
            role="falsified_counterexample",
            contract_scope="116 Card 0, 255K 2,040 页, BF16 逐位一致, 尝试放开 8->16/32/64 MIX 核",
            unit="us",
            t_cur=round(sfa_h64, 3),
            u_proven=round(sfa_h16, 3),
            paired_delta_proven=round(sfa_h16 - sfa_h64, 3),
            l_bound=None,
            l_bound_driver="64:1 GQA 拆核导致 2,048 离散 KV 访存重复 2×/4× (H8 暴涨至 159.25 µs)",
            proven_saving=round(sfa_h64 - sfa_h16, 3),
            remaining_max_above_l=None,
            max_speedup_from_best=None,
            empty_or_proxy_note=(
                f"H64={sfa_h64:.2f} / H32={float(sfa_255k['32']):.2f} / H16={sfa_h16:.2f} / H8={sfa_h8:.2f} µs；"
                "原预期省 0.50–0.70 ms，实测最好仅 -2.44 µs/L (低于 15 µs 门槛)，H8 反慢 +70.97 µs"
            ),
            diagnosis="反例铁证：看到 8/32 MIX 利用率低 (25%) 不能凭直觉外推“翻倍核数必提速”——GQA 64:1 拆头会成倍放大离散 KV HBM 流量",
            provenance=".glm53-integration/mk-dspark-118/ds7-116-wave8a-evidence/card0-summary.json",
        )
    )

    # A14. W8 NEGATIVE COUNTEREXAMPLE: Wave 8B mHC 32-MIX Full Fusion (116 Card 0)
    w8b_d = json.loads((DS7_ROOT / "ds7-116-wave8b-evidence/evidence/disjoint-acl.json").read_text(encoding="utf-8"))
    w8b_s1 = w8b_d["sites"]["1"]["timing"]
    w8b_s8 = w8b_d["sites"]["8"]["timing"]
    entries.append(
        KernelBracketEntry(
            entry_id="w8_mhc_32mix_fused_falsified",
            scenario="10T_W8_DSpark7",
            operator="[反例] mHC 32-MIX 全融合 (Wave 8B, 8 站点链)",
            role="falsified_counterexample",
            contract_scope="116 Card 0, 100 对 ABBA/BAAB, 64 独占 epoch 槽位全融合 project+reduce, 3 种子×64 回放 0 字节差",
            unit="us",
            t_cur=round(float(w8b_s8["stock_p50_us_per_site"]), 3),
            u_proven=round(float(w8b_s8["stock_p50_us_per_site"]), 3),
            paired_delta_proven=round(-float(w8b_s8["paired_p50_speedup_us_per_site"]), 3),
            l_bound=None,
            l_bound_driver=f"候选 8 站点链暴涨至 {float(w8b_s8['fused_p50_us_per_site']):.2f} µs/site (单站 {float(w8b_s1['stock_p50_us_per_site']):.2f}->{float(w8b_s1['fused_p50_us_per_site']):.2f} µs)",
            proven_saving=round(float(w8b_s8["paired_p50_speedup_us_per_site"]), 3),
            remaining_max_above_l=None,
            max_speedup_from_best=None,
            empty_or_proxy_note=(
                "另含 3 项 Wave P4/夜间证伪：副流预装 KDA (Arm B2/B3) 因 HBM 争抢拖慢 Draft +0.201 ms 净仅 -0.003 ms；"
                "G3 KDA S0 融合量化反慢 +1.10/+2.17 µs/L；mHC 传递等待剪枝仅省 0.056 µs/站"
            ),
            diagnosis="反例铁证：软件 bypass-dcache 64 槽轮询反超硬件计数器交接 (2.65 µs)，且 reads(all) 把相邻 post 依赖边从 320 炸到 28,672 对，彻底破坏跨站流水",
            provenance=".glm53-integration/mk-dspark-118/ds7-116-wave8b-evidence/evidence/disjoint-acl.json",
        )
    )

    # A15a. W8 K1 W13 In-Place Panel-NZ (116 Card 1, 100-pair ABBA — split cleanly from W2!)
    k1_sum = json.loads((DS7_ROOT / "ds7-116-k1-w13w2-evidence/summary.json").read_text(encoding="utf-8"))
    k1_w13 = k1_sum["w13"]["timing"]["balanced-128"]["wave7-to-w13-nz"]
    k1_w2 = k1_sum["w2"]["timing"]["balanced-128"]["w2-nz"]
    k1_comb_75 = float(k1_sum["projected_wave7_75_layers_gain_ms"]["balanced-128"])
    entries.append(
        KernelBracketEntry(
            entry_id="w8_k1_w13_panel_nz",
            scenario="10T_W8_DSpark7",
            operator="K1 W13 原地 Panel-NZ + Chunk64 (116 Card 1, 75L)",
            role="proven_gain",
            contract_scope="116 Card 1, 8 冷权重库 (>128 MiB L2), balanced-128, 100 对 ABBA, 0 额外 HBM, 0 bit 差",
            unit="us",
            t_cur=round(float(k1_w13["baseline_us_per_layer"]), 3),
            u_proven=round(float(k1_w13["candidate_us_per_layer"]), 3),
            paired_delta_proven=round(-float(k1_w13["paired_gain_us_per_layer"]), 3),
            l_bound=round(w13_l_us, 3),
            l_bound_driver=f"HBM 4.0 TB/s ({w13_7exp_bytes / 1e6:.2f} MB; 116 冷读参考 3.12 TB/s = 60.0 µs)",
            proven_saving=round(float(k1_w13["paired_gain_us_per_layer"]), 3),
            remaining_max_above_l=round(float(k1_w13["candidate_us_per_layer"]) - w13_l_us, 3),
            max_speedup_from_best=round(float(k1_w13["candidate_us_per_layer"]) / w13_l_us, 2),
            empty_or_proxy_note=(
                f"W13 有效带宽 {k1_w13['baseline_effective_TBps']:.2f}->{k1_w13['candidate_effective_TBps']:.2f} TB/s"
                f"（纯 ND->NZ 占 +14.20 µs；单卡 75L 线性外推 +{(k1_w13['paired_gain_us_per_layer'] * 75 / 1e3):.3f} ms，W2 另见下行）"
            ),
            diagnosis="W13 原地 Panel-NZ 把有效带宽拉到 2.95–2.97 TB/s（距 4.0 TB/s 芯片峰值 <=1.36×），零额外显存且 0 bit 差",
            provenance=".glm53-integration/mk-dspark-118/ds7-116-k1-w13w2-evidence/summary.json",
        )
    )

    # A15b. W8 K1 W2 In-Place Panel-NZ (116 Card 1, 100-pair ABBA — explicit separate row!)
    entries.append(
        KernelBracketEntry(
            entry_id="w8_k1_w2_panel_nz",
            scenario="10T_W8_DSpark7",
            operator="K1 W2 原地 Panel-NZ (116 Card 1, 75L)",
            role="proven_gain",
            contract_scope="116 Card 1, 8 冷权重库 (>128 MiB L2), balanced-128, 100 对 ABBA, 0 额外 HBM, 0 bit 差",
            unit="us",
            t_cur=round(float(k1_w2["baseline_us_per_layer"]), 3),
            u_proven=round(float(k1_w2["candidate_us_per_layer"]), 3),
            paired_delta_proven=round(-float(k1_w2["paired_gain_us_per_layer"]), 3),
            l_bound=round(w2_l_us, 3),
            l_bound_driver=f"HBM 4.0 TB/s ({w2_7exp_bytes / 1e6:.2f} MB; 116 冷读参考 3.12 TB/s = 30.0 µs)",
            proven_saving=round(float(k1_w2["paired_gain_us_per_layer"]), 3),
            remaining_max_above_l=round(float(k1_w2["candidate_us_per_layer"]) - w2_l_us, 3),
            max_speedup_from_best=round(float(k1_w2["candidate_us_per_layer"]) / w2_l_us, 2),
            empty_or_proxy_note=(
                f"W2 独立配对省时 +{k1_w2['paired_gain_us_per_layer']:.2f} µs/层；"
                f"与 W13 合并 75L 单卡线性投影 +{k1_comb_75:.3f} ms（balanced-128 不代表所有层/路由分布）"
            ),
            diagnosis="W2 原地 Panel-NZ 压至 39.78 µs（距 4.0 TB/s 芯片峰值 <=1.70×），与 W13 分行核算不混口径",
            provenance=".glm53-integration/mk-dspark-118/ds7-116-k1-w13w2-evidence/summary.json",
        )
    )

    # A16. W8 K7 C8 q_b TN=512 (T=43->32 1 wave!) + TinyQuant T=8->1 (116 Card 3)
    k7_sum = json.loads((DS7_ROOT / "ds7-116-k7-qb-quant-evidence/summary.json").read_text(encoding="utf-8"))
    k7_qb_base, k7_qb_cand = [float(x) for x in k7_sum["qb_card3"]["stock_and_candidate_p50_us"]]
    k7_qb_gain = float(k7_sum["qb_card3"]["paired_gain_p50_us"])
    k7_qb_l_us = (2048 * 16384 * (1 + 1 / 32) / (4.0 * TB_SI)) * 1e6  # 8.651 us
    entries.append(
        KernelBracketEntry(
            entry_id="w8_k7_c8_qb_tn512",
            scenario="10T_W8_DSpark7",
            operator="K7 C8 q_b TN=512 单波次 (T=43->32, 116 Card 3, 18L)",
            role="proven_gain",
            contract_scope="116 Card 3, 9 轮换权重库 (311 MB > L2), 100 对 ABBA, 0 字节差",
            unit="us",
            t_cur=round(k7_qb_base, 3),
            u_proven=round(k7_qb_cand, 3),
            paired_delta_proven=round(-k7_qb_gain, 3),
            l_bound=round(k7_qb_l_us, 3),
            l_bound_driver="HBM 4.0 TB/s (34.60 MB MXFP8+scale)",
            proven_saving=round(k7_qb_gain, 3),
            remaining_max_above_l=round(k7_qb_cand - k7_qb_l_us, 3),
            max_speedup_from_best=round(k7_qb_cand / k7_qb_l_us, 2),
            empty_or_proxy_note=(
                f"波次量子化经典正例：T=43 (32+11 两波) -> T=32 (单波) 直接省 -28.1% (18L +{k7_sum['qb_card3']['projected_18_layer_gain_ms']:.3f} ms)；"
                "同卡另证 TinyQuant (8,128) T=8->1: 4.32->3.79 µs (-0.52 µs)，以及 PACK_KDA_FGB=1 复测反慢 +4.76 µs"
            ),
            diagnosis="直接验证“消灭第二波次尾核”的非线性切分收益；同时同卡复证不减波次的 FGB 打包必退化",
            provenance=".glm53-integration/mk-dspark-118/ds7-116-k7-qb-quant-evidence/summary.json",
        )
    )

    # A17. W8 NEGATIVE COUNTEREXAMPLE: K2 Router Split-K 32+1 (116 Card 0)
    k2_sum = json.loads((DS7_ROOT / "ds7-116-k2-router-evidence/summary.json").read_text(encoding="utf-8"))
    k2_ser = k2_sum["timing"]["single_layer_static_serial_run"]
    k2_def = k2_sum["timing"]["single_layer_static_default_stream"]
    k2_stock = float(k2_ser["stock_p50_us"])
    k2_cand = float(k2_ser["fused_p50_us"])
    entries.append(
        KernelBracketEntry(
            entry_id="w8_k2_router_splitk_falsified",
            scenario="10T_W8_DSpark7",
            operator="[反例] K2 MoE Router 32 核 Split-K + 融合 TopK (116 Card 0)",
            role="falsified_counterexample",
            contract_scope="116 Card 0, 100 对 ABBA, 32 AIC Split-K (K=192) + 57 KB FP32 partial + 1 AIV Reduce/TopK/Routes",
            unit="us",
            t_cur=round(k2_stock, 3),
            u_proven=round(k2_stock, 3),
            paired_delta_proven=round(float(k2_ser["paired_delta_p50_us"]), 3),
            l_bound=0.172,
            l_bound_driver="HBM 4.0 TB/s (0.69 MB BF16 权重; 实测由 K-loop/骨架与 32->1 归约屏障主导)",
            proven_saving=round(-float(k2_ser["paired_delta_p50_us"]), 3),
            remaining_max_above_l=None,
            max_speedup_from_best=None,
            empty_or_proxy_note=(
                f"原乐观预测 -0.85~-1.25 ms；实测单流仅省 -{float(k2_def['paired_gain_us_per_layer']):.3f} µs，串行反慢 +{float(k2_ser['paired_delta_p50_us']):.3f} µs "
                f"({k2_stock:.2f}->{k2_cand:.2f} µs)，且 8 层单图报 507015 失败"
            ),
            diagnosis="反例铁证：极小矩阵 (0.69 MB) 做 32 核 Split-K 引入 57 KB FP32 partial 落盘 + 32->1 屏障 + 1-AIV 归约，完全吞掉 4->32 并行红利",
            provenance=".glm53-integration/mk-dspark-118/ds7-116-k2-router-evidence/summary.json",
        )
    )

    # =========================================================================
    # GROUP B: Classic Methodology Benchmarks across 10T BS4 & 45L BS1 (Astra's 4 Pillars)
    # =========================================================================

    # B1. 10T BS4 W13 (single-card owner1, 45 routed rows, 6 active experts, real PMU 153 MiB)
    w13_bs4_bytes = 6 * 2 * ((6144 * 4096 // 2) + (6144 * 4096 // 32))  # 160,432,128 B = 153.0 MiB
    w13_bs4_l_us = (w13_bs4_bytes / (4.0 * TB_SI)) * 1e6  # 40.1080 us
    entries.append(
        KernelBracketEntry(
            entry_id="bs4_w13_owner1_pmu",
            scenario="10T_BS4",
            operator="10T BS4 裸 W13 (owner1, 45 行, 6 活专家, 同输入 PMU)",
            role="narrow_ceiling",
            contract_scope="118 单卡 owner1 真实路由 (45 routed rows, 6 experts), 32 W13 tiles 首入到末出 P50, PMU 实读 152.91–153.15 MiB",
            unit="us",
            t_cur=55.293,
            u_proven=55.293,
            paired_delta_proven=0.0,
            l_bound=round(w13_bs4_l_us, 3),
            l_bound_driver="HBM 4.0 TB/s (160.43 MB = 153.0 MiB 实测 PMU 验证)",
            proven_saving=0.0,
            remaining_max_above_l=round(55.293 - w13_bs4_l_us, 3),
            max_speedup_from_best=round(55.293 / w13_bs4_l_us, 3),
            empty_or_proxy_note="取代跨批 W13+W2 0.07 ms 粗估：输入、字节、rank、端点全部同批可复核",
            diagnosis="同边界裸 W13 最多省 15.185 µs (<=1.379×)；PMU 实读已贴近 1× 权重，验证用必读字节封死窄上限的方法论",
            provenance="outputs/night-20261204-bs4/w13-pmu-118/perf-result.md",
        )
    )

    # B2. 10T BS4 LI P8 (merge reorder proven structural gain)
    li_1l_l_us = max((64480 * 132 / (4.0 * TB_SI)) * 1e6, (4 * 32 * 64480 * 128 * 2.0 / (974.0 * TB_SI)) * 1e6)
    sfa_1l_l_us = max((2051 * 528 / (4.0 * TB_SI)) * 1e6, (8198 * 64 * 1024 * 2.0 / (487.0 * TB_SI)) * 1e6)
    li_sfa_1l_serial_l_us = li_1l_l_us + sfa_1l_l_us  # 2.169 + 2.207 = 4.376 us (TopK feeds SFA serially)
    entries.append(
        KernelBracketEntry(
            entry_id="bs4_li_p8_reorder",
            scenario="10T_BS4",
            operator="10T BS4 LI->SFA 单层 P8 (AIV 队列重排正例)",
            role="proven_gain",
            contract_scope="118 共享前缀留出组，首 score tile 到末 SFA 完成，算法与 P8 切分完全不变，仅消 merge 抢占 AIV",
            unit="us",
            t_cur=155.354,
            u_proven=119.807,
            paired_delta_proven=-34.173,
            l_bound=round(li_sfa_1l_serial_l_us, 3),
            l_bound_driver=f"LI Cube ({li_1l_l_us:.2f}) + SFA Cube ({sfa_1l_l_us:.2f}) = {li_sfa_1l_serial_l_us:.2f} µs (结构瓶颈在核组到齐与队列)",
            proven_saving=34.173,
            remaining_max_above_l=round(119.807 - li_sfa_1l_serial_l_us, 3),
            max_speedup_from_best=None,
            empty_or_proxy_note="全图 19 层 LI->SFA 整段置零，8 卡逐帧图尾上限 6.76–6.80 ms/步 (代入 P32/H8 预测省 1.52–1.56 ms)",
            diagnosis="不动算子核、仅调 merge 队列即在留出组实证省 34.173 µs (模型预测 35.025 µs)，验证“等价实现给出可达端 U”",
            provenance="dev_docs/megakernel-performance-model/2026-12-09-10t-bs4-li-tile-replay.md",
        )
    )

    # B3. 45L BS1 Pooled SFA (4-VEC real gather falsified!) & 10T SFA 3-node split falsified
    entries.append(
        KernelBracketEntry(
            entry_id="45l_sfa_4vec_falsified",
            scenario="45L_BS1",
            operator="[反例] 45L Pooled SFA 四 VEC 真 Gather (11L 整图复核)",
            role="falsified_counterexample",
            contract_scope="118 八卡 255K，11 层从 LI 产出到 transpose 起点完整生产-消费链（含 gather+同步+MIX）",
            unit="ms",
            t_cur=0.573,
            u_proven=0.562,
            paired_delta_proven=-0.011,
            l_bound=0.006,
            l_bound_driver="HBM 4.0 TB/s (23.07 MB BF16 KV = 0.006 ms; 仅有效载荷底线)",
            proven_saving=0.011,
            remaining_max_above_l=0.556,
            max_speedup_from_best=None,
            empty_or_proxy_note="预排代理看似省 14 µs/层，但纳入真 gather (0.1335 ms) 与等待后 8 卡整图 10.3994 vs 10.3770 ms (11L 仅省 0.0106 ms)，已停止；同类反例：10T SFA 拆三节点反慢 +10.070 µs (64.07->75.40 µs)",
            diagnosis="最重要的方法论警示：有效带宽低 (0.04 TB/s) 绝不等于“拆核/预取必能省一半”——只有完整生产-消费链才能充当 U",
            provenance="dev_docs/glm53-flash-w4a4-va/2026-11-22-118-255k-decode-40pct.md#L420",
        )
    )

    # B4. 10T BS4 KDA (Recurrent + Writeback combined contract clue)
    va_sum = json.loads((REPO_ROOT / "outputs/118-bs4-c60436/bs4-profile-alignment/va/summary.json").read_bytes())["slowest"]["layer_sums_ms"]
    mk_sum = json.loads((REPO_ROOT / "outputs/118-bs4-c60436/bs4-profile-alignment/mk/summary.json").read_bytes())["slowest"]["layer_sums_ms"]
    va_kda_rw = float(va_sum["kda_recurrent_us"]["p50"]) + float(va_sum["kda_writeback_us"]["p50"])
    mk_kda_rw = float(mk_sum["kda_recurrent_us"]["p50"]) + float(mk_sum["kda_writeback_us"]["p50"])
    kda_bs4_1r1w_ms = (59 * 4 * 64 * 128 * 128 * 4 * 2 / (4.0 * TB_SI)) * 1e3  # 0.4949 ms
    entries.append(
        KernelBracketEntry(
            entry_id="bs4_kda_recurrent_writeback_clue",
            scenario="10T_BS4",
            operator="10T BS4 KDA 递推+写回合并契约 (59L, VA vs MK 线索)",
            role="impl_gap_clue",
            contract_scope="59L BS4 FP32 状态更新+写回（跨批线索：VA 32 步与 MK 3 帧为不同批且状态布局契约待同卡配对，故暂不记为已证 U）",
            unit="ms",
            t_cur=round(mk_kda_rw, 3),
            u_proven=None,
            paired_delta_proven=None,
            l_bound=round(kda_bs4_1r1w_ms, 3),
            l_bound_driver="HBM 4.0 TB/s (1.980 GB 1R+1W 状态底线)",
            proven_saving=None,
            remaining_max_above_l=round(mk_kda_rw - kda_bs4_1r1w_ms, 3),
            max_speedup_from_best=round(mk_kda_rw / kda_bs4_1r1w_ms, 2),
            empty_or_proxy_note=(
                f"跨批对照线索：VA 合并 {va_kda_rw:.3f} ms (rec {va_sum['kda_recurrent_us']['p50']:.3f} + wb {va_sum['kda_writeback_us']['p50']:.3f}) "
                f"vs MK 合并 {mk_kda_rw:.3f} ms (rec {mk_sum['kda_recurrent_us']['p50']:.3f} + wb {mk_sum['kda_writeback_us']['p50']:.3f})"
            ),
            diagnosis=f"VA profiling 照妖镜：MK 合并比 VA 慢 ~{mk_kda_rw - va_kda_rw:.2f} ms（写回单差 ~0.90 ms）；结合 W8 KDA S0 实证 (-5.12 ms)，须先做同状态契约单卡配对再记入已证空间 U",
            provenance="outputs/118-bs4-c60436/bs4-profile-alignment/report.md#L21",
        )
    )

    return entries


def format_brackets_markdown(
    brackets: list[KernelBracketEntry],
    dspark7_stages: list[DSpark7EightCardStage],
    p4_timing: dict[str, float],
    wave7_trace: dict[str, Any] | None = None,
) -> str:
    """Render Track 1 v5 Section 4: BS1 DSpark-7 Full Progression (60.9 -> 33.68 ms) & AscendC Kernel Brackets."""
    lines: list[str] = [
        "---",
        "",
        "## 4. 主线 1 核心进阶：BS1 DSpark-7 实测全链路演进（60.9 → 33.68 ms）+ AscendC 算子夹逼表",
        "",
        "> **方法论（2026-12-11 与 Astra `01a25995` 对齐 + 结合 `33dc7113` Wave P4 Full 实测）**：",
        "> 不再拿单一 `2.741 TB/s` 微测当全网通用天花板，也不靠拍脑袋猜效率系数；对同一工作负载与输入输出契约，用**下界 $L_{\\mathcal{A}}$**（硬件峰值 + AscendC 源码/tiling/PMU 约束）和**最快完整正确实证 $U$** 从两端夹逼最优实现 $T_{\\mathcal{A}}^{*}$：",
        "> $$L_{\\text{chip}} \\le L_{\\mathcal{A}} \\le T_{\\mathcal{A}}^{*} \\le U \\le T_{\\text{cur}} \\quad \\Longrightarrow \\quad \\text{可挖空间区间 } \\big[\\underbrace{T_{\\text{cur}} - U}_{\\text{已证可拿}},\\; \\underbrace{T_{\\text{cur}} - L_{\\mathcal{A}}}_{\\text{理论最大}}\\big].$$",
        "> **铁律**：只有完成相同输入→输出契约的完整正确实现才能充当 $U$；纯读权重代理、预排代理或 L2 命中热读（如 `markov_w2 4.40 TB/s`）仅作诊断线索。",
        "",
        "### 4.1 当前主攻线：116 八卡 BS1 DSpark-7 (10T E56 W8) 全链路实测演进（D2 `60.9` → P2 `36.26` → Wave P4 Full `33.68 ms`）",
        "",
        "> 数据直接解析自 `outputs/dspark/116-wave9abcd-20261209/` 与 `.glm53-integration/mk-dspark-118/ds7-116-*-evidence/summary.json`（均为 116 同机 `short` 8,960 前缀、`--max-model-len 9216`、3-rep 无 profiling 正式 `measure`：`n=744` 2 行 + `n=56` 8 行，`avg_accepted=2.42`）。",
        "> **口径与一致性边界明示**：① `Arm D2` 纯图不含 `lm_head`，其余各臂纯图均含图内 BF16 `lm_head` (`1.903 GB / 0.611 ms`)；② **Phase 2 (`36.259 ms`)** 为严格 Arm D2 `2,048/2,048` token 逐位一致最优；**Wave P2.5 → P4 Full (`33.677 ms`)** 为 10T dummy 权重 opt-in 零同步路径（与 VA+MegaMoE `34.039 ms` 的短窗实测点差为 `-0.362 ms`，未作生产权重已证优势断言）；③ 短窗 `8,960` 与长窗 `255K` 的物理 HBM 峰值仅差 **`0.039 ms`**（`19L LI` 1× 共享字节），实机硬件 `19L LI` 差约 **`+0.73 ms`**（Draft Compact FIA 实测长度无关 `1.503 vs 1.504 ms`）。",
        "",
        "| 里程碑 / 实测臂 | 图算子数 | 一致性口径 | 纯图 `graph_device` (ms) | 2 行 ITL P50 / P95 (ms) | 8 行 ITL P50 / P95 (ms) | 图外净暴露 (ms) | $A=2$ / $A=8$ 单 tok | 关键变化 |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for st in dspark7_stages:
        ops_s = f"{st.ops_count:,}" if st.ops_count is not None else "—"
        gd = f"**{st.graph_device_p50_ms:.3f}**" if st.graph_device_p50_ms is not None else "—"
        i2_s = f"**{st.itl_2row_p50_ms:.3f}**" + (f" / {st.itl_2row_p95_ms:.2f}" if st.itl_2row_p95_ms is not None else "")
        if st.itl_8row_p50_ms is not None:
            i8_s = f"{st.itl_8row_p50_ms:.3f}" + (f" / {st.itl_8row_p95_ms:.2f}" if st.itl_8row_p95_ms is not None else "")
        else:
            i8_s = "—"
        og2 = f"**{st.offgraph_2row_ms:.3f}**" if st.offgraph_2row_ms is not None else "—"
        tok_s = f"{st.per_tok_a2_ms:.2f} / **{st.per_tok_a8_ms:.2f}** ms" if st.per_tok_a8_ms is not None else f"{st.per_tok_a2_ms:.2f} / — ms"
        tier_lbl = {"D2_exact": "D2 逐位一致", "10T_zero_sync": "10T 零同步", "VA_reference": "VA 外部锚点"}[st.parity_tier]
        lines.append(
            f"| **{st.arm}** | {ops_s} | `{tier_lbl}` | {gd} | {i2_s} | {i8_s} | {og2} | {tok_s} | {st.key_change} |"
        )
    lines.append("")
    lines.append(
        f"**最新 Wave P4 Full (`ds7-116-p4-full-8card-evidence`, `diag` n=248/256) 图外细拆中位数**："
        f"`graph_device = {p4_timing.get('graph_device', 0):.3f} ms` · `replay_ms (3L Draft) = {p4_timing.get('replay_ms', 0):.3f} ms` · "
        f"`draft_propose_host = {p4_timing.get('draft_propose_host', 0):.3f} ms` · `stage_stream = {p4_timing.get('stage_stream', 0):.3f} ms` · "
        f"`stage_enqueue = {p4_timing.get('stage_enqueue', 0):.3f} ms` · `prepare = {p4_timing.get('prepare', 0):.3f} ms` · "
        f"`import_enqueue = {p4_timing.get('import_enqueue', 0):.3f} ms` · `ready_agreement = {p4_timing.get('ready_agreement', 0):.4f} ms` · "
        f"`commit_cache_submit = {p4_timing.get('commit_cache_submit', 0):.3f} ms` · `draft_end->target_start = {p4_timing.get('draft_end_to_target_start', 0):.3f} ms`。"
        f"相比早期 `fix1`（图外 `22.34 ms`）与旧 `P3`（图外 `13.43 ms`），**图外净暴露已压缩至 `2.927 ms`（-86.9% vs fix1）**；"
        f"其中 `~1.53 ms` 为 3 层 Draft NPU 实算、`0.284 ms` 为 `stage_stream` 拷贝 `247.5 MB` KDA 状态、剩余 `~1.1 ms` 为宿主/屏障尾泡——"
        f"**主战场已彻底回归 `30.750 ms` 纯主图内部！**"
    )
    lines.append("")

    if wave7_trace:
        lines.append(
            f"### 4.2 116 八卡 1ns 硬件 Trace 真相：Wave 7 `2,511 ops` 纯图拆解（稳态跨度 `{wave7_trace['steady_span_p50_ms']:.3f} ms` / `graph_device 30.750 ms`）"
        )
        lines.append("")
        lines.append(
            f"> 直接解析自 `ds7-116-wave7-applied-trace/op-family-comparison.csv` & `comparison.json`（计划 SHA `{wave7_trace['plan_sha256'][:12]}…`，与 Wave P4 Full 完全同图）："
            f"稳态跨度 **`{wave7_trace['steady_span_p50_ms']:.3f} ms`** = 单族独占 **`{wave7_trace['single_family_p50_ms']:.3f} ms`** + 多族重叠 **`{wave7_trace['overlap_p50_ms']:.3f} ms`** + 全核空等 **`{wave7_trace['idle_p50_ms']:.3f} ms`**；"
            f"KDA 旁路小投影晚完已从 Wave 5 的 `472/472` 清零至 **`{wave7_trace['kda_side_late_count']}/{wave7_trace['kda_side_observations']}`**（中位提前 `{abs(wave7_trace['kda_side_signed_median_us']):.1f} µs`）。"
            f"全核空等 Top-3 边界："
            + " · ".join(f"`{x['boundary']}` (`{x['p50_ms']:.3f} ms`)" for x in wave7_trace["idle_top5"][:3])
            + "。"
        )
        lines.append("")
        lines.append("| 算子族（2,511 ops 实图） | 层数 | 逐层 P50 累计 (ms) | **稳态独占 P50 (ms)** | 较 Wave 5 变化 (ms) | 主线 1 诊断与 30 ms 攻坚指向 |")
        lines.append("| --- | ---: | ---: | ---: | ---: | --- |")
        diag_notes = {
            "W13": "第 1 大瓶颈 (CP `6.191 ms`)；壁钟 `2.30 TB/s` / 32核 `2.57 TB/s`，ND 步进 + 27/74 层 4 核空转 + >32 行二次扫权重 → **K1 Panel-NZ + 8-strip/Chunk64**",
            "W2": "第 2 大瓶颈 (CP `3.086 ms`)；壁钟 `2.25 TB/s` / 32核 `2.33 TB/s` → **K1 原地 Panel-NZ**",
            "KDA QKV": "CP `2.900 ms`；32 核冷读已达 `3.03 TB/s`（逼近 116 真实冷 HBM 天花板 `~3.1 TB/s`）",
            "C8 matmuls": "C8 O `2.99 TB/s` (近顶)；但 `q_b (16384×2048)` T=43 两波尾 (`1.51 TB/s`) → **K7 TN=512 单波次**",
            "C8 SFA": "CP `1.175 ms`；255K 多头拆核已被 Wave 8A 证伪 (GQA 64:1 重复访存)，保持 H64",
            "KDA S0 v3": "CP `1.069 ms` (`21.1 µs/L`)；已从早期 `152.3 µs` 狂砍 7×，后续主要消除图外 `247.5 MB` stage 拷贝",
            "KDA O": "CP `1.052 ms` (`2.51 TB/s` 壁钟 / `2.86 TB/s` 32核)；原地 repack 省出 HBM 后可接 O32 Panel-NZ",
            "B8 CombineDirect": "CP `2.053 ms` + 跨卡尾偏斜 `0.507 ms`；仅 8 AIV (1/peer) 串行 DMA → 扩 24–32 AIV 是高价值目标",
            "mHC reduce": "CP `0.997 ms` + 第 1 大全核空等 `0.383 ms` (`2.65 µs/站`)；K5 8+8 拆分实测单站 `-1.20 µs` / 148 站链 `-0.115 ms`",
            "B8 ReceiveFused": "G1 融合删 75 个 ReceiveCopy + `0.182 ms` 全核屏障；后接 W13 空等 `0.191 ms`",
            "mHC project": "CP `0.582 ms` (`4.8 µs/站`)；32-MIX 全融合已证伪，保留窄依赖",
            "Final LMHead": "`1.903 GB` BF16 / `0.611 ms` = **`3.12 TB/s` 壁钟 (`3.18 TB/s` 32核)**，实锤 116 冷 HBM 现实天花板！",
            "mHC post": "CP `0.490 ms` (`4.6 µs/站`)；Wave 8B 已证明 64-AIV 独立保留优于强融合",
            "B8 Finalize": "G4 直读对称 stage 省 `129–230 MB/rank` 搬运；交接空等 `0.117 ms`",
            "B8 Send": "CP `0.452 ms`；前置 `MoE Router (T=4, 45.8 GB/s, 1.10 ms) + TopK (0.61 ms) + Routes (0.19 ms)` 是 K2 32 核 Split-K 核心突破口",
            "Shared FFN": "累计 `4.714 ms` 但独占仅 `0.291 ms` (`0/600` 晚于 Combine/Finalize)，已完全藏于 MoE 后、非关键路径",
            "C8 expand_pool": "Wave 7 仍为旧标量核 `11.2 µs/L`；Wave 8A 向量化单卡已压至 `5.2 µs/L`",
            "KDA side proj": "Wave 6 队列优先把滞后 `0.828 ms` 彻底清零 (`0/472` 晚完)，独占仅 `0.076 ms`",
        }
        for fam in sorted(wave7_trace["families"], key=lambda x: x.steady_exclusive_p50_ms, reverse=True):
            note = diag_notes.get(fam.family, "—")
            sign = "+" if fam.delta_vs_wave5_ms > 0 else ""
            lines.append(
                f"| **{fam.family}** | {fam.layers} | {fam.sum_layer_p50_ms:.3f} | **{fam.steady_exclusive_p50_ms:.3f}** | {sign}{fam.delta_vs_wave5_ms:.3f} | {note} |"
            )
        lines.append("")
        lines.append(
            "> **Wave 7 1ns 硬件 Trace 的两项关键实证校验（v5.1.1 严格口径）**：\n"
            "> 1. **固定代价贪心排程观察（非调度天花板）**：在 `device_0` Wave 7 `post-op93` 稳态实测代价上，一次贪心启发式排程（`Free-DAG`）相对固定 FIFO 的窗口跨度差为 **`0.151–0.210 ms`**（零 wake 版 `28.507 → 28.356 ms`；`wake=500 ns` 版 `30.402 → 30.192 ms`）。这仅是一次启发式观察，**不能推出排程上限只有 `0.210 ms`**，也不能用直接松弛两端点求差构造严格调度下界。\n"
            "> 2. **证伪“`markov_w2 = 4.40 TB/s` 说明 950DT 冷 HBM 能跑超 4 TB/s”**：`markov_w2` (`79.3 MB`) 被连续读 7 次，第 2–7 遍命中 `128 MiB L2`；同机冷 HBM 实测参照为 `Final LMHead` (`3.12 / 3.18 TB/s`)、`KDA QKV` (`3.03 TB/s`)、`C8 O` (`2.99 TB/s`)——注意这些是**经验带宽参照（非硅片容量证明）**，真正用于主线 1 理论封底的仍是 SI `4.0 TB/s`。"
        )
        lines.append("")

    # Table 4.3: BS1 DSpark-7 W8 Single-Card AscendC Kernel Brackets
    w8_entries = [b for b in brackets if b.scenario == "10T_W8_DSpark7"]
    other_entries = [b for b in brackets if b.scenario != "10T_W8_DSpark7"]

    def _render_bracket_table(rows: list[KernelBracketEntry]) -> list[str]:
        out = [
            "| 算子 / 场景 | 同边界基线 $T_{\\text{cur}}$ (边际 P50) | 最快完整实证 $U$ (边际 P50) | 可证下界 $L_{\\mathcal{A}}$ (SI 峰值主导约束) | **配对实证省时** (ABBA 配对中位数) | **当前最优距 $L_{\\mathcal{A}}$ 上限** | 固定底噪 / 代理 / 反例边界与结论 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        for b in rows:
            u_str = f"**{b.u_proven:.3f} {b.unit}**" if b.u_proven is not None else "—"
            l_str = f"{b.l_bound:.3f} {b.unit}<br><span style='font-size:0.85em'>{b.l_bound_driver}</span>" if b.l_bound is not None else b.l_bound_driver
            if b.proven_saving is not None:
                sign = "+" if b.proven_saving > 0 else ""
                ps_str = f"**{sign}{b.proven_saving:.3f} {b.unit}**" if b.proven_saving >= 0 else f"**退化 {b.proven_saving:.3f} {b.unit}**"
            else:
                ps_str = "—"
            if b.remaining_max_above_l is not None:
                sp = f" (`<={b.max_speedup_from_best:.2f}×`)" if b.max_speedup_from_best is not None else ""
                rem_str = f"`<= {b.remaining_max_above_l:.3f} {b.unit}`{sp}"
            else:
                rem_str = "—"
            note = f"{b.diagnosis}（{b.empty_or_proxy_note}）"
            out.append(f"| **{b.operator}** | {b.t_cur:.3f} {b.unit} | {u_str} | {l_str} | {ps_str} | {rem_str} | {note} |")
        return out

    lines.append("### 4.3 BS1 DSpark-7 (10T E56 W8) 核心 AscendC & Draft 算子上下界夹逼表（118 / 116 单卡 100 对 ABBA 实测）")
    lines.append("")
    lines.extend(_render_bracket_table(w8_entries))
    lines.append("")
    lines.append(
        "> **BS1 DSpark-7 核级实现综合定案（v5.1 严格口径）**：\n"
        "> 1. **K1 W13/W2 原地 Panel-NZ 已实证 `63.42 / 39.78 µs`**（距 SI `4.0 TB/s` 物理下界分别 `<= 1.36×` / `<= 1.70×`）；W13 与 W2 已严格分行核算，且单卡 balanced-128 不代表所有层/路由分布。\n"
        "> 2. **K2 Router 32+1 串行 Split-K 已单卡证伪 (`+0.51/+0.72 µs` 退化)**：该算子字节量极小 (`0.69 MB`, `L_semantic = 0.197 µs`)，主导项是同步与启动开销而非带宽；B8 Combine (`2.05 ms` CP 仅开 8 AIV) 仍待实测验证。\n"
        "> 3. **反例铁律**：Wave 8B mHC 32-MIX 全融合 (`+14.31 µs` 链退化)、Wave 8A C8 SFA 多头拆核 (`H8 +71 µs`)、K2 Split-K (`+0.51 µs`)、Wave P4 副流预装 KDA (HBM 争抢净 `-0.003 ms`) 证明——**任何局部微测或未经验算的乐观估计均不得充当同契约可达上界 $U$**。"
    )
    lines.append("")

    lines.append("### 4.4 10T BS4 & 45L BS1 方法论标杆夹逼表（封顶 / 证空间 / 证伪 / VA 照妖镜）")
    lines.append("")
    lines.extend(_render_bracket_table(other_entries))
    lines.append("")
    return "\n".join(lines)
