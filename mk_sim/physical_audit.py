"""Strict, auditable physical lower-bound & optimization headroom engine (Track 1 v3).

Track 1 Purpose:
  Answer two questions with zero hand-waving and full auditability:
  1. "How fast can MegaKernel possibly get at the theoretical/hardware limit?"
     -> Separated strictly into 3 tiers (NEVER conflated):
        - Tier 1: Strict Physical Lower Bounds L_A (100% SI hardware sheet peaks,
          zero efficiency factors, zero expectation-as-lower-bound bugs).
        - Tier 2: Restricted / Counterfactual Scenarios (routing expectations,
          per-layer barriers, frozen-comm counterfactuals, stock no-share layouts).
        - Tier 3: Empirical Hardware Microbenchmark Roofs (measured 118 sustained
          HBM read 2.741 TB/s & device-copy 3.253 TB/s R+W; NOT strict lower bounds).
  2. "Where is the potential optimization headroom?"
     -> Data-driven Headroom Anatomy comparing real VA & MK measured breakdowns
        against each family's physical byte floor and empirical HBM roof, while
        explicitly separating off-graph host tax, observed in-graph bubbles/waits,
        and unexplained micro-architectural gaps.

All 6 rigor findings from Astra's 2026-12-10 independent audit (thread 01a25995)
are enforced in code and verified by unit tests.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from math import ceil, prod
from pathlib import Path
from statistics import median
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
MIB = 2**20
GIB = 2**30
TB_SI = 1e12
TB_BIN = float(1024**4)
GB_SI = 1e9


@dataclass(frozen=True)
class SheetHardwarePeaks:
    """100% hardware sheet peak capacities in strict SI decimal units."""

    name: str = "A5-POD-DT-8P"
    num_aic: int = 32
    num_aiv: int = 64
    hbm_bw_tbs_si: float = 4.0  # 4.0 * 1e12 B/s
    cube_fp32_tflops: float = 243.5
    cube_fp16_tflops: float = 487.0
    cube_fp8_tflops: float = 974.0
    cube_fp4_tflops: float = 1948.0
    vector_fp32_tflops: float = 30.0
    vector_fp16_tflops: float = 60.0
    intra_bw_gbs_si: float = 350.0  # 350 * 1e9 B/s

    @property
    def si_vs_binary_bw_ratio(self) -> float:
        """How much binary 1024^4 inflates HBM BW over SI 10^12 (~1.09951x)."""
        return TB_BIN / TB_SI

    def hbm_ms_si(self, total_bytes: float) -> float:
        return (total_bytes / (self.hbm_bw_tbs_si * TB_SI)) * 1e3

    def hbm_ms_at_tbs(self, total_bytes: float, bw_tbs: float) -> float:
        return (total_bytes / (bw_tbs * TB_SI)) * 1e3

    def hbm_ms_binary_llmsim(self, total_bytes: float) -> float:
        """Reference only: reproduces llm-sim's 1024^4 TiB/s denominator quirk."""
        return (total_bytes / (self.hbm_bw_tbs_si * TB_BIN)) * 1e3

    def cube_ms_by_dtype(self, flops_by_dtype: dict[str, float]) -> dict[str, float]:
        peaks = {
            "fp4": self.cube_fp4_tflops * 1e12,
            "fp8": self.cube_fp8_tflops * 1e12,
            "bf16": self.cube_fp16_tflops * 1e12,
            "fp16": self.cube_fp16_tflops * 1e12,
            "fp32": self.cube_fp32_tflops * 1e12,
        }
        return {dt: (fl / peaks[dt]) * 1e3 for dt, fl in flops_by_dtype.items() if dt in peaks and fl > 0}

    def comm_bw_ms_si(self, total_bytes: float) -> float:
        return (total_bytes / (self.intra_bw_gbs_si * GB_SI)) * 1e3


@dataclass
class TensorLedgerEntry:
    """One auditable mandatory workload entry (bytes and/or FLOPs)."""

    name: str
    category: str  # weight | state | kv_li | kv_sfa | comm | extra_weight | lm_head
    op_count: int
    total_bytes: int
    dtype_rule: str
    provenance: str
    cube_flops: float = 0.0
    cube_dtype: str = ""
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ScopeBoundResult:
    """Result row for one ceiling tier: strict_bound | restricted_scenario | empirical_roof."""

    scope_id: str
    title: str
    tier: str  # "strict_bound" | "restricted_scenario" | "empirical_roof"
    is_strict_lower_bound: bool
    allowed_transforms: str
    fixed_invariants: str
    total_hbm_bytes: int
    hbm_bw_tbs_used: float
    hbm_floor_ms: float
    cube_floor_ms: float
    comm_bw_floor_ms: float
    comm_latency_floor_ms: float | None  # None when no universal hardware RTT floor is asserted
    dep_or_fixed_floor_ms: float
    bound_ms: float
    dominant_term: str
    binary_1024_hbm_ms: float
    speedup_ceiling_vs_va: float | None = None
    speedup_ceiling_vs_mk: float | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class HeadroomEntry:
    """Observed per-component profile measurement & effective payload throughput (NO universal-BW subtraction)."""

    component: str
    domain: str  # "off_graph" | "in_graph_compute" | "in_graph_comm" | "in_graph_bubble"
    va_measured_ms: float | None
    mk_measured_ms: float | None
    mandatory_bytes: int | None
    peak_4t_floor_ms: float | None
    mk_effective_payload_tbs: float | None
    lever_assessment: str
    source: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CommittedTokenRow:
    """Per-committed-token accounting T_win / A for speculative verify windows (W8)."""

    accepted_tokens: int
    strict_min_with_lmhead_ms_per_tok: float
    expected_489_with_lmhead_ms_per_tok: float
    empirical_274_with_lmhead_ms_per_tok: float
    measured_d2_graph_ms_per_tok: float
    measured_p3_graph_ms_per_tok: float
    measured_p4_graph_ms_per_tok: float | None = None
    measured_d2_round_itl_ms_per_tok: float | None = None
    measured_fix1_round_itl_ms_per_tok: float | None = None
    measured_p3_round_itl_ms_per_tok: float | None = None
    measured_p2_exact_round_itl_ms_per_tok: float | None = None
    measured_p4_round_itl_ms_per_tok: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PhysicalAuditReport:
    """Complete Track 1 v3 report: 3-Tier Ceiling Ladder + Headroom Anatomy."""

    scenario_id: str
    title: str
    model_summary: str
    topology: str
    hardware: SheetHardwarePeaks
    timing_boundaries: dict[str, Any]
    provenance_batches: list[str]
    ledger_entries: list[TensorLedgerEntry]
    cube_flops_by_dtype: dict[str, float]
    cube_ms_by_dtype: dict[str, float]
    strict_bounds: list[ScopeBoundResult]
    restricted_scenarios: list[ScopeBoundResult]
    engineering_scenarios: list[ScopeBoundResult]
    headroom_anatomy: list[HeadroomEntry] = field(default_factory=list)
    headroom_caveat: str = ""
    unexplained_gap_notes: list[str] = field(default_factory=list)
    committed_token_table: list[CommittedTokenRow] = field(default_factory=list)
    extra_diagnostics: dict[str, Any] = field(default_factory=dict)
    honest_assessment: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _read_json(rel_or_abs: str | Path) -> Any:
    p = Path(rel_or_abs)
    if not p.is_absolute():
        p = REPO_ROOT / p
    return json.loads(p.read_bytes())


def _parse_10t_origin_graph(
    origin_rel: str = "outputs/night-20261207-bs4/li-stock-graph/receipt/candidate/graphs/origin-device0-1316989-fcaeffd46f1846768564594bd8d9afcd.json",
    *,
    batch_rows: int = 4,
) -> tuple[dict[str, int], dict[str, int], dict[str, float], dict[str, int], dict[str, int]]:
    """Parse the real 3,640-op 10T E56 captured graph with exact parity to mbu-analysis.py."""
    ops = _read_json(origin_rel)
    groups = Counter(row["op"] for row in ops)
    assert len(ops) == 3640, f"Expected 3640 ops in 10T graph, got {len(ops)}"
    assert groups["li_batch_pack_topk"] == 19
    assert groups["glm53_10t_kda_qkv64_nz_tk512"] == 59
    assert ops[-1]["layer"] == "final_norm"

    sparse_layers = {row["layer"] for row in ops if row["op"] == "li_batch_pack_topk"}
    mx_ops = {"matmulA5_fp8_transB", "glm53_10t_kda_qkv64_nz_tk512"}
    bf_ops = {"matmul_lmheadA5", "matmul_transpose", "matmulA5_f32_bf16"}

    weights: dict[str, int] = Counter()
    calls: dict[str, int] = Counter()
    flops_by_dtype: dict[str, float] = Counter()
    extra_weights: dict[str, int] = Counter()
    extra_calls: dict[str, int] = Counter()

    for row in ops:
        op = row["op"]
        if op in mx_ops | bf_ops | {"glm53_mhc_batch_splitk_project"}:
            dims, dtype = row["inputs"][1]
            elems = prod(dims)
            size = elems
            if op in mx_ops:
                assert dtype == "torch.float8_e4m3fn"
                scales, scale_type = row["inputs"][3]
                assert scale_type == "torch.uint8" and prod(scales) * 32 == elems
                size += prod(scales)
                flops_by_dtype["fp8"] += 2.0 * batch_rows * elems
                if op == "glm53_10t_kda_qkv64_nz_tk512":
                    family = "KDA QKV"
                elif dims in ([4096, 6144], [6144, 4096]):
                    family = "shared experts"
                elif dims in ([12288, 6144], [6144, 12288]):
                    family = "dense FFN"
                elif row["layer"] in sparse_layers:
                    family = "C8 O" if dims == [6144, 16384] else "C8 other attention"
                else:
                    family = "KDA O" if dims == [6144, 8192] else "KDA auxiliary"
            elif op in bf_ops:
                assert dtype == "torch.bfloat16"
                size *= 2
                flops_by_dtype["bf16"] += 2.0 * batch_rows * elems
                if op == "matmulA5_f32_bf16":
                    family = "MoE router"
                elif dims == [64, 512, 256]:
                    family = "C8 V absorb"
                else:
                    family = "C8 other attention"
            else:
                assert dtype == "torch.float32" and dims == [24, 24576]
                size *= 4
                flops_by_dtype["fp32"] += 2.0 * batch_rows * elems
                family = "mHC split-K projection"
            weights[family] += size
            calls[family] += 1
        elif op == "indexer_decode_prepare_weights":
            dims, dtype = row["inputs"][1]
            assert dtype == "torch.float32"
            elems = prod(dims)
            extra_weights["indexer weights_proj (FP32)"] += elems * 4
            extra_calls["indexer weights_proj (FP32)"] += 1
            flops_by_dtype["fp32"] += 2.0 * batch_rows * elems
        elif op == "rms_norm":
            dims, dtype = row["inputs"][1]
            bpe = 2 if dtype == "torch.bfloat16" else 4
            extra_weights["RMSNorm weights (BF16)"] += prod(dims) * bpe
            extra_calls["RMSNorm weights (BF16)"] += 1
        elif op == "kda_norm_head_tiles_64":
            dims, dtype = row["inputs"][2]
            bpe = 2 if dtype == "torch.bfloat16" else 4
            extra_weights["KDA head norm weights (BF16)"] += prod(dims) * bpe
            extra_calls["KDA head norm weights (BF16)"] += 1

    expected_calls = {
        "KDA QKV": 59,
        "KDA O": 59,
        "KDA auxiliary": 295,
        "shared experts": 225,
        "dense FFN": 9,
        "C8 O": 19,
        "C8 V absorb": 19,
        "C8 other attention": 133,
        "MoE router": 75,
        "mHC split-K projection": 156,
    }
    assert dict(calls) == expected_calls, f"10T weight call mismatch: {dict(calls)}"
    assert sum(weights.values()) == 23_410_397_184, (
        f"Exact byte parity with mbu-analysis.py failed: {sum(weights.values())}"
    )
    return dict(weights), dict(calls), dict(flops_by_dtype), dict(extra_weights), dict(extra_calls)


def _read_118_hbm_probes() -> dict[str, float]:
    """Read audited 118 sustained HBM probes (for Tier 3 empirical hardware roofs only)."""
    w2_probe = _read_json("outputs/118-bs4-c60436/w2-hbm-rotation-118.json")["results"]
    panel_reads = [r["hbm_TB_per_s"]["read"] for r in w2_probe if r["window"] == "panel_nz"]
    stock_reads = [r["hbm_TB_per_s"]["read"] for r in w2_probe if r["window"] == "stock"]
    copy_probe = _read_json(".glm53-integration/decode-255k/mk-bandwidth-118/device-copy.json")
    copy_rw_tbs = max(
        entry["logical_read_plus_write_gbps"] / 1000.0
        for entries in copy_probe["ranks"].values()
        for entry in entries
    )
    return {
        "w2_panel_nz_read_tbs": max(panel_reads),
        "w2_stock_read_tbs": median(stock_reads),
        "device_copy_512mib_rw_tbs": copy_rw_tbs,
        "device_copy_512mib_read_tbs": copy_rw_tbs / 2.0,
    }


def _read_w8_lm_head_spec() -> tuple[int, list[int], str, str]:
    """Read exact BF16 lm_head tensor shape from archived 116 W8 graph."""
    w8_origin_rel = (
        ".glm53-integration/mk-dspark-118/ds7-116-wave7-applied-trace/"
        "frames/mk-tile-maps/origin-device0-477595-a9a9b2d207e74b92a164f71981e19a77.json"
    )
    ops = _read_json(w8_origin_rel)
    last = ops[-1]
    assert last["op"] == "matmul_lmheadA5", f"Expected final matmul_lmheadA5, got {last['op']}"
    dims, dtype = last["inputs"][1]
    assert dims == [154880, 6144] and dtype == "torch.bfloat16"
    return prod(dims) * 2, dims, dtype, w8_origin_rel


def _make_headroom_entry(
    *,
    component: str,
    domain: str,
    va_ms: float | None,
    mk_ms: float | None,
    mandatory_bytes: int | None,
    hw: SheetHardwarePeaks,
    lever: str,
    source: str,
) -> HeadroomEntry:
    peak_ms = hw.hbm_ms_si(mandatory_bytes) if mandatory_bytes is not None else None
    eff_bw = (
        (mandatory_bytes / (mk_ms * 1e-3)) / TB_SI
        if (mandatory_bytes is not None and mk_ms is not None and mk_ms > 0)
        else None
    )
    return HeadroomEntry(
        component=component,
        domain=domain,
        va_measured_ms=va_ms,
        mk_measured_ms=mk_ms,
        mandatory_bytes=mandatory_bytes,
        peak_4t_floor_ms=peak_ms,
        mk_effective_payload_tbs=eff_bw,
        lever_assessment=lever,
        source=source,
    )


def audit_10t_e56_bs4(hw: SheetHardwarePeaks | None = None) -> PhysicalAuditReport:
    """Track 1 v3 audit for GLM-5.3 Flash 10T E56 BS4 (258K, TP1/DP8/EP8)."""
    hw = hw or SheetHardwarePeaks()
    probes = _read_118_hbm_probes()
    w2_tbs = probes["w2_panel_nz_read_tbs"]

    origin_rel = "outputs/night-20261207-bs4/li-stock-graph/receipt/candidate/graphs/origin-device0-1316989-fcaeffd46f1846768564594bd8d9afcd.json"
    routes_rel = "outputs/night-20261204-bs4/moe-input-review/multilayer-capture/natural-expert-counts.json"
    pages_rel = "outputs/night-20261207-bs4/li-page-share-board/strict-pages-local.json"
    va_summary_rel = "outputs/118-bs4-c60436/bs4-profile-alignment/va/summary.json"
    mk_summary_rel = "outputs/118-bs4-c60436/bs4-profile-alignment/mk/summary.json"

    weights, calls, flops_by_dtype, extra_weights, extra_calls = _parse_10t_origin_graph(
        origin_rel, batch_rows=4
    )

    # Natural 8-rank routing histogram (75 MoE layers, 56 experts = 7/rank, 32 tokens x top16 = 512/layer)
    routes = _read_json(routes_rel)
    assert (routes["sequence"], routes["ranks"], routes["topk"], routes["local_batch"]) == (516, 8, 16, 4)
    assert [row["layer"] for row in routes["layers"]] == list(range(3, 78))

    active_per_layer_rank: list[list[int]] = []
    tokens_per_rank = [0] * 8
    for row in routes["layers"]:
        ec = row["expert_counts"]
        assert len(ec) == 56 and sum(ec) == 512
        active_per_layer_rank.append([sum(x > 0 for x in ec[r * 7 : (r + 1) * 7]) for r in range(8)])
        for r in range(8):
            tokens_per_rank[r] += sum(ec[r * 7 : (r + 1) * 7])

    rank_active_totals = [sum(layer[r] for layer in active_per_layer_rank) for r in range(8)]
    hottest_rank_experts = max(rank_active_totals)
    hottest_ranks = [r for r, tot in enumerate(rank_active_totals) if tot == hottest_rank_experts]
    per_layer_max_experts = sum(max(layer) for layer in active_per_layer_rank)
    assert hottest_rank_experts == 496 and hottest_ranks == [4, 6], (
        f"Expected ranks [4, 6] tied at 496, got {hottest_ranks} @ {hottest_rank_experts}"
    )

    # Routed expert MXFP4 + 1/32 scale exact weight size (matching mbu-analysis.py)
    single_mat_mxfp4 = (6144 * 4096 // 2) + (6144 * 4096 // 32)  # 13,369,344 B = 12.75 MiB
    per_expert_w13_w2_bytes = 3 * single_mat_mxfp4  # 40,108,032 B = 38.25 MiB
    routed_hottest_bytes = hottest_rank_experts * per_expert_w13_w2_bytes
    routed_ep_barrier_bytes = per_layer_max_experts * per_expert_w13_w2_bytes
    assert sum(weights.values()) + routed_hottest_bytes == 43_303_981_056

    # Routed expert MXFP4 Cube FLOPs on hottest-token rank (6 * tokens * 6144 * 4096)
    max_routed_tokens = max(tokens_per_rank)
    flops_by_dtype["fp4"] = flops_by_dtype.get("fp4", 0.0) + 6.0 * max_routed_tokens * 6144 * 4096

    # LI P8 shared-prefix page ledger: compute per-snapshot unique diff directly (Astra fix #3!)
    pages = _read_json(pages_rel)
    li_unique_diffs = [
        int(s["stock_fp8_bytes"]) - int(s["all_four_reuse_fp8_bytes"]) for s in pages["snapshots"]
    ]
    assert len(li_unique_diffs) == 32
    li_unique_fp8_min = min(li_unique_diffs)  # 156,832,384 B (strictly conservative across all 32 snapshots)
    li_unique_fp8_median = int(round(median(li_unique_diffs)))  # 156,884,672 B
    li_stock_fp8_bytes = int(round(pages["bytes_per_card_per_step"]["stock_fp8_bytes"]["median"]))
    li_dup_ratio = float(pages["duplicate_full_page_reference_ratio"]["median"])
    n_pool_keys = 257920 // 4  # 64,480
    li_stock_scale_bytes = 19 * 4 * n_pool_keys * 4  # 19,601,920 B (per-row FP32 scales)
    li_unique_scale_bytes = int(round(li_stock_scale_bytes * (1.0 - li_dup_ratio)))  # 4,900,480 B
    # LI FP8 Cube FLOPs: 19 layers * 4 rows * 32 heads * 64,480 keys * 128 dim * 2
    flops_by_dtype["fp8"] = flops_by_dtype.get("fp8", 0.0) + 19 * 4 * 32 * n_pool_keys * 128 * 2.0

    # KDA FP32 recurrent state (59 layers, BS4, 64 heads, 128x128 FP32)
    kda_state_one_pass = 59 * 4 * 64 * 128 * 128 * 4  # 989,855,744 B = 944 MiB
    kda_state_min_rw = 2 * kda_state_one_pass  # 1R + 1W (strict A0 minimum)
    kda_state_stock_rw = 4 * kda_state_one_pass  # stock separate recurrent + writeback (2R+2W)

    # SFA persistent KV cache (19 layers, 528 B/row FP8+scale, 2048..2051 selected rows -> sum = 8198)
    sfa_total_rows_4 = sum(range(2048, 2052))  # 8,198 (exact, Astra fix #6!)
    assert sfa_total_rows_4 == 8198
    sfa_4row_independent_bytes = 19 * sfa_total_rows_4 * 528  # 82,237,056 B
    sfa_1row_full_overlap_bytes = 19 * 2051 * 528  # 20,575,632 B (strict physical lower bound)
    flops_by_dtype["bf16"] = flops_by_dtype.get("bf16", 0.0) + 19 * sfa_total_rows_4 * 64 * 1024 * 2.0

    # EP8 cross-rank communication minimum payload (Astra fix #2!):
    # With E56 (7 experts/rank) and topk=16, a single token must hit >= ceil(16/7)=3 distinct ranks,
    # i.e. at least min_remote_owners = 2 remote ranks (NOT 7!).
    min_remote_owners = ceil(16 / 7) - 1  # 2
    assert min_remote_owners == 2
    token_disp_plus_comb_bytes = (3072 + 192) + (6144 * 2)  # 3,264 + 12,288 = 15,552 B
    ep_comm_pigeonhole_min_bytes = 75 * 4 * min_remote_owners * token_disp_plus_comb_bytes  # 9,331,200 B
    ep_comm_dedup7_ref_bytes = 75 * 4 * 7 * token_disp_plus_comb_bytes  # 32,659,200 B (max-spread dedup ref)
    ep_comm_per_route_bytes = int(75 * 4 * 16 * (7 / 8) * token_disp_plus_comb_bytes)  # 65,318,400 B

    # Real 118 board anchors (read directly from va/summary.json & mk/summary.json)
    va_sum = _read_json(va_summary_rel)
    mk_sum = _read_json(mk_summary_rel)
    va_slow = va_sum["slowest"]
    mk_slow = mk_sum["slowest"]
    va_ls = va_slow["layer_sums_ms"]
    mk_ls = mk_slow["layer_sums_ms"]

    va_device_ms = float(va_sum["slowest_span_ms"]["p50"])
    mk_device_ms = float(mk_sum["slowest_span_ms"]["p50"])
    va_gap_ms = float(va_slow["gap_ms"]["p50"])
    mk_gap_ms = float(mk_slow["gap_ms"]["p50"])
    va_service_tpot_ms = 42.429
    mk_service_tpot_ms = 43.026

    # Build itemized byte ledger
    ledger: list[TensorLedgerEntry] = []
    dtype_labels = {
        "KDA QKV": "MXFP8 + 1/32 UE8M0 scale (`[24576, 6144]` NZ)",
        "KDA O": "MXFP8 + 1/32 scale (`[6144, 8192]`)",
        "KDA auxiliary": "MXFP8 + 1/32 scale (`64/128/8192` projections)",
        "shared experts": "MXFP8 + 1/32 scale (`2×[4096,6144] + [6144,4096]`)",
        "dense FFN": "MXFP8 + 1/32 scale (`2×[12288,6144] + [6144,12288]`)",
        "C8 O": "MXFP8 + 1/32 scale (`[6144, 16384]`, `v_head_dim=256`)",
        "C8 V absorb": "BF16 (`[64, 512, 256]`)",
        "C8 other attention": "MXFP8+scale (`q_a/kv_a/q_b`) + BF16 (`wq_b/wk/K_absorb`)",
        "MoE router": "BF16 (`[56, 6144]`)",
        "mHC split-K projection": "FP32 (`[24, 24576]`, `2.25 MiB/op`, 不可消除真实权重)",
    }
    for fam, sz in sorted(weights.items(), key=lambda kv: -kv[1]):
        ledger.append(
            TensorLedgerEntry(
                name=fam,
                category="weight",
                op_count=calls[fam],
                total_bytes=sz,
                dtype_rule=dtype_labels[fam],
                provenance=origin_rel,
            )
        )
    ledger.append(
        TensorLedgerEntry(
            name=f"Routed Experts W13+W2 (最热 rank {hottest_ranks[0]}/{hottest_ranks[1]} 并列: {hottest_rank_experts}/525)",
            category="weight",
            op_count=hottest_rank_experts * 2,
            total_bytes=routed_hottest_bytes,
            dtype_rule=(
                f"MXFP4 + 1/32 scale (`38.25 MiB`/活跃专家; 逐层最热和={per_layer_max_experts}/525"
                f" -> {routed_ep_barrier_bytes / 1e9:.2f} GB 仅用于受限情景)"
            ),
            provenance=routes_rel,
            notes=f"8-rank active expert counts={rank_active_totals}; sum(max_r)={per_layer_max_experts}",
        )
    )
    for ename, esz in sorted(extra_weights.items(), key=lambda kv: -kv[1]):
        ledger.append(
            TensorLedgerEntry(
                name=ename,
                category="extra_weight",
                op_count=extra_calls[ename],
                total_bytes=esz,
                dtype_rule="Persistent norm/indexer weight in 3,640-op graph",
                provenance=origin_rel,
            )
        )
    ledger.append(
        TensorLedgerEntry(
            name="KDA FP32 状态最小读写 (1R+1W)",
            category="state",
            op_count=59,
            total_bytes=kda_state_min_rw,
            dtype_rule="FP32 `[4, 64, 128, 128]` × 2 (stock 分离写回为 2R+2W = 3.959 GB)",
            provenance=origin_rel,
        )
    )
    ledger.append(
        TensorLedgerEntry(
            name="LI P8 共享前缀唯一 K+scale 下界 (32 快照逐帧差)",
            category="kv_li",
            op_count=19,
            total_bytes=li_unique_fp8_min + li_unique_scale_bytes,
            dtype_rule=(
                f"FP8 K 逐快照差 min=`{li_unique_fp8_min/1e6:.3f} MB` (median=`{li_unique_fp8_median/1e6:.3f} MB`) "
                f"+ FP32 scale `4.900 MB`; 无共享为 `646.92 MB`"
            ),
            provenance=pages_rel,
        )
    )
    ledger.append(
        TensorLedgerEntry(
            name="SFA KV 唯一行下界 (100% 重叠 / 4 行独立)",
            category="kv_sfa",
            op_count=19,
            total_bytes=sfa_1row_full_overlap_bytes,
            dtype_rule=f"FP8+scale `528 B/row`; 100% 重叠=`20.58 MB`, 4 行独立 (`8,198` 行)=`{sfa_4row_independent_bytes/1e6:.2f} MB`",
            provenance=origin_rel,
        )
    )
    ledger.append(
        TensorLedgerEntry(
            name="EP8 Dispatch+Combine 鸽巢最小跨卡净荷 (>=2 远端卡)",
            category="comm",
            op_count=150,
            total_bytes=ep_comm_pigeonhole_min_bytes,
            dtype_rule=(
                f"E56/Top16 每卡 7 专家 -> 鸽巢最少 `ceil(16/7)-1=2` 远端卡=`{ep_comm_pigeonhole_min_bytes/1e6:.2f} MB` "
                f"(全散开 7 远端去重参考=`{ep_comm_dedup7_ref_bytes/1e6:.2f} MB`, 逐路由=`{ep_comm_per_route_bytes/1e6:.2f} MB`; 不设通用 RTT 硬下界)"
            ),
            provenance="Pigeonhole topology bound (75 MoE layers, BS4, E56/Top16, 7 experts/rank)",
        )
    )

    extra_w_total = sum(extra_weights.values())
    common_w_total = sum(weights.values()) + extra_w_total
    cube_ms_map = hw.cube_ms_by_dtype(flops_by_dtype)
    total_cube_ms = sum(cube_ms_map.values())

    def _make_bound(
        scope_id: str,
        title: str,
        tier: str,
        allowed: str,
        fixed: str,
        hbm_bytes: int,
        bw_tbs: float,
        comm_bytes: int,
        comm_lat_ms: float | None = None,
        dep_ms: float = 0.0,
        notes: str = "",
    ) -> ScopeBoundResult:
        hbm_ms = hw.hbm_ms_at_tbs(hbm_bytes, bw_tbs)
        comm_bw_ms = hw.comm_bw_ms_si(comm_bytes)
        terms = {
            "HBM": hbm_ms,
            "Cube": total_cube_ms,
            "Comm_BW": comm_bw_ms,
            "Comm_RTT": comm_lat_ms or 0.0,
            "Dep_Fixed": dep_ms,
        }
        dom = max(terms, key=lambda k: terms[k])
        val = terms[dom]
        return ScopeBoundResult(
            scope_id=scope_id,
            title=title,
            tier=tier,
            is_strict_lower_bound=(tier == "strict_bound"),
            allowed_transforms=allowed,
            fixed_invariants=fixed,
            total_hbm_bytes=hbm_bytes,
            hbm_bw_tbs_used=bw_tbs,
            hbm_floor_ms=hbm_ms,
            cube_floor_ms=total_cube_ms,
            comm_bw_floor_ms=comm_bw_ms,
            comm_latency_floor_ms=comm_lat_ms,
            dep_or_fixed_floor_ms=dep_ms,
            bound_ms=val,
            dominant_term=dom,
            binary_1024_hbm_ms=hw.hbm_ms_binary_llmsim(hbm_bytes),
            speedup_ceiling_vs_va=va_device_ms / val if val > 0 else None,
            speedup_ceiling_vs_mk=mk_device_ms / val if val > 0 else None,
            notes=notes,
        )

    bytes_a0_weights_only = sum(weights.values()) + routed_hottest_bytes
    bytes_a0_full = (
        common_w_total
        + routed_hottest_bytes
        + kda_state_min_rw
        + (li_unique_fp8_min + li_unique_scale_bytes)
        + sfa_1row_full_overlap_bytes
    )
    bytes_a0_ep_barrier = (
        common_w_total
        + routed_ep_barrier_bytes
        + kda_state_min_rw
        + (li_unique_fp8_min + li_unique_scale_bytes)
        + sfa_1row_full_overlap_bytes
    )
    bytes_a1_no_share_stock_state = (
        common_w_total
        + routed_hottest_bytes
        + kda_state_stock_rw
        + (li_stock_fp8_bytes + li_stock_scale_bytes)
        + sfa_4row_independent_bytes
    )

    # Tier 1: Strict physical lower bounds ONLY (Astra sign-off standard)
    strict_bounds = [
        _make_bound(
            "A0_weights_only",
            "L_A0_weights (条件严格权重下界: 10 族实图权重 + seq 516 最热 rank 4/6 496 专家, SI 4.0 TB/s)",
            "strict_bound",
            "任意融合/重排消除全部激活、状态与 KV 访存，但单步窗口内须从 HBM 读全量活跃权重 1 次（无跨步 L2 常驻）",
            "Batch A 3,640 节点权重 + Batch B seq 516 最热 rank 4/6=496 层-专家; 100% SI 峰值",
            bytes_a0_weights_only,
            hw.hbm_bw_tbs_si,
            ep_comm_pigeonhole_min_bytes,
            None,
            notes="已获 Astra 签收：与 mbu-analysis.py 10 族权重逐字节一致 (43,303,981,056 B)；前提为固定路由 seq 516、固定格式、无跨步 L2 常驻",
        ),
        _make_bound(
            "A0_strict_full",
            "L_A0_full (条件拼接物理下界: 权重 + 最小 KDA 1R1W + 共享前缀 LI min + 唯一 SFA, SI 4.0 TB/s)",
            "strict_bound",
            "允许任意融合、tile 流水、4 行共享前缀合读、KDA 原地 1R1W、100% AIC//AIV//HBM//Comm 重叠",
            "Batch A 权重 + Batch B seq 516 (496 专家) + Batch C 逐快照 min LI 唯一字节 (156.83 MB) + 最小状态/SFA（无跨步 L2 常驻）",
            bytes_a0_full,
            hw.hbm_bw_tbs_si,
            ep_comm_pigeonhole_min_bytes,
            None,
            notes="条件拼接下界（Batch A/B/C/D 独立采样，故相对 VA 41.243 ms 的 <=3.63x 属跨批参考封顶而非同批绝对证明）",
        ),
    ]

    # Tier 2: Restricted implementation scenarios (explicitly separated from strict bounds!)
    restricted_scenarios = [
        _make_bound(
            "SCEN_10t_ep_layer_barrier_525",
            f"受限情景 · 逐层 EP 屏障无跨层预取 (sum_l max_r = {per_layer_max_experts}/525 层-专家, SI 4.0 TB/s)",
            "restricted_scenario",
            "同 A0，但禁止跨层权重预取与层间重排，每层独立受该层最热 rank 约束",
            f"sum_l max_r active(l,r) = {per_layer_max_experts} 层-专家 (+{per_layer_max_experts - hottest_rank_experts} 专家 vs 单 rank 累计 496)",
            bytes_a0_ep_barrier,
            hw.hbm_bw_tbs_si,
            ep_comm_dedup7_ref_bytes,
            None,
            notes=(
                f"移出严格下界表：因假设零跨层预取；相对 A0_strict_full 多 "
                f"+{(routed_ep_barrier_bytes - routed_hottest_bytes) / 1e9:.3f} GB (+{hw.hbm_ms_si(routed_ep_barrier_bytes - routed_hottest_bytes):.3f} ms)"
            ),
        ),
        _make_bound(
            "SCEN_10t_no_share_stock_rw",
            "受限情景 · 禁止跨请求 LI 页共享 + 保留分离式 KDA 2R2W 状态写回 (SI 4.0 TB/s)",
            "restricted_scenario",
            "允许 100% 峰值执行，但禁止 4 请求共享 LI 页并保留现有分离式 KDA 2R+2W 状态搬运",
            "stock LI 646.9 MB + stock KDA 2R2W 3.959 GB + 4 行独立 SFA 82.2 MB",
            bytes_a1_no_share_stock_state,
            hw.hbm_bw_tbs_si,
            ep_comm_per_route_bytes,
            None,
            notes="量化共享前缀 + 原地 KDA 状态在 4.0 TB/s 下的纯字节贡献 (+0.631 ms)",
        ),
    ]

    # Tier 3: Empirical hardware microbenchmark roofs (NOT strict lower bounds)
    engineering_scenarios = [
        _make_bound(
            "ENG_118_w2_sustained_read",
            f"118 实测芯片现实极值 · W2 panel_nz 大块持续读 ({w2_tbs:.3f} TB/s) × A0 必需字节",
            "empirical_roof",
            "假设全网 78 层所有算子都达到 118 实测 W2 panel_nz 大块读极限带宽 2.741 TB/s，且零冗余/零空泡/全重叠",
            f"w2-hbm-rotation-118.json panel_nz read = {w2_tbs:.4f} TB/s × {bytes_a0_full / 1e9:.3f} GB",
            bytes_a0_full,
            w2_tbs,
            ep_comm_dedup7_ref_bytes,
            None,
            notes="标定当前物理卡把所有核写到极限带宽的现实工程极值（非数学下界）；对照 118 实测整步物理读 45.22 GB @ 1.147 TB/s",
        ),
        _make_bound(
            "ENG_118_copy_rw",
            f"118 实测芯片现实极值 · 512 MiB 连续拷贝 R+W ({probes['device_copy_512mib_rw_tbs']:.3f} TB/s) × A0 必需字节",
            "empirical_roof",
            "按 118 device-copy.json 512 MiB 双向读写总吞吐 3.253 TB/s 估算（偏乐观，因读占比 >95%）",
            f"device-copy.json 512 MiB R+W = {probes['device_copy_512mib_rw_tbs']:.4f} TB/s",
            bytes_a0_full,
            probes["device_copy_512mib_rw_tbs"],
            ep_comm_dedup7_ref_bytes,
            None,
            notes="双向拷贝峰值参照，非数学下界",
        ),
    ]

    # Observed per-family profile breakdown (NO universal-BW subtraction, NO independent-P50 subtraction!)
    # Keep RMSNorm cleanly in its own ledger row (do NOT dump 176 RMSNorms into 3L Dense FFN!).
    mhc_total = weights["mHC split-K projection"]
    mhc_per_call = mhc_total // 156
    assert mhc_per_call * 156 == mhc_total
    kda_mhc = 59 * mhc_per_call
    sparse_mhc = 19 * mhc_per_call
    moe_mhc = 75 * mhc_per_call
    dense_mhc = 3 * mhc_per_call

    kda_bytes = (
        weights["KDA QKV"]
        + weights["KDA O"]
        + weights["KDA auxiliary"]
        + extra_weights.get("KDA head norm weights (BF16)", 0)
        + kda_state_min_rw
        + kda_mhc
    )
    sparse_bytes = (
        weights["C8 O"]
        + weights["C8 other attention"]
        + weights["C8 V absorb"]
        + extra_weights.get("indexer weights_proj (FP32)", 0)
        + (li_unique_fp8_min + li_unique_scale_bytes)
        + sfa_1row_full_overlap_bytes
        + sparse_mhc
    )
    moe_all_local_bytes = routed_hottest_bytes + weights["shared experts"] + weights["MoE router"] + moe_mhc
    dense_ffn_bytes = weights["dense FFN"] + dense_mhc

    va_kda_ms = float(va_ls["kda_attention_active_us"]["p50"])
    mk_kda_ms = float(mk_ls["kda_attention_active_us"]["p50"])
    va_sparse_ms = float(va_ls["sparse_attention_active_us"]["p50"])
    mk_sparse_ms = float(mk_ls["sparse_attention_active_us"]["p50"])
    va_moe_all_ms = float(va_ls["moe_ff_compute_active_us"]["p50"])
    mk_moe_all_ms = float(mk_ls["moe_ff_compute_active_us"]["p50"])
    va_w13_ms = float(va_ls["w13_epilogue_us"]["p50"])
    mk_w13_ms = float(mk_ls["w13_epilogue_us"]["p50"])
    va_w2_ms = float(va_ls["w2_us"]["p50"])
    mk_w2_ms = float(mk_ls["w2_us"]["p50"])
    va_dense_ms = float(va_ls["dense_ff_compute_active_us"]["p50"])
    mk_dense_ms = float(mk_ls["dense_ff_compute_active_us"]["p50"])
    va_ep_exp_ms = float(va_ls["ep_without_ff_compute_us"]["p50"])
    mk_ep_exp_ms = float(mk_ls["ep_without_ff_compute_us"]["p50"])

    headroom = [
        _make_headroom_entry(
            component="图外宿主与服务税 (Service TPOT - Device Graph)",
            domain="off_graph",
            va_ms=va_service_tpot_ms - va_device_ms,
            mk_ms=mk_service_tpot_ms - mk_device_ms,
            mandatory_bytes=None,
            hw=hw,
            lever="端到端首要反噬项：MK 图内较 VA 降 5.82 ms，但独立 123 步分段显示图外宿主税达 9.55 ms（轮间 3.34 + 准备表决 2.62 + 图后 3.59）",
            source="bs4-profile-alignment/report.md (32×800 formal & 123-step breakdown)",
        ),
        _make_headroom_entry(
            component="19L Sparse Attention 活跃段 (DSA + LI + SFA + 投影 + mHC)",
            domain="in_graph_compute",
            va_ms=va_sparse_ms,
            mk_ms=mk_sparse_ms,
            mandatory_bytes=sparse_bytes,
            hw=hw,
            lever=(
                f"低有效载荷吞吐线索 ({sparse_bytes/(mk_sparse_ms*1e-3)/TB_SI:.2f} TB/s，含计算/归约/等待)；"
                f"子项独立 P50：LI {mk_ls['li_us']['p50']:.2f} ms、SFA {mk_ls['sfa_us']['p50']:.2f} ms；19 层 LI->SFA 整段置零八卡图尾上限 6.76–6.80 ms（详见第 4.3 节）"
            ),
            source="va/mk summary.json: sparse_attention_active_us, li_us, sfa_us",
        ),
        _make_headroom_entry(
            component="59L KDA Attention 活跃段 (QKV + O + 递推 + 写回 + mHC)",
            domain="in_graph_compute",
            va_ms=va_kda_ms,
            mk_ms=mk_kda_ms,
            mandatory_bytes=kda_bytes,
            hw=hw,
            lever=(
                f"MK 活跃反比 VA 慢 +0.37 ms（span +0.84 ms）；其中递推+写回合并 VA 1.69 ms vs MK 2.70 ms（写回 VA 0.39 vs MK 1.29 ms），"
                "属高优先级实现差线索（详见第 4.3 节）"
            ),
            source="va/mk summary.json: kda_attention_active_us, kda_recurrent_us, kda_writeback_us",
        ),
        _make_headroom_entry(
            component="75L MoE 本地计算总活跃 (Routed + Shared + Router + Finalize + mHC)",
            domain="in_graph_compute",
            va_ms=va_moe_all_ms,
            mk_ms=mk_moe_all_ms,
            mandatory_bytes=moe_all_local_bytes,
            hw=hw,
            lever="整段有效载荷吞吐 1.96 TB/s；下面单列 W13/W2 独立 P50（绝不做独立 P50 相减）",
            source="va/mk summary.json: moe_ff_compute_active_us",
        ),
        _make_headroom_entry(
            component="  └─ 子项：75L W13 含定量尾 (独立 P50, 勿与上行相减)",
            domain="in_graph_compute",
            va_ms=va_w13_ms,
            mk_ms=mk_w13_ms,
            mandatory_bytes=None,
            hw=hw,
            lever="VA (融合 SwiGLU+量化) 4.844 ms vs MK 4.996 ms（跨批不同路由）；同输入严密上限见第 4.3 节单卡 owner1 PMU (55.29 vs 40.11 µs, <=1.38×)",
            source="va/mk summary.json: w13_epilogue_us; w13-pmu-118/perf-result.md",
        ),
        _make_headroom_entry(
            component="  └─ 子项：75L W2 (独立 P50, 勿与上行相减)",
            domain="in_graph_compute",
            va_ms=va_w2_ms,
            mk_ms=mk_w2_ms,
            mandatory_bytes=None,
            hw=hw,
            lever="VA 2.354 ms vs MK 2.329 ms；W8 同家族单卡夹逼见第 4.2 节 (43.33 vs 23.40 µs)",
            source="va/mk summary.json: w2_us",
        ),
        _make_headroom_entry(
            component="75L EP8 Dispatch/Combine 未掩盖暴露段",
            domain="in_graph_comm",
            va_ms=va_ep_exp_ms,
            mk_ms=mk_ep_exp_ms,
            mandatory_bytes=None,
            hw=hw,
            lever=(
                f"MK 已通过 {mk_ls['ep_overlap_with_ff_compute_us']['p50']:.2f} ms EP/FFN 重叠将暴露从 VA 5.21 ms 压至 2.31 ms；"
                "剩余暴露含同步与等待，受数据就绪及 AIV/HBM 争用约束，不能全部视为可隐藏空间"
            ),
            source="va/mk summary.json: ep_without_ff_compute_us & ep_overlap_with_ff_compute_us",
        ),
        _make_headroom_entry(
            component="图内无覆盖空隙 (Idle Gap between Recorded Kernels/Tiles)",
            domain="in_graph_bubble",
            va_ms=va_gap_ms,
            mk_ms=mk_gap_ms,
            mandatory_bytes=None,
            hw=hw,
            lever="VA 最慢本地窗已记录空隙仅 0.219 ms；MK 为 2.336 ms（Attn 0.84 + FFN 0.66 + 交界/EP 0.84），含等待与调度空档，需逐帧依赖重算定可回收量",
            source="va/mk summary.json: slowest.gap_ms.p50 & gap_by_location_ms",
        ),
        _make_headroom_entry(
            component="3L Dense FFN 活跃段 (不含全网 RMSNorm 权重)",
            domain="in_graph_compute",
            va_ms=va_dense_ms,
            mk_ms=mk_dense_ms,
            mandatory_bytes=dense_ffn_bytes,
            hw=hw,
            lever="总耗时仅 0.365 ms，非主战场（全网 176× RMSNorm 2.01 MB 单列账本，不混入本行）",
            source="va/mk summary.json: dense_ff_compute_active_us",
        ),
    ]

    l_w = strict_bounds[0].bound_ms
    l_full = strict_bounds[1].bound_ms
    l_emp = engineering_scenarios[0].bound_ms

    return PhysicalAuditReport(
        scenario_id="glm53_flash_10t_e56_bs4",
        title="GLM-5.3 Flash 10T E56 BS4 (258K 热前缀 · TP1/DP8/EP8 · MTP0)",
        model_summary="78L (59 KDA + 19 DSA, 3 Dense + 75 MoE), H=6144, E56/Top16 (7 experts/rank), MXFP8/MXFP4+1/32 scale, mHC=4 FP32",
        topology="8× Ascend A5-POD-DT-8P, TP1 / DP8 / EP8, local BS=4 (global BS=32), prefix=257,920",
        hardware=hw,
        timing_boundaries={
            "audit_scope": "Device backbone (78L, matching 3,640-op captured graph up to final_norm; excludes lm_head 1.903 GB / sampling / host)",
            "va_device_backbone_p50_ms": round(va_device_ms, 3),
            "va_service_tpot_ms": va_service_tpot_ms,
            "mk_device_backbone_p50_ms": round(mk_device_ms, 3),
            "mk_service_tpot_ms": mk_service_tpot_ms,
            "mk_offgraph_gap_note": "118 实测 MK 设备窗比 VA 快 -5.817 ms (41.243->35.426 ms)，但服务 TPOT 42.429->43.026 ms；独立 123 步分段显示 MK 图外宿主税 9.548 ms。",
            "hbm_measured_sanity_check": "118 实测卡 0/7 整步物理读 45.22 / 44.70 GB（平均 1.147 / 1.134 TB/s = 28.7% 峰值），与本账本必需字节 45.48 GB 高度一致。",
        },
        provenance_batches=[
            f"权重与图结构 (Batch A, 2026-12-07): `{origin_rel}` (3,640 ops, 10 族权重 23,410,397,184 B)",
            f"8-rank 自然路由直方图 (Batch B, 2026-12-04): `{routes_rel}` (seq 516, 75L×56E, 最热 rank 4/6 并列 496 层-专家)",
            f"LI 共享前缀页表 (Batch C, 2026-12-07): `{pages_rel}` (32 快照逐帧差: min=156,832,384 B, median=156,884,672 B)",
            f"118 VA (32 步) / MK (3 步) 对齐剖析 (Batch D, 2026-12): `{va_summary_rel}` & `{mk_summary_rel}`",
            "批次隔离声明：Batch A/B/C/D 来自独立采样批次，拼接用于下界与空间量级定位；严格下界另隐含“单步窗内从 HBM 读权重且无跨步 L2 常驻”。",
        ],
        ledger_entries=ledger,
        cube_flops_by_dtype=flops_by_dtype,
        cube_ms_by_dtype=cube_ms_map,
        strict_bounds=strict_bounds,
        restricted_scenarios=restricted_scenarios,
        engineering_scenarios=engineering_scenarios,
        headroom_anatomy=headroom,
        headroom_caveat=(
            "口径说明：本表仅报告 `va/summary.json` 与 `mk/summary.json` 的原始独立 P50 观测量及“有效载荷吞吐 = 必搬字节 / 实测耗时”（含计算、归约与等待，非 HBM 利用率）；"
            "不拿单一 `2.741 TB/s` 连续读微测相减充当各族上限，也不做独立 P50 相减。同边界算子级可证区间详见第 4 节夹逼表。"
        ),
        unexplained_gap_notes=[
            "在 59L KDA (`10.41 ms`) 与 19L Sparse (`6.76 ms`) 内部，现有整图 trace 尚未拆出“中间激活 HBM 往返 vs MTE2/L2 miss vs 小 tile 发射/同步 stall”的各自物理占比；若需进一步归因，需补采单层 KDA/Sparse 局部 PMU。",
            "MK 侧 `no_cube_but_other_task = 10.30 ms`、`no_vector_but_other_task = 15.19 ms`，其中包含串行数据依赖的合理空档，仅凭 trace 无法判定可并行填入比例（需主线 2 DAG 仿真评估）。",
        ],
        extra_diagnostics={
            "common_weights_10fam_bytes": sum(weights.values()),
            "extra_persistent_weights_bytes": extra_w_total,
            "routed_hottest_rank_experts": hottest_rank_experts,
            "routed_hottest_ranks": hottest_ranks,
            "routed_per_layer_max_sum": per_layer_max_experts,
            "li_unique_fp8_min_bytes": li_unique_fp8_min,
            "li_unique_fp8_median_bytes": li_unique_fp8_median,
            "sfa_total_rows_4": sfa_total_rows_4,
            "ep_min_remote_owners": min_remote_owners,
            "ep_comm_pigeonhole_min_bytes": ep_comm_pigeonhole_min_bytes,
            "ep_comm_dedup7_ref_bytes": ep_comm_dedup7_ref_bytes,
            "rank_active_experts": rank_active_totals,
            "rank_routed_tokens": tokens_per_rank,
            "probes_118_tbs": probes,
        },
        honest_assessment=(
            f"【天花板】10T E56 BS4 条件物理下界：仅权重 {l_w:.3f} ms（已获 Astra 签收），完整拼接必搬字节 {l_full:.3f} ms（SI 4.0 TB/s，相对 VA 设备窗跨批条件封顶 <= {va_device_ms/l_full:.2f}×，相对 MK <= {mk_device_ms/l_full:.2f}×）；"
            f"118 单卡 W2 连续读参照情景 (`2.741 TB/s`) 对应 {l_emp:.2f} ms（仅作大块读尺度参照，非通用天花板）。"
            "【优化空间定位】① 端到端首要反噬在 MK 图外宿主税（独立 123 步 9.55 ms）；② 同输入单卡 PMU 证明裸 W13 上限已很窄（55.29 vs 40.11 µs, <=1.38×，见第 4.3 节）；"
            "③ 图内高溢价线索集中在 19L Sparse（LI->SFA 整段置零图尾上限 6.76–6.80 ms，P8 排程已证省 34.17 µs/层）、59L KDA（写回 VA 0.39 vs MK 1.29 ms）、MK 图内空隙（2.34 ms）及 EP 暴露（2.31 ms）。"
        ),
    )


def audit_45l_bs1(hw: SheetHardwarePeaks | None = None) -> PhysicalAuditReport:
    """Track 1 v3 counterexample & cross-topology audit for 45L BS1 (255K, TP8/DP1/EP8)."""
    hw = hw or SheetHardwarePeaks()
    probes = _read_118_hbm_probes()
    copy_read_tbs = probes["device_copy_512mib_read_tbs"]

    model_rel = "simulator/llm-sim/config/models/glm5.3-flash.json"
    replay_rel = ".glm53-integration/decode-255k/va-baseline-118/profile/graph-replay-summary.json"
    doc_rel = "dev_docs/glm53-flash-w4a4-va/2026-11-22-118-255k-decode-40pct.md"

    mcfg = _read_json(model_rel)["text_config"]
    assert mcfg["num_hidden_layers"] == 45
    assert mcfg["hidden_size"] == 4096
    assert mcfg["qk_nope_head_dim"] == 256 and mcfg["v_head_dim"] == 256 and mcfg["qk_rope_head_dim"] == 0
    assert mcfg["n_routed_experts"] == 288 and mcfg["num_experts_per_tok"] == 8

    # Dynamically compute steady replays 2..7 max-rank spans & per-frame comm sums (Astra fix #5!)
    g45 = _read_json(replay_rel)
    step_max_frames: list[tuple[int, int, dict[str, Any]]] = []
    for s in range(7):
        best_r = max(range(8), key=lambda r: g45["ranks"][str(r)]["steps"][s]["device_graph_span_ms"])
        step_max_frames.append((s, best_r, g45["ranks"][str(best_r)]["steps"][s]))
    step_max_spans = [f["device_graph_span_ms"] for _, _, f in step_max_frames]
    va_all7_p50_ms = float(median(step_max_spans))  # 17.535 ms
    va_steady_2to7_p50_ms = float(median(step_max_spans[1:]))  # 17.510 ms
    va_pooled_median_ms = float(g45["median_device_graph_span_ms"])  # 17.213 ms

    steady_max_frames = [f for _, _, f in step_max_frames[1:]]
    comm_keys = [
        "hcom_allReduce_AicpuKernel/COMMUNICATION",
        "hcom_allGather_AicpuKernel/COMMUNICATION",
        "MoeDistributeDispatchV3/MIX_AIV",
        "MoeDistributeCombineV3/AI_VECTOR_CORE",
    ]
    per_frame_comm_sums = [sum(f["types"][k]["union_ms"] for k in comm_keys) for f in steady_max_frames]
    observed_va_comm_steady_ms = float(median(per_frame_comm_sums))  # 4.907 ms (exact steady max-rank!)

    def _va_type_med(key: str) -> float:
        return float(median(f["types"].get(key, {}).get("union_ms", 0.0) for f in steady_max_frames))

    sample_types = steady_max_frames[0]["types"]
    ar_count = sample_types["hcom_allReduce_AicpuKernel/COMMUNICATION"]["count"]
    ag_count = sample_types["hcom_allGather_AicpuKernel/COMMUNICATION"]["count"]
    disp_count = sample_types["MoeDistributeDispatchV3/MIX_AIV"]["count"]
    comb_count = sample_types["MoeDistributeCombineV3/AI_VECTOR_CORE"]["count"]
    embed_count = sample_types["Embedding/AI_VECTOR_CORE"]["count"]
    assert (ar_count, ag_count, disp_count, comb_count, embed_count) == (91, 42, 42, 42, 1)

    va_ar_med = _va_type_med("hcom_allReduce_AicpuKernel/COMMUNICATION")
    va_ag_med = _va_type_med("hcom_allGather_AicpuKernel/COMMUNICATION")
    va_disp_med = _va_type_med("MoeDistributeDispatchV3/MIX_AIV")
    va_comb_med = _va_type_med("MoeDistributeCombineV3/AI_VECTOR_CORE")

    # Exact per-tensor TP8 sharded vs replicated weight accounting (verified against 2026-11-22 doc!)
    mx8 = lambda elems: elems + elems // 32
    d = 4096
    n_kda, n_dsa, n_dense, n_moe = 34, 11, 3, 42
    tp = 8
    heads_per_rank = 64 // tp  # 8
    hd_kda = 128
    kda_local = heads_per_rank * hd_kda  # 1024

    w_kda_qkv = n_kda * 3 * mx8(kda_local * d)  # 441,188,352 B (441.19 MB)
    w_kda_o = n_kda * mx8(d * kda_local)  # 147,062,784 B
    w_kda_b_gates = n_kda * 2 * mx8(kda_local * 128)  # 9,191,424 B (9.19 MB)
    w_kda_a_and_beta = n_kda * (2 * mx8(128 * d) + mx8(heads_per_rank * d))
    assert w_kda_qkv == 441_188_352
    assert w_kda_b_gates == 9_191_424

    w_dsa_qa_kva_rep = n_dsa * (mx8(1536 * d) + mx8(512 * d))
    w_dsa_qb_o_sharded = n_dsa * (mx8(2048 * 1536) + mx8(d * 2048))
    w_dsa_kv_absorb = n_dsa * 2 * (heads_per_rank * 256 * 512 * 2)
    w_dsa_idx_proj_rep = n_dsa * ((4096 * 1536 + 2 * 128 * d) * 2 + (32 * d) * 4)

    w_dense_ffn = n_dense * 3 * mx8(1536 * d)
    w_shared_ffn = n_moe * 3 * mx8(256 * d)
    w_moe_router_rep = n_moe * (288 * d * 2)
    w_mhc_pre_rep = 90 * (24 * (4 * d) * 4)  # 141,557,760 B = 135.0 MiB

    # Pigeonhole unconditional lower bound (Astra fix #5!):
    # 42 MoE layers × 8 routed experts = 336 layer-expert activations across 8 ranks -> max_r >= 336/8 = 42 unconditionally!
    per_expert_45l = 3 * ((2048 * d // 2) + (2048 * d // 32))  # 13,369,344 B = 12.75 MiB
    w_routed_pigeonhole_42 = n_moe * 1 * per_expert_45l  # 561,512,448 B (NO uniform-routing assumption needed!)
    w_routed_skewed_92 = 92 * per_expert_45l  # E[max_r] under uniform random routing (~2.20/layer)

    kda_state_min_rw = n_kda * 1 * heads_per_rank * 128 * 128 * 4 * 2  # 35,651,584 B (1R+1W FP32)
    li_bf16_k_bytes = n_dsa * (261120 // 4) * (128 * 2)  # 183,828,480 B = 183.83 MB
    sfa_bf16_kv_bytes = n_dsa * 2048 * (512 * 2)  # 23,068,672 B = 23.07 MB
    assert li_bf16_k_bytes == 183_828_480
    assert sfa_bf16_kv_bytes == 23_068_672

    # TP8 + EP8 collective payload (pure payload BW; NO universal RTT floor asserted!)
    comm_tp_bytes = int(ar_count * 2 * (7 / 8) * d * 2 + ag_count * (7 / 8) * d * 2)
    comm_ep_bytes = int(disp_count * 8 * (7 / 8) * (d // 2 + d // 32 + d * 2))
    comm_total_bytes = comm_tp_bytes + comm_ep_bytes
    comm_barriers = ar_count + ag_count + disp_count + comb_count  # 217

    # Exact BS1 Cube FLOPs by dtype
    flops_by_dtype = {
        "fp8": 2.0 * (
            n_kda * (3 * kda_local * d + d * kda_local + 2 * kda_local * 128 + 2 * 128 * d + heads_per_rank * d)
            + n_dsa * (1536 * d + 512 * d + 2048 * 1536 + d * 2048)
            + n_dense * 3 * 1536 * d
            + n_moe * 3 * 256 * d
        ),
        "bf16": 2.0 * (
            n_dsa * (2 * heads_per_rank * 256 * 512 + 4096 * 1536 + 2 * 128 * d)
            + n_moe * (288 * d)
            + n_dsa * 32 * (261120 // 4) * 128
            + n_dsa * heads_per_rank * 2048 * 1024
        ),
        "fp4": 2.0 * (n_moe * 1 * 3 * 2048 * d),
        "fp32": 2.0 * (90 * 24 * (4 * d) + n_dsa * 32 * d),
    }
    cube_ms_map = hw.cube_ms_by_dtype(flops_by_dtype)
    total_cube_ms = sum(cube_ms_map.values())

    ledger = [
        TensorLedgerEntry("KDA QKV (34L, TP8 /8)", "weight", 102, w_kda_qkv, "MXFP8+1/32 (`3×[1024,4096]`, 精确对齐 11-22 实测 441.19 MB)", doc_rel),
        TensorLedgerEntry("KDA O (34L, TP8 /8)", "weight", 34, w_kda_o, "MXFP8+1/32 (`[4096,1024]`)", model_rel),
        TensorLedgerEntry("KDA B 门投影 (34L, TP8 /8)", "weight", 68, w_kda_b_gates, "MXFP8+1/32 (`2×[1024,128]`, 精确对齐 11-22 实测 9.19 MB)", doc_rel),
        TensorLedgerEntry("KDA f_a/g_a(复制)+b_proj(分片)", "weight", 102, w_kda_a_and_beta, "MXFP8+1/32 (`2×[128,4096]` + `[8,4096]`)", model_rel),
        TensorLedgerEntry("DSA Q-A/KV-A (11L, 复制)", "weight", 22, w_dsa_qa_kva_rep, "MXFP8+1/32 (`[1536,4096]+[512,4096]`)", model_rel),
        TensorLedgerEntry("DSA Q-B/O (11L, TP8 /8)", "weight", 22, w_dsa_qb_o_sharded, "MXFP8+1/32 (`[2048,1536]+[4096,2048]`, `qk_nope=v=256`)", model_rel),
        TensorLedgerEntry("DSA K/V absorb (11L, TP8 /8)", "weight", 22, w_dsa_kv_absorb, "BF16 (`2×[8,256,512]`)", model_rel),
        TensorLedgerEntry("DSA Indexer 投影 (11L, 复制)", "weight", 44, w_dsa_idx_proj_rep, "BF16 (`wq_b/wk/kgate`) + FP32 (`weights_proj`)", model_rel),
        TensorLedgerEntry("Dense FFN (3L, TP8 /8)", "weight", 9, w_dense_ffn, "MXFP8+1/32 (`3×[1536,4096]`)", model_rel),
        TensorLedgerEntry("Shared Experts (42L, TP8 /8)", "weight", 126, w_shared_ffn, "MXFP8+1/32 (`3×[256,4096]`, 精确对齐 11-22 `[4096,256]`)", doc_rel),
        TensorLedgerEntry("MoE Router (42L, 复制)", "weight", 42, w_moe_router_rep, "BF16 (`[288,4096]`)", model_rel),
        TensorLedgerEntry("mHC split-K 投影 (90×, 复制)", "weight", 90, w_mhc_pre_rep, "FP32 (`[24,16384]`, 135.0 MiB 不可消除真实权重)", model_rel),
        TensorLedgerEntry("Routed Experts (42L, 鸽巢原理 >=42 专家无条件下界)", "weight", 84, w_routed_pigeonhole_42, "MXFP4+1/32 (`12.75 MiB`/专家; 鸽巢原理无需均匀假设; 92 偏斜情景=1.230 GB)", model_rel),
        TensorLedgerEntry("KDA FP32 状态最小读写 (1R+1W, 8 heads)", "state", 34, kda_state_min_rw, "FP32 `[1, 8, 128, 128]` × 2", model_rel),
        TensorLedgerEntry("LI P8 索引缓存 (11L, 255K, BF16)", "kv_li", 11, li_bf16_k_bytes, "BF16 `65,280 × 256 B` (精确对齐 11-22 实测 183.83 MB)", doc_rel),
        TensorLedgerEntry("Pooled SFA KV (11L, Top2048, BF16)", "kv_sfa", 11, sfa_bf16_kv_bytes, "BF16 `2,048 × 1,024 B` (精确对齐 11-22 实测 23.07 MB)", doc_rel),
        TensorLedgerEntry("TP8+EP8 实测 217 次集体通信净荷", "comm", comm_barriers, comm_total_bytes, f"91 AR + 42 AG + 42 Disp + 42 Comb (净荷仅 {comm_total_bytes/1e6:.2f} MB; 稳态最慢卡实测 {observed_va_comm_steady_ms:.3f} ms)", replay_rel),
    ]

    fp8_proj_bytes = (
        w_kda_qkv + w_kda_o + w_kda_b_gates + w_kda_a_and_beta + w_dsa_qa_kva_rep + w_dsa_qb_o_sharded + w_dense_ffn + w_shared_ffn
    )
    common_45l_bytes = (
        fp8_proj_bytes
        + w_dsa_kv_absorb
        + w_dsa_idx_proj_rep
        + w_moe_router_rep
        + w_mhc_pre_rep
        + kda_state_min_rw
        + li_bf16_k_bytes
        + sfa_bf16_kv_bytes
    )
    total_balanced_bytes = common_45l_bytes + w_routed_pigeonhole_42
    total_skewed_bytes = common_45l_bytes + w_routed_skewed_92

    va_ref_ms = va_steady_2to7_p50_ms  # 17.510 ms
    mk_dev_ref_ms = 10.427  # 118 MK device graph span (mhc-branches)
    va_service_tpot_ms = 17.992
    mk_service_tpot_ms = 13.581

    def _mk_45l(
        scope_id: str,
        title: str,
        tier: str,
        allowed: str,
        fixed: str,
        hbm_bytes: int,
        bw_tbs: float,
        comm_lat_ms: float | None = None,
        dep_ms: float = 0.0,
        notes: str = "",
    ) -> ScopeBoundResult:
        hbm_ms = hw.hbm_ms_at_tbs(hbm_bytes, bw_tbs)
        comm_bw_ms = hw.comm_bw_ms_si(comm_total_bytes)
        terms = {
            "HBM": hbm_ms,
            "Cube": total_cube_ms,
            "Comm_BW": comm_bw_ms,
            "Comm_RTT": comm_lat_ms or 0.0,
            "Dep_Fixed": dep_ms,
        }
        dom = max(terms, key=lambda k: terms[k])
        val = terms[dom]
        return ScopeBoundResult(
            scope_id=scope_id,
            title=title,
            tier=tier,
            is_strict_lower_bound=(tier == "strict_bound"),
            allowed_transforms=allowed,
            fixed_invariants=fixed,
            total_hbm_bytes=hbm_bytes,
            hbm_bw_tbs_used=bw_tbs,
            hbm_floor_ms=hbm_ms,
            cube_floor_ms=total_cube_ms,
            comm_bw_floor_ms=comm_bw_ms,
            comm_latency_floor_ms=comm_lat_ms,
            dep_or_fixed_floor_ms=dep_ms,
            bound_ms=val,
            dominant_term=dom,
            binary_1024_hbm_ms=hw.hbm_ms_binary_llmsim(hbm_bytes),
            speedup_ceiling_vs_va=va_ref_ms / val if val > 0 else None,
            speedup_ceiling_vs_mk=mk_dev_ref_ms / val if val > 0 else None,
            notes=notes,
        )

    # Tier 1: Strict physical lower bound ONLY (pigeonhole >= 42 experts)
    strict_bounds = [
        _mk_45l(
            "A0_pigeonhole_45l",
            "L_A0 (45L BS1 条件严格 HBM 下界: 鸽巢原理 >=42 专家, SI 4.0 TB/s)",
            "strict_bound",
            "允许任意跨算子融合、零额外延迟自定义通信、100% 硬件峰值执行与全重叠（无跨步 L2 常驻）",
            "固定 TP8/EP8 分片权重 + BF16 LI/SFA + 鸽巢原理最忙卡必然 >=42 活跃专家 (无需均匀假设)",
            total_balanced_bytes,
            hw.hbm_bw_tbs_si,
            None,
            notes="已获 Astra 签收：42 活跃专家由鸽巢原理无条件成立；0.579 ms 远低于实测 17.51/10.43 ms，说明必需字节不足以解释实测（不代表访存延迟/HBM 竞争无影响）",
        ),
    ]

    # Tier 2: Restricted / counterfactual scenarios (moved out of strict_bounds per Astra fix #5!)
    restricted_scenarios = [
        _mk_45l(
            "SCEN_45l_skewed_92",
            "受限情景 · 逐层随机路由偏斜期望 (~92 层-专家/最热卡, SI 4.0 TB/s)",
            "restricted_scenario",
            "按 8 路随机分配落 8 卡的逐层最热期望 ~2.20 专家/层 (92 专家) 计权重，其余同 A0",
            "92 个活跃 MXFP4 专家 (1.230 GB) + 其余权重/BF16 KV",
            total_skewed_bytes,
            hw.hbm_bw_tbs_si,
            None,
            notes="即使计入逐层路由偏斜期望，纯 HBM 峰值仍仅 0.746 ms",
        ),
        _mk_45l(
            "SCEN_45l_frozen_va_comm",
            f"反事实情景 · 冻结 VA 实测 217 次串行通信 ({observed_va_comm_steady_ms:.3f} ms, 其余算子归零)",
            "restricted_scenario",
            "反事实边界：假设保留 VA HCCL/EP 实现且 217 次集体通信串行不可重叠，其余计算归零",
            f"稳态 replays 2..7 最慢 rank 逐帧 4 类通信 union_ms 之和中位数 = {observed_va_comm_steady_ms:.3f} ms (91 AR {va_ar_med:.3f} + 42 AG {va_ag_med:.3f} + 42 Disp {va_disp_med:.3f} + 42 Comb {va_comb_med:.3f})",
            total_balanced_bytes,
            hw.hbm_bw_tbs_si,
            observed_va_comm_steady_ms,
            notes="反事实情景（非无条件物理下界：MK 已用自研 SHMEM 将 91 AR 从 3.128 ms 压至 1.392 ms）",
        ),
        _mk_45l(
            "SCEN_45l_mk_pure_dag_cp",
            "受限情景 · 保留现版 MK 算子粒度的纯 DAG 依赖关键路径 (零队列冲突, 7.699 ms)",
            "restricted_scenario",
            "冻结现版 MK (mhc-branches) 单算子实测耗时，仅去除物理 FIFO 队列排队冲突（无限核并行）",
            "2026-11-22 118 八卡 112 帧实测：最慢 rank 跨度 10.427 ms，固定队列 CP 8.759 ms，纯 DAG 依赖链 7.699 ms",
            total_balanced_bytes,
            hw.hbm_bw_tbs_si,
            None,
            dep_ms=7.699,
            notes="证明在不动算子粒度的前提下，仅靠调度器最多从 10.43 ms 压到 ~7.70 ms；要冲破 7.7 ms 必须跨算子深度融合砍节点数",
        ),
    ]

    # Tier 3: Empirical hardware microbenchmark roof
    copy_read_ms = hw.hbm_ms_at_tbs(total_balanced_bytes, copy_read_tbs)
    engineering_scenarios = [
        _mk_45l(
            "ENG_45l_118_copy_read",
            f"118 实测芯片现实极值 · 512 MiB 单向连续读 ({copy_read_tbs:.3f} TB/s) × 2.314 GB 必搬字节",
            "empirical_roof",
            f"假设 45L BS1 所有小矩阵能达到 118 实测 512 MiB 连续读带宽 {copy_read_tbs:.3f} TB/s 且零小核/通信延迟",
            f"device-copy.json 单向读 {copy_read_tbs:.3f} TB/s × 2.314 GB = {copy_read_ms:.3f} ms",
            total_balanced_bytes,
            copy_read_tbs,
            None,
            notes=f"反例铁证：即便降到实测连续读带宽仍仅 {copy_read_ms:.3f} ms，与 MK 设备图 10.427 ms 差 {mk_dev_ref_ms / copy_read_ms:.1f}×，说明 BS1 瓶颈全在固定小核延迟与跨卡同步",
        ),
    ]

    # Headroom Anatomy for 45L BS1 (from graph-replay-summary.json & 2026-11-22-118-255k-decode-40pct.md)
    va_fp8_proj_ms = _va_type_med("QuantBatchMatmulV3/AI_CORE") + _va_type_med("QuantBatchMatmulV3/MIX_AIC")
    va_mhc_pre_ms = _va_type_med("HcPre/MIX_AIC")
    va_mhc_post_ms = _va_type_med("HcPost/AI_VECTOR_CORE")
    va_moe_ms = _va_type_med("GroupedMatmulSwigluQuantV2/MIX_AIC") + _va_type_med("GroupedMatmul/AI_CORE")
    va_li_ms = _va_type_med("PoolKeyIndexer/MIX_AIC") + _va_type_med("KeyPool/MIX_AIC")
    va_sfa_ms = _va_type_med("SparseFlashMla/MIX_AIC")

    headroom = [
        _make_headroom_entry(
            component="图外宿主与服务税 (Service TPOT - Device Graph)",
            domain="off_graph",
            va_ms=va_service_tpot_ms - va_ref_ms,
            mk_ms=mk_service_tpot_ms - mk_dev_ref_ms,
            mandatory_bytes=None,
            hw=hw,
            lever="占 MK 正式 TPOT 23.2%（VA 仅 0.48 ms）；图前 execute->submit 3.43 ms + 图后 wait->sample 1.77 ms 重叠后净暴露 3.15 ms",
            source="2026-11-22-118-255k-decode-40pct.md (formal VA/MK & host-scope-summary)",
        ),
        _make_headroom_entry(
            component="FP8 投影族 (含 KDA QKV 0.542 / KDA B 0.261 / O / Shared)",
            domain="in_graph_compute",
            va_ms=va_fp8_proj_ms,
            mk_ms=1.985,
            mandatory_bytes=fp8_proj_bytes,
            hw=hw,
            lever="小 M 切分溢价显著：实证将 KDA QKV 从 32->16 tile 即降 0.542->0.405 ms；KDA B 有效载荷吞吐仅 0.035 TB/s",
            source="2026-11-22 doc: final-tile-summary-v4.stdout (4-way LI MK 10.621 ms ref)",
        ),
        _make_headroom_entry(
            component="mHC Pre (90× 投影 1.074 + 归并 0.471 ms) + Post (0.292 ms)",
            domain="in_graph_compute",
            va_ms=va_mhc_pre_ms + va_mhc_post_ms,
            mk_ms=1.544 + 0.292,
            mandatory_bytes=w_mhc_pre_rep,
            hw=hw,
            lever="关键路径热区：141.6 MB 权重实耗时 1.836 ms；已靠 hidden/mix 双分支实证降整图 ~0.19 ms，融合 mHC+RMS+Quant 与 AllReduce+Post 是核心方向",
            source="2026-11-22 doc: final-tile-summary-v4.stdout & mhc-branches",
        ),
        _make_headroom_entry(
            component="TP8 AllReduce (91×) 跨卡同步",
            domain="in_graph_comm",
            va_ms=va_ar_med,
            mk_ms=1.392,
            mandatory_bytes=None,
            hw=hw,
            lever="MK 自研 SHMEM 已较 VA HCCL (3.13 ms) 砍半至 1.39 ms（~15.3 µs/次），继续压需融合邻接后继消同步点",
            source="VA graph-replay-summary.json & 2026-11-22 doc MK TP AllReduce union",
        ),
        _make_headroom_entry(
            component="MoE 专家计算 (42L, 含空 owner 尾部与小 M)",
            domain="in_graph_compute",
            va_ms=va_moe_ms,
            mk_ms=0.941,
            mandatory_bytes=w_routed_pigeonhole_42,
            hw=hw,
            lever="BS1 每层仅 8 专家落 8 卡，大量空/单专家卡受小核固定开销影响（有效载荷吞吐 0.60 TB/s）",
            source="2026-11-22 doc: final-tile-summary-v4.stdout",
        ),
        _make_headroom_entry(
            component="图内无 AIC/AIV 活动纯气泡",
            domain="in_graph_bubble",
            va_ms=None,
            mk_ms=0.846,
            mandatory_bytes=None,
            hw=hw,
            lever="每帧 0.846 ms 零活动空档；结合纯 DAG 关键路径 7.699 ms vs 实测 10.427 ms，不改核仅调队列最多压 ~2.7 ms",
            source="2026-11-22 doc: 设备关键路径初测 (112 帧)",
        ),
        _make_headroom_entry(
            component="LI 段 (注：VA=PoolKeyIndexer+KeyPool; MK=LI score+TopK, 边界有差异)",
            domain="in_graph_compute",
            va_ms=va_li_ms,
            mk_ms=0.502 + 0.285,
            mandatory_bytes=li_bf16_k_bytes,
            hw=hw,
            lever="MK 已较 VA 大幅压窄至 0.787 ms（注：VA 含 KeyPool、MK 含 TopK，对比供量级参考，不作同边界配对差）",
            source="VA graph-replay-summary.json & 2026-11-22 doc",
        ),
        _make_headroom_entry(
            component="Pooled SFA (11L, BF16, 23.07 MB) [四 VEC gather 已实测证伪]",
            domain="in_graph_compute",
            va_ms=va_sfa_ms,
            mk_ms=0.573,
            mandatory_bytes=sfa_bf16_kv_bytes,
            hw=hw,
            lever="有效载荷吞吐仅 0.04 TB/s，但四 VEC 真 gather 纳入完整生产-消费链后 8 卡整图 10.3994 vs 10.3770 ms（11L 仅省 0.0106 ms），已停止（见第 4.3 节）",
            source="2026-11-22-118-255k-decode-40pct.md#L420",
        ),
    ]

    return PhysicalAuditReport(
        scenario_id="glm53_flash_45l_bs1",
        title="GLM-5.3 Flash 45L BS1 (255K 热前缀 · TP8/DP1/EP8 · MTP0 · 反例与跨拓扑检验)",
        model_summary="45L (34 KDA + 11 DSA, 3 Dense + 42 MoE), H=4096, E288/Top8 (36 experts/rank), qk_nope=v=256, qk_rope=0, BF16 LI/SFA",
        topology="8× Ascend A5-POD-DT-8P, TP8 / DP1 / EP8, BS=1, prefix=261,120",
        hardware=hw,
        timing_boundaries={
            "audit_scope": "Device backbone (45L). 注意：VA `graph-replay-summary.json` 含 1 次 `Embedding` (~0.003 ms) 且 step 0 为 61.724 ms 冷启动",
            "va_all7_max_rank_p50_ms": round(va_all7_p50_ms, 3),
            "va_replays_2to7_max_rank_p50_ms": round(va_steady_2to7_p50_ms, 3),
            "va_pooled_56_median_ms": round(va_pooled_median_ms, 3),
            "va_formal_service_tpot_ms": va_service_tpot_ms,
            "mk_device_graph_span_ms": mk_dev_ref_ms,
            "mk_formal_service_tpot_ms": mk_service_tpot_ms,
            "steady_max_rank_va_comm_ms": (
                f"{observed_va_comm_steady_ms:.3f} ms (逐帧 4 类通信 union_ms 之和中位数: "
                f"91 AR {va_ar_med:.3f} + 42 AG {va_ag_med:.3f} + 42 Disp {va_disp_med:.3f} + 42 Comb {va_comb_med:.3f})"
            ),
        },
        provenance_batches=[
            f"模型结构与维度 (Batch A): `{model_rel}` (45L, H=4096, qk_nope=v=256, E288/Top8)",
            f"118 45L 实图字节核验与 MK 112 帧关键路径剖析 (Batch B, 2026-11-22): `{doc_rel}`",
            f"118 VA 8-rank 原始图重放剖析 (Batch C, 2026-11-21): `{replay_rel}` (稳态 replays 2..7 最慢 rank 帧)",
        ],
        ledger_entries=ledger,
        cube_flops_by_dtype=flops_by_dtype,
        cube_ms_by_dtype=cube_ms_map,
        strict_bounds=strict_bounds,
        restricted_scenarios=restricted_scenarios,
        engineering_scenarios=engineering_scenarios,
        headroom_anatomy=headroom,
        headroom_caveat=(
            "口径说明：MK 各子图区间并集取自 `2026-11-22` 112 帧四路 LI 版（设备跨度 `10.621 ms`，后续 `mhc-branches` 降至 `10.427 ms`），"
            "各子图区间在时间轴上可部分并行重叠，不可直接加总等于 `10.427 ms`。"
        ),
        unexplained_gap_notes=[
            "45L BS1 的严格 HBM 峰值下界 (`0.579 ms`) 距 MK 真机 (`10.427 ms`) 相差 18×；这只证明“峰值 HBM 带宽下界无法解释真机耗时”，而不能单凭该下界推断哪一类延迟占比最高——真实归因必须依赖上表实测关键路径与通信剖析。",
            "MK 2,122 个算子中，除上表 7 大热区外，仍有大量极小 Vector 算子（Norm/Quant/Conv/Cast/Select）在关键路径上贡献固定微秒级延迟底噪，须靠跨算子融合压平。",
        ],
        extra_diagnostics={
            "va_step_max_spans_ms": [round(x, 6) for x in step_max_spans],
            "comm_barriers": comm_barriers,
            "comm_total_bytes": comm_total_bytes,
            "observed_va_comm_steady_max_ms": round(observed_va_comm_steady_ms, 6),
            "va_comm_components_steady_ms": {
                "allreduce_91": round(va_ar_med, 4),
                "allgather_42": round(va_ag_med, 4),
                "ep_dispatch_42": round(va_disp_med, 4),
                "ep_combine_42": round(va_comb_med, 4),
            },
        },
        honest_assessment=(
            f"【反例价值与天花板】45L BS1 因 TP8 把每卡必搬字节压到仅 {total_balanced_bytes/1e9:.3f} GB，"
            f"由鸽巢原理无条件成立的 4.0 TB/s 严格下界仅 {strict_bounds[0].bound_ms:.3f} ms（118 单向读 1.626 TB/s 也仅 {copy_read_ms:.3f} ms），"
            "这证明必需字节本身远不足以解释实测 17.51 / 10.43 ms（但不能据此断言访存延迟或 HBM 竞争无关）。"
            "【优化空间与警示】当前 MK 设备图 10.43 ms（正式 TPOT 13.58 ms）：① 不改算子粒度的纯 DAG 依赖链就有 7.70 ms；"
            "② 主要空间在图外宿主税 3.15 ms + 跨算子融合消 mHC/FP8 小核/TP AllReduce 固定延迟；③ Pooled SFA 四 VEC 真 gather 已被 8 卡实测证伪（11L 仅省 0.011 ms），不可凭低载荷吞吐盲目预估高收益。"
        ),
    )


def audit_10t_e56_w8(hw: SheetHardwarePeaks | None = None) -> PhysicalAuditReport:
    """Track 1 v3 audit for 10T E56 W8 (DSpark-7 / MTP7, BS1, W=8, 255K)."""
    hw = hw or SheetHardwarePeaks()
    probes = _read_118_hbm_probes()
    w2_tbs = probes["w2_panel_nz_read_tbs"]

    origin_rel = "outputs/night-20261207-bs4/li-stock-graph/receipt/candidate/graphs/origin-device0-1316989-fcaeffd46f1846768564594bd8d9afcd.json"
    w8_doc_rel = "dev_docs/glm53-flash-w4a4-va/2026-12-08-10t-w8-implementation-validation.md"
    w8_opt_rel = "dev_docs/glm53-flash-w4a4-va/2026-12-08-10t-w8-optimization-and-branch-analysis.md"

    # Exact same 78L 10T E56 common weights read ONCE per W=8 verify window
    weights, calls, flops_by_dtype, extra_weights, extra_calls = _parse_10t_origin_graph(
        origin_rel, batch_rows=8
    )
    common_w_10fam = sum(weights.values())  # 23,410,397,184 B
    extra_w_total = sum(extra_weights.values())
    common_w_total = common_w_10fam + extra_w_total

    # Exact lm_head boundary from archived 116 W8 graph (Astra fix #1!)
    lm_head_bytes, lm_head_dims, lm_head_dtype, w8_origin_rel = _read_w8_lm_head_spec()
    assert lm_head_bytes == 1_903_165_440  # 154880 * 6144 * 2 B = 0.476 ms @ 4.0 TB/s
    lm_head_flops_bf16 = 2.0 * 8 * prod(lm_head_dims)

    # Routed experts per W=8 verify window (E56, topk=16, 7 experts/rank):
    # - Unconditional mathematical lower bound on busiest rank: ceil(16/8)=2 experts/layer -> 150 layer-experts
    # - Independent uniform 8-row expectation (NOT a strict lower bound!): 75 * 7 * (1 - (40/56)^8) = 489
    # - Full saturation envelope: 525 / 525 layer-experts
    single_mat_mxfp4 = (6144 * 4096 // 2) + (6144 * 4096 // 32)
    per_expert_w13_w2_bytes = 3 * single_mat_mxfp4  # 40,108,032 B = 38.25 MiB
    experts_math_min = 75 * ceil(16 / 8)  # 150 (strict unconditional!)
    experts_expected_w8 = round(75 * 7 * (1.0 - (40.0 / 56.0) ** 8))  # 489 (expectation scenario only!)
    experts_full_sat = 75 * 7  # 525

    routed_min_bytes = experts_math_min * per_expert_w13_w2_bytes
    routed_expected_bytes = experts_expected_w8 * per_expert_w13_w2_bytes
    routed_full_bytes = experts_full_sat * per_expert_w13_w2_bytes

    # Distinguish 1-DP-rank (8 rows -> 16 avg routed tokens/rank/layer) vs 8-DP-rank concurrent (64 rows -> 128/rank/layer)
    # P1.5 Archive Audit verified ALL 8 DP ranks run distinct active requests (owner=null) on 116 W8!
    flops_1dp = dict(flops_by_dtype)
    flops_1dp["fp4"] = flops_1dp.get("fp4", 0.0) + 75 * 16 * 6.0 * 6144 * 4096
    flops_1dp["bf16"] = flops_1dp.get("bf16", 0.0) + lm_head_flops_bf16

    # KDA FP32 state for BS1 W8 (59L, 1 request, 64 heads, 128x128 FP32)
    kda_one_state_bs1 = 59 * 1 * 64 * 128 * 128 * 4  # 247,463,936 B (matches wave9d 247.5 MB verbatim!)
    kda_state_min_rw = 2 * kda_one_state_bs1  # 494,927,872 B (1R+1W in-UB 8-step recurrence)
    kda_state_snapshot8_rw = 9 * kda_one_state_bs1  # 1 read + 8 candidate snapshots

    # LI P8 K + scale at 255K (259,840 // 4 = 64,960 pooled keys, 19 DSA layers)
    # AND short 8,960 prefix (8,960 // 4 = 2,240 pooled keys) for exact boundary parity with 116 short runs!
    n_pool_255k = 259840 // 4  # 64,960
    n_pool_8k = 8960 // 4  # 2,240
    li_1x_shared_bytes = 19 * n_pool_255k * (128 + 4)  # 162,919,680 B (0.0407 ms @ 4 TB/s)
    li_1x_shared_8k_bytes = 19 * n_pool_8k * (128 + 4)  # 5,617,920 B (0.0014 ms @ 4 TB/s; delta = 0.0393 ms)
    li_8x_noshare_bytes = 8 * li_1x_shared_bytes  # 1,303,357,440 B
    li_flops_255k = 19 * 8 * 32 * n_pool_255k * 128 * 2.0
    li_flops_8k = 19 * 8 * 32 * n_pool_8k * 128 * 2.0
    flops_1dp["fp8"] = flops_1dp.get("fp8", 0.0) + li_flops_255k

    # SFA KV cache (19L, 2048 selected rows x 528 B/row — IDENTICAL at 8,960 and 255K since 8,960 > 2,048!)
    sfa_1x_overlap_bytes = 19 * 2048 * 528  # 20,545,536 B
    sfa_8x_disjoint_bytes = 8 * sfa_1x_overlap_bytes  # 164,364,288 B
    flops_1dp["bf16"] = flops_1dp.get("bf16", 0.0) + 19 * 8 * 64 * 2048 * 1024 * 2.0

    flops_8dp = dict(flops_1dp)
    flops_8dp["fp4"] = 75 * 128 * 6.0 * 6144 * 4096  # 8 DP ranks concurrent -> 64 rows × top16 / 8 ranks = 128/rank/layer
    flops_8dp_8k = dict(flops_8dp)
    flops_8dp_8k["fp8"] = flops_8dp_8k["fp8"] - li_flops_255k + li_flops_8k
    flops_8dp_8k_no_head = dict(flops_8dp_8k)
    flops_8dp_8k_no_head["bf16"] -= lm_head_flops_bf16

    # EP8 communication pigeonhole minimum (Astra fix #2!): >=2 remote owners per token, NOT 7!
    min_remote_owners = ceil(16 / 7) - 1  # 2
    token_disp_plus_comb_bytes = 3264 + 12288  # 15,552 B
    ep_comm_pigeonhole_min_bytes = 75 * 8 * min_remote_owners * token_disp_plus_comb_bytes  # 18,662,400 B
    ep_comm_dedup7_ref_bytes = 75 * 8 * 7 * token_disp_plus_comb_bytes  # 65,318,400 B

    flops_1dp_no_head = dict(flops_1dp)
    flops_1dp_no_head["bf16"] -= lm_head_flops_bf16
    cube_ms_1dp = hw.cube_ms_by_dtype(flops_1dp)
    cube_ms_1dp_no_head = hw.cube_ms_by_dtype(flops_1dp_no_head)
    cube_ms_8dp = hw.cube_ms_by_dtype(flops_8dp)
    cube_ms_8dp_8k = hw.cube_ms_by_dtype(flops_8dp_8k)
    cube_ms_8dp_8k_no_head = hw.cube_ms_by_dtype(flops_8dp_8k_no_head)
    total_cube_1dp_ms = sum(cube_ms_1dp.values())
    total_cube_1dp_no_head_ms = sum(cube_ms_1dp_no_head.values())
    total_cube_8dp_ms = sum(cube_ms_8dp.values())
    total_cube_8dp_8k_ms = sum(cube_ms_8dp_8k.values())
    total_cube_8dp_8k_no_head_ms = sum(cube_ms_8dp_8k_no_head.values())

    # 116 Board anchors parsed directly from raw logs/JSONs (D2 -> old P3 -> Phase 2 exact -> Wave P4 Full vs VA!)
    from mk_sim.kernel_brackets import (
        build_dspark7_eight_card_progression,
        parse_wave7_applied_trace,
    )

    dspark7_stages, p4_stage_meds = build_dspark7_eight_card_progression()
    w7_trace = parse_wave7_applied_trace()
    st_by_dir = {s.dir_name: s for s in dspark7_stages}
    st_d2 = st_by_dir["d2-unpacked"]
    st_fix1 = st_by_dir["measure-fix1-unpacked"]
    st_old_p3 = st_by_dir["measure-p3-unpacked"]
    st_p2_exact = st_by_dir["ds7-116-p2-evidence"]
    st_p4_full = st_by_dir["ds7-116-p4-full-8card-evidence"]
    st_va_ref = st_by_dir["10t-930-va-megamoe-ref"]

    d2_graph_ms = 45.075  # excludes lm_head
    fix1_graph_ms = float(st_fix1.graph_device_p50_ms or 37.718)
    p3_graph_ms = float(st_old_p3.graph_device_p50_ms or 37.676)
    p2_exact_graph_ms = float(st_p2_exact.graph_device_p50_ms or 30.633)
    p4_graph_ms = float(st_p4_full.graph_device_p50_ms or 30.750)
    va_graph_ms = float(st_va_ref.graph_device_p50_ms or 31.633)
    va_itl_ms = st_va_ref.itl_2row_p50_ms  # 34.039 ms

    d2_itl_2row_ms = st_d2.itl_2row_p50_ms
    d2_itl_8row_ms = float(st_d2.itl_8row_p50_ms or 62.791)
    fix1_itl_2row_ms = st_fix1.itl_2row_p50_ms
    fix1_itl_8row_ms = float(st_fix1.itl_8row_p50_ms or 60.685)
    p3_itl_2row_ms = st_old_p3.itl_2row_p50_ms
    p3_itl_8row_ms = float(st_old_p3.itl_8row_p50_ms or 52.533)
    p2_exact_itl_2row_ms = st_p2_exact.itl_2row_p50_ms  # 36.259 ms (strict D2 2,048/2,048 bit-exact!)
    p2_exact_itl_8row_ms = float(st_p2_exact.itl_8row_p50_ms or 36.742)
    p4_itl_2row_ms = st_p4_full.itl_2row_p50_ms  # 33.677 ms (Wave P4 Full, beats VA 34.039 ms!)
    p4_itl_8row_ms = float(st_p4_full.itl_8row_p50_ms or 34.339)

    bytes_w8_min_backbone = (
        common_w_total + routed_min_bytes + kda_state_min_rw + li_1x_shared_bytes + sfa_1x_overlap_bytes
    )
    bytes_w8_min_with_lmhead = bytes_w8_min_backbone + lm_head_bytes
    bytes_w8_min_with_lmhead_8k = bytes_w8_min_with_lmhead - (li_1x_shared_bytes - li_1x_shared_8k_bytes)
    bytes_w8_exp_backbone = (
        common_w_total + routed_expected_bytes + kda_state_min_rw + li_1x_shared_bytes + sfa_1x_overlap_bytes
    )
    bytes_w8_exp_with_lmhead = bytes_w8_exp_backbone + lm_head_bytes
    bytes_w8_exp_with_lmhead_8k = bytes_w8_exp_with_lmhead - (li_1x_shared_bytes - li_1x_shared_8k_bytes)
    bytes_w8_full_with_lmhead = (
        common_w_total + routed_full_bytes + kda_state_min_rw + li_1x_shared_bytes + sfa_1x_overlap_bytes + lm_head_bytes
    )
    bytes_w8_full_with_lmhead_8k = bytes_w8_full_with_lmhead - (li_1x_shared_bytes - li_1x_shared_8k_bytes)
    bytes_w8_noshare_with_lmhead = (
        common_w_total
        + routed_expected_bytes
        + kda_state_snapshot8_rw
        + li_8x_noshare_bytes
        + sfa_8x_disjoint_bytes
        + lm_head_bytes
    )

    def _mk_w8(
        scope_id: str,
        title: str,
        tier: str,
        allowed: str,
        fixed: str,
        hbm_bytes: int,
        bw_tbs: float,
        comm_bytes: int,
        includes_lmhead: bool,
        same_window_8k_measured: bool = False,
        dep_ms: float = 0.0,
        notes: str = "",
    ) -> ScopeBoundResult:
        hbm_ms = hw.hbm_ms_at_tbs(hbm_bytes, bw_tbs)
        comm_bw_ms = hw.comm_bw_ms_si(comm_bytes)
        # P1.5 Archive Audit proved ALL 8 DP ranks run distinct active requests (owner=null) on 116 W8!
        # Use exact 8-DP 64-row unconditional pigeonhole Cube floor (>=128 routed tok/rank/layer).
        if same_window_8k_measured:
            cube_ms = total_cube_8dp_8k_ms if includes_lmhead else total_cube_8dp_8k_no_head_ms
        else:
            cube_ms = total_cube_8dp_ms if includes_lmhead else (total_cube_8dp_ms - (lm_head_flops_bf16 / (hw.cube_fp16_tflops * 1e12) * 1e3))
        terms = {"HBM": hbm_ms, "Cube": cube_ms, "Comm_BW": comm_bw_ms, "Dep_Fixed": dep_ms}
        dom = max(terms, key=lambda k: terms[k])
        val = terms[dom]
        # STRICT WINDOW PARITY (v5.1.1): ONLY pair 8,960 short-window bounds with 116 8,960 short-window U!
        # Leave 255K ratios as None until 255K 8-card U is measured.
        sp_va = None
        sp_mk = None
        if val > 0 and same_window_8k_measured:
            sp_va = d2_graph_ms / val if not includes_lmhead else va_graph_ms / val
            sp_mk = p4_graph_ms / val if includes_lmhead else None
        return ScopeBoundResult(
            scope_id=scope_id,
            title=title,
            tier=tier,
            is_strict_lower_bound=(tier == "strict_bound"),
            allowed_transforms=allowed,
            fixed_invariants=fixed,
            total_hbm_bytes=hbm_bytes,
            hbm_bw_tbs_used=bw_tbs,
            hbm_floor_ms=hbm_ms,
            cube_floor_ms=cube_ms,
            comm_bw_floor_ms=comm_bw_ms,
            comm_latency_floor_ms=None,
            dep_or_fixed_floor_ms=dep_ms,
            bound_ms=val,
            dominant_term=dom,
            binary_1024_hbm_ms=hw.hbm_ms_binary_llmsim(hbm_bytes),
            speedup_ceiling_vs_va=sp_va,
            speedup_ceiling_vs_mk=sp_mk,
            notes=notes,
        )

    bytes_w8_min_backbone_8k = bytes_w8_min_backbone - (li_1x_shared_bytes - li_1x_shared_8k_bytes)
    # Tier 1: ONLY true mathematical unconditional lower bounds (150 experts) — 8,960 & 255K STRICTLY SEPARATED!
    strict_bounds = [
        _mk_w8(
            "A0_w8_math_min_backbone_8k",
            "L_win_min (8,960 短窗, 不含 lm_head, 对齐 D2: 鸽巢 150 专, SI 4.0 TB/s)",
            "strict_bound",
            "允许任意融合、UB 8 步递推 1R+1W、8 行共享 1× LI/SFA、极端同专家路由（不依赖路由分布假设）",
            "78L 10T 公共权重 (23.43 GB) + 75×ceil(16/8)=150 专 (6.02 GB) + 8,960 最小状态/LI/SFA；不含 lm_head",
            bytes_w8_min_backbone_8k,
            hw.hbm_bw_tbs_si,
            ep_comm_pigeonhole_min_bytes,
            includes_lmhead=False,
            same_window_8k_measured=True,
            notes="150 层-专家由 max_r sum_l E_lr >= ceil(75*16/8)=150 成立；同窗对齐 D2 (45.075 ms)",
        ),
        _mk_w8(
            "A0_w8_math_min_with_lmhead_8k",
            "L_win_min+head (8,960 短窗, 含 BF16 lm_head, 对齐 116 8,960 实测: 150 专, SI 4.0 TB/s)",
            "strict_bound",
            "同上，并纳入 `GLM53_MK_DSPARK_TARGET_HEAD=mk` 图内最后节点 `matmul_lmheadA5 [154880, 6144]`",
            f"8,960 短窗完整图含 head = {bytes_w8_min_with_lmhead_8k/1e9:.4f} GB ({hw.hbm_ms_si(bytes_w8_min_with_lmhead_8k):.6f} ms @ 4.0 TB/s)",
            bytes_w8_min_with_lmhead_8k,
            hw.hbm_bw_tbs_si,
            ep_comm_pigeonhole_min_bytes,
            includes_lmhead=True,
            same_window_8k_measured=True,
            notes=f"与 116 8,960 短窗纯图严格同窗同边界：P4 ({p4_graph_ms:.3f} ms) 条件封顶 <= {math.ceil(p4_graph_ms / hw.hbm_ms_si(bytes_w8_min_with_lmhead_8k) * 100)/100:.2f}×，P2 逐位一致 ({p2_exact_graph_ms:.3f} ms) <= {math.ceil(p2_exact_graph_ms / hw.hbm_ms_si(bytes_w8_min_with_lmhead_8k) * 100)/100:.2f}×",
        ),
        _mk_w8(
            "A0_w8_math_min_with_lmhead_255k",
            "L_win_min+head (255K 长窗, 含 BF16 lm_head: 150 专, SI 4.0 TB/s; 255K 实测 U 待补)",
            "strict_bound",
            "同上，但前缀为 255K (259,840 -> 64,960 pooled keys, 较 8,960 多 +0.039 ms)",
            f"255K 长窗完整图含 head = {bytes_w8_min_with_lmhead/1e9:.4f} GB ({hw.hbm_ms_si(bytes_w8_min_with_lmhead):.6f} ms @ 4.0 TB/s)",
            bytes_w8_min_with_lmhead,
            hw.hbm_bw_tbs_si,
            ep_comm_pigeonhole_min_bytes,
            includes_lmhead=True,
            same_window_8k_measured=False,  # NO 255K 8-card U yet -> leave ceiling blank!
            notes="116 尚无 255K 同窗 8 卡实测 U，故不配 8,960 短窗实测计算加速封顶（严禁跨窗长相除）",
        ),
    ]

    # Tier 2: Routing-expectation & implementation-restricted scenarios
    restricted_scenarios = [
        _mk_w8(
            f"SCEN_w8_expected_{experts_expected_w8}_backbone",
            f"路由情景 · 1-DP 8 行独立均匀期望 ({experts_expected_w8}/525 专家, 不含 lm_head, 255K, SI 4.0 TB/s)",
            "restricted_scenario",
            "按单 DP rank 8 行独立均匀路由期望点亮 6.526/7 专家 (489 专家) 计，非无条件数学下界",
            f"公共权重 23.43 GB + {experts_expected_w8} 专家 ({routed_expected_bytes/1e9:.2f} GB) + 最小状态/LI/SFA",
            bytes_w8_exp_backbone,
            hw.hbm_bw_tbs_si,
            ep_comm_dedup7_ref_bytes,
            includes_lmhead=False,
            same_window_8k_measured=False,
            notes="移出严格下界表：489 为单 DP 8 行独立均匀分布期望而非逐输入数学下界",
        ),
        _mk_w8(
            f"SCEN_w8_expected_{experts_expected_w8}_with_lmhead_8k",
            f"路由情景 · 1-DP 8 行独立均匀期望 ({experts_expected_w8}/525 专家 + BF16 lm_head, 8,960 短窗, SI 4.0 TB/s)",
            "restricted_scenario",
            "同上，8,960 短窗与 116 实测窗长一致（注：116 实测为 8-DP 64 行并发，满载参考见下行 525 专家）",
            f"489 专家骨架 + lm_head (8,960) = {bytes_w8_exp_with_lmhead_8k/1e9:.3f} GB ({hw.hbm_ms_si(bytes_w8_exp_with_lmhead_8k):.3f} ms; 255K 为 {hw.hbm_ms_si(bytes_w8_exp_with_lmhead):.3f} ms)",
            bytes_w8_exp_with_lmhead_8k,
            hw.hbm_bw_tbs_si,
            ep_comm_dedup7_ref_bytes,
            includes_lmhead=True,
            same_window_8k_measured=True,
            notes="单 DP 8 行路由期望参考情景（非下界）",
        ),
        _mk_w8(
            "SCEN_w8_expected_8dp_525_with_lmhead_8k",
            "路由情景 · 8-DP 64 行并发均匀期望/满点亮上包络 (525/525 专家 + lm_head, 8,960 短窗, SI 4.0 TB/s)",
            "restricted_scenario",
            "P1.5 核查实证 116 全 8 DP rank 并发 (owner=null -> 64 行/层)，独立均匀期望即达 525.00/525 专家，非逐输入数学下界",
            f"525 专家 ({routed_full_bytes/1e9:.2f} GB) + 公共权重 + lm_head + 8,960 最小状态/LI/SFA = {bytes_w8_full_with_lmhead_8k/1e9:.3f} GB ({hw.hbm_ms_si(bytes_w8_full_with_lmhead_8k):.3f} ms)",
            bytes_w8_full_with_lmhead_8k,
            hw.hbm_bw_tbs_si,
            ep_comm_dedup7_ref_bytes,
            includes_lmhead=True,
            same_window_8k_measured=True,
            notes="与 1-DP 489 期望差 +0.361 ms；真实逐输入实例下界仍需 P1.5 冻结 8-rank groups:int64[7] 回执确认",
        ),
        _mk_w8(
            "SCEN_w8_full_525_with_lmhead",
            "路由情景 · 本地 7 专家满点亮上包络 (525/525 专家 + lm_head, 255K, SI 4.0 TB/s)",
            "restricted_scenario",
            "假设 75 层全部 7 个本地专家均被 W=8 点亮，含 lm_head (255K)",
            f"525 专家 ({routed_full_bytes/1e9:.2f} GB) + 公共权重 + lm_head + 最小状态/LI/SFA",
            bytes_w8_full_with_lmhead,
            hw.hbm_bw_tbs_si,
            ep_comm_dedup7_ref_bytes,
            includes_lmhead=True,
            same_window_8k_measured=False,
            notes=f"与 489 期望情景仅差 +{hw.hbm_ms_si(routed_full_bytes - routed_expected_bytes):.3f} ms",
        ),
        _mk_w8(
            "SCEN_w8_noshare_snap8",
            "受限情景 · 无跨行 LI/SFA 共享 + 8 步 KDA 快照落盘 (+ lm_head, 255K, SI 4.0 TB/s)",
            "restricted_scenario",
            "保留 stock `for i in range(8)` 独立读 LI/SFA 与 9× KDA 状态访问",
            f"{experts_expected_w8} 专家 + lm_head + 8× LI (1.30 GB) + 8× SFA (0.16 GB) + 9× KDA 状态 (2.23 GB)",
            bytes_w8_noshare_with_lmhead,
            hw.hbm_bw_tbs_si,
            ep_comm_dedup7_ref_bytes,
            includes_lmhead=True,
            same_window_8k_measured=False,
            notes=f"量化跨行共享 + UB 原地递推在 4 TB/s 下的字节贡献 (+{hw.hbm_ms_si(bytes_w8_noshare_with_lmhead - bytes_w8_exp_with_lmhead):.3f} ms)",
        ),
        _mk_w8(
            "SCEN_w8_wave7_32aic_64aiv_free_dag",
            "启发式回放观察 · 冻结 Wave 7 现核代价的 32-AIC+64-AIV 一次贪心排程 (28.356 ms, 非调度下界)",
            "restricted_scenario",
            "冻结 Wave 7 `2,511 ops` 实测单 tile 耗时，放开队列跑一次贪心列表排程（仅作单次启发式观察，不构成调度收益上界！）",
            "device_0 Wave 7 固定代价：FIFO 28.507 ms vs 一次贪心 28.356 ms (零 wake 窗口差 0.151 ms；wake=500 ns 版差 0.210 ms)",
            bytes_w8_exp_with_lmhead_8k,
            hw.hbm_bw_tbs_si,
            ep_comm_dedup7_ref_bytes,
            includes_lmhead=True,
            same_window_8k_measured=False,
            dep_ms=28.356,
            notes="仅记录一次启发式重排的窗口差（0.151 / 0.210 ms），绝不将该启发式差值当作调度上界或已证夹逼",
        ),
    ]

    # Tier 3: Empirical hardware microbenchmark & cold-HBM roofs
    lmhead_cold_tbs = lm_head_bytes / (0.6109145e-3 * TB_SI)  # 3.1153 TB/s from Wave 7 Final LMHead!
    engineering_scenarios = [
        _mk_w8(
            "ENG_w8_116_cold_hbm_312_with_lmhead_8k",
            f"经验带宽情景 · 116 LMHead 冷读实测 ({lmhead_cold_tbs:.3f} TB/s) × W8 489 期望 + lm_head (8,960 短窗)",
            "empirical_roof",
            f"按 116 同机 Wave 7 `Final LMHead` (1.903 GB / 0.611 ms = {lmhead_cold_tbs:.3f} TB/s) 换算（非芯片容量证明）",
            f"{lmhead_cold_tbs:.3f} TB/s × {bytes_w8_exp_with_lmhead_8k/1e9:.3f} GB (8,960={hw.hbm_ms_at_tbs(bytes_w8_exp_with_lmhead_8k, lmhead_cold_tbs):.3f} ms; 255K={hw.hbm_ms_at_tbs(bytes_w8_exp_with_lmhead, lmhead_cold_tbs):.3f} ms)",
            bytes_w8_exp_with_lmhead_8k,
            lmhead_cold_tbs,
            ep_comm_dedup7_ref_bytes,
            includes_lmhead=True,
            same_window_8k_measured=True,
            notes="经验速率参照情景（非下界）；注意 `markov_w2 4.40 TB/s` 是 75.6 MiB × 7 命中 128 MiB L2，非冷 HBM",
        ),
        _mk_w8(
            "ENG_w8_118_w2_sustained_with_lmhead",
            f"经验带宽情景 · 118 W2 持续读 ({w2_tbs:.3f} TB/s) × W8 489 期望 + lm_head (255K)",
            "empirical_roof",
            f"按 118 实测大块持续读 {w2_tbs:.3f} TB/s 估算（非数学下界）",
            f"{w2_tbs:.4f} TB/s × {bytes_w8_exp_with_lmhead/1e9:.3f} GB (含 lm_head 1.903 GB)",
            bytes_w8_exp_with_lmhead,
            w2_tbs,
            ep_comm_dedup7_ref_bytes,
            includes_lmhead=True,
            same_window_8k_measured=False,
            notes="仅作大块读尺度参考，不作通用天花板",
        ),
    ]

    # Observed breakdown for 10T W8 — NOW WITH REAL 8-RANK 1ns WAVE 7 TRACE + WAVE P4 FULL!
    fam_map = {f.family: f for f in w7_trace["families"]}
    w13_bytes_75l = 75 * 7 * 2 * single_mat_mxfp4  # 75L x 7 experts W13
    w2_bytes_75l = 75 * 7 * single_mat_mxfp4  # 75L x 7 experts W2
    kda_qkv_bytes = weights["KDA QKV"]
    kda_o_bytes = weights["KDA O"]
    c8_mm_bytes = weights["C8 O"] + weights["C8 other attention"]
    mhc_bytes_all = extra_weights.get("mHC split-K 投影 (FP32)", 368_050_176)

    headroom = [
        _make_headroom_entry(
            component="图外净暴露 · 2 行接受 (D2 15.89 -> 旧P3 13.43 -> P2 5.63 -> Wave P4 Full 2.927 ms)",
            domain="off_graph",
            va_ms=va_itl_ms - va_graph_ms,  # 2.407 ms VA+MegaMoE ref
            mk_ms=p4_itl_2row_ms - p4_graph_ms,  # 2.927 ms Wave P4 Full!
            mandatory_bytes=None,
            hw=hw,
            lever=(
                f"图外已较 fix1 (22.34 ms) 压降 -86.9% 至 {p4_itl_2row_ms - p4_graph_ms:.3f} ms（VA+MegaMoE 为 2.407 ms）；"
                f"剩余由 3L Draft 实算 (~1.53 ms) + KDA stage_stream (0.284 ms) + 宿主/屏障尾泡 (~1.1 ms) 构成，精确数值剩余上限仅 ~0.8–1.3 ms"
            ),
            source="ds7-116-p4-full-8card-evidence/summary.json & 10t-930 VA+MegaMoE",
        ),
        _make_headroom_entry(
            component="稀疏 MoE W13 v2 (75L, Wave 7 8-rank 1ns trace 独占)",
            domain="in_graph_compute",
            va_ms=None,
            mk_ms=fam_map["W13"].steady_exclusive_p50_ms,
            mandatory_bytes=w13_bytes_75l,
            hw=hw,
            lever=(
                f"图内第 1 瓶颈 (累计 {fam_map['W13'].sum_layer_p50_ms:.3f} / 独占 {fam_map['W13'].steady_exclusive_p50_ms:.3f} / CP 6.191 ms)；"
                "ND 步进 + 27/74 层 4 核空转 + >32 行二次扫权重 -> K1 原地 Panel-NZ + 8-strip/Chunk64 目标 -1.05~-1.55 ms (含 W2)"
            ),
            source="ds7-116-wave7-applied-trace/op-family-comparison.csv",
        ),
        _make_headroom_entry(
            component="稀疏 MoE W2 v2 (75L, Wave 7 8-rank 1ns trace 独占)",
            domain="in_graph_compute",
            va_ms=None,
            mk_ms=fam_map["W2"].steady_exclusive_p50_ms,
            mandatory_bytes=w2_bytes_75l,
            hw=hw,
            lever=(
                f"图内第 2 瓶颈 (累计 {fam_map['W2'].sum_layer_p50_ms:.3f} / 独占 {fam_map['W2'].steady_exclusive_p50_ms:.3f} / CP 3.086 ms)；"
                "壁钟 2.25 / 32 核 2.33 TB/s，较同机 LMHead (3.12 TB/s) 留有 ~25% 布局带宽空间 -> K1 Panel-NZ"
            ),
            source="ds7-116-wave7-applied-trace/op-family-comparison.csv",
        ),
        _make_headroom_entry(
            component="KDA 投影族 (QKV 独占 2.127 + O 1.159 + side 0.076 ms)",
            domain="in_graph_compute",
            va_ms=None,
            mk_ms=round(
                fam_map["KDA QKV"].steady_exclusive_p50_ms
                + fam_map["KDA O"].steady_exclusive_p50_ms
                + fam_map["KDA side proj"].steady_exclusive_p50_ms,
                3,
            ),
            mandatory_bytes=kda_qkv_bytes + kda_o_bytes + weights["KDA auxiliary"],
            hw=hw,
            lever="KDA QKV 32 核已达 3.03 TB/s (近冷 HBM 顶)，Wave 6 已将 side proj 滞后 472->0；KDA O (2.51 TB/s) 可接 O32 Panel-NZ",
            source="ds7-116-wave7-applied-trace/op-family-comparison.csv",
        ),
        _make_headroom_entry(
            component="B8 EP8 通信 + Finalize (Send 0.311 + RecvFused 0.781 + Combine 1.077 + Fin 0.350)",
            domain="in_graph_comm",
            va_ms=None,
            mk_ms=round(
                fam_map["B8 Send"].steady_exclusive_p50_ms
                + fam_map["B8 ReceiveFused"].steady_exclusive_p50_ms
                + fam_map["B8 CombineDirect"].steady_exclusive_p50_ms
                + fam_map["B8 Finalize"].steady_exclusive_p50_ms,
                3,
            ),
            mandatory_bytes=ep_comm_pigeonhole_min_bytes,
            hw=hw,
            lever="G1+G4 已砍 0.47 ms 并消灭 75 个 ReceiveCopy；但 B8 Combine (CP 2.13 ms, 仅 8 AIV, 跨卡偏斜 0.507 ms) 扩 24–32 AIV 预计可省 0.35–0.60 ms",
            source="ds7-116-wave7-applied-trace/op-family-comparison.csv",
        ),
        _make_headroom_entry(
            component="mHC 全链 (project 0.666 + reduce 1.046 + post 0.583 ms 独占)",
            domain="in_graph_compute",
            va_ms=None,
            mk_ms=round(
                fam_map["mHC project"].steady_exclusive_p50_ms
                + fam_map["mHC reduce"].steady_exclusive_p50_ms
                + fam_map["mHC post"].steady_exclusive_p50_ms,
                3,
            ),
            mandatory_bytes=mhc_bytes_all,
            hw=hw,
            lever="另贡献第 1 大全核空等 mhc_project->reduce 0.383 ms；32-MIX 全融合已证伪 (+14.31 µs)，K5 8+8 拆分实测 148 站链净省 0.115 ms",
            source="ds7-116-wave7-applied-trace/op-family-comparison.csv & k5 card2.json",
        ),
        _make_headroom_entry(
            component="C8 稀疏注意力全链 (matmuls 1.277 + SFA 1.180 + expand_pool 0.184 ms)",
            domain="in_graph_compute",
            va_ms=None,
            mk_ms=round(
                fam_map["C8 matmuls"].steady_exclusive_p50_ms
                + fam_map["C8 SFA"].steady_exclusive_p50_ms
                + fam_map["C8 expand_pool"].steady_exclusive_p50_ms,
                3,
            ),
            mandatory_bytes=c8_mm_bytes + sfa_1x_overlap_bytes + li_1x_shared_8k_bytes,
            hw=hw,
            lever="C8 O 达 2.99 TB/s，SFA 多头拆核已证伪；K7 主攻 q_b T=43->32 单波次 + (8,128) 微量化 + 接入 Wave 8A expand_pool (255K 增 LI ~+0.73 ms)",
            source="ds7-116-wave7-applied-trace/op-family-comparison.csv",
        ),
        _make_headroom_entry(
            component="KDA S0 v3 递推 (59L, 独占 1.180 ms)",
            domain="in_graph_compute",
            va_ms=None,
            mk_ms=fam_map["KDA S0 v3"].steady_exclusive_p50_ms,
            mandatory_bytes=kda_state_min_rw,
            hw=hw,
            lever="已从早期 152.3 µs/L 狂砍至 21.1 µs/L；下步改直读 VA pool 彻底消掉图外 0.284 ms (247.5 MB) stage_stream 拷贝",
            source="ds7-116-wave7-applied-trace/op-family-comparison.csv",
        ),
        _make_headroom_entry(
            component="图内全核空等气泡 (Wave 7 稳态 P50, 较 Wave 5 降 -0.208 ms)",
            domain="in_graph_bubble",
            va_ms=None,
            mk_ms=w7_trace["idle_p50_ms"],
            mandatory_bytes=None,
            hw=hw,
            lever="Top-3 空等：mhc_project->reduce 0.383 + B8 ReceiveFused->W13 0.191 + kda_s0_mx->kda_o 0.138 ms",
            source="ds7-116-wave7-applied-trace/comparison.json",
        ),
        _make_headroom_entry(
            component="末层 BF16 lm_head [154880, 6144] (op_id=2510, 实锤冷 HBM 标尺)",
            domain="in_graph_compute",
            va_ms=None,
            mk_ms=fam_map["Final LMHead"].steady_exclusive_p50_ms,
            mandatory_bytes=lm_head_bytes,
            hw=hw,
            lever=f"1.903 GB / {fam_map['Final LMHead'].steady_exclusive_p50_ms:.3f} ms = {lmhead_cold_tbs:.2f} TB/s (32 核 3.18 TB/s)——已撞 116 真实冷 HBM 墙，无须重捕切 tile",
            source="ds7-116-wave7-applied-trace/op-family-comparison.csv",
        ),
        _make_headroom_entry(
            component="Shared FFN (75L, 累计 4.714 ms 但独占仅 0.291 ms)",
            domain="in_graph_compute",
            va_ms=None,
            mk_ms=fam_map["Shared FFN"].steady_exclusive_p50_ms,
            mandatory_bytes=weights["shared experts"],
            hw=hw,
            lever="0/600 晚于 Combine/Finalize (中位提前 13.5 µs)，已被完全隐藏，非关键路径",
            source="ds7-116-wave7-applied-trace/op-family-comparison.csv",
        ),
    ]

    # Per-committed-token table (aligned to Wave P4 Full & Phase 2 exact with lm_head!)
    l_min_head_8k = strict_bounds[1].bound_ms
    l_min_head_255k = strict_bounds[2].bound_ms
    l_exp_head = restricted_scenarios[1].bound_ms
    l_exp_head_255k = hw.hbm_ms_si(bytes_w8_exp_with_lmhead)
    l_emp_head = engineering_scenarios[1].bound_ms  # 16.642 ms W2 probe ref
    committed_rows: list[CommittedTokenRow] = []
    for a in (1, 2, 3, 4, 6, 8):
        d2_round = d2_itl_2row_ms / 2.0 if a == 2 else (d2_itl_8row_ms / 8.0 if a == 8 else None)
        fix1_round = fix1_itl_2row_ms / 2.0 if a == 2 else (fix1_itl_8row_ms / 8.0 if a == 8 else None)
        p3_round = p3_itl_2row_ms / 2.0 if a == 2 else (p3_itl_8row_ms / 8.0 if a == 8 else None)
        p2_exact_round = p2_exact_itl_2row_ms / 2.0 if a == 2 else (p2_exact_itl_8row_ms / 8.0 if a == 8 else None)
        p4_round = p4_itl_2row_ms / 2.0 if a == 2 else (p4_itl_8row_ms / 8.0 if a == 8 else None)
        committed_rows.append(
            CommittedTokenRow(
                accepted_tokens=a,
                strict_min_with_lmhead_ms_per_tok=l_min_head_8k / a,
                expected_489_with_lmhead_ms_per_tok=l_exp_head / a,
                empirical_274_with_lmhead_ms_per_tok=l_emp_head / a,
                measured_d2_graph_ms_per_tok=d2_graph_ms / a,
                measured_p3_graph_ms_per_tok=p3_graph_ms / a,
                measured_p4_graph_ms_per_tok=p4_graph_ms / a,
                measured_d2_round_itl_ms_per_tok=d2_round,
                measured_fix1_round_itl_ms_per_tok=fix1_round,
                measured_p3_round_itl_ms_per_tok=p3_round,
                measured_p2_exact_round_itl_ms_per_tok=p2_exact_round,
                measured_p4_round_itl_ms_per_tok=p4_round,
            )
        )

    ledger = [
        TensorLedgerEntry("78L 10T 公共权重 (10 族 + 小型 norm/indexer, 每窗只读 1 次)", "weight", 1049, common_w_total, "与 10T BS4 同一 3,640 节点实图权重 (`23.427 GB`)", origin_rel),
        TensorLedgerEntry(
            f"Routed Experts (严格无条件鸽巢下界 150 专家; 均匀期望 {experts_expected_w8} / 满饱和 525 归情景表)",
            "weight",
            experts_math_min * 2,
            routed_min_bytes,
            f"MXFP4+1/32 (`38.25 MiB`/专家; 150->{routed_min_bytes/1e9:.2f} GB [严格], {experts_expected_w8}->{routed_expected_bytes/1e9:.2f} GB [期望], 525->{routed_full_bytes/1e9:.2f} GB [饱和])",
            w8_opt_rel,
        ),
        TensorLedgerEntry(
            "BF16 lm_head (`[154880, 6144]`, Wave9ABCD fix1 图内 op_id=2733)",
            "lm_head",
            1,
            lm_head_bytes,
            f"BF16 `[154880, 6144]` = `{lm_head_bytes/1e9:.4f} GB` (`0.476 ms` @ 4 TB/s); D2 在图外, fix1 在图内",
            w8_origin_rel,
        ),
        TensorLedgerEntry("KDA FP32 状态最小读写 (BS1, 1R+1W)", "state", 59, kda_state_min_rw, "FP32 `[1,64,128,128]` × 2 = `494.9 MB` (单遍 `247.5 MB` 对齐 wave9d 实测)", w8_doc_rel),
        TensorLedgerEntry("LI P8 共享前缀唯一 K+scale (255K, 1×)", "kv_li", 19, li_1x_shared_bytes, "FP8+FP32 scale `64,960 × 132 B` = `162.9 MB` (8 行独立为 `1.303 GB`)", w8_doc_rel),
        TensorLedgerEntry("SFA KV 唯一行下界 (19L, 1× 重叠)", "kv_sfa", 19, sfa_1x_overlap_bytes, "FP8+scale `528 B/row`; 1×=`20.55 MB`, 8×独立=`164.36 MB`", origin_rel),
        TensorLedgerEntry(
            "EP8 Dispatch+Combine 鸽巢最小跨卡净荷 (W8, >=2 远端卡)",
            "comm",
            150,
            ep_comm_pigeonhole_min_bytes,
            f"鸽巢最少 2 远端卡=`{ep_comm_pigeonhole_min_bytes/1e6:.2f} MB` (全散开 7 远端参考=`{ep_comm_dedup7_ref_bytes/1e6:.2f} MB`; 不设通用 RTT 硬下界)",
            w8_opt_rel,
        ),
    ]

    return PhysicalAuditReport(
        scenario_id="glm53_flash_10t_e56_w8",
        title="GLM-5.3 Flash 10T E56 W8 (DSpark-7 / MTP7 · BS1 Verify 窗 W=8 · 255K)",
        model_summary="78L 10T E56 (同 BS4 权重 + Wave9ABCD 图内 BF16 lm_head), BS1 Verify Window W=8 (1 anchor + 7 draft), DSpark-7 草稿 (~1.28 ms 图外)",
        topology="8× Ascend A5-POD-DT-8P (116 验证), TP1 / DP8 / EP8, BS=1/rank (8-DP 满载 64 行), W=8, prefix=259,840",
        hardware=hw,
        timing_boundaries={
            "audit_scope": "Target Verify 主模型设备图（严格区分：D2 `45.075 ms` 不含 lm_head；Wave P4 Full `30.750 ms` [2,511 ops] 含图内 `matmul_lmheadA5` 1.903 GB / 0.611 ms）",
            "prefix_boundary_note": (
                "116 实测全序列（D2 -> Phase 2 -> Wave P4 Full）均运行于 `short` 8,960 前缀 (`--max-model-len 9216`)；"
                "稀疏注意力下 8,960 vs 255K 物理 HBM 峰值仅差 `0.039 ms` (19L LI)，但实机 `19L LI` 约差 `+0.73 ms` (Draft Compact FIA 实测完全长度无关 `1.503 vs 1.504 ms`)"
            ),
            "va_megamoe_ref_graph_ms": va_graph_ms,
            "va_megamoe_ref_itl_ms": va_itl_ms,
            "d2_target_graph_ms": d2_graph_ms,
            "fix1_target_graph_ms": fix1_graph_ms,
            "p3_target_graph_ms": p3_graph_ms,
            "p2_exact_target_graph_ms": p2_exact_graph_ms,
            "p4_target_graph_ms": p4_graph_ms,
            "d2_round_itl_2row_ms": d2_itl_2row_ms,
            "d2_round_itl_8row_ms": d2_itl_8row_ms,
            "fix1_round_itl_2row_ms": fix1_itl_2row_ms,
            "fix1_round_itl_8row_ms": fix1_itl_8row_ms,
            "p3_round_itl_2row_ms": p3_itl_2row_ms,
            "p3_round_itl_8row_ms": p3_itl_8row_ms,
            "p2_exact_round_itl_2row_ms": p2_exact_itl_2row_ms,
            "p2_exact_round_itl_8row_ms": p2_exact_itl_8row_ms,
            "p4_round_itl_2row_ms": p4_itl_2row_ms,
            "p4_round_itl_8row_ms": p4_itl_8row_ms,
            "p4_exposed_offgraph_2row_ms": round(p4_itl_2row_ms - p4_graph_ms, 3),
            "bs1_mtp0_ref_graph_ms": 24.299,
            "bs1_mtp0_ref_itl_ms": 30.781,
            "cube_flops_dp_scope_note": (
                f"单 DP rank 8 行 (16 routed tok/rank/L): Cube 峰值 {total_cube_1dp_ms:.3f} ms；"
                f"8-DP 并发满载 64 行 (128 routed tok/rank/L): Cube 峰值 {total_cube_8dp_ms:.3f} ms（均远低于 HBM 墙）。"
            ),
            "offgraph_progression_note": (
                f"116 最新 Wave P4 Full (10T dummy 权重 opt-in 零同步路径) 2/8 行整轮 ITL 为 {p4_itl_2row_ms:.3f}/{p4_itl_8row_ms:.3f} ms"
                f"（与 VA+MegaMoE {va_itl_ms:.3f} ms 的短窗实测点差为 {p4_itl_2row_ms - va_itl_ms:+.3f} ms；"
                f"纯图 {p4_graph_ms:.3f} ms vs VA {va_graph_ms:.3f} ms 差 {p4_graph_ms - va_graph_ms:+.3f} ms；"
                f"严格 Arm D2 2,048/2,048 逐位一致最优为 Phase 2 {p2_exact_itl_2row_ms:.3f} ms，纯图 {p2_exact_graph_ms:.3f} ms）。"
            ),
        },
        provenance_batches=[
            f"10T 公共权重账本 (Batch A, 2026-12-07): `{origin_rel}` (78L 骨架权重 23.427 GB)",
            f"116 Wave 7 8-rank 1ns 硬件 Trace (Batch B, 2026-12-10): `.glm53-integration/mk-dspark-118/ds7-116-wave7-applied-trace/` (`2,511 ops / 65,082 nodes`, 稳态跨度 `30.285 ms`, 末节点 `LMHead 0.611 ms = 3.12 TB/s`)",
            "116 最新 8 卡 Wave P4 Full / P2 实测 (Batch C, 2026-12-10/11): `.glm53-integration/mk-dspark-118/ds7-116-{p2,p3,p4a-stage-graph-8card,p4-full-8card}-evidence/summary.json`",
            f"路由分布声明：严格下界表仅保留无条件鸽巢 150 专家 ({l_min_head_255k:.3f} ms 255K / {l_min_head_8k:.3f} ms 8K)，独立均匀期望（1-DP 8行 {experts_expected_w8} 专 = {l_exp_head:.3f} ms；8-DP 64行 525 专 = {hw.hbm_ms_si(bytes_w8_full_with_lmhead_8k):.3f} ms）严格归入情景表。",
        ],
        ledger_entries=ledger,
        cube_flops_by_dtype=flops_8dp,
        cube_ms_by_dtype=cube_ms_8dp,
        strict_bounds=strict_bounds,
        restricted_scenarios=restricted_scenarios,
        engineering_scenarios=engineering_scenarios,
        headroom_anatomy=headroom,
        headroom_caveat=(
            "口径说明：W8 图内分项直接取自 116 八卡 Wave 7 `2,511 ops` 实采 1ns 硬件 trace 的稳态独占 P50（`ds7-116-wave7-applied-trace`，"
            "总稳态跨度 `30.285 ms` = 单族独占 `22.047 ms` + 多族重叠 `6.786 ms` + 全核空等 `1.456 ms`；Wave P4 Full 复用同一 `328b06cf…` 计划，实测 `graph_device = 30.750 ms`）。"
        ),
        unexplained_gap_notes=[
            "Wave 7 1ns trace 已提供 `op94..2510` 稳态子窗拆解（`30.285 ms` 稳态跨度，注意与 `op0..2510` 完整图端点不同、不得直接相减）；在固定观察代价 DAG 上，一次贪心启发式排程相对 FIFO 的窗口跨度差为 `0.151–0.210 ms`（仅作单次启发式观察，不作排程上界或已证夹逼）。",
            "尚未完全关闭的边界：① `short (8,960)` → `long (255K)` 的 8 卡端到端实测差值（物理仅差 `0.039 ms`，硬件 `19L LI` 预计差 `+0.73 ms`）；② 真实 8 卡路由冻结账本（用于将 L_partition 从鸽巢 150 专家收紧到逐输入 `max_r sum_l E_lr`）；③ `K1/K5/K7` 单卡实证合流 8 卡后的真实净收益（`K2 Router Split-K` 在串行流配对 `+0.72 µs`、默认流配对 `-0.30 µs`）。",
        ],
        committed_token_table=committed_rows,
        extra_diagnostics={
            "experts_math_min": experts_math_min,
            "experts_expected_w8": experts_expected_w8,
            "experts_full_sat": experts_full_sat,
            "lm_head_bytes": lm_head_bytes,
            "lm_head_hbm_4t_ms": round(hw.hbm_ms_si(lm_head_bytes), 4),
            "lm_head_cold_tbs_116": round(lmhead_cold_tbs, 4),
            "li_255k_minus_8k_hbm_4t_ms": round(hw.hbm_ms_si(li_1x_shared_bytes - li_1x_shared_8k_bytes), 4),
            "cube_1dp_8row_ms": round(total_cube_1dp_ms, 4),
            "cube_8dp_64row_ms": round(total_cube_8dp_ms, 4),
            "cube_8dp_64row_8k_ms": round(total_cube_8dp_8k_ms, 4),
            "dp_active_ranks_verified_116": 8,
            "experts_expected_8dp_64row": 525,
            "hbm_full_525_with_lmhead_8k_ms": round(hw.hbm_ms_si(bytes_w8_full_with_lmhead_8k), 4),
            "ep_comm_pigeonhole_min_bytes": ep_comm_pigeonhole_min_bytes,
            "kda_one_state_bs1_bytes": kda_one_state_bs1,
            "wave7_steady_span_ms": w7_trace["steady_span_p50_ms"],
            "wave7_idle_ms": w7_trace["idle_p50_ms"],
        },
        honest_assessment=(
            f"【同边界理论上限与实测锚点（v5.1 严格口径）】固定 8,960 短窗完整图（含图内 lm_head，端点 E1/E3）："
            f"条件物理下界 L_semantic = {l_min_head_8k:.3f} ms（255K 为 {l_min_head_255k:.3f} ms，不依赖路由分布；8-DP 64 行并发 Cube 峰值下界 {total_cube_8dp_8k_ms:.3f} ms 远低于 HBM 墙）；"
            f"相对同边界 Phase 2 逐位一致纯图 ({p2_exact_graph_ms:.3f} ms) 条件封顶 <= {math.ceil(p2_exact_graph_ms / l_min_head_8k * 100) / 100:.2f}×，"
            f"相对 Wave P4 Full 纯图 ({p4_graph_ms:.3f} ms, 10T 零同步 opt-in) 条件封顶 <= {math.ceil(p4_graph_ms / l_min_head_8k * 100) / 100:.2f}×（严禁用整轮 ITL {p4_itl_2row_ms:.3f} ms 作分子）。"
            f"【非下界参考情景单列】1-DP 489 均匀路由期望 @ 4 TB/s = {l_exp_head:.3f} ms（255K {l_exp_head_255k:.3f} ms），"
            f"8-DP 64 行并发均匀期望 525/525 专家 = {hw.hbm_ms_si(bytes_w8_full_with_lmhead_8k):.3f} ms（255K {hw.hbm_ms_si(bytes_w8_full_with_lmhead):.3f} ms），"
            f"按 116 LMHead 冷读实测速率 {lmhead_cold_tbs:.2f} TB/s 折算 = {hw.hbm_ms_at_tbs(bytes_w8_exp_with_lmhead_8k, lmhead_cold_tbs):.3f} ms——均为分布/经验情景，不作芯片上限证明。"
            f"【整轮 ITL（端点 E4）】Phase 2 逐位一致 2/8 行 ITL = {p2_exact_itl_2row_ms:.3f}/{p2_exact_itl_8row_ms:.3f} ms；"
            f"Wave P4 Full (opt-in) = {p4_itl_2row_ms:.3f}/{p4_itl_8row_ms:.3f} ms（与 VA+MegaMoE {va_itl_ms:.3f} ms 短窗点差 {p4_itl_2row_ms - va_itl_ms:+.3f} ms，图外净暴露 {p4_itl_2row_ms - p4_graph_ms:.3f} ms）。"
        ),
    )


def _fmt_opt_ms(v: float | None) -> str:
    return f"{v:.3f}" if v is not None else "—"


def format_physical_audit_markdown(
    reports: list[PhysicalAuditReport],
    *,
    include_brackets: bool = True,
) -> str:
    """Render Track 1 v4 reports (3-Tier Physical Bounds + Observed Breakdown + AscendC Kernel Brackets)."""
    def _ceil2(v: float) -> float:
        return math.ceil(v * 100.0 - 1e-12) / 100.0

    lines: list[str] = [
        "# 主线 1：MegaKernel 理论天花板、实测演进与 AscendC 算子实现夹逼报告（v5.1.1 · 严格同窗同端点口径）",
        "",
        "> **主线 1 核心方法论（2026-12-11 对齐 Astra `01a25995` v5.1 审校）**：",
        "> 1. **全图三层天花板阶梯（严格分表，同窗配对，向上取整 `<=` 绝不因舍入收紧封顶）**：",
        ">    - **Tier 1 · 严格条件物理下界 $L_{\\mathcal{A}}$**：100% SI 十进制硬件峰值（`4.0 TB/s = 4.0 × 10^12 B/s`、`350 GB/s = 350 × 10^9 B/s`、`FP4=1949.7 / FP8=974.8 / BF16=487.4 / FP32=243.7 TFLOP/s`），零经验系数、零期望冒充下界；`8,960` 短窗与 `255K` 长窗严格分列（255K 缺同窗实测 $U$ 时留空）。",
        ">    - **Tier 2 · 受限 / 路由期望 / 启发式观察情景（非下界）**：W8 独立均匀路由期望 `489` 专家、BS1 32-AIC+64-AIV 一次贪心排程观察 `28.356 ms`（非调度下界）、BS4 `525` 逐层屏障、45L 冻结 VA 通信 `4.907 ms`、现核纯 DAG 关键路径 `7.699 ms`。",
        ">    - **Tier 3 · 经验带宽参照情景（非硅片容量证明）**：116 同机 `Final LMHead` 冷读 `3.12 TB/s` 与 118 单卡 W2 `2.741 TB/s`，同时排除 `markov_w2 4.40 TB/s` 这种 `75.6 MiB × 7` L2 命中假象。",
        "> 2. **原始观测量 vs AscendC 实现上下界夹逼（第 4 节）**：",
        ">    - 第 1–3 节表格仅报**原始独立 P50 / 8-rank 1ns 独占观测量与有效载荷吞吐**，绝不做独立 P50 相减或跨端点拼装；",
        ">    - 第 4 节接入 **BS1 DSpark-7 完整 116 八卡演进（D2 `60.9` → Phase 2 逐位一致 `36.26` → Wave P4 Full opt-in `33.68 ms`）**、**Wave 7 `2,511 ops` 1ns 硬件拆解** 及 **22 项 AscendC/Draft 夹逼与证伪反例**（K1 W13/W2 已严格拆行）。",
        "",
        "## 总览对比（三场景三层阶梯 vs 同窗实测参照）",
        "",
        "| 场景 | 同窗实测设备窗 / 服务参照 | Tier 1 严格物理下界 $L_{\\mathcal{A}}$ (SI 4.0 TB/s) | 相对设备窗条件封顶 (原精度向上取整) | Tier 2 代表情景参考 | Tier 3 经验带宽参照 | 核心定位与契约说明 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in reports:
        if r.scenario_id == "glm53_flash_10t_e56_bs4":
            ref_str = (
                f"VA `{r.timing_boundaries['va_device_backbone_p50_ms']:.2f}` / MK `{r.timing_boundaries['mk_device_backbone_p50_ms']:.2f} ms` "
                f"(TPOT `{r.timing_boundaries['va_service_tpot_ms']:.2f}` / `{r.timing_boundaries['mk_service_tpot_ms']:.2f}`)"
            )
            b_strict = r.strict_bounds[0]  # 10.826 ms signed-off weights-only
            b_full = r.strict_bounds[1]  # 11.371 ms stitched full
            b_scen = r.restricted_scenarios[0]  # 525 ep barrier
            b_emp = r.engineering_scenarios[0]  # 16.592 ms @ 2.741 TB/s
            strict_str = f"**{b_strict.bound_ms:.3f} ms** (仅权重) / {b_full.bound_ms:.3f} ms (条件跨批拼接)"
            sp_str = f"条件参考 `<= {_ceil2(r.timing_boundaries['va_device_backbone_p50_ms']/b_full.bound_ms):.2f}×` (vs VA) / `<= {_ceil2(r.timing_boundaries['mk_device_backbone_p50_ms']/b_full.bound_ms):.2f}×` (vs MK)"
            scen_str = f"{b_scen.bound_ms:.3f} ms (525 屏障)"
            emp_str = f"{b_emp.bound_ms:.2f} ms (`2.74 TB/s` 参照)"
            loc = "注：496E (Batch B) + LI/SFA (Batch C) 属条件跨批账本，非逐样本配对封顶；图外税 `9.55 ms` 反噬"
        elif r.scenario_id == "glm53_flash_45l_bs1":
            ref_str = (
                f"VA `{r.timing_boundaries['va_replays_2to7_max_rank_p50_ms']:.2f}` / MK `{r.timing_boundaries['mk_device_graph_span_ms']:.2f} ms` "
                f"(TPOT `{r.timing_boundaries['va_formal_service_tpot_ms']:.2f}` / `{r.timing_boundaries['mk_formal_service_tpot_ms']:.2f}`)"
            )
            b_strict = r.strict_bounds[0]  # 0.578523648 ms exact pigeonhole
            b_scen = r.restricted_scenarios[2]  # 7.699 ms pure DAG CP
            b_emp = r.engineering_scenarios[0]  # 1.423 ms @ 1.626 TB/s
            strict_str = f"**{b_strict.bound_ms:.4f} ms** (鸽巢 >=42 专家)"
            sp_va = _ceil2(r.timing_boundaries["va_replays_2to7_max_rank_p50_ms"] / b_strict.bound_ms)
            sp_mk = _ceil2(r.timing_boundaries["mk_device_graph_span_ms"] / b_strict.bound_ms)
            sp_str = f"**<= {sp_va:.2f}×** (vs VA) / **<= {sp_mk:.2f}×** (vs MK)"
            scen_str = f"{r.restricted_scenarios[1].bound_ms:.3f} ms (冻通信) / {b_scen.bound_ms:.3f} ms (纯DAG)"
            emp_str = f"{b_emp.bound_ms:.3f} ms (`1.63 TB/s` 参照)"
            loc = "必需字节不足以解释实测；图外 `3.15 ms` + 观测体纯 DAG 链 `7.70 ms`；SFA 四 VEC 已证伪"
        else:
            ref_str = (
                f"8,960 短窗: VA `{r.timing_boundaries['va_megamoe_ref_graph_ms']:.2f}` / P2 逐位 `{r.timing_boundaries['p2_exact_target_graph_ms']:.2f}` / **P4 opt-in `{r.timing_boundaries['p4_target_graph_ms']:.2f} ms`** "
                f"(ITL 单列: P4 `{r.timing_boundaries['p4_round_itl_2row_ms']:.2f}` / P2 `{r.timing_boundaries['p2_exact_round_itl_2row_ms']:.2f}` / VA `{r.timing_boundaries['va_megamoe_ref_itl_ms']:.2f}`)"
            )
            b_8k = next(b for b in r.strict_bounds if b.scope_id == "A0_w8_math_min_with_lmhead_8k")
            b_255k = next(b for b in r.strict_bounds if b.scope_id == "A0_w8_math_min_with_lmhead_255k")
            b_scen = next(s for s in r.restricted_scenarios if s.scope_id == "SCEN_w8_expected_489_with_lmhead_8k")
            b_emp = next(e for e in r.engineering_scenarios if e.scope_id == "ENG_w8_116_cold_hbm_312_with_lmhead_8k")
            strict_str = f"**{b_8k.bound_ms:.3f} ms** (8,960) / {b_255k.bound_ms:.3f} ms (255K, U 待补)"
            sp_p4 = _ceil2(r.timing_boundaries["p4_target_graph_ms"] / b_8k.bound_ms)
            sp_p2 = _ceil2(r.timing_boundaries["p2_exact_target_graph_ms"] / b_8k.bound_ms)
            sp_va = _ceil2(r.timing_boundaries["va_megamoe_ref_graph_ms"] / b_8k.bound_ms)
            sp_str = f"**<= {sp_p4:.2f}×** (8K vs P4) / **<= {sp_p2:.2f}×** (vs P2) / <= {sp_va:.2f}× (vs VA)"
            scen_str = f"{b_scen.bound_ms:.3f} ms (8K 489 期望) / 28.36 ms (一次贪心)"
            emp_str = f"{b_emp.bound_ms:.2f} ms (8K @ `3.12 TB/s`)"
            loc = "严格 8,960 同窗配对（255K U 留空）；P4 33.68 ms (measure) 与 30.75 ms (diag) 为不同运行臂汇总数"
        lines.append(f"| **{r.scenario_id}** | {ref_str} | {strict_str} | {sp_str} | {scen_str} | {emp_str} | {loc} |")
    lines.append("")

    for idx, r in enumerate(reports, 1):
        lines.append("---")
        lines.append("")
        lines.append(f"## {idx}. {r.title}")
        lines.append("")
        lines.append(f"- **模型与精度**：{r.model_summary}")
        lines.append(f"- **部署拓扑**：{r.topology}")
        lines.append("- **计时边界**：")
        for k, v in r.timing_boundaries.items():
            lines.append(f"  - `{k}`: {v}")
        lines.append("- **数据来源与批次隔离声明**：")
        for p in r.provenance_batches:
            lines.append(f"  - {p}")
        lines.append("")

        sub = 0

        # Tier 1: Strict bounds table
        sub += 1
        lines.append(f"### {idx}.{sub} Tier 1 · 严格物理下界 $L_{{\\mathcal{{A}}}}$（100% SI 峰值 · 不可逾越红线）")
        lines.append("")
        lines.append(
            "| 范围口径 $\\mathcal{A}$ | 必需 HBM (GB) | HBM 下界 (SI 4.0 TB/s) | Cube 峰值 (ms) | 通信纯带宽下界 (ms) | **严格下界 $L_{\\mathcal{A}}$ (ms)** | 相对同边界设备窗封顶 | `1024^4` 口径参考 (ms) |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for b in r.strict_bounds:
            sp_parts = []
            if b.speedup_ceiling_vs_va:
                sp_parts.append(f"<= {_ceil2(b.speedup_ceiling_vs_va):.2f}× (vs VA/D2)")
            if b.speedup_ceiling_vs_mk:
                sp_parts.append(f"<= {_ceil2(b.speedup_ceiling_vs_mk):.2f}× (vs MK/P4)")
            sp_cell = " / ".join(sp_parts) if sp_parts else "— (同窗实测 U 待补)"
            lines.append(
                f"| `{b.scope_id}` · {b.title} | {b.total_hbm_bytes / 1e9:.3f} | {b.hbm_floor_ms:.3f} | "
                f"{b.cube_floor_ms:.3f} | {b.comm_bw_floor_ms:.3f} (不设 RTT 硬界) | "
                f"**{b.bound_ms:.3f}** (`{b.dominant_term}`) | **{sp_cell}** | {b.binary_1024_hbm_ms:.3f} |"
            )
        lines.append("")

        # Tier 2: Restricted / routing / counterfactual scenarios
        if r.restricted_scenarios:
            sub += 1
            lines.append(f"### {idx}.{sub} Tier 2 · 受限实现 / 路由期望 / 反事实情景（**非无条件严格下界**）")
            lines.append("")
            lines.append("| 情景 | 必需 HBM (GB) | HBM (SI 4.0 TB/s) | 通信/依赖项 (ms) | **情景参考值 (ms)** | 成立条件与说明 |")
            lines.append("| --- | ---: | ---: | ---: | ---: | --- |")
            for s in r.restricted_scenarios:
                extra_term = s.dep_or_fixed_floor_ms if s.dep_or_fixed_floor_ms > 0 else (s.comm_latency_floor_ms or s.comm_bw_floor_ms)
                lines.append(
                    f"| `{s.scope_id}` · {s.title} | {s.total_hbm_bytes / 1e9:.3f} | {s.hbm_floor_ms:.3f} | "
                    f"{extra_term:.3f} | **{s.bound_ms:.3f}** (`{s.dominant_term}`) | {s.notes} |"
                )
            lines.append("")

        # Tier 3: Empirical hardware microbenchmark reference
        sub += 1
        lines.append(f"### {idx}.{sub} Tier 3 · 118 芯片实测微基准尺度参照（**非数学下界，亦非全网通用天花板**）")
        lines.append("")
        lines.append("| 微基准参照情景 | 实测带宽 (TB/s) | 必需字节 (GB) | **尺度参照 (ms)** | 说明 |")
        lines.append("| --- | ---: | ---: | ---: | --- |")
        for e in r.engineering_scenarios:
            lines.append(
                f"| `{e.scope_id}` · {e.title} | {e.hbm_bw_tbs_used:.3f} | {e.total_hbm_bytes / 1e9:.3f} | **{e.bound_ms:.3f}** | {e.notes} |"
            )
        lines.append("")

        # Observed Profile Breakdown (NO bogus subtraction!)
        if r.headroom_anatomy:
            sub += 1
            lines.append(f"### {idx}.{sub} 实测分段观测量与有效载荷吞吐对照（原始观测，不做单一带宽相减）")
            lines.append("")
            if r.headroom_caveat:
                lines.append(f"> {r.headroom_caveat}")
                lines.append("")
            lines.append(
                "| 分段 / 算子族 | 归属 | VA/D2 实测 (ms) | MK/P3 实测 (ms) | 必搬字节 (GB) | 4.0T 物理底 (ms) | 有效载荷吞吐 (TB/s) | 证据边界与诊断 |"
            )
            lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |")
            for h in r.headroom_anatomy:
                b_str = f"{h.mandatory_bytes / 1e9:.3f}" if h.mandatory_bytes is not None else "—"
                bw_str = f"{h.mk_effective_payload_tbs:.2f}" if h.mk_effective_payload_tbs is not None else "—"
                lines.append(
                    f"| {h.component} | `{h.domain}` | {_fmt_opt_ms(h.va_measured_ms)} | {_fmt_opt_ms(h.mk_measured_ms)} | "
                    f"{b_str} | {_fmt_opt_ms(h.peak_4t_floor_ms)} | {bw_str} | {h.lever_assessment} |"
                )
            lines.append("")

        # W8 Per-committed-token table
        if r.committed_token_table:
            sub += 1
            lines.append(f"### {idx}.{sub} 每提交 Token 成本（$\\sum_i T_i / \\sum_i A_i$，含 `lm_head` 对齐 `Wave P4 Full`）")
            lines.append("")
            lines.append(
                "| 接受长度 $A$ | Tier 1 严格下界 ($8.01/A$) | Tier 2 489 期望 ($11.41/A$) | Tier 3 W2 带宽参照 ($16.64/A$) | 116 D2 纯图 / A | **Wave P4 纯图 / A** | 旧 P3 ITL / A | P2 逐位一致 ITL / A | **Wave P4 Full ITL / A** |"
            )
            lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for row in r.committed_token_table:
                p4_g = f"**{row.measured_p4_graph_ms_per_tok:.2f} ms**" if row.measured_p4_graph_ms_per_tok else "—"
                p3_r = f"{row.measured_p3_round_itl_ms_per_tok:.2f} ms" if row.measured_p3_round_itl_ms_per_tok else "—"
                p2_r = f"{row.measured_p2_exact_round_itl_ms_per_tok:.2f} ms" if row.measured_p2_exact_round_itl_ms_per_tok else "—"
                p4_r = f"**{row.measured_p4_round_itl_ms_per_tok:.2f} ms**" if row.measured_p4_round_itl_ms_per_tok else "—"
                lines.append(
                    f"| **{row.accepted_tokens}** | {row.strict_min_with_lmhead_ms_per_tok:.2f} ms | "
                    f"{row.expected_489_with_lmhead_ms_per_tok:.2f} ms | {row.empirical_274_with_lmhead_ms_per_tok:.2f} ms | "
                    f"{row.measured_d2_graph_ms_per_tok:.2f} ms | {p4_g} | "
                    f"{p3_r} | {p2_r} | {p4_r} |"
                )
            lines.append("")

        # Unexplained / micro-probe gaps
        if r.unexplained_gap_notes:
            sub += 1
            lines.append(f"### {idx}.{sub} 当前未归因黑箱与证据边界（绝不强行编造占比）")
            lines.append("")
            for note in r.unexplained_gap_notes:
                lines.append(f"- {note}")
            lines.append("")

        # Itemized byte ledger
        sub += 1
        lines.append(f"### {idx}.{sub} 逐项物理字节账本（可逐行复核）")
        lines.append("")
        lines.append("| 类别 | 项目 | 节点/调用数 | 精确字节数 (B) | 十进制 GB | 二进制 GiB | 峰值下界 (ms) | 格式与规则 |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |")
        for item in r.ledger_entries:
            ms_si = r.hardware.hbm_ms_si(item.total_bytes) if item.category != "comm" else r.hardware.comm_bw_ms_si(item.total_bytes)
            lines.append(
                f"| `{item.category}` | {item.name} | {item.op_count} | {item.total_bytes:,} | "
                f"{item.total_bytes / 1e9:.4f} | {item.total_bytes / GIB:.4f} | {ms_si:.3f} | {item.dtype_rule} |"
            )
        lines.append("")

        cube_parts = [
            f"`{dt.upper()}`: {r.cube_flops_by_dtype[dt] / 1e12:.3f} TFLOP ({r.cube_ms_by_dtype.get(dt, 0.0):.4f} ms)"
            for dt in ("fp4", "fp8", "bf16", "fp32")
            if r.cube_flops_by_dtype.get(dt, 0.0) > 0
        ]
        lines.append(
            f"**Cube 按精度汇总（100% 峰值）**：{' · '.join(cube_parts)} → 合计 **`{sum(r.cube_ms_by_dtype.values()):.4f} ms`**。"
        )
        lines.append("")
        lines.append(f"> [!NOTE]\n> **如实结论**：{r.honest_assessment}")
        lines.append("")

    if include_brackets:
        from mk_sim.kernel_brackets import (
            build_all_kernel_brackets,
            build_dspark7_eight_card_progression,
            format_brackets_markdown,
            parse_wave7_applied_trace,
        )

        brackets = build_all_kernel_brackets()
        dspark7_stages, p4_stages = build_dspark7_eight_card_progression()
        w7_trace = parse_wave7_applied_trace()
        lines.append(format_brackets_markdown(brackets, dspark7_stages, p4_stages, w7_trace))

    return "\n".join(lines)


def run_all_physical_audits(hw: SheetHardwarePeaks | None = None) -> list[PhysicalAuditReport]:
    hw = hw or SheetHardwarePeaks()
    return [
        audit_10t_e56_bs4(hw),
        audit_45l_bs1(hw),
        audit_10t_e56_w8(hw),
    ]
