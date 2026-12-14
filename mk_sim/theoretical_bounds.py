"""Track 1 v5.1.1: Independent Theoretical Performance Ceiling Engine (Pure Proof Layer).

Core principle:
  Fix an input contract `x` (shapes, dtypes, routing/KV indices, initial residence,
  and timing endpoint) and three strictly nested legal implementation classes:

      A_semantic  ⊃  A_partition  ⊃  A_ABI
      =>  L_semantic(x)  <=  L_partition(x, T)  <=  L_ABI(x, T)  <=  T*_A(x)  <=  U_A(x)

Hard scientific invariants enforced by this module (v5.1.1 closing all Astra Must-Fix blockers):
  1. ZERO empirical constants enter any lower bound L:
     Only hardware SI sheet capacities + mandatory mathematical work/bytes + proven
     partition/ABI structural constraints are allowed.
  2. Strict contract-checked observation pairing:
     Every `ObservedHardwareRecord` carries its OWN `workload_id`, `endpoint_id`,
     `role` ("same_class_U" | "external_ref" | "sub_work_chain_ref" | "abi_unmatched"),
     and explicit per-tier `valid_for_tiers` membership. `_audit_observations()` NEVER
     fabricates observation contracts from the bound side; mismatched contracts refuse
     to emit a same-contract speedup ratio.
  3. Sound input validation & zero unsound L2-eviction shortcuts:
     - SFA rejects non-divisible `heads_per_tile`, `n_kv_heads != 1`, and impossible
       `unique_physical_rows_lb > unique_physical_rows_ub`.
     - Split-K NEVER auto-charges `2*S` to HBM merely because `S > C_L2` (streaming /
       chunked reduction exists); only charges HBM when `abi_partials_bypass_l2_to_hbm=True`.
  4. Exact unrounded arithmetic + upward-rounded `<=` ceiling formatting (`ceil_2dp`):
     Full-graph bounds compute ratios directly from exact unrounded bytes / 4.0e12 B/s
     (e.g. 45L `0.578523648 ms` -> VA `<= 30.27x`, MK `<= 18.03x`), NEVER tightening
     a ceiling via display rounding!
  5. Zero clamping of falsification counterexamples:
     If any valid same-contract hardware observation U < L, `bound_violation=True`
     is flagged and the negative residual (U - L) is exposed without clamping.
"""

from __future__ import annotations

import json
import math
import re
import tarfile
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from statistics import median
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
DS7_ROOT = REPO_ROOT / ".glm53-integration/mk-dspark-118"
TB_SI = 1e12
GB_SI = 1e9
L2_CAPACITY_950DT_BYTES = 128 * 1024 * 1024  # 134,217,728 B = 128 MiB


def ceil_2dp(value: float | Fraction) -> float:
    """Upward-round a `<=` speedup ceiling to 2 decimal places so rounding NEVER tightens a bound."""
    return float(Fraction(math.ceil(Fraction(str(value)) * 100), 100))


@dataclass(frozen=True)
class SiliconCapacitySpec:
    """Pure datasheet SI capacities for Ascend 950DT (A5-POD-DT-8P). Zero empirical fits."""

    chip_name: str = "Ascend 950DT (A5-POD-DT-8P)"
    num_aic: int = 32
    num_aiv: int = 64
    num_mix_pairs: int = 32  # 1 AIC + 2 AIV paired
    hbm_bw_si_tbs: float = 4.0  # 4.0e12 B/s SI
    cube_fp4_tflops: float = 1949.696  # 1949.696e12 FLOP/s SI
    cube_fp8_tflops: float = 974.848
    cube_bf16_tflops: float = 487.424
    cube_fp32_tflops: float = 243.712
    hccs_unidir_gbs: float = 350.0  # 350e9 B/s SI
    l2_capacity_bytes: int = L2_CAPACITY_950DT_BYTES

    def hbm_us(self, mandatory_bytes: float) -> float:
        return (mandatory_bytes / (self.hbm_bw_si_tbs * TB_SI)) * 1e6

    def hbm_ms(self, mandatory_bytes: float) -> float:
        return (mandatory_bytes / (self.hbm_bw_si_tbs * TB_SI)) * 1e3

    def cube_us(self, mandatory_flops: float, dtype: str, active_aic: int | None = None) -> float:
        peaks = {
            "fp4": self.cube_fp4_tflops,
            "fp8": self.cube_fp8_tflops,
            "bf16": self.cube_bf16_tflops,
            "fp32": self.cube_fp32_tflops,
        }
        if dtype not in peaks:
            raise ValueError(f"Unsupported Cube dtype: {dtype}")
        cores = self.num_aic if active_aic is None else active_aic
        if cores <= 0 or cores > self.num_aic:
            raise ValueError(f"active_aic must be in [1, {self.num_aic}], got {cores}")
        eff_tflops = peaks[dtype] * (cores / self.num_aic)
        return (mandatory_flops / (eff_tflops * TB_SI)) * 1e6


@dataclass(frozen=True)
class TimedMetric:
    """Strictly typed metric carrying workload, endpoint, exact value, statistic, evidence class, and provenance."""

    metric_id: str
    label: str
    workload_id: str
    endpoint_id: str
    value: float  # UNROUNDED exact float for all downstream arithmetic!
    unit: str  # "ms" | "us"
    stat_type: str
    evidence_type: str  # "proven_bound" | "measured_hardware" | "scenario_not_bound" | "heuristic_schedule"
    provenance: str
    contract_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ObservedHardwareRecord:
    """Self-describing hardware measurement carrying its OWN contract (never inherited blindly from a bound)."""

    label: str
    measured_us: float
    workload_id: str
    endpoint_id: str
    role: str  # "same_class_U" | "external_ref" | "sub_work_chain_ref" | "abi_unmatched_observation"
    valid_for_tiers: tuple[str, ...]  # e.g. ("A_semantic", "A_partition", "A_ABI") or ("A_semantic", "A_partition")
    contract_note: str
    provenance: str
    routing_tuple: tuple[int, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compare_same_endpoint(
    upper: TimedMetric,
    lower: TimedMetric,
    *,
    allow_endpoint_inclusion: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """Compare two metrics strictly on the SAME workload, unit, and endpoint (or explicit proven inclusion).

    Raises ValueError on any workload/unit mismatch or disallowed endpoint mismatch.
    Computes ratios from UNROUNDED exact floats and provides upward-rounded `ratio_ceil_2dp` for `<=` display.
    Never clamps if `lower.value > upper.value`; exposes `bound_violation=True`.
    """
    if upper.workload_id != lower.workload_id:
        raise ValueError(
            f"Cross-workload comparison forbidden: {upper.metric_id} ({upper.workload_id}) "
            f"vs {lower.metric_id} ({lower.workload_id})"
        )
    if upper.unit != lower.unit:
        raise ValueError(
            f"Unit mismatch forbidden: {upper.metric_id} ({upper.unit}) vs {lower.metric_id} ({lower.unit})"
        )
    same_ep = upper.endpoint_id == lower.endpoint_id
    included_ep = (
        allow_endpoint_inclusion is not None
        and (lower.endpoint_id, upper.endpoint_id) == allow_endpoint_inclusion
    )
    if not (same_ep or included_ep):
        raise ValueError(
            f"Cross-endpoint arithmetic forbidden: {upper.metric_id} ({upper.endpoint_id}) "
            f"vs {lower.metric_id} ({lower.endpoint_id})"
        )
    upper_exact, lower_exact = Fraction(str(upper.value)), Fraction(str(lower.value))
    residual = upper_exact - lower_exact
    ratio = upper_exact / lower_exact if lower_exact > 0 else None
    violation = residual < 0
    return {
        "upper_id": upper.metric_id,
        "lower_id": lower.metric_id,
        "workload_id": upper.workload_id,
        "upper_endpoint_id": upper.endpoint_id,
        "lower_endpoint_id": lower.endpoint_id,
        "endpoint_relation": "exact_same_endpoint" if same_ep else f"proven_inclusion({lower.endpoint_id} ⊆ {upper.endpoint_id})",
        "unit": upper.unit,
        "upper_value_exact": upper.value,
        "lower_value_exact": lower.value,
        "signed_residual_exact": float(residual),
        "ratio_exact": float(ratio) if ratio is not None else None,
        "ratio_ceil_2dp": ceil_2dp(ratio) if ratio is not None else None,
        "bound_violation": violation,
    }


@dataclass(frozen=True)
class NestedTierBound:
    """One tier inside A_semantic ⊃ A_partition ⊃ A_ABI."""

    tier: str  # "A_semantic" | "A_partition" | "A_ABI"
    lower_bound_us: float  # exact unrounded us
    dominant_constraint: str
    hbm_mandatory_bytes: int
    gm_logical_request_bytes: int
    cube_mandatory_flops: float
    active_cores_cap: int
    waves_homogeneous: int
    assumptions: str
    unproved_not_in_bound: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OperatorNestedBoundReport:
    """Complete 3-tier nested lower-bound proof + contract-verified observation audit (NO clamping)."""

    op_id: str
    family: str
    workload_id: str
    endpoint_id: str
    partition_desc: str
    semantic: NestedTierBound
    partition: NestedTierBound
    abi: NestedTierBound
    ledgers: dict[str, Any] = field(default_factory=dict)
    measured_observations: list[dict[str, Any]] = field(default_factory=list)
    monotonicity_ok: bool = True
    any_bound_violation: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "op_id": self.op_id,
            "family": self.family,
            "workload_id": self.workload_id,
            "endpoint_id": self.endpoint_id,
            "partition_desc": self.partition_desc,
            "semantic": self.semantic.to_dict(),
            "partition": self.partition.to_dict(),
            "abi": self.abi.to_dict(),
            "ledgers": self.ledgers,
            "measured_observations": self.measured_observations,
            "monotonicity_ok": self.monotonicity_ok,
            "any_bound_violation": self.any_bound_violation,
        }


def _audit_observations(
    op_id: str,
    bound_workload_id: str,
    bound_endpoint_id: str,
    bound_routing: tuple[int, ...] | None,
    tiers: tuple[NestedTierBound, NestedTierBound, NestedTierBound],
    observations: list[ObservedHardwareRecord] | None,
) -> tuple[list[dict[str, Any]], bool]:
    """Audit self-describing hardware observations against all 3 tiers WITHOUT fabricating contracts or clamping."""
    results: list[dict[str, Any]] = []
    any_viol = False
    for obs in (observations or []):
        routing_mismatch = (
            bound_routing is not None
            and obs.routing_tuple is not None
            and tuple(sorted(bound_routing)) != tuple(sorted(obs.routing_tuple))
        )
        obs_metric = TimedMetric(
            metric_id=f"{op_id}::{obs.label}",
            label=obs.label,
            workload_id=obs.workload_id,
            endpoint_id=obs.endpoint_id,
            value=obs.measured_us,
            unit="us",
            stat_type="p50",
            evidence_type="measured_hardware",
            provenance=obs.provenance,
            contract_note=obs.contract_note,
        )
        tier_checks: dict[str, Any] = {}
        for tb in tiers:
            if routing_mismatch:
                tier_checks[tb.tier] = {
                    "status": "REFUSED_ROUTING_MISMATCH",
                    "L_us": tb.lower_bound_us,
                    "ratio_ceil_2dp": None,
                    "bound_violation": False,
                    "reason": f"Bound routing {bound_routing} != observed routing {obs.routing_tuple}",
                }
                continue
            if tb.tier not in obs.valid_for_tiers:
                tier_checks[tb.tier] = {
                    "status": "NOT_IN_THIS_TIER_CLASS",
                    "L_us": tb.lower_bound_us,
                    "ratio_ceil_2dp": None,
                    "bound_violation": False,
                    "reason": f"Observed arm '{obs.label}' ({obs.role}) does not satisfy {tb.tier} assumptions",
                }
                continue
            lb_metric = TimedMetric(
                metric_id=f"{op_id}::{tb.tier}",
                label=tb.tier,
                workload_id=bound_workload_id,
                endpoint_id=bound_endpoint_id,
                value=tb.lower_bound_us,
                unit="us",
                stat_type="lower_bound",
                evidence_type="proven_bound",
                provenance="theoretical_bounds.py",
            )
            try:
                chk = compare_same_endpoint(obs_metric, lb_metric)
            except ValueError as exc:
                tier_checks[tb.tier] = {
                    "status": "REFUSED_CONTRACT_MISMATCH",
                    "L_us": tb.lower_bound_us,
                    "ratio_ceil_2dp": None,
                    "bound_violation": False,
                    "reason": str(exc),
                }
                continue
            if chk["bound_violation"]:
                any_viol = True
            tier_checks[tb.tier] = {
                "status": "BOUND_VIOLATION" if chk["bound_violation"] else "VALID_SAME_CONTRACT",
                "L_us": tb.lower_bound_us,
                "residual_U_minus_L_us": chk["signed_residual_exact"],
                "ratio_exact": chk["ratio_exact"],
                "ratio_ceil_2dp": chk["ratio_ceil_2dp"],
                "bound_violation": chk["bound_violation"],
            }
        results.append(
            {
                "label": obs.label,
                "role": obs.role,
                "measured_us": obs.measured_us,
                "workload_id": obs.workload_id,
                "endpoint_id": obs.endpoint_id,
                "valid_for_tiers": list(obs.valid_for_tiers),
                "contract_note": obs.contract_note,
                "provenance": obs.provenance,
                "checks": tier_checks,
            }
        )
    return results, any_viol


def bound_moe_w13_w2(
    *,
    op_id: str,
    op_kind: str,  # "W13" | "W2"
    expert_rows: tuple[int, ...],
    t_tiles: int = 32,
    chunk_cap: int = 64,
    k_dim: int | None = None,
    n_dim: int | None = None,
    cold_hbm_weights: bool = True,
    abi_forbid_cross_chunk_l2_reuse: bool = False,
    workload_id: str = "glm53_10t_e56_w8_moe_layer",
    endpoint_id: str = "single_op_cold_8bank_p50",
    measured_observations: list[ObservedHardwareRecord] | None = None,
    hw: SiliconCapacitySpec | None = None,
) -> OperatorNestedBoundReport:
    """Prove 3-tier nested lower bounds L_tile(x, T, A) for MoE Grouped W13 / W2 (MXFP4 + 1/32 scale)."""
    hw = hw or SiliconCapacitySpec()
    if op_kind not in ("W13", "W2"):
        raise ValueError(f"op_kind must be 'W13' or 'W2', got {op_kind}")
    K = k_dim if k_dim is not None else (6144 if op_kind == "W13" else 4096)
    N = n_dim if n_dim is not None else (8192 if op_kind == "W13" else 6144)
    n_out = (N // 2) if op_kind == "W13" else N
    if t_tiles <= 0 or chunk_cap <= 0:
        raise ValueError("t_tiles and chunk_cap must be positive")
    if any(r < 0 for r in expert_rows):
        raise ValueError("expert_rows entries must be non-negative")

    active_rows = [r for r in expert_rows if r > 0]
    n_active_e = len(active_rows)
    m_total = sum(active_rows)
    per_expert_w_bytes = (K * N // 2) + (K * N // 32)
    w_bytes_min = (n_active_e * per_expert_w_bytes) if cold_hbm_weights else 0

    act_in_bytes = int(math.ceil(m_total * K * (17.0 / 32.0)))
    act_out_bytes = (
        int(math.ceil(m_total * n_out * (17.0 / 32.0)))
        if op_kind == "W13"
        else int(m_total * n_out * 2)
    )
    hbm_sem_bytes = w_bytes_min + act_in_bytes + act_out_bytes
    cube_flops = float(2 * m_total * K * N)

    sem_hbm_us = hw.hbm_us(hbm_sem_bytes)
    sem_cube_us = hw.cube_us(cube_flops, "fp4", active_aic=hw.num_aic)
    l_sem = max(sem_hbm_us, sem_cube_us)
    dom_sem = "HBM_4TB_SI" if sem_hbm_us >= sem_cube_us else "Cube_FP4_32AIC"

    chunks_per_e = [math.ceil(r / chunk_cap) for r in active_rows]
    total_chunks = sum(chunks_per_e)
    gm_weight_req_bytes = total_chunks * per_expert_w_bytes
    gm_req_total_bytes = gm_weight_req_bytes + act_in_bytes + act_out_bytes
    active_cores = min(t_tiles, hw.num_aic)
    waves = math.ceil(t_tiles / hw.num_aic)
    part_cube_us = hw.cube_us(cube_flops, "fp4", active_aic=active_cores)
    l_part = max(l_sem, part_cube_us)
    dom_part = dom_sem if l_sem >= part_cube_us else f"Cube_FP4_cap_{active_cores}AIC"

    ws_exceeds_l2 = w_bytes_min > hw.l2_capacity_bytes
    if abi_forbid_cross_chunk_l2_reuse and cold_hbm_weights:
        hbm_abi_bytes = gm_req_total_bytes
        abi_hbm_us = hw.hbm_us(hbm_abi_bytes)
    else:
        hbm_abi_bytes = hbm_sem_bytes
        abi_hbm_us = sem_hbm_us
    l_abi = max(l_part, abi_hbm_us)
    dom_abi = dom_part if l_part >= abi_hbm_us else "HBM_ABI_forbid_cross_chunk_reuse"

    t_sem = NestedTierBound(
        tier="A_semantic",
        lower_bound_us=l_sem,
        dominant_constraint=dom_sem,
        hbm_mandatory_bytes=hbm_sem_bytes,
        gm_logical_request_bytes=hbm_sem_bytes,
        cube_mandatory_flops=cube_flops,
        active_cores_cap=hw.num_aic,
        waves_homogeneous=1,
        assumptions=f"Single-op cold HBM weights={cold_hbm_weights} + HBM activation I/O, E={n_active_e}, M={m_total}, routing={list(expert_rows)}",
        unproved_not_in_bound="Zero empirical layout/empty/sync assumptions; cross-op fusion omitting activation GM I/O requires a separate semantic ledger",
    )
    t_part = NestedTierBound(
        tier="A_partition",
        lower_bound_us=l_part,
        dominant_constraint=dom_part,
        hbm_mandatory_bytes=hbm_sem_bytes,
        gm_logical_request_bytes=gm_req_total_bytes,
        cube_mandatory_flops=cube_flops,
        active_cores_cap=active_cores,
        waves_homogeneous=waves,
        assumptions=f"t_tiles={t_tiles} (active_aic<={active_cores}), chunk_cap={chunk_cap} -> {total_chunks} chunks (GM req {gm_weight_req_bytes/max(1,w_bytes_min):.3f}x); intra-launch L2 reuse still allowed",
        unproved_not_in_bound="Does not assume ND stride penalty or empirical empty floor",
    )
    t_abi = NestedTierBound(
        tier="A_ABI",
        lower_bound_us=l_abi,
        dominant_constraint=dom_abi,
        hbm_mandatory_bytes=hbm_abi_bytes,
        gm_logical_request_bytes=gm_req_total_bytes,
        cube_mandatory_flops=cube_flops,
        active_cores_cap=active_cores,
        waves_homogeneous=waves,
        assumptions=f"abi_forbid_cross_chunk_l2_reuse={abi_forbid_cross_chunk_l2_reuse} (ws={w_bytes_min/1048576:.3f} MiB vs L2=128.000 MiB)",
        unproved_not_in_bound="Measured 0-row empty floor (~31.67 / 29.29 us) & ND stride efficiency are strictly excluded from L_ABI",
    )

    mono_ok = (t_sem.lower_bound_us <= t_part.lower_bound_us <= t_abi.lower_bound_us)
    obs_res, any_viol = _audit_observations(
        op_id, workload_id, endpoint_id, tuple(expert_rows), (t_sem, t_part, t_abi), measured_observations
    )
    return OperatorNestedBoundReport(
        op_id=op_id,
        family=f"MoE_{op_kind}",
        workload_id=workload_id,
        endpoint_id=endpoint_id,
        partition_desc=f"{op_kind} K={K}, N={N}, E={n_active_e}, M={m_total}, T={t_tiles}, chunk_cap={chunk_cap}, routing={list(expert_rows)}",
        semantic=t_sem,
        partition=t_part,
        abi=t_abi,
        ledgers={
            "expert_rows": list(expert_rows),
            "active_experts": n_active_e,
            "total_rows": m_total,
            "per_expert_weight_bytes": per_expert_w_bytes,
            "mandatory_weight_bytes_1x": w_bytes_min,
            "mandatory_weight_mib_1x": round(w_bytes_min / 1048576.0, 6),
            "gm_weight_request_bytes": gm_weight_req_bytes,
            "chunk_rescan_ratio": round(gm_weight_req_bytes / max(1, w_bytes_min), 6) if w_bytes_min else 1.0,
            "total_chunks": total_chunks,
            "working_set_exceeds_l2": ws_exceeds_l2,
        },
        measured_observations=obs_res,
        monotonicity_ok=mono_ok,
        any_bound_violation=any_viol,
    )


def bound_sfa_mla(
    *,
    op_id: str,
    m_rows: int = 8,
    heads_total: int = 64,
    heads_per_tile: int = 64,
    n_kv_heads: int = 1,
    latent_dim: int = 512,
    row_bytes: int = 528,
    kv_table_pages: int = 2040,
    kv_page_size: int = 128,
    selected_kv_rows_per_query: int = 2048,
    unique_physical_rows_lb: int | None = None,
    cold_hbm_kv: bool = True,
    abi_no_cross_tile_kv_sharing: bool = False,
    workload_id: str = "glm53_10t_e56_w8_sfa_layer",
    endpoint_id: str = "single_op_sfa_isolated_p50",
    measured_observations: list[ObservedHardwareRecord] | None = None,
    hw: SiliconCapacitySpec | None = None,
) -> OperatorNestedBoundReport:
    """Prove 3-tier nested lower bounds L_tile(x, T, A) for GQA/MLA Sparse Flash Attention (N_kv=1).

    v5.1.1 soundness fixes:
      - Rejects `n_kv_heads != 1` explicitly (proof scope is MQA/MLA N_kv=1).
      - Rejects impossible `unique_physical_rows_lb > unique_physical_rows_ub` instead of silently clamping!
      - Distinguishes full KV table capacity (24p = 1.546875 MiB, 2040p = 131.484375 MiB) from
        actually accessed rows across 8 queries (<= 8.651 MB <= 128 MiB L2!): large table > L2
        does NOT prove head tiles cannot reuse accessed rows via L2, so `abi_no_cross_tile_kv_sharing=True`
        is ONLY a conditional strong-ABI hypothesis (not automatically satisfied by real Wave 8A runs).
    """
    hw = hw or SiliconCapacitySpec()
    if n_kv_heads != 1:
        raise ValueError(f"bound_sfa_mla currently proves N_kv=1 (MLA/MQA) only; got n_kv_heads={n_kv_heads}")
    if heads_per_tile <= 0 or heads_total % heads_per_tile != 0:
        raise ValueError(
            f"heads_per_tile ({heads_per_tile}) must evenly divide heads_total ({heads_total})"
        )
    if m_rows <= 0 or kv_table_pages <= 0 or kv_page_size <= 0 or selected_kv_rows_per_query <= 0:
        raise ValueError("m_rows, kv_table_pages, kv_page_size, selected_kv_rows_per_query must be > 0")

    t_h = heads_total // heads_per_tile
    n_mix_tiles = m_rows * t_h
    kv_table_cap_rows = kv_table_pages * kv_page_size
    kv_table_cap_bytes = kv_table_cap_rows * row_bytes
    kv_table_fits_l2 = kv_table_cap_bytes <= hw.l2_capacity_bytes

    eff_selected = min(selected_kv_rows_per_query, kv_table_cap_rows)
    uniq_rows_ub = min(kv_table_cap_rows, m_rows * eff_selected)
    if unique_physical_rows_lb is not None:
        if unique_physical_rows_lb <= 0 or unique_physical_rows_lb > uniq_rows_ub:
            raise ValueError(
                f"Impossible unique_physical_rows_lb={unique_physical_rows_lb}: must be in [1, unique_physical_rows_ub={uniq_rows_ub}]"
            )
        uniq_rows_lb = unique_physical_rows_lb
    else:
        uniq_rows_lb = eff_selected

    accessed_ub_bytes = uniq_rows_ub * row_bytes
    accessed_ub_fits_l2 = accessed_ub_bytes <= hw.l2_capacity_bytes

    q_bytes = m_rows * heads_total * latent_dim * 2
    o_bytes = m_rows * heads_total * latent_dim * 2
    kv_1x_bytes = (uniq_rows_lb * row_bytes) if cold_hbm_kv else 0
    hbm_sem_bytes = kv_1x_bytes + q_bytes + o_bytes

    # Mandatory BF16 direct QK + PV Cube FLOPs
    total_cube_flops = float(2 * m_rows * heads_total * eff_selected * (2 * latent_dim))

    sem_hbm_us = hw.hbm_us(hbm_sem_bytes)
    sem_cube_us = hw.cube_us(total_cube_flops, "bf16", active_aic=hw.num_aic)
    l_sem = max(sem_hbm_us, sem_cube_us)
    dom_sem = "Cube_BF16_32AIC" if sem_cube_us >= sem_hbm_us else "HBM_4TB_SI"

    active_mix = min(n_mix_tiles, hw.num_mix_pairs)
    waves = math.ceil(n_mix_tiles / hw.num_mix_pairs)
    per_tile_flops = float(2 * heads_per_tile * eff_selected * (2 * latent_dim))
    d_min_tile_cube_us = hw.cube_us(per_tile_flops, "bf16", active_aic=1)
    part_cube_wave_us = waves * d_min_tile_cube_us
    gm_kv_req_bytes = n_mix_tiles * eff_selected * row_bytes
    gm_req_total_bytes = gm_kv_req_bytes + q_bytes + o_bytes

    l_part = max(l_sem, part_cube_wave_us)
    dom_part = (
        f"Cube_BF16_wave_bound({waves}w*{active_mix}AIC)"
        if part_cube_wave_us > l_sem
        else dom_sem
    )

    # Conditional strong-ABI: ONLY charges full unshared GM KV requests to HBM when the ABI
    # explicitly forbids cross-tile L2/on-chip KV sharing (explicit forced-HBM hypothesis!).
    if abi_no_cross_tile_kv_sharing and cold_hbm_kv:
        hbm_abi_bytes = gm_req_total_bytes
        abi_hbm_us = hw.hbm_us(hbm_abi_bytes)
    else:
        hbm_abi_bytes = hbm_sem_bytes
        abi_hbm_us = sem_hbm_us
    l_abi = max(l_part, abi_hbm_us)
    dom_abi = "HBM_ABI_forced_no_cross_tile_kv_sharing" if abi_hbm_us > l_part else dom_part

    t_sem = NestedTierBound(
        tier="A_semantic",
        lower_bound_us=l_sem,
        dominant_constraint=dom_sem,
        hbm_mandatory_bytes=hbm_sem_bytes,
        gm_logical_request_bytes=hbm_sem_bytes,
        cube_mandatory_flops=total_cube_flops,
        active_cores_cap=hw.num_aic,
        waves_homogeneous=1,
        assumptions=(
            f"M={m_rows}, H={heads_total}, N_kv=1, BF16 direct QK+PV, selected={eff_selected}/query, "
            f"unique_lb={uniq_rows_lb}, table={kv_table_pages}*{kv_page_size}={kv_table_cap_rows} rows ({kv_table_cap_bytes/1048576:.6f} MiB)"
        ),
        unproved_not_in_bound="Zero empirical MLA UB/softmax skeleton or scatter-latency constants",
    )
    t_part = NestedTierBound(
        tier="A_partition",
        lower_bound_us=l_part,
        dominant_constraint=dom_part,
        hbm_mandatory_bytes=hbm_sem_bytes,
        gm_logical_request_bytes=gm_req_total_bytes,
        cube_mandatory_flops=total_cube_flops,
        active_cores_cap=active_mix,
        waves_homogeneous=waves,
        assumptions=(
            f"heads_per_tile={heads_per_tile} (T_H={t_h}) -> {n_mix_tiles} homogeneous MIX tiles "
            f"({waves} wave(s), active<={active_mix}/32 AIC, d_min_cube={d_min_tile_cube_us:.4f} us/tile); "
            f"GM KV req={gm_kv_req_bytes/1e6:.3f} MB ({t_h}x vs H64); L2 sharing of accessed <={accessed_ub_bytes/1e6:.3f} MB still permitted"
        ),
        unproved_not_in_bound="Per-wave UB/softmax skeleton & page-table miss latency excluded from L_partition",
    )
    t_abi = NestedTierBound(
        tier="A_ABI",
        lower_bound_us=l_abi,
        dominant_constraint=dom_abi,
        hbm_mandatory_bytes=hbm_abi_bytes,
        gm_logical_request_bytes=gm_req_total_bytes,
        cube_mandatory_flops=total_cube_flops,
        active_cores_cap=active_mix,
        waves_homogeneous=waves,
        assumptions=(
            f"abi_no_cross_tile_kv_sharing={abi_no_cross_tile_kv_sharing}; table={kv_table_cap_bytes/1048576:.6f} MiB "
            f"(fits_L2={kv_table_fits_l2}), max_accessed_rows_8q={accessed_ub_bytes/1e6:.3f} MB (fits_L2={accessed_ub_fits_l2})"
        ),
        unproved_not_in_bound=(
            "Table > 128 MiB does NOT by itself prove head tiles miss L2 on the <=8.65 MB accessed subset; "
            "abi_no_cross_tile_kv_sharing=True is a conditional forced-HBM hypothesis unless hardware PMU proves uncached HBM reads"
        ),
    )

    mono_ok = (t_sem.lower_bound_us <= t_part.lower_bound_us <= t_abi.lower_bound_us)
    obs_res, any_viol = _audit_observations(
        op_id, workload_id, endpoint_id, None, (t_sem, t_part, t_abi), measured_observations
    )
    return OperatorNestedBoundReport(
        op_id=op_id,
        family="SFA_GQA_MLA",
        workload_id=workload_id,
        endpoint_id=endpoint_id,
        partition_desc=f"SFA M={m_rows}, H={heads_total}, H_tile={heads_per_tile} (T_H={t_h}, {n_mix_tiles} MIX, {waves}w), pages={kv_table_pages}*{kv_page_size}, sel={eff_selected}",
        semantic=t_sem,
        partition=t_part,
        abi=t_abi,
        ledgers={
            "kv_table_pages": kv_table_pages,
            "kv_page_size": kv_page_size,
            "kv_table_capacity_rows": kv_table_cap_rows,
            "kv_table_capacity_mib": round(kv_table_cap_bytes / 1048576.0, 6),
            "kv_table_fits_l2": kv_table_fits_l2,
            "selected_kv_rows_per_query": eff_selected,
            "unique_physical_rows_lb": uniq_rows_lb,
            "unique_physical_rows_ub": uniq_rows_ub,
            "max_accessed_kv_bytes_all_rows": accessed_ub_bytes,
            "max_accessed_kv_fits_l2": accessed_ub_fits_l2,
            "gm_kv_request_bytes": gm_kv_req_bytes,
            "hbm_mandatory_kv_bytes_semantic": kv_1x_bytes,
            "gqa_gm_amplification_x": t_h,
            "d_min_tile_cube_bf16_us": round(d_min_tile_cube_us, 6),
            "waves_32mix": waves,
        },
        measured_observations=obs_res,
        monotonicity_ok=mono_ok,
        any_bound_violation=any_viol,
    )


def bound_splitk_gemm(
    *,
    op_id: str,
    m_rows: int = 8,
    k_dim: int = 6144,
    n_dim: int = 56,
    dtype: str = "bf16",
    dtype_bytes: float = 2.0,
    t_n: int = 1,
    t_k: int = 32,
    cold_hbm_weights: bool = True,
    include_gemm_io_bytes: bool = True,
    abi_partial_gm_fp32_serial_reduce: bool = True,
    abi_partials_bypass_l2_to_hbm: bool = False,
    workload_id: str = "glm53_10t_e56_w8_router_layer",
    endpoint_id: str = "single_op_gemm_only",
    measured_observations: list[ObservedHardwareRecord] | None = None,
    hw: SiliconCapacitySpec | None = None,
) -> OperatorNestedBoundReport:
    """Prove 3-tier nested lower bounds L_tile(x, T, A) for N-split or Split-K GEMM.

    v5.1.1 soundness fixes:
      - NEVER auto-charges `2*S` partial bytes to HBM merely because `S > C_L2` (streaming/chunked
        consumption avoids full 2S round-trip); ONLY adds partial HBM bytes when `abi_partials_bypass_l2_to_hbm=True`.
      - Explicitly supports `include_gemm_io_bytes=False` to produce a valid sub-work loose floor
        (cold weight read `688,128 B = 0.172032 us`) when comparing against a fused `Router+TopK+Routes` chain
        where intermediate FP32 logits writeback is NOT mandatory!
    """
    hw = hw or SiliconCapacitySpec()
    if t_n <= 0 or t_k <= 0:
        raise ValueError("t_n and t_k must be positive")
    t_prod = t_n * t_k
    w_bytes = int(round(k_dim * n_dim * dtype_bytes)) if cold_hbm_weights else 0
    in_bytes = int(round(m_rows * k_dim * dtype_bytes)) if include_gemm_io_bytes else 0
    out_bytes = int(round(m_rows * n_dim * 4)) if include_gemm_io_bytes else 0
    hbm_sem_bytes = w_bytes + in_bytes + out_bytes
    cube_flops = float(2 * m_rows * k_dim * n_dim)

    sem_hbm_us = hw.hbm_us(hbm_sem_bytes)
    sem_cube_us = hw.cube_us(cube_flops, dtype, active_aic=hw.num_aic)
    l_sem = max(sem_hbm_us, sem_cube_us)
    dom_sem = "HBM_4TB_SI" if sem_hbm_us >= sem_cube_us else f"Cube_{dtype.upper()}_32AIC"

    active_cores = min(t_prod, hw.num_aic)
    waves = math.ceil(t_prod / hw.num_aic)
    part_cube_us = hw.cube_us(cube_flops, dtype, active_aic=active_cores)
    gm_prod_bytes = w_bytes + t_n * in_bytes + out_bytes
    l_part = max(l_sem, part_cube_us)
    dom_part = dom_sem if l_sem >= part_cube_us else f"Cube_{dtype.upper()}_cap_{active_cores}AIC"

    partial_one_way_bytes = (t_k * m_rows * n_dim * 4) if (t_k > 1 and abi_partial_gm_fp32_serial_reduce) else 0
    partial_rw_bytes = 2 * partial_one_way_bytes
    gm_abi_logical_bytes = w_bytes + t_n * in_bytes + out_bytes + partial_rw_bytes
    partials_fit_l2 = partial_one_way_bytes <= hw.l2_capacity_bytes
    mandatory_sync_fan_in = t_k if (t_k > 1 and abi_partial_gm_fp32_serial_reduce) else 0

    # Sound rule (v5.1.1): ONLY add partial_rw_bytes to HBM when ABI explicitly forces bypass to HBM!
    if partial_rw_bytes > 0 and abi_partials_bypass_l2_to_hbm:
        hbm_abi_bytes = hbm_sem_bytes + partial_rw_bytes
    else:
        hbm_abi_bytes = hbm_sem_bytes
    abi_hbm_us = hw.hbm_us(hbm_abi_bytes)
    l_abi = max(l_part, abi_hbm_us)
    dom_abi = dom_part if l_part >= abi_hbm_us else "HBM_ABI_explicit_bypass_SplitK_partials"

    t_sem = NestedTierBound(
        tier="A_semantic",
        lower_bound_us=l_sem,
        dominant_constraint=dom_sem,
        hbm_mandatory_bytes=hbm_sem_bytes,
        gm_logical_request_bytes=hbm_sem_bytes,
        cube_mandatory_flops=cube_flops,
        active_cores_cap=hw.num_aic,
        waves_homogeneous=1,
        assumptions=f"M={m_rows}, K={k_dim}, N={n_dim}, dtype={dtype}, cold_hbm_weights={cold_hbm_weights}, include_gemm_io={include_gemm_io_bytes}",
        unproved_not_in_bound="Zero empirical launch/sync/TopK latency assumptions",
    )
    t_part = NestedTierBound(
        tier="A_partition",
        lower_bound_us=l_part,
        dominant_constraint=dom_part,
        hbm_mandatory_bytes=hbm_sem_bytes,
        gm_logical_request_bytes=gm_prod_bytes,
        cube_mandatory_flops=cube_flops,
        active_cores_cap=active_cores,
        waves_homogeneous=waves,
        assumptions=f"T_N={t_n}, T_K={t_k} ({t_prod} producer tiles, active<={active_cores}/32 AIC, {waves}w)",
        unproved_not_in_bound="Does not hardcode empirical barrier or TopK/routes cost",
    )
    t_abi = NestedTierBound(
        tier="A_ABI",
        lower_bound_us=l_abi,
        dominant_constraint=dom_abi,
        hbm_mandatory_bytes=hbm_abi_bytes,
        gm_logical_request_bytes=gm_abi_logical_bytes,
        cube_mandatory_flops=cube_flops,
        active_cores_cap=active_cores,
        waves_homogeneous=waves,
        assumptions=(
            f"abi_partial_gm_fp32_serial_reduce={abi_partial_gm_fp32_serial_reduce}, "
            f"partial_rw={partial_rw_bytes} B (fits_L2={partials_fit_l2}), sync_fan_in={mandatory_sync_fan_in}, "
            f"explicit_bypass_L2={abi_partials_bypass_l2_to_hbm}"
        ),
        unproved_not_in_bound="Fan-in degree is a topological count, not a proven sync latency; L2 overflow alone does NOT prove full 2S HBM round-trip",
    )

    mono_ok = (t_sem.lower_bound_us <= t_part.lower_bound_us <= t_abi.lower_bound_us)
    obs_res, any_viol = _audit_observations(
        op_id, workload_id, endpoint_id, None, (t_sem, t_part, t_abi), measured_observations
    )
    return OperatorNestedBoundReport(
        op_id=op_id,
        family="SplitK_GEMM",
        workload_id=workload_id,
        endpoint_id=endpoint_id,
        partition_desc=f"GEMM [{m_rows},{k_dim}]x[{n_dim},{k_dim}] {dtype}, T_N={t_n}, T_K={t_k}, io={include_gemm_io_bytes}",
        semantic=t_sem,
        partition=t_part,
        abi=t_abi,
        ledgers={
            "weight_bytes": w_bytes,
            "partial_gm_rw_bytes": partial_rw_bytes,
            "gm_logical_amplification_x": round(gm_abi_logical_bytes / max(1, hbm_sem_bytes), 6),
            "partials_fit_l2": partials_fit_l2,
            "mandatory_sync_fan_in": mandatory_sync_fan_in,
            "l_abi_if_explicit_bypass_us": hw.hbm_us(hbm_sem_bytes + partial_rw_bytes),
        },
        measured_observations=obs_res,
        monotonicity_ok=mono_ok,
        any_bound_violation=any_viol,
    )


def build_priority_operator_nested_bounds(hw: SiliconCapacitySpec | None = None) -> list[OperatorNestedBoundReport]:
    """Build v5.1.1 contract-strict proof suite loading exact routings & measurements directly from archived JSON."""
    hw = hw or SiliconCapacitySpec()
    k1 = json.loads((DS7_ROOT / "ds7-116-k1-w13w2-evidence/summary.json").read_text(encoding="utf-8"))
    w8a = json.loads((DS7_ROOT / "ds7-116-wave8a-evidence/card0-summary.json").read_text(encoding="utf-8"))
    k2 = json.loads((DS7_ROOT / "ds7-116-k2-router-evidence/summary.json").read_text(encoding="utf-8"))

    # Exact archived expert_rows from K1 summary.json (zero fabricated routings!)
    bal_128 = tuple(int(x) for x in k1["w13"]["parity"]["balanced-128"]["rows"])
    ds_128 = tuple(int(x) for x in k1["w13"]["parity"]["double-scan-128"]["rows"])

    w13_bal_base = float(k1["w13"]["timing"]["balanced-128"]["wave7-to-w13-nz"]["baseline_us_per_layer"])
    w13_bal_nz = float(k1["w13"]["timing"]["balanced-128"]["wave7-to-w13-nz"]["candidate_us_per_layer"])
    w13_ds_base = float(k1["w13"]["timing"]["double-scan-128"]["wave7-to-w13-nz"]["baseline_us_per_layer"])
    w13_ds_nz = float(k1["w13"]["timing"]["double-scan-128"]["wave7-to-w13-nz"]["candidate_us_per_layer"])
    w2_bal_base = float(k1["w2"]["timing"]["balanced-128"]["w2-nz"]["baseline_us_per_layer"])
    w2_bal_nz = float(k1["w2"]["timing"]["balanced-128"]["w2-nz"]["candidate_us_per_layer"])

    rt_serial_stock = float(k2["timing"]["single_layer_static_serial_run"]["stock_p50_us"])
    rt_serial_cand = float(k2["timing"]["single_layer_static_serial_run"]["fused_p50_us"])
    rt_serial_paired_delta = float(k2["timing"]["single_layer_static_serial_run"]["paired_delta_p50_us"])
    rt_default_paired_delta = float(k2["timing"]["single_layer_static_default_stream"]["paired_delta_p50_us"])

    reports = [
        # 1. W13 balanced-128 (exact archived routing)
        bound_moe_w13_w2(
            op_id="moe_w13_bal128_chunk64",
            op_kind="W13",
            expert_rows=bal_128,
            t_tiles=32,
            chunk_cap=64,
            workload_id="w8_w13_balanced_128",
            endpoint_id="single_op_cold_8bank_p50",
            measured_observations=[
                ObservedHardwareRecord(
                    label="Wave7_ND_stock",
                    measured_us=w13_bal_base,
                    workload_id="w8_w13_balanced_128",
                    endpoint_id="single_op_cold_8bank_p50",
                    role="same_class_U",
                    valid_for_tiers=("A_semantic", "A_partition", "A_ABI"),
                    contract_note="116 Card 1 cold 8-bank balanced-128",
                    provenance="ds7-116-k1-w13w2-evidence/summary.json",
                    routing_tuple=bal_128,
                ),
                ObservedHardwareRecord(
                    label="K1_PanelNZ_Chunk64",
                    measured_us=w13_bal_nz,
                    workload_id="w8_w13_balanced_128",
                    endpoint_id="single_op_cold_8bank_p50",
                    role="same_class_U",
                    valid_for_tiers=("A_semantic", "A_partition", "A_ABI"),
                    contract_note="116 Card 1 cold 8-bank balanced-128, 0-bit diff",
                    provenance="ds7-116-k1-w13w2-evidence/summary.json",
                    routing_tuple=bal_128,
                ),
            ],
            hw=hw,
        ),
        # 2. W13 double-scan-128 (exact archived routing [33,19,18,17,15,14,12]!)
        # Intra-launch L2 reuse is NOT ruled out by 8-bank rotation, so stock belongs to A_semantic & A_partition (L=46.967 us),
        # NOT to the hypothetical forbid_cross_chunk_l2_reuse A_ABI (53.651 us)!
        bound_moe_w13_w2(
            op_id="moe_w13_double_scan128_chunk32_forbid_reuse_abi",
            op_kind="W13",
            expert_rows=ds_128,
            t_tiles=32,
            chunk_cap=32,
            abi_forbid_cross_chunk_l2_reuse=True,
            workload_id="w8_w13_double_scan_128",
            endpoint_id="single_op_cold_8bank_p50",
            measured_observations=[
                ObservedHardwareRecord(
                    label="Wave7_ND_double_scan128_chunk32",
                    measured_us=w13_ds_base,
                    workload_id="w8_w13_double_scan_128",
                    endpoint_id="single_op_cold_8bank_p50",
                    role="abi_unmatched_observation",
                    valid_for_tiers=("A_semantic", "A_partition"),  # NOT A_ABI (intra-launch L2 reuse allowed!)
                    contract_note="116 Card 1 cold 8-bank double-scan-128 (allows intra-launch L2 reuse -> valid for L_sem/L_part=46.967 us, NOT 53.651 us no-reuse ABI)",
                    provenance="ds7-116-k1-w13w2-evidence/summary.json",
                    routing_tuple=ds_128,
                ),
                ObservedHardwareRecord(
                    label="K1_PanelNZ_double_scan128_chunk64",
                    measured_us=w13_ds_nz,
                    workload_id="w8_w13_double_scan_128",
                    endpoint_id="single_op_cold_8bank_p50",
                    role="same_class_U",
                    valid_for_tiers=("A_semantic",),  # chunk64 is a different partition than chunk32!
                    contract_note="116 Card 1 double-scan-128 chunk64 (valid for A_semantic only)",
                    provenance="ds7-116-k1-w13w2-evidence/summary.json",
                    routing_tuple=ds_128,
                ),
            ],
            hw=hw,
        ),
        # 3. W2 balanced-128
        bound_moe_w13_w2(
            op_id="moe_w2_bal128_chunk64",
            op_kind="W2",
            expert_rows=bal_128,
            t_tiles=32,
            chunk_cap=64,
            workload_id="w8_w2_balanced_128",
            endpoint_id="single_op_cold_8bank_p50",
            measured_observations=[
                ObservedHardwareRecord(
                    label="Wave7_ND_stock",
                    measured_us=w2_bal_base,
                    workload_id="w8_w2_balanced_128",
                    endpoint_id="single_op_cold_8bank_p50",
                    role="same_class_U",
                    valid_for_tiers=("A_semantic", "A_partition", "A_ABI"),
                    contract_note="116 Card 1 cold 8-bank balanced-128",
                    provenance="ds7-116-k1-w13w2-evidence/summary.json",
                    routing_tuple=bal_128,
                ),
                ObservedHardwareRecord(
                    label="K1_PanelNZ",
                    measured_us=w2_bal_nz,
                    workload_id="w8_w2_balanced_128",
                    endpoint_id="single_op_cold_8bank_p50",
                    role="same_class_U",
                    valid_for_tiers=("A_semantic", "A_partition", "A_ABI"),
                    contract_note="116 Card 1 cold 8-bank balanced-128, 0-bit diff",
                    provenance="ds7-116-k1-w13w2-evidence/summary.json",
                    routing_tuple=bal_128,
                ),
            ],
            hw=hw,
        ),
        # 4. SFA 2040p H64 (strongest operator-level result: 4x Cube tightening to 17.623 us!)
        bound_sfa_mla(
            op_id="sfa_2040p_h64",
            heads_per_tile=64,
            kv_table_pages=2040,
            selected_kv_rows_per_query=2048,
            abi_no_cross_tile_kv_sharing=False,
            workload_id="w8_sfa_2040p_h64",
            endpoint_id="single_op_sfa_isolated_p50",
            measured_observations=[
                ObservedHardwareRecord(
                    label="Wave8A_2040p_H64",
                    measured_us=float(w8a["sfa_us"]["2040"]["64"]),
                    workload_id="w8_sfa_2040p_h64",
                    endpoint_id="single_op_sfa_isolated_p50",
                    role="same_class_U",
                    valid_for_tiers=("A_semantic", "A_partition", "A_ABI"),
                    contract_note="116 Card 0 isolated 2040p (131.484 MiB table, 8 MIX tiles -> 8/32 AIC)",
                    provenance="ds7-116-wave8a-evidence/card0-summary.json",
                ),
            ],
            hw=hw,
        ),
        # 5. SFA 2040p H16 (same-contract allows L2 reuse -> L_part=L_ABI=4.4058 us; no-sharing 8.913 us is conditional only)
        bound_sfa_mla(
            op_id="sfa_2040p_h16",
            heads_per_tile=16,
            kv_table_pages=2040,
            selected_kv_rows_per_query=2048,
            abi_no_cross_tile_kv_sharing=False,
            workload_id="w8_sfa_2040p_h16",
            endpoint_id="single_op_sfa_isolated_p50",
            measured_observations=[
                ObservedHardwareRecord(
                    label="Wave8A_2040p_H16",
                    measured_us=float(w8a["sfa_us"]["2040"]["16"]),
                    workload_id="w8_sfa_2040p_h16",
                    endpoint_id="single_op_sfa_isolated_p50",
                    role="same_class_U",
                    valid_for_tiers=("A_semantic", "A_partition", "A_ABI"),
                    contract_note="116 Card 0 isolated 2040p H16 (accessed <=8.65 MB fits L2 -> valid L_ABI=4.4058 us)",
                    provenance="ds7-116-wave8a-evidence/card0-summary.json",
                ),
            ],
            hw=hw,
        ),
        # 6. SFA 2040p H8 (same-contract L=4.4058 us) + separate conditional no-sharing ABI (17.564 us, U unmeasured!)
        bound_sfa_mla(
            op_id="sfa_2040p_h8_same_contract",
            heads_per_tile=8,
            kv_table_pages=2040,
            selected_kv_rows_per_query=2048,
            abi_no_cross_tile_kv_sharing=False,
            workload_id="w8_sfa_2040p_h8",
            endpoint_id="single_op_sfa_isolated_p50",
            measured_observations=[
                ObservedHardwareRecord(
                    label="Wave8A_2040p_H8",
                    measured_us=float(w8a["sfa_us"]["2040"]["8"]),
                    workload_id="w8_sfa_2040p_h8",
                    endpoint_id="single_op_sfa_isolated_p50",
                    role="same_class_U",
                    valid_for_tiers=("A_semantic", "A_partition", "A_ABI"),
                    contract_note="116 Card 0 isolated 2040p H8 (2 waves, 64 MIX; L2 reuse of <=8.65 MB accessed rows not ruled out -> proven L=4.4058 us)",
                    provenance="ds7-116-wave8a-evidence/card0-summary.json",
                ),
            ],
            hw=hw,
        ),
        bound_sfa_mla(
            op_id="sfa_2040p_h8_hypothetical_no_sharing_abi",
            heads_per_tile=8,
            kv_table_pages=2040,
            selected_kv_rows_per_query=2048,
            abi_no_cross_tile_kv_sharing=True,
            workload_id="w8_sfa_2040p_h8",
            endpoint_id="single_op_sfa_isolated_p50",
            measured_observations=[
                ObservedHardwareRecord(
                    label="Wave8A_2040p_H8",
                    measured_us=float(w8a["sfa_us"]["2040"]["8"]),
                    workload_id="w8_sfa_2040p_h8",
                    endpoint_id="single_op_sfa_isolated_p50",
                    role="abi_unmatched_observation",
                    valid_for_tiers=("A_semantic", "A_partition"),  # Refused for forced no-sharing A_ABI!
                    contract_note="Wave8A run does NOT prove forced HBM bypass across head tiles -> refused for A_ABI ratio",
                    provenance="ds7-116-wave8a-evidence/card0-summary.json",
                ),
            ],
            hw=hw,
        ),
        # 7. SFA 24p L2-resident (1.546875 MiB table, still 2,048 active rows!)
        bound_sfa_mla(
            op_id="sfa_24p_h64_l2_resident",
            heads_per_tile=64,
            kv_table_pages=24,
            selected_kv_rows_per_query=2048,
            abi_no_cross_tile_kv_sharing=False,
            workload_id="w8_sfa_24p_h64",
            endpoint_id="single_op_sfa_isolated_p50",
            measured_observations=[
                ObservedHardwareRecord(
                    label="Wave8A_24p_H64",
                    measured_us=float(w8a["sfa_us"]["24"]["64"]),
                    workload_id="w8_sfa_24p_h64",
                    endpoint_id="single_op_sfa_isolated_p50",
                    role="same_class_U",
                    valid_for_tiers=("A_semantic", "A_partition", "A_ABI"),
                    contract_note="116 Card 0 isolated 24p (1.547 MiB <= L2; still 2048 active rows!)",
                    provenance="ds7-116-wave8a-evidence/card0-summary.json",
                ),
            ],
            hw=hw,
        ),
        bound_sfa_mla(
            op_id="sfa_24p_h8_l2_resident",
            heads_per_tile=8,
            kv_table_pages=24,
            selected_kv_rows_per_query=2048,
            abi_no_cross_tile_kv_sharing=False,
            workload_id="w8_sfa_24p_h8",
            endpoint_id="single_op_sfa_isolated_p50",
            measured_observations=[
                ObservedHardwareRecord(
                    label="Wave8A_24p_H8",
                    measured_us=float(w8a["sfa_us"]["24"]["8"]),
                    workload_id="w8_sfa_24p_h8",
                    endpoint_id="single_op_sfa_isolated_p50",
                    role="same_class_U",
                    valid_for_tiers=("A_semantic", "A_partition", "A_ABI"),
                    contract_note="116 Card 0 isolated 24p (1.547 MiB <= L2, 2 waves)",
                    provenance="ds7-116-wave8a-evidence/card0-summary.json",
                ),
            ],
            hw=hw,
        ),
        # 8. Router: STRICTLY separate GEMM-only bound (0.197 us, no standalone U) vs
        #    full Router+TopK+Routes chain sub-work loose floor (cold weight 688,128 B = 0.172032 us)!
        bound_splitk_gemm(
            op_id="router_gemm_only_k2_splitk32",
            t_n=1,
            t_k=32,
            include_gemm_io_bytes=True,
            abi_partial_gm_fp32_serial_reduce=True,
            abi_partials_bypass_l2_to_hbm=False,
            workload_id="w8_router_gemm_only",
            endpoint_id="single_op_gemm_only",
            measured_observations=[
                ObservedHardwareRecord(
                    label="K2_FullChain_EndpointMismatch_GuardCheck",
                    measured_us=rt_serial_cand,
                    workload_id="w8_router_topk_routes_chain",
                    endpoint_id="router_topk_routes_chain_p50",
                    role="sub_work_chain_ref",
                    valid_for_tiers=("A_semantic", "A_partition", "A_ABI"),  # Guard MUST refuse due to endpoint mismatch!
                    contract_note="Full Router+TopK+Routes chain — refused for GEMM-only contract!",
                    provenance="ds7-116-k2-router-evidence/summary.json",
                ),
            ],
            hw=hw,
        ),
        bound_splitk_gemm(
            op_id="router_chain_subwork_loose_floor",
            t_n=1,
            t_k=32,
            include_gemm_io_bytes=False,  # Only mandatory cold weight read 688,128 B (0.172032 us) — valid loose floor for fused chain!
            abi_partial_gm_fp32_serial_reduce=True,
            abi_partials_bypass_l2_to_hbm=False,
            workload_id="w8_router_topk_routes_chain",
            endpoint_id="router_topk_routes_chain_p50",
            measured_observations=[
                ObservedHardwareRecord(
                    label="K2_Stock_SerialRun_Chain",
                    measured_us=rt_serial_stock,
                    workload_id="w8_router_topk_routes_chain",
                    endpoint_id="router_topk_routes_chain_p50",
                    role="sub_work_chain_ref",
                    valid_for_tiers=("A_semantic", "A_partition", "A_ABI"),
                    contract_note=(
                        f"Router+TopK+Routes full chain (sub-work loose floor 0.172 us covers weight read only; "
                        f"note K2 paired delta depends on stream: serial={rt_serial_paired_delta:+.4f} us, default_stream={rt_default_paired_delta:+.4f} us)"
                    ),
                    provenance="ds7-116-k2-router-evidence/summary.json",
                ),
                ObservedHardwareRecord(
                    label="K2_SplitK32_SerialRun_Chain",
                    measured_us=rt_serial_cand,
                    workload_id="w8_router_topk_routes_chain",
                    endpoint_id="router_topk_routes_chain_p50",
                    role="sub_work_chain_ref",
                    valid_for_tiers=("A_semantic", "A_partition", "A_ABI"),
                    contract_note=(
                        f"Router+TopK+Routes serial run (+{rt_serial_cand - rt_serial_stock:.3f} us marginal P50 diff; "
                        f"paired={rt_serial_paired_delta:+.4f} us; default_stream paired={rt_default_paired_delta:+.4f} us)"
                    ),
                    provenance="ds7-116-k2-router-evidence/summary.json",
                ),
            ],
            hw=hw,
        ),
    ]
    return reports


def build_endpoint_strict_full_graph_ledger(
    *,
    dag_suite: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build v5.1.1 full-graph nested bounds directly from UNROUNDED physical_audit ledgers.

    Closes Astra Must-Fix #3:
      - Zero display-rounded denominators (45L uses exact 0.578523648 ms -> VA <= 30.27x, MK <= 18.03x!).
      - W8 8,960 (7.967079 ms) and W8 255K (8.006403 ms, U=None) are completely separated!
      - Keeps E1 (physical work ledger) and E3 (8-card graph_device) distinct via explicit proven inclusion E1 ⊆ E3.
      - Labels `33.677 (measure) - 30.750 (diag) = 2.927 ms` honestly as marginal P50 summary diff across two runs.
      - Labels BS4 `11.371 ms` honestly as conditional cross-batch input ledger (not per-sample strict ceiling).
    """
    from mk_sim.physical_audit import (
        SheetHardwarePeaks,
        audit_10t_e56_bs4,
        audit_10t_e56_w8,
        audit_45l_bs1,
    )

    hw_sheet = SheetHardwarePeaks()
    rep_w8 = audit_10t_e56_w8(hw_sheet)
    rep_bs4 = audit_10t_e56_bs4(hw_sheet)
    rep_45l = audit_45l_bs1(hw_sheet)

    # Exact unrounded W8 8,960 & 255K lower bounds directly from physical_audit!
    w8_b_8k = next(b for b in rep_w8.strict_bounds if b.scope_id == "A0_w8_math_min_with_lmhead_8k")
    w8_b_255k = next(b for b in rep_w8.strict_bounds if b.scope_id == "A0_w8_math_min_with_lmhead_255k")

    ep_w8_e1_8k = "E1_full_graph_78L_with_lmhead_8960"
    ep_w8_e3_8k = "E3_8card_graph_device_p50_8960"
    w8_l_sem_8k = TimedMetric(
        metric_id="w8_L_semantic_8960",
        label="A_semantic · 8,960 短窗条件物理下界 (150 鸽巢专家 + 公共权重 + 最小状态/LI/SFA + BF16 lm_head, SI 4.0 TB/s)",
        workload_id="glm53_10t_e56_w8_8960",
        endpoint_id=ep_w8_e1_8k,
        value=w8_b_8k.bound_ms,  # exact unrounded!
        unit="ms",
        stat_type="lower_bound",
        evidence_type="proven_bound",
        provenance=f"physical_audit.py:A0_w8_math_min_with_lmhead_8k ({w8_b_8k.total_hbm_bytes:,} B / 4.0e12 B/s)",
        contract_note="固定精度、专家放置、冷 HBM 窗内读取；max_r sum_l E_lr >= ceil(75*16/8)=150 不依赖路由分布假设",
    )
    w8_l_sem_255k = TimedMetric(
        metric_id="w8_L_semantic_255k",
        label="A_semantic · 255K 长窗条件物理下界 (150 鸽巢专家 + 255K 1x 共享 LI + lm_head, SI 4.0 TB/s)",
        workload_id="glm53_10t_e56_w8_255k",
        endpoint_id="E1_full_graph_78L_with_lmhead_255k",
        value=w8_b_255k.bound_ms,  # exact unrounded!
        unit="ms",
        stat_type="lower_bound",
        evidence_type="proven_bound",
        provenance=f"physical_audit.py:A0_w8_math_min_with_lmhead_255k ({w8_b_255k.total_hbm_bytes:,} B / 4.0e12 B/s)",
        contract_note="116 尚缺 255K 同窗 8 卡实测 U -> 同窗 U 显式留空，严禁拿 8,960 短窗实测除以 255K 下界！",
    )
    w8_u_p2 = TimedMetric(
        metric_id="w8_U_p2_d2_exact_graph_8960",
        label="U_measured (D2 2,048/2,048 逐位一致) · Phase 2 8 卡纯图 graph_device P50",
        workload_id="glm53_10t_e56_w8_8960",
        endpoint_id=ep_w8_e3_8k,
        value=float(rep_w8.timing_boundaries["p2_exact_target_graph_ms"]),
        unit="ms",
        stat_type="p50",
        evidence_type="measured_hardware",
        provenance="ds7-116-p2-evidence/summary.json",
        contract_note="8,960 短窗完整图含图内 lm_head，2,048/2,048 token 逐位一致",
    )
    w8_u_p4 = TimedMetric(
        metric_id="w8_U_p4_full_graph_8960",
        label="U_measured (10T dummy 零同步 opt-in) · Wave P4 Full 8 卡纯图 graph_device P50 (diag)",
        workload_id="glm53_10t_e56_w8_8960",
        endpoint_id=ep_w8_e3_8k,
        value=float(rep_w8.timing_boundaries["p4_target_graph_ms"]),
        unit="ms",
        stat_type="p50",
        evidence_type="measured_hardware",
        provenance="ds7-116-p4-full-8card-evidence/summary.json (diag arm)",
        contract_note="8,960 短窗完整图含图内 lm_head，dummy 权重 opt-in 路径（与生产权重契约分列）",
    )
    w8_u_va = TimedMetric(
        metric_id="w8_U_va_megamoe_graph_8960",
        label="T_ref (外部参考) · VA+MegaMoE 8 卡纯图 graph_device P50",
        workload_id="glm53_10t_e56_w8_8960",
        endpoint_id=ep_w8_e3_8k,
        value=float(rep_w8.timing_boundaries["va_megamoe_ref_graph_ms"]),
        unit="ms",
        stat_type="p50",
        evidence_type="measured_hardware",
        provenance="10t-930-va-megamoe-ref/summary.json",
        contract_note="同机 116 8,960 短窗 VA+MegaMoE 纯图参考",
    )

    ep_w8_e4_8k = "E4_full_round_itl_2row_p50_8960"
    w8_itl_p4 = TimedMetric(
        metric_id="w8_itl_p4_full_2row",
        label="Wave P4 Full 2 行整轮 ITL P50 (measure 正式臂, 10T 零同步 opt-in)",
        workload_id="glm53_10t_e56_w8_8960",
        endpoint_id=ep_w8_e4_8k,
        value=float(rep_w8.timing_boundaries["p4_round_itl_2row_ms"]),
        unit="ms",
        stat_type="p50",
        evidence_type="measured_hardware",
        provenance="ds7-116-p4-full-8card-evidence/summary.json (measure arm)",
        contract_note="8 行 ITL P50 = 34.339 ms；与 diag graph_device 30.750 ms 来自不同运行臂",
    )
    w8_itl_p2 = TimedMetric(
        metric_id="w8_itl_p2_d2_exact_2row",
        label="Phase 2 2 行整轮 ITL P50 (D2 逐位一致)",
        workload_id="glm53_10t_e56_w8_8960",
        endpoint_id=ep_w8_e4_8k,
        value=float(rep_w8.timing_boundaries["p2_exact_round_itl_2row_ms"]),
        unit="ms",
        stat_type="p50",
        evidence_type="measured_hardware",
        provenance="ds7-116-p2-evidence/summary.json",
        contract_note="严格 D2 2,048/2,048 逐位一致；8 行 ITL P50 = 36.742 ms",
    )
    w8_itl_va = TimedMetric(
        metric_id="w8_itl_va_megamoe_2row",
        label="VA+MegaMoE 2 行整轮 ITL P50 (外部参考)",
        workload_id="glm53_10t_e56_w8_8960",
        endpoint_id=ep_w8_e4_8k,
        value=float(rep_w8.timing_boundaries["va_megamoe_ref_itl_ms"]),
        unit="ms",
        stat_type="p50",
        evidence_type="measured_hardware",
        provenance="10t-930-va-megamoe-ref/summary.json",
        contract_note="与 P4 Full 短窗实测点差 -0.362 ms（校验契约不同，不作生产权重已证优势断言）",
    )

    # Exact unrounded 45L BS1 lower bound (0.578523648 ms -> VA <= 30.27x, MK <= 18.03x!)
    b45 = rep_45l.strict_bounds[0]
    ep_45_e1 = "E1_45l_bs1_backbone_255k"
    ep_45_e3 = "E3_45l_bs1_device_p50_255k"
    l45_sem = TimedMetric(
        metric_id="l45_L_semantic_pigeonhole",
        label="A_semantic · 45L BS1 鸽巢严格 HBM 下界 (>=42 专家, TP8 每卡 2.314 GB @ SI 4.0 TB/s)",
        workload_id="glm53_45l_bs1_255k",
        endpoint_id=ep_45_e1,
        value=b45.bound_ms,  # exact 0.578523648 ms!
        unit="ms",
        stat_type="lower_bound",
        evidence_type="proven_bound",
        provenance=f"physical_audit.py:A0_pigeonhole_45l ({b45.total_hbm_bytes:,} B / 4.0e12 B/s)",
    )
    l45_u_mk = TimedMetric(
        metric_id="l45_U_mk_device",
        label="U_measured · 118 8 卡生产 MK 设备主干 P50",
        workload_id="glm53_45l_bs1_255k",
        endpoint_id=ep_45_e3,
        value=float(rep_45l.timing_boundaries["mk_device_graph_span_ms"]),
        unit="ms",
        stat_type="p50",
        evidence_type="measured_hardware",
        provenance="118-45l-bs1 (TPOT 另列于 E4 = 13.581 ms)",
    )
    l45_u_va = TimedMetric(
        metric_id="l45_U_va_device",
        label="T_ref · 118 8 卡原生 VA 设备主干 P50",
        workload_id="glm53_45l_bs1_255k",
        endpoint_id=ep_45_e3,
        value=float(rep_45l.timing_boundaries["va_replays_2to7_max_rank_p50_ms"]),
        unit="ms",
        stat_type="p50",
        evidence_type="measured_hardware",
        provenance="118-45l-bs1 (TPOT 另列于 E4 = 17.992 ms)",
    )

    # Exact unrounded 10T BS4 conditional cross-batch input ledger (Batch B seq=516 496E + Batch C LI/SFA)
    b_bs4_w = rep_bs4.strict_bounds[0]
    b_bs4_full = rep_bs4.strict_bounds[1]
    ep_bs4_e1 = "E1_10t_bs4_conditional_input_ledger_258k"
    ep_bs4_e3 = "E3_10t_bs4_device_p50_258k"
    bs4_l_full = TimedMetric(
        metric_id="bs4_L_conditional_cross_batch_full",
        label="条件输入账本下界 (Batch B seq=516 最热卡 496 专家 + Batch C LI/SFA 满账 @ SI 4.0 TB/s)",
        workload_id="glm53_10t_e56_bs4_258k",
        endpoint_id=ep_bs4_e1,
        value=b_bs4_full.bound_ms,  # exact unrounded!
        unit="ms",
        stat_type="lower_bound",
        evidence_type="proven_bound",
        provenance=f"physical_audit.py:A0_strict_full ({b_bs4_full.total_hbm_bytes:,} B / 4.0e12 B/s)",
        contract_note="明确条件：由 Batch B 496 最热卡路由与 Batch C LI/SFA 拼接而成，不宣称对任意独立实测步逐样本严格封顶",
    )
    bs4_u_mk = TimedMetric(
        metric_id="bs4_U_mk_device_p50",
        label="U_measured (分布 P50) · 118 8 卡生产 MK 设备主干 P50",
        workload_id="glm53_10t_e56_bs4_258k",
        endpoint_id=ep_bs4_e3,
        value=float(rep_bs4.timing_boundaries["mk_device_backbone_p50_ms"]),
        unit="ms",
        stat_type="p50",
        evidence_type="measured_hardware",
        provenance="118-bs4-c60436 (条件参考比值，非单次同 replay 逐样本配对)",
    )
    bs4_u_va = TimedMetric(
        metric_id="bs4_U_va_device_p50",
        label="T_ref (分布 P50) · 118 8 卡原生 VA 设备主干 P50",
        workload_id="glm53_10t_e56_bs4_258k",
        endpoint_id=ep_bs4_e3,
        value=float(rep_bs4.timing_boundaries["va_device_backbone_p50_ms"]),
        unit="ms",
        stat_type="p50",
        evidence_type="measured_hardware",
        provenance="118-bs4-c60436 (条件参考比值，非单次同 replay 逐样本配对)",
    )

    opt_cf_ms = None
    if dag_suite:
        for c in dag_suite.get("counterfactuals", []):
            if "Frozen-Topology Scaling Counterfactual" in c.get("scenario", ""):
                opt_cf_ms = c.get("sim_steady_ms")
                break

    w8_scenarios = [
        TimedMetric(
            metric_id="w8_scen_489e_uniform_4t_8960",
            label="路由期望情景 · 1-DP 8 行独立均匀分布 489/525 专家 + lm_head @ 4.0 TB/s (8,960 短窗)",
            workload_id="glm53_10t_e56_w8_8960",
            endpoint_id=ep_w8_e1_8k,
            value=hw_sheet.hbm_ms_si(
                next(s for s in rep_w8.restricted_scenarios if s.scope_id == "SCEN_w8_expected_489_with_lmhead_8k").total_hbm_bytes
            ),
            unit="ms",
            stat_type="expectation_scenario",
            evidence_type="scenario_not_bound",
            provenance="physical_audit.py:SCEN_w8_expected_489_with_lmhead_8k (255K 为 11.405 ms)",
            contract_note="非逐输入数学界：仅给出 1-DP 8 行独立均匀分布下的期望时间参考",
        ),
        TimedMetric(
            metric_id="w8_scen_8dp_525e_uniform_4t_8960",
            label="路由期望情景 · 8-DP 64 行并发均匀分布/满饱和 525/525 专家 + lm_head @ 4.0 TB/s (8,960 短窗)",
            workload_id="glm53_10t_e56_w8_8960",
            endpoint_id=ep_w8_e1_8k,
            value=hw_sheet.hbm_ms_si(
                next(s for s in rep_w8.restricted_scenarios if s.scope_id == "SCEN_w8_expected_8dp_525_with_lmhead_8k").total_hbm_bytes
            ),
            unit="ms",
            stat_type="expectation_scenario",
            evidence_type="scenario_not_bound",
            provenance="physical_audit.py:SCEN_w8_expected_8dp_525_with_lmhead_8k (P1.5 核查实证 116 全 8 DP rank 并发 owner=null)",
            contract_note="非逐输入数学界：用于标定 8-DP 64 行并发下 P1.5 真实路由冻结后的预期收紧区间 (最高 11.727 ms @ 8K / 11.766 ms @ 255K)",
        ),
        TimedMetric(
            metric_id="w8_scen_489e_lmhead_3115_8960",
            label="经验带宽情景 · 489 专家全图按 116 Final LMHead 冷读实测速率 3.115 TB/s 折算 (8,960)",
            workload_id="glm53_10t_e56_w8_8960",
            endpoint_id=ep_w8_e1_8k,
            value=next(e for e in rep_w8.engineering_scenarios if e.scope_id == "ENG_w8_116_cold_hbm_312_with_lmhead_8k").bound_ms,
            unit="ms",
            stat_type="empirical_rate_scenario",
            evidence_type="scenario_not_bound",
            provenance="physical_audit.py + Wave 7 op_id=2510 (1.903 GB / 0.611 ms = 3.115 TB/s)",
            contract_note="非硅片容量证明",
        ),
        TimedMetric(
            metric_id="w8_cf_frozen_topology_op_scale_E2",
            label="冻结拓扑倍率反事实情景 · Wave 7 post-op93 稳态子窗代入经验 op_scale（非天花板！）",
            workload_id="glm53_10t_e56_w8_8960",
            endpoint_id="E2_post_op93_steady_body",
            value=opt_cf_ms if opt_cf_ms is not None else 25.456,
            unit="ms",
            stat_type="counterfactual_point_est",
            evidence_type="scenario_not_bound",
            provenance="dag_hbm_sim.py (op94..2510 稳态子窗，与 E1/E3 不同端点，严禁跨端点相减)",
            contract_note="原 v5 误标为 '25.340 ms 单核天花板' 已撤回",
        ),
    ]

    return {
        "glm53_10t_e56_w8_8960": {
            "endpoint_lower": ep_w8_e1_8k,
            "endpoint_upper": ep_w8_e3_8k,
            "endpoint_inclusion_proof": "E1 mandatory full-graph work (op0..2510 incl. lm_head) is strictly contained inside E3 8-card graph_device window",
            "nested_bounds": [w8_l_sem_8k.to_dict()],
            "same_window_measured_U": [w8_u_p2.to_dict(), w8_u_p4.to_dict(), w8_u_va.to_dict()],
            "same_window_comparisons": [
                compare_same_endpoint(w8_u_p2, w8_l_sem_8k, allow_endpoint_inclusion=(ep_w8_e1_8k, ep_w8_e3_8k)),
                compare_same_endpoint(w8_u_p4, w8_l_sem_8k, allow_endpoint_inclusion=(ep_w8_e1_8k, ep_w8_e3_8k)),
                compare_same_endpoint(w8_u_va, w8_l_sem_8k, allow_endpoint_inclusion=(ep_w8_e1_8k, ep_w8_e3_8k)),
            ],
            "separate_endpoint_itl_E4": {
                "endpoint_id": ep_w8_e4_8k,
                "metrics": [w8_itl_p4.to_dict(), w8_itl_p2.to_dict(), w8_itl_va.to_dict()],
                "p4_marginal_p50_summary_diff_measure_minus_diag_ms": round(w8_itl_p4.value - w8_u_p4.value, 3),
                "p4_vs_va_short_point_diff_ms": round(w8_itl_p4.value - w8_itl_va.value, 3),
                "caveat": "33.677 ms (measure) 与 30.750 ms (diag) 来自不同运行臂的边际 P50 汇总数，差值 2.927 ms 仅作两汇总数之差，非逐轮配对图外耗时中位数；且严禁除以 E1 下界 7.967 ms",
            },
            "non_bound_reference_scenarios": [s.to_dict() for s in w8_scenarios],
        },
        "glm53_10t_e56_w8_255k": {
            "endpoint_lower": "E1_full_graph_78L_with_lmhead_255k",
            "nested_bounds": [w8_l_sem_255k.to_dict()],
            "same_window_measured_U": [],
            "same_window_comparisons": [],
            "note": "255K 长窗尚无 116 8 卡同窗实测 U，故 U 显式留空，绝不用 8,960 短窗实测除 8.006 ms！",
        },
        "glm53_10t_e56_bs4_258k": {
            "endpoint_lower": ep_bs4_e1,
            "endpoint_upper": ep_bs4_e3,
            "weights_only_exact_ms": b_bs4_w.bound_ms,
            "nested_bounds": [bs4_l_full.to_dict()],
            "same_window_measured_U": [bs4_u_mk.to_dict(), bs4_u_va.to_dict()],
            "conditional_reference_comparisons": [
                compare_same_endpoint(bs4_u_mk, bs4_l_full, allow_endpoint_inclusion=(ep_bs4_e1, ep_bs4_e3)),
                compare_same_endpoint(bs4_u_va, bs4_l_full, allow_endpoint_inclusion=(ep_bs4_e1, ep_bs4_e3)),
            ],
            "caveat": "条件跨批账本对照（Batch B seq=516 最热卡 496 专家 + Batch C LI/SFA vs 分布 P50），不宣称逐样本严格封顶",
            "separate_endpoint_tpot_E4": {"mk_tpot_ms": 43.026, "va_tpot_ms": 42.429},
        },
        "glm53_45l_bs1_255k": {
            "endpoint_lower": ep_45_e1,
            "endpoint_upper": ep_45_e3,
            "nested_bounds": [l45_sem.to_dict()],
            "same_window_measured_U": [l45_u_mk.to_dict(), l45_u_va.to_dict()],
            "same_window_comparisons": [
                compare_same_endpoint(l45_u_mk, l45_sem, allow_endpoint_inclusion=(ep_45_e1, ep_45_e3)),
                compare_same_endpoint(l45_u_va, l45_sem, allow_endpoint_inclusion=(ep_45_e1, ep_45_e3)),
            ],
            "separate_endpoint_tpot_E4": {"mk_tpot_ms": 13.581, "va_tpot_ms": 17.992},
        },
    }


# ---------------------------------------------------------------------------
# P1.5: Instance-Dependent W8 Full-Graph Bound L_HBM(x) & Non-Identifiability Proof
# ---------------------------------------------------------------------------


def w13_adaptive_schedule_sim(expert_rows: tuple[int, ...] | list[int]) -> dict[str, int]:
    """Exact mirror of `w13_cube_ub_v2.cpp` `Load()` / `PickChunkRows()` under `-DW13_ADAPTIVE_SCHEDULE`.

    Constants verified against `w13_cube_ub_v2_tiling.h`:
      kW13Experts=7, kW13Capacity=512, kW13MaxRows=32, kW13SmallRows=16,
      kAdaptiveMaxRows=64, kW13Strips=4, kWorkers=32, chunksPerWave=8.
    """
    rows = [int(r) for r in expert_rows]
    if len(rows) != 7 or any(r < 0 for r in rows) or sum(rows) > 512:
        raise ValueError(f"Expected 7 non-negative expert row counts summing <= 512, got {rows}")

    def _chunk_count(cap: int) -> int:
        return sum((r + cap - 1) // cap for r in rows if r > 0)

    active_experts = sum(1 for r in rows if r > 0)
    small_chunks = _chunk_count(16)
    stock_rows = 16 if (small_chunks * 4 <= 32) else 32

    if _chunk_count(32) > 8:
        lo, hi = 33, 64
    elif active_experts <= 4:
        lo, hi = 8, stock_rows
    else:
        lo, hi = stock_rows, stock_rows

    while lo < hi:
        mid = lo + (hi - lo) // 2
        if _chunk_count(mid) <= 8:
            hi = mid
        else:
            lo = mid + 1

    chunk_rows = lo
    total_chunks = _chunk_count(chunk_rows)
    total_work = total_chunks * 4
    short_tiles = max(0, 32 - total_work)
    return {
        "active_experts": active_experts,
        "total_rows": sum(rows),
        "chunk_rows": chunk_rows,
        "total_chunks": total_chunks,
        "total_work": total_work,
        "short_tiles": short_tiles,
    }


def prove_w13_adaptive_non_identifiability(*, inspect_wave7_trace: bool = True) -> dict[str, Any]:
    """Constructively prove Wave 7 W13 AICore short-tile counts cannot uniquely prove activeExperts > 1.

    For every short_tiles value observed across all 600 (8 ranks × 75 layers) W13 instances in
    `ds7-116-wave7-applied-trace` (`{0, 4, 8}`), exhibits an explicit `active_experts == 1` witness
    producing the EXACT same `(total_work, short_tiles)` as an `active_experts in {6, 7}` routing.
    """
    pairs = [
        (
            "short_tiles_0_totalWork_32",
            (22, 7, 7, 7, 7, 7, 7),
            (64, 0, 0, 0, 0, 0, 0),
            0,
        ),
        (
            "short_tiles_4_totalWork_28",
            (8, 8, 8, 8, 8, 8, 8),
            (56, 0, 0, 0, 0, 0, 0),
            4,
        ),
        (
            "short_tiles_8_totalWork_24",
            (8, 8, 8, 8, 8, 8, 0),
            (48, 0, 0, 0, 0, 0, 0),
            8,
        ),
    ]
    witnesses: list[dict[str, Any]] = []
    for name, high_active_rows, single_active_rows, expected_short in pairs:
        hi_res = w13_adaptive_schedule_sim(high_active_rows)
        lo_res = w13_adaptive_schedule_sim(single_active_rows)
        if not (
            hi_res["short_tiles"] == expected_short
            and lo_res["short_tiles"] == expected_short
            and hi_res["total_work"] == lo_res["total_work"]
            and hi_res["total_rows"] == lo_res["total_rows"]
            and lo_res["active_experts"] == 1
            and hi_res["active_experts"] >= 6
        ):
            raise AssertionError(f"Non-identifiability witness failed for {name}: {hi_res} vs {lo_res}")
        witnesses.append(
            {
                "observed_bucket": name,
                "expected_short_tiles": expected_short,
                "expected_total_work": hi_res["total_work"],
                "high_active_routing": list(high_active_rows),
                "high_active_result": hi_res,
                "single_expert_counterexample": list(single_active_rows),
                "single_expert_result": lo_res,
            }
        )

    wave7_hist: dict[str, Any] | None = None
    wave7_frames = DS7_ROOT / "ds7-116-wave7-applied-trace/frames"
    if inspect_wave7_trace and wave7_frames.exists():
        origin_files = sorted((wave7_frames / "mk-tile-maps").glob("origin-device0-*.json"))
        if origin_files:
            origin = json.loads(origin_files[0].read_text(encoding="utf-8"))
            w13_ops = sorted(int(row["op_id"]) for row in origin if row.get("op") == "glm53_10t_w13_cube_ub_v2")
            w13_set = set(w13_ops)
            per_rank_hist: dict[str, dict[str, int]] = {}
            aggregate_hist: dict[int, int] = {}
            global_max_short_ns = 0
            global_min_active_ns = 10**12
            total_instances = 0
            all_covered = True
            for dev in range(8):
                raw_candidates = sorted(
                    (wave7_frames / f"mk-tile-profile/device_{dev}").glob(
                        "worker_*/raw/aicore/raw_profile_aicore_static_*.data"
                    )
                )
                if not raw_candidates:
                    all_covered = False
                    break
                op_tile_dur: dict[int, dict[int, int]] = {op: {} for op in w13_ops}
                with raw_candidates[0].open(encoding="utf-8") as f:
                    for line in f:
                        parts = line.split()
                        if len(parts) < 7 or parts[1] != "aic_op":
                            continue
                        oid_s, tid_s = parts[2].split("_")
                        oid = int(oid_s)
                        if oid not in w13_set:
                            continue
                        tid = int(tid_s)
                        if 0 <= tid < 32:
                            dur = int(parts[6])
                            if dur > op_tile_dur[oid].get(tid, 0):
                                op_tile_dur[oid][tid] = dur
                r_hist: dict[int, int] = {}
                for oid in w13_ops:
                    durs = op_tile_dur[oid]
                    if len(durs) != 32:
                        all_covered = False
                        continue
                    short_cnt = 0
                    for d in durs.values():
                        if d < 10_000:
                            short_cnt += 1
                            if d > global_max_short_ns:
                                global_max_short_ns = d
                        else:
                            if d < global_min_active_ns:
                                global_min_active_ns = d
                    r_hist[short_cnt] = r_hist.get(short_cnt, 0) + 1
                    aggregate_hist[short_cnt] = aggregate_hist.get(short_cnt, 0) + 1
                    total_instances += 1
                per_rank_hist[str(dev)] = {str(k): v for k, v in sorted(r_hist.items())}
            if all_covered and total_instances == 600:
                observed_buckets = sorted(aggregate_hist.keys())
                wave7_hist = {
                    "total_layer_rank_instances": total_instances,
                    "observed_short_tile_buckets": observed_buckets,
                    "all_observed_buckets_covered_by_active1_witness": set(observed_buckets).issubset({0, 4, 8}),
                    "aggregate_short_tiles_histogram": {str(k): v for k, v in sorted(aggregate_hist.items())},
                    "per_rank_short_tiles_histogram": per_rank_hist,
                    "max_short_tile_ns": global_max_short_ns,
                    "min_active_tile_ns": global_min_active_ns,
                    "bimodal_separation_ratio": round(global_min_active_ns / max(global_max_short_ns, 1), 1),
                    "source": "ds7-116-wave7-applied-trace/frames/mk-tile-profile/device_{0..7}",
                }

    return {
        "theorem": (
            "Under `-DW13_ADAPTIVE_SCHEDULE` (`w13_cube_ub_v2.cpp:105-191`), `PickChunkRows()` shrinks "
            "`chunkRows` down to >=8 whenever `activeExperts <= 4`, making `(totalWork, short_tiles)` "
            "many-to-one with `activeExperts`. All 600 Wave 7 W13 instances have `short_tiles in {0, 4, 8}`, "
            "every one of which is also achievable by `activeExperts == 1`; hence Wave 7 tile durations "
            "cannot mathematically prove a tighter active-expert lower bound than unconditional pigeonhole (150)."
        ),
        "constructive_witnesses": witnesses,
        "geometry_by_version": {
            "Wave7": {"adaptive": True, "strips": 4},
            "P9-B_K1": {"adaptive": False, "chunk_rows": 64, "strips": 8},
        },
        "wave7_8rank_empirical_scan": wave7_hist,
    }


def _parse_and_validate_routing(receipt, dp_active_ranks, window_tokens, topk, experts_per_rank, num_moe_layers):
    """Prove routing shape and conservation without invoking any time model."""
    groups_map = receipt.get("per_rank_layer_groups")
    rows_map = receipt.get("per_rank_layer_expert_rows")
    if groups_map is None and rows_map is None:
        raise ValueError("Receipt must provide per_rank_layer_groups and/or per_rank_layer_expert_rows")

    expected_ranks = [str(r) for r in range(8)]
    for table in (groups_map, rows_map):
        if table is not None and (not isinstance(table, dict) or set(table) != set(expected_ranks)):
            raise ValueError("Routing tables must cover exactly ranks 0 through 7")
    parsed_rows: dict[int, list[list[int]]] = {}

    for r_idx, r_key in enumerate(expected_ranks):
        r_from_groups: list[list[int]] | None = None
        r_from_direct: list[list[int]] | None = None

        if groups_map is not None:
            if r_key not in groups_map:
                raise ValueError(f"Missing rank {r_key!r} in per_rank_layer_groups")
            layers = groups_map[r_key]
            if not isinstance(layers, list) or len(layers) != num_moe_layers:
                raise ValueError(f"Rank {r_key} must have {num_moe_layers} MoE layers in per_rank_layer_groups")
            r_from_groups = []
            for l_idx, g in enumerate(layers):
                if not isinstance(g, list) or len(g) != experts_per_rank:
                    raise ValueError(f"Rank {r_key} layer {l_idx} groups must have length {experts_per_rank}")
                prev = 0
                row_vec: list[int] = []
                for e_idx, end in enumerate(g):
                    if type(end) is not int or end < prev or end > 512:
                        raise ValueError(
                            f"Non-monotonic or out-of-range cumulative groups at rank {r_key} layer {l_idx} expert {e_idx}: {g}"
                        )
                    row_vec.append(end - prev)
                    prev = end
                r_from_groups.append(row_vec)

        if rows_map is not None:
            if r_key not in rows_map:
                raise ValueError(f"Missing rank {r_key!r} in per_rank_layer_expert_rows")
            layers = rows_map[r_key]
            if not isinstance(layers, list) or len(layers) != num_moe_layers:
                raise ValueError(f"Rank {r_key} must have {num_moe_layers} MoE layers in per_rank_layer_expert_rows")
            r_from_direct = []
            for l_idx, rv in enumerate(layers):
                if not isinstance(rv, list) or len(rv) != experts_per_rank:
                    raise ValueError(f"Rank {r_key} layer {l_idx} expert_rows must have length {experts_per_rank}")
                if any((type(v) is not int or v < 0) for v in rv) or sum(rv) > 512:
                    raise ValueError(f"Invalid expert_rows at rank {r_key} layer {l_idx}: {rv}")
                r_from_direct.append(list(rv))

        if r_from_groups is not None and r_from_direct is not None and r_from_groups != r_from_direct:
            raise ValueError(f"Rank {r_key} per_rank_layer_groups and per_rank_layer_expert_rows disagree")
        parsed_rows[r_idx] = r_from_groups if r_from_groups is not None else r_from_direct  # type: ignore[assignment]

    # Exact per-layer global token conservation across all 8 ranks!
    expected_global_routed_per_layer = len(dp_active_ranks) * window_tokens * topk
    for l_idx in range(num_moe_layers):
        layer_total = sum(sum(parsed_rows[r][l_idx]) for r in range(8))
        if layer_total != expected_global_routed_per_layer:
            raise ValueError(
                f"Global token conservation violated at MoE layer {l_idx}: "
                f"observed sum={layer_total} != expected {len(dp_active_ranks)}*{window_tokens}*{topk}={expected_global_routed_per_layer}"
            )
        # Also verify no single expert exceeds total active global rows in this layer
        max_rows_possible = len(dp_active_ranks) * window_tokens
        for r in range(8):
            for e_idx, cnt in enumerate(parsed_rows[r][l_idx]):
                if cnt > max_rows_possible:
                    raise ValueError(
                        f"Impossible per-expert count {cnt} > global active rows {max_rows_possible} "
                        f"at rank {r} layer {l_idx} expert {e_idx}"
                    )
    return parsed_rows, expected_global_routed_per_layer


P15_V1_EVIDENCE = 'historical_superseded_1r1w'


def validate_and_bound_w8_routing_receipt(
    receipt: dict[str, Any],
    *,
    hw: SiliconCapacitySpec | None = None,
    capture_evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate v1 routing and reproduce the historical 1R1W arithmetic.

    Validates cumulative `groups: int64[7]` monotonicity and exact per-layer
    global token conservation across all eight ranks. Legacy field names below
    retain their archived arithmetic for compatibility with v1 readers:
      L_HBM(x) = max_{r in 0..7} (B_common + sum_{l=3}^{77} B_expert(r, l, x) + B_other) / 4.0e12
      L_Cube(x) = max_{r in 0..7} T_Cube(r, x)
      L_inst(x) = max(L_HBM(x), L_Cube(x), L_Comm_BW)

    Expected JSON schema (`schema_version == "w8_routing_receipt_v1"`):
      - workload_id: str (e.g. "glm53_10t_e56_w8_8960" or "glm53_10t_e56_w8_255k")
      - dp_active_ranks: list[int] (subset of 0..7, e.g. [0,1,2,3,4,5,6,7])
      - window_tokens_per_rank: int (e.g. 8)
      - topk: int (16), experts_per_rank: int (7), num_moe_layers: int (75)
      - prefix_tokens: int (>= 2048, e.g. 8960 or 259840)
      - includes_lm_head: bool (True for Wave9+/P2/P4 graphs with in-graph lm_head)
      - per_rank_layer_groups: dict["0".."7", list[75 x list[7 int]]]  (inclusive cumulative `groups` from `glm53_b8_receive_fused`)
        AND/OR
      - per_rank_layer_expert_rows: dict["0".."7", list[75 x list[7 int]]] (non-negative per-expert row counts)
      - Optional same_window_observation: dict matching `ObservedHardwareRecord` fields (`label`, `measured_ms`, `workload_id`, `endpoint_id`, `provenance`)
    """
    from mk_sim.physical_audit import (
        _parse_10t_origin_graph,
        _read_w8_lm_head_spec,
    )

    hw = hw or SiliconCapacitySpec()
    if receipt.get("schema_version") != "w8_routing_receipt_v1":
        raise ValueError(f"Unsupported receipt schema_version: {receipt.get('schema_version')!r}")
    _validate_routing_flags(receipt)

    dp_active_ranks = receipt.get("dp_active_ranks")
    if (
        not isinstance(dp_active_ranks, list)
        or not dp_active_ranks
        or any((type(r) is not int or r < 0 or r >= 8) for r in dp_active_ranks)
        or len(set(dp_active_ranks)) != len(dp_active_ranks)
    ):
        raise ValueError(f"Invalid dp_active_ranks: {dp_active_ranks!r}")

    window_tokens = int(receipt.get("window_tokens_per_rank", 8))
    topk = int(receipt.get("topk", 16))
    experts_per_rank = int(receipt.get("experts_per_rank", 7))
    num_moe_layers = int(receipt.get("num_moe_layers", 75))
    prefix_tokens = int(receipt.get("prefix_tokens", 8960))
    includes_lm_head = receipt.get("includes_lm_head", True)
    if not isinstance(includes_lm_head, bool):
        raise ValueError("includes_lm_head must be a JSON boolean")
    workload_id = str(receipt.get("workload_id", ""))
    if not workload_id:
        raise ValueError("Receipt must specify non-empty workload_id")
    if window_tokens <= 0 or topk != 16 or experts_per_rank != 7 or num_moe_layers != 75:
        raise ValueError(
            f"Unsupported 10T E56 W8 geometry: W={window_tokens}, topk={topk}, E/rank={experts_per_rank}, L={num_moe_layers}"
        )
    if prefix_tokens < 2048:
        raise ValueError(f"prefix_tokens={prefix_tokens} < 2048 violates SFA topk=2048 invariant")

    parsed_rows, expected_global_routed_per_layer = _parse_and_validate_routing(
        receipt, dp_active_ranks, window_tokens, topk, experts_per_rank, num_moe_layers)

    # Exact 10T static weights & non-MoE FLOPs directly from archived 3,640-op graph + lm_head spec
    weights, _calls, flops_base, extra_weights, _extra_calls = _parse_10t_origin_graph(batch_rows=window_tokens)
    common_w_total = sum(weights.values()) + sum(extra_weights.values())
    lm_head_bytes, lm_head_dims, _lm_dtype, _lm_rel = _read_w8_lm_head_spec()
    lm_head_active_bytes = lm_head_bytes if includes_lm_head else 0
    lm_head_flops_bf16 = 2 * window_tokens * math.prod(lm_head_dims) if includes_lm_head else 0
    hbm_rate = Fraction(str(hw.hbm_bw_si_tbs)) * 10**9  # bytes per ms
    cube_rates = {name: Fraction(str(getattr(hw, f'cube_{name}_tflops'))) * 10**9
                  for name in ('fp4', 'fp8', 'bf16', 'fp32')}

    single_mat_mxfp4 = (6144 * 4096 // 2) + (6144 * 4096 // 32)  # 13,369,344 B
    per_expert_w13_w2_bytes = 3 * single_mat_mxfp4  # 40,108,032 B

    kda_state_min_rw = 2 * 59 * 1 * 64 * 128 * 128 * 4  # 494,927,872 B
    n_pool_keys = prefix_tokens // 4
    li_1x_shared_bytes = 19 * n_pool_keys * (128 + 4)
    sfa_1x_overlap_bytes = 19 * 2048 * 528
    b_other = kda_state_min_rw + li_1x_shared_bytes + sfa_1x_overlap_bytes + lm_head_active_bytes

    # Base non-MoE Cube time per active DP rank (using exact SiliconCapacitySpec peaks!)
    non_moe_flops = {key: int(value) for key, value in flops_base.items()}
    non_moe_flops["fp8"] = non_moe_flops.get("fp8", 0) + 19 * window_tokens * 32 * n_pool_keys * 128 * 2
    non_moe_flops["bf16"] = (
        non_moe_flops.get("bf16", 0)
        + 19 * window_tokens * 64 * 2048 * 1024 * 2
        + lm_head_flops_bf16
    )
    non_moe_cube_ms = sum(
        Fraction(fl) / cube_rates[dt] for dt, fl in non_moe_flops.items() if fl > 0
    )

    # Comm BW pigeonhole floor (>=2 remote owners per token for E56/Top16)
    comm_bw_bytes = num_moe_layers * window_tokens * (math.ceil(Fraction(topk, experts_per_rank)) - 1) * (3264 + 12288)
    comm_bw_ms = Fraction(comm_bw_bytes) / (Fraction(str(hw.hccs_unidir_gbs)) * 10**6)

    dp_active_set = set(dp_active_ranks)
    per_rank_summary: list[dict[str, Any]] = []
    for r in range(8):
        is_dp_active = r in dp_active_set
        active_per_layer = [sum(1 for cnt in parsed_rows[r][l] if cnt > 0) for l in range(num_moe_layers)]
        active_total = sum(active_per_layer)
        routed_tokens_total = sum(sum(parsed_rows[r][l]) for l in range(num_moe_layers))
        max_single_expert_rows = max(max(parsed_rows[r][l]) for l in range(num_moe_layers))
        b_expert = active_total * per_expert_w13_w2_bytes
        b_common_rank = (common_w_total + b_other) if is_dp_active else 0
        b_total = b_common_rank + b_expert
        hbm_ms = Fraction(b_total) / hbm_rate
        moe_fp4_flops = 6 * routed_tokens_total * 6144 * 4096
        moe_fp4_cube_ms = Fraction(moe_fp4_flops) / cube_rates['fp4']
        rank_cube_ms = (non_moe_cube_ms if is_dp_active else 0) + moe_fp4_cube_ms
        per_rank_summary.append(
            {
                "rank": r,
                "is_dp_active": is_dp_active,
                "active_layer_experts": active_total,
                "max_possible_layer_experts": num_moe_layers * experts_per_rank,
                "routed_tokens_total": routed_tokens_total,
                "max_single_expert_rows": max_single_expert_rows,
                "common_plus_other_bytes": b_common_rank,
                "expert_weight_bytes": b_expert,
                "total_mandatory_hbm_bytes": b_total,
                "hbm_floor_ms": hbm_ms,
                "cube_floor_ms": rank_cube_ms,
                "moe_fp4_cube_ms": moe_fp4_cube_ms,
            }
        )

    hottest_hbm_rank = max(per_rank_summary, key=lambda x: x["total_mandatory_hbm_bytes"])
    hottest_cube_rank = max(per_rank_summary, key=lambda x: x["cube_floor_ms"])
    l_hbm_ms = hottest_hbm_rank["hbm_floor_ms"]
    l_cube_ms = hottest_cube_rank["cube_floor_ms"]
    l_inst_ms = max(l_hbm_ms, l_cube_ms, comm_bw_ms)
    dominant = (
        "HBM_4TB_SI_instance_routing"
        if l_hbm_ms >= max(l_cube_ms, comm_bw_ms)
        else ("Cube_32AIC_instance_routing" if l_cube_ms >= comm_bw_ms else "Comm_BW_350GBs_SI")
    )

    # Exact unconditional pigeonhole baseline for this DP topology:
    # - When ALL 8 ranks are active DP ranks (verified on 116: owner=null), EVERY rank reads B_common+B_other,
    #   so max_r (B_common + B_other + B_expert(r,x)) >= B_common + B_other + 150 * B_1exp holds unconditionally!
    # - When <8 ranks are active DP ranks, A_semantic does NOT force idle DP ranks to read B_common+B_other,
    #   so an adversarial routing could place active experts on idle ranks -> unconditional floor is max(B_common+B_other, 150*B_1exp).
    pigeonhole_experts = math.ceil(Fraction(num_moe_layers * topk, 8))  # 150
    if len(dp_active_set) == 8:
        pigeonhole_bytes = common_w_total + pigeonhole_experts * per_expert_w13_w2_bytes + b_other
    else:
        pigeonhole_bytes = max(common_w_total + b_other, pigeonhole_experts * per_expert_w13_w2_bytes)
    l_pigeonhole_ms = Fraction(pigeonhole_bytes) / hbm_rate
    if l_inst_ms < l_pigeonhole_ms:
        raise AssertionError(
            f"Mathematical invariant broken: L_inst={float(l_inst_ms):.6f} ms < L_pigeonhole={float(l_pigeonhole_ms):.6f} ms"
        )
    if len(dp_active_set) == 8 and hottest_hbm_rank["active_layer_experts"] < pigeonhole_experts:
        raise AssertionError(
            f"8-DP pigeonhole violated: max active experts {hottest_hbm_rank['active_layer_experts']} < {pigeonhole_experts}"
        )

    # Restricted per-layer EP barrier scenario (NOT a strict lower bound: assumes zero cross-layer prefetch)
    per_layer_max_experts = sum(
        max(sum(1 for cnt in parsed_rows[r][l] if cnt > 0) for r in range(8))
        for l in range(num_moe_layers)
    )
    barrier_bytes = common_w_total + per_layer_max_experts * per_expert_w13_w2_bytes + b_other
    barrier_hbm_ms = Fraction(barrier_bytes) / hbm_rate

    ep_e1 = f"E1_full_graph_78L_{'with_lmhead' if includes_lm_head else 'backbone'}_{prefix_tokens}"
    ep_e3 = f"E3_8card_graph_device_p50_{prefix_tokens}"
    l_metric = TimedMetric(
        metric_id=f"p15_L_inst_{workload_id}",
        label=(
            f"P1.5 v1 历史 1R1W 算术参考 L_inst(x) "
            f"(最热 rank {hottest_hbm_rank['rank']}: {hottest_hbm_rank['active_layer_experts']}/525 活跃专家, SI 4.0 TB/s)"
        ),
        workload_id=workload_id,
        endpoint_id=ep_e1,
        value=float(l_inst_ms),
        unit="ms",
        stat_type="historical_reference",
        evidence_type=P15_V1_EVIDENCE,
        provenance=f"P1.5 routing receipt ({receipt.get('receipt_id', 'inline')})",
        contract_note=(
            f"8-rank 逐层全局守恒已校验 ({expected_global_routed_per_layer} 路由/层)；"
            "历史算术包括图外完整 KDA 状态写回。P4 实例证书采用 factors-only v2。"
        ),
    )

    same_window_comparison: dict[str, Any] | None = None
    obs = receipt.get("same_window_observation")
    identity_ok, observation_ok = _verify_routing_pair(receipt, capture_evidence, version=1)
    # v1 callers historically supplied a bare upper endpoint (including synthetic
    # tests). Keep that arithmetic, but do not certify it as a matched capture.
    legacy_bare = not any(field in receipt for field in ('gate_sequence', 'owners_observed', 'per_rank_graph_device_ms'))
    if obs is not None and (observation_ok or legacy_bare):
        measured = _positive_ms(obs['measured_ms'])
        obs_ep = str(obs["endpoint_id"])
        obs_metric = TimedMetric(
            metric_id=f"p15_U_{obs['label']}",
            label=str(obs["label"]),
            workload_id=str(obs["workload_id"]),
            endpoint_id=obs_ep,
            value=float(measured),
            unit="ms",
            stat_type=str(obs.get("stat_type", "measured_window")),
            evidence_type="measured_hardware",
            provenance=str(obs.get("provenance", "receipt")),
        )
        same_window_comparison = compare_same_endpoint(
            obs_metric,
            l_metric,
            allow_endpoint_inclusion=(ep_e1, ep_e3) if obs_ep == ep_e3 else None,
        )
        same_window_comparison.update({
            'ratio_exact': float(measured / l_inst_ms), 'ratio_ceil_2dp': ceil_2dp(measured / l_inst_ms),
            'signed_residual_exact': float(measured - l_inst_ms), 'bound_violation': measured < l_inst_ms,
            'capture_pairing': 'verified' if observation_ok else 'legacy_unverified',
            'evidence_type': P15_V1_EVIDENCE, 'certified_instance_speedup': None,
        })

    return {
        "schema_version": "w8_routing_receipt_v1",
        "workload_id": workload_id,
        "endpoint_id": ep_e1,
        "dp_active_ranks": dp_active_ranks,
        "window_tokens_per_rank": window_tokens,
        "prefix_tokens": prefix_tokens,
        "includes_lm_head": includes_lm_head,
        "conservation_verified_routed_per_layer": expected_global_routed_per_layer,
        'routing_conservation_verified': True,
        'capture_identity_verified': identity_ok,
        'observation_contract_verified': observation_ok,
        'status': P15_V1_EVIDENCE if observation_ok else 'unpaired',
        'evidence_type': P15_V1_EVIDENCE,
        'bound_violation': None,
        'same_window_U': float(_positive_ms(obs['measured_ms'])) if observation_ok else None,
        'certified_instance_speedup': None,
        "hottest_hbm_rank": hottest_hbm_rank["rank"],
        "hottest_hbm_active_experts": hottest_hbm_rank["active_layer_experts"],
        "hottest_cube_rank": hottest_cube_rank["rank"],
        "hottest_cube_routed_tokens": hottest_cube_rank["routed_tokens_total"],
        "L_unconditional_pigeonhole_ms": float(l_pigeonhole_ms),
        "L_HBM_instance_ms": float(l_hbm_ms),
        "L_Cube_instance_ms": float(l_cube_ms),
        "L_Comm_BW_ms": float(comm_bw_ms),
        "L_inst_ms": float(l_inst_ms),
        'L_inst_ms_fraction': {'numerator': l_inst_ms.numerator, 'denominator': l_inst_ms.denominator},
        "tightening_over_pigeonhole_ms": float(l_inst_ms - l_pigeonhole_ms),
        "dominant_term": dominant,
        "lower_bound_metric": l_metric.to_dict(),
        "same_window_comparison": same_window_comparison,
        "per_layer_barrier_restricted_scenario": {
            "evidence_type": "scenario_not_bound",
            "sum_l_max_r_active_experts": per_layer_max_experts,
            "total_hbm_bytes": barrier_bytes,
            "hbm_ms": float(barrier_hbm_ms),
            "caveat": "受限情景（假设零跨层权重预取），非严格物理下界",
        },
        "per_rank_summary": [{k: float(v) if isinstance(v, Fraction) else v for k, v in row.items()}
                             for row in per_rank_summary],
    }


def _positive_ms(value: Any) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, float, Fraction)):
        raise ValueError('Graph device duration must be a finite, positive number')
    try:
        time = Fraction(str(value))
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError('Graph device duration must be a finite, positive number') from exc
    if time <= 0:
        raise ValueError('Graph device duration must be a finite, positive number')
    return time


def _validate_routing_flags(receipt):
    for flag in ('routing_conservation_verified', 'capture_identity_verified', 'observation_contract_verified'):
        if flag in receipt and not isinstance(receipt[flag], bool):
            raise ValueError(f'{flag} must be a JSON boolean')


def _verify_routing_pair(receipt, external, *, version):
    """Bind routes and timings to independent capture records, never to self-attestation."""
    if external is None:
        return False, False
    fields = ['workload_id', 'dp_active_ranks', 'window_tokens_per_rank', 'prefix_tokens', 'includes_lm_head',
              'gate_sequence', 'owners_observed', 'per_rank_layer_groups']
    position_key = 'per_rank_start_positions' if version == 1 else 'start_position_by_rank'
    fields.append(position_key)
    if version == 2:
        fields.extend(('experiment_id', 'implementation_version', 'graph_id', 'capture_host', 'plan_sha256',
                       'source_manifest_sha256', 'graph_inventory_sha256', 'rank_set', 'request_ids_by_rank',
                       'lmhead_mode', 'kda_output_mode', 'numerical_contract', 'initial_residency_contract',
                       'topk', 'experts_per_rank', 'num_moe_layers'))
    for key in fields:
        if key not in external or receipt.get(key) != external[key]:
            raise ValueError(f'Routing capture identity mismatch: {key}')
    times = receipt.get('per_rank_graph_device_ms')
    observation = receipt.get('same_window_observation')
    if not times or observation is None:
        return True, False
    expected = external.get('per_rank_graph_device_ms')
    ranks = {str(x) for x in range(8)}
    if not expected:
        return True, False
    if (not isinstance(times, dict) or set(times) - ranks or set(expected) != ranks
            or any(_positive_ms(value) != _positive_ms(expected[r]) for r, value in times.items())):
        raise ValueError('Per-rank upper endpoint disagrees with raw matched timing')
    if set(times) != ranks:
        return True, False
    endpoint_key = 'endpoint_id' if version == 1 else 'endpoint'
    endpoint = f'E3_8card_graph_device_p50_{receipt["prefix_tokens"]}' if version == 1 else 'target_graph_device'
    if (observation.get(endpoint_key) != endpoint or observation.get('stat_type') != 'single_window_max_rank'
            or observation.get('workload_id') != receipt['workload_id']
            or _positive_ms(observation['measured_ms']) != max(map(_positive_ms, expected.values()))):
        raise ValueError('Observation does not match the same-window max-rank contract')
    return True, True


def validate_and_bound_w8_routing_receipt_v2(receipt, *, capture_evidence=None, hw=None, p9b_weights=None,
                                            capacities=None):
    """Validate a v2 receipt and certify only independently paired observations.

    ``capture_evidence`` is supplied by the archive reader, not by the receipt.
    P9-B's fixed ABI uses the audited origin weights and the factors-only main
    graph boundary. P4 uses the same factors-only policy. Its historical 1R1W
    ledger is available only through the legacy v1 compatibility interface.
    """
    if receipt.get('schema_version') != 'w8_routing_receipt_v2':
        raise ValueError('Expected w8_routing_receipt_v2')
    if type(receipt.get('gate_sequence')) is not int or receipt['gate_sequence'] < 0:
        raise ValueError('V2 gate_sequence must be a nonnegative integer')
    if type(receipt.get('graph_id')) is not int or receipt['graph_id'] <= 0:
        raise ValueError('V2 graph_id must be a positive integer')
    if not isinstance(receipt.get('includes_lm_head'), bool):
        raise ValueError('includes_lm_head must be a JSON boolean')
    _validate_routing_flags(receipt)
    geometry = ('window_tokens_per_rank', 'topk', 'experts_per_rank', 'num_moe_layers', 'prefix_tokens')
    for field in geometry:
        if type(receipt.get(field)) is not int:
            raise ValueError(f'V2 {field} must be a JSON integer')
    w, topk, experts_per_rank, layers, prefix = (receipt[f] for f in geometry)
    if (w, topk, experts_per_rank, layers) != (8, 16, 7, 75) or prefix < 2048:
        raise ValueError('V2 supports W8 E56 Top16, 75 MoE layers, and prefix >= 2048')
    rank_keys = {str(x) for x in range(8)}
    if any(receipt.get(key) != list(range(8)) or any(type(rank) is not int for rank in receipt[key])
           for key in ('rank_set', 'dp_active_ranks', 'owners_observed')):
        raise ValueError('V2 requires all eight active DP ranks and verified owners')
    positions, requests = receipt.get('start_position_by_rank'), receipt.get('request_ids_by_rank')
    if (not isinstance(positions, dict) or set(positions) != rank_keys
            or any(type(x) is not int or x <= 0 for x in positions.values()) or len(set(positions.values())) != 1
            or not isinstance(requests, dict) or set(requests) != rank_keys
            or any(not isinstance(v, str) or not v for v in requests.values()) or len(set(requests.values())) != 8):
        raise ValueError('V2 must identify eight distinct requests at one shared position')
    for field in ('experiment_id', 'implementation_version', 'capture_host', 'numerical_contract',
                  'initial_residency_contract', 'kda_output_mode'):
        if not isinstance(receipt.get(field), str) or not receipt[field].strip():
            raise ValueError(f'Missing v2 capture descriptor: {field}')
    for field in ('plan_sha256', 'source_manifest_sha256', 'graph_inventory_sha256'):
        if not isinstance(receipt.get(field), str) or not re.fullmatch('[0-9a-f]{64}', receipt[field]):
            raise ValueError(f'Invalid v2 digest: {field}')
    version = receipt['implementation_version']
    residency = receipt['initial_residency_contract']
    if (version, receipt.get('lmhead_mode'), receipt['kda_output_mode']) not in {
        ('P4 Full', 'full_bf16', 'factors_only'), ('P9-B', 'dp8_bf16_shard', 'factors_only'),
    } or not receipt['includes_lm_head'] or residency not in {'cold_weights', 'cold_weights_seed_li_sfa'}:
        raise ValueError('Unsupported v2 LMHead, KDA or residency contract')
    from mk_sim.a5_resource_theory import ResourceCapacity, capacity_bound_ns, build_kda_resource_ledger

    parsed, _ = _parse_and_validate_routing(receipt, receipt['dp_active_ranks'], w, topk, experts_per_rank, layers)
    experts = max(sum(n > 0 for layer in rank for n in layer) for rank in parsed.values())
    identity_ok, observation_ok = _verify_routing_pair(receipt, capture_evidence, version=2)
    if version == 'P4 Full':
        from mk_sim.physical_audit import _parse_10t_origin_graph, _read_w8_lm_head_spec

        weights, _, _, extra, _ = _parse_10t_origin_graph(batch_rows=w)
        common = sum(weights.values()) + sum(extra.values())
        head, _, _, head_origin = _read_w8_lm_head_spec()
        weight_basis = {'common': 'legacy BS4 bridge covering the shared 10T E56 weight roles', 'lmhead': head_origin}
    else:
        if p9b_weights is None or p9b_weights.get('origin_sha256') != receipt['graph_inventory_sha256']:
            raise ValueError('P9-B v2 requires the weight inventory for the matched graph digest')
        common = p9b_weights['common_bytes']
        head = p9b_weights['counts_by_category_bytes']['K17 local shard']
        weight_basis = {'common': p9b_weights['origin'], 'lmhead': p9b_weights['origin']}
    cold_seed_li_sfa = residency == 'cold_weights_seed_li_sfa'
    seed = build_kda_resource_ledger(cold_seed=cold_seed_li_sfa)['mandatory_seed_hbm_bytes']
    li = 19 * (prefix // 4) * 132 if cold_seed_li_sfa else 0
    sfa = 19 * 2048 * 528 if cold_seed_li_sfa else 0
    ledger = {'common_weights': common, 'lmhead_weights': head, 'routed_expert_weights': experts * 40_108_032,
              'kda_seed_read': seed, 'kda_full_state_write': 0, 'li_unique_pool_read': li, 'sfa_unique_kv_read': sfa}
    if capacities is None:
        declared = Fraction(str((hw or SiliconCapacitySpec()).hbm_bw_si_tbs)) * 10**12
        if declared.denominator != 1:
            raise ValueError('Declared HBM capacity must be integral in B/s')
        cap = ResourceCapacity('HBM', declared.numerator, 'B/s', 'rank', 'SKU_RATED_PEAK',
                               'SiliconCapacitySpec.hbm_bw_si_tbs', True, ('declared SKU peak',))
    else:
        if hw is not None:
            raise ValueError('Specify one source of v2 hardware capacity')
        cap = capacities.get('HBM')
    exact = capacity_bound_ns(sum(ledger.values()), cap, 'B', required=True, resource='HBM') / 10**6
    obs = receipt.get('same_window_observation')
    value = _positive_ms(obs['measured_ms']) if observation_ok else None
    return {'schema_version': receipt['schema_version'], 'routing_conservation_verified': True,
            'capture_identity_verified': identity_ok, 'observation_contract_verified': observation_ok,
            'status': 'paired' if observation_ok else 'unpaired', 'endpoint': 'target_graph_device',
            'stat_type': 'single_window_max_rank' if observation_ok else None,
            'L_inst_ms': float(exact), 'L_inst_ms_fraction': {'numerator': exact.numerator, 'denominator': exact.denominator},
            'same_window_U': float(value) if value is not None else None,
            'bound_violation': value < exact if value is not None else None,
            'signed_residual_ms': float(value - exact) if value is not None else None,
            'certified_instance_speedup': ceil_2dp(value / exact) if value is not None else None,
            'implementation_version': version, 'gate_sequence': receipt['gate_sequence'],
            'proof_status': 'CONDITIONAL', 'evidence_kind': 'CONDITIONAL_FACTORS_ONLY_HBM',
            'capacity_source': cap.source_ref, 'capacity_conditions': cap.conditions,
            'weight_basis': weight_basis, 'hbm_ledger_bytes': ledger,
            'residency_conditions': ('cold static weights', 'factors-only target graph',
                                     *(('cold KDA seed', 'cold LI pool', 'cold SFA minimum distinct KV rows')
                                       if cold_seed_li_sfa else ()))}


def load_p15_capture_evidence(cdir: Path):
    """Read archived routes, bound duration rows and provenance from original members."""
    from mk_sim.a5_resource_theory import _rank_timing_windows, _timing_rows, file_sha256

    path = cdir / 'p15-routing-receipts.tgz'
    if not path.is_file():
        return None
    with tarfile.open(path) as archive:
        env = json.load(archive.extractfile('diag/result/effective-env.json'))
        timing_text = archive.extractfile('diag/result/service-timing-lines.txt').read().decode()
        launch = archive.extractfile('execution/diag.log').read().decode()
        dumps = {step: {str(rank): json.load(archive.extractfile(f'routing-dumps/rank-{rank}-step-{step}.json'))
                        for rank in range(8)} for step in (8, 12, 16, 20)}
    windows = _rank_timing_windows(_timing_rows(timing_text.splitlines()), 'trial1', expected_windows=32)
    plan_sha = env['MK_GLM53_10T_OWNER_QUEUE_SHA256']
    plan = DS7_ROOT / 'ds7-116-wave7-applied-trace/frames' / 'wave7.plan'
    if file_sha256(plan) != plan_sha:
        raise ValueError('P1.5 capture has no matching archived P4 target plan')
    if env.get('DS7_W8_KDA_S0_DIRECT') != '1' or not env.get('DS7_W8_KDA_DIRECT_VA_REPLAY_REGISTRATION'):
        raise ValueError('P1.5 capture does not bind the S0 factors path and separate VA replay')
    host_match = re.search(r'^(\d+)_LOCAL_PYTHON=', launch, flags=re.MULTILINE)
    if not host_match:
        raise ValueError('Capture host tag missing in archived launcher log')
    host = 'npu-' + host_match[1]
    source_index = DS7_ROOT / 'ds7-116-p4-full-8card-evidence/p4-source-files.sha256'
    frame = next((plan.parent / 'mk-tile-maps').glob('origin-device0-*.json'))
    entries = {}
    for step, rows in dumps.items():
        positions = {key: item['start_pos'] for key, item in rows.items()}
        seqs = {item['gate_sequence'] for item in rows.values()}
        graph_ids = {item['graph_id'] for item in rows.values()}
        if len(set(positions.values())) != 1 or len(seqs) != 1 or len(graph_ids) != 1:
            raise ValueError(f'P1.5 capture epochs do not agree for step {step}')
        group = windows.get(next(iter(positions.values())), {})
        for key, item in rows.items():
            measured = group.get(int(key), {})
            if (item['rank'] != int(key) or item['p15_w8_step'] != step or item['count'] != 8 or len(item['groups']) != 75
                    or item['request_id'] != measured.get('request_id')
                    or _positive_ms(item['graph_device_ms']) != measured.get('ms')):
                raise ValueError(f'P1.5 physical route/timing mismatch at step {step}, rank {key}')
        entries[step] = {'experiment_id': Path(env['DS7_W8_DUMP_ROUTING_DIR']).parent.name,
                         'implementation_version': 'P4 Full', 'graph_id': next(iter(graph_ids)),
                         'capture_host': host, 'plan_sha256': plan_sha, 'source_manifest_sha256': file_sha256(source_index),
                         'graph_inventory_sha256': file_sha256(frame), 'rank_set': list(range(8)),
                         'gate_sequence': next(iter(seqs)), 'workload_id': f'glm53_10t_e56_w8_{min(windows) - 1}',
                         'dp_active_ranks': list(range(8)), 'window_tokens_per_rank': 8,
                         'prefix_tokens': min(windows) - 1, 'includes_lm_head': env['GLM53_MK_DSPARK_TARGET_HEAD'] == 'mk',
                         'owners_observed': sorted({item['owner'] for item in rows.values()}),
                         'per_rank_start_positions': positions, 'start_position_by_rank': positions,
                         'request_ids_by_rank': {key: item['request_id'] for key, item in rows.items()},
                         'per_rank_layer_groups': {key: item['groups'] for key, item in rows.items()},
                         'per_rank_graph_device_ms': {key: float(group[int(key)]['ms']) for key in rows},
                         'lmhead_mode': 'full_bf16', 'kda_output_mode': 'factors_only',
                         'topk': 16, 'experts_per_rank': 7, 'num_moe_layers': 75,
                         'numerical_contract': '10T E56 archived P4 dummy-weight graph',
                         'initial_residency_contract': 'cold_weights_seed_li_sfa'}
    return {'by_step': entries, 'capture_host': host, 'cloned_source_arm': env['DS7_SOURCE'],
            'owner_plan_sha256': plan_sha, 'tarball_sha256': file_sha256(path),
            'diag_overall_all_rank_p50_ms': float(median([r['ms'] for w in windows.values() for r in w.values()])),
            'diag_overall_per_step_max_rank_p50_ms': float(median([max(r['ms'] for r in w.values()) for w in windows.values()])),
            'graph_inventory_provenance': 'P4 compatible Wave7 origin, matched by the exact owner plan SHA256',
            'kda_boundary_provenance': 'diag/result/effective-env.json DS7_W8_KDA_S0_DIRECT=1 and separate VA replay registration',
            'source_manifest_provenance': 'P4 archived source-file manifest; no per-run binary build proof inferred'}


def load_and_prove_p15_116_captured_windows(
    capture_dir: Path | None = None,
    *,
    hw: SiliconCapacitySpec | None = None,
    v2_capacities=None,
) -> dict[str, Any] | None:
    """Report factors-only v2 for the four P4 windows and archive the v1 arithmetic."""
    cdir = capture_dir or (REPO_ROOT / "outputs/mk-sim-track1-20261210/p15-116-routing-capture")
    steps = (8, 12, 16, 20)
    paths = [cdir / f"w8_routing_receipt_step{s}.json" for s in steps]
    if not all(p.is_file() for p in paths):
        return None

    hw = hw or SiliconCapacitySpec()
    archive = load_p15_capture_evidence(cdir)
    windows: list[dict[str, Any]] = []
    historical = []
    for step, p in zip(steps, paths):
        rec = json.loads(p.read_text(encoding="utf-8"))
        trusted = archive['by_step'][step] if archive else None
        proof = validate_and_bound_w8_routing_receipt(rec, hw=hw, capture_evidence=trusted)
        v2 = None
        if trusted is not None:
            obs = rec.get('same_window_observation')
            v2 = {**trusted, **rec, 'schema_version': 'w8_routing_receipt_v2',
                  'same_window_observation': {**obs, 'endpoint': 'target_graph_device'} if obs else None}
            v2 = validate_and_bound_w8_routing_receipt_v2(
                v2, capture_evidence=trusted, hw=hw if v2_capacities is None else None, capacities=v2_capacities)
        # Empirical cross-check against W13_ADAPTIVE_SCHEDULE on these real 600 layer-rank vectors
        w13_short_hist: dict[int, int] = {}
        act_per_lr_hist: dict[int, int] = {}
        for r in range(8):
            for g in rec["per_rank_layer_groups"][str(r)]:
                rows = [g[0]] + [g[i] - g[i - 1] for i in range(1, 7)]
                sim = w13_adaptive_schedule_sim(rows)
                st = sim["short_tiles"]
                ae = sim["active_experts"]
                w13_short_hist[st] = w13_short_hist.get(st, 0) + 1
                act_per_lr_hist[ae] = act_per_lr_hist.get(ae, 0) + 1
        historical.append({
            'step': step, 'evidence_type': P15_V1_EVIDENCE, 'status': P15_V1_EVIDENCE,
            'certified_instance_speedup': None,
            'L_inst_ms': proof['L_inst_ms'], 'L_inst_ms_fraction': proof['L_inst_ms_fraction'],
            'L_pigeonhole_ms': proof['L_unconditional_pigeonhole_ms'],
            'L_HBM_instance_ms': proof['L_HBM_instance_ms'], 'L_Cube_instance_ms': proof['L_Cube_instance_ms'],
            'barrier_scenario_525_ms': proof['per_layer_barrier_restricted_scenario']['hbm_ms'],
        })
        current = v2 or {}
        windows.append(
            {
                "step": step,
                "gate_sequence": rec["gate_sequence"],
                "receipt_path": p.relative_to(REPO_ROOT).as_posix() if p.is_relative_to(REPO_ROOT) else p.as_posix(),
                "start_pos_all_ranks": sorted(set(rec["per_rank_start_positions"].values())),
                "conservation_routed_per_layer": proof["conservation_verified_routed_per_layer"],
                "per_rank_active_experts": [r["active_layer_experts"] for r in proof["per_rank_summary"]],
                "per_rank_routed_tokens": [r["routed_tokens_total"] for r in proof["per_rank_summary"]],
                "global_max_single_expert_rows": max(r["max_single_expert_rows"] for r in proof["per_rank_summary"]),
                "hottest_hbm_rank": proof["hottest_hbm_rank"],
                "hottest_hbm_active_experts": proof["hottest_hbm_active_experts"],
                "hottest_cube_rank": proof["hottest_cube_rank"],
                "hottest_cube_routed_tokens": proof["hottest_cube_routed_tokens"],
                'L_inst_ms': current.get('L_inst_ms'),
                'same_window_U_max_rank_ms': current.get('same_window_U'),
                'same_window_ratio_ceil_2dp': current.get('certified_instance_speedup'),
                'certified_instance_speedup': current.get('certified_instance_speedup'),
                'bound_violation': current.get('bound_violation'),
                'status': current.get('status', 'unpaired'),
                'routing_conservation_verified': proof['routing_conservation_verified'],
                'capture_identity_verified': current.get('capture_identity_verified', False),
                'observation_contract_verified': current.get('observation_contract_verified', False),
                'v2_proof': v2,
                "w13_adaptive_short_tiles_hist": {str(k): v for k, v in sorted(w13_short_hist.items())},
                "active_experts_per_layer_rank_hist": {str(k): v for k, v in sorted(act_per_lr_hist.items())},
            }
        )

    l_vals = [w['L_inst_ms'] for w in windows if w['L_inst_ms'] is not None]
    u_vals = [w["same_window_U_max_rank_ms"] for w in windows if w["same_window_U_max_rank_ms"] is not None]
    ratios = [w["same_window_ratio_ceil_2dp"] for w in windows if w["same_window_ratio_ceil_2dp"] is not None]
    historical_l = [w['L_inst_ms'] for w in historical]
    p4_path = DS7_ROOT / 'ds7-116-p4-full-8card-evidence/summary.json'
    p4_baseline = json.loads(p4_path.read_bytes())['diag']['trial1_traces_ms']['graph_device']['p50_ms'] if archive else None
    return {
        **{key: value for key, value in (archive or {}).items() if key != 'by_step'},
        'timing_pollution_delta_vs_archived_p4_ms': round(archive['diag_overall_all_rank_p50_ms'] - p4_baseline, 4) if archive else None,
        'schema_version': 'w8_routing_receipt_v2',
        "windows_proven_count": sum(w['status'] == 'paired' for w in windows),
        "all_300_layers_conservation_exact_1024": all(w["conservation_routed_per_layer"] == 1024 for w in windows),
        "any_bound_violation": any(w["bound_violation"] for w in windows) if u_vals else None,
        "L_inst_range_ms": [round(min(l_vals), 6), round(max(l_vals), 6)] if l_vals else None,
        "U_same_window_range_ms": [round(min(u_vals), 4), round(max(u_vals), 4)] if u_vals else None,
        "ceiling_ratio_ceil_2dp_range": [min(ratios), max(ratios)] if ratios else None,
        "contract_scope_caveat": (
            "P4 Full factors-only v2 证书适用于 npu-116 的 8,960 前缀、10T dummy-weight、DP8 短窗及声明的冷驻留条件。"
            "路由数据来自该负载，255K 长窗的实测上界仍为空。"
        ),
        "windows": windows,
        'historical_1R1W_archive': {
            'evidence_type': P15_V1_EVIDENCE, 'status': P15_V1_EVIDENCE,
            'certified_instance_speedup': None,
            'L_inst_range_ms': [round(min(historical_l), 6), round(max(historical_l), 6)],
            'windows': historical,
        },
    }


def build_p15_routing_audit_and_spec(
    *,
    inspect_wave7_trace: bool = True,
    hw: SiliconCapacitySpec | None = None,
) -> dict[str, Any]:
    """Assemble the complete P1.5 archive audit verdict, non-identifiability theorem, capture spec, and real 116 proofs."""
    from mk_sim.physical_audit import (
        _parse_10t_origin_graph,
        _read_w8_lm_head_spec,
    )

    hw = hw or SiliconCapacitySpec()
    non_id_proof = prove_w13_adaptive_non_identifiability(inspect_wave7_trace=inspect_wave7_trace)
    captured_116 = load_and_prove_p15_116_captured_windows(hw=hw)

    weights, _calls, _flops, extra_weights, _ec = _parse_10t_origin_graph(batch_rows=8)
    common_w = sum(weights.values()) + sum(extra_weights.values())
    lm_head_bytes, _dims, _dt, _rel = _read_w8_lm_head_spec()
    per_exp = 3 * ((6144 * 4096 // 2) + (6144 * 4096 // 32))
    other_8k = 2 * 59 * 64 * 128 * 128 * 4 + 19 * (8960 // 4) * 132 + 19 * 2048 * 528 + lm_head_bytes
    other_255k = 2 * 59 * 64 * 128 * 128 * 4 + 19 * (259840 // 4) * 132 + 19 * 2048 * 528 + lm_head_bytes

    def _env_row(label: str, experts: int, note: str) -> dict[str, Any]:
        b_8k = common_w + experts * per_exp + other_8k
        b_255k = common_w + experts * per_exp + other_255k
        rate = Fraction(str(hw.hbm_bw_si_tbs)) * 10**9
        l_8k = Fraction(b_8k) / rate
        l_255k = Fraction(b_255k) / rate
        return {
            "label": label,
            "active_layer_experts": experts,
            "hbm_8960_ms": float(round(l_8k, 6)),
            "hbm_255k_ms": float(round(l_255k, 6)),
            "p2_exact_30633_ratio_ceil_8960": ceil_2dp(Fraction('30.633') / l_8k),
            "p4_full_30750_ratio_ceil_8960": ceil_2dp(Fraction('30.750') / l_8k),
            'evidence_type': P15_V1_EVIDENCE,
            'certified_instance_speedup': None,
            "note": note,
        }

    return {
        "status": (
            "P15_CLOSED_4_SAME_WINDOW_116_RECEIPTS_PROVEN"
            if captured_116 is not None and all(w['status'] == 'paired' for w in captured_116['windows'])
            else "ARCHIVE_AUDIT_COMPLETE_CAPTURE_SPEC_READY"
        ),
        "archived_w8_routing_found": False,
        "live_116_p15_capture_completed": captured_116 is not None,
        "live_116_p15_proven_windows": captured_116,
        "archives_audited": {
            "tarballs_scanned": 88,
            "w8_evidence_dirs": [
                ".glm53-integration/mk-dspark-118/ds7-116-wave7-applied-trace",
                ".glm53-integration/mk-dspark-118/ds7-116-p2-evidence",
                ".glm53-integration/mk-dspark-118/ds7-116-p4-full-8card-evidence",
                "outputs/dspark/116-wave9abcd-20261209/{d2,measure-fix1,measure-p3}-unpacked",
            ],
            "note": (
                "All 88 tarballs and unpacked W8 directories contain hardware timing, structural graph metadata, "
                "and token acceptance receipts only; zero W8 routing tensor dumps (`topk_ids` / `groups` / `expert_counts`). "
                "Archived routing dumps (`natural-expert-counts.json`, `bs4-route-rank-*.pt`) are all BS4, not W8."
            ),
        },
        "dp8_concurrency_verified": {
            "all_8_dp_ranks_active": True,
            "owner_field_in_capture_json": None,
            "global_rows_per_layer": 64,
            "global_routed_assignments_per_layer": 1024,
            "uniform_expected_active_experts_8dp_64row": 525,
            "uniform_expected_active_experts_1dp_8row": 489,
            "evidence": [
                "ds7-116-wave7-applied-trace/frames/result/profile-sample.json (8 concurrent dp_rank 0..7 requests)",
                "ds7-116-p4-full-8card-evidence/summary.json & measure-receipts.tgz",
                "examples/models/glm_5_3_flash/decode_255k/acceptance/bench_glm53_service.py#L99-L107",
            ],
        },
        "w13_adaptive_non_identifiability_proof": non_id_proof,
        "reference_tightening_envelope_not_measured_x": [
            _env_row("150 专家的历史鸽巢算术参考", 150, "活跃专家数来自鸽巢原理，HBM 算术沿用历史 1R1W 口径"),
            _env_row("1-DP 8 行均匀期望参考 (情景)", 489, "仅 1 DP rank 活跃的均匀期望，非严格界"),
            _env_row("BS4 自然路由最热卡参考 (情景)", 496, "BS4 32 行/层 seq=516 最热 rank 4/6，仅作量级参照"),
            _env_row("8-DP 64 行并发满饱和上包络 (情景)", 525, "真实 8-DP 并发均匀期望即达 525.00/525；等待 116 groups 回执确认真实 E_r(x)"),
        ],
        "zero_overhead_capture_hook_spec": {
            "target_tensor": "groups: torch.int64[7] per MoE layer (output[2] of glm53_b8_receive_fused, inclusive cumulative local row counts)",
            "retained_gm_bytes_per_rank": 75 * 7 * 8,
            "extra_ops_inside_graph_run": 0,
            "extra_syncs_inside_timed_window": 0,
            "exact_hook_points_readonly_ref": [
                {
                    "step": "1. Capture-time GM retention (0 extra kernels)",
                    "file": ".glm53-integration/mk-dspark-118/examples/models/glm_5_3_flash/decode_255k/overlay/ep8_model_moe.py",
                    "lines": "L278-L285",
                    "action": "In E56WindowMoE._segment right after dispatch, call self.capture.retain_output(groups) (4,200 B/rank across 75 layers) and store self._captured_groups[slot] = groups.",
                },
                {
                    "step": "2. Expose retained handles on BS1WindowGraph",
                    "file": ".glm53-integration/mk-dspark-118/examples/models/glm_5_3_flash/decode_255k/overlay/glm53_bs1_window.py",
                    "lines": "L942-L978",
                    "action": "Expose self.moe_groups = tuple(captured_groups[0..74]) alongside self.ids; zero runtime overhead during graph.run().",
                },
                {
                    "step": "3. Post-window D2H readback outside graph_events[0..1]",
                    "file": ".glm53-integration/mk-dspark-118/examples/models/glm_5_3_flash/decode_255k/overlay/glm53_mk_ep.py",
                    "lines": "L2049-L2066 (sync path) or L1463-L1469 (_finish_deferred_w8_complete async path)",
                    "action": "Gated by opt-in env var (e.g. DS7_W8_DUMP_ROUTING_STEP=<k>) AFTER torch.npu.synchronize() and outside timed clock_row, D2H-copy [g.cpu().tolist() for g in graph.moe_groups] (4.2 KB/rank) and emit schema w8_routing_receipt_v1.",
                },
            ],
            "offline_ingestor_cli": "python simulator/mk-sim/run_tile_dag_validation.py --w8-routing-receipt <path/to/w8_routing_receipt.json>",
        },
    }

