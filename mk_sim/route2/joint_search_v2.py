"""Route 2 Joint Search V2 — large-pool screening, 2nd-order pairwise surrogate,
two-level outer-topology / inner-L0-L1 separation, and fair ROI_reopt ranking.

Pure standard-library incremental extension of `mk_sim.route2.joint_search`.
All reported latencies in catalog mode are modeled CPU simulations.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
import operator
import random
from time import perf_counter
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .unified_ir import (
    Catalog,
    Choice,
    Dimensions,
    HardwareCapabilityManifest,
    NumericalContract,
    Policy,
    screen_batch,
)


# ---------------------------------------------------------------------------
# Two-Level Decoupled Search Space: Outer Topology vs Inner L0/L1 Schedule
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OuterCandidate:
    """Discrete outer-loop topology, rewrite, tiling, attention, and quant candidate."""

    attention_mode: str = "vf"        # "vf", "sp2", "sp4", "sp8", "sp16", "mla", "kda"
    sw: int = 128                     # vector strip / SiLU worker width (32, 64, 128, 256)
    fusion: bool = True               # GateUp / QKV horizontal fusion
    panels: int = 1                   # panel tiling multiplier (1, 2)
    split_k: int = 1                  # GEMM K-split (1, 2, 4)
    split_s: int = 1                  # Attention seq split (1, 2, 4, 8, 16)
    layout: str = "PanelNZ"           # "PanelNZ", "ND", "StridedCarrier"
    quant_mode: str = "bf16"          # "bf16", "fp8_e4m3", "mxfp4_e2m1"
    comm_chunk: int = 1               # Collective / comm chunking factor (1, 2, 4, 8)
    rewrite_rules: Tuple[str, ...] = ()
    rewrite_gain_us: float = 0.0
    eliminated_gm_bytes: int = 0
    legality_ok: bool = True
    ub_peak_bytes: int = 0
    l1_peak_bytes: int = 0
    tag: str = ""

    def __post_init__(self) -> None:
        if self.sw < 1 or self.panels < 1 or self.split_k < 1 or self.split_s < 1 or self.comm_chunk < 1:
            raise ValueError(f"invalid positive tile/chunk parameter in {self!r}")
        if self.layout not in ("PanelNZ", "ND", "StridedCarrier"):
            raise ValueError(f"unsupported layout {self.layout!r}")
        if self.quant_mode not in ("bf16", "fp8_e4m3", "mxfp4_e2m1"):
            raise ValueError(f"unsupported quant_mode {self.quant_mode!r}")

    def canonical_key(self) -> Tuple[Any, ...]:
        return (
            self.attention_mode,
            self.sw,
            self.fusion,
            self.panels,
            self.split_k,
            self.split_s,
            self.layout,
            self.quant_mode,
            self.comm_chunk,
            self.rewrite_rules,
        )

    def to_choice(self, inner: "InnerScheduleConfig") -> Choice:
        """Project `(OuterCandidate, InnerScheduleConfig)` into a Route2 `Choice`."""
        mapped_layout = "PanelNZ" if self.layout == "StridedCarrier" else self.layout
        policy: Optional[Policy] = None
        if inner.tight_cap > 0 or inner.tight_hi_w > 0:
            policy = Policy(
                cap=inner.cap,
                min_w=8,
                tight_cap=inner.tight_cap,
                tight_hi_w=inner.tight_hi_w,
            )
        return Choice(
            fusion=self.fusion,
            panels=self.panels,
            split_k=self.split_k,
            split_s=self.split_s,
            layout=mapped_layout,
            cap=inner.cap,
            placement=inner.placement,
            queue=inner.queue,
            event_fusion=inner.event_fusion,
            policy=policy,
            sw=self.sw,
        )

    @classmethod
    def from_rewrite_result(
        cls,
        result: Any,
        *,
        base: Optional["OuterCandidate"] = None,
        rule_chain: Optional[Sequence[str]] = None,
    ) -> "OuterCandidate":
        """Build an OuterCandidate directly from a `mk_sim.layout_rewrites.RewriteResult`."""
        proto = base or cls()
        applied_rules: Tuple[str, ...]
        if rule_chain is not None:
            applied_rules = tuple(rule_chain)
        else:
            applied_rules = proto.rewrite_rules + ((result.rule_name,) if result.applied else ())

        has_strided = any(
            edge.carrier.layout == "strided_view"
            for edge in result.after_graph.edges.values()
        )
        quant_dtypes = {edge.quant.dtype for edge in result.after_graph.edges.values()}
        quant_mode = proto.quant_mode
        if "mxfp4_e2m1" in quant_dtypes:
            quant_mode = "mxfp4_e2m1"
        elif "fp8_e4m3" in quant_dtypes:
            quant_mode = "fp8_e4m3"

        layout = "StridedCarrier" if has_strided else proto.layout
        return replace(
            proto,
            layout=layout,
            quant_mode=quant_mode,
            rewrite_rules=applied_rules,
            rewrite_gain_us=float(result.estimated_scissor_gain_us),
            eliminated_gm_bytes=int(result.eliminated_gm_bytes),
            legality_ok=bool(result.legality_ok),
            ub_peak_bytes=int(result.ub_peak_bytes),
            l1_peak_bytes=int(result.l1_peak_bytes),
            tag="+".join(applied_rules) if applied_rules else (proto.tag or "baseline"),
        )


@dataclass(frozen=True)
class InnerScheduleConfig:
    """Inner-loop L0/L1 queue, placement, and CounterCap schedule parameters."""

    queue: str = "latency"            # "latency", "bw", "counter", "locality", "rw_phase"
    placement: int = 0                # 0, 1, 2, 3
    cap: int = 64                     # CounterCap group cap (64, 32, 16, 8, 4)
    tight_cap: int = 0                # Secondary tight cap (0=off, 4, 8, 12)
    tight_hi_w: int = 0               # Consumer-width threshold for tight_cap (0, 16, 32)
    event_fusion: bool = True
    use_rw_phase_move: bool = False

    def __post_init__(self) -> None:
        if self.queue not in ("latency", "bw", "counter", "locality", "rw_phase"):
            raise ValueError(f"unsupported queue policy {self.queue!r}")
        if self.placement < 0 or self.cap < 0 or self.tight_cap < 0 or self.tight_hi_w < 0:
            raise ValueError(f"invalid negative inner schedule field in {self!r}")

    def canonical_key(self) -> Tuple[Any, ...]:
        return (
            self.queue,
            self.placement,
            self.cap,
            self.tight_cap,
            self.tight_hi_w,
            self.event_fusion,
            self.use_rw_phase_move,
        )


@dataclass(frozen=True)
class JointCandidate:
    """Explicit pairing of an outer topology candidate with an inner L0/L1 schedule."""

    outer: OuterCandidate
    inner: InnerScheduleConfig

    def canonical_key(self) -> Tuple[Any, ...]:
        return (self.outer.canonical_key(), self.inner.canonical_key())


@dataclass(frozen=True)
class EvaluationRecord:
    """Single full evaluation outcome of a `(OuterCandidate, InnerScheduleConfig)` pair."""

    outer: OuterCandidate
    inner: InnerScheduleConfig
    us: float
    analytic_us: float
    traffic: int = 0
    peak_ub: int = 0
    peak_l1: int = 0
    stage: str = "eval"
    rw_swaps: int = 0
    extra: Tuple[Tuple[str, Any], ...] = ()
    evidence_tier: str = "PHYSICAL_L1"


@dataclass(frozen=True)
class ReoptROIRecord:
    """Fair ROI_reopt record comparing re-optimized baseline vs re-optimized candidate.

    `raw_gain_us   = baseline_raw_us   - candidate_raw_us`
    `reopt_gain_us = baseline_reopt_us - candidate_reopt_us`
    `roi_reopt_us  = reopt_gain_us`
    """

    candidate: OuterCandidate
    baseline_raw_us: float
    candidate_raw_us: float
    raw_gain_us: float
    baseline_reopt_us: float
    candidate_reopt_us: float
    reopt_gain_us: float
    roi_reopt_us: float
    baseline_inner_raw: InnerScheduleConfig
    baseline_inner_reopt: InnerScheduleConfig
    candidate_inner_raw: InnerScheduleConfig
    candidate_inner_reopt: InnerScheduleConfig
    pseudo_gain_flagged: bool
    pseudo_gain_us: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate": asdict(self.candidate),
            "baseline_raw_us": round(self.baseline_raw_us, 6),
            "candidate_raw_us": round(self.candidate_raw_us, 6),
            "raw_gain_us": round(self.raw_gain_us, 6),
            "baseline_reopt_us": round(self.baseline_reopt_us, 6),
            "candidate_reopt_us": round(self.candidate_reopt_us, 6),
            "reopt_gain_us": round(self.reopt_gain_us, 6),
            "roi_reopt_us": round(self.roi_reopt_us, 6),
            "baseline_inner_raw": asdict(self.baseline_inner_raw),
            "baseline_inner_reopt": asdict(self.baseline_inner_reopt),
            "candidate_inner_raw": asdict(self.candidate_inner_raw),
            "candidate_inner_reopt": asdict(self.candidate_inner_reopt),
            "pseudo_gain_flagged": self.pseudo_gain_flagged,
            "pseudo_gain_us": round(self.pseudo_gain_us, 6),
        }


# ---------------------------------------------------------------------------
# Feature Extraction & 2nd-Order Pairwise Interaction Ridge Surrogate
# ---------------------------------------------------------------------------


FIRST_ORDER_FEATURE_NAMES: Tuple[str, ...] = (
    "bias",
    "is_sp16",
    "is_sp_mid",
    "is_vf",
    "is_mla_kda",
    "sw_norm",
    "is_sw64_low",
    "fusion",
    "panels_norm",
    "split_k_log",
    "split_s_log",
    "layout_nd",
    "layout_strided",
    "quant_fp8",
    "quant_mxfp4",
    "comm_chunk_log",
    "inv_cap",
    "tight_cap_active",
    "tight_cap_ratio",
    "placement_norm",
    "event_fusion",
    "queue_counter",
    "queue_bw",
    "queue_locality",
    "queue_rw_phase",
    "rewrite_count",
    "rewrite_gain_scaled",
)

# Explicit pairwise interaction indices (into FIRST_ORDER_FEATURE_NAMES) + semantic names.
# Chosen to cover known hardware-physics interactions:
#   - attention_mode x sw         (e.g., Qwen SP16 x sw64 negative interaction)
#   - cap x tight_cap             (two-tier CounterCap wake vs publisher saturation)
#   - tile_split x comm_chunk     (split_k / split_s / panels x comm chunking)
#   - split_k x split_s           (joint cube/vector wave pressure)
#   - fusion x layout / sw        (QKV / GateUp merge x strided/ND layout & strip width)
#   - quant_mode x layout / rw    (FP8/MXFP4 scale overhead x StridedCarrier / rewrites)
#   - cap x attention / queue     (CounterCap fan-out under SP16 / counter queue)
PAIRWISE_INTERACTION_SPECS: Tuple[Tuple[str, str, str], ...] = (
    ("attention_sp16__x__sw64_low", "is_sp16", "is_sw64_low"),
    ("attention_sp16__x__sw_norm", "is_sp16", "sw_norm"),
    ("attention_split_s__x__sw64_low", "split_s_log", "is_sw64_low"),
    ("attention_vf__x__sw64_low", "is_vf", "is_sw64_low"),
    ("cap__x__tight_cap_active", "inv_cap", "tight_cap_active"),
    ("cap__x__tight_cap_ratio", "inv_cap", "tight_cap_ratio"),
    ("split_k__x__comm_chunk", "split_k_log", "comm_chunk_log"),
    ("split_s__x__comm_chunk", "split_s_log", "comm_chunk_log"),
    ("panels__x__comm_chunk", "panels_norm", "comm_chunk_log"),
    ("split_k__x__split_s", "split_k_log", "split_s_log"),
    ("fusion__x__layout_nd", "fusion", "layout_nd"),
    ("fusion__x__layout_strided", "fusion", "layout_strided"),
    ("fusion__x__sw64_low", "fusion", "is_sw64_low"),
    ("quant_fp8__x__layout_strided", "quant_fp8", "layout_strided"),
    ("quant_mxfp4__x__layout_strided", "quant_mxfp4", "layout_strided"),
    ("quant_fp8__x__layout_nd", "quant_fp8", "layout_nd"),
    ("cap__x__attention_sp16", "inv_cap", "is_sp16"),
    ("cap__x__split_s", "inv_cap", "split_s_log"),
    ("cap__x__queue_counter", "inv_cap", "queue_counter"),
    ("cap__x__queue_bw", "inv_cap", "queue_bw"),
    ("rewrite__x__quant_fp8", "rewrite_count", "quant_fp8"),
    ("rewrite__x__quant_mxfp4", "rewrite_count", "quant_mxfp4"),
    ("rewrite__x__fusion", "rewrite_count", "fusion"),
)

_FIRST_ORDER_INDEX: Dict[str, int] = {name: i for i, name in enumerate(FIRST_ORDER_FEATURE_NAMES)}
_PAIRWISE_INDEX_PAIRS: Tuple[Tuple[int, int], ...] = tuple(
    (_FIRST_ORDER_INDEX[a], _FIRST_ORDER_INDEX[b]) for _, a, b in PAIRWISE_INTERACTION_SPECS
)
SECOND_ORDER_FEATURE_NAMES: Tuple[str, ...] = FIRST_ORDER_FEATURE_NAMES + tuple(
    name for name, _, _ in PAIRWISE_INTERACTION_SPECS
)


def extract_features(
    outer: OuterCandidate,
    inner: InnerScheduleConfig,
    *,
    order: int = 2,
) -> Tuple[float, ...]:
    """Extract normalized 1st-order or 2nd-order pairwise interaction feature vector."""
    if order not in (1, 2):
        raise ValueError(f"order must be 1 or 2, got {order!r}")

    is_sp16 = 1.0 if (outer.attention_mode == "sp16" or outer.split_s >= 16) else 0.0
    is_sp_mid = 1.0 if (1 < outer.split_s < 16) else 0.0
    is_vf = 1.0 if (outer.attention_mode == "vf" and outer.split_s == 1) else 0.0
    is_mla_kda = 1.0 if outer.attention_mode in ("mla", "kda") else 0.0
    sw_norm = outer.sw / 128.0
    is_sw64_low = 1.0 if outer.sw <= 64 else 0.0
    fusion = 1.0 if outer.fusion else 0.0
    panels_norm = float(outer.panels - 1)
    split_k_log = math.log2(outer.split_k) / 2.0
    split_s_log = math.log2(outer.split_s) / 4.0
    layout_nd = 1.0 if outer.layout == "ND" else 0.0
    layout_strided = 1.0 if outer.layout == "StridedCarrier" else 0.0
    quant_fp8 = 1.0 if outer.quant_mode == "fp8_e4m3" else 0.0
    quant_mxfp4 = 1.0 if outer.quant_mode == "mxfp4_e2m1" else 0.0
    comm_chunk_log = math.log2(outer.comm_chunk) / 3.0
    inv_cap = (4.0 / inner.cap) if inner.cap > 0 else 0.0
    tight_cap_active = 1.0 if inner.tight_cap > 0 else 0.0
    tight_cap_ratio = (inner.tight_cap / inner.cap) if (inner.cap > 0 and inner.tight_cap > 0) else 0.0
    placement_norm = inner.placement / 3.0
    event_fusion = 1.0 if inner.event_fusion else 0.0
    q_counter = 1.0 if inner.queue == "counter" else 0.0
    q_bw = 1.0 if inner.queue == "bw" else 0.0
    q_locality = 1.0 if inner.queue == "locality" else 0.0
    q_rw = 1.0 if inner.queue == "rw_phase" else 0.0
    rw_cnt = min(len(outer.rewrite_rules), 4) / 4.0
    rw_gain = outer.rewrite_gain_us / 100.0

    base = (
        1.0,
        is_sp16,
        is_sp_mid,
        is_vf,
        is_mla_kda,
        sw_norm,
        is_sw64_low,
        fusion,
        panels_norm,
        split_k_log,
        split_s_log,
        layout_nd,
        layout_strided,
        quant_fp8,
        quant_mxfp4,
        comm_chunk_log,
        inv_cap,
        tight_cap_active,
        tight_cap_ratio,
        placement_norm,
        event_fusion,
        q_counter,
        q_bw,
        q_locality,
        q_rw,
        rw_cnt,
        rw_gain,
    )
    if order == 1:
        return base
    return base + tuple(base[i] * base[j] for i, j in _PAIRWISE_INDEX_PAIRS)


class PairwiseRidgeSurrogate:
    """Incremental 1st/2nd-order pairwise interaction Ridge regression (pure stdlib).

    Maintains the exact ridge solution:
        beta = (X^T X + lam * I)^(-1) X^T y
    via Sherman-Morrison recursive least squares (RLS), with O(d^2) updates
    and O(d) predictions (zero numpy dependency).
    """

    def __init__(
        self,
        *,
        order: int = 2,
        ridge_lambda: float = 0.5,
        feature_names: Optional[Sequence[str]] = None,
    ) -> None:
        if order not in (1, 2):
            raise ValueError(f"order must be 1 or 2, got {order!r}")
        if ridge_lambda <= 0.0:
            raise ValueError(f"ridge_lambda must be > 0, got {ridge_lambda!r}")
        self.order = order
        self.ridge_lambda = float(ridge_lambda)
        if feature_names is not None:
            self.feature_names = tuple(feature_names)
        else:
            self.feature_names = SECOND_ORDER_FEATURE_NAMES if order == 2 else FIRST_ORDER_FEATURE_NAMES
        self.dim = len(self.feature_names)
        self.beta: List[float] = [0.0] * self.dim
        inv_lam = 1.0 / self.ridge_lambda
        self.inv: List[List[float]] = [
            [inv_lam if i == j else 0.0 for j in range(self.dim)] for i in range(self.dim)
        ]
        self.observations: int = 0
        self._sq_err_sum: float = 0.0

    def featurize(self, outer: OuterCandidate, inner: InnerScheduleConfig) -> Tuple[float, ...]:
        return extract_features(outer, inner, order=self.order)

    def predict_vec(self, x: Sequence[float]) -> float:
        return sum(map(operator.mul, self.beta, x))

    def predict(self, outer: OuterCandidate, inner: InnerScheduleConfig) -> float:
        return self.predict_vec(self.featurize(outer, inner))

    def predict_batch_vecs(self, xs: Sequence[Sequence[float]]) -> List[float]:
        beta = self.beta
        mul = operator.mul
        return [sum(map(mul, beta, x)) for x in xs]

    def predict_uncertainty_vec(self, x: Sequence[float]) -> float:
        """Posterior ridge standard-deviation proxy sqrt(x^T (X^T X + lam I)^-1 x)."""
        inv = self.inv
        mul = operator.mul
        quad = 0.0
        for xi, row in zip(x, inv):
            if xi:
                quad += xi * sum(map(mul, row, x))
        return math.sqrt(max(0.0, quad))

    def add_vec(self, x: Sequence[float], y: float) -> float:
        """Incrementally update beta and P = (X^T X + lam I)^-1. Returns pre-update residual."""
        if len(x) != self.dim:
            raise ValueError(f"feature dim mismatch: expected {self.dim}, got {len(x)}")
        inv = self.inv
        beta = self.beta
        mul = operator.mul

        # Compute P x, skipping zero entries in x for speed.
        nz = [(j, xj) for j, xj in enumerate(x) if xj != 0.0]
        ax = [0.0] * self.dim
        for i in range(self.dim):
            row = inv[i]
            s = 0.0
            for j, xj in nz:
                s += row[j] * xj
            ax[i] = s

        den = 1.0 + sum(map(mul, ax, x))
        pred = sum(map(mul, beta, x))
        residual = y - pred
        scale = residual / den
        inv_den = 1.0 / den

        for i in range(self.dim):
            ai = ax[i]
            if ai == 0.0:
                continue
            beta[i] += ai * scale
            row = inv[i]
            ai_scaled = ai * inv_den
            for j in range(self.dim):
                aj = ax[j]
                if aj != 0.0:
                    row[j] -= ai_scaled * aj

        self.observations += 1
        self._sq_err_sum += residual * residual
        return residual

    def add(self, outer: OuterCandidate, inner: InnerScheduleConfig, y: float) -> float:
        return self.add_vec(self.featurize(outer, inner), y)

    def interaction_weights(self) -> Dict[str, float]:
        """Return fitted weights of all explicit 2nd-order pairwise interaction terms."""
        if self.order < 2:
            return {}
        offset = len(FIRST_ORDER_FEATURE_NAMES)
        return {
            self.feature_names[idx]: round(self.beta[idx], 6)
            for idx in range(offset, self.dim)
        }

    def top_interactions(self, k: int = 5) -> List[Tuple[str, float]]:
        weights = self.interaction_weights()
        return sorted(weights.items(), key=lambda kv: abs(kv[1]), reverse=True)[:k]

    def summary(self) -> Dict[str, Any]:
        rmse = math.sqrt(self._sq_err_sum / self.observations) if self.observations else 0.0
        return {
            "order": self.order,
            "dim": self.dim,
            "ridge_lambda": self.ridge_lambda,
            "observations": self.observations,
            "online_residual_rmse_us": round(rmse, 6),
            "top_interactions": [
                {"term": name, "weight": weight} for name, weight in self.top_interactions(8)
            ],
        }


# ---------------------------------------------------------------------------
# Fast Vectorized / Pure-Stdlib Pool Generation & Screening
# ---------------------------------------------------------------------------


def _quant_byte_scale(quant_mode: str) -> float:
    if quant_mode == "fp8_e4m3":
        return 0.62
    if quant_mode == "mxfp4_e2m1":
        return 0.44
    return 1.0


def _attention_mode_to_split_s(mode: str) -> int:
    mapping = {"vf": 1, "sp2": 2, "sp4": 4, "sp8": 8, "sp16": 16, "mla": 4, "kda": 2}
    return mapping.get(mode, 1)


def generate_candidate_pool(
    pool_size: int = 3000,
    *,
    hw: Optional[HardwareCapabilityManifest] = None,
    seed: int = 42,
    extra_outer_candidates: Sequence[OuterCandidate] = (),
    include_rw_phase: bool = False,
) -> List[JointCandidate]:
    """Deterministically generate a rich candidate pool of up to 10,000 unique configs."""
    if pool_size < 16 or pool_size > 10000:
        raise ValueError(f"screen_pool_size must be in [16, 10000], got {pool_size}")
    rng = random.Random(seed)
    aiv_cap = hw.aiv if hw is not None else 64

    attn_modes = ("vf", "sp2", "sp4", "sp8", "sp16")
    sw_values = (32, 64, 128, 256)
    fusions = (True, False)
    panels_vals = (1, 2)
    split_k_vals = (1, 2, 4)
    layouts = ("PanelNZ", "ND", "StridedCarrier")
    quant_modes = ("bf16", "fp8_e4m3", "mxfp4_e2m1")
    comm_chunks = (1, 2, 4, 8)

    queues = ("latency", "bw", "counter", "locality") + (("rw_phase",) if include_rw_phase else ())
    placements = (0, 1, 2, 3)
    caps = tuple(dict.fromkeys((aiv_cap, 32, 16, 8, 4)))
    tight_caps = (0, 4, 8, 12)
    event_fusions = (True, False)

    pool: List[JointCandidate] = []
    seen = set()

    def _add(outer: OuterCandidate, inner: InnerScheduleConfig) -> None:
        jc = JointCandidate(outer=outer, inner=inner)
        key = jc.canonical_key()
        if key not in seen:
            seen.add(key)
            pool.append(jc)

    # 1. Include any caller-provided outer candidates (e.g., from mk_sim.layout_rewrites)
    #    paired with key inner schedules.
    for oc in extra_outer_candidates:
        if not oc.legality_ok:
            continue
        for q in ("latency", "bw", "counter"):
            for cap in (aiv_cap, 16, 8, 4):
                _add(oc, InnerScheduleConfig(queue=q, placement=0, cap=cap))
                if len(pool) >= pool_size:
                    return pool

    # 2. Structured corner seeds covering main effects & key 2nd-order interactions
    #    (SP16 x sw64, VF x sw64, cap x tight_cap, split_k x comm_chunk).
    for mode in ("vf", "sp4", "sp16"):
        ss = _attention_mode_to_split_s(mode)
        for sw in (64, 128):
            for sk in (1, 2):
                for cc in (1, 4):
                    for layout in ("PanelNZ", "StridedCarrier"):
                        oc = OuterCandidate(
                            attention_mode=mode,
                            sw=sw,
                            fusion=True,
                            panels=1,
                            split_k=sk,
                            split_s=ss,
                            layout=layout,
                            quant_mode="bf16",
                            comm_chunk=cc,
                        )
                        for cap, tcap in ((aiv_cap, 0), (16, 0), (16, 8), (8, 4), (4, 0)):
                            _add(
                                oc,
                                InnerScheduleConfig(
                                    queue="latency" if tcap == 0 else "counter",
                                    placement=0 if tcap == 0 else 3,
                                    cap=cap,
                                    tight_cap=tcap,
                                    tight_hi_w=16 if tcap > 0 else 0,
                                ),
                            )
                            if len(pool) >= pool_size:
                                return pool

    # 3. Stratified random sampling over the full Cartesian product until pool_size.
    attempts = 0
    max_attempts = pool_size * 12
    while len(pool) < pool_size and attempts < max_attempts:
        attempts += 1
        mode = rng.choice(attn_modes)
        ss = _attention_mode_to_split_s(mode)
        sw = rng.choice(sw_values)
        fusion = rng.choice(fusions)
        panels = rng.choice(panels_vals)
        sk = rng.choice(split_k_vals)
        layout = rng.choice(layouts)
        qmode = rng.choice(quant_modes)
        cc = rng.choice(comm_chunks)
        oc = OuterCandidate(
            attention_mode=mode,
            sw=sw,
            fusion=fusion,
            panels=panels,
            split_k=sk,
            split_s=ss,
            layout=layout,
            quant_mode=qmode,
            comm_chunk=cc,
        )
        cap = rng.choice(caps)
        tcap = rng.choice(tight_caps)
        if tcap >= cap:
            tcap = 0
        inner = InnerScheduleConfig(
            queue=rng.choice(queues),
            placement=rng.choice(placements),
            cap=cap,
            tight_cap=tcap,
            tight_hi_w=16 if tcap > 0 else 0,
            event_fusion=rng.choice(event_fusions),
            use_rw_phase_move=(include_rw_phase and rng.random() < 0.25),
        )
        _add(oc, inner)

    return pool


class FastAnalyticScreener:
    """Pure-stdlib vectorized screener built over `unified_ir.screen_batch`.

    Memoizes `Catalog.screen_inputs` by catalog-visible geometry key and applies
    closed-form bandwidth/overhead adjustments for quant_mode, StridedCarrier,
    comm_chunk, and layout_rewrites scissor gains, so 2,000–10,000 candidates
    screen cleanly in well under 2 seconds on local CPU.
    """

    def __init__(
        self,
        d: Dimensions,
        catalog: Catalog,
        *,
        family: str = "dense",
    ) -> None:
        self.d = d
        self.catalog = catalog
        self.family = family
        self._base_cache: Dict[Tuple[Any, ...], Tuple[float, float, float]] = {}

    def _base_triple(self, outer: OuterCandidate, inner: InnerScheduleConfig) -> Tuple[float, float, float]:
        mapped_layout = "PanelNZ" if outer.layout == "StridedCarrier" else outer.layout
        key = (
            outer.fusion,
            outer.panels,
            outer.split_k,
            outer.split_s,
            mapped_layout,
            inner.cap,
            inner.tight_cap,
            inner.tight_hi_w,
            inner.event_fusion,
            outer.sw,
        )
        cached = self._base_cache.get(key)
        if cached is not None:
            return cached
        choice = outer.to_choice(inner)
        triple = self.catalog.screen_inputs(self.d, choice, self.family)
        self._base_cache[key] = triple
        return triple

    def screen_columns(
        self,
        candidates: Sequence[JointCandidate],
    ) -> Tuple[List[float], List[float], List[float]]:
        comp_col: List[float] = []
        xfer_col: List[float] = []
        ser_col: List[float] = []
        base_triple = self._base_triple
        for jc in candidates:
            o = jc.outer
            c, t, s = base_triple(o, jc.inner)
            # Unverified fast-screen prior: never apply a label-only StridedCarrier discount
            # (disproved by N2 M>=8 silicon); gains must come from explicit physical rewrites / Layer 1.5.
            q_scale = _quant_byte_scale(o.quant_mode)
            t_adj = t * q_scale
            if o.rewrite_gain_us > 0.0:
                t_adj = max(0.0, t_adj - o.rewrite_gain_us)
            s_adj = s + 0.35 * math.log2(o.comm_chunk)
            comp_col.append(c)
            xfer_col.append(t_adj)
            ser_col.append(s_adj)
        return comp_col, xfer_col, ser_col

    def screen(self, candidates: Sequence[JointCandidate]) -> List[float]:
        if not candidates:
            return []
        columns = self.screen_columns(candidates)
        return screen_batch(columns)


# ---------------------------------------------------------------------------
# Bridge to mk_sim.layout_rewrites
# ---------------------------------------------------------------------------


def build_layout_rewrite_candidates(
    graph: Any,
    registry: Any,
    *,
    rule_pipelines: Optional[Sequence[Sequence[str]]] = None,
    base_outer: Optional[OuterCandidate] = None,
    bandwidth_model: Optional[Any] = None,
    probe_profile: Optional[Any] = None,
    spill_tier: str = "l2",
) -> Tuple[List[OuterCandidate], List[Dict[str, Any]]]:
    """Enumerate rewrite-rule pipelines from `mk_sim.layout_rewrites` into OuterCandidates.

    Returns `(legal_candidates, rejected_records)`. Illegal rewrites are never promoted.
    """
    proto = base_outer or OuterCandidate(tag="rewrite_baseline")
    if rule_pipelines is None:
        names = list(registry.list_rules())
        pipelines: List[Tuple[str, ...]] = [()]
        for n in names:
            pipelines.append((n,))
        if len(names) > 1:
            pipelines.append(tuple(names))
    else:
        pipelines = [tuple(p) for p in rule_pipelines]

    legal: List[OuterCandidate] = []
    rejected: List[Dict[str, Any]] = []
    seen = set()

    for pipe in pipelines:
        if not pipe:
            if proto.canonical_key() not in seen:
                seen.add(proto.canonical_key())
                legal.append(proto)
            continue
        results = registry.apply_pipeline(
            pipe,
            graph,
            bandwidth_model=bandwidth_model,
            probe_profile=probe_profile,
            spill_tier=spill_tier,
            stop_on_illegal=True,
        )
        if not results:
            continue
        last = results[-1]
        total_gain = sum(r.estimated_scissor_gain_us for r in results if r.legality_ok)
        total_elim = sum(r.eliminated_gm_bytes for r in results if r.legality_ok)
        all_ok = all(r.legality_ok for r in results)
        if not all_ok:
            rejected.append({
                "pipeline": list(pipe),
                "violations": list(last.violations),
                "ub_peak_bytes": last.ub_peak_bytes,
                "l1_peak_bytes": last.l1_peak_bytes,
            })
            continue
        applied_names = tuple(r.rule_name for r in results if r.applied)
        cand = OuterCandidate.from_rewrite_result(
            last,
            base=proto,
            rule_chain=applied_names,
        )
        cand = replace(
            cand,
            rewrite_gain_us=float(total_gain),
            eliminated_gm_bytes=int(total_elim),
        )
        if cand.canonical_key() not in seen:
            seen.add(cand.canonical_key())
            legal.append(cand)

    return legal, rejected


# ---------------------------------------------------------------------------
# JointSearchV2 Configuration & Engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class JointSearchV2Config:
    """Configuration for JointSearchV2."""

    eval_budget: int = 256                 # Supported up to 1024 (recommended 256-1024)
    screen_pool_size: int = 3000           # Supported up to 10,000 (recommended 2,000-10,000)
    surrogate_order: int = 2               # 2 = 2nd-order pairwise ridge, 1 = 1st-order ablation
    ridge_lambda: float = 0.5
    exploration_beta: float = 0.15         # Lower-confidence-bound exploration weight
    seed_fraction: float = 0.12            # Fraction of eval_budget for initial diverse seeding
    inner_reopt_budget: int = 5            # Max inner L0/L1 schedule trials per promoted outer topology
    top_outer_reopt_count: int = 8         # Number of top outer topologies to run full ROI_reopt audit on
    pareto_width: int = 8
    seed: int = 42
    family: str = "dense"
    enable_rw_phase: bool = False

    def __post_init__(self) -> None:
        if not (16 <= self.eval_budget <= 1024):
            raise ValueError(f"eval_budget must be in [16, 1024], got {self.eval_budget}")
        if not (16 <= self.screen_pool_size <= 10000):
            raise ValueError(f"screen_pool_size must be in [16, 10000], got {self.screen_pool_size}")
        if self.surrogate_order not in (1, 2):
            raise ValueError(f"surrogate_order must be 1 or 2, got {self.surrogate_order}")
        if self.ridge_lambda <= 0.0:
            raise ValueError(f"ridge_lambda must be > 0, got {self.ridge_lambda}")
        if self.inner_reopt_budget < 1:
            raise ValueError(f"inner_reopt_budget must be >= 1, got {self.inner_reopt_budget}")


def _pareto_records(records: Sequence[EvaluationRecord], width: int) -> List[EvaluationRecord]:
    remaining = sorted(records, key=lambda r: r.us)
    out: List[EvaluationRecord] = []
    while remaining and len(out) < width:
        frontier: List[EvaluationRecord] = []
        for r in remaining:
            if not any(
                a.traffic <= r.traffic and a.peak_ub <= r.peak_ub and a.us <= r.us
                for a in frontier
            ):
                frontier.append(r)
        out.extend(frontier[: width - len(out)])
        frontier_ids = {id(x) for x in frontier}
        remaining = [r for r in remaining if id(r) not in frontier_ids]
    return out


def _default_catalog_evaluator(
    d: Dimensions,
    catalog: Catalog,
    *,
    family: str = "dense",
    disable_requests: Optional[Mapping[Any, Any]] = None,
) -> Callable[[OuterCandidate, InnerScheduleConfig, float], Optional[EvaluationRecord]]:
    """Default evaluator backed by Route2 `Catalog.semantic` + L0 `rw_phase_move` + L1 simulation."""
    from .joint_search import critical_us, rw_phase_move

    hw = catalog.hw

    def _eval(
        outer: OuterCandidate,
        inner: InnerScheduleConfig,
        analytic_us: float,
    ) -> Optional[EvaluationRecord]:
        if not outer.legality_ok:
            return None
        choice = outer.to_choice(inner)
        ir = catalog.semantic(d, choice, family)
        requested = {
            (u, i)
            for u, row in (ir.graph.memory_accesses or {}).items()
            for i, a in enumerate(row)
            if a.cache_policy == "DISABLE"
        }
        if requested - set(disable_requests or {}):
            return None
        if disable_requests:
            ir = ir.with_disable(disable_requests)
            if ir == "INFEASIBLE":
                return None

        rw_swaps = 0
        if inner.queue == "rw_phase" or inner.use_rw_phase_move:
            state = ir.l0()
            moved = rw_phase_move(state, ir.costs, hw.l2_bytes)
            if moved:
                rw_swaps = 1
                ir = replace(ir, graph=replace(ir.graph, given_plan=state.plan()))

        result = ir.l1()
        base_us = critical_us(result)
        # P0 physical-graph rule: never fabricate label-based speedups (no hardcoded
        # `StridedCarrier * 0.96` or linear quant latency discount). Any analytic adjustment
        # that has not been physically recomputed via Layer 1.5 / MicroKernelReceipt is
        # explicitly tagged `UNVERIFIED_HEURISTIC`.
        q_scale = _quant_byte_scale(outer.quant_mode)
        adj_us = base_us
        heuristic_reasons: List[str] = []
        if outer.layout == "StridedCarrier":
            heuristic_reasons.append("strided_carrier_requires_layer15_recompute")
        if outer.quant_mode != "bf16":
            heuristic_reasons.append(f"quant_mode_requires_layer15_recompute:{outer.quant_mode}")
        if outer.rewrite_gain_us > 0.0:
            adj_us = max(1.0, adj_us - outer.rewrite_gain_us)
            heuristic_reasons.append("analytic_rewrite_gain_us")
        if outer.comm_chunk > 1:
            adj_us += 0.35 * math.log2(outer.comm_chunk)
            heuristic_reasons.append("analytic_comm_chunk_penalty")

        evidence_tier = "UNVERIFIED_HEURISTIC" if heuristic_reasons else "PHYSICAL_L1"

        traffic = sum(k.read_bytes + k.write_bytes for k in ir.descriptors)
        traffic = max(0, int(traffic * q_scale) - outer.eliminated_gm_bytes)
        peak_ub = max(
            outer.ub_peak_bytes,
            max((k.ub_bytes for k in ir.descriptors), default=0),
        )
        peak_l1 = max(
            outer.l1_peak_bytes,
            max((k.l1_bytes for k in ir.descriptors), default=0),
        )
        return EvaluationRecord(
            outer=outer,
            inner=inner,
            us=adj_us,
            analytic_us=analytic_us,
            traffic=traffic,
            peak_ub=peak_ub,
            peak_l1=peak_l1,
            rw_swaps=rw_swaps,
            extra=(
                ("evidence_tier", evidence_tier),
                ("heuristic_reasons", tuple(heuristic_reasons)),
            ),
            evidence_tier=evidence_tier,
        )

    return _eval


class JointSearchV2:
    """Two-level Route 2 Joint Search V2 with 2nd-order pairwise surrogate and ROI_reopt."""

    def __init__(
        self,
        *,
        config: Optional[JointSearchV2Config] = None,
        dimensions: Optional[Dimensions] = None,
        catalog: Optional[Catalog] = None,
        screener: Optional[Callable[[Sequence[JointCandidate]], List[float]]] = None,
        evaluator: Optional[Callable[[OuterCandidate, InnerScheduleConfig, float], Optional[EvaluationRecord]]] = None,
        disable_requests: Optional[Mapping[Any, Any]] = None,
    ) -> None:
        self.config = config or JointSearchV2Config()
        self.dimensions = dimensions
        self.catalog = catalog
        self.hw = catalog.hw if catalog is not None else HardwareCapabilityManifest()
        self.disable_requests = disable_requests

        if screener is not None:
            self._screener = screener
        elif dimensions is not None and catalog is not None:
            self._fast_screener = FastAnalyticScreener(dimensions, catalog, family=self.config.family)
            self._screener = self._fast_screener.screen
        else:
            raise ValueError("JointSearchV2 requires either (dimensions, catalog) or a custom screener")

        if evaluator is not None:
            self._evaluator = evaluator
        elif dimensions is not None and catalog is not None:
            self._evaluator = _default_catalog_evaluator(
                dimensions,
                catalog,
                family=self.config.family,
                disable_requests=disable_requests,
            )
        else:
            raise ValueError("JointSearchV2 requires either (dimensions, catalog) or a custom evaluator")

        self.surrogate = PairwiseRidgeSurrogate(
            order=self.config.surrogate_order,
            ridge_lambda=self.config.ridge_lambda,
        )

    def inner_schedule_neighborhood(
        self,
        seed_inner: InnerScheduleConfig,
    ) -> List[InnerScheduleConfig]:
        """Generate ordered inner-loop L0/L1 schedule variants for a fixed outer topology."""
        aiv = self.hw.aiv
        candidates: List[InnerScheduleConfig] = [seed_inner]
        # Explore CounterCap & tight_cap axis first, then queue/placement, then rw_phase
        proposals = [
            replace(seed_inner, queue="latency", placement=0, cap=16, tight_cap=0, tight_hi_w=0),
            replace(seed_inner, queue="counter", placement=3, cap=8, tight_cap=4, tight_hi_w=16),
            replace(seed_inner, queue="bw", placement=1, cap=4, tight_cap=0, tight_hi_w=0),
            replace(seed_inner, queue="latency", placement=1, cap=16, tight_cap=8, tight_hi_w=16),
            replace(seed_inner, queue="counter", placement=0, cap=aiv, tight_cap=0, tight_hi_w=0),
            replace(seed_inner, queue="locality", placement=2, cap=8, tight_cap=0, tight_hi_w=0),
        ]
        if self.config.enable_rw_phase:
            proposals.append(
                replace(seed_inner, queue="rw_phase", placement=1, cap=8, use_rw_phase_move=True)
            )
        seen = {seed_inner.canonical_key()}
        for p in proposals:
            k = p.canonical_key()
            if k not in seen:
                seen.add(k)
                candidates.append(p)
        return candidates

    def run(
        self,
        *,
        baseline_outer: Optional[OuterCandidate] = None,
        baseline_inner: Optional[InnerScheduleConfig] = None,
        candidate_pool: Optional[Sequence[JointCandidate]] = None,
        extra_outer_candidates: Sequence[OuterCandidate] = (),
    ) -> Dict[str, Any]:
        """Execute Joint Search V2 end-to-end and return a structured receipt dictionary."""
        cfg = self.config
        rng = random.Random(cfg.seed)
        t_start = perf_counter()

        base_outer = baseline_outer or OuterCandidate(tag="baseline")
        base_inner = baseline_inner or InnerScheduleConfig(queue="latency", placement=0, cap=self.hw.aiv)

        # ------------------------------------------------------------------
        # Stage 1: Build & Screen Large Candidate Pool (2,000 - 10,000)
        # ------------------------------------------------------------------
        t_pool0 = perf_counter()
        if candidate_pool is not None:
            pool = list(candidate_pool)
        else:
            all_extra = [base_outer, *extra_outer_candidates]
            pool = generate_candidate_pool(
                cfg.screen_pool_size,
                hw=self.hw,
                seed=cfg.seed,
                extra_outer_candidates=all_extra,
                include_rw_phase=cfg.enable_rw_phase,
            )
        t_screen0 = perf_counter()
        pool_analytic = self._screener(pool)
        t_screen_s = perf_counter() - t_screen0
        t_pool_gen_s = t_screen0 - t_pool0

        # Precompute feature vectors for the screened pool once (fast O(N*d)).
        pool_vecs: List[Tuple[float, ...]] = [
            self.surrogate.featurize(jc.outer, jc.inner) for jc in pool
        ]
        analytic_lookup: Dict[Tuple[Any, ...], float] = {
            jc.canonical_key(): val for jc, val in zip(pool, pool_analytic)
        }

        eval_cache: Dict[Tuple[Any, ...], Optional[EvaluationRecord]] = {}
        records: List[EvaluationRecord] = []
        eval_calls = 0

        def _get_analytic(outer: OuterCandidate, inner: InnerScheduleConfig) -> float:
            key = (outer.canonical_key(), inner.canonical_key())
            val = analytic_lookup.get(key)
            if val is not None:
                return val
            val = self._screener([JointCandidate(outer, inner)])[0]
            analytic_lookup[key] = val
            return val

        def _evaluate(
            outer: OuterCandidate,
            inner: InnerScheduleConfig,
            stage: str,
            *,
            respect_budget: bool = True,
        ) -> Optional[EvaluationRecord]:
            nonlocal eval_calls
            key = (outer.canonical_key(), inner.canonical_key())
            if key in eval_cache:
                return eval_cache[key]
            if respect_budget and eval_calls >= cfg.eval_budget:
                return None
            analytic_us = _get_analytic(outer, inner)
            rec = self._evaluator(outer, inner, analytic_us)
            eval_calls += 1
            if rec is None:
                eval_cache[key] = None
                return None
            rec = replace(rec, stage=stage)
            eval_cache[key] = rec
            records.append(rec)
            # Update 2nd-order pairwise surrogate on residual (measured - analytic)
            self.surrogate.add(outer, inner, rec.us - analytic_us)
            return rec

        def _optimize_inner(
            outer: OuterCandidate,
            init_inner: InnerScheduleConfig,
            max_trials: int,
            stage: str,
            *,
            respect_budget: bool = True,
        ) -> Tuple[Optional[EvaluationRecord], Optional[EvaluationRecord]]:
            """Inner loop: optimize L0/L1 queue/CounterCap for a fixed outer topology.

            Returns `(raw_record_at_init_inner, best_reoptimized_record)`.
            """
            raw_rec = _evaluate(outer, init_inner, stage, respect_budget=respect_budget)
            best_rec = raw_rec
            neighbors = self.inner_schedule_neighborhood(init_inner)
            # Rank remaining inner neighbors using current surrogate + analytic proxy
            remaining = [n for n in neighbors if n != init_inner]
            if remaining and self.surrogate.observations >= 4:
                remaining.sort(
                    key=lambda n: _get_analytic(outer, n) + self.surrogate.predict(outer, n)
                )
            trials = 1
            for cand_inner in remaining:
                if trials >= max_trials:
                    break
                if respect_budget and eval_calls >= cfg.eval_budget:
                    break
                r = _evaluate(outer, cand_inner, stage, respect_budget=respect_budget)
                trials += 1
                if r is not None and (best_rec is None or r.us < best_rec.us):
                    best_rec = r
            return raw_rec, best_rec

        # Reserve budget for final ROI_reopt verification so fair comparison always completes.
        reopt_reserve = min(
            max(cfg.inner_reopt_budget * 2, 10),
            max(10, cfg.eval_budget // 5),
        )
        search_limit = max(8, cfg.eval_budget - reopt_reserve)

        # ------------------------------------------------------------------
        # Stage 2: Baseline + Diverse Outer Seeding (rank-building for 2nd order)
        # ------------------------------------------------------------------
        base_raw_rec, base_reopt_rec = _optimize_inner(
            base_outer,
            base_inner,
            cfg.inner_reopt_budget,
            "baseline",
            respect_budget=True,
        )

        # Ensure any caller-injected extra outer candidates (e.g. layout_rewrites) are evaluated
        for oc in extra_outer_candidates:
            if not oc.legality_ok or eval_calls >= search_limit:
                continue
            _evaluate(oc, base_inner, "rewrite_seed")

        # Diverse stratified seed indices from pool (best analytic + random spread)
        n_seed_target = min(
            max(12, int(cfg.eval_budget * cfg.seed_fraction)),
            max(0, search_limit - eval_calls),
            len(pool),
        )
        order_by_analytic = sorted(range(len(pool)), key=lambda i: pool_analytic[i])
        evaluated_pool_idx = set()
        # Half top analytic, half deterministic stratified spread to expose interactions
        top_half = n_seed_target // 2
        seed_indices: List[int] = list(order_by_analytic[:top_half])
        if len(pool) > top_half and n_seed_target > top_half:
            stride = max(1, len(pool) // (n_seed_target - top_half))
            for k in range(n_seed_target - top_half):
                idx = (k * stride + rng.randrange(stride)) % len(pool)
                seed_indices.append(idx)

        for idx in seed_indices:
            if eval_calls >= search_limit:
                break
            jc = pool[idx]
            evaluated_pool_idx.add(idx)
            _evaluate(jc.outer, jc.inner, "seed")

        # ------------------------------------------------------------------
        # Stage 3: Outer Surrogate-Guided Exploration + Inner L0/L1 Co-Opt
        # ------------------------------------------------------------------
        # Re-score the entire pool periodically in batch to keep runtime low (<1s)
        # even for 10,000 candidates.
        rescore_interval = max(4, min(16, cfg.eval_budget // 24))
        ranked_queue: List[int] = []
        since_rescore = rescore_interval
        outer_best_map: Dict[Tuple[Any, ...], EvaluationRecord] = {}
        for r in records:
            ok = r.outer.canonical_key()
            if ok not in outer_best_map or r.us < outer_best_map[ok].us:
                outer_best_map[ok] = r

        while eval_calls < search_limit and len(evaluated_pool_idx) < len(pool):
            if since_rescore >= rescore_interval or not ranked_queue:
                preds = self.surrogate.predict_batch_vecs(pool_vecs)
                beta_exp = cfg.exploration_beta
                scored: List[Tuple[float, int]] = []
                for idx in range(len(pool)):
                    if idx in evaluated_pool_idx:
                        continue
                    score = pool_analytic[idx] + preds[idx]
                    scored.append((score, idx))
                scored.sort(key=lambda t: t[0])
                # Refine top-64 candidates with exact LCB uncertainty bonus
                if beta_exp > 0.0 and scored:
                    top_k = scored[:64]
                    refined = [
                        (
                            s - beta_exp * self.surrogate.predict_uncertainty_vec(pool_vecs[idx]),
                            idx,
                        )
                        for s, idx in top_k
                    ]
                    refined.sort(key=lambda t: t[0])
                    ranked_queue = [idx for _, idx in refined] + [idx for _, idx in scored[64:128]]
                else:
                    ranked_queue = [idx for _, idx in scored[:128]]
                since_rescore = 0

            if not ranked_queue:
                break
            idx = ranked_queue.pop(0)
            if idx in evaluated_pool_idx:
                continue
            evaluated_pool_idx.add(idx)
            jc = pool[idx]
            rec = _evaluate(jc.outer, jc.inner, "surrogate")
            since_rescore += 1
            if rec is None:
                continue

            ok = rec.outer.canonical_key()
            prev_best = outer_best_map.get(ok)
            if prev_best is None or rec.us < prev_best.us:
                outer_best_map[ok] = rec
            # Trigger fast inner-loop L0/L1 refinement when an outer topology enters top frontier
            current_best_us = min(r.us for r in records)
            if rec.us <= current_best_us * 1.06 and eval_calls + 2 <= search_limit:
                _, reopt_r = _optimize_inner(
                    rec.outer,
                    rec.inner,
                    min(3, cfg.inner_reopt_budget),
                    "inner_opt",
                )
                since_rescore += 2
                if reopt_r is not None and reopt_r.us < outer_best_map[ok].us:
                    outer_best_map[ok] = reopt_r

        # ------------------------------------------------------------------
        # Stage 4: Fair ROI_reopt Verification (Baseline_reopt vs Cand_reopt)
        # ------------------------------------------------------------------
        # Collect top distinct outer topologies (including all legal extra_outer_candidates)
        for r in records:
            ok = r.outer.canonical_key()
            if ok not in outer_best_map or r.us < outer_best_map[ok].us:
                outer_best_map[ok] = r

        ranked_outers = sorted(outer_best_map.values(), key=lambda r: r.us)
        audit_outers: List[OuterCandidate] = []
        audit_keys = set()
        for oc in extra_outer_candidates:
            if oc.legality_ok and oc.canonical_key() != base_outer.canonical_key():
                if oc.canonical_key() not in audit_keys:
                    audit_keys.add(oc.canonical_key())
                    audit_outers.append(oc)
        for r in ranked_outers:
            if len(audit_outers) >= cfg.top_outer_reopt_count:
                break
            ok = r.outer.canonical_key()
            if ok == base_outer.canonical_key() or ok in audit_keys:
                continue
            audit_keys.add(ok)
            audit_outers.append(r.outer)

        # Ensure baseline raw + baseline reopt are both present
        if base_raw_rec is None or base_reopt_rec is None:
            base_raw_rec, base_reopt_rec = _optimize_inner(
                base_outer,
                base_inner,
                cfg.inner_reopt_budget,
                "baseline",
                respect_budget=False,
            )

        roi_records: List[ReoptROIRecord] = []
        candidate_tiers = {}
        if base_raw_rec is not None and base_reopt_rec is not None:
            for cand_outer in audit_outers:
                if eval_calls >= cfg.eval_budget:
                    # Reuse cached evaluations if budget exhausted
                    cand_raw = eval_cache.get((cand_outer.canonical_key(), base_inner.canonical_key()))
                    cand_reopt = outer_best_map.get(cand_outer.canonical_key())
                else:
                    rem = cfg.eval_budget - eval_calls
                    trials = max(1, min(cfg.inner_reopt_budget, rem))
                    cand_raw, cand_reopt = _optimize_inner(
                        cand_outer,
                        base_inner,
                        trials,
                        "reopt_audit",
                    )
                    # Also compare against any better inner schedule already found in Stage 3
                    prev = outer_best_map.get(cand_outer.canonical_key())
                    if prev is not None and (cand_reopt is None or prev.us < cand_reopt.us):
                        cand_reopt = prev

                if cand_raw is None or cand_reopt is None:
                    continue
                raw_gain = base_raw_rec.us - cand_raw.us
                reopt_gain = base_reopt_rec.us - cand_reopt.us
                pseudo_flagged = (raw_gain > 1e-9) and (reopt_gain <= 1e-9)
                pseudo_us = max(0.0, raw_gain - reopt_gain)
                candidate_tiers[cand_outer.canonical_key()] = cand_reopt.evidence_tier
                roi_records.append(
                    ReoptROIRecord(
                        candidate=cand_outer,
                        baseline_raw_us=base_raw_rec.us,
                        candidate_raw_us=cand_raw.us,
                        raw_gain_us=raw_gain,
                        baseline_reopt_us=base_reopt_rec.us,
                        candidate_reopt_us=cand_reopt.us,
                        reopt_gain_us=reopt_gain,
                        roi_reopt_us=reopt_gain,
                        baseline_inner_raw=base_raw_rec.inner,
                        baseline_inner_reopt=base_reopt_rec.inner,
                        candidate_inner_raw=cand_raw.inner,
                        candidate_inner_reopt=cand_reopt.inner,
                        pseudo_gain_flagged=pseudo_flagged,
                        pseudo_gain_us=pseudo_us,
                    )
                )

        roi_records.sort(key=lambda rec: rec.roi_reopt_us, reverse=True)

        # Winner selection strictly follows ROI_reopt > 0 (never promotes pseudo-gains)
        if roi_records and roi_records[0].roi_reopt_us > 0.0:
            best_roi = roi_records[0]
            winner_outer = best_roi.candidate
            winner_tier = candidate_tiers[best_roi.candidate.canonical_key()]
            winner_inner = best_roi.candidate_inner_reopt
            winner_us = best_roi.candidate_reopt_us
            winner_reopt_gain_us = best_roi.reopt_gain_us
            winner_raw_gain_us = best_roi.raw_gain_us
            promoted = True
        elif base_reopt_rec is not None:
            winner_outer = base_reopt_rec.outer
            winner_tier = base_reopt_rec.evidence_tier
            winner_inner = base_reopt_rec.inner
            winner_us = base_reopt_rec.us
            winner_reopt_gain_us = 0.0
            winner_raw_gain_us = 0.0
            promoted = False
        else:
            best_any = min(records, key=lambda r: r.us)
            winner_outer = best_any.outer
            winner_tier = best_any.evidence_tier
            winner_inner = best_any.inner
            winner_us = best_any.us
            winner_reopt_gain_us = 0.0
            winner_raw_gain_us = 0.0
            promoted = False

        total_s = perf_counter() - t_start
        pareto_front = _pareto_records(records, cfg.pareto_width)
        stages = {}
        for r in records:
            stages[r.stage] = stages.get(r.stage, 0) + 1

        return {
            "version": "route2_joint_search_v2",
            "config": asdict(cfg),
            "pool_size": len(pool),
            "evaluations": eval_calls,
            "unique_valid": len(records),
            "stages": stages,
            "timing": {
                "pool_gen_s": round(t_pool_gen_s, 6),
                "screen_s": round(t_screen_s, 6),
                "screen_us_per_cfg": round((t_screen_s * 1e6 / len(pool)) if pool else 0.0, 4),
                "total_s": round(total_s, 6),
            },
            "baseline": {
                "outer": asdict(base_outer),
                "raw_us": round(base_raw_rec.us, 6) if base_raw_rec else None,
                "reopt_us": round(base_reopt_rec.us, 6) if base_reopt_rec else None,
                "inner_raw": asdict(base_raw_rec.inner) if base_raw_rec else None,
                "inner_reopt": asdict(base_reopt_rec.inner) if base_reopt_rec else None,
            },
            "winner": {
                "promoted": promoted and winner_tier == "PHYSICAL_L1",
                "evidence_tier": winner_tier,
                "outer": asdict(winner_outer),
                "inner": asdict(winner_inner),
                "us": round(winner_us, 6),
                "raw_gain_us": round(winner_raw_gain_us, 6),
                "reopt_gain_us": round(winner_reopt_gain_us, 6),
                "roi_reopt_us": round(winner_reopt_gain_us, 6),
            },
            "surrogate": self.surrogate.summary(),
            "roi_reopt": [rec.to_dict() for rec in roi_records],
            "pseudo_gains_intercepted": sum(1 for rec in roi_records if rec.pseudo_gain_flagged),
            "pareto": [
                {
                    "us": round(r.us, 6),
                    "analytic_us": round(r.analytic_us, 6),
                    "traffic": r.traffic,
                    "peak_ub": r.peak_ub,
                    "peak_l1": r.peak_l1,
                    "stage": r.stage,
                    "evidence_tier": r.evidence_tier,
                    "outer": asdict(r.outer),
                    "inner": asdict(r.inner),
                }
                for r in pareto_front
            ],
        }


def run_joint_search_v2(
    d: Optional[Dimensions] = None,
    catalog: Optional[Catalog] = None,
    *,
    eval_budget: int = 256,
    screen_pool_size: int = 3000,
    surrogate_order: int = 2,
    ridge_lambda: float = 0.5,
    exploration_beta: float = 0.15,
    inner_reopt_budget: int = 5,
    top_outer_reopt_count: int = 8,
    seed: int = 42,
    family: str = "dense",
    enable_rw_phase: bool = False,
    baseline_outer: Optional[OuterCandidate] = None,
    baseline_inner: Optional[InnerScheduleConfig] = None,
    candidate_pool: Optional[Sequence[JointCandidate]] = None,
    extra_outer_candidates: Sequence[OuterCandidate] = (),
    screener: Optional[Callable[[Sequence[JointCandidate]], List[float]]] = None,
    evaluator: Optional[Callable[[OuterCandidate, InnerScheduleConfig, float], Optional[EvaluationRecord]]] = None,
    disable_requests: Optional[Mapping[Any, Any]] = None,
) -> Dict[str, Any]:
    """Convenience entry point for Route 2 Joint Search V2."""
    cfg = JointSearchV2Config(
        eval_budget=eval_budget,
        screen_pool_size=screen_pool_size,
        surrogate_order=surrogate_order,
        ridge_lambda=ridge_lambda,
        exploration_beta=exploration_beta,
        inner_reopt_budget=inner_reopt_budget,
        top_outer_reopt_count=top_outer_reopt_count,
        seed=seed,
        family=family,
        enable_rw_phase=enable_rw_phase,
    )
    engine_v2 = JointSearchV2(
        config=cfg,
        dimensions=d,
        catalog=catalog,
        screener=screener,
        evaluator=evaluator,
        disable_requests=disable_requests,
    )
    return engine_v2.run(
        baseline_outer=baseline_outer,
        baseline_inner=baseline_inner,
        candidate_pool=candidate_pool,
        extra_outer_candidates=extra_outer_candidates,
    )
