"""Immutable inputs and explicit main-graph vs host timing boundaries."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from math import isfinite
from typing import Any, Mapping

REGIMES = (32, 24, 16, 8, 12, 5, 1)
LABELS = dict(zip(REGIMES, ("BS4", "BS3", "BS2", "BS1", "Hetero12", "Hetero5", "Single1")))


class Record:
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HardwareProfileV5(Record):
    """Only adjustable quantities. Ratio is warm throughput / cold throughput."""
    cold_bw_tbs: float = 3.18
    c_eff_l2_ratio: float = 1.0
    t_issue_us: float = 0.36
    t_graph_floor_ms: float = 0.0
    kappa_route: float = 1.0

    def __post_init__(self):
        for name, value in asdict(self).items():
            if isinstance(value, bool) or not isfinite(value) or value < 0:
                raise ValueError(name)
        if not 0 < self.cold_bw_tbs <= 4 or self.c_eff_l2_ratio < 1 or self.kappa_route <= 0:
            raise ValueError("invalid 950DT bandwidth, L2 speedup or routing concentration")


PARAMETER_NAMES = tuple(f.name for f in fields(HardwareProfileV5))


@dataclass(frozen=True)
class WorkloadSpecV5(Record):
    concurrency: int = 32
    arm: str = "B"
    rank_bs: tuple[int, ...] = ()
    outside_ms: float | None = None
    rank_outside_ms: tuple[float, ...] = ()
    # 75 layers x 8 ranks x 7 local expert row counts, NOT cumulative ends.
    expert_rows: tuple[tuple[tuple[int, ...], ...], ...] = ()
    stripped_idle: bool = False
    seed: int = 0
    send_early_exit: bool = False

    def __post_init__(self):
        if type(self.send_early_exit) is not bool:
            raise ValueError("send_early_exit must be boolean")
        if self.arm not in ("A", "B") or type(self.concurrency) is not int or not 1 <= self.concurrency <= 32:
            raise ValueError("expected arm A/B and 1..32 requests")
        if not self.rank_bs:
            q, r = divmod(self.concurrency, 8)
            object.__setattr__(self, "rank_bs", tuple(q + (i < r) for i in range(8)))
        if (len(self.rank_bs) != 8 or sum(self.rank_bs) != self.concurrency
                or any(type(n) is not int or not 0 <= n <= 4 for n in self.rank_bs)):
            raise ValueError("invalid DP8 admission")
        if self.rank_outside_ms and (len(self.rank_outside_ms) != 8 or self.outside_ms is not None):
            raise ValueError("provide either eight arrivals or one common outside_ms")
        for t in self.rank_outside_ms or (self.outside_ms,):
            if t is not None and (not isfinite(t) or t < 0):
                raise ValueError("outside_ms")
        if self.expert_rows:
            if len(self.expert_rows) != 75:
                raise ValueError("expected 75 MoE layers")
            for layer in self.expert_rows:
                if (len(layer) != 8 or any(len(r) != 7 for r in layer)
                        or any(type(x) is not int or not 0 <= x <= 8 * self.concurrency for r in layer for x in r)
                        or sum(map(sum, layer)) != 128 * self.concurrency):
                    raise ValueError("invalid top-16 row assignment")

    @property
    def regime(self) -> str:
        return LABELS.get(self.concurrency, str(self.concurrency))

    @property
    def actual_m(self) -> int:
        return 8 * max(self.rank_bs)


@dataclass(frozen=True)
class OpBreakdownV5(Record):
    family: str
    kind: str
    union_ms: float
    cp_ms: float
    cold_bytes: float = 0.0
    waves: int = 0

    @property
    def hidden_ms(self) -> float:
        return self.union_ms - self.cp_ms


@dataclass(frozen=True)
class CalibrationResultV5(Record):
    tier: str
    profile: HardwareProfileV5
    fitted: tuple[str, ...] = ()
    condition_number: float | None = None
    singular_values: tuple[float, ...] = ()
    notes: tuple[str, ...] = ()
    # Single-source measurements, never a table indexed by the target regime.
    anchor: Mapping[str, Any] = field(default_factory=dict)
    calibration_points: int = 0

    @property
    def parameters(self) -> dict[str, float]:
        return self.profile.to_dict()


@dataclass(frozen=True)
class SimPredictionV5(Record):
    workload: WorkloadSpecV5
    main_graph_ms: float
    body_ms: float
    non_body_ms: float
    counter_ms: float
    graph_floor_ms: float
    outside_ms: float | None
    step_itl_ms: float | None
    ops: Mapping[str, OpBreakdownV5]
    diagnostics: Mapping[str, Any]
    tier: str

    @property
    def arm(self) -> str:
        return self.workload.arm

    @property
    def concurrency(self) -> int:
        return self.workload.concurrency


@dataclass(frozen=True)
class LeverPredictionV5(Record):
    lever: str
    delta_main_graph_ms: float
    mechanism: str
    workload: WorkloadSpecV5
    delta_outside_ms: float = 0.0

    @property
    def delta_ms(self) -> float:
        return self.delta_main_graph_ms


@dataclass(frozen=True)
class SimContextSnapshot(Record):
    arm: str
    concurrency: int
    actual_m: int
    tier: str
    features: Mapping[str, Any]
    family: str = ""
    task: str = "predict"


@dataclass(frozen=True)
class ExperienceCard(Record):
    card_id: str
    predicate: Mapping[str, Any]
    advice: str
    evidence_sha256: str


@dataclass(frozen=True)
class ProbeResultV5(Record):
    values: Mapping[str, float]
    source_sha256: str
    measured: bool
