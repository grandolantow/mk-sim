"""Immutable contracts. Slice coordinates are half-open byte intervals in flat storage."""
from dataclasses import dataclass
from math import prod
from mk_sim.v6.cost_model import TileCost


@dataclass(frozen=True)
class TensorSpec:
    id: str
    shape: tuple
    dtype: str
    layout: str = "ND"
    generation: int = 0
    alignment: int = 512
    external: bool = False
    persistent: bool = False

    @property
    def size(self):
        return prod(self.shape) * {"fp32": 4, "bf16": 2, "u8": 1, "mx8": 1}[self.dtype]


@dataclass(frozen=True)
class EffectSpec:
    storage_id: str
    generation_in: int
    generation_out: int
    mode: str
    ordering_domain: str


@dataclass(frozen=True)
class MacroOp:
    id: str
    kind: str
    inputs: tuple = ()
    outputs: tuple = ()
    after: tuple = ()
    effects: tuple = ()
    numerical_contract: str = "fixture"


@dataclass(frozen=True)
class MacroGraph:
    tensors: tuple
    ops: tuple
    outputs: tuple = ()
    execution_contract: tuple = (8, 6144, 1, 8960)


@dataclass(frozen=True)
class KernelChoice:
    implementation: str
    role: str
    tile_count: int
    active_workers: int
    layout: str = "ND"
    availability: str = "HYPOTHETICAL"
    tn: int = 0
    tk: int = 0
    split_k: int = 1
    sram_bytes: int = 0


@dataclass(frozen=True, order=True)
class Slice:
    storage_id: str
    start: int
    stop: int
    generation: int = 0

    @property
    def key(self):
        return self.storage_id, self.generation


@dataclass(frozen=True)
class Tile:
    id: int
    op_id: int
    local_id: int
    role: str
    reads: tuple = ()
    writes: tuple = ()
    cost: TileCost | None = None


@dataclass(frozen=True)
class Counter:
    id: int
    producers: tuple
    consumers: tuple

    @property
    def threshold(self):
        return len(self.producers)


@dataclass(frozen=True)
class Candidate:
    macro: MacroGraph
    choices: tuple
    tiles: tuple
    lane_queues: tuple
    counter_policy: str = "EXACT_SET"
    workspace_limit: int = 1 << 40
    reuse: bool = False


@dataclass(frozen=True)
class PhysicalGraph:
    candidate: Candidate
    counters: tuple
    dependencies: tuple
    accesses: dict
    allocations: dict
    peak: int
