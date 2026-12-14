"""Timing-free graph and queue contracts. Calibration observations live separately."""

from array import array
from collections import deque
from dataclasses import dataclass, field
from math import prod


INDEXED_KDA_WRITEBACK = "glm53_10t_kda_recurrent_writeback_indexed"


@dataclass(frozen=True)
class StorageWrite:
    """Logical interval per row in an aliased output or behind a descriptor."""

    output: int | None
    input: int
    row_ids: tuple[int, ...]
    bytes_per_row: int
    address: str
    scenario: str

    @property
    def logical_bytes(self):
        return len(self.row_ids)*self.bytes_per_row


@dataclass(frozen=True)
class IndexedKdaWriteback:
    rows: int
    # (row, shadow slot, target VA). None denotes a distinct scenario VA per row.
    active_rows: tuple[tuple[int, int, int | None], ...]
    state_bytes_per_head: int
    receipt_bytes_per_row_head: int
    descriptors_recorded: bool
    shadow_read_policy: str

    @property
    def state_bytes_per_head_all_rows(self):
        return len(self.active_rows) * self.state_bytes_per_head


@dataclass(frozen=True)
class TileWork:
    """Logical extent owned by one worker, before instruction padding."""
    m: int = 0
    n: int = 0
    k: int = 0
    keys: int = 0
    early_return: bool = False
    wave: int = 0


@dataclass(frozen=True)
class OpSpec:
    family: str
    variant: str
    kernel_hash: str | None
    shape: tuple
    dtype: tuple
    layout: str
    tiling: tuple
    name: str
    kernel: str
    layer: str
    input_count: int
    flops: int = 0
    traffic_bytes: int = 0
    communication: str = ""
    accumulator_dtype: str = ""
    kernel_artifact: str = ""
    inplace_outputs: tuple[int, ...] = ()
    gemm_mnk: tuple[int, int, int] | None = None
    expert_count: int = 0
    storage_writes: tuple[StorageWrite, ...] = ()
    # Source graph fingerprints use OpSpec repr; indexed writeback is native-only.
    indexed_writeback: IndexedKdaWriteback | None = field(default=None, repr=False)

    split_axis: str = ""
    # rows, heads, QK dimension, value dimension, selected keys, physical KV stride
    sfa_geometry: tuple = ()

    @property
    def signature(self):
        return (self.family, self.variant, self.kernel, self.kernel_hash,
                self.shape, self.dtype, self.layout, self.tiling, self.storage_writes,
                self.indexed_writeback, self.split_axis, self.sfa_geometry)

    @property
    def input_shapes(self):
        return self.shape[:self.input_count]

    @property
    def output_shapes(self):
        return self.shape[self.input_count:]


def tensor_bytes(shape, dtype):
    width = {"float32": 4, "int64": 8, "int32": 4, "bfloat16": 2,
             "float16": 2, "int16": 2}.get(dtype.removeprefix("torch."), 1)
    return prod(shape) * width


@dataclass(frozen=True)
class ImplementationSpec:
    workload: str
    layers: int
    rows: int
    tp: int
    ep: int
    hidden: int
    quant: str
    context_rows: int
    kv_pages: tuple[int, int]
    source_refs: tuple[str, ...]
    endpoint: str
    ranks: int
    assumptions: tuple[str, ...] = ()


@dataclass(frozen=True)
class SchedulePlan:
    fingerprint: str
    lanes: tuple[tuple[int, ...], ...]
    cube: int
    policy: str
    source_sha256: str | None = None

    def owners(self, node_count):
        owners = [[] for _ in range(node_count)]
        if len(self.lanes) != 3 * self.cube:
            raise ValueError("incorrect physical lane count")
        for lane, queue in enumerate(self.lanes):
            for tile in queue:
                if not 0 <= tile < node_count:
                    raise ValueError(f"out-of-range tile {tile}")
                owners[tile].append(lane)
        for tile, lanes in enumerate(owners):
            if len(lanes) == 3:
                aic = lanes[0]
                if aic < self.cube and lanes[1:] == [self.cube + 2*aic, self.cube + 2*aic + 1]:
                    continue
            if len(lanes) > 1:
                raise ValueError(f"invalid owner or MIX pairing at node {tile}")
        return tuple(map(tuple, owners))


@dataclass(frozen=True)
class CSR:
    offsets: array
    edges: array

    @classmethod
    def from_rows(cls, rows):
        offsets, edges = array("I", [0]), array("I")
        for row in rows:
            edges.extend(row)
            offsets.append(len(edges))
        return cls(offsets, edges)

    def __getitem__(self, index):
        return self.edges[self.offsets[index]:self.offsets[index+1]]

    def __len__(self):
        return len(self.offsets) - 1

    def topological_order(self):
        degree = [0] * len(self)
        for child in self.edges:
            degree[child] += 1
        ready = deque(i for i, count in enumerate(degree) if not count)
        order = array("I")
        edges = self.edges
        offsets = self.offsets
        while ready:
            parent = ready.popleft()
            order.append(parent)
            for e in range(offsets[parent], offsets[parent+1]):
                child = edges[e]
                degree[child] -= 1
                if not degree[child]:
                    ready.append(child)
        if len(order) != len(self):
            raise ValueError(f"DAG and FIFO form a cycle ({len(order)}/{len(self)} reachable)")
        return order


@dataclass(frozen=True)
class GraphIR:
    impl: ImplementationSpec
    fingerprint: str
    ops: tuple[OpSpec, ...]
    tile_op: tuple[int, ...]
    tile_local: tuple[int, ...]
    successors: CSR
    # Successors from explicit BlockRT counter joins, with wake charged at the waiter.
    counter_wakes: frozenset[tuple[int, int]]
    given_plan: SchedulePlan
    stock_plan: SchedulePlan
    memory_regions: tuple[str | None, ...] = ()
    collective_joins: int = 0
    memory_accesses: dict = None
    peer_barriers: tuple[int, ...] = ()
    source_expert_rows: dict | None = None
    b8_return_tiles: dict | None = None
    after_counters: tuple | None = field(default=None, repr=False)


@dataclass(frozen=True)
class MemoryAccess:
    tensor_id: tuple | None
    offset: int
    nbytes: int
    direction: str
    cache_policy: str = "allocate"
    generation: int = 0

    @property
    def region(self):
        if self.tensor_id is None or self.cache_policy == "bypass":
            return None
        return (self.tensor_id, self.offset, self.nbytes, self.generation)


@dataclass(frozen=True)
class ProfileReceipt:
    """G0 event streams indexed by physical lane and queue position, in ns."""
    rank: int
    graph_sha256: str
    trace_sha256: str
    events: tuple
