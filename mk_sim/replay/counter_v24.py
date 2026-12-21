"""CounterPhysicsV24 compact ISO and graph boundary accounting, without solver imports."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from math import ceil, isfinite
from typing import Mapping, Sequence

@dataclass(frozen=True)
class ChannelCost:
    pub_us: float
    wake_us: float
    wave_us: float

    @property
    def total_us(self):
        return self.pub_us + self.wake_us + self.wave_us


@lru_cache(maxsize=4096)
def channel_us(p: int, w: int, g: int, width: int) -> ChannelCost:
    """Frozen ISO bridge equations, counter_physics_v24.py:633-646,680-708.

    Return publication, wake and wave in us. The original module imports OR-Tools
    unconditionally. Keep this path usable in the dependency-free replay process.
    """
    if min(p, w, g, width) < 1 or g > w or width > w:
        raise ValueError("invalid compact counter geometry")
    phi = min(1., max(0., (p - 16) / 16))
    pub = 8.5 * (g - 1) * max(1., p / 16)
    pub += 250 * phi * (p / 16) * max(0., p / w - .5) * max(0, g - 2)
    pub += 312.30 * max(0., (p - 32) / 32) * max(0, g - 2) * max(0., (p + w - 96) / 96)
    return ChannelCost(pub / 1000, 31.269254749391223 * width / 1000, .0005 * (w - ceil(w / g)))


def analytical_iso_us() -> float:
    """Static M32 synchronization skeleton, not a measured exposure fraction.

    Use one join per serial stage, with the c24_t6_p17_hi0 clone widths.
    On the fork only count the W2_B path; never sum parallel branch waits.
    This covers the listed barriers, not every channel of a lowered graph.
    """
    def join(producers, readers):
        cap = 6 if producers <= 17 else 24
        clones = ceil(readers / cap)
        return channel_us(producers, readers, clones, ceil(readers / clones)).total_us

    # Router shards -> reduce, Receive -> W13 MIX -> W2 AIC.
    moe = 75 * (join(16, 32) + join(9, 96) + join(96, 32))
    # W2_A -> W2_B -> Combine_B on the 73 split layers.
    split = 73 * (join(32, 32) + join(32, 32))
    # K8 -> S0 -> O projection and SFA Split4 -> merge.
    attention = 59 * (join(32, 64) + join(64, 32)) + 19 * join(32, 32)
    return moe + split + attention


@dataclass(frozen=True)
class CounterReplay:
    bare_ms: float
    with_iso_ms: float
    iso_total_us: float
    logical: int
    physical: int

    @property
    def exposed_ms(self) -> float:
        return self.with_iso_ms - self.bare_ms


def replay_counters(graph: Mapping, durations_us: Sequence[float]) -> CounterReplay:
    """Replay actual lowered wait_after channels twice, with the same FIFO in both passes."""
    nodes = graph["nodes"]
    flat, offsets = graph["queue_tiles"], graph["queue_offsets"]
    n = len(nodes)
    if (not n or len(durations_us) != n or len(offsets) != 97 or offsets[0] != 0 or offsets[-1] != len(flat)
            or any(a > b for a, b in zip(offsets, offsets[1:])) or any(not 0 <= u < n for u in flat)
            or any(not isfinite(t) or t < 0 for t in durations_us)):
        raise ValueError("expected a 96-lane graph and one nonnegative duration per node")
    mult = Counter(flat)
    # Static sync sentinels carry dependencies but have no FIFO event.
    if any(i not in mult and node.get("op_id") != 65535 for i, node in enumerate(nodes)):
        raise ValueError("missing node from queue")
    readers, writers, groups = defaultdict(list), defaultdict(list), defaultdict(list)
    for i, node in enumerate(nodes):
        for c in node["notify_after"]:
            writers[c].append(i)
        for c in node["wait_after"]:
            readers[c].append(i)
    for c in readers:
        if writers[c]:
            groups[tuple(writers[c])].append(c)
    successors = [[] for _ in nodes]
    indegree = [0] * n
    costs = list(durations_us)
    extra = [0.] * n

    def connect(u, v, delay=0.):
        successors[u].append((v, delay))
        indegree[v] += 1

    for a, b in zip(offsets, offsets[1:]):
        for i in range(a + 1, b):
            if flat[i - 1] != flat[i]:
                connect(flat[i - 1], flat[i])
    total = 0.
    for producers, clones in groups.items():
        widths = [sum(mult[i] for i in readers[c]) for c in clones]
        p = sum(mult[i] for i in producers)
        w, g = sum(widths), len(widths)
        cost = channel_us(p, w, g, max(widths))
        total += cost.total_us
        for u in producers:
            extra[u] += cost.pub_us
        for c, width in zip(clones, widths, strict=True):
            j = len(costs)
            costs.append(0.)
            extra.append(0.)
            successors.append([])
            indegree.append(0)
            for u in producers:
                connect(u, j)
            for v in readers[c]:
                connect(j, v, channel_us(p, w, g, width).wake_us)
                extra[v] += cost.wave_us
    ready = [i for i, degree in enumerate(indegree) if degree == 0]
    bare = [0.] * len(costs)
    paid = bare.copy()
    for u in ready:
        bare[u] += costs[u]
        paid[u] += costs[u] + extra[u]
        for v, delay in successors[u]:
            bare[v] = max(bare[v], bare[u])
            paid[v] = max(paid[v], paid[u] + delay)
            indegree[v] -= 1
            if not indegree[v]:
                ready.append(v)
    if len(ready) != len(costs):
        raise ValueError("cyclic physical DAG")
    return CounterReplay(max(bare) / 1000, max(paid) / 1000, total, len(groups), len(costs) - n)
