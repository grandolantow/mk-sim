"""DP8 arrival conservation and top-16 routed workload generation."""
from math import isfinite
from random import Random
from typing import Iterator, Sequence

from .schema import HardwareProfileV5, WorkloadSpecV5

LayerRows = tuple[tuple[int, ...], ...]


def receive_arrival(outside_ms: Sequence[float], prefix_ms: Sequence[float]) -> tuple[float, tuple[float, ...]]:
    """Full first Receive fan-in (73 on graph 5). Times must share a common origin."""
    if len(outside_ms) != 8 or len(prefix_ms) != 8:
        raise ValueError("expected eight arrivals")
    if any(not isfinite(t) or t < 0 for times in (outside_ms, prefix_ms) for t in times):
        raise ValueError("invalid arrival")
    ready = [a + b for a, b in zip(outside_ms, prefix_ms)]
    release = max(ready)
    return release, tuple(release - t for t in ready)


def routed_layers(spec: WorkloadSpecV5, hw: HardwareProfileV5) -> Iterator[LayerRows]:
    """Actual assignments take priority. The synthetic scenario shares one top-k
    within a request's eight speculative rows. Its uncertainty is NOT a measured
    router distribution. Gamma races give distinct experts without replacement.
    """
    if spec.expert_rows:
        yield from spec.expert_rows
        return
    if spec.arm == "B":
        q, rem = divmod(spec.concurrency * 16, 7)
        rows = tuple(q + (e < rem) for e in range(7))
        for _ in range(75):
            yield (rows,) * 8
        return
    rng = Random(spec.seed)
    for _ in range(75):
        # Larger dispersion gives persistent hotspots and more empty experts.
        weights = [rng.gammavariate(1 / hw.kappa_route, hw.kappa_route) for _ in range(56)]
        counts = [0] * 56
        for _ in range(spec.concurrency):
            order = sorted(range(56), key=lambda e: rng.expovariate(weights[e]) if weights[e] else float("inf"))
            for e in order[:16]:
                counts[e] += 8
        yield tuple(tuple(counts[i:i + 7]) for i in range(0, 56, 7))
