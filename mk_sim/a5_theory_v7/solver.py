"""Exact resource relaxation and causal windows for declared, fixed algorithms."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from graphlib import TopologicalSorter
from math import ceil

from .evidence import ALLOWED, NS, SKU, Capacity, digest, exact, integer
from .sku_registry import link
from .sram_paths import path
from .vector_isa import lookup, port_cycles

TIERS = ("A_global", "A_semantic", "A_partition", "A_ABI")


@dataclass(frozen=True)
class ExecutionContract:
    tier: str
    sku: str
    endpoint: str
    constraints: tuple[str, ...]
    bindings: tuple[tuple[str, str | int], ...]

    def __post_init__(self):
        if (not self.constraints or len(dict(self.bindings)) != len(self.bindings)
                or any(not k or type(v) not in (str, int) or v == "" for k, v in self.bindings)):
            raise ValueError("missing or conflicting contract bindings")

    @property
    def identity(self):
        return digest(self)


def contracts(sku, identity):
    sku.validate()
    facts = (
        dict(domains=8, requests=8, tokens_per_request=8, prefix=8960, moe_layers=75, experts=56,
             distinct_topk=16, drops=0, encoding="fixed", cold="static_weights", logits="full_BF16",
             endpoint_state="factors_only", prefetch_before_window="forbidden"),
        dict(TP=1, DP=8, EP=8, backbone="local_replicated", expert_placement="fixed"),
        dict(experts_per_rank=7, lmhead="8_equal_local_shards"),
        dict(K17_tiles=55, B8="per_expert_BF16", origin=identity["origin_rank0_sha256"],
             plan=identity["plan_sha256"], manifest=identity["source_manifest_sha256"]),
    )
    restrictions = (
        ("8 HBM domains", "10T E56 W8 per request, 8 requests, prefix 8960", "full BF16 logits",
         "fixed numerical encoding, direct mandatory weight information, distinct role storage except documented aliases",
         "75 MoE layers, 16 distinct experts per token, no drops", "single window cold weights, no pre-window fetch",
         "KDA factors only, full replay outside endpoint"),
        ("TP1 DP8 EP8, replicated backbone on all ranks, local cold reads", "fixed expert ownership"),
        ("7 local experts per rank", "8 equal BF16 vocabulary shards, local cold reads"),
        ("K17 55 tiles per shard, B8 per-expert BF16 return, fixed protocol",),
    )
    result = []
    for i, tier in enumerate(TIERS):
        result.append(ExecutionContract(tier, sku.key, "target_graph_device",
                                        sum(restrictions[:i+1], ()),
                                        tuple(fact for row in facts[:i+1] for fact in row.items())))
    validate_contracts(result)
    return result


def _strict_subset(parent, child):
    return ((parent.sku, parent.endpoint) == (child.sku, child.endpoint)
            and set(parent.constraints) < set(child.constraints)
            and set(parent.bindings) < set(child.bindings))


def validate_contracts(items):
    if tuple(c.tier for c in items) != TIERS:
        raise ValueError("missing or out-of-order tier")
    for parent, child in zip(items, items[1:]):
        if not _strict_subset(parent, child):
            raise ValueError("incompatible execution classes")


def inherit(parent, child, lower, candidates):
    if (TIERS.index(child.tier) != TIERS.index(parent.tier)+1 or
            not _strict_subset(parent, child)):
        raise ValueError("invalid certificate inheritance")
    return max([exact(lower), *map(exact, candidates)])


def compare(value_ms, lower_ms, observed_identity, expected_identity, *, prediction=False):
    if not expected_identity or observed_identity != expected_identity or value_ms is None or lower_ms is None:
        return dict(status="unpaired", signed_residual_ms=None, speedup_ceiling=None, bound_violation=None)
    u, l = exact(value_ms), exact(lower_ms)
    if l <= 0 or u < 0:
        raise ValueError("invalid comparison")
    return dict(status="BOUND_VIOLATION" if u < l else "COMPATIBLE", signed_residual_ms=u-l,
                value_ms=u, lower_ms=l, bound_violation=u < l,
                speedup_ceiling=None if prediction or u < l else Fraction(ceil(100*u/l), 100))


def compare_windows(pairs):
    from statistics import median
    if not pairs:
        raise ValueError("no paired windows")
    results = [compare(u, l, a, b) for u, l, a, b in pairs]
    if any(x["status"] == "unpaired" for x in results):
        return {"status": "unpaired", "windows": results}
    return dict(status="BOUND_VIOLATION" if any(x["bound_violation"] for x in results) else "COMPATIBLE",
                windows=results, ratio_of_medians=median(x["value_ms"] for x in results) /
                median(x["lower_ms"] for x in results),
                median_of_ratios=median(x["value_ms"]/x["lower_ms"] for x in results))


def capacity_cut(unique_bytes, eligible_storage, *, all_locations_proven=False):
    """Distinct data not retainable at a cut, including storage on other cores and in flight."""
    if all_locations_proven is not True:
        return None
    return max(0, integer(unique_bytes) - sum(integer(x) for x in eligible_storage))


def window_bytes(allocations, eligible_storage=None, *, wait_before_load=False,
                 bypass_verified=False, source_witness=None):
    """Static prefetch is legal unless the very same access has a proved late load."""
    unique = union_bytes(allocations)
    if source_witness and wait_before_load is True and bypass_verified is True:
        return unique
    if not source_witness or eligible_storage is None:
        return None
    return capacity_cut(unique, eligible_storage, all_locations_proven=True)


def union_bytes(intervals):
    """Each storage ID must have independent evidence of disjointness."""
    end, total = {}, 0
    for storage, start, size in sorted(intervals):
        if not storage:
            raise ValueError("unidentified storage")
        stop = integer(start) + integer(size)
        total += max(0, stop - max(start, end.get(storage, 0)))
        end[storage] = max(stop, end.get(storage, 0))
    return total


def time_ns(quantity, cap, sku, resource, unit, proof_class=SKU):
    rate = cap.rate(proof_class, sku.key, resource, unit)
    if resource != "TX" and cap != sku.rate(resource):
        raise ValueError("unregistered capacity")
    if resource == "TX" and cap not in (link(sku, 350), link(sku, 400)):
        raise ValueError("unregistered topology")
    return integer(quantity)*NS/rate if rate else None


def wave_ns(sku, mode, tiles, flops_each, lanes=None):
    n = sku.aic if lanes is None else lanes
    if not sku.aic or integer(n, 1) > sku.aic:
        raise ValueError("unverified lane count")
    count = -(-integer(tiles, 1)//n)
    name = "CUBE_" + mode
    return time_ns(count*integer(flops_each, 1)*sku.aic, sku.rate(name), sku, name, "FLOP/s")


def network_cut_ns(matrix, sku, tx_gbs, cuts=()):
    """Per-rank TX/RX plus directed cuts under a symmetric link scenario."""
    p = len(matrix)
    if not p or any(len(row) != p for row in matrix):
        raise ValueError("square traffic matrix required")
    edges = {(i, j): integer(x) for i, row in enumerate(matrix) for j, x in enumerate(row) if i != j}
    capacity = link(sku, tx_gbs).rate(SKU, sku.key, "TX", "B/s")
    loads = [sum(x for e, x in edges.items() if e[axis] == r) for axis in (0, 1) for r in range(p)]
    lower = max(loads)*NS/capacity
    for side, cap in cuts:
        if not side or not set(side) < set(range(p)) or not isinstance(cap, Capacity):
            raise ValueError("invalid cut")
        if cap.scope != "cut/" + ",".join(map(str, sorted(side))):
            raise ValueError("capacity for another directed cut")
        bps = cap.rate(SKU, sku.key, "directed_cut", "B/s")
        if bps is None:
            continue
        crossing = sum(x for (i, j), x in edges.items() if i in side and j not in side)
        lower = max(lower, crossing*NS/bps)
    return lower


@dataclass(frozen=True)
class Event:
    name: str
    resource: str
    quantity: int
    unit: str
    after: tuple[str, ...] = ()
    port_counts: tuple[int, int, int] | None = None
    grade: str = "A"
    route: str | None = None

    def __post_init__(self):
        if self.grade not in ALLOWED[SKU]:
            raise ValueError("unqualified work cannot be priced")


def solve(sku, events, *, tx_gbs=None, vector_cores=None, cube_lanes=None):
    """Edges are full completion barriers. Split streaming stages into chunks before linking."""
    sku.validate()
    by_name = {e.name: e for e in events}
    if len(by_name) != len(events) or any(dep not in by_name for e in events for dep in e.after):
        raise ValueError("duplicate event or unknown dependency")
    graph = TopologicalSorter({e.name: e.after for e in events})
    totals, finish, unknown = {}, {}, []
    vc = sku.aiv if vector_cores is None else vector_cores
    if vector_cores is not None and (not sku.aiv or not 1 <= integer(vc) <= sku.aiv):
        raise ValueError("invalid vector parallelism")
    if cube_lanes is not None and (not sku.aic or not 1 <= integer(cube_lanes) <= sku.aic):
        raise ValueError("invalid cube parallelism")
    for name in graph.static_order():
        e = by_name[name]
        r, q = e.resource, integer(e.quantity)
        if e.route and path(sku, e.route) != r:
            raise ValueError("route and hardware engine mismatch")
        group, cost = r, None
        if r.startswith("CUBE_") or r == "HBM":
            unit = "B" if r == "HBM" else "FLOP"
            if e.unit != unit:
                raise ValueError("resource unit mismatch")
            cost = time_ns(q, sku.rate(r), sku, r, unit+"/s")
            if r != "HBM":
                group = "shared_Cube"
                if cube_lanes and cost is not None:
                    cost = cost*sku.aic/cube_lanes
        elif r == "TX" and tx_gbs is not None:
            if e.unit != "B":
                raise ValueError("TX must use bytes")
            cost = time_ns(q, link(sku, tx_gbs), sku, r, "B/s")
        elif r.startswith("VF/") and sku.a5:
            if e.unit != "elements":
                raise ValueError("vector work must use elements")
            rate = lookup(*r.split("/")[1:])
            if rate:
                cost = rate.cycles(q, vc)*NS/(sku.clock_mhz*10**6)
        elif r == "UB_VL" and sku.a5:
            if e.unit != "VL" or not e.port_counts or sum(e.port_counts[:2]) != q:
                raise ValueError("expected UB VL")
            cost = Fraction(port_cycles(*e.port_counts, vc)*NS, sku.clock_mhz*10**6)
            group = "UB_VL/" + name  # rounded windows cannot be summed across independent streams
        if cost is None:
            unknown.append(f"{name}: {q} {e.unit} / P[{r}]")
            cost = Fraction()
        else:
            totals[group] = totals.get(group, Fraction()) + cost
        finish[name] = cost + max((finish[x] for x in e.after), default=Fraction())
    if not totals:
        return dict(status="SYMBOLIC_ONLY", lower_ns=None, unknown=unknown, resources_ns={})
    bounds = dict(totals, critical_path=max(finish.values()))
    return dict(status="CONDITIONAL", lower_ns=max(bounds.values()), resources_ns=totals,
                critical_path_ns=bounds["critical_path"], unknown=unknown,
                dominant=[k for k, t in bounds.items() if t == max(bounds.values())],
                assumptions=["SKU clock and bandwidth scenarios", "direct shared Cube issue pool",
                             "only explicit full barriers serialize work; other resources may overlap"])
