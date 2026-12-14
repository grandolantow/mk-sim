"""Exact resource certificates for the Ascend 950DT and the frozen P9-B graph.

Profile samples are read by observation functions only. Graph shapes, queues,
source-proven allocation identities and declared capacity ceilings drive proofs.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import tarfile
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[3]
DS7 = ROOT / '.glm53-integration/mk-dspark-118'
P9B = DS7 / 'ds7-116-p9b-sub28-8card-evidence'
PROFILE = ROOT / 'outputs/118-p9b-8card-profile-20261211'
HARDWARE = ROOT / 'simulator/llm-sim/config/hardware/A5-POD-DT-8P.json'
OP = '.glm53-integration/mk-dspark-118/examples/operators/'
PLAN = 'w8-owner-opt-wave-p9b.plan'
TIERS = ('A_global', 'A_semantic', 'A_partition', 'A_ABI')
NS = 10**9
RANKS = tuple(range(8))
GRAPH_ENDPOINT = 'target_graph_device'
CRITICAL_STAT = 'median_window_max_rank'
DECLARED_PEAKS = {'FP4': 1_949_696_000_000_000, 'FP8': 974_848_000_000_000,
                  'BF16': 487_424_000_000_000, 'FP32': 243_712_000_000_000}
ON_CHIP = {'L1': 512 * 1024, 'L0A': 64 * 1024, 'L0B': 64 * 1024,
           'L0C': 256 * 1024, 'UB': 256 * 1024, 'L2': 128 * 1024**2}
FAMILIES = ('MoE W13/W2', 'KDA', 'C8 Attention', 'Dense/Shared GEMM', 'Split-K Router',
            'mHC', 'LMHead', 'B8 SHMEM', 'TP AllReduce')


@dataclass(frozen=True)
class ResourceCapacity:
    resource: str
    value_si: int | None
    unit: str
    scope: str
    evidence_kind: str
    source_ref: str
    is_proven_upper_capacity: bool
    conditions: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExecutionContract:
    model_id: str
    numerical_contract: str
    topology: str
    active_dp_ranks: tuple[int, ...]
    window_rows: int
    prefix_tokens: int
    endpoint: str
    output_contract: str
    backbone_placement: str
    lmhead_placement: str
    kda_state_contract: str
    residency_contract: str
    routing_digest: str | None = None
    graph_digest: str | None = None
    plan_digest: str | None = None


@dataclass(frozen=True)
class ResourceDemand:
    rank: int
    layer: int | None
    op_id: int
    family: str
    resource: str
    quantity: int
    unit: str
    demand_kind: str
    minimum_tier: str
    allocation_id: str | None
    proof_rule: str
    source_ref: str
    static_weight: bool = False
    conditions: tuple[str, ...] = ()


@dataclass(frozen=True)
class DependencyEdge:
    producer: str
    consumer: str
    edge_kind: str
    minimum_tier: str
    completion_event: str
    consumption_event: str
    source_ref: str


@dataclass(frozen=True)
class BoundCertificate:
    rule_id: str
    tier: str
    endpoint: str
    resource: str
    lower_ns: Fraction | None
    symbolic_expression: str | None
    assumptions: tuple[str, ...]
    evidence_refs: tuple[str, ...]
    falsification_conditions: tuple[str, ...]
    status: str
    relaxed_symbolic_edges: tuple[str, ...] = ()


@dataclass(frozen=True)
class SRAMBuffer:
    name: str
    size: int
    start: int
    end: int
    alignment: int = 1


@dataclass(frozen=True)
class WindowWork:
    event: str
    demand: ResourceDemand
    wait_before_load: bool = False
    l2_cache_bypass: bool = False
    proof_ref: str | None = None


def _exact(value):
    if isinstance(value, bool):
        raise ValueError('A boolean is not a numeric measurement')
    return Fraction(str(value))


def ceil_speedup(upper, lower) -> Fraction:
    upper, lower = _exact(upper), _exact(lower)
    if upper <= 0 or lower <= 0:
        raise ValueError('Speedup requires a positive observation and lower bound')
    return Fraction(math.ceil(100 * upper / lower), 100)


def _json(path):
    return json.loads(path.read_bytes())


def file_sha256(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _ref(path: Path) -> str:
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()


def load_a5_capacity_evidence(config: Path = HARDWARE, profile: Path = PROFILE) -> dict:
    raw = _json(config)
    devices = {}
    for p in sorted((profile / 'profile').rglob('info.json.*')):
        if not p.suffix[1:].isdigit():
            continue
        for row in _json(p)['DeviceInfo']:
            rank = int(row['id'])
            if rank in devices:
                raise ValueError(f'Duplicate DeviceInfo for device {rank}')
            devices[rank] = {'source': _ref(p), **{key: int(row[key]) for key in
                             ('ai_core_num', 'aiv_num', 'aic_frequency', 'aiv_frequency')}}
    reference = _ref(config)
    rates = {
        'HBM': ResourceCapacity('HBM', int(_exact(raw['mem_bw']) * 10**12), 'B/s', 'rank',
                                'SKU_RATED_PEAK', reference, True, ('950DT 4 TB/s SKU',)),
    }
    for direction in ('TX', 'RX'):
        key = 'HCCS_' + direction
        rates[key] = ResourceCapacity(key, int(_exact(raw['intra_bw_8p']) * NS), 'B/s', 'rank/direction',
                                      'DECLARED_TOPOLOGY_ASSUMPTION', reference, True,
                                      ('8P configured directional peak; not measured',))
    for dtype, peak in DECLARED_PEAKS.items():
        key = 'Cube_' + dtype
        rates[key] = ResourceCapacity(key, peak, 'FLOP/s', 'rank/shared Cube issue pool',
                                      'DECLARED_PEAK_ASSUMPTION', reference + '; theoretical_bounds.SiliconCapacitySpec',
                                      True, ('Conditional ceiling for the selected instruction mode',))
    rates['Cube_HF32'] = replace(rates['Cube_FP32'], resource='Cube_HF32',
                                  value_si=max(DECLARED_PEAKS['FP32'], DECLARED_PEAKS['BF16']),
                                  conditions=('Conditional HF32 peak at most declared BF16 ceiling',))
    unknown = ('MTE1', 'MTE2', 'MTE3', 'FixPipe', 'L2_bandwidth', 'Scalar', 'Vector_instructions')
    for key in unknown:
        rates[key] = ResourceCapacity(key, None, 'unknown', 'per-core or interconnect', 'UNVERIFIED', reference, False)
    return {'devices': devices, 'rates': rates, 'sram_bytes': {**ON_CHIP, 'L2': raw['l2_cache'] * 1024**2},
            'config': raw, 'config_source': reference, 'software_ub_budget_bytes': 192 * 1024,
            'sram_evidence': {
                'L1_L0': OP + 'glm53_10t_w2_mxfp4_v2/w2_mxfp4_v2_tiling.h',
                'UB': OP + 'glm53_10t_w13_cube_ub_v2/w13_cube_ub_v2.cpp',
                'official_storage_capacities': 'https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/compiler/ptoisa/docs/isa/TASSIGN.md',
                'architecture': 'https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_10_00065.html',
            }, 'frequency_scope': 'profiled device configuration, not a proven upper clock'}


def validate_hardware_capacity_contract(evidence: dict) -> dict:
    devices = evidence['devices']
    fields = ('ai_core_num', 'aiv_num', 'aic_frequency', 'aiv_frequency')
    if set(devices) != set(RANKS) or any(tuple(row[k] for k in fields) != (32, 64, 1650, 1650)
                                        for row in devices.values()):
        raise ValueError('P9-B requires eight DeviceInfo rows with 32 AIC, 64 AIV and 1650 MHz')
    return evidence


def validate_sram_liveness(buffers, physical, *, reserved=0, runtime=0, other_live=0) -> dict:
    values = (physical, reserved, runtime, other_live)
    if any(type(x) is not int or x < 0 for x in values):
        raise ValueError('SRAM capacities must be nonnegative integer bytes')
    usable = physical - reserved - runtime - other_live
    changes = Counter()
    for item in buffers:
        if (any(type(x) is not int for x in (item.size, item.start, item.end, item.alignment))
                or item.size < 0 or item.end <= item.start or item.alignment <= 0):
            raise ValueError(f'Invalid SRAM buffer interval: {item}')
        aligned = (item.size + item.alignment - 1) // item.alignment * item.alignment
        changes[item.start] += aligned
        changes[item.end] -= aligned
    current = peak = 0
    for tick in sorted(changes):
        current += changes[tick]
        peak = max(peak, current)
    if peak > usable:
        raise ValueError(f'SRAM live set {peak} B exceeds usable capacity {usable} B')
    return {'physical_bytes': physical, 'usable_bytes': usable, 'peak_live_bytes': peak}


def _certificate(rule, tier, endpoint, resource, value, refs=(), assumptions=(), *, expression=None):
    refs = tuple(dict.fromkeys(refs))
    assumptions = tuple(dict.fromkeys(assumptions))
    if value is not None and (value < 0 or not refs):
        raise ValueError('A numeric certificate needs nonnegative work and provenance')
    status = 'SYMBOLIC_ONLY' if value is None else 'CONDITIONAL' if assumptions else 'PROVEN'
    return BoundCertificate(rule, tier, endpoint, resource, value, expression, assumptions, refs,
                            ('Changed execution contract, capacity ceiling or mandatory-work proof',), status)


def _eligible(demand, tier):
    return TIERS.index(demand.minimum_tier) <= TIERS.index(tier)


def _unique_demands(demands):
    seen = {}
    for item in demands:
        if type(item.quantity) is not int or item.quantity < 0:
            raise ValueError(f'Invalid resource quantity: {item.quantity!r}')
        if item.allocation_id is not None:
            key = item.rank, item.resource, item.demand_kind, item.allocation_id
            if key in seen:
                if seen[key] != item.quantity:
                    raise ValueError(f'Inconsistent aliases for {item.allocation_id}')
                continue
            seen[key] = item.quantity
        yield item


def qualified_capacity(capacity, unit, *, required=False, resource=None):
    """Only verified or explicitly declared upper capacities may price work."""
    eligible = (isinstance(capacity, ResourceCapacity) and capacity.is_proven_upper_capacity is True
                and isinstance(capacity.evidence_kind, str)
                and not capacity.evidence_kind.upper().startswith('UNVERIFIED')
                and capacity.value_si is not None)
    if not eligible:
        if required:
            raise ValueError(f'Unqualified upper capacity: {getattr(capacity, "resource", capacity)!r}')
        return None
    if resource is not None and capacity.resource != resource:
        raise ValueError(f'Capacity identity mismatch for {resource}')
    if type(capacity.value_si) is not int or capacity.value_si <= 0 or capacity.unit != unit + '/s':
        raise ValueError(f'Incompatible resource capacity for {capacity.resource}')
    return capacity.value_si


def capacity_bound_ns(quantity, capacity, unit, *, parallelism=1, required=False, resource=None):
    if type(quantity) is not int or quantity < 0 or type(parallelism) is not int or parallelism <= 0:
        raise ValueError('Resource bound requires integer work and positive parallelism')
    peak = qualified_capacity(capacity, unit, required=required, resource=resource)
    return Fraction(quantity * NS, peak * parallelism) if peak is not None else None


def compute_resource_work_bound(demands, capacities, tier='A_semantic', endpoint=GRAPH_ENDPOINT):
    totals = Counter()
    refs = []
    conditions = []
    unqualified = set()
    for item in _unique_demands(d for d in demands if _eligible(d, tier)):
        if item.demand_kind not in {'MANDATORY_HBM_READ', 'MANDATORY_HBM_WRITE', 'CUBE_FLOP', 'NETWORK_TX',
                                    'NETWORK_RX', 'VECTOR_INSTRUCTION', 'SCALAR_INSTRUCTION', 'MANDATORY_PIPE_BYTES'}:
            continue
        if item.resource == 'HBM' and item.demand_kind not in {'MANDATORY_HBM_READ', 'MANDATORY_HBM_WRITE'}:
            continue
        cap = capacities.get(item.resource)
        time = capacity_bound_ns(item.quantity, cap, item.unit, resource=item.resource)
        if time is None:
            if item.resource in capacities:
                unqualified.add(item.resource)
            continue
        group = 'Cube' if item.resource.startswith('Cube_') else item.resource
        totals[item.rank, group] += time
        refs.extend((item.source_ref, cap.source_ref))
        conditions.extend((*item.conditions, *cap.conditions))
    if unqualified:
        conditions.append('Unqualified upper capacities: ' + ', '.join(sorted(unqualified)))
    return _certificate('resource_work', tier, endpoint, 'per_rank_max', max(totals.values()) if totals and not unqualified else None,
                        refs, conditions, expression='max over rank and shared resource group of sum D/P')


def compute_partition_wave_bound(tile_count, tile_work, lanes, capacity, *, tier='A_partition',
                                 endpoint=GRAPH_ENDPOINT, source_ref, capacity_lanes=1):
    if TIERS.index(tier) < TIERS.index('A_partition'):
        raise ValueError('Fixed wave geometry requires A_partition or A_ABI')
    if any(type(n) is not int or n <= 0 for n in (tile_count, tile_work, lanes, capacity_lanes)):
        raise ValueError('Wave geometry must contain positive integers')
    value = capacity_bound_ns(math.ceil(Fraction(tile_count, lanes)) * tile_work * capacity_lanes, capacity, 'FLOP')
    return _certificate('fixed_equal_tiles_wave', tier, endpoint, capacity.resource, value,
                        (source_ref, capacity.source_ref), capacity.conditions,
                        expression='ceil(tiles / lanes) * work_per_tile / per_lane_peak')


def compute_pipeline_bound(stages, tier='A_partition', *, endpoint=GRAPH_ENDPOINT, source_ref, assumptions=()):
    if TIERS.index(tier) < TIERS.index('A_partition'):
        raise ValueError('Fixed pipeline stages require A_partition or A_ABI')
    if not stages or any(len(stage) != 3 for stage in stages):
        raise ValueError('Each chunk needs three pipeline stages')
    if any(x is None for stage in stages for x in stage):
        value = None
    else:
        a, b, c = zip(*(tuple(_exact(x) for x in stage) for stage in stages))
        if min(*a, *b, *c) < 0:
            raise ValueError('Pipeline stage floors must be nonnegative')
        value = max(min(a) + sum(b) + min(c), sum(a) + min(y + z for y, z in zip(b, c)),
                    min(x + y for x, y in zip(a, b)) + sum(c))
    return _certificate('three_stage_pipeline', tier, endpoint, 'pipeline', value, (source_ref,), assumptions,
                        expression='max(min(a)+sum(b)+min(c), sum(a)+min(b+c), min(a+b)+sum(c))')


def build_resource_dependency_graph(edges, tier='A_ABI', *, events=()):
    """Build and topologically validate the event DAG for a legal implementation class."""
    nodes = dict.fromkeys(events)
    successors = defaultdict(set)
    incoming = Counter()
    admitted = []
    abi_only = {'BUFFER_REUSE', 'CROSS_CORE_EVENT', 'GM_COUNTER', 'PIPE_EVENT'}
    physical = {'TRUE_DATA', 'REDUCTION', 'FIXED_TILE', 'REMOTE_READY', *abi_only}
    for edge in edges:
        if edge.edge_kind in {'OBSERVED_WAIT', 'FIFO_ORDER'}:
            continue
        if edge.edge_kind not in physical or not edge.source_ref:
            raise ValueError(f'Unproved dependency kind: {edge.edge_kind}')
        scope = TIERS.index(edge.minimum_tier)
        minimum = 3 if edge.edge_kind in abi_only else 2 if edge.edge_kind == 'FIXED_TILE' else 0
        if scope < minimum:
            raise ValueError(f'Dependency {edge.edge_kind} used outside eligible tier')
        if scope > TIERS.index(tier):
            continue
        nodes.update(dict.fromkeys((edge.producer, edge.consumer)))
        admitted.append(edge)
        if edge.consumer not in successors[edge.producer]:
            successors[edge.producer].add(edge.consumer)
            incoming[edge.consumer] += 1
    ready = deque(node for node in nodes if incoming[node] == 0)
    order = []
    while ready:
        node = ready.popleft()
        order.append(node)
        for other in sorted(successors[node]):
            incoming[other] -= 1
            if incoming[other] == 0:
                ready.append(other)
    if len(order) != len(nodes):
        raise ValueError('Resource dependency graph contains a cycle')
    return {'tier': tier, 'order': order, 'successors': successors, 'edges': tuple(admitted)}


def compute_dependency_critical_path_bound(graph, event_costs=None, *, windows=None, endpoint=GRAPH_ENDPOINT):
    """Compose numeric event/window floors and explicitly record symbolic relaxations."""
    costs = event_costs or {}
    windows = windows or {}
    order = graph['order']
    distance = {}
    indices = {node: index for index, node in enumerate(order)}
    by_start = defaultdict(list)
    if costs.keys() - indices.keys():
        raise ValueError('Critical path event costs must name events of the DAG')
    labeled = [(f'event:{node}', cert) for node, cert in costs.items()]
    labeled.extend((f'window:{left}->{right}', cert) for (left, right), cert in windows.items())
    relaxed = []
    for label, cert in labeled:
        if cert.status not in {'PROVEN', 'CONDITIONAL', 'SYMBOLIC_ONLY'} or cert.endpoint != endpoint:
            raise ValueError('Critical path accepts physical certificates on one endpoint only')
        if TIERS.index(cert.tier) > TIERS.index(graph['tier']):
            raise ValueError('Critical path certificate is outside the graph tier')
        if (cert.status == 'SYMBOLIC_ONLY') != (cert.lower_ns is None):
            raise ValueError('Critical path certificate has inconsistent numeric status')
        if cert.lower_ns is None:
            relaxed.append(f'{label} ({cert.rule_id}, {cert.resource})')
        relaxed.extend(f'{label}/{edge}' for edge in cert.relaxed_symbolic_edges)
    for (left, right), cert in windows.items():
        if (left not in indices or right not in indices or indices[left] >= indices[right]
                or right not in _reachable(graph['successors'], left)):
            raise ValueError('Window endpoints must be ordered events of the DAG')
        if cert.lower_ns is not None:
            by_start[left].append((right, cert.lower_ns))

    def advance(node, candidate):
        previous = distance.get(node)
        if candidate is not None and (previous is None or candidate > previous):
            distance[node] = candidate

    for node in order:
        start = distance.get(node)
        cost = costs[node].lower_ns if node in costs else None
        finish = start if cost is None else (cost if start is None else start + cost)
        advance(node, finish)
        for other in graph['successors'].get(node, ()):
            advance(other, finish)
        for other, cost in by_start[node]:
            advance(other, cost if start is None else start + cost)
    refs = [edge.source_ref for edge in graph['edges']]
    refs.extend(ref for _, cert in labeled for ref in cert.evidence_refs)
    assumptions = [a for _, cert in labeled for a in cert.assumptions]
    assumptions.extend(f'Symbolic floor relaxed: {edge}' for edge in relaxed)
    bound = _certificate('dependency_critical_path', graph['tier'], endpoint, 'event_DAG',
                         max(distance.values(), default=None), refs, assumptions,
                         expression='longest path with resource-window edges')
    return replace(bound, relaxed_symbolic_edges=tuple(dict.fromkeys(relaxed)))


def _reachable(arcs, start):
    pending = [start]
    seen = set()
    while pending:
        for event in arcs.get(pending.pop(), ()):
            if event not in seen:
                seen.add(event)
                pending.append(event)
    return seen


def compute_dependency_window_bound(graph, left, right, work, capacities, *,
                                    on_chip_bytes=None, spill_proof_ref=None, endpoint=GRAPH_ENDPOINT):
    """Charge only work proven to fit between the boundary events.

    Static weights may arrive before the left boundary. A proven capacity cut
    charges only the overflow. Full in-window charging also requires the fixed
    ABI wait-before-load and bypass witnesses for the same load.
    """
    tier = graph['tier']
    work = tuple(work)
    if left not in graph['order'] or right not in graph['order'] or left == right:
        raise ValueError('Window requires distinct, known boundary events')
    if on_chip_bytes is not None and (type(on_chip_bytes) is not int or on_chip_bytes < 0 or not spill_proof_ref):
        raise ValueError('A capacity cut needs an integer upper capacity and a physical spill witness')
    before = defaultdict(set)
    for parent, children in graph['successors'].items():
        for child in children:
            before[child].add(parent)
    enclosed = _reachable(graph['successors'], left) & _reachable(before, right)
    charge = []
    static_by_rank = defaultdict(list)
    for item in work:
        demand = item.demand
        if item.event not in enclosed or not _eligible(demand, tier):
            continue
        if demand.resource == 'HBM' and demand.static_weight and demand.demand_kind == 'MANDATORY_HBM_READ':
            static_by_rank[demand.rank].append(item)
        else:
            charge.append(demand)
    for rank, items in static_by_rank.items():
        mandatory = [item.demand for item in items if tier == 'A_ABI' and item.proof_ref
                     and item.wait_before_load is True and item.l2_cache_bypass is True]
        charge.extend(mandatory)
        fixed_ids = {d.allocation_id for d in mandatory if d.allocation_id is not None}
        prefetched = [item.demand for item in items if item.demand not in mandatory
                      and item.demand.allocation_id not in fixed_ids]
        if on_chip_bytes is not None and prefetched:
            # Full-span reads of distinct static allocations only. Without an
            # allocation identity they may alias, so credit no overflow for them.
            distinct = list(_unique_demands(d for d in prefetched if d.allocation_id is not None))
            overflow = max(0, sum(d.quantity for d in distinct) - on_chip_bytes)
            if overflow:
                charge.append(ResourceDemand(rank, None, -1, 'capacity_cut', 'HBM', overflow, 'B',
                                             'MANDATORY_HBM_READ', tier, None, 'prefetch capacity overflow',
                                             spill_proof_ref, conditions=('all eligible prefetch storage included',)))
    bound = compute_resource_work_bound(charge, capacities, tier, endpoint)
    refs = tuple(item.proof_ref for item in work if item.proof_ref and item.demand in charge)
    refs += tuple(edge.source_ref for edge in graph['edges'])
    return replace(bound, rule_id='dependency_window', evidence_refs=tuple(dict.fromkeys((*bound.evidence_refs, *refs))))


def _tar_json(archive, name):
    with archive.extractfile(name) as stream:
        return json.loads(stream.read())


def load_p9b_capture(evidence_dir: Path = P9B) -> dict:
    """Read the archived static graph and queue receipts without extracting files."""
    capture = evidence_dir / 'capture-evidence.tgz'
    origins, ranks, hashes = {}, {}, {}
    with tarfile.open(capture) as archive:
        for member in archive:
            name = member.name
            origin = re.search(r'/origin-device(\d+)-.*\.json$', name)
            rank = re.search(r'/dspark-w8-rank(\d+)-[^/]+/', name)
            if origin:
                device = int(origin[1])
                if device in origins:
                    raise ValueError(f'Duplicate origin map for rank {device}')
                raw = archive.extractfile(member).read()
                origins[device] = json.loads(raw)
                hashes[device] = {'sha256': hashlib.sha256(raw).hexdigest(), 'member': name}
            elif rank and (name.endswith(('/capture.json', '/audit.json')) or '/prepared-static-sync-' in name):
                key = 'prepared' if '/prepared-static-sync-' in name else Path(name).stem
                values = ranks.setdefault(int(rank[1]), {})
                if key in values:
                    raise ValueError(f'Duplicate rank evidence for {rank[1]}: {key}')
                raw = archive.extractfile(member).read()
                values[key] = json.loads(raw)
                values[key + '_sha256'] = hashlib.sha256(raw).hexdigest()
                values[key + '_member'] = name
                if key == 'prepared':
                    normalized = re.sub(rb'("prepare_(?:pid|revision)"\s*:\s*)\d+', rb'\g<1>0', raw)
                    values['normalized_native_sha256'] = hashlib.sha256(normalized).hexdigest()
            elif name == PLAN:
                archived_plan = archive.extractfile(member).read()
            elif name == 'capture/plan-summary.json':
                planner = _tar_json(archive, member)
    plan_path = evidence_dir / PLAN
    header, offsets, queue = plan_path.read_text(encoding='utf-8').splitlines()
    summary = _json(evidence_dir / 'summary.json')
    capture_sha = file_sha256(capture)
    if summary['archive_sha256'][capture.name] != capture_sha:
        raise ValueError('Capture archive digest changed')
    return {'source': _ref(capture), 'capture_sha256': capture_sha, 'origins': origins,
            'origin_evidence': hashes, 'ranks': ranks, 'plan_source': _ref(plan_path),
            'plan_sha256': file_sha256(plan_path), 'archive_plan_sha256': hashlib.sha256(archived_plan).hexdigest(),
            'plan_header': header, 'plan_offsets': list(map(int, offsets.split())),
            'plan_queue': list(map(int, queue.split())), 'planner': planner,
            'source_manifest_sha256': file_sha256(evidence_dir / 'artifacts.sha256')}


def validate_p9b_capture_identity(capture):
    if set(capture['origins']) != set(RANKS) or set(capture['ranks']) != set(RANKS):
        raise ValueError('P9-B capture must include exactly eight origins and queues')
    if capture['plan_sha256'] != capture['archive_plan_sha256']:
        raise ValueError('Archived and stand-alone plans differ')
    planner_sha = capture['planner'].get('plan_sha256')
    if planner_sha is not None and planner_sha != capture['plan_sha256']:
        raise ValueError('Planner summary belongs to another owner plan')
    expected = capture['origins'][0]
    expected_native = capture['ranks'][0]['normalized_native_sha256']
    if [x['op_id'] for x in expected] != list(range(len(expected))):
        raise ValueError('Origin graph op IDs must be contiguous and unique')
    for rank, row in capture['ranks'].items():
        native = row['capture']['native_prepare']
        if (capture['origins'][rank] != expected or row['capture']['rank'] != rank
                or row['normalized_native_sha256'] != expected_native
                or row['prepared_sha256'] != native['sha256'] or row['prepared']['graph_id'] != native['graph_id']
                or row['prepared']['prepare_pid'] != row['capture']['pid']
                or row['prepared']['prepare_revision'] != native['revision']):
            raise ValueError(f'Origin/prepare identity mismatch on rank {rank}')
    return {'status': 'verified', 'plan_sha256': capture['plan_sha256'],
            'origin_rank0_sha256': capture['origin_evidence'][0]['sha256'],
            'capture_sha256': capture['capture_sha256'], 'source_manifest_sha256': capture['source_manifest_sha256']}


def _rank_occurrences(offsets, queue, nodes, cube):
    if len(offsets) != 3 * cube + 1 or offsets != sorted(offsets) or offsets[0] != 0 or offsets[-1] != len(queue):
        raise ValueError('Invalid physical lane offsets')
    owners = defaultdict(list)
    for lane, (start, end) in enumerate(zip(offsets, offsets[1:])):
        for node in queue[start:end]:
            if not 0 <= node < len(nodes) or nodes[node]['op_id'] == 65535:
                raise ValueError(f'Queue owns an invalid or virtual node {node}')
            owners[node].append(lane)
    physical = [node for node in nodes if node['op_id'] != 65535]
    if len(owners) != len(physical) or len({(n['op_id'], n['tile_id']) for n in physical}) != len(physical):
        raise ValueError('Incomplete or duplicate physical tile mapping')
    counts = Counter()
    by_op = defaultdict(Counter)
    for node in physical:
        lanes = owners[node['id']]
        if len(lanes) == 1:
            kind = 'AIC' if lanes[0] < cube else 'AIV'
        elif len(lanes) == 3 and lanes[0] < cube and lanes[1:] == [cube + 2 * lanes[0], cube + 2 * lanes[0] + 1]:
            kind = 'MIX'
        else:
            raise ValueError(f'MIX lane mismatch for node {node["id"]}: {lanes}')
        counts[kind] += 1
        by_op[node['op_id']][kind] += 1
    return counts, by_op


def _k17_stage_proof(graph, k17_ops):
    gather, gemm, exchange = k17_ops
    nodes, offsets, queue = graph['nodes'], graph['queue_offsets'], graph['queue_tiles']
    by_op = {op: [node for node in nodes if node['op_id'] == op] for op in k17_ops}
    incoming = set.intersection(*(set(node['notify_after']) for node in by_op[gather]))
    outgoing = set.intersection(*(set(node['wait_after']) for node in by_op[exchange]))
    if [len(by_op[op]) for op in k17_ops] != [8, 55, 8] or len(incoming) != 1 or len(outgoing) != 1:
        raise ValueError('K17 stage barriers or tile counts differ')
    ga, ex = next(iter(incoming)), next(iter(outgoing))
    cube = graph['block_dim']
    lanes = [[nodes[n] for n in queue[start:end] if nodes[n]['op_id'] == gemm]
             for start, end in zip(offsets[:cube], offsets[1:cube+1])]
    tails = {node['id'] for node in by_op[gemm] if ex in node['notify_after']}
    if (any(not lane or ga not in lane[0]['wait_after'] for lane in lanes)
            or tails != {lane[-1]['id'] for lane in lanes}
            or graph['counters_after'][ga] != 8 or graph['counters_after'][ex] != cube):
        raise ValueError('K17 does not establish complete Gather → GEMM → AllToAll order')
    return {'gather_tiles': 8, 'gemm_tiles': 55, 'exchange_tiles': 8, 'lane_head_waits': cube,
            'lane_tail_notifies': len(tails), 'gather_counter': ga, 'exchange_counter': ex,
            'logical_gemm_fanin': sum(ex in node['notify_before'] for node in by_op[gemm])}


def _layer(row):
    layer = row['layer']
    if layer.startswith('layer'):
        return int(layer[5:])
    if layer.startswith('e56_moe_slot_'):
        return int(layer.removeprefix('e56_moe_slot_')) + 3
    return None


def _family(row, sparse_layers):
    op = row['op']
    layer = _layer(row)
    if op == 'gather_v2':
        return 'Embedding boundary'
    if row['layer'] == 'final_norm':
        return 'Final norm boundary'
    if op.startswith('k17_'):
        return 'LMHead'
    if 'mhc' in op or op.startswith('k16_'):
        return 'mHC'
    if 'router_' in op:
        return 'Split-K Router'
    if op.startswith(('glm53_b8_', 'glm53_10t_moe_finalize_')):
        return 'B8 SHMEM'
    if op == 'dynamic_mx_quant_mxfp4' or op.startswith(('glm53_10t_w13_', 'glm53_10t_w2_')):
        return 'MoE W13/W2'
    if op.startswith('glm53_10t_kda_') or (op == 'glm53_10t_k8_panelnz_w8' and layer not in sparse_layers):
        return 'KDA'
    if op.startswith(('glm53_10t_k13_', 'glm53_10t_swiglu_')) or (op == 'glm53_10t_k11_panelnz_ext_w8' and layer not in sparse_layers):
        return 'Dense/Shared GEMM'
    if layer in sparse_layers and op in {
        'glm53_10t_k8_panelnz_w8', 'glm53_10t_k11_panelnz_ext_w8', 'glm53_10t_c8_cast_hidden_w8',
        'indexer_decode_prepare_weights', 'rms_norm', 'matmulA5_fp8_transB', 'dynamic_mx_quant',
        'matmul_transpose', 'matmul_lmheadA5', 'rms_norm_rope_scatter', 'glm53_10t_c8_indexer_quant_retain_w8',
        'glm53_10t_li_m8_score_shards', 'glm53_10t_li_m8_local_topk', 'glm53_10t_li_m8_merge_topk',
        'expand_pool_topk_and_append_tail', 'glm53_10t_sfa_k14_split4', 'glm53_10t_sfa_k14_combine4',
    }:
        return 'C8 Attention'
    raise ValueError(f'Unmapped P9-B op {row["op_id"]}: {op}')


def _static_dependencies(nodes, entries):
    """Summarize native edges at tile granularity without inferring full-op barriers."""
    counts, within_op = Counter(), 0
    family_arcs = defaultdict(Counter)
    labels = [entries[n['op_id']]['family'] if n['op_id'] != 65535 else 'Virtual counter' for n in nodes]
    for index, node in enumerate(nodes):
        targets = node['successors']
        for successor in targets:
            if not 0 <= successor < len(nodes):
                raise ValueError(f'Node {index} has an invalid successor: {successor}')
            family_arcs[labels[index]][labels[successor]] += 1
            within_op += node['op_id'] == nodes[successor]['op_id'] != 65535
        counts.update({'native_successors': len(targets), 'wait_before': len(node['wait_before']),
                       'notify_before': len(node['notify_before']), 'wait_after': len(node['wait_after']),
                       'notify_after': len(node['notify_after'])})
    return {'minimum_tier': 'A_ABI', 'structure_only': True, 'edge_counts': dict(counts),
            'family_arc_counts': {k: dict(v) for k, v in family_arcs.items()}, 'same_op_successors': within_op,
            'scope': 'native tile/counter DAG evidence; aggregate labels do not imply full-op serialization'}


def extract_p9b_graph_inventory(capture) -> dict:
    identity = validate_p9b_capture_identity(capture)
    rows = capture['origins'][0]
    sparse_layers = {_layer(row) for row in rows if row['op'] == 'glm53_10t_sfa_k14_split4'}
    k17_ops = [row['op_id'] for row in rows if row['op'].startswith('k17_')]
    if [rows[op]['op'] for op in k17_ops] != ['k17_all_gather', 'k17_bf16_nz', 'k17_all_to_all']:
        raise ValueError('K17 target graph stages changed')
    rank_counts, stage_proofs = {}, {}
    for rank in RANKS:
        item = capture['ranks'][rank]
        graph, audit = item['prepared'], item['audit']
        physical = graph['nodes']
        if any(index != node['id'] for index, node in enumerate(physical)):
            raise ValueError(f'Non-contiguous native node IDs on rank {rank}')
        counts, by_op = _rank_occurrences(graph['queue_offsets'], graph['queue_tiles'], physical, graph['block_dim'])
        if (set(by_op) != set(range(len(rows))) or sum(counts.values()) != audit['physical_tiles']
                or len(physical) != audit['physical_tiles'] + audit['virtual_tiles']
                or len(graph['queue_tiles']) != audit['queue_occurrences']):
            raise ValueError(f'Native queue does not reconcile with graph inventory on rank {rank}')
        if len(graph['execution_tasks']) != len(graph['queue_tiles']) or graph['execution_offsets'] != graph['queue_offsets']:
            raise ValueError(f'Physical execution queue length/offset mismatch on rank {rank}')
        for node_id, task in zip(graph['queue_tiles'], graph['execution_tasks']):
            node = physical[node_id]
            if task['sync_only'] or (task['op_id'], task['tile_id']) != (node['op_id'], node['tile_id']):
                raise ValueError(f'Execution task identity mismatch on rank {rank}')
        planned, planned_by_op = _rank_occurrences(capture['plan_offsets'], capture['plan_queue'], physical, graph['block_dim'])
        if counts != planned or by_op != planned_by_op:
            raise ValueError(f'Owner plan changes lane-kind coverage on rank {rank}')
        if rank == 0:
            reference_counts = by_op
        elif reference_counts != by_op:
            raise ValueError(f'Rank {rank} operation lane counts differ from rank 0')
        rank_counts[rank] = {**counts, 'nodes': len(physical), 'physical_tiles': sum(counts.values()),
                             'occurrences': len(capture['plan_queue']), 'mix_pairing_errors': 0,
                             'prepare_member': item['prepared_member'], 'prepare_sha256': item['prepared_sha256']}
        # The owner plan may reorder tiles. Retain the native stage waits and
        # verify that the planned lane endpoints still establish the barrier.
        stage_proofs[rank] = _k17_stage_proof({**graph, 'queue_offsets': capture['plan_offsets'],
                                              'queue_tiles': capture['plan_queue']}, k17_ops)
    header, ops, nodes, cube, fingerprint = capture['plan_header'].split()
    if header != 'GLM53_10T_OWNER_QUEUES_V1' or (int(ops), int(nodes), int(cube)) != (len(rows), rank_counts[0]['nodes'], 32):
        raise ValueError('Owner plan header does not match the native graph')
    entries = [{**row, 'family': _family(row, sparse_layers), 'physical_tiles': dict(reference_counts[row['op_id']])}
               for row in rows]
    return {'identity': identity, 'op_count': len(rows), 'tile_count': rank_counts[0]['physical_tiles'],
            'node_count': rank_counts[0]['nodes'], 'mix_count': rank_counts[0]['MIX'],
            'queue_occurrences': rank_counts[0]['occurrences'], 'plan_fingerprint': fingerprint,
            'ranks': rank_counts, 'operations': entries, 'family_counts': dict(Counter(e['family'] for e in entries)),
            'mix_by_operator': {name: sum(e['physical_tiles'].get('MIX', 0) for e in entries if e['op'] == name)
                                for name in sorted({e['op'] for e in entries if 'MIX' in e['physical_tiles']})},
            'k17_stage_dependencies': stage_proofs, 'k17_op_ids': k17_ops, 'mapped_ops': len(entries),
            'native_dependency_structure': _static_dependencies(capture['ranks'][0]['prepared']['nodes'], entries),
            'source': capture['source'], 'plan_source': capture['plan_source'], 'origin_evidence': capture['origin_evidence']}


def _timing_rows(lines):
    marker = 'DSpark W8 timing '
    for line in lines:
        if marker in line:
            yield json.loads(line.split(marker, 1)[1], parse_float=Fraction)


def _rank_timing_windows(rows, phase, *, expected_windows=None):
    by_position = defaultdict(dict)
    for row in rows:
        match = re.fullmatch(r'cmpl-10t-round-' + re.escape(phase) + r'-([0-7])-\d+-[0-9a-f]+', row['request'])
        if not match:
            continue
        rank, position, value = row['rank'], row['position'], row['ms'].get('graph_device')
        if rank != int(match[1]) or type(position) is not int or value is None or _exact(value) <= 0:
            raise ValueError(f'Invalid timing row for {phase}')
        if rank in by_position[position]:
            raise ValueError(f'Duplicate timing row at position {position}, rank {rank}')
        by_position[position][rank] = {'request_id': row['request'], 'ms': _exact(value)}
    if (not by_position or (expected_windows is not None and len(by_position) != expected_windows)
            or any(set(ranks) != set(RANKS) for ranks in by_position.values())):
        raise ValueError(f'{phase} timing lacks aligned eight-rank windows')
    return dict(sorted(by_position.items()))


def extract_p9b_rank_timings(evidence_dir: Path = P9B, *, verify_applied_queues=False) -> dict:
    path = evidence_dir / 'diag-evidence.tgz'
    member = 'diag/result/service.log'
    queue_proofs = {}
    with tarfile.open(path) as archive:
        with archive.extractfile(member) as log:
            windows = _rank_timing_windows(_timing_rows(io.TextIOWrapper(log, encoding='utf-8')), 'trial1', expected_windows=32)
        env = _tar_json(archive, 'diag/result/effective-env.json')
        argv = _tar_json(archive, 'diag/result/argv.json')
        with archive.extractfile('diag/result/samples.jsonl') as stream:
            sample = json.loads(stream.readline())
        if verify_applied_queues:
            _, offsets, queue = (evidence_dir / PLAN).read_text(encoding='utf-8').splitlines()
            offsets, queue = list(map(int, offsets.split())), list(map(int, queue.split()))
            for member_path in archive.getnames():
                match = re.search(r'/dspark-w8-rank([0-7])-[^/]+/native-prepare/prepared-static-sync-', member_path)
                if not match:
                    continue
                rank = int(match[1])
                raw = archive.extractfile(member_path).read()
                prepared = json.loads(raw)
                receipt = _tar_json(archive, member_path.split('/native-prepare/')[0] + '/capture.json')
                digest = hashlib.sha256(raw).hexdigest()
                if (rank in queue_proofs or receipt['rank'] != rank or digest != receipt['native_prepare']['sha256']
                        or prepared['queue_offsets'] != offsets or prepared['queue_tiles'] != queue):
                    raise ValueError(f'Diagnostic rank {rank} does not apply the audited owner queue')
                k17_ids = [x['op_id'] for x in receipt['ops'][0][-3:]]
                queue_proofs[rank] = {'member': member_path, 'sha256': digest, **_k17_stage_proof(prepared, k17_ids)}
            if set(queue_proofs) != set(RANKS):
                raise ValueError('Missing diagnostic applied queues')
    summary = _json(evidence_dir / 'summary.json')
    plan_sha = file_sha256(evidence_dir / PLAN)
    if env.get('MK_GLM53_10T_OWNER_QUEUE_SHA256') != plan_sha or summary['owner_plan_sha256'] != plan_sha:
        raise ValueError('Diagnostic timing does not use the audited owner plan')
    sha = file_sha256(path)
    if sha != summary['archive_sha256'][path.name]:
        raise ValueError('Diagnostic archive digest changed')
    positions = list(windows)
    if positions != list(range(positions[0], positions[0] + 64, 2)):
        raise ValueError('Diagnostic trial1 is not 32 consecutive 2-commit windows')
    def argument(name):
        return argv[argv.index(name) + 1]
    topology = (int(argument('--tensor-parallel-size')), int(argument('--data-parallel-size')))
    spec_rows = 1 + json.loads(argument('--speculative-config'))['num_speculative_tokens']
    cached_by_rank = {r['dp_rank']: r['cached_tokens'] for r in sample['requests']}
    flags = {key: env.get(key) for key in ('DS7_W8_K17_DP8_LMHEAD', 'DS7_W8_K12_S0_DIRECT_CONV',
                                          'GLM53_MK_DSPARK_TARGET_HEAD')}
    if (topology != (1, 8) or '--enable-expert-parallel' not in argv or spec_rows != 8
            or sample['repetition'] != 1 or len(sample['requests']) != 8
            or cached_by_rank != dict.fromkeys(RANKS, positions[0] - 1)
            or list(flags.values()) != ['1', '1', 'mk']):
        raise ValueError('P9-B trial1 launch evidence violates the target workload contract')
    workload = {'tensor_parallel': topology[0], 'data_parallel': topology[1], 'expert_parallel': topology[1],
                'window_rows': spec_rows, 'prefix_tokens': positions[0] - 1, 'flags': flags,
                'served_model': argument('--served-model-name'), 'source': _ref(path) + '::diag/result/argv.json'}
    measurements = [[x['ms'] for x in group.values()] for group in windows.values()]
    observation = {'endpoint': GRAPH_ENDPOINT, 'source': _ref(path) + '::' + member,
                   'plan_sha256': plan_sha, 'archive_sha256': sha, 'trial': 'trial1'}
    return {'windows': windows, 'record_count': sum(map(len, measurements)), 'window_count': len(windows),
            'applied_queue_proofs': queue_proofs, 'host': summary['host'], 'container': summary['container'],
            'workload': workload,
            'pooled': {**observation, 'stat_type': 'pooled_rank_window_median',
                       'ms': median([t for row in measurements for t in row])},
            'critical': {**observation, 'stat_type': CRITICAL_STAT, 'ms': median([max(row) for row in measurements])}}


def load_p9b_measure_receipt(evidence_dir: Path = P9B) -> dict:
    path = evidence_dir / 'measure-evidence.tgz'
    raw = _json(evidence_dir / 'summary.json')
    digest = file_sha256(path)
    if digest != raw['archive_sha256'][path.name]:
        raise ValueError('Measure archive digest changed')
    with tarfile.open(path) as archive:
        receipt = _tar_json(archive, 'measure/summary.json')
    if receipt['owner_plan_sha256'] != file_sha256(evidence_dir / PLAN):
        raise ValueError('Measure receipt owner plan differs from target plan')
    return {'source': _ref(path) + '::measure/summary.json', 'archive_sha256': digest,
            'endpoint': 'commit_round_ITL', 'stat_type': 'pooled_rank_window_median',
            'rows_2': receipt['rows_2'], 'rows_8': receipt['rows_8'], 'graph_device_ms': None}


def _size(tensor):
    shape, dtype = tensor
    bytes_per_element = {'torch.float8_e4m3fn': 1, 'torch.float8_e8m0fnu': 1, 'torch.uint8': 1,
                         'torch.bfloat16': 2, 'torch.float32': 4, 'torch.int32': 4, 'torch.int64': 8}
    return math.prod(shape) * bytes_per_element[dtype]


def _positive_geometry(*values):
    if any(type(x) is not int or x <= 0 for x in values):
        raise ValueError('Resource geometry requires positive integers')


def build_moe_resource_ledger(expert_rows, *, hidden=6144, intermediate=4096):
    _positive_geometry(hidden, intermediate)
    rows = tuple(expert_rows)
    if len(rows) != 7 or any(type(x) is not int or not 0 <= x <= 64 for x in rows):
        raise ValueError('A P9-B layer requires seven expert row counts in [0, 64]')
    elements = hidden * intermediate
    if elements % 32:
        raise ValueError('MXFP4 weight size must align with its scale group')
    active = sum(x > 0 for x in rows)
    per_matrix = elements // 2 + elements // 32
    return {'active_experts': active, 'routed_rows': sum(rows), 'w13_weight_bytes': active * 2 * per_matrix,
            'w2_weight_bytes': active * per_matrix, 'cube_flops': 6 * sum(rows) * elements,
            'k1_chunk_rows': 64, 'k1_strips': 8, 'internal_strip_units': 8 * active,
            'lane_tiles': 32, 'adaptive_chunk_rows': None, 'minimum_tier_for_k1_geometry': 'A_partition',
            'source': OP + 'glm53_10t_w13_cube_ub_v2/build_k1.sh:27'}


def build_kda_resource_ledger(*, layers=59, rows=8, heads=64, head_dim=128, conv_width=24576,
                              state_mode='factors', cold_seed=False):
    _positive_geometry(layers, rows, heads, head_dim, conv_width)
    if state_mode not in {'factors', 'full_state_replay'} or type(cold_seed) is not bool:
        raise ValueError('KDA needs an explicit state boundary and residency policy')
    seed = layers * heads * head_dim**2 * 4
    return {'layers': layers, 'state_mode': state_mode, 'seed_read_payload_bytes': seed,
            'mandatory_seed_hbm_bytes': seed if cold_seed else 0,
            'mandatory_full_state_hbm_write_bytes': 0,
            'full_state_logical_write_bytes': seed if state_mode == 'full_state_replay' else 0,
            'factors_logical_write_bytes': layers * rows * heads * 3 * head_dim * 4 if state_mode == 'factors' else 0,
            'conv_tail_logical_write_bytes': layers * rows * 3 * conv_width * 2,
            's0_ub_bytes': 149632, 'fgb_k_shards': 6, 'fgb_n_panels': 5,
            'source': OP + 'glm53_10t_kda_s0_direct/README.md'}


def build_c8_resource_ledger(*, layers=19, prefix=8960, rows=8, heads=64, latent=512,
                             splits=4, valid_keys=2048, distinct_kv_rows=None):
    _positive_geometry(layers, prefix, rows, heads, latent, splits, valid_keys)
    if valid_keys % splits or (distinct_kv_rows is not None and
                              (type(distinct_kv_rows) is not int or not valid_keys <= distinct_kv_rows <= rows * valid_keys)):
        raise ValueError('Sparse candidate geometry does not establish this KV union')
    partial = rows * splits * (heads * latent + 2 * heads) * 4
    return {'layers': layers, 'li_pool_rows': prefix // 4, 'li_score_tiles': 16,
            'li_pool_logical_unique_bytes': layers * (prefix // 4) * 132,
            'sfa_mix_tiles': rows * splits, 'sfa_combine_tiles': rows * splits,
            'sfa_cube_flops_per_layer': 4 * rows * heads * valid_keys * latent,
            'sfa_kv_unique_logical_bytes': distinct_kv_rows * (latent + 16) * layers if distinct_kv_rows is not None else None,
            'partial_bytes_per_layer': partial, 'partial_logical_gm_rw_bytes': 2 * layers * partial,
            'partial_mandatory_hbm_bytes': 0, 'minimum_tier_for_partial': 'A_ABI',
            'source': OP + 'glm53_10t_sfa_splits2_w8/geometry.h'}


def build_dense_shared_resource_ledger(m, n, k, *, weight_bytes, dtype):
    _positive_geometry(m, n, k, weight_bytes)
    if dtype not in {'FP4', 'FP8', 'BF16', 'FP32', 'HF32'}:
        raise ValueError(f'Unknown matrix instruction dtype: {dtype}')
    return {'m': m, 'n': n, 'k': k, 'weight_bytes': weight_bytes, 'cube_flops': 2 * m * n * k,
            'cube_resource': 'Cube_' + dtype, 'cold_weight_charge_requires_residency_contract': True}


def build_router_resource_ledger(*, rows=8, hidden=6144, experts=56, shards=16, padded_experts=64):
    _positive_geometry(rows, hidden, experts, shards, padded_experts)
    if padded_experts < experts:
        raise ValueError('Router partial cannot fit its expert outputs')
    return {'weight_bytes': 2 * experts * hidden, 'cube_flops': 2 * rows * experts * hidden,
            'partial_shape': (shards, rows, padded_experts), 'partial_bytes': 4 * shards * rows * padded_experts,
            'partial_logical_gm_rw_bytes': 8 * shards * rows * padded_experts, 'partial_hbm_bytes': 0,
            'minimum_tier_for_partial': 'A_ABI', 'source': OP + 'glm53_10t_router_topk_routes_w8/router_w8.h'}


def build_mhc_resource_ledger(*, rows=8, streams=4, hidden=6144, sites=156, shards=32):
    _positive_geometry(rows, streams, hidden, sites, shards)
    n = streams**2 + 2 * streams
    return {'sites': sites, 'weight_storage_dtype': 'FP32', 'cube_execution_dtype': 'HF32',
            'cube_capacity_resource': 'Cube_HF32', 'cube_status': 'CONDITIONAL',
            'weight_bytes': sites * n * streams * hidden * 4, 'cube_flops': 2 * sites * rows * n * streams * hidden,
            'partial_bytes_per_site': shards * (n + 1) * rows * 4, 'mix_tiles': sites * shards,
            'source': OP + 'glm53_10t_k16_mhc_fast_w8/geometry.h'}


def build_lmhead_resource_ledger(*, rows=8, hidden=6144, vocab=154880, ranks=8, tn=352):
    _positive_geometry(rows, hidden, vocab, ranks, tn)
    if vocab % (ranks * tn):
        raise ValueError('Vocabulary must divide into full rank shards and N tiles')
    shard = vocab // ranks
    return {'full_weight_bytes': 2 * vocab * hidden, 'shard_weight_bytes': 2 * shard * hidden,
            'cube_flops_full': 2 * rows * hidden * vocab, 'cube_flops_shard': 2 * rows * ranks * hidden * shard,
            'gather_tx_bytes': 2 * (ranks - 1) * rows * hidden,
            'exchange_tx_bytes': 2 * (ranks - 1) * rows * shard,
            'gather_rx_bytes': 2 * (ranks - 1) * rows * hidden,
            'exchange_rx_bytes': 2 * (ranks - 1) * rows * shard,
            'tile_count': shard // tn, 'tile_flops': 2 * rows * ranks * hidden * tn,
            'tile_geometry': {'M': rows * ranks, 'TN': tn, 'K': hidden, 'L1K': 256, 'L0K': 32},
            'source': OP + 'glm53_10t_k17_lmhead_w8/k17_bf16_nz.cpp'}


def build_b8_resource_ledger(expert_rows_by_rank=None, *, tier='A_ABI', rows=8, ranks=8, layers=75,
                             bandwidth=None):
    _positive_geometry(rows, ranks, layers)
    if tier != 'A_ABI':
        TIERS.index(tier)
        return {'tier': tier, 'fixed_abi_payload_applied': False, 'remote_return_rows_by_rank': None, 'bound_ns': None}
    if (rows, ranks) != (8, 8):
        raise ValueError('The captured B8 ABI is fixed to W8 DP8/EP8')
    dispatch = (ranks - 1) * layers * (56 * rows + 128 + rows * (3072 + 192))
    remote = None
    if expert_rows_by_rank is not None:
        if set(expert_rows_by_rank) != set(range(ranks)) or any(len(x) != layers for x in expert_rows_by_rank.values()):
            raise ValueError('B8 requires a full rank/layer routing window')
        for layer in zip(*(expert_rows_by_rank[r] for r in range(ranks))):
            if (any(len(v) != 7 or any(type(x) is not int or not 0 <= x <= ranks * rows for x in v) for v in layer)
                    or sum(map(sum, layer)) != ranks * rows * 16):
                raise ValueError('B8 routing violates expert geometry or layer conservation')
        remote = {r: sum(max(0, n - rows) for layer in seq for n in layer) for r, seq in expert_rows_by_rank.items()}
    hottest = max(remote, key=remote.get) if remote is not None else None
    returns = remote[hottest] * 12288 if remote is not None else 0
    bound = capacity_bound_ns(dispatch + returns, bandwidth, 'B', resource='HCCS_TX')
    return {'tier': tier, 'fixed_abi_payload_applied': True, 'dispatch_tx_bytes_per_rank': dispatch,
            'remote_return_rows_by_rank': remote, 'hottest_tx_rank': hottest, 'return_tx_bytes_hottest': returns,
            'bound_ns': bound, 'bound_status': 'CONDITIONAL' if bound is not None else 'SYMBOLIC_ONLY',
            'remote_predecessors': ('Send', 'Receive', 'W13', 'W2', 'Return', 'Finalize'),
            'workspace_reuse_dependencies': 'Peer ready and consumption epochs protect inbox/stage reuse',
            'observed_exposed_wait_ns': None,
            'source': OP + 'glm53_b8_combine_coalesced/operator/register/op_kernel/glm53_b8_combine_fast.cpp:97'}


def build_tp_allreduce_resource_ledger(payload_bytes, ranks, *, protocol, tier='A_ABI'):
    _positive_geometry(payload_bytes, ranks)
    TIERS.index(tier)
    value = (Fraction(2 * (ranks - 1) * payload_bytes, ranks)
             if protocol in {'ring', 'direct_peer_rsag'} and tier == 'A_ABI' else None)
    return {'payload_bytes': payload_bytes, 'rank_count': ranks, 'protocol': protocol, 'tier': tier,
            'tx_bytes_rank_average': value, 'rx_bytes_rank_average': value, 'rtt_charge_ns': None,
            'logical_gm_input_bytes': payload_bytes, 'logical_gm_output_bytes': payload_bytes,
            'vector_reduce_bytes_rank_average': value / 2 if value is not None else None,
            'status': 'SYMBOLIC_ONLY',
            'source': 'megakernel/examples/operators/all_reduce/register/op_kernel/allreduce_rsag.h'}


MX_MATRIX_OPS = {
    'glm53_10t_k8_panelnz_w8', 'glm53_10t_k11_panelnz_ext_w8', 'glm53_10t_k13_shared_panelnz_w8',
    'glm53_10t_kda_fgb_splitk_w8', 'glm53_10t_kda_fbgb_panelnz_w8', 'matmulA5_fp8_transB',
}
MHC_HIN = 'glm53_10t_mhc_batch_splitk_reduce_hin_norm_mxquant'
MHC_MIX = 'glm53_10t_mhc_batch_splitk_reduce_mix_sinkhorn'
S0 = 'glm53_10t_kda_s0_factors_direct_pool_conv_v3_mxquant'
MHC_ALIAS_SOURCE = ('.glm53-integration/mk-dspark-118/python/blockrt/ops/ascendc/'
                    'glm53_10t_mhc_batch_splitk_reduce_norm_mxquant.py:119-132')
ADDED_WEIGHT_CATEGORIES = ('KDA_conv_W', 'KDA_A_log_dt_bias', 'rms_norm_rope_W', 'MoE_router_bias', 'mHC alpha/bias')


def _static_input_roles(row):
    op, family, tensors = row['op'], row['family'], row['inputs']
    if op in MX_MATRIX_OPS:
        weight, scale = _size(tensors[1]), _size(tensors[3])
        if weight != 32 * scale or tensors[1][1] != 'torch.float8_e4m3fn' or tensors[3][1] != 'torch.uint8':
            raise ValueError(f'Invalid packed MXFP8 weight/scale at op {row["op_id"]}')
        if family == 'KDA':
            category = 'KDA auxiliary'
            if op == 'glm53_10t_k8_panelnz_w8':
                category = 'KDA QKV' if row['outputs'][0][0][-1] == 24576 else 'KDA O'
        elif family == 'Dense/Shared GEMM':
            category = 'shared experts' if op == 'glm53_10t_k13_shared_panelnz_w8' else 'dense FFN'
        else:
            category = 'C8 O' if op == 'glm53_10t_k8_panelnz_w8' else 'C8 other attention'
        return [(1, category), (3, category)]
    if op in {'matmul_lmheadA5', 'matmul_transpose'}:
        return [(1, 'C8 V absorb' if tensors[1][0] == [64, 512, 256] else 'C8 other attention')]
    if op == S0:
        return [(3, 'KDA_conv_W'), (4, 'KDA_A_log_dt_bias'), (5, 'KDA_A_log_dt_bias'),
                (10, 'KDA head norm weights (BF16)')]
    direct = {
        'k16_proj_fp32_nz': [(1, 'mHC split-K projection')],
        MHC_HIN: [(2, 'mHC alpha/bias'), (3, 'mHC alpha/bias'), (4, 'RMSNorm weights (BF16)')],
        MHC_MIX: [(1, 'mHC alpha/bias'), (2, 'mHC alpha/bias')],
        'rms_norm': [(1, 'RMSNorm weights (BF16)')],
        'rms_norm_rope_scatter': [(1, 'rms_norm_rope_W')],
        'glm53_10t_router_splitk_w8': [(1, 'MoE router')],
        'glm53_10t_router_reduce_topk_w8': [(1, 'MoE_router_bias')],
        'indexer_decode_prepare_weights': [(1, 'indexer weights_proj (FP32)')],
        'glm53_10t_c8_indexer_quant_retain_w8': [(i, 'C8 indexer APE/gamma/beta (supplementary)') for i in (3, 4, 5)],
        'gather_v2': [(0, 'Embedding table (indexed)')],
        'k17_bf16_nz': [(1, 'K17 local shard')],
        'glm53_10t_w13_cube_ub_k1_panelnz': [(1, 'Routed expert bank (input dependent)'),
                                            (3, 'Routed expert bank (input dependent)')],
        'glm53_10t_w2_mxfp4_k1_panelnz': [(1, 'Routed expert bank (input dependent)'),
                                         (3, 'Routed expert bank (input dependent)')],
    }
    return direct.get(op, ())


def build_p9b_weight_inventory(inventory, legacy_weights=None):
    """Resolve static tensor roles and deduplicate source-proven aliases.

    The origin format exports shapes and dtypes, so allocation IDs are capture
    identities derived from the producing OpNode call sites, not addresses.
    """
    origin = inventory['source'] + '::' + inventory['origin_evidence'][0]['member']
    totals, uses = Counter(), []
    allocations = {}
    for row in inventory['operations']:
        op_id = row['op_id']
        for index, category in _static_input_roles(row):
            allocation = f'op{op_id}/input{index}'
            alias_source = None
            if category == 'mHC alpha/bias':
                root_id = op_id if row['op'] == MHC_HIN else op_id - 1
                producer = inventory['operations'][root_id]
                canonical_index = index if row['op'] == MHC_HIN else index + 1
                if producer['op'] != MHC_HIN or producer['layer'] != row['layer'] or producer['inputs'][canonical_index] != row['inputs'][index]:
                    raise ValueError(f'Cannot establish mHC alpha/bias alias at op {op_id}')
                allocation = f'op{root_id}/input{canonical_index}'
                alias_source = MHC_ALIAS_SOURCE
            tensor = row['inputs'][index]
            item = {'allocation_id': allocation, 'op_id': op_id, 'input_index': index, 'category': category,
                    'shape': tensor[0], 'dtype': tensor[1], 'bytes': _size(tensor), 'source': origin,
                    'alias_source': alias_source, 'first_use': allocation not in allocations}
            uses.append(item)
            if item['first_use']:
                allocations[allocation] = item
                totals[category] += item['bytes']
            elif item['bytes'] != allocations[allocation]['bytes']:
                raise ValueError(f'Conflicting static allocation {allocation}')
    excluded = {'K17 local shard', 'Embedding table (indexed)', 'Routed expert bank (input dependent)',
                'C8 indexer APE/gamma/beta (supplementary)'}
    common = sum(n for key, n in totals.items() if key not in excluded)
    legacy_weights = legacy_weights or {}
    diff = [{'category': cat, 'legacy_bs4_bytes': legacy_weights.get(cat, 0), 'p9b_bytes': totals[cat],
             'delta_bytes': totals[cat] - legacy_weights.get(cat, 0),
             'allocation_ids': [i['allocation_id'] for i in uses if i['first_use'] and i['category'] == cat]}
            for cat in sorted((set(totals) - excluded) | set(legacy_weights))]
    embedding = inventory['operations'][0]
    rows, hidden = embedding['outputs'][0][0]
    row_bytes = _size(embedding['outputs'][0]) // rows
    return {'origin': origin, 'origin_sha256': inventory['origin_evidence'][0]['sha256'],
            'allocation_identity_kind': 'source-derived tensor roles and explicit mHC object alias',
            'per_input_allocations': uses, 'counts_by_category_bytes': dict(totals),
            'common_bytes': common, 'legacy_common_bytes': sum(legacy_weights.values()) if legacy_weights else None,
            'supplementary_c8_static_bytes': totals['C8 indexer APE/gamma/beta (supplementary)'],
            'common_plus_supplementary_bytes': common + totals['C8 indexer APE/gamma/beta (supplementary)'],
            'diff': diff, 'excluded_from_common': sorted(excluded),
            'embedding': {'table_bytes': totals['Embedding table (indexed)'], 'row_bytes': row_bytes,
                          'distinct_cold_lower_bytes': row_bytes, 'max_distinct_for_w8_bytes': row_bytes * rows,
                          'logical_request_bytes': row_bytes * rows, 'hidden': hidden}}


LI_SCORE_OP = 'glm53_10t_li_m8_score_shards'
SFA_SPLIT_OP = 'glm53_10t_sfa_k14_split4'
SFA_COMBINE_OP = 'glm53_10t_sfa_k14_combine4'
LI_SCORE_SOURCE = OP + 'glm53_10t_li_m8_shared/glm53_10t_li_m8_score_shards.cpp'
SFA_SOURCE = OP + 'glm53_10t_sfa_splits2_w8/README.md'
SFA_COMBINE_SOURCE = OP + 'glm53_10t_sfa_splits2_w8/combine.cpp'


def _dependency_template(source, stages, links=None):
    """Validate a finite, per-iteration event DAG. A reuse wait targets the next slot epoch."""
    if any(len(stage) != 2 for stage in stages) or len({n for n, _ in stages}) != len(stages):
        raise ValueError('Dependency template needs unique named resource stages')
    resources = dict(stages)
    if links is None:
        links = [(a, b, 'PIPE_EVENT') for a, b in zip(resources, tuple(resources)[1:])]
    if any(a not in resources or b not in resources for a, b, _ in links):
        raise ValueError('Dependency edge refers to an undeclared resource stage')
    edges = tuple(DependencyEdge(a, b, kind, 'A_ABI', a + '.complete', b + '.consume', source) for a, b, kind in links)
    dag = build_resource_dependency_graph(edges, 'A_ABI', events=resources)
    rate_resources = {'MTE1', 'MTE2', 'MTE3', 'Cube', 'Vector', 'Scalar', 'FixPipe', 'HCCS'}
    return {'source': source, 'resources_by_event': resources, 'precedence_order': dag['order'], 'edges': edges,
            'status': 'SYMBOLIC_ONLY', 'internal_time_ns': None,
            'symbolic_floor_by_event': {event: f'D[{event},{resource}]/P[{resource}]' for event, resource in resources.items()
                                        if resource in rate_resources},
            'time_expression': 'max(valid resource work / qualified capacity, causal path of phase floors)',
            'scope': 'per tile or peer phase; no full-op barrier implied by a pipelined handoff'}


def build_p9b_resource_dependency_templates():
    """Map the actual operator families to AscendC resource phases and explicit synchronization."""
    cube = (('arguments', 'Scalar'), ('gm_input', 'GM'), ('load_l1', 'MTE2'), ('resident_l1', 'L1'),
            ('load_l0', 'MTE1'), ('operands', 'L0A/L0B'), ('matmul', 'Cube'), ('accumulator', 'L0C'),
            ('writeback', 'FixPipe'), ('gm_output', 'GM'))
    vec = (('arguments', 'Scalar'), ('gm_input', 'GM'), ('load', 'MTE2'), ('buffer', 'UB'),
           ('compute', 'Vector'), ('store', 'MTE3'), ('gm_output', 'GM'))
    cube_links = [(a[0], b[0], 'PIPE_EVENT') for a, b in zip(cube[:9], cube[1:9])]
    mix_stages = (*cube[:9], ('handoff', 'UB'), ('consume', 'Vector'), ('store', 'MTE3'),
                  ('gm_output', 'GM'), ('slot_next_epoch', 'FixPipe'))
    mix_links = [*cube_links, ('writeback', 'handoff', 'PIPE_EVENT'), ('handoff', 'consume', 'CROSS_CORE_EVENT'),
                 ('consume', 'store', 'PIPE_EVENT'), ('store', 'gm_output', 'PIPE_EVENT'),
                 ('consume', 'slot_next_epoch', 'BUFFER_REUSE')]
    peer = (('blockrt_wait', 'GM counter'), ('args', 'Scalar'), ('local_read', 'MTE2'), ('staging', 'UB'),
            ('remote_copy', 'MTE3'), ('remote_link', 'HCCS'), ('quiet', 'Scalar'), ('ready_publish', 'GM counter'),
            ('ready_wait', 'Scalar'), ('peer_inbox', 'GM'), ('consume', 'MTE2'), ('local_store', 'MTE3'),
            ('done_publish', 'GM counter'), ('reuse_next_epoch', 'GM'))
    peer_kinds = {('blockrt_wait', 'args'): 'GM_COUNTER', ('ready_publish', 'ready_wait'): 'REMOTE_READY',
                  ('ready_wait', 'peer_inbox'): 'REMOTE_READY', ('done_publish', 'reuse_next_epoch'): 'BUFFER_REUSE'}
    peer_links = [(a[0], b[0], peer_kinds.get((a[0], b[0]), 'PIPE_EVENT')) for a, b in zip(peer, peer[1:])]
    b8_return = (('w2_ready', 'GM counter'), ('addresses', 'Scalar'), ('rows', 'MTE2'), ('staging', 'UB'),
                 ('peer_put', 'MTE3'), ('wire', 'HCCS'), ('return_epoch', 'GM counter'), ('owner_read', 'MTE2'),
                 ('owner_workspace', 'MTE3/GM'), ('done_epoch', 'GM counter'), ('reuse_next_epoch', 'GM'))
    b8_kinds = {('w2_ready', 'addresses'): 'GM_COUNTER', ('wire', 'return_epoch'): 'REMOTE_READY',
                ('return_epoch', 'owner_read'): 'REMOTE_READY', ('done_epoch', 'reuse_next_epoch'): 'BUFFER_REUSE'}
    b8_links = [(a[0], b[0], b8_kinds.get((a[0], b[0]), 'PIPE_EVENT')) for a, b in zip(b8_return, b8_return[1:])]
    kda_vec = (('counter_wait', 'GM counter'), ('slot_indices', 'Scalar'), ('seed_and_qkv_load', 'MTE2'),
               ('state', 'UB'), ('state_update_t', 'Vector'), ('state_update_t_plus_1', 'Vector'),
               ('quantize_output', 'Vector'), ('factors_and_tail_store', 'MTE3'), ('factors', 'GM'))
    kda_links = [(a[0], b[0], 'PIPE_EVENT') for a,b in zip(kda_vec, kda_vec[1:])]
    kda_links[0] = ('counter_wait', 'slot_indices', 'GM_COUNTER')
    kda_links[4] = ('state_update_t', 'state_update_t_plus_1', 'TRUE_DATA')
    router = (*cube, ('partials_ready', 'GM counter'), ('load_partials', 'MTE2'), ('reduce_buffer', 'UB'),
              ('reduce', 'Vector'), ('topk', 'Scalar/Vector'), ('write_routes', 'MTE3'))
    router_links = [(a[0], b[0], 'PIPE_EVENT') for a,b in zip(router, router[1:])]
    router_links[9:11] = [('gm_output', 'partials_ready', 'REDUCTION'), ('partials_ready', 'load_partials', 'GM_COUNTER')]
    sfa = (*cube[:5], ('qk_operands', 'L0A/L0B'), ('qk', 'Cube'), ('logits', 'L0C'),
           ('logits_fixpipe', 'FixPipe'), ('logits_ub', 'UB'), ('softmax', 'Vector'),
           ('probability_l1', 'MTE3/L1'), ('pv_load', 'MTE1'), ('pv_operands', 'L0A/L0B'), ('pv', 'Cube'),
           ('result_accumulator', 'L0C'), ('result_fixpipe', 'FixPipe'), ('result_ub', 'UB'),
           ('partial_write', 'MTE3'), ('partial', 'GM'), ('all_partials_ready', 'GM counter'),
           ('combine_load', 'MTE2'), ('combine_stats', 'Scalar/UB'), ('combine_vector', 'Vector'), ('combine_store', 'MTE3'))
    sfa_kinds = {('logits_ub', 'softmax'): 'CROSS_CORE_EVENT', ('probability_l1', 'pv_load'): 'CROSS_CORE_EVENT',
                 ('result_ub', 'partial_write'): 'CROSS_CORE_EVENT', ('partial', 'all_partials_ready'): 'REDUCTION',
                 ('all_partials_ready', 'combine_load'): 'GM_COUNTER'}
    sfa_links = [(a[0], b[0], sfa_kinds.get((a[0], b[0]), 'PIPE_EVENT')) for a,b in zip(sfa, sfa[1:])]
    allreduce = (('input', 'GM'), ('chunk_address', 'Scalar'), ('local_load', 'MTE2'), ('local_stage', 'MTE3/GM'),
                 ('ready', 'GM counter'), ('reduce_scatter_pull', 'HCCS'), ('remote_load', 'MTE2'), ('peer_slot', 'UB'),
                 ('rank_ordered_reduce', 'Vector'), ('write_shard', 'MTE3/GM'), ('shard_ready', 'GM counter'),
                 ('allgather_pull', 'HCCS'), ('allgather_recv', 'MTE2'), ('store', 'MTE3'))
    rsag_kinds = {('ready', 'reduce_scatter_pull'): 'REMOTE_READY', ('peer_slot', 'rank_ordered_reduce'): 'REDUCTION',
                  ('shard_ready', 'allgather_pull'): 'REMOTE_READY'}
    rsag_links = [(a[0], b[0], rsag_kinds.get((a[0], b[0]), 'PIPE_EVENT')) for a, b in zip(allreduce, allreduce[1:])]
    k16 = (('cube_init', 'Scalar'), ('cube_ready', 'MTE1'), ('load_weights', 'MTE2'), ('resident_l1', 'L1'),
           ('vector_input', 'MTE2/UB'), ('norm', 'Vector'), ('prepared_activation', 'MTE3/L1'),
           ('norm_out', 'MTE3/GM'), ('vec_ready', 'MTE3'), ('load_l0', 'MTE1'), ('operands', 'L0A/L0B'),
           ('cube_gemm', 'Cube'), ('accumulator', 'L0C'), ('writeback', 'FixPipe'), ('gm_output', 'GM'))
    k16_links = [('cube_init', 'cube_ready', 'PIPE_EVENT'),
                 ('cube_ready', 'load_weights', 'PIPE_EVENT'), ('load_weights', 'resident_l1', 'PIPE_EVENT'),
                 ('cube_ready', 'vector_input', 'CROSS_CORE_EVENT'), ('vector_input', 'norm', 'PIPE_EVENT'),
                 ('norm', 'prepared_activation', 'PIPE_EVENT'), ('prepared_activation', 'norm_out', 'PIPE_EVENT'),
                 ('norm_out', 'vec_ready', 'PIPE_EVENT'), ('vec_ready', 'load_l0', 'CROSS_CORE_EVENT'),
                 ('resident_l1', 'load_l0', 'TRUE_DATA'), ('load_l0', 'operands', 'PIPE_EVENT'),
                 ('operands', 'cube_gemm', 'PIPE_EVENT'), ('cube_gemm', 'accumulator', 'PIPE_EVENT'),
                 ('accumulator', 'writeback', 'PIPE_EVENT'), ('writeback', 'gm_output', 'PIPE_EVENT')]
    return {
        'MoE W13/W2': {'w13_mix': _dependency_template(OP + 'glm53_10t_w13_cube_ub_v2/w13_cube_ub_v2.cpp:201-435', mix_stages, mix_links),
                       'w2_cube': _dependency_template(OP + 'glm53_10t_w2_mxfp4_v2/glm53_10t_w2_mxfp4_v2.cpp', cube),
                       'mx_quant': _dependency_template(OP + 'dynamic_mx_quant', vec)},
        'KDA': {'projection': _dependency_template(OP + 'glm53_10t_k8_panelnz_w8/k8_panelnz.cpp', cube),
                's0_factors': _dependency_template(OP + 'glm53_10t_kda_s0_direct/prepare_fast_body.py', kda_vec, kda_links),
                'fgb_reduce': _dependency_template(OP + 'glm53_10t_kda_fgb_splitk_w8', vec)},
        'C8 Attention': {'li_score_mix': _dependency_template(LI_SCORE_SOURCE, mix_stages, mix_links),
                         'k14_split_combine': _dependency_template(SFA_SOURCE, sfa, sfa_links),
                         'c8_projection': _dependency_template(OP + 'glm53_10t_k11_panelnz_ext_w8', cube),
                         'c8_vector': _dependency_template(OP + 'glm53_10t_li_m8_shared', vec)},
        'Dense/Shared GEMM': {'panel_nz': _dependency_template(OP + 'glm53_10t_k13_shared_panelnz_w8', cube),
                              'swiglu_quant': _dependency_template(OP + 'glm53_10t_swiglu_mxfp8_packed_w8', vec)},
        'Split-K Router': {'splitk_topk': _dependency_template(OP + 'glm53_10t_router_topk_routes_w8', router, router_links)},
        'mHC': {'k16_mixed_projection': _dependency_template(
                    OP + 'glm53_10t_k16_mhc_fast_w8/project.cpp:93-193', k16, k16_links),
                'mHC_reduce_post': _dependency_template(OP + 'glm53_10t_k16_mhc_fast_w8/post.cpp', vec)},
        'LMHead': {'k17_peer_exchange': _dependency_template(OP + 'glm53_10t_k17_lmhead_w8/dp8_shmem.cpp', peer, peer_links),
                   'k17_matmul': _dependency_template(OP + 'glm53_10t_k17_lmhead_w8/k17_bf16_nz.cpp', cube)},
        'B8 SHMEM': {'dispatch': _dependency_template(OP + 'glm53_b8_combine_coalesced/operator/register/op_kernel/glm53_b8_inbox.cpp',
                                                     peer[:12], peer_links[:11]),
                     'return': _dependency_template(OP + 'glm53_b8_combine_coalesced/operator/register/op_kernel/glm53_b8_combine_fast.cpp',
                                                   b8_return, b8_links),
                     'route_finalize': _dependency_template(OP + 'glm53_10t_moe_finalize_w8/glm53_10t_moe_finalize_w8.cpp', vec)},
        'TP AllReduce': {'direct_peer_rsag': _dependency_template(
            'megakernel/examples/operators/all_reduce/register/op_kernel/allreduce_rsag.h', allreduce, rsag_links)},
        'Embedding boundary': {'gather': _dependency_template(OP + 'gather_v2', vec)},
        'Final norm boundary': {'rms_norm': _dependency_template(OP + 'rms_norm', vec)},
    }


def dependency_template_for_operation(row):
    family, op, tiles = row['family'], row['op'], row['physical_tiles']
    if family == 'MoE W13/W2':
        return 'w13_mix' if 'MIX' in tiles else 'w2_cube' if 'AIC' in tiles else 'mx_quant'
    if family == 'KDA':
        return 's0_factors' if op == S0 else 'projection' if 'AIC' in tiles else 'fgb_reduce'
    if family == 'C8 Attention':
        if op == LI_SCORE_OP:
            return 'li_score_mix'
        if op in {SFA_SPLIT_OP, SFA_COMBINE_OP}:
            return 'k14_split_combine'
        return 'c8_projection' if 'AIC' in tiles else 'c8_vector'
    if family == 'Dense/Shared GEMM':
        return 'panel_nz' if 'AIC' in tiles else 'swiglu_quant'
    if family == 'mHC':
        return 'k16_mixed_projection' if 'MIX' in tiles else 'mHC_reduce_post'
    if family == 'B8 SHMEM':
        if '_combine' in op:
            return 'return'
        return 'dispatch' if any(x in op for x in ('_send', '_receive')) else 'route_finalize'
    if family == 'LMHead':
        return 'k17_matmul' if op == 'k17_bf16_nz' else 'k17_peer_exchange'
    return {'Split-K Router': 'splitk_topk', 'Embedding boundary': 'gather', 'Final norm boundary': 'rms_norm'}[family]


def _vector_primary_elements(op, row):
    if op == MHC_HIN or op == 'glm53_10t_moe_finalize_w8':
        index = 0 if op == MHC_HIN else 2
        return math.prod(row['inputs'][index][0])
    if op == 'glm53_10t_swiglu_mxfp8_packed_w8':
        return math.prod(row['outputs'][0][0])
    return math.prod(row['inputs'][0][0])


def build_p9b_operation_demands(inventory, weights):
    """Per-op rank-0 template. Replicate for a specific rank only under its workload contract."""
    origin = weights['origin']
    mapped = []
    for row in inventory['operations']:
        layer, op_id, family, op = _layer(row), row['op_id'], row['family'], row['op']
        def demand(resource, quantity, unit, kind, tier, rule, source=origin, *, conditions=()):
            return ResourceDemand(0, layer, op_id, family, resource, quantity, unit, kind, tier, None, rule, source,
                                  conditions=conditions)
        # Tensor extents for mutable pools are allocations, not accessed bytes.
        ds = []
        if op in MX_MATRIX_OPS or op in {'matmul_lmheadA5', 'matmul_transpose', 'glm53_10t_router_splitk_w8',
                                        'indexer_decode_prepare_weights', 'k16_proj_fp32_nz', 'k17_bf16_nz'}:
            x, w = row['inputs'][:2]
            dtype = 'FP8' if op in MX_MATRIX_OPS else 'BF16'
            if op == 'k16_proj_fp32_nz':
                dtype = 'HF32'
            elif op == 'indexer_decode_prepare_weights':
                dtype = 'FP32'
            flops = 2 * x[0][0] * math.prod(w[0])
            ds.append(demand('Cube_' + dtype, flops, 'FLOP', 'CUBE_FLOP', 'A_partition', 'dense matrix input geometry'))
        def gm(direction, size, description, source=origin):
            ds.append(demand('GM', size, 'B', 'LOGICAL_GM_' + direction, 'A_ABI', description, source))

        def logical_items(resource, count, description, source=origin):
            ds.append(demand(resource, count, 'elements', resource.upper() + '_LOGICAL_ELEMENTS',
                             'A_ABI', description, source))

        def live(resource, size, description, source):
            ds.append(demand(resource, size, 'B', 'SRAM_LIVE_ALLOCATION', 'A_ABI', description, source))

        # Fixed graph tensors have distinct GM contracts. Dynamic pools, partially filled
        # routing buffers and prefix-dependent scratch require targeted rules below.
        dynamic = {LI_SCORE_OP, SFA_SPLIT_OP, S0, 'gather_v2', 'rms_norm_rope_scatter',
                   'glm53_10t_c8_indexer_quant_retain_w8', 'glm53_10t_li_m8_local_topk',
                   'glm53_b8_receive_fused', 'glm53_b8_combine', 'glm53_b8_combine_fast'}
        routed = op.startswith(('glm53_10t_w13_', 'glm53_10t_w2_'))
        if op not in dynamic and not routed:
            gm('READ', sum(_size(t) for t in row['inputs']), 'fixed logical operand payload, one use per input slot')
            gm('WRITE', sum(_size(t) for t in row['outputs']), 'fixed logical output or partial workspace payload')
        if op == 'gather_v2':
            ids = math.prod(row['inputs'][1][0])
            gm('READ', ids * (_size(row['inputs'][1]) // ids + _size(row['outputs'][0]) // ids),
               'indices plus indexed embedding rows, repeated logical references kept')
            gm('WRITE', _size(row['outputs'][0]), 'gathered activation')
            logical_items('Scalar', ids, 'embedding row addresses')
        if op == S0:
            source = OP + 'glm53_10t_kda_s0_direct/README.md'
            rows, heads, dim = row['outputs'][0][0]
            gm('READ', heads * dim * dim * 4, 'one recurrent FP32 seed, not the VA pool allocation', source)
            for index, tensor in enumerate(row['outputs']):
                gm('WRITE', _size(tensor), f'S0 factors, convolution tail or activation output slot {index}', source)
            logical_items('Vector', rows * heads * dim, 'per-token recurrent projection/output elements', source)
            logical_items('Scalar', rows, 'VA slot lookup items', source)
            logical_items('Vector', rows * heads * dim * dim, 'recurrent state update elements across all tokens', source)
            live('UB', 156032, 'S0 direct v3 base live storage per head/AIV',
                 OP + 'glm53_10t_kda_s0_direct_conv/prepare.py:68-77')
            ds.append(demand('UB', 3 * dim * 2, 'B/native-row', 'SRAM_LIVE_ALLOCATION_PER_ROW', 'A_ABI',
                             'DS branch optional convolution staging, plus 1,536 B index buffer per head',
                             OP + 'glm53_10t_kda_s0_direct_conv/direct_conv_load.inc:7-11',
                             conditions=('only DS convolution layout; native_rows <= 16',)))
        if op == LI_SCORE_OP:
            rows, heads, dim = row['inputs'][0][0]
            gm('READ', sum(_size(row['inputs'][i]) for i in (0, 2, 3, 5)), 'Q, head weights/scales and sequence lengths', LI_SCORE_SOURCE)
            for resource, quantity, unit, kind, rule in (
                    ('Cube_FP8', 2 * rows * heads * dim, 'FLOP/key', 'CUBE_FLOP_PER_KEY', 'FP8 Q-dot-K across the W8 head panel'),
                    ('GM', dim + 4, 'B/key', 'LOGICAL_GM_READ_PER_KEY', 'one FP8 pool key and one FP32 scale'),
                    ('GM', rows * 4, 'B/key', 'LOGICAL_GM_WRITE_PER_KEY', 'one score per query row for this key'),
                    ('Vector', rows * heads, 'elements/key', 'VECTOR_LOGICAL_ELEMENTS_PER_KEY', 'scale and weight the dot products'),
                    ('Scalar', 1, 'items/page', 'SCALAR_INDEX_ITEMS_PER_PAGE', 'paged key base address')):
                ds.append(demand(resource, quantity, unit, kind, 'A_ABI', rule, LI_SCORE_SOURCE,
                                 conditions=('multiply by the corresponding evaluated key or touched page count',)))
            live('UB', 136704, 'per AIV dot/scale/score/head-weight storage, with two dot banks',
                 OP + 'glm53_10t_li_m8_shared/li_m8_shared.h:18-31')
            for resource, size in (('L1', 65536), ('L0A', 32768), ('L0B', 32768), ('L0C', 262144)):
                live(resource, size, 'per AIC query and double-buffered key/accumulator allocation', LI_SCORE_SOURCE + ':16-26')
        if op == SFA_SPLIT_OP:
            _, _, heads, dim = row['inputs'][0][0]
            kv_row_bytes = row['inputs'][1][0][-1]
            gm('READ', _size(row['inputs'][0]), 'query panel', SFA_SOURCE)
            gm('WRITE', _size(row['outputs'][0]), 'four FP32 shard output and softmax statistic partials', SFA_SOURCE)
            for resource, quantity, unit, kind, rule in (
                    ('Cube_BF16', 2 * heads * dim, 'FLOP/query-key', 'CUBE_QK_FLOP_PER_PAIR', 'QK product, K expanded from FP8'),
                    ('Cube_BF16', 2 * heads * dim, 'FLOP/query-key', 'CUBE_PV_FLOP_PER_PAIR', 'PV product, V expanded from FP8'),
                    ('GM', kv_row_bytes, 'B/query-key', 'LOGICAL_GM_READ_PER_PAIR', 'one aliased paged K/V row, including scale metadata'),
                    ('Vector', heads, 'elements/query-key', 'VECTOR_LOGICAL_ELEMENTS_PER_PAIR', 'per-head softmax and partial update'),
                    ('Scalar', 1, 'items/index-slot', 'SCALAR_INDEX_ITEMS_PER_SLOT', 'valid prefix and paged address checks')):
                ds.append(demand(resource, quantity, unit, kind, 'A_ABI', rule, SFA_SOURCE,
                                 conditions=('multiply by live query-key pairs or inspected index slots, respectively',)))
            live('L1', 128 * (512 + 64) * 2, 'live BF16 KV and softmax regions owned by one L1 slot', SFA_SOURCE)
        if op == SFA_COMBINE_OP:
            rows, _, heads, dim = row['outputs'][0][0]
            shards = row['inputs'][0][0][1]
            source = OP + 'glm53_10t_sfa_splits2_w8/combine.cpp:18-91'
            logical_items('Vector', rows * heads * shards * dim, 'weighted merge of shard partial elements', source)
            logical_items('Scalar', rows * heads * shards, 'shard/head statistic records', source)
            live('UB', 148224, 'simultaneous partial, statistic and result buffers per AIV', source)
        if op in {'rms_norm_rope_scatter', 'glm53_10t_c8_indexer_quant_retain_w8'}:
            rows, width = row['inputs'][0][0]
            gm('READ', _size(row['inputs'][0]), 'current activation, paged pool excluded')
            logical_items('Vector', rows * width, 'current activation normalization/rotate/quantize elements')
            logical_items('Scalar', rows, 'per-row slot/pool position checks')
            if op == 'glm53_10t_c8_indexer_quant_retain_w8':
                gm('WRITE', sum(_size(row['outputs'][i]) for i in (0, 1, 2, 6)), 'fixed current-query and control outputs')
            else:
                ds.append(demand('GM', row['outputs'][0][0][-1], 'B/updated-row', 'LOGICAL_GM_WRITE_PER_ROW',
                                 'A_ABI', 'paged KV scatter record, multiply by actual updated rows'))
        if op == 'glm53_10t_li_m8_local_topk':
            gm('WRITE', _size(row['outputs'][0]), 'all 16 shard top-K score/index workspaces')
            ds.append(demand('GM', 4, 'B/score', 'LOGICAL_GM_READ_PER_SCORE', 'A_ABI', 'INT32 score per live shard candidate', LI_SCORE_SOURCE))
            logical_items('Scalar', 16 * row['outputs'][0][0][1], 'shard and query-row sort ranges')
        if op in {'k17_all_gather', 'k17_all_to_all'}:
            lm = build_lmhead_resource_ledger()
            phase = 'gather' if op.endswith('gather') else 'exchange'
            for direction in ('TX', 'RX'):
                ds.append(demand('HCCS_' + direction, lm[phase + '_' + direction.lower() + '_bytes'], 'B',
                                 'NETWORK_' + direction, 'A_ABI', '7 distinct remote peers', lm['source']))
            live('UB', 80 * 1024, 'one SHMEM tile DMA staging buffer per AIV',
                 OP + 'glm53_10t_k17_lmhead_w8/dp8_shmem.cpp:14-26')
        if routed:
            packed = row['inputs'][1][0]
            # Packed MXFP4 K dimension carries two logical elements per byte.
            ds.append(demand('Cube_FP4_per_routed_row', 2 * packed[1] * packed[2] * 2, 'FLOP/row',
                             'ROUTING_DEPENDENT_CUBE_COEFFICIENT', 'A_semantic', 'multiply by actual local routed rows'))
            ds.append(demand('HBM_per_active_expert', (_size(row['inputs'][1]) + _size(row['inputs'][3])) // packed[0],
                             'B/expert', 'ROUTING_DEPENDENT_WEIGHT_COEFFICIENT', 'A_semantic',
                             'cold weight and scale bytes per active local expert'))
            for direction, indices in (('READ', (0, 2)), ('WRITE', range(len(row['outputs'])))):
                slots = row['inputs' if direction == 'READ' else 'outputs']
                per_row = sum(_size(slots[i]) // slots[i][0][0] for i in indices)
                ds.append(demand('GM', per_row, 'B/routed-row', 'LOGICAL_GM_' + direction + '_PER_ROW',
                                 'A_ABI', 'logical activation payload per actual routed row'))
            logical_items('Scalar', packed[0], 'expert group boundaries')
            if op.startswith('glm53_10t_w13_'):
                ds.append(demand('Vector', packed[1] // 2, 'elements/routed-row', 'VECTOR_LOGICAL_ELEMENTS_PER_ROW',
                                 'A_ABI', 'SwiGLU and quantization elements after gate/up projection'))
                live('UB', 204288, 'K1 M64/8-strip per-AIV live allocation',
                     OP + 'glm53_10t_w13_cube_ub_v2/w13_cube_ub_v2.cpp')
        if op == 'glm53_b8_send':
            addr_count = row['inputs'][0][0][0]
            token_data = _size(row['inputs'][1]) + _size(row['inputs'][2])
            payload = 7 * (8 * addr_count + _size(row['inputs'][4]) + token_data)
            ds.append(demand('HCCS_TX', payload, 'B', 'NETWORK_TX', 'A_ABI', 'fixed DP8 remote inbox message',
                             OP + 'glm53_b8_combine_coalesced/operator/register/op_kernel/glm53_b8_inbox.cpp:234'))
        if op in {'glm53_b8_combine', 'glm53_b8_combine_fast'}:
            ds.append(demand('HCCS_TX_per_remote_row', row['outputs'][0][0][-1] * 2, 'B/row',
                             'ROUTING_DEPENDENT_NETWORK_COEFFICIENT', 'A_ABI', 'per expert BF16 row returned to remote owner'))
        if op == 'glm53_b8_receive_fused' or op in {'glm53_b8_combine', 'glm53_b8_combine_fast'}:
            direction = 'WRITE' if op == 'glm53_b8_receive_fused' else 'READ'
            slot_bytes = 3072 + 192 if direction == 'WRITE' else 6144 * 2
            ds.append(demand('GM', slot_bytes, 'B/routed-row', 'LOGICAL_GM_' + direction + '_PER_ROW',
                             'A_ABI', 'compacted MX activation/scale or BF16 return rows per live route'))
        if family == 'B8 SHMEM' or op in {'k17_all_gather', 'k17_all_to_all'}:
            routes = 8 * 16 if op in {'glm53_b8_routes', 'glm53_10t_moe_finalize_w8'} else 7
            logical_items('Scalar', routes, 'route entries or peer addresses for the fixed DP8 protocol')
        if op not in dynamic and not routed and any(k in row['physical_tiles'] for k in ('AIV', 'MIX')):
            if family != 'B8 SHMEM' or op == 'glm53_10t_moe_finalize_w8':
                logical_items('Vector', _vector_primary_elements(op, row), 'semantic lane/element workload, no instruction-rate conversion')
        if not ds:
            raise ValueError(f'P9-B op {op_id} ({op}) lacks a resource demand')
        mapped.append(ds)
    for item in weights['per_input_allocations']:
        if item['category'] in weights['excluded_from_common'] and item['category'] != 'K17 local shard':
            continue
        row = inventory['operations'][item['op_id']]
        minimum = 'A_partition' if item['category'] == 'K17 local shard' else 'A_semantic'
        mapped[item['op_id']].append(ResourceDemand(0, _layer(row), item['op_id'], row['family'], 'HBM', item['bytes'],
                                                   'B', 'MANDATORY_HBM_READ', minimum, item['allocation_id'],
                                                   'cold full-allocation read for this fixed layout', item['source'],
                                                   static_weight=True, conditions=('cold static weights',)))
    return mapped


def _require_tokens(path, *ordered):
    source = path.read_text(encoding='utf-8')
    offset = 0
    for token in ordered:
        index = source.find(token, offset)
        if index < 0:
            raise ValueError(f'Missing ordered source witness {token!r} in {path}')
        offset = index + len(token)
    return _ref(path)


def prove_k17_dependency_bound(inventory, capacities, *, link_gbs=None):
    if set(inventory['k17_stage_dependencies']) != set(RANKS):
        raise ValueError('K17 requires the stage proof on every rank')
    ledger = build_lmhead_resource_ledger()
    operator_path = DS7 / 'examples/operators/glm53_10t_k17_lmhead_w8'
    cube_source = _require_tokens(operator_path / 'k17_bf16_nz.cpp', 'b.SetL2CacheHint', 'CACHE_MODE_DISABLE',
                                  'MK_SYNC_WAIT(sync);', 'mm(lhs, rhs, dst,')
    peer_source = _require_tokens(operator_path / 'dp8_shmem.cpp', 'MK_SYNC_WAIT(sync);', 'shmem_ptr(',
                                  'Copy(remote', 'shmem_quiet();', 'shmemx_signal_op(ready',
                                  'shmem_signal_wait_until(ready', 'shmemx_signal_op(done',
                                  'shmem_signal_wait_until(done')
    events = ('input_ready', 'gather', 'gather_complete', 'gemm', 'gemm_complete', 'exchange', 'logits_ready')
    edges = [DependencyEdge(a, b, 'REMOTE_READY' if a in {'gather', 'exchange'} else 'GM_COUNTER',
                            'A_ABI', a, b, peer_source if a in {'gather', 'exchange'} else inventory['source'])
             for a, b in zip(events, events[1:])]
    graph = build_resource_dependency_graph(edges, 'A_ABI')
    capacities = dict(capacities)
    for key, unit in (('HBM', 'B'), ('HCCS_TX', 'B'), ('Cube_BF16', 'FLOP')):
        qualified_capacity(capacities.get(key), unit, required=True, resource=key)
    if link_gbs is not None:
        _positive_geometry(link_gbs)
        capacities['HCCS_TX'] = replace(capacities['HCCS_TX'], value_si=link_gbs * NS,
                                       conditions=(f'Conditional {link_gbs} GB/s directional TX scenario',))

    def demand(resource, quantity, unit, stage, source, *, allocation=None):
        kind = {'HBM': 'MANDATORY_HBM_READ', 'HCCS_TX': 'NETWORK_TX', 'Cube_BF16': 'CUBE_FLOP'}[resource]
        return ResourceDemand(0, None, inventory['k17_op_ids'][stage], 'LMHead', resource, quantity, unit,
                              kind, 'A_ABI', allocation, 'verified full K17 stage', source,
                              static_weight=resource == 'HBM', conditions=('cold sharded weight',) if resource == 'HBM' else ())

    gather = WindowWork('gather', demand('HCCS_TX', ledger['gather_tx_bytes'], 'B', 0, peer_source), proof_ref=peer_source)
    exchange = WindowWork('exchange', demand('HCCS_TX', ledger['exchange_tx_bytes'], 'B', 2, peer_source), proof_ref=peer_source)
    weight = WindowWork('gemm', demand('HBM', ledger['shard_weight_bytes'], 'B', 1, cube_source, allocation='K17/BF16/shard'),
                        wait_before_load=True, l2_cache_bypass=True, proof_ref=cube_source)
    cube = WindowWork('gemm', demand('Cube_BF16', ledger['cube_flops_shard'], 'FLOP', 1, cube_source))
    ag = compute_dependency_window_bound(graph, 'input_ready', 'gather_complete', (gather,), capacities)
    mm = compute_dependency_window_bound(graph, 'gather_complete', 'gemm_complete', (weight, cube), capacities)
    ex = compute_dependency_window_bound(graph, 'gemm_complete', 'logits_ready', (exchange,), capacities)
    wave = compute_partition_wave_bound(ledger['tile_count'], ledger['tile_flops'], 32, capacities['Cube_BF16'],
                                        capacity_lanes=32, tier='A_ABI', source_ref=cube_source)
    mm_strong = max((x for x in (mm, wave) if x.lower_ns is not None), key=lambda x: x.lower_ns)
    path = compute_dependency_critical_path_bound(graph, windows={('input_ready', 'gather_complete'): ag,
                                                                 ('gather_complete', 'gemm_complete'): mm_strong,
                                                                 ('gemm_complete', 'logits_ready'): ex})
    path = replace(path, rule_id='K17_rank_local_gather_gemm_exchange', assumptions=(*path.assumptions,
                   'TX finishes before the local stage completes; valid under cross-rank arrival skew'))
    return {'ledger': ledger, 'dag': edges, 'certificate': path, 'gather_window': ag, 'gemm_window': mm,
            'exchange_window': ex, 'cube_wave': wave,
            'buffer_payloads_bytes': {'L1_AB_double': 425984, 'L0A_per_slot': 4096, 'L0B_per_slot': 22528,
                                      'L0C_double': 180224},
            'source_contract': {'wait_before_load': True, 'l2_cache_bypass': True,
                                'peer_tx_completes_before_notify': True, 'same_rank_causal_chain': True}}


def make_p9b_contract(inventory):
    return ExecutionContract('glm53_10t_e56', 'MXFP4 experts, MXFP8 projections, BF16 output and HF32 mHC',
                             'TP1/DP8/EP8', RANKS, 8, 8960, GRAPH_ENDPOINT, 'full BF16 vocabulary logits',
                             'replicated backbone and fixed expert placement', 'DP8 BF16 contiguous vocabulary shards',
                             'S0 factors only; complete state replay outside target', 'conditional single-window cold weights',
                             graph_digest=inventory['identity']['origin_rank0_sha256'],
                             plan_digest=inventory['identity']['plan_sha256'])


def compare_contract_compatible_observation(certificate, contract, observation, *, stat_type=CRITICAL_STAT):
    """Compare only identity-matched endpoints and preserve falsifying residuals."""
    if (not observation or observation.get('endpoint') != contract.endpoint or certificate.endpoint != contract.endpoint
            or observation.get('stat_type') != stat_type or observation.get('contract') != contract
            or not observation.get('source') or certificate.lower_ns is None
            or certificate.status not in {'PROVEN', 'CONDITIONAL'}):
        return {'status': 'unpaired', 'bound_violation': None, 'signed_residual_ns': None, 'speedup_ceiling': None}
    upper = _exact(observation['ms']) * 10**6
    if upper <= 0:
        raise ValueError('Verified observation must have a positive finite duration')
    lower = certificate.lower_ns
    return {'status': certificate.status, 'upper_ns': upper, 'lower_ns': lower, 'signed_residual_ns': upper - lower,
            'speedup_ceiling': ceil_speedup(upper, lower) if lower > 0 else None,
            'bound_violation': upper < lower, 'source': observation['source'], 'endpoint': contract.endpoint,
            'stat_type': stat_type, 'assumptions': certificate.assumptions}


def prove_nested_full_graph_bounds(inventory, weights, capacities, *, operation_demands=None):
    """Prove nested resource relaxations on a fixed numerical/model contract."""
    contract = make_p9b_contract(inventory)
    common = weights['common_bytes']
    lm = build_lmhead_resource_ledger()
    head = lm['shard_weight_bytes']
    if head != weights['counts_by_category_bytes']['K17 local shard']:
        raise ValueError('K17 origin shard and panel geometry disagree')
    # Each W8 token requires 16 distinct experts. Across 75 layers, some rank
    # holds at least ceil(75*16/8) active layer-experts, regardless of routing.
    expert = build_moe_resource_ledger([1, 0, 0, 0, 0, 0, 0])
    expert_bytes = expert['w13_weight_bytes'] + expert['w2_weight_bytes']
    layer_count = inventory['family_counts']['Split-K Router'] // 2
    total_active_experts = layer_count * 16
    rank_floor = math.ceil(Fraction(total_active_experts, len(RANKS)))
    ranks = len(RANKS)
    global_weights = common + total_active_experts * expert_bytes + lm['full_weight_bytes']
    semantic_weights = ranks * common + total_active_experts * expert_bytes + lm['full_weight_bytes']
    rates = capacities.get('HBM')
    qualified_capacity(rates, 'B', required=True, resource='HBM')
    refs = (weights['origin'], rates.source_ref, expert['source'])
    assumptions = (*rates.conditions, 'single-window cold weights', 'fixed model and numeric weight encoding')
    values = {
        'A_global': capacity_bound_ns(global_weights, rates, 'B', parallelism=ranks, required=True),
        'A_semantic': capacity_bound_ns(semantic_weights, rates, 'B', parallelism=ranks, required=True),
        'A_partition': capacity_bound_ns(common + rank_floor * expert_bytes + head, rates, 'B', required=True),
    }
    proofs = {tier: _certificate('cold_weight_system_conservation' if tier == 'A_semantic' else 'cold_weight_pigeonhole',
                                 tier, contract.endpoint, 'HBM', value, (*refs, lm['source']),
                                 (*assumptions, *((contract.backbone_placement,) if tier != 'A_global' else ()),
                                  *((contract.output_contract, 'complete vocabulary BF16 weight once across the eight HBM domains')
                                    if tier == 'A_semantic' else ()),
                                  *((contract.lmhead_placement,) if tier == 'A_partition' else ())))
              for tier, value in values.items()}
    k17 = prove_k17_dependency_bound(inventory, capacities)
    # Do not add the global HBM floor to K17: the full-graph floor already
    # includes those same weight bytes and communication can overlap other work.
    b8 = build_b8_resource_ledger(layers=layer_count, bandwidth=capacities['HCCS_TX'])
    abi_network = capacity_bound_ns(b8['dispatch_tx_bytes_per_rank'] + k17['ledger']['gather_tx_bytes']
                                    + k17['ledger']['exchange_tx_bytes'], capacities['HCCS_TX'], 'B', required=True)
    network_cert = _certificate('b8_k17_fixed_tx', 'A_ABI', contract.endpoint, 'HCCS_TX', abi_network,
                                (b8['source'], k17['ledger']['source'], capacities['HCCS_TX'].source_ref),
                                capacities['HCCS_TX'].conditions)
    admissible = [proofs['A_partition'], k17['certificate'], network_cert]
    if operation_demands is not None:
        can_charge = [d for op in operation_demands for d in op if d.resource != 'HBM']
        fixed_rates = {d.resource: d.unit for d in can_charge if d.demand_kind in {'CUBE_FLOP', 'NETWORK_RX', 'NETWORK_TX'}}
        for name, unit in fixed_rates.items():
            qualified_capacity(capacities.get(name), unit, required=True, resource=name)
        combined = compute_resource_work_bound(can_charge, capacities, 'A_ABI', contract.endpoint)
        if combined.lower_ns is not None:
            admissible.append(combined)
    limiting = max(admissible, key=lambda p: p.lower_ns)
    proofs['A_ABI'] = replace(limiting, tier='A_ABI', rule_id='max_admissible_full_graph_bounds')
    if list(p.lower_ns for p in proofs.values()) != sorted(p.lower_ns for p in proofs.values()):
        raise AssertionError('Nested physical bounds must be monotone without clamping')
    return {'contract': contract, 'tiers': proofs, 'pigeonhole_active_experts_per_rank': rank_floor,
            'global_aggregate_mandatory_weight_bytes': global_weights, 'mandatory_expert_bytes_per_layer_expert': expert_bytes,
            'semantic_aggregate_mandatory_weight_bytes': semantic_weights,
            'k17': k17, 'k17_link_400': prove_k17_dependency_bound(inventory, capacities, link_gbs=400),
            'abi_network_certificate': network_cert, 'abi_candidate_certificates': admissible,
            'unproven_internal_pipeline': compute_pipeline_bound([(None, None, None)], source_ref=expert['source']),
            'combination': 'max over independently valid bounds on the same graph endpoint'}


def load_p9b_profile_observations(evidence_dir: Path = P9B, profile_dir: Path = PROFILE, *, duration_scale=1):
    """Diagnostic-only inputs. Deliberately separate from static proof loading."""
    scale = _exact(duration_scale)
    if scale <= 0:
        raise ValueError('Profile scale must be positive')
    with tarfile.open(evidence_dir / 'capture-evidence.tgz') as archive:
        with archive.extractfile('capture/tile-profile.csv') as stream:
            tiles = list(csv.DictReader(io.TextIOWrapper(stream, encoding='utf-8-sig')))
    fields = ('median_tile_us', 'max_tile_p50_us')
    for row in tiles:
        for key in fields:
            if row[key]:
                row[key] = _exact(row[key]) * scale
    meta = _json(profile_dir / 'summary.json')['capture_metadata']
    raw_spans = {}
    for file in sorted((profile_dir / 'profile').rglob('kernel_details.csv')):
        match = re.match(r'dp(\d+)_', file.parents[1].name)
        if not match:
            continue
        with file.open(encoding='utf-8-sig', newline='') as s:
            raw_spans[int(match[1])] = [_exact(row['Duration(us)']) * scale / 1000 for row in csv.DictReader(s)
                                       if row['Name'] == 'pk_static_main_0' and _exact(row['Duration(us)']) >= 20_000]
    if set(raw_spans) != set(RANKS) or any(len(x) != 16 for x in raw_spans.values()):
        raise ValueError('Profile does not contain the expected 16 target kernels on all eight ranks')
    summary = {}
    by_kernel = defaultdict(list)
    for row in tiles:
        if row['max_tile_p50_us'] != '':
            by_kernel[row['kernel']].append(row['max_tile_p50_us'])
    for name, samples in sorted(by_kernel.items()):
        summary[name] = {'samples': len(samples), 'max_tile_p50_us_median': median(samples), 'max_us': max(samples)}
    return {'evidence_kind': 'DIAGNOSTIC_ONLY', 'host': meta['host'], 'capture_metadata': meta,
            'tile_source': _ref(evidence_dir / 'capture-evidence.tgz') + '::capture/tile-profile.csv',
            'tile_kernel_statistics': summary, 'tile_op_rows': tiles,
            'persistent_kernel': {'endpoint': 'pk_static_main_0', 'stat_type': 'pooled_rank_window_median',
                                  'ms': median([x for ranks in raw_spans.values() for x in ranks]),
                                  'ordinal_max_rank_p50_ms': median([max(x) for x in zip(*raw_spans.values())]),
                                  'ordinal_alignment_only': True, 'count': 128}}
