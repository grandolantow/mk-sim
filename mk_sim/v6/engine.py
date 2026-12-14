"""Tile DAG evaluation and an event-driven shared HBM work-conserving bus."""

from array import array
from collections import Counter, OrderedDict, defaultdict, deque
from dataclasses import dataclass, replace
from heapq import heapify, heappop, heappush
from math import ceil, hypot
from statistics import median
from time import perf_counter

from .cost_model import L2_BYTES, estimate, stock_reference, with_workers, cube_rate
from .families import simulated
from .work import sparse_pipeline
from .ir import CSR, MemoryAccess
from .routing import routed_floor, routed_lanes


@dataclass
class Schedule:
    successors: CSR
    order: array
    owners: tuple
    lane_predecessors: dict
    count: int
    edge_wake: array
    in_degree: tuple
    early_vector_edges: dict
    plain_releases: tuple
    wake_releases: tuple


def compile_schedule(graph, plan):
    if plan.fingerprint != graph.fingerprint:
        raise ValueError("plan fingerprint differs from graph")
    size = len(graph.tile_op)
    owners = plan.owners(size)
    expected = graph.given_plan.owners(size)
    if any(len(a) != len(b) for a, b in zip(owners, expected, strict=True)):
        raise ValueError("plan changes execution multiplicity")
    rows = [set(graph.successors[i]) for i in range(size)]
    # The before-counter path already carries this dependency and its wake.
    # Reduce the hot CSR without discarding either edge from the source IR.
    waiting = defaultdict(set)
    counter_nodes = set()
    join_waiters = defaultdict(set)
    for join, waiter in graph.counter_wakes:
        waiting[waiter].add(join)
        counter_nodes.add(join)
        join_waiters[join].add(waiter)
    join_prods = defaultdict(set)
    if counter_nodes:
        for source in range(size):
            for child in graph.successors[source]:
                if child in counter_nodes:
                    join_prods[child].add(source)
    for row in rows:
        notifying = row & counter_nodes
        if notifying:
            row.difference_update(child for child in tuple(row)
                                  if child in waiting and not notifying.isdisjoint(waiting[child]))
    lane_predecessors = {}
    fifo_roles = defaultdict(dict)
    lane_pos = [{} for _ in range(len(plan.lanes))]
    for lane, queue in enumerate(plan.lanes):
        pos = lane_pos[lane]
        for idx, tile in enumerate(queue):
            pos[tile] = idx
        for a, b in zip(queue, queue[1:]):
            if len(owners[a]) == 3:
                bits = fifo_roles[a]
                bits[b] = bits.get(b,0) | (1 << owners[a].index(lane))
            rows[a].add(b)
            if len(owners[b]) == 3:
                lane_predecessors.setdefault(b, {})[lane] = a
    # Pure topological qprune & physical waiting-lane deduplication (W_phys <= 96).
    # Deduplicate counters sharing an identical producer set (matching BlockRT's
    # physical counter coalescing; identity on source graphs) and skip cross-core
    # wake charges whenever FIFO queue order already covers all producer or
    # earlier-waiter dependencies on every lane owned by the consumer.
    wake_weight = {}
    if counter_nodes:
        by_prods = defaultdict(list)
        for join in counter_nodes:
            by_prods[frozenset(join_prods[join])].append(join)
        for prods, joins in by_prods.items():
            all_waiters = {v for j in joins for v in join_waiters[j]}
            rem = []
            for v in all_waiters:
                lv = owners[v]
                if prods and lv and all(all(l in owners[u] and lane_pos[l][u] < lane_pos[l][v]
                                            for l in lv) for u in prods):
                    continue
                rem.append(v)
            earliest = {}
            for v in rem:
                for l in owners[v]:
                    p = lane_pos[l][v]
                    if p < earliest.get(l, 10**9):
                        earliest[l] = p
            kept = {v for v in rem if not (owners[v] and all(earliest[l] < lane_pos[l][v]
                                                             for l in owners[v]))}
            w_phys = min(96, len(earliest)) if kept else 0
            for j in joins:
                for v in join_waiters[j]:
                    wake_weight[j, v] = w_phys if v in kept else 0
    successors = CSR.from_rows(rows)
    order = successors.topological_order()
    degree = [0] * size
    for child in successors.edges:
        degree[child] += 1
    wakes = array("B", (wake_weight.get((source, child), 0)
                        for source, row in enumerate(rows) for child in row))
    early = {node: {child: mask for child, mask in children.items()
                    if not mask & 1 and child not in graph.successors[node]}
             for node, children in fifo_roles.items()}
    wake_releases = [tuple((child, wake_weight[source, child]) for child in row
                           if wake_weight.get((source, child), 0) > 0)
                     for source, row in enumerate(rows)]
    plain_releases = [tuple(child for child in row if wake_weight.get((source, child), 0) == 0)
                      for source, row in enumerate(rows)]
    return Schedule(successors, order, owners, lane_predecessors, size, wakes, tuple(degree),
                    {node: children for node, children in early.items() if children},
                    tuple(plain_releases), tuple(wake_releases))


@dataclass
class SimResult:
    fidelity: str
    elapsed_ms: float
    rank_ms: tuple
    body_start_us: list
    body_end_us: list
    finish_us: list
    critical_path: tuple
    mix_arrivals_us: dict
    by_family_us: dict
    bus_bytes: float = 0
    l2_hits: int = 0
    read_bytes: float = 0
    write_bytes: float = 0
    windows: tuple = ()
    vector_release_us: dict | None = None

    activity: dict | None = None
    representative: dict | None = None

    def summary(self):
        return {
            **(self.activity or {}), "representative": self.representative,
            "fidelity": self.fidelity,
            "U_pooled_ms": median(t for row in self.windows for t in row["rank_ms"])
            if self.windows else median(self.rank_ms),
            "U_critical_ms": median(row["U_critical_ms"] for row in self.windows)
            if self.windows else max(self.rank_ms), "rank_ms": self.rank_ms,
            "rank_scenario": self.windows[0]["scenario"] if self.windows else "single rank or symmetric scenario",
            "routing_windows": self.windows,
            "HBM_read_bytes": self.read_bytes, "HBM_write_bytes": self.write_bytes,
            "simulate_ms": self.elapsed_ms, "critical_path_nodes": len(self.critical_path),
            "critical_path_family_us": self.by_family_us, "HBM_bytes": self.bus_bytes,
            "L2_hit_requests": self.l2_hits,
        }


def tile_costs(graph, params, stock_graph=None):
    cache = {}
    result = []
    for op in graph.ops:
        role = "AIC" if op.tiling[1] == "MIX" else op.tiling[1]
        if role == "mixed-worker-classes":
            role = "AIV"
        key = (op.signature, op.traffic_bytes, op.flops)
        if key not in cache:
            reference = stock_reference(op, stock_graph, role, params)
            side = (tuple(stock_reference(op, stock_graph, f"AIV{i}", params) for i in range(2))
                    if op.tiling[1] == "MIX" else None)
            base = estimate(op, role, params, transport_stock=reference, vector_stock=side)
            cache[key] = with_workers(op, base, params, graph.impl.context_rows)
        result.append(cache[key])
    return result


def _timeline(schedule, service, dispatch, notify, wake_base, wake_per_lane=0.0):
    n = schedule.count
    arrivals, visible = [0.0]*n, [0.0]*n
    starts, ends, finish = [0.0]*n, [0.0]*n, [0.0]*n
    parent, publisher = [-1]*n, [-1]*n
    owners = schedule.owners
    plain, wakeups = schedule.plain_releases, schedule.wake_releases
    for u in schedule.order:
        if not owners[u]:
            if visible[u] > arrivals[u]:
                start = visible[u]
                parent[u] = publisher[u]
            else:
                start = arrivals[u]
            end = done = start
        else:
            ready = arrivals[u] + dispatch[u]
            if visible[u] > ready:
                start = visible[u]
                parent[u] = publisher[u]
            else:
                start = ready
            end = start + service[u]
            done = end + notify[u]
        starts[u], ends[u], finish[u] = start, end, done
        for v in plain[u]:
            if done > arrivals[v]:
                arrivals[v], parent[v] = done, u
        for v, w in wakeups[u]:
            time = done + wake_base + wake_per_lane * w
            if time > visible[v]:
                visible[v], publisher[v] = time, u
    return starts, ends, finish, parent


class WorkingSet:
    """LRU of explicit tensor regions. Unknown identities are cold misses."""

    def __init__(self, capacity=L2_BYTES):
        self.capacity = capacity
        self.resident = OrderedDict()
        self.used = 0
        self.hits = 0

    def hit(self, key):
        if key not in self.resident:
            return False
        self.resident.move_to_end(key)
        self.hits += 1
        return True

    def install(self, key, size):
        if key is None or size > self.capacity:
            return
        if key in self.resident:
            self.resident.move_to_end(key)
            return
        while self.used + size > self.capacity:
            _, old = self.resident.popitem(last=False)
            self.used -= old
        self.resident[key] = size
        self.used += size

    def access(self, key, size):
        if self.hit(key):
            return 0
        self.install(key, size)
        return size


def polled_ready(lane_ready, visible, period):
    if visible <= lane_ready:
        return lane_ready
    if period <= 0:
        return visible
    return lane_ready + ceil((visible-lane_ready)/period)*period


def bus_rates(physical, nr, nw):
    """Two directional ceilings, with normalized duplex contention.
    Equal-pressure throughput is bounded by the 950DT 4 TB/s interface.
    No PR-specific contention coefficient is imported.
    """
    read, write = physical.read_bytes_per_us, physical.mixed_bytes_per_us
    br = min(read, nr*physical.single_bytes_per_us)
    bw = min(write, nw*physical.single_bytes_per_us)
    if nr and nw:
        x, y = br/read, bw/write
        alpha = min(1., max(0., (read+write)/4_000_000 - 1))
        load = max(1., max(x,y)+alpha*min(x,y), (br+bw)/4_000_000)
        br, bw = br/load, bw/load
    return (br/nr if nr else 0, bw/nw if nw else 0)


def worker_cost(costs, graph, u):
    op = costs[graph.tile_op[u]]
    return op.workers[graph.tile_local[u]] if op.workers else op


def _rank_events(graph, schedule, costs, dispatch, notify, physical, delays, route_work, peer=None,
                 *, l2_capacity=L2_BYTES, poll_us=0, wake_per_lane=0.0):
    """Service reads and writes on separate queues with a shared bus limit."""
    n = schedule.count
    starts, ends, finish, parent, arrivals = [0.0]*n, [0.0]*n, [0.0]*n, [-1]*n, [0.0]*n
    pending = list(schedule.in_degree)
    remaining = [0]*n
    cache_done = [0.0]*n
    worker_free = [0.0]*n
    port_free = 0.0
    # One shared port budget per domain. Cap each worker independently.
    port_rate = 32*physical.single_bytes_per_us
    visible = [0.0]*n
    publisher = [-1]*n
    rates = {}
    events = [(dispatch[i], 0, i) for i, degree in enumerate(pending) if not degree]
    heapify(events)
    reads, writes = [], []
    read_clock = write_clock = wall = read_bytes = write_bytes = 0.0
    coalesced = {}
    read_queues = {}
    strip_ready = {}
    early = {}
    ws = WorkingSet(l2_capacity)
    physical_reads = graph.memory_accesses or {}
    physical_costs = [worker_cost(costs,graph,u) if lanes else None
                      for u,lanes in enumerate(schedule.owners)]
    for u, (cost, _) in route_work.items():
        physical_costs[u] = cost
    efficiency = tuple({"ND": physical.nd_efficiency, "PanelNZ": physical.panel_nz_efficiency}
                       .get(op.layout, 1.0) for op in graph.ops)
    offsets, edges, wakes = schedule.successors.offsets, schedule.successors.edges, schedule.edge_wake

    def release(u, v, time, wake_w=0):
        if wake_w:
            vis = time + physical.wake_us + wake_per_lane * wake_w
            if vis > visible[v]:
                visible[v], publisher[v] = vis, u
        elif time > arrivals[v]:
            arrivals[v], parent[v] = time, u
        pending[v] -= 1
        if pending[v] == 0:
            ready = arrivals[v]+dispatch[v]
            if visible[v] > ready:
                parent[v] = publisher[v]
                ready = polled_ready(ready,visible[v],poll_us)
            heappush(events, (max(time,ready), 0, v))

    def compute_tail(u, ready):
        cost = physical_costs[u]
        data_us = max(ready,cache_done[u])-starts[u]
        service = (sparse_pipeline(cost.sfa_stages,data_us) if cost.sfa_stages
                   else hypot(data_us,cost.compute_us))
        when = starts[u]+service+cost.serial_us+delays.get(u,0)
        if cost.strip_services or cost.aiv_net_us is not None or cost.side_envelope_us is not None:
            if cost.strip_services:
                produced = starts[u]
                consumed = [produced, produced]
                cube_work = 0.0
                ready_by_region = strip_ready.pop(u, {})
                for key, cube_us, aiv0, aiv1 in cost.strip_services:
                    cube_work += cube_us
                    # The two-stage interval uses the bytes issued for this
                    # strip, so a later expert read cannot hold earlier AIV work.
                    available = ready_by_region.get(key, ready)
                    produced = max(produced+cube_us, starts[u]+hypot(available-starts[u], cube_work))
                    consumed[0] = max(consumed[0],produced)+aiv0
                    consumed[1] = max(consumed[1],produced)+aiv1
                v0, v1 = consumed
            elif cost.aiv_net_us is not None:
                v0, v1 = (when + min(x,cost.dependent_vector_us) for x in cost.aiv_net_us)
            else:
                v0, v1 = [max(ready, starts[u]+x) for x in cost.side_envelope_us]
            when = max(when,v0,v1)
            for child, mask in schedule.early_vector_edges.get(u,{}).items():
                side = v0 if mask == 2 else v1 if mask == 4 else max(v0,v1)
                if side < when:
                    time = side+notify[u]
                    early.setdefault(u,{})[child] = time
                    heappush(events,(time,2,u,child))
        heappush(events,(when,3,u))

    def store_ready(u, key, time):
        if physical_costs[u].strip_services:
            strip_ready.setdefault(u, {})[key] = time

    def enqueue_read(u, time):
        nonlocal read_bytes, port_free
        queue = read_queues[u]
        while queue:
            acc = queue.popleft()
            key = acc.region
            resident = acc.cache_policy == "l2_resident"
            if resident or ws.hit(key):
                ws.hits += int(resident)
                port_free = max(time,port_free)+acc.nbytes/port_rate
                worker_free[u] = max(time,worker_free[u])+acc.nbytes/physical.single_bytes_per_us
                cache_done[u] = max(port_free,worker_free[u])
                store_ready(u,key,cache_done[u])
                remaining[u] -= 1
                continue
            if key is not None and key in coalesced:
                coalesced[key].append(u)
                continue
            if key is not None:
                coalesced[key] = [u]
            read_bytes += acc.nbytes
            heappush(reads,(read_clock+acc.nbytes/efficiency[graph.tile_op[u]],u,key,acc.nbytes))
            break
        if not queue:
            del read_queues[u]

    while reads or writes or events or (peer and peer.waiting):
        # Fair among active bursts, then enforce read, write and shared limits.
        rt = wt = float("inf")
        evt = events[0][0] if events else float("inf")
        if reads or writes:
            nr, nw = len(reads), len(writes)
            pair = nr,nw
            if pair not in rates:
                rates[pair] = bus_rates(physical,nr,nw)
            r,w = rates[pair]
            if nr:
                rt = wall+max(0, reads[0][0]-read_clock)/r
            if nw:
                wt = wall+max(0, writes[0][0]-write_clock)/w
            time = min(rt, wt, evt)
        else:
            time = evt
        if peer and not (yield time, events):
            continue
        if reads or writes:
            read_clock += (time-wall)*r
            write_clock += (time-wall)*w
        wall = time
        if rt <= min(wt, evt):
            _, u, key, size = heappop(reads)
            ws.install(key, size)
            consumers = coalesced.pop(key) if key is not None else (u,)
            if u in read_queues:
                enqueue_read(u, wall)
            for consumer in consumers:
                store_ready(consumer,key,wall)
                remaining[consumer] -= 1
                if not remaining[consumer]:
                    compute_tail(consumer, wall)
            continue
        if wt <= evt:
            _, u = heappop(writes)
            for acc in physical_reads.get(u, ()):
                if acc.direction == "write":
                    ws.install(acc.region, acc.nbytes)
            ends[u] = wall
            heappush(events, (wall+notify[u], 1, u))
            continue
        event = heappop(events)
        phase, u = event[1], event[2]
        if phase == 0 and peer and u in peer.barriers:
            peer.arrive(u, wall, 4)
            continue
        if phase in (0, 4):
            starts[u] = wall
            if not schedule.owners[u]:
                ends[u] = finish[u] = wall
                for i in range(offsets[u],offsets[u+1]):
                    release(u,edges[i],wall,wakes[i])
                continue
            cost = physical_costs[u]
            ops_access = route_work[u][1] if u in route_work else physical_reads.get(u, ())
            requests = [acc for acc in ops_access if acc.direction == "read"]
            untracked = max(0, cost.miss_bytes-sum(acc.nbytes for acc in requests))
            if untracked:
                requests.append(MemoryAccess(None, 0, untracked, "read", "bypass"))
            remaining[u] = len(requests)
            if requests:
                read_queues[u] = deque(requests)
                enqueue_read(u,wall)
            if not remaining[u]:
                compute_tail(u, wall)
        elif phase == 2:
            release(u, event[3], wall)
        elif phase == 3 and peer and u in peer.returns and peer.returns[u][0] != peer.rank:
            peer.arrive(u, wall, 5)
        elif phase in (3, 5):
            cost = physical_costs[u]
            if graph.ops[graph.tile_op[u]].indexed_writeback is not None:
                size = sum(acc.nbytes for acc in physical_reads[u] if acc.direction == "write")
            else:
                size = cost.write_bytes_by_tile[graph.tile_local[u]] if cost.write_bytes_by_tile else cost.write_bytes
            if size:
                write_bytes += size
                heappush(writes, (write_clock+size, u))
            else:
                ends[u] = wall
                heappush(events, (wall+notify[u], 1, u))
        else:
            finish[u] = wall
            early_children = early.get(u, ())
            for i in range(offsets[u], offsets[u+1]):
                v = edges[i]
                if v not in early_children:
                    release(u, v, wall, wakes[i])
    return (starts, ends, finish, parent), read_bytes, write_bytes, ws.hits, early


def _event_timeline(graph, schedule, costs, dispatch, notify, physical, delays, route_work,
                    *, l2_capacity=L2_BYTES, poll_us=0, wake_per_lane=0.0):
    runner = _rank_events(graph, schedule, costs, dispatch, notify, physical, delays, route_work,
                          l2_capacity=l2_capacity, poll_us=poll_us, wake_per_lane=wake_per_lane)
    try:
        next(runner)
    except StopIteration as done:
        return done.value
    raise AssertionError("uncoupled rank engine unexpectedly suspended")


class _PeerEvents:
    def __init__(self, rank, graph, arrivals, released):
        self.rank = rank
        self.barriers = frozenset(graph.peer_barriers)
        self.returns = graph.b8_return_tiles or {}
        self.rank_count = graph.impl.ranks
        self.arrivals = arrivals
        self.released = released
        self.waiting = 0

    def arrive(self, tile, time, resume_phase):
        # The native B8 worker publishes its slice then waits for the matching
        # worker on the other owner. The local W2 dependency is in the native DAG.
        if resume_phase == 5:
            other_rank, copies = self.returns[tile]
            pair = ((self.rank, tile), (other_rank, copies[self.rank]))
            key, parties = tuple(sorted(pair)), 2
        else:
            key, parties = tile, self.rank_count
        waiting = self.arrivals.setdefault(key, [])
        waiting.append((self.rank, tile, resume_phase, time))
        self.waiting += 1
        if len(waiting) == parties:
            self.released.extend((rank, (time, phase, node), arrival) for rank, node, phase, arrival in waiting)
            del self.arrivals[key]


def _coupled_timelines(graph, schedule, costs, params, window):
    """Interleave rank-local bus events on one clock, allowing peer events to re-time local requests."""
    p = params.physical
    dispatch = [p.dispatch_us if positions else 0 for positions in schedule.owners]
    notify = [p.notify_us if positions else 0 for positions in schedule.owners]
    arrivals, released = {}, []
    ranks = range(graph.impl.ranks)
    peers = [_PeerEvents(rank, graph, arrivals, released) for rank in ranks]
    runners, queue, results = [], [], [None]*len(peers)
    tickets = [0]*len(peers)
    groups = window.get("per_rank_layer_groups", {})
    event_queues = [None]*len(peers)
    wait_summary = {"return_pairs": 0, "return_peer_wait_us": 0.0}

    def advance(rank, run, *, first=False):
        try:
            time, events = next(runners[rank]) if first else runners[rank].send(run)
        except StopIteration as done:
            results[rank] = done.value
            return
        event_queues[rank] = events
        tickets[rank] += 1
        if time != float("inf"):
            heappush(queue, (time, rank, tickets[rank]))

    for rank in ranks:
        route = _route_work(graph, costs, groups.get(str(rank)), params.boundary)
        route = route or _source_rank_work(graph, costs, rank, params.boundary)
        if window.get("li_pool_lengths"):
            by_op = {}
            for u,oid in enumerate(graph.tile_op):
                if 0 <= oid < len(graph.ops) and graph.ops[oid].name == "glm53_10t_li_m8_local_topk":
                    op = graph.ops[oid]
                    lengths = window["li_pool_lengths"][str(rank)][op.layer]
                    if oid not in by_op:
                        by_op[oid] = with_workers(op, replace(costs[oid],workers=()), params,
                                                 graph.impl.context_rows, lengths)
                    route[u] = (by_op[oid].workers[graph.tile_local[u]], ())
        runners.append(_rank_events(graph, schedule, costs, dispatch, notify, p, {}, route, peers[rank],
                                    l2_capacity=params.boundary["l2_bytes"],
                                    poll_us=params.provenance.get("poll_us", 0.0),
                                    wake_per_lane=params.provenance.get("wake_per_lane_us", 0.0)))
        advance(rank, False, first=True)
    while queue:
        _, rank, ticket = heappop(queue)
        if ticket != tickets[rank]:
            continue
        advance(rank, True)
        if released:
            affected = set()
            for dest, event, arrived_at in released:
                heappush(event_queues[dest], event)
                peers[dest].waiting -= 1
                affected.add(dest)
                if event[1] == 5:
                    wait_summary["return_pairs"] += 1
                    wait_summary["return_peer_wait_us"] += event[0]-arrived_at
            released.clear()
            for dest in affected:
                advance(dest, False)
    if arrivals or any(result is None for result in results):
        raise ValueError(f"cross-rank cycle at {len(arrivals)} pending rendezvous")
    wait_summary["return_pairs"] //= 2
    return results, wait_summary


def _route_work(graph, costs, groups, boundary):
    """Project expert prefix sums into per-worker data, compute and writeback."""
    if groups is None:
        return {}
    per_op = {}
    result = {}
    for node, oid in enumerate(graph.tile_op):
        if not 0 <= oid < len(graph.ops):
            continue
        op = graph.ops[oid]
        if op.family != "routed_gemm" or not op.layer.startswith("e56_moe_slot_"):
            continue
        cost = costs[oid]
        if oid not in per_op:
            ends = groups[int(op.layer.rsplit("_", 1)[-1])]
            rows = tuple(b-a for a,b in zip((0,*ends), ends))
            lanes = routed_lanes(op, rows)
            experts = boundary["routed_fixture_experts"]
            m = boundary["routed_fixture_rows"]
            fixture = routed_lanes(op, tuple(m//experts+(i < m%experts) for i in range(experts)))
            peak_rows = max(sum(n for _, _, n in lane) for lane in fixture)
            strips = (8 if "_k1_" in op.name else 4) if "w13" in op.name else op.tiling[0]
            strip_bytes = int(cost.logical_bytes*op.tiling[0]/(experts*strips))
            per_op[oid] = lanes, peak_rows, strip_bytes, strips
        lanes, peak_rows, strip_bytes, strips = per_op[oid]
        work = lanes[graph.tile_local[node]]
        accesses = [MemoryAccess((op.layer, op.name, expert, shard), 0, strip_bytes, "read")
                    for expert, shard in dict.fromkeys((e, s) for e,s,_ in work)]
        w13 = "w13" in op.name
        live_rows = sum(n for _, _, n in work)
        cube, vector = routed_floor(op, work, boundary)
        share = live_rows/peak_rows
        compute = max(cube, cost.compute_us*share)
        strips_service = ()
        if w13 and work:
            keys = {(acc.tensor_id[-2],acc.tensor_id[-1]): acc.region for acc in accesses}
            strips_service = tuple(
                (keys[e,s], compute*rows/live_rows,
                 routed_floor(op, ((e,s,rows),), boundary)[1],
                 routed_floor(op, ((e,s,rows),), boundary)[1]*(rows//2)/((rows+1)//2))
                for e,s,rows in work)
        sides = (vector, vector) if strips_service else None
        tail = routed_floor(op, work[-1:], boundary)[1] if w13 else 0
        # W13 emits packed MXFP4 code and one scale byte per 32 output values.
        out_per_row = (4096//strips)*(0.5+1/32) if w13 else 192*2
        result[node] = (replace(cost, miss_bytes=sum(a.nbytes for a in accesses),
                                compute_us=compute,
                                serial_us=cost.serial_us if work else 0,
                                write_bytes=out_per_row*live_rows, side_envelope_us=None,
                                aiv_net_us=sides, dependent_vector_us=tail, strip_services=strips_service), accesses)
    return result

def _source_rank_work(graph, costs, rank, boundary):
    if rank is None or not graph.source_expert_rows:
        return {}
    output = {}
    for node, oid in enumerate(graph.tile_op):
        if oid not in graph.source_expert_rows:
            continue
        op = graph.ops[oid]
        placements, bytes_per_expert = graph.source_expert_rows[oid]
        geometry = placements[rank]
        active = [expert for expert, rows in enumerate(geometry) if rows]
        count = op.tiling[0]
        local = graph.tile_local[node]
        parts = []
        for expert in active:
            start, end = bytes_per_expert*local//count, bytes_per_expert*(local+1)//count
            parts.append(MemoryAccess((op.layer,op.name,expert),start,end-start,"read"))
        _, n, k = op.gemm_mnk if op.gemm_mnk else (0,*op.input_shapes[1])
        flops = 2*sum(geometry)*n*k
        cost = costs[oid]
        # K-loop service is per occupied bank even when rank zero is empty.
        factor = len(active)/max(1,sum(x > 0 for x in placements[0]))
        compute = max(cost.compute_us*factor,flops/(count*cube_rate(op,boundary)))
        output[node] = (replace(cost,compute_us=compute,miss_bytes=sum(p.nbytes for p in parts),
                                write_bytes=sum(geometry)*n*2/count,
                                serial_us=cost.serial_us if active else 0),parts)
    return output


def _result(graph, schedule, timeline, fidelity, elapsed, ranks, bus_bytes=0, l2_hits=0):
    starts, ends, finish, parent = timeline
    first = min(t for i, t in enumerate(starts) if graph.tile_op[i] == 0 and schedule.owners[i])
    endpoint = max((i for i, op in enumerate(graph.tile_op)
                    if op == len(graph.ops)-1 and schedule.owners[i]), key=ends.__getitem__)
    duration = (ends[endpoint] - first) / 1000
    chain = []
    breakdown = defaultdict(float)
    at = endpoint
    while at >= 0:
        chain.append(at)
        op = graph.tile_op[at]
        if 0 <= op < len(graph.ops):
            breakdown[graph.ops[op].family] += ends[at] - starts[at]
        at = parent[at]
    arrivals = {tile: tuple(finish[predecessors[lane]] if lane in predecessors else 0.0
                            for lane in schedule.owners[tile])
                for tile, predecessors in schedule.lane_predecessors.items()}
    return SimResult(fidelity, elapsed*1000, (duration,)*ranks, starts, ends, finish,
                     tuple(reversed(chain)), arrivals, dict(sorted(breakdown.items())), bus_bytes, l2_hits)


def simulate(graph, plan, params, fidelity="L1", *, schedule=None, costs=None, stock_graph=None, delays=None, rank_groups=None, source_rank=None):
    delays = delays or {}
    if fidelity not in ("L0", "L1"):
        raise ValueError(f"unknown fidelity {fidelity}")
    schedule = schedule or compile_schedule(graph, plan)
    costs = costs or tile_costs(graph, params, stock_graph)
    p = params.physical
    dispatch = [p.dispatch_us if positions else 0 for positions in schedule.owners]
    notify = [p.notify_us if positions else 0 for positions in schedule.owners]
    started = perf_counter()
    wake_per_lane = params.provenance.get("wake_per_lane_us", 0.0)
    if fidelity == "L0":
        op_service = tuple(cost.service_us for cost in costs)
        service = [(worker_cost(costs,graph,u).service_us if costs[op].workers else op_service[op])
                   if schedule.owners[u] else 0 for u,op in enumerate(graph.tile_op)]
        for u, delay in delays.items():
            service[u] += delay
        timeline = _timeline(schedule, service, dispatch, notify, p.wake_us, wake_per_lane)
        read_bytes, write_bytes, hits, vector_releases = 0, 0, 0, {}
    else:
        route = _route_work(graph, costs, rank_groups, params.boundary)
        route = route or _source_rank_work(graph, costs, source_rank, params.boundary)
        timeline, read_bytes, write_bytes, hits, vector_releases = _event_timeline(
            graph, schedule, costs, dispatch, notify, p, delays, route,
            l2_capacity=params.boundary["l2_bytes"],
            poll_us=params.provenance.get("poll_us", 0.0),
            wake_per_lane=wake_per_lane)
    result = _result(graph, schedule, timeline, fidelity, perf_counter()-started, 1,
                     read_bytes+write_bytes, hits)
    result.read_bytes, result.write_bytes = read_bytes, write_bytes
    result.vector_release_us = vector_releases
    if vector_releases:
        result.mix_arrivals_us = {
            tile: tuple(vector_releases.get(parents[lane], {}).get(tile, result.finish_us[parents[lane]])
                        if lane in parents else 0.0 for lane in schedule.owners[tile])
            for tile, parents in schedule.lane_predecessors.items()
        }
    return result


def simulate_windows(graph, plan, params, windows, *, schedule=None, costs=None):
    """Solve all HBM domains and peer rendezvous on one causal timeline."""
    schedule = schedule or compile_schedule(graph, plan)
    costs = costs or tile_costs(graph, params)
    summary = []
    representatives = []
    started = perf_counter()
    for window in windows:
        results = []
        timelines, wait_summary = _coupled_timelines(graph, schedule, costs, params, window)
        for timeline, reads, writes, hits, _ in timelines:
            result = _result(graph, schedule, timeline, "L1", 0, 1, reads+writes, hits)
            result.read_bytes, result.write_bytes = reads, writes
            results.append(result)
        times = tuple(r.rank_ms[0] for r in results)
        # One native compute tile is one physical owner occurrence; joined
        # counter nodes and out-of-body runtime markers are excluded.
        physical_nodes = [i for i, lanes in enumerate(schedule.owners) if lanes]
        intervals = [(min(r.body_start_us[i] for i in physical_nodes),
                      max(r.body_end_us[i] for i in physical_nodes)) for r in results]
        compute_envelope = max(end-start for start,end in intervals)/1000
        rank = times.index(max(times))
        critical = results[rank]
        critical.activity = simulated(graph,critical)
        critical.representative = {"step":window["step"],"rank":rank,
                                   "statistic":"critical rank nearest median window, earlier input on tie"}
        representatives.append(critical)
        summary.append({"step": window["step"], "critical_rank":rank,
                        "critical_path_family_us":critical.by_family_us, **critical.activity, "scenario": window.get("scenario", "P1.5"), "rank_ms": times,
                        "U_pooled_ms": median(times), "U_critical_ms": max(times),
                        "compute_tiles_only_critical_ms": compute_envelope,
                        "compute_tile_body_intervals_us_by_rank": intervals, **wait_summary})
    characteristic_ms = median(row["U_critical_ms"] for row in summary)
    index = min(range(len(summary)),key=lambda i: (round(abs(summary[i]["U_critical_ms"]-characteristic_ms),12), i))
    representative = representatives[index]
    representative.windows = tuple(summary)
    representative.rank_ms = summary[index]["rank_ms"]
    representative.elapsed_ms = (perf_counter()-started)*1000
    return representative


def replay(graph, receipt, params, *, schedule=None):
    schedule = schedule or compile_schedule(graph, graph.given_plan)
    if len(receipt.events) != len(graph.given_plan.lanes):
        raise ValueError("profile lane count mismatch")
    service, dispatch, notify = [0.0]*schedule.count, [0.0]*schedule.count, [0.0]*schedule.count
    observed_starts, observed_ends = [], []
    occurrences = 0
    for queue, events in zip(graph.given_plan.lanes, receipt.events, strict=True):
        for u, (op, local, start, body, run, _, end) in zip(queue, events, strict=True):
            if (op, local) != (graph.tile_op[u], graph.tile_local[u]):
                raise ValueError("profile identity mismatch")
            service[u] = max(service[u], body/1000)
            dispatch[u] = max(dispatch[u], run/1000)
            notify[u] = max(notify[u], end/1000)
            occurrences += 1
            if op == 0:
                observed_starts.append(start)
            if op == len(graph.ops)-1:
                observed_ends.append(start+body)
    timeline = _timeline(schedule, service, dispatch, notify, params.physical.wake_us,
                         params.provenance.get("wake_per_lane_us", 0.0))
    result = _result(graph, schedule, timeline, "replay", 0, 1)
    measured = (max(observed_ends) - min(observed_starts))/1e6
    return {"rank": receipt.rank, "trace_sha256": receipt.trace_sha256,
            "occurrences": occurrences, "measured_full_ms": measured,
            "replayed_full_ms": result.rank_ms[0], "gap_pct": 100*(result.rank_ms[0]/measured-1)}
