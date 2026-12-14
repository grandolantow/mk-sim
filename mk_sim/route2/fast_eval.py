"""Conservative rank-local chunks. Bus arithmetic mirrors the frozen v6 reference."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from heapq import heapify, heappop, heappush
from math import hypot
from statistics import median
from time import perf_counter


from mk_sim.v6 import engine
from mk_sim.v6.engine import (
    WorkingSet, bus_rates, worker_cost, polled_ready, MemoryAccess, sparse_pipeline,
    _PeerEvents, _route_work, _source_rank_work, with_workers, compile_schedule,
    tile_costs, L2_BYTES, _result, simulated,
)
from mk_sim.track4 import robustness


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

    horizon = float("inf")
    barriers, returns = peer.barriers, peer.returns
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
        # With no outstanding arrival the first possible external effect
        # is our own next rendezvous. Otherwise respect the earliest
        # competing timestamp (the coordinator resolves rank ties).
        sync = False
        if evt < rt and evt < wt:
            phase, u = events[0][1], events[0][2]
            sync = ((phase == 0 and u in barriers) or
                    (phase == 3 and u in returns and returns[u][0] != peer.rank))
        if sync or peer.released or (peer.waiting and time >= horizon):
            run, horizon = yield time, events
            if not run:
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
            time, events = next(runners[rank]) if first else runners[rank].send(
                (run, queue[0][0] if queue else float("inf")))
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


def simulate_windows(graph, plan, params, windows, *, schedule=None, costs=None, latency_only=False):
    """Solve all HBM domains and peer rendezvous on one causal timeline."""
    schedule = schedule or compile_schedule(graph, plan)
    costs = costs or tile_costs(graph, params)
    summary = []
    representatives = []
    started = perf_counter()
    for window in windows:
        results = []
        timelines, wait_summary = _coupled_timelines(graph, schedule, costs, params, window)
        if latency_only:
            times = tuple(latency(graph, schedule, row[0]) for row in timelines)
            summary.append(dict(step=window["step"], rank_ms=times, U_pooled_ms=median(times),
                                U_critical_ms=max(times), **wait_summary))
            continue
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
    if latency_only:
        return summary
    characteristic_ms = median(row["U_critical_ms"] for row in summary)
    index = min(range(len(summary)),key=lambda i: (round(abs(summary[i]["U_critical_ms"]-characteristic_ms),12), i))
    representative = representatives[index]
    representative.windows = tuple(summary)
    representative.rank_ms = summary[index]["rank_ms"]
    representative.elapsed_ms = (perf_counter()-started)*1000
    return representative



def latency(graph, schedule, timeline):
    starts, ends = timeline[:2]
    return (
        max(ends[i] for i, op in enumerate(graph.tile_op) if op == len(graph.ops)-1 and schedule.owners[i])
        - min(starts[i] for i, op in enumerate(graph.tile_op) if op == 0 and schedule.owners[i])) / 1000


class Prepared:
    """One immutable plan binding, reusable across cost perturbations."""
    def __init__(self, ctx, plan):
        self.graph, self.params, self.costs = ctx.graph, ctx.params, ctx.costs
        self.plan = plan
        self.digest = sha256(ctx.render(plan)).hexdigest()
        self.schedule = compile_schedule(ctx.graph, plan)
        p = ctx.params.physical
        self.dispatch = [p.dispatch_us if lanes else 0 for lanes in self.schedule.owners]
        self.notify = [p.notify_us if lanes else 0 for lanes in self.schedule.owners]
        self.first, self.last = [
            tuple(i for i, op in enumerate(ctx.graph.tile_op) if op == target and self.schedule.owners[i])
            for target in (0, len(ctx.graph.ops)-1)]

    def single(self, costs=None):
        p = self.params
        (starts, ends, *_), *_ = engine._event_timeline(
            self.graph, self.schedule, costs or self.costs, self.dispatch, self.notify,
            p.physical, {}, {}, l2_capacity=p.boundary["l2_bytes"],
            poll_us=p.provenance.get("poll_us", 0), wake_per_lane=p.provenance.get("wake_per_lane_us", 0))
        return (max(map(ends.__getitem__, self.last))-min(map(starts.__getitem__, self.first)))/1000

    def coupled(self, windows, costs=None, latency_only=True):
        return simulate_windows(self.graph, self.plan, self.params, windows,
                                schedule=self.schedule, costs=costs or self.costs, latency_only=latency_only)


def candidate(ctx, path):
    _, offsets, tiles = path.read_text().splitlines()
    a, b = list(map(int, offsets.split())), tuple(map(int, tiles.split()))
    plan = replace(ctx.graph.given_plan, source_sha256=None,
                   lanes=tuple(b[i:j] for i,j in zip(a,a[1:])))
    if ctx.render(plan) != path.read_bytes():
        raise ValueError("candidate roundtrip")
    return plan


def quotient(ctx, plan):
    """Problem uses shared native DAG, bound ops and normalized transport bindings."""
    from mk_sim.v6.frontends import planner
    from mk_sim.track4.certification import invariants
    p, ref = planner(), ctx.planner_problem
    invariants(ctx.graph, plan, ref.comm)
    checks, _ = p.direct_stage_checks(ref.ops, ref.by_op, ref.nodes, ref.lanes, fused=True)
    audit = ref.validate(plan.lanes)
    if (len(audit) != 6 or set(audit.values()) != {"PASS"} or not checks
            or p.physical_order(plan.lanes, ref.before, checks)):
        raise ValueError("rank zero proof failed")
    p.wave7_lane_priority(ref, plan.lanes)
    hashes = []
    for r in range(8):
        stock = ctx.bundle.stock_captures[r]
        if stock["ops"][0] != ctx.bundle.stock_captures[0]["ops"][0] or ref.graph is not ctx.bundle.native:
            raise ValueError("asymmetric graph")
        for capture in (stock, ctx.bundle.captures[r]):
            if capture["rank"] != r or len(capture["bindings"]) != 75:
                raise ValueError("rank binding mismatch")
            checks_r, slot, bindings = p.transport_contract(ref.ops, ref.by_op, ref.nodes, ref.lanes, capture)
            if (checks_r, slot, bindings) != (ref.checks[:len(checks_r)], ref.first_slot, ref.bindings):
                raise ValueError("asymmetric transport")
        hashes.append(sha256(ctx.render(plan)).hexdigest())
    return dict(full_validations=1, identity_checks=7, hashes=hashes, audit=audit)


def _init_pool(pair):
    global _pair
    _pair = pair


def _stress(case):
    tier, factors = case
    costs = robustness.perturb(_pair[0], factors)
    b, t = (state.single(costs) for state in _pair)
    return dict(tier=tier, factors=factors, baseline_ms=b, candidate_ms=t, delta_us=(t-b)*1000)


def parallel_stress(pair, cases, workers=3):
    """Independent Python processes via anonymous pipes (Windows restricted token)."""
    import pickle
    import subprocess
    import sys
    from pathlib import Path

    cases = list(cases)
    data = pickle.dumps(pair, protocol=5)
    command = [sys.executable, "-B", "-m", "mk_sim.route2.fast_eval"]

    def batch(i):
        payload = data + pickle.dumps(list(enumerate(cases))[i::workers])
        return pickle.loads(subprocess.check_output(command, input=payload,
                                                    cwd=Path(__file__).resolve().parents[2]))

    with ThreadPoolExecutor(workers) as pool:
        rows = [row for chunk in pool.map(batch, range(workers)) for row in chunk]
    return [row for _,row in sorted(rows)]


if __name__ == "__main__":
    import pickle
    import sys
    _init_pool(pickle.load(sys.stdin.buffer))
    pickle.dump([(i,_stress(case)) for i,case in pickle.load(sys.stdin.buffer)], sys.stdout.buffer)
