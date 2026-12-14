"""Precedence slack for a fixed event realization, with overlapping wake and dispatch."""
from collections import Counter
from dataclasses import dataclass
from mk_sim.v6 import engine


@dataclass
class Critical:
    earliest: list
    latest: list
    slack: list
    path: tuple
    edge_counts: dict


def classify(graph, schedule, u, v, fifo):
    if (u,v) in graph.counter_wakes:
        return "counter"
    if any(0 <= graph.tile_op[t] < len(graph.ops) and graph.ops[graph.tile_op[t]].communication
           for t in (u,v)):
        return "communication"
    if (u,v) in fifo:
        return "MIX_FIFO" if max(len(schedule.owners[u]),len(schedule.owners[v])) == 3 else "FIFO"
    return "DAG"


def analyze(graph, plan, params, costs, fidelity="L1", *, schedule=None, result=None):
    schedule = schedule or engine.compile_schedule(graph, plan)
    result = result or engine.simulate(graph, plan, params, fidelity, costs=costs, schedule=schedule)
    p = params.physical
    slope = params.provenance.get("wake_per_lane_us", 0)
    start = result.body_start_us
    latest = [float("inf")]*schedule.count
    endpoint = len(graph.ops)-1
    end = max(result.body_end_us[u] for u,i in enumerate(graph.tile_op) if i==endpoint)
    fifo = {(u,v) for row in plan.lanes for u,v in zip(row,row[1:])}
    kinds = Counter()
    edges = schedule.successors
    for u in reversed(schedule.order):
        if graph.tile_op[u] == endpoint:
            latest[u] = end-(result.body_end_us[u]-start[u])
        for j in range(edges.offsets[u], edges.offsets[u+1]):
            v,w = edges.edges[j], schedule.edge_wake[j]
            kinds[classify(graph,schedule,u,v,fifo)] += 1
            release = (result.vector_release_us or {}).get(u,{}).get(v,result.finish_us[u])
            # A visible counter and local dispatch race. Their delays never add.
            delay = p.wake_us+slope*w if w else (p.dispatch_us if schedule.owners[v] else 0.)
            latest[u] = min(latest[u], latest[v]-(release-start[u])-delay)
    slack = [max(0., late-early) for late,early in zip(latest,start)]
    return Critical(start,latest,slack,result.critical_path,dict(kinds))


def headroom(graph, plan, params, costs, schedule, results):
    out = {}
    for level,result in results.items():
        crit = analyze(graph,plan,params,costs,level,schedule=schedule,result=result)
        service = Counter()
        for u in crit.path:
            if schedule.owners[u]:
                service[graph.ops[graph.tile_op[u]].family] += result.body_end_us[u]-result.body_start_us[u]
        out[level] = dict(path_body_us=dict(service), edge_counts=crit.edge_counts,
                          path_nonbody_us=result.rank_ms[0]*1000-sum(service.values()),
                          critical_tiles=sum(s<=1e-8 and bool(o) for s,o in zip(crit.slack,schedule.owners)),
                          scope="fixed realization precedence slack, not additive savings")
    return out
