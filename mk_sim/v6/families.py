"""Report physical body interval unions in microseconds, excluding runtime markers."""
from collections import defaultdict


def union(intervals):
    end = total = 0
    for start, stop in sorted(intervals):
        total += max(0, stop - max(end, start))
        end = max(end, stop)
    return total


def activity(ops, events):
    sites, families = defaultdict(list), defaultdict(list)
    for oid, start, end in events:
        sites[oid].append((start,end))
        families[ops[oid].family].append((start,end))
    u = defaultdict(float)
    for oid, spans in sites.items():
        u[ops[oid].family] += union(spans)
    v = {key: union(spans) for key, spans in families.items()}
    all_spans = [s for spans in families.values() for s in spans]
    busy = union(all_spans)
    span = max(e for _,e in all_spans) - min(s for s,_ in all_spans)
    return {"U_f_us": dict(sorted(u.items())), "V_f_us": dict(sorted(v.items())),
            "body_union_us": busy, "overlap_us": sum(u.values())-busy,
            "no_body_us": span-busy, "body_span_us":span}


def simulated(graph, result):
    return activity(graph.ops, ((oid,result.body_start_us[u],result.body_end_us[u])
                                for u,oid in enumerate(graph.tile_op)
                                if 0 <= oid < len(graph.ops)))
