"""Validate a topologically ordered expansion before allowing any timing query."""
from collections import defaultdict
from bisect import bisect_right
from mk_sim.v6.ir import SchedulePlan
from .catalog import check_contract
from .ir import Counter, PhysicalGraph
from .memory import allocate_workspace, canonicalize_regions


def derive_dependencies(candidate):
    graph = candidate.macro
    tensors = {x.id: x for x in graph.tensors}
    if len(tensors) != len(graph.tensors) or not graph.ops:
        raise ValueError("missing graph or duplicate tensor")
    available = {x.id for x in graph.tensors if x.external}
    for x in graph.tensors:
        if (not x.shape or any(type(d)!=int or d<=0 for d in x.shape)
                or x.dtype not in ("fp32","bf16","u8","mx8") or x.layout not in ("ND","NZ","PanelNZ")
                or x.alignment <= 0 or x.alignment & (x.alignment-1) or x.generation < 0):
            raise ValueError("invalid tensor")
    writers, operations, effects, versions = defaultdict(list), {}, {}, {}
    ends = {}
    deps = []
    for i, (op, choice) in enumerate(zip(graph.ops, candidate.choices, strict=True)):
        check_contract(choice)
        if (op.id in operations or not op.numerical_contract or not set(op.inputs) <= available
                or len(set(op.outputs))!=len(op.outputs) or len(deps)+choice.tile_count>len(candidate.tiles)
                or set(op.outputs) & available or not set(op.outputs) <= tensors.keys()
                or not set(op.after) <= operations.keys()):
            raise ValueError("semantic coverage, version or order")
        parents = {u for a in op.after for u in operations[a]}
        ids = tuple(range(len(deps), len(deps)+choice.tile_count))
        effect_keys = set()
        for e in op.effects:
            if (not e.ordering_domain or e.mode not in ("READ","WRITE","INPLACE","STATE_UPDATE",
                    "CACHE_SCATTER","INDEXED_WRITEBACK","COLLECTIVE")
                    or e.generation_in != versions.get(e.storage_id, 0)
                    or e.generation_out != e.generation_in + int(e.mode != "READ")):
                raise ValueError("effect transition")
            for key in (("storage",e.storage_id), ("domain",e.ordering_domain)):
                parents.update(effects.get(key, ()))
                effect_keys.add(key)
            versions[e.storage_id] = e.generation_out
        for key in effect_keys:
            effects[key] = ids
        seen = set()
        for j,u in enumerate(ids):
            t = candidate.tiles[u]
            if (t.id,t.op_id,t.local_id,t.role) != (u,i,j,choice.role):
                raise ValueError("tile coverage")
            required = parents.copy()
            for s in t.reads+t.writes:
                if s.storage_id not in tensors:
                    raise ValueError("unknown storage")
                x = tensors[s.storage_id]
                if s.generation != x.generation or not 0 <= s.start < s.stop <= x.size:
                    raise ValueError("range or generation")
            for s in t.reads:
                if s.storage_id not in op.inputs:
                    raise ValueError("undeclared read")
                seen.add(s.storage_id)
                if not tensors[s.storage_id].external:
                    covered = 0
                    intervals = writers[s.key]
                    first = bisect_right(ends[s.key],s.start)
                    for index in range(first,len(intervals)):
                        w,p = intervals[index]
                        if w.start>=s.stop:
                            break
                        overlap = min(w.stop,s.stop)-max(w.start,s.start)
                        if overlap > 0:
                            required.add(p)
                            covered += overlap
                    if covered != s.stop-s.start:
                        raise ValueError("uncovered read")
            for s in t.writes:
                if s.storage_id not in op.outputs:
                    raise ValueError("undeclared write")
                writers[s.key].append((s,u))
            deps.append(tuple(sorted(required)))
        if seen != set(op.inputs):
            raise ValueError("missing read")
        for name in op.outputs:
            x = tensors[name]
            end = 0
            key = name,x.generation
            writers[key].sort()
            ends[key] = []
            for w,_ in writers[key]:
                if w.start != end:
                    raise ValueError("write overlap or gap")
                end = w.stop
                ends[key].append(end)
            if end != x.size:
                raise ValueError("incomplete output")
        operations[op.id] = ids
        available.update(op.outputs)
    if len(deps) != len(candidate.tiles) or available != tensors.keys() or not set(graph.outputs) <= available:
        raise ValueError("incomplete expansion")
    return tuple(deps)


def compile_counters(deps, tiles, policy):
    if policy not in ("EXACT_SET","FACTORED","COARSE_UNION"):
        raise ValueError("counter policy")
    groups = defaultdict(list)
    for u,parents in enumerate(deps):
        if not parents:
            continue
        if policy == "EXACT_SET":
            groups[parents].append(u)
        elif policy == "FACTORED":
            for p in parents:
                groups[(p,)].append(u)
        elif policy == "COARSE_UNION":
            groups[tiles[u].op_id].append(u)
    result = []
    for key,users in groups.items():
        if isinstance(key, int):
            key = tuple(sorted({p for u in users for p in deps[u]}))
        result.append(Counter(len(tiles)+len(result), key, tuple(users)))
    return tuple(result)


def decode_schedule(c):
    plan = SchedulePlan("", c.lane_queues, 32, "track5")
    owners = plan.owners(len(c.tiles))
    groups = defaultdict(set)
    for t,lanes in zip(c.tiles, owners, strict=True):
        if (len(lanes) != (3 if t.role == "MIX" else 1)
                or (lanes[0] >= 32) != (t.role == "AIV")):
            raise ValueError("worker role or multiplicity")
        groups[t.op_id].add(lanes[0])
    if any(len(groups[i]) != k.active_workers for i,k in enumerate(c.choices)):
        raise ValueError("worker geometry")
    return plan


def validate(c):
    deps = derive_dependencies(c)
    counters = compile_counters(deps, c.tiles, c.counter_policy)
    allocations, peak = allocate_workspace(c, deps)
    decode_schedule(c)
    return PhysicalGraph(c, counters, deps, canonicalize_regions(c.tiles, allocations), allocations, peak)
