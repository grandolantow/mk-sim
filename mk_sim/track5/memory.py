from collections import defaultdict
from bisect import bisect_left
from mk_sim.v6.ir import MemoryAccess


def canonicalize_regions(tiles, allocations):
    cuts = defaultdict(set)
    for t in tiles:
        for s in t.reads + t.writes:
            cuts[s.key].update((s.start, s.stop))
    cuts = {k: sorted(v) for k, v in cuts.items()}
    result = {}
    for t in tiles:
        row = []
        for direction, slices in (("read", t.reads), ("write", t.writes)):
            for s in slices:
                points = cuts[s.key]
                slot, gen = allocations.get(s.key, (s.storage_id, s.generation))
                for j in range(bisect_left(points, s.start), bisect_left(points, s.stop)):
                    row.append(MemoryAccess((slot,), points[j], points[j+1]-points[j],
                                            direction, generation=gen))
        if row:
            result[t.id] = tuple(row)
    return result


def prove_reuse(users, writers, ancestors):
    return all(ancestors[w] & (1 << u) for u in users for w in writers)


def allocate_workspace(candidate, deps):
    # Only semantic edges count. A change of queues cannot invalidate reuse.
    ancestors = []
    writers, users = defaultdict(list), defaultdict(list)
    for t, parents in zip(candidate.tiles, deps, strict=True):
        bits = 0
        for p in parents:
            bits |= ancestors[p] | (1 << p)
        ancestors.append(bits)
        for s in t.writes:
            writers[s.key].append(t.id)
        for s in t.reads:
            users[s.key].append(t.id)
    slots, assigned, peak = [], {}, 0
    for x in candidate.macro.tensors:
        if x.external or x.persistent or x.id in candidate.macro.outputs:
            continue
        key = (x.id, x.generation)
        size = (x.size+x.alignment-1)//x.alignment*x.alignment
        for i, (cap, align, last, generation) in enumerate(slots):
            if (candidate.reuse and cap >= size and align % x.alignment == 0
                    and prove_reuse(last, writers[key], ancestors)):
                break
        else:
            i, cap, align, generation = len(slots), size, x.alignment, -1
            slots.append(None)
            peak += size
        generation = max(generation+1, x.generation)
        slots[i] = cap, align, users[key] or writers[key], generation
        assigned[key] = i, generation
    if peak > candidate.workspace_limit:
        raise ValueError("workspace overflow")
    return assigned, peak
