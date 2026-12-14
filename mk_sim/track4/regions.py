"""Dense induced subgraphs between operation cuts. Preserve native tile identity."""
from dataclasses import dataclass, replace
from mk_sim.v6 import engine
from mk_sim.v6.ir import CSR, GraphIR


@dataclass
class Region:
    graph: GraphIR
    costs: tuple
    global_nodes: tuple
    positions: tuple

    def project(self, plan, local):
        lanes = list(plan.lanes)
        for lane, (indices, row) in enumerate(zip(self.positions, local.lanes, strict=True)):
            if not indices:
                if row:
                    raise ValueError("unexpected owner")
                continue
            old = list(lanes[lane])
            new = [self.global_nodes[u] for u in row]
            if sorted(new) != sorted(old[i] for i in indices):
                raise ValueError("regional projection changes ownership")
            for i,u in zip(indices, new, strict=True):
                old[i] = u
            lanes[lane] = tuple(old)
        return replace(plan, lanes=tuple(lanes), source_sha256=None)

    def score(self, plan, params):
        return engine.simulate(self.graph, plan, params, costs=self.costs).rank_ms[0]*1000


def extract(g, plan, costs, first, last):
    if not 0 <= first <= last < len(g.ops):
        raise ValueError("invalid regional cuts")
    physical = [u for u,i in enumerate(g.tile_op) if first <= i <= last]
    stack = physical.copy()
    seen = set(physical)
    while stack:
        for v in g.successors[stack.pop()]:
            if g.tile_op[v] in (-1,65535) and v not in seen:
                seen.add(v)
                stack.append(v)
    nodes = tuple(sorted(seen))
    index = {u:i for i,u in enumerate(nodes)}
    positions = tuple(tuple(i for i,u in enumerate(row) if u in index) for row in plan.lanes)
    lanes = tuple(tuple(index[row[i]] for i in selected)
                  for row,selected in zip(plan.lanes, positions))
    local = replace(plan, lanes=lanes, source_sha256=None)
    rows = [[index[v] for v in g.successors[u] if v in index] for u in nodes]
    wakes = frozenset((index[u],index[v]) for u,v in g.counter_wakes if u in index and v in index)
    memory = {index[u]:a for u,a in (g.memory_accesses or {}).items() if u in index}
    graph = GraphIR(g.impl, g.fingerprint, g.ops[first:last+1],
                    tuple(g.tile_op[u]-first if first <= g.tile_op[u] <= last else -1 for u in nodes),
                    tuple(g.tile_local[u] for u in nodes), CSR.from_rows(rows), wakes, local, local,
                    memory_accesses=memory, peer_barriers=(), b8_return_tiles={})
    return Region(graph, costs[first:last+1], nodes, positions)
