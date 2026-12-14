"""Immutable physical queue transformations. Legality is checked separately."""
from dataclasses import dataclass, replace


def change(plan, rows):
    lanes = list(plan.lanes)
    for lane, row in rows.items():
        if sorted(row) != sorted(lanes[lane]):
            raise ValueError("owner or multiplicity change")
        lanes[lane] = tuple(row)
    return replace(plan, lanes=tuple(lanes), source_sha256=None)


@dataclass(frozen=True)
class BlockInsert:
    lane: int
    start: int
    target: int
    size: int = 1

    def apply(self, plan):
        row = list(plan.lanes[self.lane])
        if self.size <= 0 or not 0 <= min(self.start,self.target) <= max(self.start,self.target) <= len(row)-self.size:
            raise ValueError("invalid insertion")
        block = row[self.start:self.start+self.size]
        del row[self.start:self.start+self.size]
        row[self.target:self.target] = block
        return change(plan, {self.lane:row})


class PullForward(BlockInsert):
    def apply(self, plan):
        if self.target >= self.start:
            raise ValueError("expected earlier position")
        return super().apply(plan)


class PushBack(BlockInsert):
    def apply(self, plan):
        if self.target <= self.start:
            raise ValueError("expected later position")
        return super().apply(plan)


@dataclass(frozen=True)
class AdjacentExchange:
    lane: int
    pos: int

    def apply(self, plan):
        return BlockInsert(self.lane, self.pos, self.pos+1).apply(plan)


@dataclass(frozen=True)
class SharedOwnerExchange:
    a: int
    b: int

    def apply(self, plan):
        rows = {}
        for lane,q in enumerate(plan.lanes):
            if self.a in q and self.b in q:
                i,j = q.index(self.a), q.index(self.b)
                if j != i+1:
                    raise ValueError("nonadjacent shared occurrence")
                rows[lane] = q[:i]+(self.b,self.a)+q[j+1:]
        if not rows:
            raise ValueError("no common lane")
        return change(plan, rows)


@dataclass(frozen=True)
class PatternLift:
    signature: tuple

    @staticmethod
    def key(graph, owners, u, v):
        def feature(t):
            op = graph.ops[graph.tile_op[t]]
            return (op.name,op.tiling,op.shape,tuple(l < graph.given_plan.cube for l in owners[t]),
                    tuple(sorted(graph.tile_op[x]-graph.tile_op[t] if 0 <= graph.tile_op[x] < len(graph.ops)
                                 else len(graph.ops) for x in graph.successors[t])))
        return feature(u), feature(v), v in graph.successors[u]

    def apply(self, plan, graph):
        owners = plan.owners(len(graph.tile_op))
        for l,row in enumerate(plan.lanes):
            for i,(u,v) in enumerate(zip(row,row[1:])):
                if self.key(graph,owners,u,v)==self.signature and plan.lanes[l][i:i+2]==(u,v):
                    plan = AdjacentExchange(l,i).apply(plan)
        return plan


@dataclass(frozen=True)
class PriorityReschedule:
    priority: tuple

    def apply(self, plan):
        index = {u:i for i,u in enumerate(self.priority)}
        return change(plan, {l:sorted(q,key=lambda u:index.get(u,len(index))) for l,q in enumerate(plan.lanes)})
