"""Fixed-owner adjacent FIFO edits. Max-plus times are in microseconds."""
from collections import defaultdict, deque
from dataclasses import replace
from heapq import heappop, heappush
from time import perf_counter

from mk_sim.v6 import engine


class IncrementalL0:
    def __init__(self, graph, plan, params, costs):
        self.graph, self.base = graph, plan
        s = engine.compile_schedule(graph, plan)
        self.owners = s.owners
        self.queues = list(map(list, plan.lanes))
        self.pos = [{v:i for i,v in enumerate(q)} for q in self.queues]
        self.order = list(s.order)
        n = s.count
        self.index = [0]*n
        self.pred = [{} for _ in range(n)]
        self.succ = [dict.fromkeys(row,0) for row in s.plain_releases]
        for i,u in enumerate(self.order):
            self.index[u] = i
            self.succ[u].update(s.wake_releases[u])
            for v,w in self.succ[u].items():
                self.pred[v][u] = w
        waits = defaultdict(set)
        for j,v in graph.counter_wakes:
            waits[j].add(v)
        self.groups = defaultdict(dict)
        self.touch = defaultdict(set)
        for j,targets in waits.items():
            key = frozenset(self.pred[j])
            self.groups[key][j] = targets
            for v in key | targets:
                self.touch[v].add(key)
        p = params.physical
        self.wake, self.lane = p.wake_us, params.provenance.get("wake_per_lane_us",0.)
        self.service = [engine.worker_cost(costs,graph,i).service_us if lanes else 0.
                        for i,lanes in enumerate(s.owners)]
        self.dispatch = [p.dispatch_us if lanes else 0. for lanes in s.owners]
        self.notify = [p.notify_us if lanes else 0. for lanes in s.owners]
        self.start, self.end, self.finish, self.parent = engine._timeline(
            s,self.service,self.dispatch,self.notify,self.wake,self.lane)
        self.tail = [0.]*n
        for u in reversed(self.order):
            self._backward(u)
        self.first, self.last = [[i for i,op in enumerate(graph.tile_op) if op==oid and s.owners[i]]
                                 for oid in (0,len(graph.ops)-1)]
        self.sinks = {i for i,row in enumerate(self.succ) if not row}

    def plan(self):
        return replace(self.base, lanes=tuple(map(tuple,self.queues)),source_sha256=None)

    @property
    def latency_us(self):
        return max(map(self.end.__getitem__,self.last))-min(map(self.start.__getitem__,self.first))

    def latest_start(self,u):
        return max(map(self.finish.__getitem__,self.sinks))-self.tail[u]

    def slack(self,u):
        return self.latest_start(u)-self.start[u]

    def _forward(self,v):
        plain = visible = 0.
        parent = publisher = -1
        for u,w in self.pred[v].items():
            if w:
                t = self.finish[u]+self.wake+self.lane*w
                if t>visible:
                    visible,publisher = t,u
            elif self.finish[u]>plain:
                plain,parent = self.finish[u],u
        ready = plain+self.dispatch[v]
        self.parent[v] = publisher if visible>ready else parent
        self.start[v] = max(ready,visible)
        self.end[v] = self.start[v]+self.service[v]
        old = self.finish[v]
        self.finish[v] = self.end[v]+self.notify[v]
        return old!=self.finish[v]

    def _backward(self,u):
        old = self.tail[u]
        rest = max((self.tail[v]+(self.wake+self.lane*w if w else self.dispatch[v])
                    for v,w in self.succ[u].items()),default=0.)
        self.tail[u] = self.service[u]+self.notify[u]+rest
        return old!=self.tail[u]

    def _propagate(self,dirty,reverse=False):
        step,edges,sign = (self._backward,self.pred,-1) if reverse else (self._forward,self.succ,1)
        heap = []
        seen = set()
        def add(u):
            if u not in seen:
                seen.add(u)
                heappush(heap,(sign*self.index[u],u))
        for u in dirty:
            add(u)
        while heap:
            _,u = heappop(heap)
            if step(u):
                for v in edges[u]:
                    add(v)
        return len(seen)

    def _repair(self,a,b):
        # b -> a is the only backward insertion. The two other new
        # edges are shortcuts of paths in the previous ordering.
        lo,hi = self.index[a],self.index[b]
        block = self.order[lo:hi+1]
        degrees = {v:sum(self.index[u]>=lo for u in self.pred[v]) for v in block}
        queue = deque(v for v in block if not degrees[v])
        out = []
        while queue:
            u = queue.popleft()
            out.append(u)
            for v in self.succ[u]:
                if v in degrees:
                    degrees[v] -= 1
                    if not degrees[v]:
                        queue.append(v)
        if len(out)!=len(block):
            raise ValueError("FIFO cycle")
        self.order[lo:hi+1] = out
        for i,v in enumerate(out,lo):
            self.index[v] = i
        return len(out)

    def _weights(self,key):
        joins = self.groups[key]
        remaining, first = set(), {}
        for v in set().union(*joins.values()):
            lanes = self.owners[v]
            if key and lanes and all(all(self.pos[l].get(u,self.pos[l][v])<self.pos[l][v]
                                          for u in key) for l in lanes):
                continue
            remaining.add(v)
            for l in lanes:
                first[l] = min(first.get(l,10**9),self.pos[l][v])
        for j,targets in joins.items():
            for v in targets:
                lanes = self.owners[v]
                keep = v in remaining and (not lanes or any(first[l]==self.pos[l][v] for l in lanes))
                yield j,v,min(96,len(first)) if keep else 0

    def _fixed(self,u,v):
        # Direct edges subsumed by a before-counter were pruned by v6.
        children = self.graph.successors[u]
        return v in children and not any((j,v) in self.graph.counter_wakes for j in children)

    def swap(self,lane,i):
        q = self.queues[lane]
        if not 0<=i<len(q)-1:
            raise IndexError(i)
        a,b = q[i:i+2]
        previous = q[i-1] if i else None
        following = q[i+2] if i+2<len(q) else None
        removed,added = [],[]
        for u,v in ((previous,a),(a,b),(b,following)):
            if u is None or v is None or self._fixed(u,v):
                continue
            if any(l!=lane and self.pos[l].get(v,-1)==self.pos[l][u]+1 for l in self.owners[u]):
                continue
            removed.append((u,v))
            del self.succ[u][v],self.pred[v][u]
        for u,v in ((previous,b),(b,a),(a,following)):
            if u is not None and v is not None and v not in self.succ[u]:
                self.succ[u][v] = self.pred[v][u] = 0
                added.append((u,v))
        try:
            block = self._repair(a,b)
        except ValueError:
            for u,v in added:
                del self.succ[u][v],self.pred[v][u]
            for u,v in removed:
                self.succ[u][v] = self.pred[v][u] = 0
            raise
        q[i],q[i+1] = b,a
        self.pos[lane][a],self.pos[lane][b] = i+1,i
        changed = removed+added
        for key in self.touch[a] | self.touch[b]:
            for u,v,w in self._weights(key):
                if self.succ[u][v]!=w:
                    self.succ[u][v] = self.pred[v][u] = w
                    changed.append((u,v))
        sources = {u for u,v in changed}
        for u in sources:
            if self.succ[u]:
                self.sinks.discard(u)
            else:
                self.sinks.add(u)
        return dict(latency_us=self._apply(changed,sources),topology_nodes=block,
                    forward_nodes=self.forward_count,backward_nodes=self.backward_count)

    def _apply(self,changed,sources):
        self.forward_count = self._propagate({v for u,v in changed})
        self.backward_count = self._propagate(sources,True)
        return self.latency_us


def differential(graph,plan,params,costs,labels,limit=3):
    start = perf_counter()
    state = IncrementalL0(graph,plan,params,costs)
    setup_s = perf_counter()-start
    records = {}
    for name,accept in labels.items():
        rows = []
        for lane,q in enumerate(state.queues):
            for i in range(len(q)-1):
                a,b = q[i:i+2]
                if not accept(graph.ops[graph.tile_op[a]],graph.ops[graph.tile_op[b]]):
                    continue
                start = perf_counter()
                try:
                    result = state.swap(lane,i)
                except ValueError:
                    continue
                inc = perf_counter()-start
                current = state.plan()
                start = perf_counter()
                ref = engine.simulate(graph,current,params,"L0",costs=costs)
                elapsed = perf_counter()-start
                error = max(abs(ref.rank_ms[0]*1000-result["latency_us"]),
                            max(abs(x-y) for x,y in zip(ref.finish_us,state.finish,strict=True)))
                if error>=1e-6:
                    raise AssertionError((name,lane,i,error))
                rows.append(dict(lane=lane,pos=i,tiles=[a,b],ops=[graph.ops[graph.tile_op[v]].name for v in (a,b)],
                                 full_s=elapsed,inc_s=inc,max_abs_us=error,**result))
                break
            if len(rows)>=limit:
                break
        if not rows:
            raise ValueError("no legal swaps for "+name)
        full = sum(r["full_s"] for r in rows)
        inc = sum(r["inc_s"] for r in rows)
        records[name] = dict(moves=rows,full_s=full,inc_s=inc,speedup=full/inc,
                             max_abs_us=max(r["max_abs_us"] for r in rows))
    return dict(setup_s=setup_s,nodes=len(graph.tile_op),cases=records)


def benchmark():
    from mk_sim.track4 import problem
    from mk_sim.v6.frontends import k14_isolated_chain
    ctx = problem.load()
    k = k14_isolated_chain()
    # Isolated K14 has just one combine per lane. Place two independent
    # combines per AIV to expose legal, same-role adjacent exchanges.
    lanes = list(k.given_plan.lanes)
    for i in range(16):
        lanes[32+i] += lanes[48+i][1:]
        lanes[48+i] = lanes[48+i][:1]
    plan = replace(k.given_plan,lanes=tuple(lanes))
    small = differential(k,plan,ctx.params,engine.tile_costs(k,ctx.params),
                         {"K14":lambda a,b:a==b})
    native = differential(ctx.graph,ctx.graph.given_plan,ctx.params,ctx.costs,{
        "KDA":lambda a,b:"kda" in a.name and "kda" in b.name,
        "C8":lambda a,b:any(s in a.name for s in ("c8_","indexer","sfa_","_li_")) and a.layer==b.layer,
        "P9-B":lambda a,b:a!=b})
    native["native_nodes"] = len(ctx.bundle.native["nodes"])
    return dict(isolated=small,native=native)

