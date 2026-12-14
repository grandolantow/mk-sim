"""Wave 3.2 L0 max-plus replay with B8 peer completion and physical counter wakes."""
import csv
import json
import re
from statistics import mean, median
from dataclasses import replace

from mk_sim.v6 import engine
from mk_sim.v6.ir import CSR, SchedulePlan
from . import PROFILE
from .capture import require


def measured():
    rows = {}
    for path in (PROFILE/"profile").glob("node*/dp*/ASCEND_PROFILER_OUTPUT/kernel_details.csv"):
        r = int(re.match(r"dp(\d+)_",path.parents[1].name)[1])
        require(path.parents[2].name==f"node{r//8}" and r not in rows,"profile rank")
        with path.open(encoding="utf-8-sig") as f:
            events = [(float(x[8]),float(x[9]),x[4]) for x in csv.reader(f) if x[8].strip().replace(".","").isdigit()]
        main = sorted((t,d) for t,d,k in events if k=="pk_static_main_0" and d>10000)
        require(len(main)==31, "profile window changed")
        periods, busy, body = [], [], []
        for (t,d),(end,_) in zip(main[2:28],main[3:29]):
            periods.append(end-t)
            body.append(d)
            last = t+d
            used = 0
            for start, duration, _ in sorted(x for x in events if x[0]<end and x[0]+x[1]>last):
                stop = min(start+duration,end)
                used += max(0,stop-max(last,start))
                last = max(last,stop)
            busy.append(used)
        rows[r] = dict(rank=r, body_us=mean(body), p50_us=median(body), period_us=mean(periods),
                       busy_us=mean(busy), idle_us=mean(periods)-mean(body)-mean(busy),
                       first13_us=mean(body[:13]), last13_us=mean(body[13:]))
    require(set(rows)==set(range(16)), "profile incomplete")
    clean = json.loads((PROFILE/"summary.json").read_bytes())["clock_summary"]["rep2"]["all_ranks"]
    return dict(clean=clean["itl_enter_steady_2_plus_ms"], ranks=[rows[r] for r in range(16)],
                **{k:mean(row[k] for row in rows.values()) for k in ("body_us","period_us","busy_us","idle_us")})


def remote(rank, peer):
    return rank//8 != peer//8


def router(physical, shards, reduce_anchor):
    # Transfer the EP8 reduction anchor plus extra FP32 partial traffic.
    if not shards:
        return physical.prolog_us + 12*physical.bf16_k512_us, reduce_anchor
    require(shards in (16,32), "shards")
    return (physical.prolog_us + (6144/shards/384)*physical.bf16_k512_us,
            reduce_anchor + (128*shards-64*16)*4/physical.single_bytes_per_us)


class Model:
    def __init__(self, ref, q, mapping, indices):
        self.q = q
        self.params = ref.params.physical
        self.wake = ref.params.provenance["wake_per_lane_us"]
        self.ep8 = ref.run(ref.graph.given_plan,"L0").rank_ms[0]*1000
        self.scale = 25102/self.ep8
        self.base = [ref.costs[i].service_us for i in indices]
        self.workers = {i:[w.service_us for w in ref.costs[j].workers] for i,j in enumerate(indices) if ref.costs[j].workers}
        self.names = [op["op"] for op in q.ops]
        self.shards = next((len(q.by_op[i]) for i,x in enumerate(self.names) if "router_splitk" in x),0)
        self.fast = len(q.by_op[self.names.index("glm53_b8_combine_fast")])
        self.reduce = self.base[next(i for i,x in enumerate(self.names) if "router_reduce" in x or x=="moe_gating_topk")]
        self.qb = {i for i,x in enumerate(mapping) if "k11_" in x["op"] and x["outputs"][0][0]==[8,16384]}
        self.ids = [n["op_id"] for n in q.nodes]
        self.local = [n["tile_id"] for n in q.nodes]
        self.b8 = {}
        self.pairs = []
        self.barriers = set()
        edges = [set(x) for x in q.edges]
        for i,name in enumerate(self.names):
            tiles = sorted(q.by_op[i], key=self.local.__getitem__)
            require([self.local[t] for t in tiles]==list(range(len(tiles))), "noncontiguous worker ids")
            if name.startswith("glm53_b8_") and not name.endswith("_routes"):
                stage = name.removeprefix("glm53_b8_")
                width = max(1,len(tiles)//16)
                for j,u in enumerate(tiles):
                    if stage=="receive_fused" and j==16:
                        continue
                    self.b8[u] = stage,j//width
                if stage.startswith("combine"):
                    self.pairs.append(tiles)
            if name in ("glm53_b8_send","k17_all_gather","k17_bf16_nz"):
                join = len(edges)
                self.barriers.add(join)
                for u in tiles:
                    edges[u].add(join)
                edges.append(set(q.by_op[i+1]))
        n = len(edges)
        self.stock = SchedulePlan("ep16",tuple(map(tuple,q.stock)),32,"stock")
        self.graph = replace(ref.graph, fingerprint="ep16", given_plan=self.stock, stock_plan=self.stock,
                             impl=replace(ref.graph.impl,ep=16,ranks=16,workload="W8-E112"),
                             ops=tuple(replace(ref.graph.ops[j],name=self.names[i],
                                               tiling=(len(q.by_op[i]),ref.graph.ops[j].tiling[1]),
                                               layer=mapping[i]["layer"],kernel=mapping[i]["kernel"],
                                               input_count=len(mapping[i]["inputs"]),
                                               dtype=tuple(a[1] for a in mapping[i]["inputs"]+mapping[i]["outputs"]),
                                               shape=tuple(tuple(a[0]) for a in mapping[i]["inputs"]+mapping[i]["outputs"]))
                                       for i,j in enumerate(indices)),
                             tile_op=tuple(self.ids+[65535]*(n-len(self.ids))),
                             tile_local=tuple(self.local+[0]*(n-len(self.ids))),
                             successors=CSR.from_rows(edges),
                             counter_wakes=frozenset((len(q.nodes)+j,u) for u,js in enumerate(q.before[1]) for j in js),
                             memory_accesses={}, b8_return_tiles={}, peer_barriers=tuple(self.barriers),
                             source_expert_rows={},after_counters=None)
        self.dispatch = [self.params.dispatch_us if x else 0 for x in q.lanes]+[0]*(n-len(q.nodes))
        self.notify = [self.params.notify_us if x else 0 for x in q.lanes]+[0]*(n-len(q.nodes))
        self.extra = 0
        self.bias = [0.]*16

    def compile(self,lanes):
        return engine.compile_schedule(self.graph,replace(self.stock,lanes=tuple(map(tuple,lanes))))

    def service(self, node=0, *, shards=None, fast=None, net=1, split=.4, early=0,
                fusion=2, qb=4.5, factor=1, gate=1, combine_fraction=.5):
        fast = fast or self.fast
        shards = self.shards if shards is None else shards
        mm,red = router(self.params,shards,self.reduce)
        costs = [0.0]*len(self.dispatch)
        for i, name in enumerate(self.names):
            x = self.base[i]
            if name=="matmulA5_f32_bf16" or "router_splitk" in name:
                x = mm
            elif name=="moe_gating_topk" or "router_reduce" in name:
                x = red*gate
            elif "fbgb" in name:
                x *= fusion/2
            elif name=="glm53_b8_combine_fast":
                x *= 1-combine_fraction + combine_fraction*32/fast
            elif name.startswith("k16") or "indexer" in name or name=="matmul_lmheadA5":
                x *= factor
            for u in self.q.by_op[i]:
                body = self.workers[i][self.local[u]] if i in self.workers else x
                costs[u] = max(.05,body-qb) if i in self.qb and self.local[u]==31 else body
        # net is the incremental cross-node path in us per MoE slot. The
        # HCCS/MTE reference cost is present on every peer including self.
        for u,(stage,peer) in self.b8.items():
            if remote(8*node,peer):
                share = (split*.55*(1-early) if stage=="send" else
                         split*.45 if stage=="receive_fused" else
                         (1-split)*(self.fast/fast if stage=="combine_fast" else 1))
                costs[u] += self.extra*net*share
        return costs

    def replay(self,s,*,cap=None,**kw):
        if cap:
            s = replace(s,wake_releases=[tuple((v,min(w,cap)) for v,w in row) for row in s.wake_releases])
        def duration(node):
            a,b,_,_ = engine._timeline(s,self.service(node,**kw),self.dispatch,self.notify,self.params.wake_us,self.wake)
            return (max(b[t] for t in self.q.by_op[-1])-min(a[t] for t in self.q.by_op[0]))*self.scale
        return max(duration(0),duration(1))

    def coupled(self,s,*,cap=None,**kw):
        """Vector of 16 rank clocks. Group Combine only for evaluation order.
        Two peers release at max(local, reciprocal), never a global combine barrier.
        """
        group = {u:tiles[0] for tiles in self.pairs for u in tiles}
        members = {x[0]:x for x in self.pairs}
        rows = [set() for _ in range(s.count)]
        for u in s.order:
            row = rows[group.get(u,u)]
            for v in s.successors[u]:
                row.add(group.get(v,v))
        order = CSR.from_rows(rows).topological_order()
        clocks = [[0.]*16 for _ in range(s.count)]
        services = [self.service(i,**kw) for i in (0,1)]
        starts = [float("inf")]*16
        ends = [0.]*16
        for head in order:
            if head in group and group[head]!=head:
                continue
            tiles = members.get(head,(head,))
            if head in self.barriers:
                clocks[head] = [max(clocks[head])]*16
            for u in tiles:
                a = clocks[u]
                if u in self.q.by_op[0]:
                    starts = list(map(min,starts,a))
                left,right = services[0][u],services[1][u]
                for r in range(16):
                    a[r] += left if r<8 else right
                if u in self.q.by_op[-1]:
                    ends = list(map(max,ends,a))
            if head in members:
                width = len(tiles)//16
                for j,u in enumerate(tiles):
                    peer,k = divmod(j,width)
                    for r in range(peer):
                        b = clocks[tiles[r*width+k]]
                        clocks[u][r] = b[peer] = max(clocks[u][r],b[peer])
            for u in tiles:
                a = clocks[u]
                for v,w in [(v,0) for v in s.plain_releases[u]]+list(s.wake_releases[u]):
                    delay = self.notify[u]+(self.params.wake_us+self.wake*(min(w,cap) if cap else w) if w else self.dispatch[v])
                    b = clocks[v]
                    for r in range(16):
                        if a[r]+delay>b[r]:
                            b[r] = a[r]+delay
        return [(b-a)*self.scale+shift for a,b,shift in zip(starts,ends,self.bias)]


