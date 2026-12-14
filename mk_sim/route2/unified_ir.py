"""One physical graph and service binding for screening, L0 and L1.

Semantic costs are generic one-token decoder scenarios. No timed model
receipts are used. Native storage declarations come from the caller.
"""
from dataclasses import dataclass, replace
from hashlib import sha256
from math import ceil, hypot
from types import SimpleNamespace

from mk_sim.v6 import engine, frontends
from mk_sim.v6.cost_model import BOUNDARY, FrozenParams, PhysicalParams, TileCost
from mk_sim.v6.ir import CSR, GraphIR, ImplementationSpec, OpSpec, SchedulePlan
from .capabilities import HardwareCapabilityManifest
from .incremental_l0 import IncrementalL0
from .counters import CounterPhysicsV2, CounterPhysicsV22


@dataclass(frozen=True)
class NumericalContract:
    acc_dtype: str
    rounding_boundaries: tuple
    residual_order: tuple

    def __post_init__(self):
        if self.acc_dtype not in ("float32","int32","float16","bfloat16"):
            raise ValueError("unknown accumulation")
        for steps in (self.rounding_boundaries,self.residual_order):
            if not isinstance(steps,tuple) or not steps or not all(isinstance(s,str) and s for s in steps):
                raise ValueError("explicit arithmetic boundaries required")


@dataclass(frozen=True)
class KernelDescriptor:
    family: str
    role: str
    tiles: int
    width: int
    split: int
    layout: str
    ub_bytes: int
    l1_bytes: int
    numerical: NumericalContract
    flops: int
    read_bytes: int
    write_bytes: int
    weight_bytes: int = 1
    chunk_steps: float = 0

    @classmethod
    def from_op(cls,op,contract,*,ub_bytes,l1_bytes):
        tiles,role = op.tiling[:2]
        width = (op.gemm_mnk[1] if op.gemm_mnk else 1)
        return cls(op.family,role,tiles,width,1,op.layout,ub_bytes,l1_bytes,contract,
                   op.flops,op.traffic_bytes,0)

    def validate(self, hw):
        if (not self.family or self.role not in ("AIC","AIV","MIX","mixed-worker-classes","none")
                or not isinstance(self.numerical,NumericalContract) or min(self.width,self.split)<1
                or min(self.tiles,self.flops,self.read_bytes,self.write_bytes)<0
                or (self.tiles==0 and self.role!="none")
                or not hw.validate_storage_plan(self.ub_bytes,self.l1_bytes)["valid"]):
            raise ValueError(f"invalid kernel or peak storage: {self.family}")


@dataclass(frozen=True)
class Dimensions:
    hidden: int
    ff: int
    q: int
    kv: int
    head_dim: int
    vocab: int
    layers: int
    seq: int
    experts: int = 1
    topk: int = 1
    weight_bytes: int = 1

    def __post_init__(self):
        if min(vars(self).values())<1 or self.q%self.kv or self.topk>self.experts or self.weight_bytes not in (1,2):
            raise ValueError("invalid decoder geometry")


@dataclass(frozen=True)
class Policy:
    cap: int
    min_w: int = 8
    max_prods: int = 0
    tight_cap: int = 0
    tight_hi_w: int = 0
    tight_max_prods: int = 0

    def __post_init__(self):
        if any(type(x) is not int or x < 0 for x in vars(self).values()):
            raise ValueError("invalid CounterCap policy")

    def groups(self, w, producers):
        if not self.cap or w < self.min_w or (self.max_prods and producers > self.max_prods):
            return 1
        tight = ((self.tight_hi_w and w >= self.tight_hi_w) or
                 (self.tight_max_prods and producers <= self.tight_max_prods))
        cap = self.tight_cap if tight and 0 < self.tight_cap < self.cap else self.cap
        return max(1, ceil(w / cap))


@dataclass(frozen=True)
class Choice:
    fusion: bool = True
    panels: int = 1
    split_k: int = 1
    split_s: int = 1
    layout: str = "PanelNZ"
    cap: int = 64
    placement: int = 0
    queue: str = "latency"
    event_fusion: bool = True
    policy: Policy | None = None
    historical_rows: bool = False
    sw: int = 128


def scenario(hw):
    # Uncalibrated publication and polling scenarios, expressed in units
    # of the platform notification and wake budgets.
    p = PhysicalParams()
    return FrozenParams(p,{},{},{"wake_per_lane_us":p.wake_us/hw.aic},
                        dict(BOUNDARY,l2_bytes=hw.l2_bytes))


def screen_batch(columns):
    """Column-wise roofline/overlap proxy. Inputs already in microseconds."""
    compute,transfer,serial = columns
    return list(map(float.__add__,map(hypot,compute,transfer),serial))


@dataclass(frozen=True)
class PhysicalIR:
    graph: GraphIR
    params: FrozenParams
    costs: tuple
    descriptors: tuple
    hw: HardwareCapabilityManifest

    def __post_init__(self):
        h,g = self.hw,self.graph
        if (h.aic,h.aiv)!=(32,64) or g.given_plan.cube!=h.aic or self.params.boundary["l2_bytes"]>h.l2_bytes:
            raise ValueError("incompatible hardware")
        if len(self.costs)!=len(g.ops) or len(self.descriptors)!=len(g.ops):
            raise ValueError("missing kernel contract")
        owners = g.given_plan.owners(len(g.tile_op))
        counts = [0]*len(g.ops)
        for u,oid in enumerate(g.tile_op):
            if not owners[u]:
                if oid>=0 and oid!=65535:
                    raise ValueError("unplaced tile")
                continue
            if not 0<=oid<len(g.ops):
                raise ValueError("invalid physical tile")
            role = "MIX" if len(owners[u])==3 else ("AIC" if owners[u][0]<h.aic else "AIV")
            if self.descriptors[oid].role not in (role,"mixed-worker-classes"):
                raise ValueError("wrong execution domain")
            counts[oid]+=1
        for op,k,n in zip(g.ops,self.descriptors,counts):
            k.validate(h)
            if k.tiles!=n or k.layout!=op.layout or (op.accumulator_dtype and
                    op.accumulator_dtype.removeprefix("torch.")!=k.numerical.acc_dtype):
                raise ValueError("descriptor mismatch")

    @classmethod
    def native(cls,source,params,descriptors,hw,costs=None,*,origin=None,implementation=None):
        if isinstance(source,dict):
            if not origin or not implementation:
                raise ValueError("prepared-static-sync requires origin and endpoint contract")
            source = SimpleNamespace(native=source,origin=origin,flags={},artifacts={},plan=None,
                                     version="route2",applied=None)
        graph = source if isinstance(source,GraphIR) else frontends.lower(source,implementation=implementation)
        return cls(graph,params,tuple(costs or engine.tile_costs(graph,params)),tuple(descriptors),hw)

    def with_disable(self,requests):
        """Requests map (tile, access index) to evidence for this exact schedule."""
        from .bus_physics import physical_region, overlaps, is_disable_eligible
        memory = dict(self.graph.memory_accesses or {})
        for (u,i),proof in requests.items():
            if u not in memory or not 0<=i<len(memory[u]):
                return "INFEASIBLE"
            access = memory[u][i]
            key = physical_region(access)
            if (key is None or proof.get("plan")!=self.graph.given_plan or proof.get("region")!=key
                    or not is_disable_eligible(access.direction,**{k:v for k,v in proof.items()
                                                                  if k not in ("plan","region")})):
                return "INFEASIBLE"
            for v,row in memory.items():
                for j,other in enumerate(row):
                    if (u,i)!=(v,j) and (physical_region(other) is None or overlaps(key,physical_region(other))):
                        return "INFEASIBLE"
            row = list(memory[u])
            row[i] = replace(access,cache_policy="bypass")
            memory[u] = tuple(row)
        return replace(self,graph=replace(self.graph,memory_accesses=memory))

    @staticmethod
    def lower_comm(payloads,ticket,rates,generation=0,releases=None):
        from .comm import graph,TICKETS
        workers,ub,fast = TICKETS[ticket]
        return tuple(row for src,sizes in payloads.items()
                     for row in rates.lower(graph(src,sizes,workers,rates,ub,fast),generation,releases))

    def native_replay(self,window=None,*,path=None,communication=(),delays=None,v22=False,traffic=None):
        from . import native_l1_bridge as abi
        from .comm import replay
        if communication:
            return replay(communication,delays,path,traffic=traffic)
        if traffic is not None:
            raise ValueError("external load scenarios require communication")
        path = abi.LIBRARY if path is None else path
        args = self.graph,self.graph.given_plan,self.params,self.costs,window
        if v22 or self.params.provenance.get("route2_v22"):
            schedule = engine.compile_schedule(self.graph,self.graph.given_plan)
            clusters = [0 if not lanes else lanes[0] if lanes[0]<32 else (lanes[0]-32)//2
                        for lanes in schedule.owners]
            return abi.pack(*args,schedule=schedule,delays=delays,v22=True).run_v22(clusters,path)
        if delays:
            return abi.pack(*args,delays=delays).run(path)
        return abi.latency_us(*args,path=path)

    def l0(self):
        return IncrementalL0(self.graph,self.graph.given_plan,self.params,self.costs)

    def l1(self,params=None):
        if any(a.cache_policy=="DISABLE" for row in (self.graph.memory_accesses or {}).values() for a in row):
            raise ValueError("INFEASIBLE: use with_disable with schedule-bound cold evidence")
        return engine.simulate(self.graph,self.graph.given_plan,params or self.params,costs=self.costs)

    def features(self):
        p = self.params.physical
        compute = transfer = serial = 0.
        for k,c in zip(self.descriptors,self.costs):
            lanes = self.hw.aiv if k.role=="AIV" else self.hw.aic
            waves = ceil(k.tiles/lanes)
            compute += waves*c.compute_us
            transfer += k.tiles*(c.miss_bytes/p.read_bytes_per_us+c.write_bytes/p.mixed_bytes_per_us)
            serial += waves*(c.serial_us+p.dispatch_us+p.notify_us)
        return compute,transfer,serial


class Catalog:
    """Streaming BF16 activations, byte weights and FP32 partials."""
    def __init__(self,hw,contract,*,legacy_geometry=False,physics=CounterPhysicsV2()):
        self.physics = physics
        self.legacy_geometry = legacy_geometry
        self.hw,self.contract = hw,contract
        if not isinstance(contract,NumericalContract) or contract.acc_dtype!="float32":
            raise ValueError("FP32 partials required")

    def gemm(self,name,k,n,c,split=1,*,weight_bytes=1,groups=None):
        if k%split or k//split%16:
            raise ValueError("K padding")
        if groups is None:
            groups = min(self.hw.aic*c.panels,n//16)
            while groups and (n%groups or n//groups%16):
                groups -= 1
        if not groups or n%groups or weight_bytes not in (1,2):
            raise ValueError("N padding")
        width = n//groups
        panel = min(256,width)
        depth = min(512//weight_bytes,k//split)
        return KernelDescriptor(name,"AIC",groups*split,width,split,c.layout,
                                2*panel*16*4,2*depth*(weight_bytes*panel+32),self.contract,
                                2*k*n,weight_bytes*k*n+2*k*groups,n*(4*split if split>1 else 2),weight_bytes)

    def vector(self,name,tiles,width,work,read,write,split=1):
        # Double-buffered strips plus FP32 reduction scratch.
        return KernelDescriptor(name,"AIV",tiles,width,split,"ND",
                                min(width,4096)*16,0,self.contract,work,read,write)

    def block(self,d,c,family="dense",*,live=False):
        h,f,q,dim = d.hidden,d.ff,d.q,d.head_dim
        if family not in ("dense","MoE","KDA","C8"):
            raise ValueError(family)
        if c.cap<0 or min(c.panels,c.split_k,c.split_s)<1 or c.layout not in ("ND","PanelNZ"):
            raise ValueError("invalid split or layout")
        v = min(self.hw.aiv,h//16)
        def gemm(name,k,n,split=1,groups=None):
            return self.gemm(name,k,n,c,split,weight_bytes=d.weight_bytes,groups=groups)
        legacy = self.legacy_geometry and not live
        norm_tiles = v if legacy else 1
        kernels = [self.vector("Norm",norm_tiles,h,5*h,2*h,2*h),
                   gemm("QKV",h,(q+2*d.kv)*dim)]
        if family=="C8":
            kernels.append(self.vector("Indexer",v,dim,d.seq*dim*2,d.seq*dim,d.seq*4))
        if family=="KDA":
            kernels.append(self.vector("KDA",q,dim,q*dim*dim*4,q*dim*dim*4,q*dim*dim*4))
        else:
            s = c.split_s
            # The current token is folded separately. Each split worker shares
            # one KV stripe across the group's queries. VF reads KV per head.
            history = d.seq-1
            workers = q if s==1 else d.kv*s
            heads = 1 if s==1 else q//d.kv
            partial = q*s*ceil((dim+2)/8)*8*4
            # Actual integer stripes. Current K/V contributes only on the last worker.
            stripes = [history*(i+1)//s - history*i//s for i in range(s)]
            # Split-S prices active rows in 64-row equivalents on the longest
            # worker. VF and archived Wave 2 charge full chunk dispatches.
            steps = (heads*max(stripes)/64 if s>1 and not c.historical_rows
                     else heads*ceil(max(stripes)/64))
            kv_bytes = 4*history*(q if s==1 else d.kv)*dim
            if legacy:
                # Reproduce the pre-Wave-2 byte-weight search baseline only.
                workers,partial,steps,kv_bytes = q*s,q*s*(dim+2)*4,0,4*d.seq*d.kv*dim
            attn = self.vector("VF" if s==1 else "Split-S",workers,dim,
                               (4*dim+5)*q*d.seq,kv_bytes,
                               q*dim*2 if s==1 else partial,s)
            kernels.append(replace(attn,chunk_steps=steps))
            if s>1:
                kernels.append(self.vector("Merge",q,dim,q*s*dim*3,partial,q*dim*2))
        kernels.extend([gemm("O",q*dim,h),self.vector("AddNorm",norm_tiles,h,6*h,4*h,2*h)])
        if family=="MoE":
            kernels.append(self.vector("Router",v,h,h*d.experts*2,h*d.experts,4*d.topk))
        for _ in range(d.topk if family=="MoE" else 1):
            if c.fusion:
                kernels.append(gemm("GateUp",h,2*f,groups=128 if live else None))
            else:
                kernels.extend([gemm("Gate",h,f),gemm("Up",h,f)])
            kernels.extend([self.vector("SiLU",c.sw if live else v,f,5*f,4*f,2*f),
                            gemm("Down",f,h,c.split_k,16 if live else None)])
            if c.split_k>1:
                kernels.append(self.vector("Reduce",v,h,h*c.split_k,4*h*c.split_k,2*h))
        if family=="MoE":
            kernels.append(self.vector("Combine",v,h,2*h*d.topk,2*h*d.topk,2*h))
        kernels.append(self.vector("Residual",norm_tiles,h,h,4*h,2*h))
        return kernels

    def screen_inputs(self,d,c,family="dense"):
        block = self.block(d,c,family)
        head = self.gemm("LMHead",d.hidden,d.vocab,c,weight_bytes=d.weight_bytes)
        p = scenario(self.hw).physical
        compute = transfer = serial = 0.
        for i,k in enumerate(block+[head]):
            k.validate(self.hw)
            nxt = block[(i+1)%len(block)] if i<len(block) else None
            multiplicity = d.layers if nxt else 1
            cost = service(k,nxt,c,self.hw,p,self.physics)
            lanes = self.hw.aiv if k.role=="AIV" else self.hw.aic
            waves = ceil(k.tiles/lanes)
            compute += multiplicity*waves*cost.compute_us
            transfer += multiplicity*(k.read_bytes/p.read_bytes_per_us+k.write_bytes/p.mixed_bytes_per_us)
            serial += multiplicity*waves*(cost.serial_us+p.dispatch_us+p.notify_us)
            if i==len(block)-1:
                serial += waves*(service(k,head,c,self.hw,p,self.physics).serial_us-cost.serial_us)
        return compute,transfer,serial

    def qwen_wave2(self,d,c):
        """28-layer Wave 2 geometry, including the fused SK2 reduction and next norm."""
        if (d.hidden,d.ff,d.q,d.kv,d.head_dim,d.vocab,c.split_k,c.fusion)!=(3584,18944,28,4,128,152064,2,True):
            raise ValueError("Wave 2 layout")
        block = self.block(d,c,live=True)
        norm,reduce,residual = block[0],block[-2],block[-1]
        fused = self.vector("ReduceAddNorm",1,d.hidden,reduce.flops+residual.flops+norm.flops,
                            reduce.read_bytes+2*d.hidden,4*d.hidden)
        kernels = [norm]+(block[1:-2]+[fused])*d.layers
        kernels.append(self.gemm("LMHead",d.hidden,d.vocab,c,weight_bytes=d.weight_bytes,groups=352))
        return lower(d,c,kernels,self.hw,"QwenWave2",self.physics)

    def semantic(self,d,c,family="dense"):
        kernels = self.block(d,c,family)*d.layers
        kernels.append(self.gemm("LMHead",d.hidden,d.vocab,c,weight_bytes=d.weight_bytes))
        return lower(d,c,kernels,self.hw,family,self.physics)


VF_CHUNK_US = .61


def service(k,nxt,c,hw,p,physics=CounterPhysicsV2()):
    # AIV scenario: one FP32 lane operation per four bytes of vector issue.
    cube = "cube_bf16_flops_per_core_us" if k.weight_bytes==2 else "cube_fp8_flops_per_core_us"
    rate = (BOUNDARY[cube] if k.role=="AIC"
            else BOUNDARY["w13_vector_ub_bytes_per_aiv_us"]/4)
    publications = (c.policy or Policy(c.cap,1)).groups(nxt.tiles,k.tiles) if nxt else 0
    # The global port sees P publications per group. Below the issue
    # window only the exposed fraction reaches the critical path.
    producers = k.tiles
    extra = physics.publisher_port(producers*max(0,publications-1),hw.aic*physics.G0)
    extra += physics.publisher_port(producers*max(0,publications-physics.G0),hw.aic)
    serial = extra + (0 if c.event_fusion else p.notify_us) + k.chunk_steps*VF_CHUNK_US
    return TileCost(k.flops/k.tiles/rate,k.read_bytes/k.tiles,p.single_bytes_per_us,
                    serial,"analytic streaming",write_bytes=k.write_bytes/k.tiles)


def wave2_edges(d,c,src,dst):
    """Producer sets keyed by output tile, in descriptor-local numbering."""
    from collections import defaultdict
    by_source = defaultdict(list)
    for t in range(dst.tiles):
        if dst.family in ("VF","Split-S"):
            heads = d.q//d.kv
            g = t//heads if c.split_s==1 else t//c.split_s
            lo = t if c.split_s==1 else g*heads
            intervals = [(lo,lo+(1 if c.split_s==1 else heads)),(d.q+g,d.q+g+1),
                         (d.q+d.kv+g,d.q+d.kv+g+1)]
            producers = tuple(sorted({j for a,b in intervals for j in
                                      range(a*d.head_dim//src.width,ceil(b*d.head_dim/src.width))}))
        elif dst.family=="Merge":
            start = (t//(d.q//d.kv))*c.split_s
            producers = tuple(range(start,start+c.split_s))
        elif dst.family=="SiLU":
            group = src.tiles//dst.tiles
            producers = tuple(range(t*group,(t+1)*group))
        elif dst.family=="Down":
            half = src.tiles//c.split_k
            start = t//(dst.tiles//c.split_k)*half
            producers = tuple(range(start,start+half))
        else:
            producers = tuple(range(src.tiles))
        by_source[producers].append(t)
    return by_source.items()


def lower(d,c,kernels,hw,family,physics=CounterPhysicsV2()):
    """Schedule a fork/join macro DAG by upward rank and earliest lane finish."""
    live = family=="QwenWave2"
    params = scenario(hw)
    if live:
        # The counter ledger below already prices exposed wake fan-out.
        params = replace(params,provenance=dict(params.provenance,wake_per_lane_us=0.))
    if isinstance(physics,CounterPhysicsV22):
        params = replace(params,provenance=dict(params.provenance,route2_v22=True,
                                                counter_ledger_in_costs=live))
    p = params.physical
    rows,ids,locals_,ops,costs,groups = [],[],[],[],[],[]
    lanes = [[] for _ in range(hw.aic+hw.aiv)]
    free = [0.]*len(lanes)
    deps = []
    for i,k in enumerate(kernels):
        k.validate(hw)
        parents = [i-1] if i else []
        if k.family=="Up":
            parents = [i-2]
        if k.family=="SiLU" and kernels[i-1].family=="Up":
            parents.append(i-2)
        deps.append(parents)
        costs.append(service(k,kernels[i+1] if not live and i+1<len(kernels) else None,c,hw,p,physics))
        ops.append(OpSpec(k.family,k.family,None,(),(),k.layout,(k.tiles,k.role),k.family,k.family,
                          str(i),0,k.flops,k.read_bytes+k.write_bytes,accumulator_dtype=k.numerical.acc_dtype))
        groups.append(list(range(len(ids),len(ids)+k.tiles)))
        ids.extend([i]*k.tiles)
        locals_.extend(range(k.tiles))
        rows.extend([] for _ in range(k.tiles))
    wakes = set()
    for i,parents in enumerate(deps):
        for j in parents:
            links = (wave2_edges(d,c,kernels[j],kernels[i]) if live else
                     [(range(len(groups[j])),range(len(groups[i])))])
            exposed = 0.
            for pubs,consumers in links:
                targets = [groups[i][v] for v in consumers]
                if live:
                    # FIFO covers subsequent readers on the same round-robin lane.
                    lanes_n = hw.aiv if kernels[i].role=="AIV" else hw.aic
                    targets = targets[:lanes_n]
                    w = len(targets)
                    count = (c.policy or Policy(c.cap)).groups(w,len(pubs))
                    ledger = physics.ledger(len(pubs),count,ceil(w/count),
                                                       aiv=kernels[i].role=="AIV",line_bytes=64)
                    exposed = max(exposed,sum(v for k,v in ledger.items() if k.endswith("_ns"))/1000)
                else:
                    count = (c.policy or Policy(c.cap,1)).groups(len(targets),len(pubs))
                for b in range(count):
                    # Preserve physical identity under the v6 producer-set quotient.
                    proxy = len(ids)
                    join = proxy+1
                    selected = (targets[b*len(targets)//count:(b+1)*len(targets)//count] if live or c.policy or not c.cap
                                else targets[b*c.cap:(b+1)*c.cap])
                    ids.extend((-1,-1))
                    locals_.extend((-1,-1))
                    rows.extend(([join],selected))
                    for u in pubs:
                        rows[groups[j][u]].append(proxy)
                    wakes.update((join,v) for v in selected)
            if live:
                waves = ceil(kernels[j].tiles/(hw.aiv if kernels[j].role=="AIV" else hw.aic))
                costs[j] = replace(costs[j],serial_us=costs[j].serial_us+exposed/waves)
    priority = []
    for k,cost in zip(kernels,costs):
        priority.append({"latency":cost.service_us,"bw":k.read_bytes/p.read_bytes_per_us,
                         "counter":(c.policy or Policy(c.cap,1)).groups(k.tiles,1),"locality":k.width,"rw_phase":k.write_bytes/p.mixed_bytes_per_us}[c.queue])
    for i in reversed(range(len(kernels))):
        for j in deps[i]:
            priority[j] = max(priority[j],priority[i]+costs[j].service_us)
    ends = {}
    ready = {0}
    children = [[] for _ in kernels]
    for i,parents in enumerate(deps):
        for j in parents:
            children[j].append(i)
    from heapq import heapify,heappop,heappush
    while ready:
        i = max(ready,key=lambda j:(priority[j],-j))
        ready.remove(i)
        k = kernels[i]
        first = hw.aic if k.role=="AIV" else 0
        count = hw.aiv if first else hw.aic
        release = max((ends[j] for j in deps[i]),default=0.)
        shift = (c.placement*i+("latency","bw","counter","locality","rw_phase").index(c.queue))%count
        heap = [(max(release,free[first+j]),(j-shift)%count,first+j) for j in range(count)]
        heapify(heap)
        for u in groups[i]:
            start,tie,l = heappop(heap)
            lanes[l].append(u)
            free[l] = start+costs[i].service_us+p.dispatch_us+p.notify_us
            heappush(heap,(free[l],tie,l))
        ends[i] = max(free[first:first+count])
        for j in children[i]:
            if all(t in ends for t in deps[j]):
                ready.add(j)
    fingerprint = sha256(repr((d,c,kernels)).encode()).hexdigest()
    plan = SchedulePlan(fingerprint,tuple(map(tuple,lanes)),hw.aic,c.queue)
    impl = ImplementationSpec(family,d.layers,1,1,1,d.hidden,"BF16 weights" if d.weight_bytes==2 else "byte weights",d.seq,(0,0),(),
                              "first body to final logits",1)
    g = GraphIR(impl,fingerprint,tuple(ops),tuple(ids),tuple(locals_),CSR.from_rows(rows),
                frozenset(wakes),plan,plan)
    return PhysicalIR(g,params,tuple(costs),tuple(kernels),hw)
