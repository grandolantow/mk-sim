"""Route2 ABI v1. All buffers are owned by Packed throughout the call."""
from array import array
import ctypes as ct
from dataclasses import dataclass, replace
from pathlib import Path
from mk_sim.v6 import engine
from . import fast_eval
from .bus_physics import physical_region
from math import isfinite

LIBRARY = Path(__file__).with_name("native_l1")/"libroute2_l1.so"
I,D = ct.c_int32,ct.c_double
PI,PD = ct.POINTER(I),ct.POINTER(D)
WIDTH = 20


@dataclass
class Packed:
    ranks: int
    nodes: int
    params: array
    tiles: array
    offsets: array
    edges: array
    accesses: array
    stages: array
    strips: array
    edge_wake_us: object = None
    tile_counter_us: object = None

    def v23_buffers(self, edge_wake_us=None):
        wake = self.edge_wake_us if edge_wake_us is None else edge_wake_us
        if wake is None or len(wake) != self.offsets[-1] or not all(map(isfinite, wake)):
            raise ValueError("invalid edge wake buffer")
        counter = self.tile_counter_us
        if counter is not None and len(counter) != self.nodes*self.ranks:
            raise ValueError("invalid tile counter buffer")
        return (D*len(wake))(*wake), None if counter is None else (D*len(counter)).from_buffer(counter)

    def run_v23(self, edge_wake_us=None, path=LIBRARY):
        f = ct.CDLL(str(Path(path).resolve())).route2_l1_v23
        f.argtypes = [I,I,PD,PD,PI,PI,PD,PD,PD,PD,PD,PD]
        f.restype = I
        output = (D*self.ranks)()
        if f(*self.arguments(), *self.v23_buffers(edge_wake_us), output):
            raise ValueError("native v2.3 replay failed")
        return tuple(output)


    def arguments(self):
        def view(a,kind):
            if a.itemsize!=ct.sizeof(kind):
                raise ValueError("ABI scalar width")
            return (kind*len(a)).from_buffer(a)
        if (len(self.params)!=10 or len(self.tiles)!=WIDTH*self.nodes*self.ranks
                or len(self.offsets)!=self.nodes+1 or self.offsets[-1]*3!=len(self.edges)
                or len(self.accesses)%3 or len(self.stages)%4 or len(self.strips)%4):
            raise ValueError("ABI buffer mismatch")
        return (self.ranks,self.nodes,view(self.params,D),view(self.tiles,D),
                view(self.offsets,I),view(self.edges,I),view(self.accesses,D),
                view(self.stages,D),view(self.strips,D))

    def run(self,path=LIBRARY):
        lib = ct.CDLL(str(Path(path).resolve()))
        f = lib.route2_l1_v1
        f.argtypes = [I,I,PD,PD,PI,PI,PD,PD,PD,PD]
        f.restype = I
        output = (D*self.ranks)()
        rc = f(*self.arguments(),output)
        if rc:
            raise ValueError(f"native replay failed ({rc})")
        return tuple(output)

    def run_v22(self,clusters,path=LIBRARY):
        if len(clusters)!=self.nodes or any(not 0<=c<32 for c in clusters):
            raise ValueError("invalid cluster binding")
        f = ct.CDLL(str(Path(path).resolve())).route2_l1_v22
        f.argtypes = [I,I,PD,PD,PI,PI,PD,PD,PD,PI,PD,PD]
        f.restype = I
        traffic,output = (D*(4*self.ranks))(),(D*self.ranks)()
        if f(*self.arguments(),(I*self.nodes)(*clusters),traffic,output):
            raise ValueError("native v2.2 replay failed")
        return tuple(output),tuple(tuple(traffic[i:i+4]) for i in range(0,len(traffic),4))


def dispatch_delay(delays,rank,tile):
    value = delays.get((rank,tile,"dispatch"),delays.get((rank,tile,0),delays.get(tile,0)))
    if not isfinite(value) or value<0:
        raise ValueError("invalid dispatch delay")
    return value


def pack(graph,plan,params,costs,window=None,*,schedule=None,delays=None,v22=False,edge_wake_us=None):
    """None selects uncoupled replay. A window selects all peer domains."""
    s = schedule or engine.compile_schedule(graph,plan)
    p = params.physical
    ranks = 1 if window is None else graph.impl.ranks
    config = array("d",[p.dispatch_us,p.notify_us,p.wake_us,params.provenance.get("wake_per_lane_us",0),
                        params.provenance.get("poll_us",0),p.single_bytes_per_us,p.read_bytes_per_us,
                        p.mixed_bytes_per_us,params.boundary["l2_bytes"],int(window is not None)])
    if v22 and params.provenance.get("counter_ledger_in_costs"):
        config[3] = -1.
    tiles,access,stages,strips = (array("d") for _ in range(4))
    counter = None
    if edge_wake_us is not None:
        if v22:
            raise ValueError("incompatible physics")
        counter = array("d", [0.]) * (ranks*s.count)
    serial = getattr(edge_wake_us, "serial", {})
    edges = array("i")
    offsets = array("i",s.successors.offsets)
    for u in range(s.count):
        masks = s.early_vector_edges.get(u,{})
        for i in range(offsets[u],offsets[u+1]):
            v = s.successors.edges[i]
            edges.extend((v,s.edge_wake[i] if counter is None else 0,masks.get(v,0)))
    regions = {None:0}
    def key(region):
        return regions.setdefault(region,len(regions))
    barriers = set(graph.peer_barriers)
    returns = graph.b8_return_tiles or {}
    memory = graph.memory_accesses or {}
    for rank in range(ranks):
        route = {}
        if window is not None:
            groups = window.get("per_rank_layer_groups",{}).get(str(rank))
            route = (engine._route_work(graph,costs,groups,params.boundary)
                     or engine._source_rank_work(graph,costs,rank,params.boundary))
            if window.get("li_pool_lengths"):
                mapped = {}
                for u,oid in enumerate(graph.tile_op):
                    if 0<=oid<len(graph.ops) and graph.ops[oid].name=="glm53_10t_li_m8_local_topk":
                        op = graph.ops[oid]
                        if oid not in mapped:
                            mapped[oid] = engine.with_workers(op,replace(costs[oid],workers=()),params,
                                graph.impl.context_rows,window["li_pool_lengths"][str(rank)][op.layer])
                        route[u] = mapped[oid].workers[graph.tile_local[u]],()
        for u,lanes in enumerate(s.owners):
            if not lanes:
                tiles.extend([0]*16+[int(u in barriers),-1,-1,0])
                continue
            oid = graph.tile_op[u]
            op = graph.ops[oid]
            physical = memory.get(u,())
            cost,reads = route[u] if u in route else (engine.worker_cost(costs,graph,u),physical)
            begin = len(access)//3
            total = 0
            for a in reads:
                if a.direction=="read":
                    access.extend((key(physical_region(a)),a.nbytes,
                                   3 if a.cache_policy in ("bypass","DISABLE") else int(a.cache_policy=="l2_resident")))
                    total += a.nbytes
            if cost.miss_bytes>total:
                access.extend((0,cost.miss_bytes-total,0))
            writes = 0
            for a in physical:
                if a.direction=="write":
                    access.extend((key(physical_region(a) if v22 else a.region),a.nbytes,2))
                    writes += a.nbytes
            if op.indexed_writeback is None:
                writes = cost.write_bytes_by_tile[graph.tile_local[u]] if cost.write_bytes_by_tile else cost.write_bytes
            s0,t0 = len(stages)//4,len(strips)//4
            for stage in cost.sfa_stages:
                stages.extend(stage)
            for region,cube,left,right in cost.strip_services:
                strips.extend((key(region),cube,left,right))
            mode = 2 if cost.aiv_net_us is not None else int(cost.side_envelope_us is not None)
            left,right = cost.aiv_net_us or cost.side_envelope_us or (0.,0.)
            peer,other = -1,-1
            if u in returns and returns[u][0]!=rank and window is not None:
                peer,other = returns[u][0],returns[u][1][rank]
            eff = {"ND":p.nd_efficiency,"PanelNZ":p.panel_nz_efficiency}.get(op.layout,1.)
            base = cost.serial_us
            if u in serial and (u not in route or (op.family == "routed_gemm" and base)):
                base, counter[rank*s.count+u] = serial[u]
            tiles.extend((1,int(oid==0)+2*int(oid==len(graph.ops)-1),cost.compute_us,base,
                          writes,eff,mode,left,right,cost.dependent_vector_us,begin,len(access)//3,
                          s0,len(stages)//4,t0,len(strips)//4,int(u in barriers),peer,other,
                          dispatch_delay(delays or {},rank,u)))
    return Packed(ranks,s.count,config,tiles,offsets,edges,access,stages,strips,edge_wake_us,counter)


def latency_us(graph,plan,params,costs,window=None,*,schedule=None,path=LIBRARY):
    if Path(path).is_file():
        return pack(graph,plan,params,costs,window,schedule=schedule).run(path)
    if window is None:
        times = fast_eval.engine.simulate(graph,plan,params,costs=costs,schedule=schedule).rank_ms
    else:
        times = fast_eval.simulate_windows(graph,plan,params,[window],schedule=schedule,
                                           costs=costs,latency_only=True)[0]["rank_ms"]
    return tuple(t*1000 for t in times)


class PreparedNative:
    """Resident binding to flat arrays. Updates cannot race a running batch."""
    def __init__(self, packed, graph, schedule, physics="frozen_v6", path=LIBRARY, edge_wake_us=None):
        from mk_sim.track4.robustness import FACTORS, family
        if physics not in ("frozen_v6","calibrated_v2","v23") or packed.nodes!=schedule.count:
            raise ValueError("invalid resident binding")
        self.packed,self.physics,self.factors = packed,physics,FACTORS
        self.lib = lib = ct.CDLL(str(Path(path).resolve()))
        H = ct.c_void_p
        for name,out,args in [
                ("route2_init",H,[I,I,PD,PD,PI,PI,PD,PD,PD,PI,I,PI,I]),
                ("route2_destroy",None,[H]),("update_edges",None,[H,PI,PI]),
                ("update_tile_costs",None,[H,PD,PD,PD,PD]),
                ("eval_coupled_batch",I,[ct.POINTER(H),I,PD]),
                ("eval_stress_batch",I,[H,I,PD,PD])]:
            fn = getattr(lib,name)
            fn.argtypes,fn.restype = args,out
        fi = {name:i for i,name in enumerate(FACTORS)}
        op_ids = [fi.get(family(o),-1) for o in graph.ops]
        self.ids = (I*packed.nodes)(*(op_ids[o] if 0<=o<len(op_ids) else -1 for o in graph.tile_op))
        self.clusters = (I*packed.nodes)(*(0 if not lanes else lanes[0] if lanes[0]<32 else
                                         (lanes[0]-32)//2 for lanes in schedule.owners))
        self.buffers = packed.arguments()
        args = (*self.buffers,self.ids,len(FACTORS),self.clusters)
        if physics == "v23":
            lib.route2_init_v23.argtypes = lib.route2_init.argtypes[:-1] + [PD,PD]
            lib.route2_init_v23.restype = H
            lib.update_edges_v23.argtypes = [H,PI,PI,PD,PD]
            lib.update_edges_v23.restype = None
            self.extra = packed.v23_buffers(edge_wake_us)
            self.handle = lib.route2_init_v23(*args,*self.extra)
        else:
            self.handle = lib.route2_init(*args,physics=="calibrated_v2")
        if not self.handle:
            raise RuntimeError("resident initialization failed")

    def close(self):
        if getattr(self,"handle",None):
            self.lib.route2_destroy(self.handle)
            self.handle = None

    def __del__(self):
        self.close()

    def _check(self):
        if not self.handle:
            raise ValueError("closed resident binding")

    def update_edges_v23(self, packed, edge_wake_us=None):
        self._check()
        if self.physics != "v23" or (self.packed.nodes,self.packed.ranks) != (packed.nodes,packed.ranks):
            raise ValueError("invalid v23 update")
        buffers = packed.arguments()[4:6]
        extra = packed.v23_buffers(edge_wake_us)
        self.lib.update_edges_v23(self.handle,*buffers,*extra)
        self.edge_buffers, self.extra = buffers, extra

    def update_edges(self,packed):
        if self.physics == "v23":
            return self.update_edges_v23(packed)
        self._check()
        if self.packed.nodes!=packed.nodes:
            raise ValueError("node count changed")
        self.edge_buffers = packed.arguments()[4:6]
        self.lib.update_edges(self.handle,*self.edge_buffers)

    def update_tile_costs(self,packed):
        self._check()
        if (self.packed.nodes,self.packed.ranks)!=(packed.nodes,packed.ranks):
            raise ValueError("geometry changed")
        args = packed.arguments()
        self.tile_buffers = (args[3],*args[6:])
        self.lib.update_tile_costs(self.handle,*self.tile_buffers)

    @staticmethod
    def eval_coupled_batch(handles):
        n = handles[0].packed.ranks
        for h in handles:
            h._check()
            if h.packed.ranks!=n:
                raise ValueError("inconsistent ranks")
        pointers = (ct.c_void_p*len(handles))(*(h.handle for h in handles))
        result = (D*(len(handles)*n))()
        rc = handles[0].lib.eval_coupled_batch(pointers,len(handles),result)
        if rc:
            raise RuntimeError(f"coupled replay failed {rc}")
        return list(result)

    def eval_stress_batch(self,cases):
        self._check()
        factors = (D*(len(cases)*len(self.factors)))(*(x.get(f,1.) for _,x in cases for f in self.factors))
        result = (D*(len(cases)*self.packed.ranks))()
        rc = self.lib.eval_stress_batch(self.handle,len(cases),factors,result)
        if rc:
            raise RuntimeError(f"stress replay failed {rc}")
        return list(result)


def prepare_windows_linux(graph,plan,params,costs,windows,schedule,workers=4):
    """One-time Linux initialization, before starting OpenMP. Fork inherits
    read-only graph inputs. Temporary files map the packed arrays without
    serializing hundreds of MB through an executor result pipe.
    """
    import mmap
    import os
    import tempfile
    from pathlib import Path

    def decode(path):
        with path.open('r+b') as f:
            buf = memoryview(mmap.mmap(f.fileno(),0))
        ranks,n,*sizes = buf[:72].cast("Q")
        start = 72
        fields = []
        for code,size in zip("ddiiddd",sizes,strict=True):
            fields.append(buf[start:start+size].cast(code))
            start += size
        if start!=len(buf):
            raise ValueError("short window binding")
        return Packed(ranks,n,*fields)

    windows = list(windows)
    if not windows or workers<=0:
        raise ValueError("empty batch")
    with tempfile.TemporaryDirectory() as directory:
        paths = [Path(directory)/str(i) for i in range(len(windows))]
        children = []
        count = min(workers,len(windows))
        for j in range(count):
            pid = os.fork()
            if pid:
                children.append(pid)
                continue
            try:
                for i in range(j,len(windows),count):
                    b = pack(graph,plan,params,costs,windows[i],schedule=schedule)
                    fields = [b.params,b.tiles,b.offsets,b.edges,b.accesses,b.stages,b.strips]
                    with paths[i].open("wb") as f:
                        array("Q",[b.ranks,b.nodes,*(len(a)*a.itemsize for a in fields)]).tofile(f)
                        for field in fields:
                            field.tofile(f)
                os._exit(0)
            except BaseException:
                import traceback
                traceback.print_exc()
                os._exit(1)
        failures = [pid for pid in children if os.waitpid(pid,0)[1]]
        if failures:
            raise RuntimeError(f"packing failed: {failures}")
        return [decode(path) for path in paths]


@dataclass(frozen=True)
class TrafficScenario:
    mode: int
    load: str
    hbm_TBs: float
    overlap: float
    aic: int = 32
    aiv: int = 43

    def arguments(self):
        from .comm import hbm_slowdown
        if not (0<=self.aic<=32 and 0<=self.aiv<=64):
            raise ValueError("invalid load workers")
        hbm_slowdown(self.mode,self.load,self.hbm_TBs,self.overlap)
        return (self.mode,("quiet","read","duplex").index(self.load),
                self.hbm_TBs,self.overlap,self.aic,self.aiv)


def mailbox_times(rows,delays,path=None,*,branch=None,traffic=None):
    """Additive ABI extension, one row per directed exchange, two timestamps out."""
    path = LIBRARY if path is None else Path(path)
    ids,times = array("i"),array("d")
    used = set()
    for r in rows:
        if min(r.src,r.dst,r.worker,r.generation,r.tile)<0:
            raise ValueError("negative mailbox index")
        ids.extend((r.src,r.dst,r.worker,r.generation))
        used.add((r.src,r.tile,"dispatch"))
        used.add((r.src,r.tile,0))
        values = (r.release_us,dispatch_delay(delays,r.src,r.tile),r.put_us,r.quiet_us,r.receiver_us,r.ack_us)
        if any(x<0 or not isfinite(x) for x in values):
            raise ValueError("invalid mailbox time")
        times.extend(values)
    if not rows or delays.keys()-used:
        raise ValueError("unmatched dispatch")
    native = path.is_file()
    if traffic is not None:
        from .comm import hbm_slowdown
        args = traffic.arguments()
        if native:
            f = ct.CDLL(str(path.resolve())).route2_mailboxes_v22
            f.argtypes = [I,PI,PD,I,I,D,D,I,I,PD]
            f.restype = I
            result = (D*(2*len(rows)))()
            if f(len(rows),(I*len(ids)).from_buffer(ids),(D*len(times)).from_buffer(times),*args,result):
                raise ValueError("native v2.2 mailbox replay failed")
            events = tuple(result)
        else:
            factor = hbm_slowdown(*args[:4])
            for i,r in enumerate(rows):
                if r.src!=r.dst and r.src//8==r.dst//8:
                    for j in (2,3,5):
                        times[6*i+j] *= factor
    elif native:
        lib = ct.CDLL(str(path.resolve()))
        if branch is not None:
            f = lib.route2_chain_v21
            f.argtypes = [I,PI,PD,D,PD]
            f.restype = I
            output = (D*4)()
            if f(len(rows),(I*len(ids)).from_buffer(ids),(D*len(times)).from_buffer(times),branch,output):
                raise ValueError("native chain replay failed")
            return tuple(output)
        f = lib.route2_mailboxes_v21
        f.argtypes = [I,PI,PD,PD]
        f.restype = I
        result = (D*(2*len(rows)))()
        if f(len(rows),(I*len(ids)).from_buffer(ids),(D*len(times)).from_buffer(times),result):
            raise ValueError("native mailbox replay failed")
        return tuple(result)
    if not native:
        events = []
        for i in range(0,len(times),6):
            release,delay,put,quiet,receiver,ack = times[i:i+6]
            ready = release+delay+put+quiet
            events.extend((ready,max(receiver,ready)+ack))
    if branch is not None:
        def arrival(related):
            return max((events[2*i] for i,r in enumerate(rows) if r.dst and (r.src==0)==related),default=0.)
        comm = max(events[1::2])
        return arrival(True),arrival(False),comm,max(comm,branch)
    return tuple(events)
