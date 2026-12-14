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


# ============================================================================
# IncrementalL0 Native C++ Bridge (Additive ABI v1 with Transparent Fallback)
# ============================================================================

R2_INC_L0_OK = 0
R2_INC_L0_ERR_ARG = 1
R2_INC_L0_ERR_CYCLE = 2
R2_INC_L0_ERR_RANGE = 3
R2_INC_L0_ERR_INTERNAL = 4

R2_INC_L0_OP_SWAP = 0
R2_INC_L0_OP_MOVE = 1
R2_INC_L0_OP_SET_DURATION = 2

R2_INC_L0_FIELD_SERVICE = 0
R2_INC_L0_FIELD_DISPATCH = 1
R2_INC_L0_FIELD_NOTIFY = 2

_INC_L0_FIELD_MAP = {
    "service": R2_INC_L0_FIELD_SERVICE,
    "dispatch": R2_INC_L0_FIELD_DISPATCH,
    "notify": R2_INC_L0_FIELD_NOTIFY,
    0: R2_INC_L0_FIELD_SERVICE,
    1: R2_INC_L0_FIELD_DISPATCH,
    2: R2_INC_L0_FIELD_NOTIFY,
}

R2_INC_L0_SYMBOLS = (
    "r2_inc_l0_create",
    "r2_inc_l0_destroy",
    "r2_inc_l0_clone",
    "r2_inc_l0_eval_full",
    "r2_inc_l0_eval_delta",
    "r2_inc_l0_eval_batch",
    "r2_inc_l0_get_times",
    "r2_inc_l0_get_slacks",
    "r2_inc_l0_get_queues",
    "r2_inc_l0_get_order",
)


class R2IncL0Result(ct.Structure):
    _fields_ = [
        ("latency_us", D),
        ("makespan_us", D),
        ("topology_nodes", I),
        ("forward_nodes", I),
        ("backward_nodes", I),
        ("status", I),
    ]


class R2IncL0Delta(ct.Structure):
    _fields_ = [
        ("op", I),
        ("arg0", I),
        ("arg1", I),
        ("arg2", I),
        ("value", D),
    ]


_INC_L0_LIB_CACHE = {}


def _load_inc_l0_lib(path=LIBRARY):
    resolved = str(Path(path).resolve())
    cached = _INC_L0_LIB_CACHE.get(resolved)
    if cached is not None:
        return cached
    p = Path(resolved)
    if not p.is_file():
        return None
    try:
        lib = ct.CDLL(resolved)
    except OSError:
        return None
    if not all(hasattr(lib, sym) for sym in R2_INC_L0_SYMBOLS):
        return None
    H = ct.c_void_p
    PR = ct.POINTER(R2IncL0Result)
    PDELTA = ct.POINTER(R2IncL0Delta)
    specs = (
        (
            "r2_inc_l0_create",
            H,
            [
                I, I, PI, PI, PI,
                PI, PI, PI, PI,
                I, PI, PI, PI, PI, PI,
                PD, PD, PD, D, D,
                I, PI, I, PI,
            ],
        ),
        ("r2_inc_l0_destroy", None, [H]),
        ("r2_inc_l0_clone", H, [H]),
        ("r2_inc_l0_eval_full", I, [H, I, PR]),
        ("r2_inc_l0_eval_delta", I, [H, I, I, I, I, D, PR]),
        ("r2_inc_l0_eval_batch", I, [H, I, PDELTA, I, PR]),
        ("r2_inc_l0_get_times", I, [H, PD, PD, PD, PD, PI]),
        ("r2_inc_l0_get_slacks", I, [H, PD, PD]),
        ("r2_inc_l0_get_queues", I, [H, PI, PI]),
        ("r2_inc_l0_get_order", I, [H, PI]),
    )
    for name, restype, argtypes in specs:
        fn = getattr(lib, name)
        fn.restype = restype
        fn.argtypes = argtypes
    _INC_L0_LIB_CACHE[resolved] = lib
    return lib


def has_native_incremental_l0(path=LIBRARY):
    """Return True iff the native library exists and exports all IncrementalL0 C ABI symbols."""
    return _load_inc_l0_lib(path) is not None


def _as_c_buf(arr, ctype):
    if arr is None or len(arr) == 0:
        return None
    if arr.itemsize != ct.sizeof(ctype):
        raise ValueError("ABI scalar width")
    return (ctype * len(arr)).from_buffer(arr)


def _py_makespan_us(state):
    return max((state.finish[s] for s in state.sinks), default=0.0)


def _py_move(state, lane, src, dst):
    if not 0 <= lane < len(state.queues):
        raise IndexError(lane)
    q = state.queues[lane]
    qlen = len(q)
    if not (0 <= src < qlen and 0 <= dst < qlen):
        raise IndexError((src, dst))
    if src == dst:
        state.forward_count = 0
        state.backward_count = 0
        return dict(
            latency_us=state.latency_us,
            makespan_us=_py_makespan_us(state),
            topology_nodes=0,
            forward_nodes=0,
            backward_nodes=0,
        )
    if dst == src + 1:
        r = state.swap(lane, src)
        return dict(makespan_us=_py_makespan_us(state), **r)
    if src == dst + 1:
        r = state.swap(lane, dst)
        return dict(makespan_us=_py_makespan_us(state), **r)

    u = q[src]
    if src < dst:
        p = q[src - 1] if src > 0 else None
        n1 = q[src + 1]
        d0 = q[dst]
        d1 = q[dst + 1] if dst + 1 < qlen else None
        rem_pairs = ((p, u), (u, n1), (d0, d1))
        add_pairs = ((p, n1), (d0, u), (u, d1))
        lo_node, hi_node = u, d0
        t_lo, t_hi = src, dst
    else:
        dp = q[dst - 1] if dst > 0 else None
        d0 = q[dst]
        p = q[src - 1]
        n1 = q[src + 1] if src + 1 < qlen else None
        rem_pairs = ((dp, d0), (p, u), (u, n1))
        add_pairs = ((dp, u), (u, d0), (p, n1))
        lo_node, hi_node = d0, u
        t_lo, t_hi = dst, src

    removed, added = [], []
    for x, y in rem_pairs:
        if x is None or y is None or state._fixed(x, y):
            continue
        if any(l != lane and state.pos[l].get(y, -1) == state.pos[l][x] + 1 for l in state.owners[x]):
            continue
        w = state.succ[x][y]
        removed.append((x, y, w))
        del state.succ[x][y], state.pred[y][x]
    for x, y in add_pairs:
        if x is not None and y is not None and y not in state.succ[x]:
            state.succ[x][y] = state.pred[y][x] = 0
            added.append((x, y))
    try:
        block = state._repair(lo_node, hi_node)
    except ValueError:
        for x, y in added:
            del state.succ[x][y], state.pred[y][x]
        for x, y, w in removed:
            state.succ[x][y] = state.pred[y][x] = w
        raise
    item = q.pop(src)
    q.insert(dst, item)
    for k in range(t_lo, t_hi + 1):
        state.pos[lane][q[k]] = k
    changed = [(x, y) for x, y, _ in removed] + added
    touched_keys = set()
    for k in range(t_lo, t_hi + 1):
        touched_keys |= state.touch[q[k]]
    for key in touched_keys:
        for x, y, w in state._weights(key):
            if state.succ[x][y] != w:
                state.succ[x][y] = state.pred[y][x] = w
                changed.append((x, y))
    sources = {x for x, _ in changed}
    for x in sources:
        if state.succ[x]:
            state.sinks.discard(x)
        else:
            state.sinks.add(x)
    lat = state._apply(changed, sources)
    return dict(
        latency_us=lat,
        makespan_us=_py_makespan_us(state),
        topology_nodes=block,
        forward_nodes=state.forward_count,
        backward_nodes=state.backward_count,
    )


def _py_set_duration(state, node, value_us, field="service"):
    n = len(state.service)
    if not 0 <= node < n:
        raise IndexError(node)
    if field not in _INC_L0_FIELD_MAP:
        raise ValueError(f"unsupported timing field {field!r}")
    fcode = _INC_L0_FIELD_MAP[field]
    val = float(value_us)
    if not isfinite(val) or val < 0.0:
        raise ValueError(f"invalid timing value {value_us!r}")
    if fcode == R2_INC_L0_FIELD_SERVICE:
        state.service[node] = val
    elif fcode == R2_INC_L0_FIELD_DISPATCH:
        state.dispatch[node] = val
    else:
        state.notify[node] = val
    state.forward_count = state._propagate([node], False)
    bwd_dirty = list(state.pred[node].keys()) if fcode == R2_INC_L0_FIELD_DISPATCH else [node]
    state.backward_count = state._propagate(bwd_dirty, True)
    return dict(
        latency_us=state.latency_us,
        makespan_us=_py_makespan_us(state),
        topology_nodes=0,
        forward_nodes=state.forward_count,
        backward_nodes=state.backward_count,
    )


def _py_eval_full(state, rebuild_topo=False):
    from collections import deque

    n = len(state.order)
    topo_n = 0
    if rebuild_topo:
        deg = [len(state.pred[v]) for v in range(n)]
        q = deque(v for v in range(n) if deg[v] == 0)
        out = []
        while q:
            u = q.popleft()
            out.append(u)
            for v in state.succ[u]:
                deg[v] -= 1
                if deg[v] == 0:
                    q.append(v)
        if len(out) != n:
            raise ValueError("FIFO cycle")
        state.order = out
        for i, v in enumerate(out):
            state.index[v] = i
        topo_n = n
    for u in state.order:
        state._forward(u)
    for u in reversed(state.order):
        state._backward(u)
    state.sinks = {i for i, row in enumerate(state.succ) if not row}
    state.forward_count = n
    state.backward_count = n
    return dict(
        latency_us=state.latency_us,
        makespan_us=_py_makespan_us(state),
        topology_nodes=topo_n,
        forward_nodes=n,
        backward_nodes=n,
    )


class _PyDagIncrementalL0:
    """Pure-Python IncrementalL0 implementation for standalone DAGs (no mk_sim.v6 graph required)."""

    def __init__(
        self,
        n,
        queues,
        succ_edges,
        service_us,
        *,
        dispatch_us=None,
        notify_us=None,
        wake_us=0.0,
        wake_per_lane_us=0.0,
        fixed_edges=None,
        groups=None,
        first_nodes=None,
        last_nodes=None,
        order=None,
    ):
        from collections import defaultdict, deque

        self.queues = [list(q) for q in queues]
        self.pos = [{v: i for i, v in enumerate(q)} for q in self.queues]
        owners = [[] for _ in range(n)]
        for lane, q in enumerate(self.queues):
            for v in q:
                owners[v].append(lane)
        self.owners = tuple(tuple(row) for row in owners)
        self.succ = [{} for _ in range(n)]
        self.pred = [{} for _ in range(n)]
        for item in succ_edges:
            if len(item) == 2:
                u, v = item
                w = 0
            else:
                u, v, w = item
            self.succ[u][v] = int(w)
            self.pred[v][u] = int(w)
        self._fixed_set = set(fixed_edges or ())
        if order is None:
            deg = [len(self.pred[v]) for v in range(n)]
            dq = deque(v for v in range(n) if deg[v] == 0)
            ord_list = []
            while dq:
                u = dq.popleft()
                ord_list.append(u)
                for v in self.succ[u]:
                    deg[v] -= 1
                    if deg[v] == 0:
                        dq.append(v)
            if len(ord_list) != n:
                raise ValueError("cycle in DAG")
            self.order = ord_list
        else:
            self.order = list(order)
        self.index = [0] * n
        for i, u in enumerate(self.order):
            self.index[u] = i
        self.groups = defaultdict(dict)
        self.touch = defaultdict(set)
        for prods, pairs in (groups or ()):
            key = frozenset(prods)
            for j, v in pairs:
                self.groups[key].setdefault(j, set()).add(v)
                self.touch[v].add(key)
            for u in key:
                self.touch[u].add(key)
        self.wake = float(wake_us)
        self.lane = float(wake_per_lane_us)
        self.service = [float(x) for x in service_us]
        self.dispatch = [0.0] * n if dispatch_us is None else [float(x) for x in dispatch_us]
        self.notify = [0.0] * n if notify_us is None else [float(x) for x in notify_us]
        self.start = [0.0] * n
        self.end = [0.0] * n
        self.finish = [0.0] * n
        self.tail = [0.0] * n
        self.parent = [-1] * n
        self.first = list(first_nodes) if first_nodes is not None else []
        self.last = list(last_nodes) if last_nodes is not None else []
        self.sinks = {i for i, row in enumerate(self.succ) if not row}
        self.forward_count = n
        self.backward_count = n
        for u in self.order:
            self._forward(u)
        for u in reversed(self.order):
            self._backward(u)

    @property
    def latency_us(self):
        max_end = max((self.end[u] for u in self.last), default=max(self.end, default=0.0))
        min_start = min((self.start[u] for u in self.first), default=0.0)
        return max_end - min_start

    def latest_start(self, u):
        return max((self.finish[s] for s in self.sinks), default=0.0) - self.tail[u]

    def slack(self, u):
        return self.latest_start(u) - self.start[u]

    def _fixed(self, u, v):
        return (u, v) in self._fixed_set

    def _forward(self, v):
        plain = visible = 0.0
        parent = publisher = -1
        for u, w in self.pred[v].items():
            if w:
                t = self.finish[u] + self.wake + self.lane * w
                if t > visible:
                    visible, publisher = t, u
            elif self.finish[u] > plain:
                plain, parent = self.finish[u], u
        ready = plain + self.dispatch[v]
        self.parent[v] = publisher if visible > ready else parent
        self.start[v] = max(ready, visible)
        self.end[v] = self.start[v] + self.service[v]
        old = self.finish[v]
        self.finish[v] = self.end[v] + self.notify[v]
        return old != self.finish[v]

    def _backward(self, u):
        old = self.tail[u]
        rest = max(
            (
                self.tail[v] + (self.wake + self.lane * w if w else self.dispatch[v])
                for v, w in self.succ[u].items()
            ),
            default=0.0,
        )
        self.tail[u] = self.service[u] + self.notify[u] + rest
        return old != self.tail[u]

    def _propagate(self, dirty, reverse=False):
        from heapq import heappop, heappush

        step, edges, sign = (self._backward, self.pred, -1) if reverse else (self._forward, self.succ, 1)
        heap = []
        seen = set()

        def add(u):
            if u not in seen:
                seen.add(u)
                heappush(heap, (sign * self.index[u], u))

        for u in dirty:
            add(u)
        while heap:
            _, u = heappop(heap)
            if step(u):
                for v in edges[u]:
                    add(v)
        return len(seen)

    def _repair(self, a, b):
        from collections import deque

        lo, hi = self.index[a], self.index[b]
        block = self.order[lo : hi + 1]
        degrees = {v: sum(lo <= self.index[u] <= hi for u in self.pred[v]) for v in block}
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
        if len(out) != len(block):
            raise ValueError("FIFO cycle")
        self.order[lo : hi + 1] = out
        for i, v in enumerate(out, lo):
            self.index[v] = i
        return len(out)

    def _weights(self, key):
        joins = self.groups[key]
        remaining, first = set(), {}
        for v in set().union(*joins.values()):
            lanes = self.owners[v]
            if key and lanes and all(all(self.pos[l].get(u, self.pos[l][v]) < self.pos[l][v]
                                          for u in key) for l in lanes):
                continue
            remaining.add(v)
            for l in lanes:
                first[l] = min(first.get(l, 10**9), self.pos[l][v])
        for j, targets in joins.items():
            for v in targets:
                lanes = self.owners[v]
                keep = v in remaining and (not lanes or any(first[l] == self.pos[l][v] for l in lanes))
                yield j, v, min(96, len(first)) if keep else 0

    def swap(self, lane, i):
        q = self.queues[lane]
        if not 0 <= i < len(q) - 1:
            raise IndexError(i)
        a, b = q[i : i + 2]
        previous = q[i - 1] if i else None
        following = q[i + 2] if i + 2 < len(q) else None
        removed, added = [], []
        for u, v in ((previous, a), (a, b), (b, following)):
            if u is None or v is None or self._fixed(u, v):
                continue
            if any(l != lane and self.pos[l].get(v, -1) == self.pos[l][u] + 1 for l in self.owners[u]):
                continue
            removed.append((u, v))
            del self.succ[u][v], self.pred[v][u]
        for u, v in ((previous, b), (b, a), (a, following)):
            if u is not None and v is not None and v not in self.succ[u]:
                self.succ[u][v] = self.pred[v][u] = 0
                added.append((u, v))
        try:
            block = self._repair(a, b)
        except ValueError:
            for u, v in added:
                del self.succ[u][v], self.pred[v][u]
            for u, v in removed:
                self.succ[u][v] = self.pred[v][u] = 0
            raise
        q[i], q[i + 1] = b, a
        self.pos[lane][a], self.pos[lane][b] = i + 1, i
        changed = removed + added
        for key in self.touch[a] | self.touch[b]:
            for u, v, w in self._weights(key):
                if self.succ[u][v] != w:
                    self.succ[u][v] = self.pred[v][u] = w
                    changed.append((u, v))
        sources = {u for u, _ in changed}
        for u in sources:
            if self.succ[u]:
                self.sinks.discard(u)
            else:
                self.sinks.add(u)
        return dict(
            latency_us=self._apply(changed, sources),
            topology_nodes=block,
            forward_nodes=self.forward_count,
            backward_nodes=self.backward_count,
        )

    def _apply(self, changed, sources):
        self.forward_count = self._propagate({v for _, v in changed})
        self.backward_count = self._propagate(sources, True)
        return self.latency_us


class NativeIncrementalL0:
    """Drop-in C++ IncrementalL0 wrapper with transparent Python fallback.

    Mirrors `mk_sim.route2.incremental_l0.IncrementalL0` to < 1e-6 us while
    eliminating per-mutation Python overhead and supporting batched delta
    evaluation (`swap`, `move`, `set_duration`) on a persistent C++ handle.
    """

    def __init__(self, graph, plan, params, costs, *, path=LIBRARY, force_python=False):
        from collections import defaultdict
        from .incremental_l0 import IncrementalL0

        self.graph = graph
        self.base = plan
        self._path = Path(path)
        self._lib = None if force_python else _load_inc_l0_lib(path)
        self._handle = None
        self._py = None
        self._n = 0
        self._num_lanes = 0
        self._total_queue_nodes = 0
        self._last_latency_us = 0.0
        self._last_makespan_us = 0.0
        self.forward_count = 0
        self.backward_count = 0

        if self._lib is None:
            self._py = IncrementalL0(graph, plan, params, costs)
            self._n = len(self._py.order)
            self._num_lanes = len(self._py.queues)
            self._total_queue_nodes = sum(len(q) for q in self._py.queues)
            self.owners = self._py.owners
            return

        s = engine.compile_schedule(graph, plan)
        self.owners = s.owners
        n = s.count
        self._n = n
        self._num_lanes = len(plan.lanes)

        waiting = defaultdict(set)
        counter_nodes = set()
        for j, v in graph.counter_wakes:
            waiting[v].add(j)
            counter_nodes.add(j)

        lane_offsets = array("i", [0])
        lane_nodes = array("i")
        for q in plan.lanes:
            lane_nodes.extend(q)
            lane_offsets.append(len(lane_nodes))
        self._total_queue_nodes = len(lane_nodes)

        order_arr = array("i", s.order)
        succ_offsets = array("i", [0])
        succ_nodes = array("i")
        succ_weights = array("i")
        succ_fixed = array("i")
        pred_of_join = defaultdict(list)

        for u in range(n):
            children = set(graph.successors[u])
            notifying = children & counter_nodes
            plain_row = s.plain_releases[u]
            wake_row = s.wake_releases[u]
            for v in plain_row:
                is_fix = int(v in children and not (notifying and not notifying.isdisjoint(waiting[v])))
                succ_nodes.append(v)
                succ_weights.append(0)
                succ_fixed.append(is_fix)
                if v in counter_nodes:
                    pred_of_join[v].append(u)
            for v, w in wake_row:
                is_fix = int(v in children and not (notifying and not notifying.isdisjoint(waiting[v])))
                succ_nodes.append(v)
                succ_weights.append(int(w))
                succ_fixed.append(is_fix)
                if v in counter_nodes:
                    pred_of_join[v].append(u)
            succ_offsets.append(len(succ_nodes))

        waits = defaultdict(set)
        for j, v in graph.counter_wakes:
            waits[j].add(v)
        groups_map = defaultdict(list)
        for j, targets in waits.items():
            key = frozenset(pred_of_join[j])
            for v in targets:
                groups_map[key].append((j, v))

        group_prod_offsets = array("i", [0])
        group_prods = array("i")
        group_pair_offsets = array("i", [0])
        group_pair_joins = array("i")
        group_pair_targets = array("i")
        for key, pairs in groups_map.items():
            group_prods.extend(key)
            group_prod_offsets.append(len(group_prods))
            for j, v in pairs:
                group_pair_joins.append(j)
                group_pair_targets.append(v)
            group_pair_offsets.append(len(group_pair_joins))

        p = params.physical
        wake = float(p.wake_us)
        lane_w = float(params.provenance.get("wake_per_lane_us", 0.0))
        service = array("d", (engine.worker_cost(costs, graph, i).service_us if lanes else 0.0
                              for i, lanes in enumerate(s.owners)))
        dispatch = array("d", (p.dispatch_us if lanes else 0.0 for lanes in s.owners))
        notify = array("d", (p.notify_us if lanes else 0.0 for lanes in s.owners))
        first = array("i", (i for i, op in enumerate(graph.tile_op) if op == 0 and s.owners[i]))
        last = array("i", (i for i, op in enumerate(graph.tile_op) if op == len(graph.ops) - 1 and s.owners[i]))

        self._init_native(
            n=n,
            num_lanes=self._num_lanes,
            lane_offsets=lane_offsets,
            lane_nodes=lane_nodes,
            order_arr=order_arr,
            succ_offsets=succ_offsets,
            succ_nodes=succ_nodes,
            succ_weights=succ_weights,
            succ_fixed=succ_fixed,
            num_groups=len(groups_map),
            group_prod_offsets=group_prod_offsets,
            group_prods=group_prods,
            group_pair_offsets=group_pair_offsets,
            group_pair_joins=group_pair_joins,
            group_pair_targets=group_pair_targets,
            service=service,
            dispatch=dispatch,
            notify=notify,
            wake=wake,
            lane_w=lane_w,
            first=first,
            last=last,
        )

    @classmethod
    def from_dag(
        cls,
        n,
        queues,
        succ_edges,
        service_us,
        *,
        dispatch_us=None,
        notify_us=None,
        wake_us=0.0,
        wake_per_lane_us=0.0,
        fixed_edges=None,
        groups=None,
        first_nodes=None,
        last_nodes=None,
        order=None,
        path=LIBRARY,
        force_python=False,
    ):
        """Construct from a standalone DAG specification without requiring a mk_sim.v6 Graph."""
        obj = cls.__new__(cls)
        obj.graph = None
        obj.base = None
        obj._path = Path(path)
        obj._lib = None if force_python else _load_inc_l0_lib(path)
        obj._handle = None
        obj._py = None
        obj._n = int(n)
        obj._num_lanes = len(queues)
        obj._total_queue_nodes = sum(len(q) for q in queues)
        obj._last_latency_us = 0.0
        obj._last_makespan_us = 0.0
        obj.forward_count = 0
        obj.backward_count = 0

        if obj._lib is None:
            obj._py = _PyDagIncrementalL0(
                n,
                queues,
                succ_edges,
                service_us,
                dispatch_us=dispatch_us,
                notify_us=notify_us,
                wake_us=wake_us,
                wake_per_lane_us=wake_per_lane_us,
                fixed_edges=fixed_edges,
                groups=groups,
                first_nodes=first_nodes,
                last_nodes=last_nodes,
                order=order,
            )
            obj.owners = obj._py.owners
            return obj

        owners = [[] for _ in range(n)]
        lane_offsets = array("i", [0])
        lane_nodes = array("i")
        for l, q in enumerate(queues):
            for u in q:
                owners[u].append(l)
                lane_nodes.append(u)
            lane_offsets.append(len(lane_nodes))
        obj.owners = tuple(tuple(row) for row in owners)

        fixed_set = set(fixed_edges or ())
        adj = [[] for _ in range(n)]
        for item in succ_edges:
            if len(item) == 2:
                u, v = item
                w = 0
            else:
                u, v, w = item
            adj[u].append((int(v), int(w), 1 if (u, v) in fixed_set else 0))

        succ_offsets = array("i", [0])
        succ_nodes = array("i")
        succ_weights = array("i")
        succ_fixed = array("i")
        for u in range(n):
            for v, w, fx in adj[u]:
                succ_nodes.append(v)
                succ_weights.append(w)
                succ_fixed.append(fx)
            succ_offsets.append(len(succ_nodes))

        groups_list = list(groups or ())
        group_prod_offsets = array("i", [0])
        group_prods = array("i")
        group_pair_offsets = array("i", [0])
        group_pair_joins = array("i")
        group_pair_targets = array("i")
        for prods, pairs in groups_list:
            group_prods.extend(prods)
            group_prod_offsets.append(len(group_prods))
            for j, v in pairs:
                group_pair_joins.append(j)
                group_pair_targets.append(v)
            group_pair_offsets.append(len(group_pair_joins))

        order_arr = None if order is None else array("i", order)
        service = array("d", service_us)
        dispatch = array("d", [0.0] * n if dispatch_us is None else dispatch_us)
        notify = array("d", [0.0] * n if notify_us is None else notify_us)
        first = array("i", first_nodes or ())
        last = array("i", last_nodes or ())

        obj._init_native(
            n=n,
            num_lanes=obj._num_lanes,
            lane_offsets=lane_offsets,
            lane_nodes=lane_nodes,
            order_arr=order_arr,
            succ_offsets=succ_offsets,
            succ_nodes=succ_nodes,
            succ_weights=succ_weights,
            succ_fixed=succ_fixed,
            num_groups=len(groups_list),
            group_prod_offsets=group_prod_offsets,
            group_prods=group_prods,
            group_pair_offsets=group_pair_offsets,
            group_pair_joins=group_pair_joins,
            group_pair_targets=group_pair_targets,
            service=service,
            dispatch=dispatch,
            notify=notify,
            wake=float(wake_us),
            lane_w=float(wake_per_lane_us),
            first=first,
            last=last,
        )
        return obj

    def _init_native(
        self,
        *,
        n,
        num_lanes,
        lane_offsets,
        lane_nodes,
        order_arr,
        succ_offsets,
        succ_nodes,
        succ_weights,
        succ_fixed,
        num_groups,
        group_prod_offsets,
        group_prods,
        group_pair_offsets,
        group_pair_joins,
        group_pair_targets,
        service,
        dispatch,
        notify,
        wake,
        lane_w,
        first,
        last,
    ):
        handle = self._lib.r2_inc_l0_create(
            n,
            num_lanes,
            _as_c_buf(lane_offsets, I) if num_lanes > 0 else None,
            _as_c_buf(lane_nodes, I),
            _as_c_buf(order_arr, I),
            _as_c_buf(succ_offsets, I),
            _as_c_buf(succ_nodes, I),
            _as_c_buf(succ_weights, I),
            _as_c_buf(succ_fixed, I),
            num_groups,
            _as_c_buf(group_prod_offsets, I) if num_groups > 0 else None,
            _as_c_buf(group_prods, I),
            _as_c_buf(group_pair_offsets, I) if num_groups > 0 else None,
            _as_c_buf(group_pair_joins, I),
            _as_c_buf(group_pair_targets, I),
            _as_c_buf(service, D),
            _as_c_buf(dispatch, D),
            _as_c_buf(notify, D),
            wake,
            lane_w,
            len(first),
            _as_c_buf(first, I),
            len(last),
            _as_c_buf(last, I),
        )
        if not handle:
            raise ValueError("native r2_inc_l0_create failed")
        self._handle = handle
        res = R2IncL0Result()
        rc = self._lib.r2_inc_l0_eval_full(self._handle, 0, ct.byref(res))
        if rc != R2_INC_L0_OK:
            self.close()
            raise RuntimeError(f"native initial eval failed ({rc})")
        self._last_latency_us = res.latency_us
        self._last_makespan_us = res.makespan_us
        self.forward_count = res.forward_nodes
        self.backward_count = res.backward_nodes

    @property
    def is_native(self):
        return self._handle is not None

    @property
    def n(self):
        return self._n

    @property
    def num_lanes(self):
        return self._num_lanes

    def _check_handle(self):
        if self._lib is not None and not self._handle:
            raise ValueError("closed NativeIncrementalL0 handle")

    def close(self):
        if getattr(self, "_handle", None) and getattr(self, "_lib", None):
            self._lib.r2_inc_l0_destroy(self._handle)
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def __del__(self):
        self.close()

    def clone(self):
        if self._py is not None:
            import copy

            obj = self.__class__.__new__(self.__class__)
            obj.graph = self.graph
            obj.base = self.base
            obj._path = self._path
            obj._lib = None
            obj._handle = None
            obj._py = copy.deepcopy(self._py)
            obj._n = self._n
            obj._num_lanes = self._num_lanes
            obj._total_queue_nodes = self._total_queue_nodes
            obj._last_latency_us = self._last_latency_us
            obj._last_makespan_us = self._last_makespan_us
            obj.forward_count = self.forward_count
            obj.backward_count = self.backward_count
            obj.owners = obj._py.owners
            return obj
        self._check_handle()
        new_h = self._lib.r2_inc_l0_clone(self._handle)
        if not new_h:
            raise RuntimeError("native r2_inc_l0_clone failed")
        obj = self.__class__.__new__(self.__class__)
        obj.graph = self.graph
        obj.base = self.base
        obj._path = self._path
        obj._lib = self._lib
        obj._handle = new_h
        obj._py = None
        obj._n = self._n
        obj._num_lanes = self._num_lanes
        obj._total_queue_nodes = self._total_queue_nodes
        obj._last_latency_us = self._last_latency_us
        obj._last_makespan_us = self._last_makespan_us
        obj.forward_count = self.forward_count
        obj.backward_count = self.backward_count
        obj.owners = self.owners
        return obj

    @property
    def latency_us(self):
        if self._py is not None:
            return self._py.latency_us
        self._check_handle()
        return self._last_latency_us

    @property
    def makespan_us(self):
        if self._py is not None:
            return _py_makespan_us(self._py)
        self._check_handle()
        return self._last_makespan_us

    def get_times(self):
        if self._py is not None:
            return (
                list(self._py.start),
                list(self._py.end),
                list(self._py.finish),
                list(self._py.tail),
                list(self._py.parent),
            )
        self._check_handle()
        n = self._n
        s_buf = (D * n)()
        e_buf = (D * n)()
        f_buf = (D * n)()
        t_buf = (D * n)()
        p_buf = (I * n)()
        rc = self._lib.r2_inc_l0_get_times(self._handle, s_buf, e_buf, f_buf, t_buf, p_buf)
        if rc != R2_INC_L0_OK:
            raise RuntimeError(f"native r2_inc_l0_get_times failed ({rc})")
        return list(s_buf), list(e_buf), list(f_buf), list(t_buf), list(p_buf)

    def get_slacks(self):
        if self._py is not None:
            mx = _py_makespan_us(self._py)
            ls = [mx - t for t in self._py.tail]
            sl = [l - s for l, s in zip(ls, self._py.start)]
            return ls, sl
        self._check_handle()
        n = self._n
        ls_buf = (D * n)()
        sl_buf = (D * n)()
        rc = self._lib.r2_inc_l0_get_slacks(self._handle, ls_buf, sl_buf)
        if rc != R2_INC_L0_OK:
            raise RuntimeError(f"native r2_inc_l0_get_slacks failed ({rc})")
        return list(ls_buf), list(sl_buf)

    @property
    def start(self):
        if self._py is not None:
            return self._py.start
        self._check_handle()
        buf = (D * self._n)()
        self._lib.r2_inc_l0_get_times(self._handle, buf, None, None, None, None)
        return list(buf)

    @property
    def end(self):
        if self._py is not None:
            return self._py.end
        self._check_handle()
        buf = (D * self._n)()
        self._lib.r2_inc_l0_get_times(self._handle, None, buf, None, None, None)
        return list(buf)

    @property
    def finish(self):
        if self._py is not None:
            return self._py.finish
        self._check_handle()
        buf = (D * self._n)()
        self._lib.r2_inc_l0_get_times(self._handle, None, None, buf, None, None)
        return list(buf)

    @property
    def tail(self):
        if self._py is not None:
            return self._py.tail
        self._check_handle()
        buf = (D * self._n)()
        self._lib.r2_inc_l0_get_times(self._handle, None, None, None, buf, None)
        return list(buf)

    @property
    def parent(self):
        if self._py is not None:
            return self._py.parent
        self._check_handle()
        buf = (I * self._n)()
        self._lib.r2_inc_l0_get_times(self._handle, None, None, None, None, buf)
        return list(buf)

    @property
    def order(self):
        if self._py is not None:
            return self._py.order
        self._check_handle()
        buf = (I * self._n)()
        rc = self._lib.r2_inc_l0_get_order(self._handle, buf)
        if rc != R2_INC_L0_OK:
            raise RuntimeError(f"native r2_inc_l0_get_order failed ({rc})")
        return list(buf)

    @property
    def queues(self):
        if self._py is not None:
            return self._py.queues
        self._check_handle()
        off = (I * (self._num_lanes + 1))()
        nodes = (I * self._total_queue_nodes)() if self._total_queue_nodes > 0 else None
        rc = self._lib.r2_inc_l0_get_queues(self._handle, off, nodes)
        if rc != R2_INC_L0_OK:
            raise RuntimeError(f"native r2_inc_l0_get_queues failed ({rc})")
        flat = list(nodes) if nodes is not None else []
        return [flat[off[l] : off[l + 1]] for l in range(self._num_lanes)]

    def latest_start(self, u):
        if self._py is not None:
            return self._py.latest_start(u)
        ls, _ = self.get_slacks()
        return ls[u]

    def slack(self, u):
        if self._py is not None:
            return self._py.slack(u)
        _, sl = self.get_slacks()
        return sl[u]

    def plan(self):
        if self._py is not None and hasattr(self._py, "plan"):
            return self._py.plan()
        if self.base is None:
            raise ValueError("plan() unavailable on standalone DAG instance")
        return replace(self.base, lanes=tuple(map(tuple, self.queues)), source_sha256=None)

    def swap(self, lane, i):
        if self._py is not None:
            res = self._py.swap(lane, i)
            self.forward_count = res["forward_nodes"]
            self.backward_count = res["backward_nodes"]
            self._last_latency_us = res["latency_us"]
            self._last_makespan_us = _py_makespan_us(self._py)
            return res
        self._check_handle()
        res = R2IncL0Result()
        rc = self._lib.r2_inc_l0_eval_delta(
            self._handle, R2_INC_L0_OP_SWAP, int(lane), int(i), 0, 0.0, ct.byref(res)
        )
        if rc == R2_INC_L0_ERR_RANGE:
            raise IndexError(i)
        if rc == R2_INC_L0_ERR_CYCLE:
            raise ValueError("FIFO cycle")
        if rc != R2_INC_L0_OK:
            raise ValueError(f"native swap failed ({rc})")
        self._last_latency_us = res.latency_us
        self._last_makespan_us = res.makespan_us
        self.forward_count = res.forward_nodes
        self.backward_count = res.backward_nodes
        return dict(
            latency_us=res.latency_us,
            topology_nodes=res.topology_nodes,
            forward_nodes=res.forward_nodes,
            backward_nodes=res.backward_nodes,
        )

    def move(self, lane, src, dst):
        if self._py is not None:
            res = _py_move(self._py, lane, src, dst)
            self.forward_count = res["forward_nodes"]
            self.backward_count = res["backward_nodes"]
            self._last_latency_us = res["latency_us"]
            self._last_makespan_us = res["makespan_us"]
            return res
        self._check_handle()
        res = R2IncL0Result()
        rc = self._lib.r2_inc_l0_eval_delta(
            self._handle, R2_INC_L0_OP_MOVE, int(lane), int(src), int(dst), 0.0, ct.byref(res)
        )
        if rc == R2_INC_L0_ERR_RANGE:
            raise IndexError((src, dst))
        if rc == R2_INC_L0_ERR_CYCLE:
            raise ValueError("FIFO cycle")
        if rc != R2_INC_L0_OK:
            raise ValueError(f"native move failed ({rc})")
        self._last_latency_us = res.latency_us
        self._last_makespan_us = res.makespan_us
        self.forward_count = res.forward_nodes
        self.backward_count = res.backward_nodes
        return dict(
            latency_us=res.latency_us,
            makespan_us=res.makespan_us,
            topology_nodes=res.topology_nodes,
            forward_nodes=res.forward_nodes,
            backward_nodes=res.backward_nodes,
        )

    def set_duration(self, node, value_us, field="service"):
        if field not in _INC_L0_FIELD_MAP:
            raise ValueError(f"unsupported timing field {field!r}")
        if self._py is not None:
            res = _py_set_duration(self._py, node, value_us, field)
            self.forward_count = res["forward_nodes"]
            self.backward_count = res["backward_nodes"]
            self._last_latency_us = res["latency_us"]
            self._last_makespan_us = res["makespan_us"]
            return res
        self._check_handle()
        fcode = _INC_L0_FIELD_MAP[field]
        res = R2IncL0Result()
        rc = self._lib.r2_inc_l0_eval_delta(
            self._handle,
            R2_INC_L0_OP_SET_DURATION,
            int(node),
            int(fcode),
            0,
            float(value_us),
            ct.byref(res),
        )
        if rc == R2_INC_L0_ERR_RANGE:
            raise IndexError(node)
        if rc != R2_INC_L0_OK:
            raise ValueError(f"native set_duration failed ({rc})")
        self._last_latency_us = res.latency_us
        self._last_makespan_us = res.makespan_us
        self.forward_count = res.forward_nodes
        self.backward_count = res.backward_nodes
        return dict(
            latency_us=res.latency_us,
            makespan_us=res.makespan_us,
            topology_nodes=res.topology_nodes,
            forward_nodes=res.forward_nodes,
            backward_nodes=res.backward_nodes,
        )

    def eval_full(self, rebuild_topo=False):
        if self._py is not None:
            res = _py_eval_full(self._py, rebuild_topo=rebuild_topo)
            self.forward_count = res["forward_nodes"]
            self.backward_count = res["backward_nodes"]
            self._last_latency_us = res["latency_us"]
            self._last_makespan_us = res["makespan_us"]
            return res
        self._check_handle()
        res = R2IncL0Result()
        rc = self._lib.r2_inc_l0_eval_full(self._handle, int(bool(rebuild_topo)), ct.byref(res))
        if rc == R2_INC_L0_ERR_CYCLE:
            raise ValueError("FIFO cycle")
        if rc != R2_INC_L0_OK:
            raise RuntimeError(f"native eval_full failed ({rc})")
        self._last_latency_us = res.latency_us
        self._last_makespan_us = res.makespan_us
        self.forward_count = res.forward_nodes
        self.backward_count = res.backward_nodes
        return dict(
            latency_us=res.latency_us,
            makespan_us=res.makespan_us,
            topology_nodes=res.topology_nodes,
            forward_nodes=res.forward_nodes,
            backward_nodes=res.backward_nodes,
        )

    def eval_batch(self, deltas, *, commit=True):
        """Evaluate a batch of `(op, arg0, arg1, arg2, value)` deltas.

        When `commit=True`, applies valid deltas sequentially (skipping cycles).
        When `commit=False`, probes each delta against the current state and rolls back.
        """
        items = list(deltas)
        m = len(items)
        if m == 0:
            return []

        if self._py is not None:
            out = []
            for item in items:
                if isinstance(item, R2IncL0Delta):
                    op, a0, a1, a2, val = item.op, item.arg0, item.arg1, item.arg2, item.value
                else:
                    op, a0, a1, a2, val = item
                saved_val = None
                saved_order_span = None
                if not commit:
                    if op == R2_INC_L0_OP_SET_DURATION and 0 <= a0 < self._n:
                        if a1 == R2_INC_L0_FIELD_SERVICE:
                            saved_val = self._py.service[a0]
                        elif a1 == R2_INC_L0_FIELD_DISPATCH:
                            saved_val = self._py.dispatch[a0]
                        elif a1 == R2_INC_L0_FIELD_NOTIFY:
                            saved_val = self._py.notify[a0]
                    elif op == R2_INC_L0_OP_SWAP and 0 <= a0 < len(self._py.queues):
                        q = self._py.queues[a0]
                        if 0 <= a1 < len(q) - 1:
                            lo = self._py.index[q[a1]]
                            hi = self._py.index[q[a1 + 1]]
                            saved_order_span = (lo, self._py.order[lo : hi + 1])
                    elif op == R2_INC_L0_OP_MOVE and 0 <= a0 < len(self._py.queues):
                        q = self._py.queues[a0]
                        if 0 <= a1 < len(q) and 0 <= a2 < len(q) and a1 != a2:
                            lo = self._py.index[q[a1 if a1 < a2 else a2]]
                            hi = self._py.index[q[a2 if a1 < a2 else a1]]
                            saved_order_span = (lo, self._py.order[lo : hi + 1])
                try:
                    if op == R2_INC_L0_OP_SWAP:
                        r = self.swap(a0, a1)
                        row = dict(
                            latency_us=r["latency_us"],
                            makespan_us=_py_makespan_us(self._py),
                            topology_nodes=r["topology_nodes"],
                            forward_nodes=r["forward_nodes"],
                            backward_nodes=r["backward_nodes"],
                            status=R2_INC_L0_OK,
                        )
                        if not commit:
                            self.swap(a0, a1)
                            if saved_order_span is not None:
                                lo, sl = saved_order_span
                                self._py.order[lo : lo + len(sl)] = sl
                                for k, v in enumerate(sl, lo):
                                    self._py.index[v] = k
                    elif op == R2_INC_L0_OP_MOVE:
                        r = self.move(a0, a1, a2)
                        row = dict(r, status=R2_INC_L0_OK)
                        if not commit and a1 != a2:
                            self.move(a0, a2, a1)
                            if saved_order_span is not None:
                                lo, sl = saved_order_span
                                self._py.order[lo : lo + len(sl)] = sl
                                for k, v in enumerate(sl, lo):
                                    self._py.index[v] = k
                    elif op == R2_INC_L0_OP_SET_DURATION:
                        r = self.set_duration(a0, val, a1)
                        row = dict(r, status=R2_INC_L0_OK)
                        if not commit:
                            self.set_duration(a0, saved_val, a1)
                    else:
                        row = dict(
                            latency_us=self.latency_us,
                            makespan_us=self.makespan_us,
                            topology_nodes=0,
                            forward_nodes=0,
                            backward_nodes=0,
                            status=R2_INC_L0_ERR_ARG,
                        )
                except IndexError:
                    row = dict(
                        latency_us=self.latency_us,
                        makespan_us=self.makespan_us,
                        topology_nodes=0,
                        forward_nodes=0,
                        backward_nodes=0,
                        status=R2_INC_L0_ERR_RANGE,
                    )
                except ValueError as exc:
                    status = R2_INC_L0_ERR_CYCLE if "cycle" in str(exc).lower() else R2_INC_L0_ERR_ARG
                    row = dict(
                        latency_us=self.latency_us,
                        makespan_us=self.makespan_us,
                        topology_nodes=0,
                        forward_nodes=0,
                        backward_nodes=0,
                        status=status,
                    )
                out.append(row)
            return out

        self._check_handle()
        in_buf = (R2IncL0Delta * m)()
        for idx, item in enumerate(items):
            if isinstance(item, R2IncL0Delta):
                in_buf[idx] = item
            else:
                op, a0, a1, a2, val = item
                in_buf[idx] = R2IncL0Delta(int(op), int(a0), int(a1), int(a2), float(val))
        out_buf = (R2IncL0Result * m)()
        rc = self._lib.r2_inc_l0_eval_batch(
            self._handle, m, in_buf, 1 if commit else 0, out_buf
        )
        if rc != R2_INC_L0_OK:
            raise RuntimeError(f"native r2_inc_l0_eval_batch failed ({rc})")
        results = []
        for idx in range(m):
            r = out_buf[idx]
            results.append(
                dict(
                    latency_us=r.latency_us,
                    makespan_us=r.makespan_us,
                    topology_nodes=r.topology_nodes,
                    forward_nodes=r.forward_nodes,
                    backward_nodes=r.backward_nodes,
                    status=r.status,
                )
            )
        if commit:
            last = out_buf[m - 1]
            self._last_latency_us = last.latency_us
            self._last_makespan_us = last.makespan_us
            self.forward_count = last.forward_nodes
            self.backward_count = last.backward_nodes
        return results
