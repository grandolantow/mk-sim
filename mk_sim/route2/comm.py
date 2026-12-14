"""EP16 communication graph. Coefficients are scenarios until calibrated."""
from dataclasses import dataclass, replace
from functools import cache
from math import ceil
from statistics import mean

from .counters import POLICIES

TICKETS = {"Policy E":(32,False,False),"C32 coalesced":(32,True,False),
           "C24 coalesce-fastquiet":(24,False,True),"C24 ubcoalesce":(24,True,True)}


@dataclass(frozen=True)
class CommTask:
    src: int
    dst: int
    is_remote: bool
    payload_bytes: int
    worker_id: int
    handshake_cost: float
    aiv_occupancy: int
    coalesced: bool
    fast_quiet: bool


@dataclass(frozen=True)
class Calibration:
    handshake_us: float = .15
    bytes_per_us: float = 50000
    quiet_us: float = .12
    congestion: float = .35
    coalesced_factor: float = .8
    fastquiet_factor: float = 1.0

    def updated(self, **rates):
        return replace(self, **rates)

    def __post_init__(self):
        if self.bytes_per_us<=0 or min(vars(self).values())<0:
            raise ValueError("invalid calibration")


def graph(src, payloads, workers, rates=Calibration(), coalesced=False, fast_quiet=False):
    """One source, 16 peers including self. Preserve zero-row signaling."""
    if workers not in (24,32,64) or not 0<=src<16 or len(payloads)!=16:
        raise ValueError("EP16 geometry")
    tasks = []
    for dst,size in enumerate(payloads):
        if not isinstance(size,int) or size<0:
            raise ValueError("payload")
        remote = src//8!=dst//8
        n = (2 if remote else 1) if workers==24 else workers//16
        for j in range(n):
            chunk = size*(j+1)//n-size*j//n
            tasks.append(CommTask(src,dst,remote,chunk,len(tasks),rates.handshake_us*(1+remote) if isinstance(rates,Calibration) else 0.0,
                                  1,coalesced,fast_quiet))
    return tasks


def evaluate(tasks, rates=Calibration()):
    """Ready -> copy -> quiet -> done per worker, join at the drain.
    Independent AIV lanes share a quadratic pressure term within each domain.
    """
    if isinstance(rates,CalibrationV21):
        return rates.evaluate(tasks)
    occupancy = sum(t.aiv_occupancy for t in tasks)
    if occupancy>64 or len({t.worker_id for t in tasks})!=len(tasks):
        raise ValueError("invalid AIV assignment")
    finishes = {}
    for t in tasks:
        peers = sum(u.is_remote==t.is_remote for u in tasks)
        pressure = 1+rates.congestion*((occupancy/32)**2+(peers/16)**2)
        ready = t.handshake_cost*pressure
        copied = ready+t.payload_bytes/rates.bytes_per_us*(rates.coalesced_factor if t.coalesced else 1)*pressure
        quiet = copied+rates.quiet_us*(rates.fastquiet_factor if t.fast_quiet else 1)
        finishes[t.worker_id] = (ready,copied,quiet,quiet+ready)
    return dict(drain_us=max(row[-1] for row in finishes.values()),events=finishes,aiv=occupancy)


def ticket(name, src, payloads, rates=Calibration()):
    name = {"C24 coalesced":"C24 ubcoalesce","C24 fastquiet":"C24 coalesce-fastquiet"}.get(name,name)
    workers,coalesced,fast = (32,False,False) if name in POLICIES else TICKETS[name]
    return evaluate(graph(src,payloads,workers,rates,coalesced,fast),rates)


def collision(aiv,peers):
    if min(aiv,peers)<1:
        raise ValueError("empty geometry")
    return dict(k_col=ceil(aiv/peers)*peers/aiv,balanced=aiv%peers==0,
                advice="Prefer A % P == 0 and rotate peer order")


@dataclass(frozen=True)
class CalibrationV21:
    """Grade M in-sample intra-node MTE. Remote costs require an explicit scenario."""
    intra_mte_hbm_read_coupling: float = 0.0
    inter_node: Calibration | None = None

    def phases(self,B,P,A,m):
        if B<0 or min(P,A)<1 or m not in (0,1) or abs(self.intra_mte_hbm_read_coupling)>.02:
            raise ValueError("outside scenario")
        lane = (40.633,44.292)[m]
        peer = (20.943,28.868)[m]
        transfer = B*1e-6*max(lane*P/A,peer*P**.155,2.32*peer*min(1,P/A) if A>1 else 0)
        handshake = (4.577+.665*m+(1.637+2.105*m)*(P-1)
                     +.1145*(A-1)/(1+max(0,transfer-.5*P)/3.579))
        drain = max(P-transfer,.5*P) if B else 0
        f = min(1,524288*A/max(1,B*P))
        submit = .060+.015*P+.1*(B>0)
        scale = 1+self.intra_mte_hbm_read_coupling
        return dict(put_us=(submit+(1-f)*transfer)*scale,quiet_us=(.033+f*transfer+drain)*scale,
                    control_us=(handshake-submit-.033)*scale)

    def shmem_rtt_us(self,B,P,A,m):
        return sum(self.phases(B,P,A,m).values())

    def score(self,points):
        errors,relative = [],[]
        for p in points:
            if p.implementation!="MTE_NBI":
                raise ValueError("direct copy requires separate calibration")
            error = abs(self.shmem_rtt_us(p.bytes_per_peer,p.peers,p.aiv,p.mode)-float(p.rtt_us))
            errors.append(error)
            relative.append(error/float(p.rtt_us))
        return dict(points=len(errors),mae_us=mean(errors),mape_pct=100*mean(relative),max_us=max(errors))

    def lower(self,tasks,generation=0,releases=None):
        """Asymmetric EP16 overlay. Equal stripes use measured P/A geometry.
        Unequal stripes, C24 and self copies are extrapolation scenarios.
        """
        local = [t for t in tasks if not t.is_remote and t.src!=t.dst]
        peers = len({t.dst for t in local})
        if len(tasks)>64 or len({t.worker_id for t in tasks})!=len(tasks) or len({t.src for t in tasks})!=1:
            raise ValueError("invalid source workers")
        rows = []
        for t in tasks:
            if t.is_remote:
                if self.inter_node is None:
                    raise ValueError("inter_node scenario required")
                r = self.inter_node
                put,quiet,control = t.payload_bytes/r.bytes_per_us,r.quiet_us,2*r.handshake_us
            elif t.src==t.dst:
                put,quiet,control = t.payload_bytes/165000,0,0
            else:
                b = t.payload_bytes*(len(local)//peers)
                phases = self.phases(b,peers,len(local),1)
                put,quiet,control = phases["put_us"],phases["quiet_us"],phases["control_us"]
            rows.append(Exchange(t.src,t.dst,t.worker_id,generation,t.worker_id,put,quiet,control,
                                 (releases or {}).get(t.src,0)))
        return rows

    def evaluate(self,tasks):
        events = replay(self.lower(tasks))
        return dict(drain_us=max(events.values()),events=events,aiv=len(tasks),
                    intra_node="M fit, EP16 extrapolation",inter_node="scenario")


@dataclass(frozen=True)
class Exchange:
    src: int
    dst: int
    worker: int
    generation: int
    tile: int
    put_us: float
    quiet_us: float
    ack_us: float
    release_us: float = 0
    receiver_us: float = 0

    def key(self,phase):
        pair = (self.src,self.dst) if phase=="ready" else (self.dst,self.src)
        return (*pair,self.worker,self.generation,phase)


def replay(rows,delays=None,path=None,*,traffic=None):
    """Independent worker exchanges. Each ACK consumes only its matching ready."""
    from .native_l1_bridge import mailbox_times
    rows = tuple(rows)
    keys = [r.key(p) for r in rows for p in ("ready","ack")]
    if len(set(keys))!=len(keys):
        raise ValueError("duplicate mailbox")
    return dict(zip(keys,mailbox_times(rows,delays or {},path,traffic=traffic),strict=True))


def delay_trial(mode,delta,path=None):
    """Reduced T5-C model. The two path lengths are fitted whole-chain times.
    Arrival offsets use baseline ready observations, with no phase-level fit.
    """
    if mode not in (3,4):
        raise ValueError("delay mode")
    rows,delays = [],{}
    for src in range(8):
        for dst in range(8):
            if src==dst:
                continue
            chain = (24.5 if src==0 else 26.2425) if mode==3 else 26.174
            ready = ((5.0165 if src==0 else 5.4645) if mode==3 else (5.004 if src==0 else 5.227))
            rows.append(Exchange(src,dst,dst,0,dst,ready,0,chain-ready))
            if src==0 or mode==4:
                delays[src,dst,"dispatch"] = delta
    from .native_l1_bridge import mailbox_times
    times = mailbox_times(rows,delays,path,branch=43.0985 if mode==4 else 0.)
    return dict(zip(("from0","non0","comm","joined"),times,strict=True))


def delay_score(envelope,path=None):
    from mk_sim.a5_theory_v8.measured_envelope import slope
    result = {}
    for mode,data in envelope.items():
        observed = data["response"]
        x = observed.injection_us
        trials = [delay_trial(int(mode),d,path) for d in x]
        scores = {}
        for key in trials[0]:
            y = [t[key] for t in trials]
            ref = getattr(observed,key+"_us")
            scores[key] = dict(predicted_us=y,measured_us=list(map(float,ref)),slope=float(slope(x,y)),
                               measured_slope=float(data["slopes"][key]),
                               mae_us=mean(abs(a-float(b)) for a,b in zip(y,ref,strict=True)))
        scores["knee_us"] = trials[0]["joined"]-trials[0]["comm"]
        result[mode] = scores
    return result


@cache
def frontier_v22():
    from mk_sim.a5_theory_v8.measured_envelope import hccs_frontier,t7_receipts
    points = hccs_frontier(t7_receipts()["t7d_hccs_saturation.json"])["points"]
    curves = {}
    for p in points:
        curves.setdefault((p["mode"],p["A"]),{})[p["B"]] = float(p["rtt_us"]),float(p["quiet_us"])
    return curves


def interpolate_time(curve,B):
    if B in curve:
        return curve[B]
    sizes = sorted(curve)
    for a,b in zip(sizes,sizes[1:]):
        if a<B<b:
            return tuple(x+(y-x)*(B-a)/(b-a) for x,y in zip(curve[a],curve[b]))
    return None


@dataclass(frozen=True)
class CalibrationV22(CalibrationV21):
    def endpoint(self,B,P,A,m):
        curve = frontier_v22().get((m,A),{}) if P==7 else {}
        measured = interpolate_time(curve,B)
        if measured is None:
            return dict(source="v2.1 extrapolated",**super().phases(B,P,A,m))
        rtt,quiet = measured
        # No separate submit measurement. Quiet denotes the whole local prefix.
        return dict(source="M" if B in curve else "E",put_us=0.,quiet_us=quiet,control_us=rtt-quiet)

    def phases(self,B,P,A,m):
        point = self.endpoint(B,P,A,m)
        point.pop("source")
        return point


@cache
def coupling_knots():
    from mk_sim.a5_theory_v8.measured_envelope import coupling_envelope,t7_receipts
    knots = {}
    for p in coupling_envelope(t7_receipts()["t7d_hccs_saturation.json"]):
        knots.setdefault((p.mode,p.load),[]).append(tuple(map(float,(p.logical_hbm_TBs,p.overlap,p.slowdown))))
    return knots


def hbm_slowdown(mode,load,hbm_TBs,overlap):
    """Grade E scenario between measured short and sustained anchors."""
    from math import isfinite
    if mode not in (0,1) or not isfinite(hbm_TBs) or hbm_TBs<0 or not 0<=overlap<=1:
        raise ValueError("invalid pressure scenario")
    load = {0:"quiet",1:"read",2:"duplex","50:50":"duplex"}.get(load,load)
    if load=="quiet":
        return 1.
    if load not in ("read","duplex"):
        raise ValueError("unknown traffic mix")
    h0 = 2.606602855
    x,y = 0.,0.
    for h,o,s in coupling_knots()[mode,load]:
        excess = (s-1)*max(0.,min(1.,(hbm_TBs-h0)/(h-h0)))
        if overlap<=o:
            return 1+y+(excess-y)*(overlap-x)/(o-x)
        x,y = o,excess
    return 1+y
