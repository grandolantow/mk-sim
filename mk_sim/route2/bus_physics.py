"""Grade M steady duplex calibration. Decimal GB/s, bytes and microseconds."""
from collections import OrderedDict
from dataclasses import dataclass
from statistics import mean
from functools import cache

L2 = 128<<20


@dataclass(frozen=True)
class BusPhysicsV2:
    B_R: float = 3880
    B_W: float = 3650
    b_r1: float = 165
    b_w1: float = 211
    B_dup: float = 3130

    def read_rate(self,aic_ids,aiv_ids=()):
        clusters = set(aic_ids) | {v//2 for v in aiv_ids}
        if any(not 0<=i<32 for i in clusters):
            raise ValueError("DT32 cluster")
        return min(self.B_R,self.b_r1*len(clusters))

    def write_rate(self,m):
        return min(self.B_W,self.b_w1*m,340+63*m)

    def duration(self,read,write,n,m):
        if min(read,write,n,m)<0 or (read and not n) or (write and not m):
            raise ValueError("missing active ports")
        r = read/(1000*min(self.B_R,self.b_r1*n)) if read else 0.
        w = write/(1000*self.write_rate(m)) if write else 0.
        if not (read and write):
            return r+w
        # In-sample T2-B fit. Partial occupancy increases pressure on
        # individual ports. A lone stream has no collective penalty.
        pressure = max(0,min(1,(min(n,m)-1)/7))
        share = write/(read+write)
        mixed = (read+write)/(1000*self.B_dup)
        return max(r*(1+pressure*share**2),w*(1+.2*pressure),
                   mixed*(1+.32*pressure*max(0,1-n/24)))

    def score(self,receipt):
        points = []
        for x in receipt["steady_duplex"]:
            if not x["active_AIC"] or not x["active_AIV"]:
                continue
            size = x["MiB"]<<20
            read = size*int(x["ratio"].split(":")[0])//100
            predicted = self.duration(read,size-read,x["active_AIC"],x["active_AIV"])
            actual = x["us"]["median"]
            points.append(dict(n=x["AIC"],m=x["AIV"],ratio=x["ratio"],predicted_us=predicted,
                               measured_us=actual,ape=abs(predicted/actual-1)))
        if len(points)!=40:
            raise ValueError("incomplete mixed cohort")
        return dict(points=points,mape_pct=100*mean(p["ape"] for p in points))


def physical_region(access):
    if access.tensor_id is None:
        return None
    return (access.tensor_id,access.offset,access.nbytes,access.generation)


def overlaps(a,b):
    return (a==b or (isinstance(a,tuple) and isinstance(b,tuple) and len(a)==len(b)==4
                     and a[0]==b[0] and a[3]==b[3] and a[1]<b[1]+b[2] and b[1]<a[1]+a[2]))


def is_disable_eligible(direction,*,physical_region_known=False,proven_cold_at_issue=False,
                        resident_or_dirty=None,overlapping_inflight_access=None,remaining_reads=None,
                        future_reuse_before_eviction=None,bypass_supported=False):
    return (direction=="read" and physical_region_known is True and proven_cold_at_issue is True
            and resident_or_dirty is False and overlapping_inflight_access is False
            and type(remaining_reads) is int and remaining_reads==1
            and future_reuse_before_eviction is False and bypass_supported is True)


def warm_bypass_penalty(size):
    return dict(penalty_us=9.3505 if size==64<<20 else None,anchor_B=64<<20,
                anchor_ratio=26.4265/17.076,linear_scaling_validated=False)


class DirtyL2:
    """Region LRU. A dirty eviction enqueues one writeback per displaced region."""
    def __init__(self,capacity=L2,*,v22=False):
        self.v22 = v22
        self.previous = {}
        self.last_transition_us = None
        self.capacity,self.used = capacity,0
        self.regions = OrderedDict()
        self.bursts = []
        self.warm_bypasses = []
        self.penalty_us = 0.

    def access(self,key,size,write=False,bypass=False):
        if size<=0:
            raise ValueError("empty region")
        live = key in self.regions
        self.last_transition_us = None
        if self.v22 and key is not None:
            previous = self.previous.get((key,size),"cold")
            if not write:
                self.last_transition_us = transition_time_us(size,previous,"disable" if bypass else "default")
            if write:
                for other in list(self.previous):
                    if overlaps(other[0],key):
                        del self.previous[other]
            self.previous[key,size] = "dirty_write" if write else "previous_disable" if bypass else "warm_default"
            if bypass:
                return False
        if bypass:
            if live or any(overlaps(key,k) for k in self.regions):
                anchor = warm_bypass_penalty(size if live else 0)
                self.warm_bypasses.append((key,anchor))
                self.penalty_us += anchor["penalty_us"] or 0
            return False
        if key is None or size>self.capacity:
            return False
        if live:
            old,dirty = self.regions.pop(key)
            if old!=size:
                raise ValueError("region size changed")
            self.regions[key] = (size,dirty or write)
            return True
        while self.used+size>self.capacity:
            victim,(n,dirty) = self.regions.popitem(last=False)
            self.used -= n
            if self.v22:
                self.previous.pop((victim,n),None)
            if dirty and self.last_transition_us is None:
                self.bursts.append((victim,n))
        self.used += size
        self.regions[key] = size,write
        return False

    def drain_stall_us(self,bus=BusPhysicsV2()):
        # Each burst competes with an equal-sized saturated cold read.
        count = sum(n for _,n in self.bursts)
        self.bursts.clear()
        return bus.duration(count,count,32,64)-bus.duration(count,0,32,0)


def transition(write_bytes,read_bytes,bypass=False):
    cache = DirtyL2()
    for tag,total,write in (("w",write_bytes,True),("r",read_bytes,False)):
        if not write:
            # Prior write-phase evictions were already serviced during writes.
            # Count only displacement caused by this read transition.
            cache.drain_stall_us()
        for i in range(0,total,1<<20):
            cache.access((tag,i),min(total-i,1<<20),write,bypass and not write)
    return dict(evicted_B=sum(n for _,n in cache.bursts),stall_us=cache.drain_stall_us())


@cache
def transition_table():
    from mk_sim.a5_theory_v8.measured_envelope import t7_receipts,cache_curve
    curve = cache_curve(t7_receipts()["t7a_bypass_curve.json"])
    states = dict(default="warm_default",dirty="dirty_write",disable="previous_disable",cold="cold")
    table = {d["bytes"]:{"published_us":float(d["published_us"])} for d in curve["deltas"]}
    for p in curve["points"]:
        table[p.bytes][states[p.previous],p.current] = float(p.median_us)
    return table


def transition_time_us(size,previous,policy):
    table = transition_table()
    arm = previous,policy.lower()
    if size in table:
        return table[size].get(arm)
    for a,b in zip(table,list(table)[1:]):
        if a<size<b and arm in table[a]:
            return table[a][arm]+(table[b][arm]-table[a][arm])*(size-a)/(b-a)
    return None


def experimental_dirty_transition(region,write_region,*,opt_in=False,completed=False,
                                  ordered=False,correctness_verified=False):
    if not all(x is True for x in (opt_in,completed,ordered,correctness_verified)):
        return None
    if not isinstance(region,tuple) or len(region)!=4 or None in region or region!=write_region:
        return None
    return transition_time_us(region[2],"dirty_write","disable")
