"""Independent physical counter expansion, after lane deduplication."""
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class CounterGroup:
    logical_id: int
    physical_id: tuple[int,int]
    producers: tuple
    lanes: tuple


@dataclass(frozen=True)
class CounterCap:
    cap: int

    def split(self, logical_id, producers, lanes):
        if self.cap<=0:
            raise ValueError("non-positive cap")
        p = tuple(sorted(set(producers)))
        w = tuple(sorted(set(lanes)))
        if not p:
            raise ValueError("missing publisher")
        return tuple(CounterGroup(logical_id,(logical_id,j//self.cap),p,w[j:j+self.cap])
                     for j in range(0,len(w),self.cap))


def charge(groups, publication_us, wake_per_lane_us, contention_us=0):
    """Serial publisher port, parallel consumer groups, pairwise writer conflicts.
    These are effective critical-path coefficients requiring calibration.
    """
    groups = tuple(groups)
    if len({g.physical_id for g in groups})!=len(groups) or min(publication_us,wake_per_lane_us,contention_us)<0:
        raise ValueError("invalid physical counter ledger")
    notifications = sum(len(g.producers) for g in groups)
    width = max((len(g.lanes) for g in groups),default=0)
    publication = notifications*publication_us
    wake = width*wake_per_lane_us
    contention = sum(len(g.producers)*(len(g.producers)-1)//2 for g in groups)*contention_us
    return dict(max_w=width,notifications=notifications,publication_us=publication,
                wake_us=wake,contention_us=contention,total_us=publication+wake+contention)


def cap11(extra=None):
    """Wave2 fitted differential vs A. Large fan-out adjustment already includes contention."""
    if extra is None:
        # Archived W12/P8 and W16/P32 populations. A had no splits here.
        extra = 0
        for w,p,n in ((12,8,1240),(16,32,233)):
            groups = CounterCap(11).split(w,range(p),range(w))
            extra += n*(sum(len(g.producers) for g in groups)-p)
    before = Fraction("-112.36")+Fraction("26.74")
    publication = extra*Fraction("341.794")/17376
    return dict(extra=extra,without_publication_us=before,publication_us=publication,
                delta_us=before+publication,grade="E")


def physical_groups(graph, plan, policy):
    """Compile directly from counter_wakes, bypassing v6 producer-set merging.
    FIFO covers a wait if all producers precede the first waiter on that lane.
    Only the earliest uncovered wait on each lane needs an external wake.
    """
    from collections import defaultdict
    owners = plan.owners(len(graph.tile_op))
    positions = [{u:i for i,u in enumerate(queue)} for queue in plan.lanes]
    waits, producers = defaultdict(set), defaultdict(set)
    for join,consumer in graph.counter_wakes:
        waits[join].add(consumer)
    for u in range(len(graph.tile_op)):
        for v in graph.successors[u]:
            if v in waits:
                producers[v].add(u)
    for join,consumers in sorted(waits.items()):
        first = {}
        for v in consumers:
            for lane in owners[v]:
                i = positions[lane][v]
                first[lane] = min(first.get(lane,i),i)
        external = [lane for lane,i in first.items()
                    if any(positions[lane].get(u,i)>=i for u in producers[join])]
        yield from policy.split(join,producers[join],external)


@dataclass(frozen=True)
class Policy:
    CAP: int
    MIN_W: int
    TIGHT_HI_W: int
    TIGHT_CAP: int
    TIGHT_MAX_PRODS: int = 17

    def cap(self,p,w):
        if w<self.MIN_W:
            return 0
        tight = ((self.TIGHT_HI_W > 0 and w >= self.TIGHT_HI_W) or
                 (self.TIGHT_MAX_PRODS > 0 and p <= self.TIGHT_MAX_PRODS))
        return self.TIGHT_CAP if tight and 0 < self.TIGHT_CAP < self.CAP else self.CAP


POLICIES = {"Policy A":Policy(16,16,40,8),"Policy A+":Policy(12,16,40,8),
            "Policy E":Policy(12,16,65,8)}


@dataclass(frozen=True)
class CounterPhysicsV2:
    """T2-A differential score in ns. Fixed service cancels across cap choices.
    Small single-publisher groups can overlap within the issue window.
    The high-contention regime charges both atomic issue and serialization.
    """
    G0: float = 16
    w0: float = 4
    tau_iss: float = 26.3
    beta_w: float = 42.3

    def ledger(self,p,g,w,*,aiv=True,line_bytes=4):
        if min(p,g,w)<1 or line_bytes not in (4,64):
            raise ValueError("invalid counter geometry")
        lanes = 2 if aiv else 1
        shared = line_bytes==4
        budget = self.G0*(lanes if p==1 else 1)
        tail = max(0,g-budget)
        issue = (g-1)/self.G0
        wake = max(0,w-self.w0)
        if p==1:
            if not aiv:
                issue *= self.w0
            wake += min(w,self.w0)/(1 if aiv else self.w0)
        contention = (g-1)*max(0,p-self.w0)*(1+int(shared))/self.G0
        return dict(publications=p*g,issue_ns=self.tau_iss*(tail+issue),
                    contention_ns=self.tau_iss*contention,wake_ns=self.beta_w*wake)

    def predict(self,p,w,cap,line_bytes=4):
        from math import ceil
        def cost(p,w,aiv):
            groups = ceil(w/cap) if cap else 1
            d = self.ledger(p,groups,ceil(w/groups),aiv=aiv,line_bytes=line_bytes)
            return d["issue_ns"]+d["wake_ns"]+d["contention_ns"]
        return (cost(p,w,True)+63/64*cost(w,p,False))/1000

    def score(self,receipt):
        from statistics import mean
        lookup = {(x["P"],x["W"],x["cap"]):x["stage_us"]["median"] for x in receipt["matrix"]}
        if len(lookup)!=64:
            raise ValueError("incomplete T2-A grid")
        rows = []
        for p,w in sorted({k[:2] for k in lookup}):
            options = (0,2,4,8)
            predicted = min(options,key=lambda c:self.predict(p,w,c))
            best = min(options,key=lambda c:lookup[p,w,c])
            rows.append(dict(P=p,W=w,selected=predicted,best=best,
                             regret_us=lookup[p,w,predicted]-lookup[p,w,best]))
        return dict(cells=rows,hits=sum(x["best"]==x["selected"] for x in rows),
                    mean_regret_us=mean(x["regret_us"] for x in rows))

    def publisher_port(self,additional,parallel_ports=1):
        if additional<0 or parallel_ports<1:
            raise ValueError("invalid publication count")
        return additional*self.tau_iss/(1000*parallel_ports)


def expand_after(graph, policy, model=CounterPhysicsV2()):
    """Mirror ApplyCounterCap on stock AFTER lists, including repeated notifications."""
    from collections import Counter, defaultdict
    from math import ceil
    nodes = graph["nodes"]
    waits = [n["wait_after"][:] for n in nodes]
    deps = [n["notify_after"][:] for n in nodes]
    init = graph["counters_after"][:]
    budget = sum(len(n["successors"]) for n in nodes)
    left = budget - sum(map(len, deps))
    if left < 0:
        raise ValueError("input exceeds edge budget")
    lanes = Counter(graph["queue_tiles"])
    first = {}
    offsets = graph["queue_offsets"]
    for lane, (start, end) in enumerate(zip(offsets, offsets[1:])):
        for tile in graph["queue_tiles"][start:end]:
            first.setdefault(tile, lane)
    readers, writers = defaultdict(list), defaultdict(dict)
    for i, node in enumerate(nodes):
        if node["id"] != i:
            raise ValueError("noncanonical tile order")
        for c in set(waits[i]):
            readers[c].append(i)
        for c, count in Counter(deps[i]).items():
            writers[c][i] = count
    free = [i for i, v in enumerate(init) if not v and i not in readers and i not in writers]
    widths = {c:sum(lanes[i] for i in row) for c,row in readers.items()}
    candidates = []
    for c, w in widths.items():
        cap = policy.cap(len(writers[c]), w)
        if 0 < cap < w and len(readers[c]) >= 2 and writers[c]:
            candidates.append((-w, sum(writers[c].values()), c, cap))
    groups = {c:1 for c in readers}
    unsplit = Counter()
    for neg, cost, c, cap in sorted(candidates):
        w = -neg
        row = sorted(readers[c], key=lambda i:(first[i], i))
        count = min(ceil(w/cap), len(row), len(free)+1, left//cost+1,
                    min(1+(768-len(deps[i]))//m for i,m in writers[c].items()))
        if count < 2:
            unsplit[f"P{len(writers[c])}/W{w}"] += 1
            continue
        bucket = acc = 0
        for j, i in enumerate(row):
            if j and bucket+1 < count and (len(row)-j == count-bucket-1 or acc*count >= w*(bucket+1)):
                bucket += 1
                clone = free.pop()
                init[clone] = init[c]
                widths[clone] = 0
                for p, mult in writers[c].items():
                    deps[p].extend([clone]*mult)
                left -= cost
            acc += lanes[i]
            if bucket:
                waits[i] = [clone if x == c else x for x in waits[i]]
                widths[c] -= lanes[i]
                widths[clone] += lanes[i]
        groups[c] += bucket

    ledger = 0
    for c,g in groups.items():
        p = len(writers[c])
        w = sum(lanes[i] for i in readers[c])
        if p and w:
            row = model.ledger(p,g,ceil(w/g),line_bytes=64)
            ledger += sum(v for k,v in row.items() if k.endswith("_ns"))
    stats = dict(physical_counters=len(widths),notify_edges=sum(map(len,deps)),
                 max_w=max(widths.values()),edge_budget=budget,remaining_edges=left,
                 unsplit=dict(unsplit),ledger_us=ledger/1000)
    return waits,deps,init,stats


def pass13_audit(model=CounterPhysicsV2()):
    from pathlib import Path
    import json
    import tarfile
    root = Path(__file__).resolve().parents[4]/"outputs"
    source, = (root/"124-118-ep16-opt-pass4").glob("*/dspark-w8-rank0-*/native-prepare/prepared-static-sync*.json")
    graph = json.loads(source.read_bytes())
    with tarfile.open(root/"124-118-ep16-opt-pass13/bundle_pull/artifact") as archive:
        name, = [x for x in archive.getnames() if "rank0-" in x and "/prepared-static-sync-" in x]
        target = json.load(archive.extractfile(name))
    result = {}
    for label,policy in POLICIES.items():
        waits,deps,init,stats = expand_after(graph,policy,model)
        if label == "Policy A":
            for i,(w,d,v,n,t) in enumerate(zip(waits,deps,init,target["nodes"],target["counters_after"],strict=True)):
                if (i,w,d,v) != (n["id"],n["wait_after"],n["notify_after"],t):
                    raise ValueError(f"Pass 13 mismatch at {i}: {w,d,v} vs {n['wait_after'],n['notify_after'],t}")
            stats["exact_nodes"] = len(init)
        result[label] = stats
        stats["delta_us"] = stats["ledger_us"] - result["Policy A"]["ledger_us"]
    return result


@dataclass(frozen=True)
class CounterPhysicsV22(CounterPhysicsV2):
    w0: float = 5
    tau_iss: float = 24.374305484
    beta_w: float = 50.779803092
    baseline_ns: tuple = (1078.621921349,56.144510093,46.471673947)

    def stage_us(self,p,w,cap):
        b,x,y = self.baseline_ns
        return (b+x*p+y*w)/1000 + self.predict(p,w,cap,4)


def cohorts(t2,t7):
    groups = {}
    for row in t2["matrix"]:
        groups.setdefault((row["P"],row["W"]),{})[row["cap"]] = row["stage_us"]["median"]
    rows = [(p,w,values) for (p,w),values in sorted(groups.items())]
    rows.extend((r["P"],r["W"],{int(k):float(v) for k,v in r["times"].items()})
                for r in t7["rows"])
    if len(rows)!=22 or sum(len(v) for _,_,v in rows)!=100:
        raise ValueError("counter cohort")
    return rows


def _least_squares(rows):
    """Small dense normal equations with partial pivoting, stdlib only."""
    n = len(rows[0][0])
    matrix = [[sum(x[i]*(x[j] if j<n else y) for x,y in rows)
               for j in range(n+1)] for i in range(n)]
    for i in range(n):
        pivot = max(range(i,n),key=lambda k:abs(matrix[k][i]))
        matrix[i],matrix[pivot] = matrix[pivot],matrix[i]
        row = matrix[i] = [x/matrix[i][i] for x in matrix[i]]
        for k in range(n):
            if k!=i:
                matrix[k] = [x-matrix[k][i]*v for x,v in zip(matrix[k],row)]
    return tuple(r[-1] for r in matrix)


def score_stages(rows,predict):
    errors,relative,regrets = [],[],[]
    for p,w,times in rows:
        predictions = {c:predict(p,w,c) for c in sorted(times)}
        selected = min(predictions,key=predictions.get)
        regrets.append(times[selected]-min(times.values()))
        for c,t in times.items():
            errors.append(abs(predictions[c]-t))
            relative.append(errors[-1]/t)
    return dict(cells=len(errors),hits=regrets.count(0),groups=len(rows),
                mae_us=sum(errors)/len(errors),mape_pct=100*sum(relative)/len(errors),
                mean_regret_us=sum(regrets)/len(rows))


def refit(rows):
    # Split by physical P,W before fitting. Keep the two runtime cohorts distinct.
    best = None
    for width in range(1,9):
        issue = CounterPhysicsV22(w0=width,tau_iss=1000,beta_w=0)
        wake = CounterPhysicsV22(w0=width,tau_iss=0,beta_w=1000)
        features = [[(c,issue.predict(p,w,c),wake.predict(p,w,c),times[c])
                     for c in sorted(times)] for p,w,times in rows]
        for step in range(1,101):
            ratio = step/100
            misses = sum(min(g,key=lambda x:ratio*x[1]+x[2])[3]!=min(v.values())
                         for g,(_,_,v) in zip(features,rows))
            if best and misses>best[0]:
                continue
            design = [([1/t,p/t,w/t,(ratio*x+y)/t],1000)
                      for (p,w,_),group in zip(rows,features) for _,x,y,t in group]
            coeff = _least_squares(design)
            error = sum((sum(a*b for a,b in zip(x,coeff))-y)**2 for x,y in design)
            if best is None or (misses,error)<best[:2]:
                best = misses,error,CounterPhysicsV22(w0=width,tau_iss=ratio*coeff[-1],
                                                      beta_w=coeff[-1],baseline_ns=coeff[:3])
    return best[2]


def leave_geometry_out(rows):
    models = {k:refit([row for row in rows if row[:2]!=k]) for k in sorted({r[:2] for r in rows})}
    return score_stages(rows,lambda p,w,c:models[p,w].stage_us(p,w,c))


def pw_bank(rows):
    """Diagnostic only. In-sample T7 delta fit with eight parallel forward banks."""
    from math import ceil
    def features(p,w,c):
        def side(p,w):
            groups = ceil(w/c) if c else 1
            width = ceil(w/groups)
            return max(0,width-8)-max(0,w-8),width-w,p*(groups-1)
        forward = side(p,w)
        combined = [x+63/64*y for x,y in zip(forward,side(w,p))]
        # Overlap credit on the exposed forward publication path.
        return combined+[forward[2]/min(8,ceil(w/c) if c else 1)]
    design = [(features(p,w,c),t-v[0]) for p,w,v in rows for c,t in v.items() if c]
    weights = _least_squares(design)
    def delta(x):
        return sum(a*b for a,b in zip(x,weights))
    baseline = {(p,w):v[0] for p,w,v in rows}
    score = score_stages(rows,lambda p,w,c:baseline[p,w]+delta(features(p,w,c)))
    return dict(score,coefficients=weights,scope="T7 in-sample diagnostic, stage medians vs cap0",
                delta_vs_0_mae_us=sum(abs(delta(x)-y) for x,y in design)/len(design))


@dataclass(frozen=True)
class CounterLayoutBucket:
    layout: str
    line_bytes: int
    beta_w_ns: float
    w0: float
    g0_banks: int
    tau_pub_ns: float
    gamma_wave_ns: float
    kappa_sat_ns: float
    provenance: str
    grade: str


PACKED_4B_V23 = CounterLayoutBucket(
    "packed", 4, 50.779803092, 5., 16, 24.374305484, 0., 0.,
    "T2-A_16x4+T7-B_6x6_isolated_packed_4B", "B_microbench")
COMPACT_64B_V23_DIAG = CounterLayoutBucket(
    "compact_cacheline", 64, 34., 0., 16, 11., 1.5, 250.,
    "T9A_P9B_8card_ProfileArm+CleanArm_in_sample", "D_diagnostic")
COMPACT_64B_V23_G0_ANCHOR = CounterLayoutBucket(
    "compact_cacheline", 64, 29.744757177, 0., 16, 6.5, 0., 240.,
    "G0_frozen_wake_anchor+T9A_CleanArm_diag", "D_diagnostic")


@dataclass(frozen=True)
class GuardedPolicy:
    base: Policy
    hi_p_min: int = 32
    hi_p_max_w: int = 32
    hi_p_max_g: int = 2

    def cap(self, p, w):
        from math import ceil
        cap = self.base.cap(p, w)
        if cap and p >= self.hi_p_min and w <= self.hi_p_max_w:
            return max(cap, ceil(w / self.hi_p_max_g))
        return cap


@dataclass(frozen=True)
class LoweredCounterDeltas:
    edge_wake_us: dict
    tile_pub_us: list
    tile_wave_us: list
    stats: dict
    groups: dict
    bucket: CounterLayoutBucket


@dataclass(frozen=True)
class CounterPhysicsV23:
    compact: CounterLayoutBucket = COMPACT_64B_V23_DIAG

    def bucket_for(self, *, line_bytes: int, layout: str | None = None):
        bucket = {4: PACKED_4B_V23, 64: self.compact}.get(line_bytes)
        if bucket is None or bucket.line_bytes != line_bytes or (
                layout is not None and layout != bucket.layout):
            raise ValueError("incompatible counter layout")
        return bucket

    def wake_us(self, w, *, line_bytes, layout=None):
        b = self.bucket_for(line_bytes=line_bytes, layout=layout)
        return b.beta_w_ns * max(0., float(w) - b.w0) / 1000

    def predict(self, p, w, cap, *, line_bytes, layout=None):
        from math import ceil
        b = self.bucket_for(line_bytes=line_bytes, layout=layout)
        if b == PACKED_4B_V23:
            return CounterPhysicsV22().predict(p, w, cap, 4)
        g = ceil(w / cap) if cap else 1
        return sum(self.channel_terms_us(p, w, g, ceil(w / g), line_bytes=line_bytes))

    def channel_terms_us(self, p, w, g, w_clone, *, line_bytes, layout=None):
        from math import ceil
        b = self.bucket_for(line_bytes=line_bytes, layout=layout)
        if min(p, w, g, w_clone) < 1 or g > w or w_clone > w:
            raise ValueError("invalid counter geometry")
        wake = self.wake_us(w_clone, line_bytes=line_bytes)
        banks = b.g0_banks
        pub = b.tau_pub_ns / 1000 * (g - 1) * (1 + max(0, p - banks) / banks)
        if p >= 2 * banks:
            pub += b.kappa_sat_ns / 1000 * (p / banks) * max(0., p / w - .5) * max(0, g - 2)
        wave = b.gamma_wave_ns / 1000 * max(0, w - ceil(w / g))
        return wake, pub, wave

    def lower_graph_deltas(self, applied_graph, policy, *, line_bytes, layout=None):
        from collections import Counter, defaultdict
        b = self.bucket_for(line_bytes=line_bytes, layout=layout)
        graph = applied_graph
        nodes = graph["nodes"]
        waits, _, _, stats = expand_after(graph, policy)
        before, after, clones = (defaultdict(set) for _ in range(3))
        readers = defaultdict(dict)
        lanes = Counter(graph["queue_tiles"])
        widths = Counter()
        for u, n in enumerate(nodes):
            for c in n["notify_before"]:
                before[c].add(u)
            for c in n["notify_after"]:
                after[c].add(u)
            for c, d in zip(n["wait_after"], waits[u], strict=True):
                clones[c].add(d)
                readers[c][u] = d
                widths[d] += lanes[u]
        active = sorted({c for n in nodes for c in n["wait_before"] if graph["counters_before"][c]})
        joins = {c: len(nodes) + j for j, c in enumerate(active)}
        pub, wave = [0.] * len(nodes), [0.] * len(nodes)
        edges, groups = {}, {}
        for c, row in readers.items():
            p, g = len(after[c]), len(clones[c])
            w = sum(widths[d] for d in clones[c])
            groups[c] = p, w, g
            terms = {d: self.channel_terms_us(p, w, g, widths[d], line_bytes=line_bytes)
                     for d in clones[c]}
            for u in after[c]:
                pub[u] += terms[c][1]
            for v, d in row.items():
                wake, _, charge = terms[d]
                wave[v] += charge
                old = nodes[v]["wait_before"]
                matches = [i for i in old if before[i] == after[c]]
                if not matches:
                    if len(old) != 1 or len(waits[v]) != 1:
                        raise ValueError("ambiguous BEFORE/AFTER counter")
                    matches = old
                for i in matches:
                    edges[joins[i], v] = wake
        return LoweredCounterDeltas(edges, pub, wave, stats, groups, b)


class CounterDelays(list):
    """Native stress scales only the original service, never the counter cost."""


def apply_to_schedule_and_costs(graph, schedule, costs, params, lowered):
    """Keep FIFO pruning. Encode visibility in v6 lane units and native microseconds."""
    from dataclasses import replace
    slope = params.provenance["wake_per_lane_us"]
    weights = list(schedule.edge_wake)
    delays = CounterDelays([-1.] * len(weights))
    delays.serial = {}
    releases = []
    for u in range(schedule.count):
        row = []
        for j in range(schedule.successors.offsets[u], schedule.successors.offsets[u+1]):
            if not weights[j]:
                continue
            v = schedule.successors.edges[j]
            dt = lowered.edge_wake_us.get((u, v))
            # G0's published decimal slope is rounded. Retain the original
            # binary slope at matching lane counts, including unsplit OFF.
            if dt is None or (lowered.bucket == COMPACT_64B_V23_G0_ANCHOR and
                              dt == lowered.bucket.beta_w_ns * weights[j] / 1000):
                dt = slope * weights[j]
            delays[j] = dt
            weights[j] = weights[j] if dt == slope * weights[j] else max(1e-20, dt / slope)
            row.append((v, weights[j]))
        releases.append(tuple(row))
    changed = list(costs)
    by_op = {}
    for u, (pub, wave) in enumerate(zip(lowered.tile_pub_us, lowered.tile_wave_us, strict=True)):
        if pub or wave:
            oid = graph.tile_op[u]
            cost = costs[oid]
            if oid not in by_op:
                by_op[oid] = list(cost.workers or (cost,) * graph.ops[oid].tiling[0])
            k = graph.tile_local[u]
            worker = by_op[oid][k]
            delays.serial[u] = worker.serial_us, pub + wave
            by_op[oid][k] = replace(worker, serial_us=worker.serial_us + (pub + wave))
    for oid, workers in by_op.items():
        # Routed windows rebuild each worker from the op-level template.
        # Preserve uniform serial increments there as well.
        template = costs[oid]
        if graph.ops[oid].family == "routed_gemm":
            serial = {worker.serial_us for worker in workers}
            if len(serial) != 1:
                raise ValueError("nonuniform routed serial costs")
            template = replace(template, serial_us=serial.pop())
        changed[oid] = replace(template, workers=tuple(workers))
    return replace(schedule, edge_wake=weights, wake_releases=tuple(releases)), tuple(changed), delays


bucket_for = CounterPhysicsV23().bucket_for
wake_us = CounterPhysicsV23().wake_us
channel_terms_us = CounterPhysicsV23().channel_terms_us
lower_graph_deltas = CounterPhysicsV23().lower_graph_deltas
