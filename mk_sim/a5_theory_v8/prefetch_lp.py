"""Cold start, free terminal disposal. Bytes, milliseconds, bytes/ms."""
from fractions import Fraction as F


def exact(x):
    if isinstance(x, float):
        raise TypeError("use exact inputs")
    return F(x)


def inputs(weights, floors, bandwidth, carry):
    w, t = tuple(map(exact, weights)), tuple(map(exact, floors))
    c = (exact(carry),)*len(w) if isinstance(carry, (int,F)) else tuple(map(exact,carry))
    rate = exact(bandwidth)
    if not w or len(w) != len(t) or len(c) != len(w) or min(w+t+c) < 0 or rate <= 0:
        raise ValueError("invalid epoch geometry")
    return w,t,rate,c


def solve(weights, floors, bandwidth, carry):
    """Use spare HBM up to the carry cap. Extra paid reads can always
    be postponed to first use at equal unit price. The dual chain DP
    selects priced intervals, paying for inventory crossing each entry.
    Strong duality is checked independently, including variable caps.
    """
    w,t,r,c = inputs(weights,floors,bandwidth,carry)
    stock = F(0)
    primal = []
    scores = {0:F(0)}
    parents = []
    for i, demand in enumerate(w):
        duration = max(t[i], (demand-stock)/r)
        next_stock = min(c[i], stock+duration*r-demand)
        primal.append((duration, max(F(0),demand+next_stock-stock), next_stock))
        stock = next_stock
        step = {}
        for z in (0,1):
            step[z] = max((value + z*(demand/r-t[i]) - (c[i-1]/r if i and z>prev else 0),prev)
                          for prev,value in scores.items())
        parents.append([step[z][1] for z in (0,1)])
        scores = {z:v for z,(v,_) in step.items()}
    z = max(scores,key=scores.get)
    path = []
    for row in reversed(parents):
        path.append(z)
        z = row[z]
    price = [F(x)/r for x in reversed(path)]
    dual = [(p,p,1-r*p,max(F(0),q-p)) for p,q in zip(price,price[1:]+[F(0)])]
    result = dict(primal=primal, dual=dual, lower_ms=sum(x[0] for x in primal))
    verify(w,t,r,c,result)
    return result


def verify(weights, floors, bandwidth, carry, result):
    """Rows are b+Sprev-S >= W, r*tau-b >= 0, tau >= T, -S >= -C.
    Check the three columns b,tau,S and both objectives without the DP.
    """
    w,t,r,c = inputs(weights,floors,bandwidth,carry)
    dual = [tuple(map(exact,row)) for row in result["dual"]]
    prev = primal = objective = F(0)
    for i,(row,y,weight) in enumerate(zip(result["primal"],dual,w,strict=True)):
        tau,b,s = map(exact,row)
        if min(tau,b,s) < 0 or s>c[i] or prev+b-s<weight or tau<t[i] or r*tau<b:
            raise ValueError("primal infeasible")
        flow,bus,floor,cap = y
        nxt = dual[i+1][0] if i+1<len(w) else 0
        if min(y)<0 or flow>bus or r*bus+floor>1 or nxt-flow>cap:
            raise ValueError("dual infeasible")
        objective += weight*flow + t[i]*floor - c[i]*cap
        primal += tau
        prev = s
    if objective != primal or objective != exact(result["lower_ms"]):
        raise ValueError("duality gap")
    return objective


def head_tail(resources):
    """Each row is (earliest start, mandatory service, remaining tail)."""
    best = F(0)
    for rows in resources.values():
        rows = [tuple(map(exact,x)) for x in rows]
        for a in {h for h,_,_ in rows}:
            service = F(0)
            for b,q in sorted(((b,q) for h,q,b in rows if h>=a),reverse=True):
                service += q
                best = max(best,a+b+service)
    return best


def pipeline(durations, edges):
    """Topologically numbered events. Offsets relative to source issue.
    Release offsets refer to last buffer use. Thresholds use kth publication.
    """
    durations = list(map(exact,durations))
    incoming = [[] for _ in durations]
    for src,dst,kind,offset in edges:
        if not 0 <= src < dst < len(durations):
            raise ValueError("non-topological edge")
        incoming[dst].append((src,kind,exact(offset)))
    starts, ends = [], []
    for i,duration in enumerate(durations):
        ready = [F(0)]
        signals, thresholds = [], set()
        if duration < 0:
            raise ValueError("negative service")
        for j,kind,x in incoming[i]:
            if x<0:
                raise ValueError("negative delay")
            if kind == "COUNTER_THRESHOLD":
                signals.append(ends[j])
                thresholds.add(x)
            elif kind in ("CHUNK_READY","BUFFER_RELEASE","ISSUE_ORDER"):
                ready.append(starts[j]+x)
            elif kind in ("COMPLETE_BEFORE_START","REMOTE_VISIBLE"):
                ready.append(ends[j]+x)
            else:
                raise ValueError(kind)
        if signals:
            k = min(thresholds)
            if len(thresholds)!=1 or k.denominator!=1 or not 1<=k<=len(signals):
                raise ValueError("invalid threshold")
            ready.append(sorted(signals)[int(k)-1])
        starts.append(max(ready))
        ends.append(starts[-1]+duration)
    return starts,ends


def pipeline_response(durations, edges, releases, injections):
    """Release constraints are absolute times. A downstream release never
    adds a second copy of an upstream delay to its incoming edge.
    """
    durations, edges = tuple(durations), tuple(edges)
    if any(not 0<=i<len(durations) or exact(x)<0 for m in (releases,injections) for i,x in m.items()):
        raise ValueError("invalid release")
    shifted = [(a+1,b+1,k,x) for a,b,k,x in edges]
    def run(offsets):
        gates = [(0,i+1,"ISSUE_ORDER",exact(releases.get(i,0))+exact(offsets.get(i,0)))
                 for i in set(releases)|set(offsets)]
        starts,ends = pipeline((0,*durations),shifted+gates)
        return starts[1:],ends[1:]
    baseline, delayed = run({}),run(injections)
    delta = [b-a for a,b in zip(baseline[1],delayed[1])]
    return dict(baseline=baseline,delayed=delayed,delta=delta)
