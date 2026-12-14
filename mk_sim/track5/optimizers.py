"""Search strategies. Only the public nominal evaluator is passed to search."""
from collections import deque
from itertools import groupby
from math import exp, inf, sqrt
from random import Random
from .fitter import dot, ridge


def branch(domain,visit,complete=lambda:False):
    """Prefix CP. The finite domain already encodes ownership constraints.
    No nonzero contention bound is assumed. A leaf must pass the FIFO check.
    """
    def dfs(rows,i):
        if complete():
            return
        if i==len(rows[0]):
            visit(rows[0])
            return
        for _,children in groupby(sorted(rows,key=lambda x:x[i]),lambda x:x[i]):
            dfs(list(children),i+1)
    dfs(domain,0)


def exact(domain,score):
    best = (inf,None)
    invalid = count = 0
    def leaf(k):
        nonlocal best,invalid,count
        v = score(k)
        if v==inf:
            invalid += 1
        else:
            count += 1
            best = min(best,(v,k))
    branch(domain,leaf)
    if not count:
        raise ValueError("empty feasible domain")
    return dict(status="OPTIMAL",objective="nominal_L1_us",best_us=best[0],best=best[1],
                enumerated_leaves=count,pruned_infeasible=invalid,pruned_by_bound=0,
                remaining_nodes=0,lower_bound_us=best[0])


def distance(a,b):
    return sum(x!=y for x,y in zip(a,b))


def heft(s):
    # Choose the highest upward-rank undecided region. Each coordinate holds
    # complete legal placements including lane groups, rather than single lanes.
    current = s.domain[0]
    for pass_id in range(2):
        for dim in s.priority(current,upward=not pass_id):
            options = [k for k in s.domain if k[dim]!=current[dim]]
            options.sort(key=lambda k:distance(current,k))
            seen = set()
            placements = []
            for k in options:
                if s.done():
                    return
                if k[dim] in seen:
                    continue
                seen.add(k[dim])
                if s.screen(k):
                    r = s.l0[k]
                    placements.append((r["us"]+.01*r["spread"]+.02*max(0,r["readers"]-22),k))
            for _,k in sorted(placements):
                if s.done():
                    return
                if s.score(k)<s.score(current):
                    current = k


def beam(s):
    # DP buckets use layer decisions and quantized lane readiness. Dominance
    # is approximate. Every survivor is a complete L1-scored suffix rollout.
    states = [s.domain[0]]
    for i in range(len(states[0])):
        expanded = {}
        for state in states:
            children = {}
            for k in s.domain:
                if k[:i]==state[:i]:
                    children.setdefault(k[i],k)
            for k in children.values():
                if s.done():
                    return
                if s.score(k)==inf:
                    continue
                r = s.data[k]
                boundary = (k[i],r["ready"],r["layout"],r["peak"])
                value = (r["us"],r["us"]+.03*r["wake"],r["peak"],r["spread"])
                if boundary not in expanded or value<expanded[boundary][0]:
                    expanded[boundary] = value,k
        frontier = []
        for value,k in sorted(expanded.values()):
            if not any(all(a<=b for a,b in zip(v,value)) for v,_ in frontier):
                frontier.append((value,k))
        # Keep diversity across distinct boundary buckets even if a partial
        # suffix currently dominates a more useful split or worker placement.
        survivors = [k for v,k in frontier]
        survivors += [k for v,k in sorted(expanded.values()) if k not in survivors]
        states = survivors[:32]
        if not states:
            return


def alns(s,rng):
    current = s.domain[0]
    weights = [1.]*3
    while not s.done():
        op = rng.choices(range(3),weights)[0]
        priority = s.priority(current)
        n = max(1,round(len(current)*rng.uniform(.1,.3)))
        if op==0:
            dims = priority[:n]
        elif op==1:
            dims = rng.sample(priority,n)
        else:
            dims = priority[-min(n+1,len(priority)):]
        pool = s.remaining()
        rng.shuffle(pool)
        pool.sort(key=lambda k:sum(a!=b for i,(a,b) in enumerate(zip(k,current)) if i not in dims))
        old = s.best
        trials = []
        for k in pool[:3]:
            if s.done():
                break
            trials.append((s.score(k),k))
        if not trials:
            break
        v,k = min(trials)
        improved = v<s.score(current)
        if improved or (v<inf and rng.random()<.1):
            current = k
        weights[op] = .8*weights[op]+.2*(5 if v<old else 2 if improved else .5)


def genetic(s,rng):
    def keys():
        return tuple(rng.random() for _ in s.domain[0])
    def decode(z):
        domain = s.domain
        for i,x in enumerate(z):
            values = sorted({k[i] for k in domain})
            val = values[int(x*len(values))]
            domain = [k for k in domain if k[i]==val]
        return domain[0]
    size = min(32,max(4,s.budget//3))
    pop = [keys() for _ in range(size)]
    while not s.done():
        ranked = []
        for z in pop:
            if s.done():
                return
            k = decode(z)
            ranked.append((s.score(k),z,k))
        ranked.sort()
        elite = [z for _,z,k in ranked[:max(1,size//4)]]
        for _,z,k in ranked[:2]:
            if s.done():
                return
            local = min(s.remaining(),key=lambda x:distance(k,x))
            s.score(local)
        pop = elite+[keys() for _ in range(max(1,round(.15*size)))]
        while len(pop)<size:
            a,b = rng.choice(elite),rng.choice(ranked)[1]
            pop.append(tuple(x if rng.random()<.7 else y for x,y in zip(a,b)))


def thompson(s,rng):
    tabu = deque(maxlen=7)
    current = s.domain[0]
    X,y = [],[]
    temp = .02*s.best
    while not s.done():
        pool = s.remaining()
        rng.shuffle(pool)
        pool.sort(key=lambda k:(tuple(i for i,(a,b) in enumerate(zip(k,current)) if a!=b) in tabu,
                                distance(k,current)))
        proposals = []
        if len(X)>=4:
            L,beta = ridge(X,y,[1]*len(X),1.)
            # Draw from N(beta, sigma^2 A^-1) using L^-T.
            scale = max(.01,sqrt(sum((dot(x,beta)-t)**2 for x,t in zip(X,y))/len(y)))
            z = [rng.gauss(0,scale) for _ in beta]
            for i in reversed(range(len(z))):
                z[i] = (z[i]-sum(L[j][i]*z[j] for j in range(i+1,len(z))))/L[i][i]
            sampled = [a+b for a,b in zip(beta,z)]
        for k in pool[:min(16,len(pool)) if len(X)>=4 else 1]:
            if s.done():
                break
            r = s.screen(k)
            if r:
                x = [1,r["us"]/s.initial,r["wake"]/64,r["spread"]/s.initial,
                     r["peak"]/5e6,r["readers"]/32,r["mix"]/32,distance(s.domain[0],k)]
                proposals.append((r["us"]+(dot(x,sampled) if len(X)>=4 else 0),k,x,r["us"]))
        if s.done():
            return
        if not proposals:
            continue
        _,k,x,l0 = min(proposals)
        v = s.score(k)
        X.append(x)
        y.append(v-l0)
        if v<s.score(current) or rng.random()<exp(min(0,(s.score(current)-v)/max(temp,.0001))):
            tabu.append(tuple(i for i,(a,b) in enumerate(zip(k,current)) if a!=b))
            current = k
        temp *= .98


def search(s,algorithm,seed):
    rng = Random(seed)
    s.initial = s.score(s.domain[0])
    if algorithm=="O1":
        heft(s)
    elif algorithm=="O2":
        beam(s)
    elif algorithm=="O3":
        alns(s,rng)
    elif algorithm=="O4":
        genetic(s,rng)
    elif algorithm=="O5":
        thompson(s,rng)
    elif algorithm=="O6":
        branch(s.domain,s.score,s.done)
    else:
        raise ValueError(algorithm)
    return min(s.data,key=lambda k:s.data[k]["us"])
