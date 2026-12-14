"""Evaluation-count shootout. Search never receives hidden scenario parameters."""
from collections import Counter
from functools import lru_cache
from dataclasses import replace
from math import inf
from random import Random
from statistics import mean,median
from time import perf_counter
from . import blocks, micro, optimizers, risk
from .backend import prepare,evaluate
from .blind_guard import seal

TIERS = (("E1","E2","E3","E4"),("B1","B2","B3","B4"),
         ("B6","B7","B8","B9"),("B5","B10","B11","B12"))
NAMES = sum(TIERS,())
ALGORITHMS = tuple("O"+str(i) for i in range(1,7))
SEEDS = (11,23,37,53,71)


def source(name):
    if name in ("B2_Rich","B3_Rich"):
        from . import rich
        return rich
    return micro if name.startswith("E") else blocks


@lru_cache(None)
def competitive_domain(name):
    domain = source(name).domain(name)
    if name!="E2":
        return domain
    # At s=1 reduction and its permutations disappear. Some ordered groups
    # also collapse to identical queues. Preserve the 96-leaf oracle separately.
    legal = {}
    for k in domain:
        p = prepare(micro.decode(name,k))
        legal.setdefault((p.graph.fingerprint,p.graph.given_plan.lanes),k)
    return list(legal.values())


def certificate(name):
    domain = micro.domain(name)
    def value(k):
        try:
            return evaluate(micro.decode(name,k)).us
        except ValueError as e:
            if "cycle" not in str(e):
                raise
            return inf
    result = optimizers.exact(domain,value)
    # Independent flat enumeration, without CP visitation order or shared timings.
    brute = min((value(k),k) for k in domain)
    if abs(result["best_us"]-brute[0])>1e-6:
        raise AssertionError(name)
    result.update(domain_hash=seal(domain),exhaustive_us=brute[0],domain_size=len(domain))
    if name=="E3":
        result["ranking"] = {k[0]:{f:evaluate(micro.decode(name,k),f).us for f in ("L0","L1")}
                             for k in domain}
    return result


def describe(p,e):
    c = p.physical.candidate
    r = e.result
    ready = [r.finish_us[q[-1]] if q else 0 for q in c.lane_queues]
    cp = Counter()
    for u in r.critical_path:
        i = p.graph.tile_op[u]
        if i>=0:
            cp[c.macro.ops[i].id] += r.body_end_us[u]-r.body_start_us[u]
    return dict(us=e.us,endpoint=e.endpoint_us,peak=p.physical.peak,wake=max(p.schedule.edge_wake,default=0),
                ready=tuple(round(x/5) for x in ready),spread=max(ready)-min(ready),
                layout=c.choices[-1].layout,cp=cp,readers=max(k.active_workers for k in c.choices),
                mix=sum(k.tile_count for k in c.choices if k.role=="MIX"),
                sha=seal([p.graph.fingerprint,c.lane_queues,repr(p.costs)]))


class Search:
    def __init__(self,name,budget,wall=None):
        self.name,self.budget = name,budget
        self.domain = competitive_domain(name)
        self.data,self.l0,self.invalid = {},{},set()
        self.trace,self.hits,self.best = [],0,inf
        self.start = perf_counter()
        self.deadline = self.start+wall if wall else inf

    def remaining(self):
        return [k for k in self.domain if k not in self.data and k not in self.invalid]

    def done(self):
        return (len(self.data)>=self.budget or len(self.data)+len(self.invalid)==len(self.domain)
                or perf_counter()>=self.deadline)

    def run(self,k,fidelity):
        try:
            p = prepare(source(self.name).decode(self.name,k))
            return describe(p,evaluate(p,fidelity))
        except ValueError as e:
            if "cycle" not in str(e) and "overflow" not in str(e):
                raise
            self.invalid.add(k)
            return None

    def screen(self,k):
        if k not in self.l0:
            self.l0[k] = self.run(k,"L0")
        else:
            self.hits += 1
        return self.l0[k]

    def score(self,k):
        if k in self.data:
            self.hits += 1
            return self.data[k]["us"]
        if k in self.invalid or (self.data and self.done()):
            return inf
        row = self.run(k,"L1")
        if not row:
            return inf
        self.data[k] = row
        if row["us"]<self.best:
            self.best = row["us"]
            self.trace.append((perf_counter()-self.start,self.best,len(self.data)))
        return row["us"]

    def priority(self,k,upward=False):
        c = source(self.name).decode(self.name,k)
        ranks = Counter()
        for op,choice in reversed(list(zip(c.macro.ops,c.choices))):
            tile_us = self.data[k]["cp"].get(op.id,0)
            if upward:
                t = next(t for t in c.tiles if c.macro.ops[t.op_id]==op)
                tile_us = (t.cost.service_us if t.cost else 1)*choice.tile_count/choice.active_workers
            ranks[op.id] += tile_us
            if upward:
                for parent in op.after:
                    ranks[parent] = max(ranks[parent],ranks[op.id]+.5)
        weights = []
        for j in range(len(k)):
            alternatives = (x for x in self.domain if x[j]!=k[j])
            alt = min(alternatives,key=lambda x:optimizers.distance(k,x),default=k)
            other = source(self.name).decode(self.name,alt)
            changed = [ranks[o.id] for o,a,b in zip(c.macro.ops,c.choices,other.choices) if a!=b]
            weights.append(max(changed,default=0))
        return sorted(range(len(k)),key=lambda j:-weights[j])


def score_bank(name):
    cache = {}
    def latency(k,level):
        if (k,level) not in cache:
            p = prepare(source(name).decode(name,k))
            if name in TIERS[3]:
                costs = blocks.change(p,blocks.stress_delta(name,level))
            else:
                costs = tuple(replace(c,workers=tuple(replace(w,compute_us=w.compute_us*(1+level))
                                                      for w in c.workers)) for c in p.costs)
            cache[k,level] = evaluate(p,costs=costs).us
        return cache[k,level]
    return latency,cache


def gap(x,b):
    return 100*(x/b-1)


def shoot(args):
    name,budget,seeds,algorithms,wall = args
    tier = next(i for i,t in enumerate(TIERS,1) if name in t)
    cert = certificate(name) if tier==1 else None
    domain = competitive_domain(name)
    base = domain[0]
    stress = {"B5":4.5,"B10":4.,"B11":12.,"B12":18.}.get(name,.04)
    levels = (0,stress/2,stress) if tier==4 else (-stress,0,stress)
    latency,cache = score_bank(name)
    pool,nominals,runs = {base},{},[]
    for alg in algorithms:
        for seed in seeds if alg in ("O3","O4","O5") else seeds[:1]:
            s = Search(name,budget,wall)
            winner = optimizers.search(s,alg,seed)
            elapsed = perf_counter()-s.start
            nominals.update({k:r["us"] for k,r in s.data.items()})
            shortlist = sorted(s.data,key=lambda k:s.data[k]["us"])[:4]
            ordered = [base]+sorted(set(shortlist)-{base},key=lambda k:(optimizers.distance(k,base),k))
            pool.update(ordered)
            samples = risk.generate_scenarios(seed,levels)
            before = len(cache)
            start = perf_counter()
            def compare(b,k):
                paired = [latency(k,j)-latency(b,j) for j in samples]
                return risk.incremental_gate(nominals[b],nominals[k],paired,
                    [latency(k,stress)-latency(b,stress)],optimizers.distance(k,b))
            chosen,audit = risk.select_incumbent(ordered,compare)
            record = s.data[chosen]
            objective = compare(base,chosen)["objective_us"]
            runs.append(dict(instance=name,tier=tier,algorithm=alg,seed=seed,nominal_key=winner,
                nominal_us=s.best,selected=chosen,selected_us=record["us"],endpoint_us=record["endpoint"],
                robust_objective_us=objective,evals_robust=len(cache)-before,
                robust_ms=(perf_counter()-start)*1000,gate=audit,wall_ms=elapsed*1000,
                evals_l0=sum(bool(v) for v in s.l0.values()),evals_l1=len(s.data),
                invalid_proposals=len(s.invalid),cache_hits=s.hits,peak_workspace_bytes=record["peak"],
                max_w_phys=record["wake"],candidate_sha256=record["sha"],trace=s.trace,
                oracle_status="OPTIMAL" if cert else "POOL",search_status="OPTIMAL" if
                alg=="O6" and cert and len(s.data)+len(s.invalid)==len(domain) else "FEASIBLE"))
    # Independent reference proposals. Freeze before reading the hidden bank.
    for k in Random(53003).sample(domain,len(domain) if tier==4 else min(32,len(domain))):
        try:
            nominals.setdefault(k,latency(k,0))
            pool.add(k)
        except ValueError as e:
            if "cycle" not in str(e):
                raise
    if cert:
        pool.add(cert["best"])
    pool = sorted(pool)
    frozen = seal(pool)
    ref = cert["best_us"] if cert else min(nominals.values())
    truth = {}
    if tier==4:
        from .hidden import scenarios
        bank = scenarios(name)
        for level in set(bank):
            truth[level] = {k:latency(k,level) for k in pool}
        oracle = {level:min(scores.values()) for level,scores in truth.items()}
    for r in runs:
        r["gap_to_best_pct"] = gap(r["nominal_us"],ref)
        r["gap_to_exact_pct"] = r["gap_to_best_pct"] if cert else None
        r["robust_gap_pct"] = gap(r["selected_us"],ref)
        t = r["trace"]
        end = r["wall_ms"]/1000
        r["anytime_auc"] = sum(((t[j+1][0] if j+1<len(t) else end)-(a if j else 0))*gap(v,ref)
                               for j,(a,v,_) in enumerate(t))/end
        for prefix,k in (("",r["selected"]),("nominal_",r["nominal_key"])):
            losses = [gap(truth[z][k],oracle[z]) for z in bank] if truth else [gap(nominals[k],ref)]
            r[prefix+"true_regret_pct"] = mean(losses)
            r[prefix+"cvar_regret_pct"] = risk.cvar(losses)
    meta = dict(schema="track5_benchmark_v1",tier=tier,domain_hash=seal(domain),domain_size=len(domain),
                hidden_counts=Counter(bank) if truth else {},baseline=base,endpoint="physical_body_span",
                uncertainty="shared discrete service stress" if truth else "common compute +/-4%",
                pool=pool,pool_hash=frozen,ref_us=ref,certificate=cert,stress=stress,
                robust_and_oracle_l1=len(cache),hidden_levels={str(z):list(v.values()) for z,v in truth.items()})
    if name=="B5":
        meta["isolated_delta_us"] = stress
        meta["physical"] = [[latency(k,z) for z in (0,stress)] for k in domain]
    if name.startswith("B") and int(name[1:])>=6:
        c = source(name).decode(name,base)
        loose = prepare(replace(c,reuse=False)).physical.peak
        tight = max(int(.6*loose),max((x.size for x in c.macro.tensors),default=0))
        fresh = prepare(replace(c,reuse=False,workspace_limit=loose))
        reused = prepare(replace(c,reuse=True,workspace_limit=tight))
        meta["workspace"] = dict(loose=loose,tight=tight,reused=reused.physical.peak,
            loose_us=evaluate(fresh).us,tight_us=evaluate(reused).us)
    return name,meta,runs


def leaderboard(runs):
    table = []
    for a in sorted({r["algorithm"] for r in runs}):
        rows = [r for r in runs if r["algorithm"]==a]
        def values(field,tier=None):
            return [r[field] for r in rows if tier is None or r["tier"]==tier]
        def avg(x):
            return mean(x) if x else None
        table.append(dict(algorithm=a,mean_gap_pct=avg(values("gap_to_best_pct")),
            exact_gap_pct=avg(values("gap_to_best_pct",1)),max_exact_pct=max(values("gap_to_best_pct",1),default=None),
            tier2_pct=avg(values("gap_to_best_pct",2)),tier3_pct=avg(values("gap_to_best_pct",3)),
            wall_ms=avg(values("wall_ms")),evals=avg(values("evals_l1")),
            B5_true_pct=avg([r["true_regret_pct"] for r in rows if r["instance"]=="B5"]),
            tier4_true_pct=avg(values("true_regret_pct",4)),tier4_tail_pct=avg(values("cvar_regret_pct",4))))
    return sorted(table,key=lambda x:x["mean_gap_pct"])


def markdown(report):
    table = report["leaderboard"]
    lines = ["# Track 5 Stage A","", "Mean nominal L1 gaps use exact E or best observed B latency. "
             "Wall time is search only, per run. Regret uses gated selections and a frozen synthetic pool.",
             "", "| "+" | ".join(table[0])+" |","|"+"---|"*len(table[0])]
    for r in table:
        lines.append("| "+" | ".join(f"{x:.4f}" if isinstance(x,float) else str(x) for x in r.values())+" |")
    lines.extend(["","## Per-instance nominal gap (%)","","| instance | "+" | ".join(r["algorithm"] for r in table)+" |",
                  "|"+"---|"*(1+len(table))])
    for n in report["instances"]:
        values = [mean(x["gap_to_best_pct"] for x in report["runs"] if x["algorithm"]==r["algorithm"]
                       and x["instance"]==n) for r in table]
        lines.append("| "+n+" | "+" | ".join(f"{v:.4f}" for v in values)+" |")
    return "\n".join(lines)+"\n"
