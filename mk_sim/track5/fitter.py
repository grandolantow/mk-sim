"""Evidence normalization, grouped validation and small dense weighted ridge."""
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict, replace
from itertools import combinations
from functools import lru_cache
from math import ceil, exp, fsum, hypot, log, log1p, sqrt
from random import Random
from statistics import mean, median
import json

from .blind_guard import ROOT, digest
from .backend import params


@dataclass(frozen=True)
class Observation:
    family: str
    name: str
    shape: tuple
    layout: str
    tiles: int
    tn: int
    tk: int
    us: float
    mad: float
    repetitions: int
    source: str
    kind: str = "GEMM"
    endpoint: str = "cold ABBA per layer"
    depth: int = 1
    split: int = 1

    @property
    def config(self):
        return self.layout,self.tiles,self.tn,self.tk,self.depth,self.split

    @property
    def identity(self):
        return self.name,self.config


def load_observations():
    root = ROOT/".glm53-integration/mk-dspark-118"
    files,rows,bodies,excluded = {},[],{},[]
    shapes = dict(kda_qkv=(8,24576,6144),kda_o=(8,6144,8192),c8_o=(8,6144,16384),
                  shared_gate_up=(8,8192,6144),shared_down=(8,6144,4096))
    def read(path):
        data = path.read_bytes()
        sha = digest(data)
        if sha in files.values():
            raise ValueError("duplicate source")
        files[path.relative_to(ROOT).as_posix()] = sha
        return json.loads(data),sha

    for family in ("k8","k11","k13","k14","k2v2"):
        paths = sorted(root.glob("ds7-118-"+family+"-*evidence/summary.json"))
        if not paths:
            raise FileNotFoundError(family)
        for path in paths:
            data,sha = read(path)
            if family=="k14":
                for name,v in data["variants"].items():
                    if name=="stock":
                        continue
                    if not (v["parity_pass"] and v["all_finite"] and v["chained_static_pass"]):
                        excluded.append(name)
                        continue
                    rows.append(Observation(family,"SFA",(8,2048,528),"ND",v["mix_tiles_per_layer"],
                        0,0,v["candidate_p50_us_per_layer"],0,v["pairs"],sha,"SFA",
                        "cold chain incl combine per layer",8,v["mix_tiles_per_layer"]//8))
            elif family=="k2v2":
                for tiles,v in data["results_by_cube_tiles"].items():
                    p = v["parity"]
                    if (p["ids_equal"]!=p["ids_tested"] or p["probs_max_abs"]>1e-6
                            or any(p["route_mismatched_bytes"].values())
                            or v["single_graph_eight_layer"]["status"]!="passed"):
                        excluded.append(tiles)
                        continue
                    for depth,t in v["cold_l2_abba"].items():
                        rows.append(Observation(family,"router",(8,56,6144),"ND",int(tiles),
                            0,0,t["fused_us_per_layer"],0,t["pairs"],sha,"router",
                            "cold fused chain per layer",int(depth)))
            else:
                for name,group in data.get("cases",data.get("panel_configs")).items():
                    for v in group:
                        if v["mismatched_bytes"] or not v["all_finite"] or v.get("exit_code",0):
                            excluded.append(name)
                            continue
                        t = v.get("timing",v)
                        shape = tuple(v.get("shape_m_n_k",shapes.get(name)))
                        config = v.get("config",(v.get("tn"),v.get("tk")))
                        bf = name=="lm_head"
                        tn,tk = (0,0) if bf else config
                        for arm in ("stock","candidate"):
                            stock = arm=="stock"
                            count = (v.get("stock_tile_count_hint",32) if stock else
                                     v.get("candidate_tiles",ceil(shape[1]/max(1,tn))))
                            us = t[arm+"_p50_us_per_layer"]
                            samples = t[arm+"_samples_us"]
                            mad = median(abs(x-us) for x in samples)
                            rows.append(Observation(family,name,shape,"ND" if stock else
                                ("NZ" if bf else "PanelNZ"),count or 0,0 if stock else tn,
                                0 if stock else tk,us,mad,t["pairs"],sha,"BF16" if bf else "GEMM"))
    data,sha = read(ROOT/"outputs/mk-sim-118-exp-20261212/microbench_compact/microbench_summary.json")
    for name,v in data["benchmarks"].items():
        p = v["profile"]
        bodies[name] = dict(source=sha,frames=p["frame_count"],span_us=p["body_span_median_us"],
                            workers={k:o["body_tile_median_us_med"] for k,o in p["ops_median"].items()})
    grouped = defaultdict(list)
    for o in rows:
        grouped[o.identity].append(o)
    unique = [replace(g[0],us=median(x.us for x in g),mad=median(x.mad for x in g),
                      repetitions=sum(x.repetitions for x in g)) for g in grouped.values()]
    return unique,dict(files=files,raw=Counter(x.family for x in rows),unique=Counter(x.family for x in unique),
                       raw_mxfp8=sum(x.kind=="GEMM" for x in rows),excluded=excluded,
                       m0_count=len(bodies),m0=bodies,records=list(map(asdict,rows)))


def physics(o):
    m,n,k = o.shape
    p = params().physical
    active = min(o.tiles,32)
    waves = ceil(o.tiles/active)
    if o.kind=="SFA":
        base = 8*2048*528/(active*p.single_bytes_per_us)+3*o.split
        return base,(log1p(o.split),)
    if o.kind=="router":
        return 4+2*56*6144/(active*p.single_bytes_per_us),(log(o.tiles),1/o.depth)
    cube = 2*m*n*k/o.tiles*waves/params().boundary["cube_fp8_flops_per_core_us"]
    read = n*k*33/32/min(active*p.single_bytes_per_us,p.read_bytes_per_us)
    base = 2+hypot(cube,read)+2*m*n/min(active*p.single_bytes_per_us,p.mixed_bytes_per_us)
    tn,tk = o.tn or ceil(n/o.tiles),o.tk or 512
    narrow = max(0,1-tn/128)
    panel = float(o.layout=="PanelNZ")
    return base,(log1p(waves),active/22,log1p(ceil(k/tk)),cube/base,
                 max(0,2*tn*tk/524288-1),narrow,panel,narrow*panel,log1p(read))


def dot(a,b):
    return fsum(i*j for i,j in zip(a,b,strict=True))


def cholesky(a):
    L = []
    for i,row in enumerate(a):
        l = []
        for j in range(i):
            l.append((row[j]-dot(l,L[j][:j]))/L[j][j])
        l.append(sqrt(row[i]-dot(l,l)))
        L.append(l)
    return L


def solve(L,b):
    y = []
    for i,row in enumerate(L):
        y.append((b[i]-dot(row[:i],y))/row[i])
    for i in reversed(range(len(y))):
        y[i] = (y[i]-fsum(L[j][i]*y[j] for j in range(i+1,len(y))))/L[i][i]
    return y


def ridge(X,y,w,lam):
    cols = list(zip(*X))
    A = [[fsum(a*b*t for a,b,t in zip(x,z,w)) + (lam if i==j and i else 0)
          for j,z in enumerate(cols)] for i,x in enumerate(cols)]
    L = cholesky(A)
    return L,solve(L,[fsum(a*b*t for a,b,t in zip(x,y,w)) for x in cols])


@dataclass
class Model:
    columns: list
    beta: list
    L: list
    groups: list
    noise: float
    loo: list
    df: float
    flags: list
    lam: float
    train: tuple

    def vector(self,o):
        f = physics(o)[1]
        return [1.]+[(f[j]-m)/sd for j,m,sd in self.columns]


def fit(rows,lam=1.):
    if not rows or len({(o.kind,o.endpoint) for o in rows})!=1:
        raise ValueError("incompatible or empty endpoint")
    bases,features = zip(*(physics(o) for o in rows))
    cols,active,flags = [],[],[]
    for i,f in enumerate(zip(*features)):
        m = mean(f)
        sd = sqrt(mean((x-m)**2 for x in f))
        if sd<1e-10:
            continue
        z = [(x-m)/sd for x in f]
        if any(abs(dot(x,z)/len(z))>.98 for x in active):
            flags.append(i)
            continue
        cols.append((i,m,sd))
        active.append(z)
    X = list(zip([1.]*len(rows),*active))
    y = [log(o.us/b) for o,b in zip(rows,bases)]
    weights = [1/max(.01,1.4826*o.mad/o.us)**2 for o in rows]
    w = [max(v,max(weights)/100) for v in weights]
    norm = mean(w)
    w = [v/norm for v in w]
    L,beta = ridge(X,y,w,lam)
    loo,df = [],0.
    scores = defaultdict(lambda:[0.]*len(beta))
    for o,x,t,r in zip(rows,X,w,y):
        h = t*dot(x,solve(L,x))
        df += h
        e = r-dot(x,beta)
        loo.append(e/max(1e-12,1-h))
        for j,v in enumerate(x):
            scores[o.source][j] += v*t*e
    groups = [solve(L,z) for z in scores.values()]
    return Model(cols,beta,L,groups,max(.0001,mean(e*e for e in loo)),loo,df,flags,lam,(X,y,w))


def predict(model,o):
    x = model.vector(o)
    return (physics(o)[0]*exp(dot(x,model.beta)),
            model.noise+fsum(dot(x,g)**2 for g in model.groups))


def tuned(rows):
    groups = sorted({o.source for o in rows})
    if len(groups)<2:
        return fit(rows)
    def score(lam):
        errors = []
        for group in groups:
            m = fit([o for o in rows if o.source!=group],lam)
            errors.extend(log(predict(m,o)[0]/o.us)**2 for o in rows if o.source==group)
        return fsum(errors)
    return fit(rows,min((.01,.1,1.,10.,100.),key=score))


def metrics(records):
    errors = sorted(100*abs(p-o.us)/max(.5,o.us) for o,p,_ in records)
    grouped = defaultdict(list)
    for o,p,_ in records:
        grouped[o.name].append((o,p))
    regret,order = [],[]
    for g in grouped.values():
        if len(g)<2:
            continue
        regret.append(100*(min(g,key=lambda z:z[1])[0].us/min(o.us for o,p in g)-1))
        for (a,x),(b,y) in combinations(g,2):
            if abs(a.us-b.us)>max(a.mad,b.mad,.01*min(a.us,b.us)):
                order.append((x-y)*(a.us-b.us)>0)
    def p90(a):
        return sorted(a)[ceil(.9*len(a))-1] if a else None
    rmse = sqrt(mean((o.us-p)**2 for o,p,_ in records))
    base = sqrt(mean((o.us-physics(o)[0])**2 for o,p,_ in records))
    return dict(n=len(records),median_ape_pct=median(errors),p90_ape_pct=p90(errors),
                rmse_us=rmse,baseline_us=base,improvement_pct=100*(1-rmse/base) if base else None,
                ordering_pct=100*mean(order) if order else None,pairs=len(order),
                median_regret_pct=median(regret) if regret else None,p90_regret_pct=p90(regret),
                coverage90_pct=100*mean(abs(log(o.us/p))<=1.645*sqrt(v) for o,p,v in records))


def cross_validate(rows,protocol):
    if protocol not in ("loso","loto"):
        raise ValueError(protocol)
    key = (lambda o:o.shape) if protocol=="loso" else (lambda o:o.config)
    records,folds,warnings = [],[],{}
    for group in sorted({key(o) for o in rows}):
        train = [o for o in rows if key(o)!=group]
        if not train:
            return {"status":"INSUFFICIENT_DATA"}
        m = tuned(train)
        folds.append(dict(group=group,lam=m.lam,dropped=m.flags,df=m.df))
        for o in rows:
            if key(o)==group:
                records.append((o,*predict(m,o)))
                warnings[o.identity] = (max(map(abs,m.vector(o)))>3 or
                    o.shape not in {x.shape for x in train} or o.config not in {x.config for x in train})
    return dict(pooled=metrics(records),folds=folds,uncertainty="provisional",
                families={f:metrics([r for r in records if r[0].family==f]) for f in sorted({o.family for o in rows})},
                predictions=[dict(id=o.identity,us=o.us,predicted=p,log_variance=v,
                                  extrapolation=warnings[o.identity]) for o,p,v in records])


@lru_cache(None)
def sensitivity_l1(shape,tiles,layout):
    """Paired isolated compute response. No observed timing is used."""
    from .catalog import Builder
    from .backend import evaluate
    m,n,k = shape
    us = 2*m*n*k/tiles/params().boundary["cube_fp8_flops_per_core_us"]+2
    def run(scale):
        b = Builder()
        b.task("probe",[i%32 for i in range(tiles)],us*scale,read=n*k*33//32//tiles,
               write=m*n*2//tiles,layout=layout)
        return evaluate(b.finish()).us
    base = run(1.)
    return (base-run(.9))/(.1*base)


def select_experiments(model,pool,budget=8,method="combined",sensitivity=None):
    # No label or dispersion from the unobserved pool enters acquisition.
    pool = list({o.identity:o for o in pool}.values())
    vectors = [model.vector(o) for o in pool]
    p = [predict(model,o)[0] for o in pool]
    sens = [sensitivity(o) if sensitivity else sensitivity_l1(o.shape,o.tiles,o.layout) for o in pool]
    inv = [solve(model.L,x) for x in vectors]
    gradients = []
    for i,j in combinations(range(len(pool)),2):
        if pool[i].name==pool[j].name:
            gradients.append([(p[i]*a-p[j]*b)/max(p[i],p[j]) for a,b in zip(vectors[i],vectors[j])])
    remain,chosen = list(range(len(pool))),[]
    for _ in range(min(budget,len(pool))):
        values = {}
        for i in remain:
            h = dot(vectors[i],inv[i])
            reduction = fsum(dot(g,inv[i])**2 for g in gradients)/(1+h)
            values[i] = reduction,log1p(h),sens[i]*p[i]
        maxima = [max(z) or 1 for z in zip(*values.values())]
        def score(i):
            d,info,cp = [a/b for a,b in zip(values[i],maxima)]
            return {"combined":(.6*d+.25*info+.15*cp)/(1+p[i]/100),"D":info,"CP":cp}[method]
        j = max(remain,key=score)
        chosen.append(pool[j])
        remain.remove(j)
        denom = 1+dot(vectors[j],inv[j])
        for i in remain:
            factor = dot(vectors[i],inv[j])/denom
            inv[i] = [a-factor*b for a,b in zip(inv[i],inv[j])]
    return chosen


def active(rows):
    if len(rows)<26:
        return {"status":"INSUFFICIENT_DATA"}
    result = {}
    # A disjoint, fixed test panel per seed makes curves comparable across acquisitions.
    for method in ("random","D","CP","combined"):
        curves,regrets = [],[]
        for seed in range(20):
            rng = Random(seed)
            shuffled = rng.sample(rows,len(rows))
            test,train,pool = shuffled[:9],shuffled[9:18],shuffled[18:]
            curve = []
            for step in range(9):
                m = fit(train)
                scores = metrics([(o,*predict(m,o)) for o in test])
                curve.append(scores["rmse_us"])
                if step<8:
                    x = rng.choice(pool) if method=="random" else select_experiments(m,pool,1,method)[0]
                    pool.remove(x)
                    train.append(x)
            curves.append(curve)
            regrets.append(scores["median_regret_pct"])
        result[method] = dict(curves=curves,median_us=list(map(median,zip(*curves))),
            reduction_pct={str(n):median(100*(1-c[n]/c[0]) for c in curves) for n in (5,8)},
            auc=mean(fsum(c)-.5*(c[0]+c[-1]) for c in curves),
            regret_pct=median(x for x in regrets if x is not None))
    result["auc_gain_pct"] = 100*(1-result["combined"]["auc"]/result["random"]["auc"])
    return result


def report():
    rows,inventory = load_observations()
    gemm = [o for o in rows if o.kind=="GEMM"]
    model = tuned(gemm)
    X,y,w = model.train
    diff = []
    for i,x in enumerate(X):
        L,beta = ridge(X[:i]+X[i+1:],y[:i]+y[i+1:],w[:i]+w[i+1:],model.lam)
        diff.append(abs(y[i]-dot(x,beta)-model.loo[i]))
    loso,loto = (cross_validate(gemm,key) for key in ("loso","loto"))
    curve = active(gemm)
    a,b,c = loso["pooled"],loto["pooled"],curve["combined"]
    gates = dict(F0=not inventory["excluded"],F1=len(model.beta)<=12 and max(diff)<=1e-7,
                 F2=a["median_ape_pct"]<=15 and a["p90_ape_pct"]<=30 and a["improvement_pct"]>=15
                    and a["ordering_pct"]>=75,
                 F3=b["median_ape_pct"]<=10 and b["p90_ape_pct"]<=20 and b["ordering_pct"]>=80
                    and b["median_regret_pct"]<=5 and b["p90_regret_pct"]<=12,
                 F4=c["reduction_pct"]["5"]>=20 and c["reduction_pct"]["8"]>=30
                    and curve["auc_gain_pct"]>=10 and c["regret_pct"]<=5,
                 F5="INSUFFICIENT_DATA")
    matrix = [[5.,2.,1.],[2.,4.,0.],[1.,0.,2.]]
    rhs = [3.,4.,5.]
    solution = solve(cholesky(matrix),rhs)
    residual = sqrt(fsum((dot(row,solution)-v)**2 for row,v in zip(matrix,rhs))/dot(rhs,rhs))
    gates["F1"] &= residual<=1e-9
    return dict(inventory=inventory,gemm_count=len(gemm),parameters=len(model.beta),gates=gates,
                spd_relative_residual=residual,fp8_per_core=params().boundary["cube_fp8_flops_per_core_us"],
                assumptions=["Stock arm repeats collapsed by configuration. Stock TK uses 512 as a prior.",
                    "M0 pure-body and BF16 LM head retained separately from MXFP8.",
                    "Active CP sensitivity uses paired isolated L1. Curves use a fixed disjoint test panel.",
                    "Intervals use batch sandwich plus fixed-model LOO noise. Coverage is provisional."],
                loo_max_error=max(diff),model=asdict(model),loso=loso,loto=loto,active=curve,
                small={k:dict(loto=cross_validate([o for o in rows if o.kind==k],"loto"),
                              active="INSUFFICIENT_DATA") for k in ("SFA","router")})
