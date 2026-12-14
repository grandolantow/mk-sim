"""T8. All latencies are microseconds. Order 2 is always stored as B,A."""
from hashlib import sha256
from itertools import combinations
import json
from math import ceil
from pathlib import Path
from statistics import fmean, median

import numpy as np

ARMS = ("vf_4", "vf_8", "sp16_4", "sp16_8")
EDGES = tuple(combinations(ARMS, 2))
H = (160, 288, 416, 608, 800, 832, 960)
REPLICATION = (736,)
PROBES = ((128, "vf_4", "sp16_4"), (1024, "vf_4", "sp16_4"),
          (704, "vf_4", "vf_8"), (1024, "vf_4", "vf_8"),
          (128, "sp16_4", "sp16_8"), (1024, "sp16_4", "sp16_8"))
SLOTS = ("common_us", "sp16_tax_us", "vf_chunk_delta_us", "vf_cap8_us",
         "vf_cap8_slope_us", "sp16_cap8_us", "sp16_cap8_slope_us")
LENGTHS = tuple(sorted(set(H + REPLICATION + (128,704,1024))))
FROZEN = "holdout_predictions_frozen.json"


def encode(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, indent=2).encode()


def digest(data):
    return sha256(encode(data)).hexdigest()


def shortlist():
    from .joint_search import critical_us
    from .unified_ir import Catalog, Choice, Dimensions, HardwareCapabilityManifest, NumericalContract, Policy
    catalog = Catalog(HardwareCapabilityManifest(),NumericalContract("float32",("BF16 projection",),("BF16 residual",)))
    candidates = {"wide24":dict(cap=8,tight_cap=4,tight_hi_w=24),
                  "few4":dict(cap=8,tight_cap=4,tight_max_prods=4),
                  "sw64":dict(cap=8,sw=64), "sp8":dict(cap=4)}
    plans = {}
    for name,policy in candidates.items():
        scores,hashes = [],[]
        for s in (128,704,1024):
            sp = 8 if name=="sp8" else 1 if s<714 else 16
            c = Choice(split_k=2,split_s=sp,cap=policy["cap"],sw=policy.get("sw",128),
                       policy=Policy(**{k:v for k,v in policy.items() if k!="sw"}))
            ir = catalog.qwen_wave2(Dimensions(3584,18944,28,4,128,152064,28,s,weight_bytes=2),c)
            edges = ir.graph.successors
            hashes.append(sha256(edges.offsets.tobytes()+edges.edges.tobytes()).hexdigest())
            scores.append(critical_us(ir.l1()))
        plans[name] = dict(policy=policy, plan_hash=digest(hashes), prior_us=scores)
    return plans


def export_prior(path, lengths=LENGTHS):
    from .joint_search import wave2_predictions
    raw = wave2_predictions(lengths)
    features = {}
    for seq, times in raw["latency_us"].items():
        features[seq] = {}
        for arm, us in times.items():
            choice = raw["choices"][arm]
            s = choice["split_s"]
            features[seq][arm] = dict(seq=int(seq), arm=arm, prior_us=us,
                chunks=ceil((int(seq)-1)/64), splits=s, workers=28 if s==1 else 4*s,
                merges=0 if s==1 else 28, graph_contract_hash=digest([seq, choice, 28, 136, 8, "v2.2"]))
    data = dict(schema="route2.qwen.v2.2", layers=28, head=True, min_w=8, arms=ARMS,
                shortlist=shortlist(), prior_us=raw["latency_us"], features=features, residual_slots=dict.fromkeys(SLOTS,0))
    with Path(path).open("xb") as f:
        f.write(encode(data))
    return data


def balanced(seq, a, b, forward, reverse):
    x,y = forward
    u,v = reverse
    if not all(np.isfinite(t) and t>0 for t in (x,y,u,v)):
        raise ValueError("invalid paired means")
    return dict(seq=seq, a=a, b=b, orders=[forward,reverse], means=[(x+v)/2,(y+u)/2],
                delta=(x-y-u+v)/2, bias=(x-y+u-v)/2)


def features(seq, arm, model):
    sp = int(arm.startswith("sp"))
    cap = int(arm.endswith("_8"))
    z = (seq-704)/320
    row = [1, sp, (1-sp)*(ceil((seq-1)/64)-11), cap*(1-sp), cap*sp]
    if model != "M5":
        row.insert(4, cap*(1-sp)*max(0,z))
        row.append(cap*sp*z)
    return np.array(row, dtype=float)


class Route2ResidualCalibrator:
    def __init__(self, prior, directory, model="balanced"):
        if model not in ("balanced","M5"):
            raise ValueError(model)
        self.prior = prior
        self.path = Path(directory)/FROZEN
        self.model = model
        self.beta = None

    def fit(self, rows):
        if (self.path.exists() or self.path.with_suffix(".sha256").exists() or self.beta is not None
                or (self.path.parent/"started_C").exists() or any(self.path.parent.glob("holdout_*"))):
            raise RuntimeError("calibration closed")
        if [(r["seq"],r["a"],r["b"]) for r in rows] != list(PROBES):
            raise ValueError("exactly P1..P6 required")
        design, response, anchors = [], [], []
        for i,r in enumerate(rows):
            s,a,b = PROBES[i]
            obs = balanced(s,a,b,*r["orders"])
            p = self.prior["prior_us"][str(s)]
            x,y = (features(s,t,self.model) for t in (a,b))
            design.append((x-y)[1:])
            response.append(obs["delta"]-(p[a]-p[b]))
            if i<2:
                anchors.extend([(x,obs["means"][0]-p[a]),(y,obs["means"][1]-p[b])])
        X = np.array(design)
        if self.model=="M5":
            # Unpenalized common intercept, ridge on the four differential terms.
            slopes = np.linalg.solve(X.T@X + .001*np.eye(4), X.T@response)
        else:
            slopes = np.linalg.solve(X,response)
        offsets = [float(v-x[1:]@slopes) for x,v in anchors]
        self.beta = [median(offsets),*slopes.tolist()]
        self.anchor_range_us = [min(offsets),max(offsets)]
        return self

    def predict(self, seq):
        return {a:float(p+features(seq,a,self.model)@self.beta)
                for a,p in self.prior["prior_us"][str(seq)].items()}

    def freeze(self, identity, extra=None):
        predictions = {str(s):self.predict(s) for s in H+REPLICATION}
        obj = dict(identity=identity, primary=H, replication=REPLICATION, seed=42,
                   prior_sha256=digest(self.prior), predictor_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                   model=self.model, coefficients=self.beta, anchor_range_us=self.anchor_range_us,
                   predictions=predictions, ranking={s:sorted(p,key=p.get) for s,p in predictions.items()},
                   extra=extra)
        if self.path.exists() or (self.path.parent/"started_C").exists():
            raise RuntimeError("freeze closed")
        with self.path.open("xb") as f:
            f.write(encode(obj))
        with self.path.with_suffix(".sha256").open("x") as f:
            f.write(digest(obj))
        return self.verify(identity)

    def verify(self, identity):
        data = self.path.read_bytes()
        obj = json.loads(data)
        if (sha256(data).hexdigest()!=self.path.with_suffix(".sha256").read_text()
                or obj["identity"]!=identity or obj["prior_sha256"]!=digest(self.prior)
                or obj["predictor_sha256"]!=sha256(Path(__file__).read_bytes()).hexdigest()
                or obj["primary"]!=list(H) or obj["replication"]!=list(REPLICATION)):
            raise ValueError("freeze mismatch")
        return obj


def score(pred, rows, lengths=H):
    if sorted((r["seq"],r["a"],r["b"]) for r in rows)!=sorted(
            (s,a,b) for s in lengths for a,b in EDGES):
        raise ValueError("incomplete holdout")
    errors, signs, mape, rankings = {"cap":[],"attention":[],"diagonal":[]}, [], [], {}
    regrets = {k:[] for k in ("selected","vf_4","sp16_4","adaptive")}
    cross = {"predicted":[], "observed":[]}
    for s in lengths:
        p = pred[str(s)]
        A,y,absolute = [],[],{a:[] for a in ARMS}
        for r in (r for r in rows if r["seq"]==s):
            a,b,d = r["a"],r["b"],r["delta"]
            lo,hi = r["ci"]
            weight = 1/max(hi-lo,.01)
            A.append([(int(a==k)-int(b==k))*weight for k in ARMS[1:]])
            y.append(d*weight)
            for k,v in zip((a,b),r["means"]):
                absolute[k].append(v)
            diff = p[a]-p[b]
            kind = "cap" if a[:-1]==b[:-1] else "attention" if a[-1]==b[-1] else "diagonal"
            errors[kind].append(abs(diff-d))
            if lo>0 or hi<0:
                signs.append(diff*d>0)
            if (a,b)==("vf_4","sp16_4"):
                cross["predicted"].append((s,diff))
                if lo>0 or hi<0:
                    cross["observed"].append((s,d))
        times = dict(zip(ARMS,[0.,*np.linalg.lstsq(A,y,rcond=None)[0].tolist()]))
        rankings[str(s)] = dict(relative_us=times, order=sorted(times,key=times.get))
        for k in regrets:
            arm = min(p,key=p.get) if k=="selected" else ("vf_4" if s<714 else "sp16_4") if k=="adaptive" else k
            regrets[k].append(times[arm]-min(times.values()))
        mape.extend(abs(p[k]/fmean(v)-1)*100 for k,v in absolute.items())
    return dict(cells=len(mape), edges=len(rows), mape_pct=fmean(mape),
                diff_mae_us=fmean(sum(errors.values(),[])), mae_us={k:fmean(v) for k,v in errors.items()},
                decisive=len(signs), sign_accuracy=fmean(signs) if signs else None, rankings=rankings,
                regret_us={k:dict(mean=fmean(v),worst=max(v)) for k,v in regrets.items()},
                crossover={k:[[s,t] for (s,x),(t,y) in zip(v,v[1:]) if x*y<=0] for k,v in cross.items()})


if __name__=="__main__":
    export_prior("route2_t8_prior.json")
