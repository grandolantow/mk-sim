"""Finite W8 joint placement domains. All assignments undergo the regular compiler."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product
import json
from statistics import mean
from time import perf_counter
import subprocess
import sys

from . import benchmark, blocks, optimizers
from .backend import evaluate, prepare
from .blind_guard import OUT, seal

NAMES = ("B2_Rich","B3_Rich")
SIZES = {"B2_Rich":(4,6,3,2,2,4,2),"B3_Rich":(3,3,2,3,2,4,5,2)}
FIELDS = {"B2_Rich":("qkv","partition","output","fgb","priority","vector_group","gb_rotation"),
          "B3_Rich":("qb","kv","qa","output","priority","partition","combine_shift","indexer_group")}


def domain(name):
    return list(product(*map(range,SIZES[name])))


def place(c,groups,first=None):
    """Regenerate queues in one globally consistent linear extension."""
    lanes = [[] for _ in range(96)]
    choices = list(c.choices)
    indices = list(range(len(c.tiles)))
    if first:
        indices.sort(key=lambda u:first.get(c.macro.ops[c.tiles[u].op_id].id,2))
    original = {}
    for lane,queue in enumerate(c.lane_queues):
        for u in queue:
            original.setdefault(u,lane)
    for i,op in enumerate(c.macro.ops):
        if op.id in groups:
            choices[i] = replace(choices[i],active_workers=min(choices[i].tile_count,len(groups[op.id])))
    for u in indices:
        t = c.tiles[u]
        group = groups.get(c.macro.ops[t.op_id].id)
        lane = group[t.local_id%len(group)] if group else original[u]
        lanes[lane].append(u)
        if t.role=="MIX":
            for side in (32+2*lane,33+2*lane):
                lanes[side].append(u)
    return replace(c,choices=tuple(choices),lane_queues=tuple(map(tuple,lanes)))


def construction(name,key):
    """Original catalog used for the sealed blind predictions."""
    if name=="B2_Rich":
        c = blocks.decode("B2",key[:4])
        priority,vec,rotation = key[4:]
        # QKV and the small joint projection are independent after quantization.
        order = {"0.K00":0,"0.K01":1} if priority else None
        groups = {"0.K09":range(32+vec*8,40+vec*8)}
        gb = next(i for i,o in enumerate(c.macro.ops) if o.id=="0.K08")
        owners = [lane for lane,q in enumerate(c.lane_queues)
                  if any(c.tiles[u].op_id==gb for u in q)]
        groups["0.K08"] = owners[rotation:]+owners[:rotation]
        return place(c,groups,order)
    c = blocks.decode("B3",key[:5])
    partition,shift,index = key[5:]
    q,k,l = ((32,32,32),(24,8,16),(20,12,24),(16,16,16))[partition]
    groups = {"0.C04":range(q),"0.C06":range(32-k,32),"0.C12":range(32-l,32),
              "0.C08":range(16*index,16*index+16),"0.C09":range(48+index*8,56+index*8),
              "0.C15.combine":[32+(2*j+shift*4+key[4])%64 for j in range(32)]}
    return place(c,groups)


def decode(name,key):
    """Joint tiling and lane affinity. Distinguish even queue-only projections.

    Cyclic origins for each layout give independent branch tiles a different
    ordering against their peers, without changing their tensor partitions.
    """
    c = construction(name,key)
    def rotate(start,n):
        return [(start+i)%32 for i in range(n)]
    if name=="B2_Rich":
        width = (32,24,20,16,16,16)[key[1]]
        groups = {"0.K01":rotate(4*key[0],width),"0.K14":rotate(8*key[2],32)}
    else:
        q,k = ((32,32),(24,8),(20,12),(16,16))[key[5]]
        groups = {"0.C01":rotate(16*key[2],32),"0.C04":rotate(4*key[0],q),
                  "0.C06":rotate(32-k+4*key[1],k),"0.C18":rotate(8*key[3],32)}
    order = {"0.K00":0,"0.K01":1} if name=="B2_Rich" and key[4] else None
    return place(c,groups,order)


class RichSearch(benchmark.Search):
    decoder = staticmethod(decode)

    def run(self,k,fidelity):
        p = prepare(self.decoder(self.name,k))
        return benchmark.describe(p,evaluate(p,fidelity))

    def priority(self,k,upward=False):
        # Cartesian coordinates admit a direct one-coordinate neighbor.
        c = self.decoder(self.name,k)
        ranks = {}
        for i in reversed(range(len(c.choices))):
            op,choice = c.macro.ops[i],c.choices[i]
            if upward:
                t = next(t for t in c.tiles if t.op_id==i)
                ranks[op.id] = ranks.get(op.id,0)+(t.cost.service_us if t.cost else 1)*choice.tile_count/choice.active_workers
                for a in op.after:
                    ranks[a] = max(ranks.get(a,0),ranks[op.id]+.5)
            else:
                ranks[op.id] = self.data[k]["cp"].get(op.id,0)
        names = (("K01","K01 K07 K08","K14","K02 K05","K01 K02","K09","K08") if self.name==NAMES[0]
                 else ("C04","C06","C01","C18","C04 C06","C04 C06 C12","C15.combine","C08 C09"))
        return sorted(range(len(k)),key=lambda j:-sum(ranks.get("0."+n,0) for n in names[j].split()))


def enumerate_physical(name):
    hashes,values,queues = set(),[],set()
    for k in domain(name):
        p = prepare(decode(name,k))
        hashes.add(seal([p.graph.fingerprint,p.graph.given_plan.lanes]))
        queues.add(seal(p.graph.given_plan.lanes))
        values.append(evaluate(p).us)
    if len(hashes)!=len(values) or len(queues)!=len(values):
        raise ValueError((name,len(hashes),len(values)))
    return dict(distinct=len(hashes),distinct_queues=len(queues),min_us=min(values),max_us=max(values),
                values=values,physical_hash=seal(sorted(hashes)),fields=FIELDS[name],sizes=SIZES[name])


def run(name,alg,seed,wall=None,budget=256):
    s = RichSearch(name,budget,wall)
    key = optimizers.search(s,alg,seed)
    elapsed = perf_counter()-s.start
    from .blind import promote
    base = s.domain[0]
    shortlist = sorted(s.data,key=lambda k:(s.data[k]["us"],k))[:4]
    candidates = {k:prepare(decode(name,k)) for k in dict.fromkeys([base]+shortlist)}
    selected,gate = promote(candidates,base,seed)
    return dict(instance=name,algorithm=alg,seed=seed,mode="wall" if wall else "eval",
                selected=selected,selected_us=s.data[selected]["us"],vs_stock=gate["vs_stock"],
                wall_s=elapsed,key=key,us=s.best,evals_l1=len(s.data),evals_l0=len(s.l0),
                hits=s.hits,invalid=len(s.invalid),trace=s.trace,sha=s.data[key]["sha"])


def worker(name,task):
    prepare(decode(name,domain(name)[0]))
    # Warm all geometry transfers outside the timed window.
    for o in blocks.observations():
        if o.kind=="GEMM":
            blocks.calibrate(o)
    if task=="oracle":
        return enumerate_physical(name)
    alg,mode,seed = task.split("_")
    return run(name,alg,int(seed),1. if mode=="wall" else None)


def shoot(out=OUT,workers=5):
    directory = out/"rich_runs"
    directory.mkdir(parents=True,exist_ok=True)
    def execute(job):
        n,task = job
        cmd = [sys.executable,"-B","-S","-m","mk_sim.track5.rich",n,task]
        path = directory/(n+"_"+task+".json")
        with path.open("w",encoding="utf8") as f:
            subprocess.run(cmd,check=True,stdout=f)
        return json.loads(path.read_bytes())
    jobs = [(n,f"{a}_{mode}_{seed}") for mode in ("eval","wall")
            for seed in benchmark.SEEDS for a in benchmark.ALGORITHMS for n in NAMES]
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(execute,[(n,"oracle") for n in NAMES]+jobs))
    oracles = dict(zip(NAMES,results[:2]))
    rows = results[2:]
    summarize(out,oracles,rows,workers)


def summarize(out,oracles,rows,workers):
    for r in rows:
        ref = oracles[r["instance"]]["min_us"]
        r["gap_pct"] = benchmark.gap(r["us"],ref)
        r["gated_gap_pct"] = benchmark.gap(r["selected_us"],ref)
        r["gap16_pct"] = benchmark.gap(min(x[1] for x in r["trace"] if x[2]<=16),ref)
        r["calls_to_best"] = r["trace"][-1][2]
        if r["mode"]=="wall":
            r["deadline_gap_pct"] = benchmark.gap(min(x[1] for x in r["trace"] if x[0]<=1),ref)
    table = []
    md = ["# Rich W8 joint scheduling","",
          "Mean of five seeds. Gaps use exhaustive frozen L1 on the declared finite domains. "
          "Wall runs stop admitting proposals at 1 s and finish in-flight work. "
          "Both modes cap nominal L1 at 256. Search excludes calibration, robust reranking and oracle enumeration.",
          "All 2304 KDA and 4320 C8 queue arrays are distinct. Layout choices include cyclic lane affinity.","",
          "The blind reconstruction used the earlier placement catalog. Its optimum is outside this comparison.",
          "The 16-call column is an intermediate diagnostic from the same 256-call search trace.","",
          "| Instance | Algorithm | 16 gap % | Eval gap % | L1 calls | Search s | 1 s gap % | 1 s calls | Calls to best | Gated gap % |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for n in NAMES:
        for a in benchmark.ALGORITHMS:
            def avg(field,mode="eval"):
                return mean(r[field] for r in rows if (r["instance"],r["algorithm"],r["mode"])==(n,a,mode))
            vals = [avg("gap16_pct"),avg("gap_pct"),avg("evals_l1"),avg("wall_s"),avg("deadline_gap_pct","wall"),
                    avg("evals_l1","wall"),avg("calls_to_best"),avg("gated_gap_pct")]
            fields = ("gap16_pct","gap_pct","l1","seconds","wall_gap_pct","wall_l1","calls_to_best","gated_gap_pct")
            table.append(dict(instance=n,algorithm=a,**dict(zip(fields,vals))))
            md.append(f"| {n} | {a} | "+" | ".join(f"{v:.5f}" for v in vals)+" |")
    for n,o in oracles.items():
        md.append(f"\n{n} spans {o['min_us']:.6f} to {o['max_us']:.6f} µs across {o['distinct_queues']} queues.")
    report = dict(schema="track5_rich_v1",workers=workers,oracles=oracles,runs=rows,leaderboard=table)
    (out/"large_space_shootout.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    (out/"large_space_shootout.md").write_text("\n".join(md)+"\n")
    print("\n".join(md))


if __name__=="__main__":
    print(json.dumps(worker(*sys.argv[1:]),allow_nan=False))
