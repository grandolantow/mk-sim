"""Stage A reproducible structural receipts and host-runtime diagnostics."""
from dataclasses import asdict
from math import ceil
import platform
import json
from statistics import mean,median
from time import perf_counter
from . import backend, blocks, catalog, risk
from .blind_guard import SEAL,seal


def replay(path):
    """Check the saved competition choices on the current compiler, without search."""
    from .benchmark import competitive_domain,describe,source,leaderboard
    report = json.loads(path.read_bytes())
    if report["leaderboard"]!=leaderboard(report["runs"]):
        raise ValueError("leaderboard")
    total,errors,definitions = 0,[],{}
    for name,meta in report["instances"].items():
        domain = competitive_domain(name)
        if seal(domain)!=meta["domain_hash"] or seal(meta["pool"])!=meta["pool_hash"]:
            raise ValueError("unsealed domain")
        keys = {seal(k):k for k in domain}
        cache = {}
        for r in report["runs"]:
            if r["instance"]!=name:
                continue
            if r["evals_l1"]>report["budget"]:
                raise ValueError("evaluation budget")
            for id_field,timing in (("nominal_key","nominal_us"),("selected","selected_us")):
                k = keys[seal(r[id_field])]
                if k not in cache:
                    p = backend.prepare(source(name).decode(name,k))
                    cache[k] = describe(p,backend.evaluate(p))
                if id_field=="selected" and cache[k]["sha"]!=r["candidate_sha256"]:
                    raise ValueError("schedule fingerprint")
                errors.append(abs(cache[k]["us"]-r[timing]))
        total += len(cache)
        c = source(name).decode(name,domain[0])
        definitions[name] = dict(schema="track5_benchmark_v1",id=name,tier=meta["tier"],
            legal_domains=domain,execution_contract=c.macro.execution_contract,
            macro_graph=asdict(c.macro),baseline_choices=list(map(asdict,c.choices)),
            workspace=meta.get("workspace"),oracle_mode="exact" if meta["certificate"] else "pool",
            endpoint=meta["endpoint"],domain_hash=meta["domain_hash"])
    if max(errors)>1e-6:
        raise ValueError("replay latency")
    tier4 = [r for r in report["runs"] if r["tier"]==4]
    return dict(distinct_winners=total,replayed_fields=len(errors),max_error_us=max(errors),
                instances=definitions,nominal_tail_pct=mean(r["nominal_cvar_regret_pct"] for r in tier4),
                promoted_tail_pct=mean(r["cvar_regret_pct"] for r in tier4))


def timed(fn):
    for _ in range(5):
        fn()
    samples = []
    for _ in range(30):
        start = perf_counter()
        fn()
        samples.append((perf_counter()-start)*1000)
    return {"median_ms":median(samples),"p95_ms":sorted(samples)[ceil(.95*len(samples))-1]}


def smoke():
    p = backend.prepare(catalog.k14())
    l0,l1 = (backend.evaluate(p,f) for f in ("L0","L1"))
    pg = p.physical
    return dict(L0_us=l0.us,L1_us=l1.us,endpoint_us=l1.endpoint_us,
                L2_hits=l1.result.l2_hits,read_bytes=l1.result.read_bytes,
                write_bytes=l1.result.write_bytes,partial_bytes=pg.peak,
                nonzero_w_phys=sorted(set(p.schedule.edge_wake)-{0}),
                counters=[asdict(c) for c in pg.counters],edges=len(p.graph.successors.edges),
                raw_relations=sum(map(len,pg.dependencies)),owner_occurrences=sum(map(len,p.schedule.owners)),
                keys=p.keys(),ledger_totals=dict(zip(("logical_reads","tracked_reads","anonymous_reads",
                    "writes","cache_installs"),map(sum,zip(*p.ledger)))))


def report():
    data = dict(interpreter=platform.python_version(),machine=platform.machine(),
                source=SEAL,sanitized=seal(backend.params().payload()),
                k14=smoke(),historical=risk.historical(),warmups=5,timed_samples=30)
    data["transfer"] = [dict(id=o.identity,target_us=o.us,compute_us=t,memory_floor_us=floor,status=status)
                        for o in blocks.observations() if o.kind=="GEMM"
                        for t,floor,status in [blocks.calibrate(o)]]
    for name in ("B1","B2","B3","B4"):
        c = blocks.decode(name,blocks.domain(name)[0])
        p = backend.prepare(c)
        e = backend.evaluate(p)
        data[name] = dict(tiles=len(c.tiles),edges=len(p.graph.successors.edges),
            macro=[asdict(op) for op in c.macro.ops],choices=[asdict(k) for k in c.choices],
            runtime=dict(compile_L1=timed(lambda:backend.evaluate(c)),
                         cached_L0=timed(lambda:backend.evaluate(p,"L0")),
                         cached_L1=timed(lambda:backend.evaluate(p))),
            span_us=e.us,endpoint_us=e.endpoint_us,workspace_bytes=p.physical.peak,keys=p.keys())
    return data
