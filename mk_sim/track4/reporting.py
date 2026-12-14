"""Timing and promotion receipts. Wall times are kept outside plan identity."""
from statistics import median
from mk_sim.v6 import engine
from mk_sim.v6.evidence import digest
from .critical import headroom
from .robustness import paired_windows
from .search import differences


def measure(ctx, plan):
    schedule = engine.compile_schedule(ctx.graph,plan)
    levels = {k:ctx.run(plan,k,schedule=schedule) for k in ("L0","L1")}
    metrics = {k+"_ms":v.rank_ms[0] for k,v in levels.items()}
    metrics.update(plan_sha256=digest(ctx.render(plan)), bytes=len(ctx.render(plan)),
                   changed_positions=len(differences(ctx.graph.given_plan,plan)))
    return metrics,levels,schedule


def baseline(ctx, writer):
    q = ctx.graph.given_plan
    data,levels,schedule = measure(ctx,q)
    data["windows"] = ctx.coupled(q)
    data["coupled_ms"] = median(w["U_critical_ms"] for w in data["windows"])
    writer.write("baseline.json",data)
    writer.write("headroom.json",headroom(ctx.graph,q,ctx.params,ctx.costs,schedule,levels))
    return data


def candidates(ctx, plans, base):
    table = {}
    for name,plan in plans.items():
        data,_,_ = measure(ctx,plan)
        for k in ("L0","L1"):
            data[k+"_delta_us"] = (data[k+"_ms"]-base[k+"_ms"])*1000
        table[name] = dict(status="DISCOVERED",**data)
    return table


def coupled(ctx,plans,table,base):
    results = {}
    cache = {}
    for name,plan in plans.items():
        key = table[name]["plan_sha256"]
        if key not in cache:
            windows = ctx.coupled(plan)
            pairs = paired_windows(base["windows"],windows)
            cache[key] = dict(plan_sha256=key, windows=pairs,
                              median_ms=median(w["U_critical_ms"] for w in windows),
                              median_delta_us=median(w["delta_us"] for w in pairs),
                              all_improve=all(w["delta_us"]<0 for w in pairs))
        results[name] = cache[key]
    return results


def manifest(ctx, table, cert, paired, robust, audits, nominee):
    states = {}
    for name,row in cert.items():
        status = row["status"]
        if (status=="STATIC_VALID" and table[name]["plan_sha256"]==robust["plan_sha256"]
                and robust["robust"] and paired[name]["all_improve"]):
            status = "MODEL_ROBUST"
            if row.get("env") and not any(a["blocked_read_attempts"] for a in audits.values()):
                status = "DEPLOYMENT_READY"
        states[name] = status
    return dict(schema_version="track4.1", inputs={k:v for k,v in ctx.receipts.items() if k!="evidence"},
                candidates=table,statuses=states,nominee=nominee, SILICON_VERIFIED=False,
                pending="paired npu-118 ABBA with token and routing parity",
                audits={k:f"audits/{k}.json" for k in audits}, silicon_timing_reads=0,
                gates=dict(static=all(cert[k]["status"]=="STATIC_VALID" for k in ("small","best")),
                           robustness=robust["robust"], coupled=paired[nominee]["all_improve"],
                           isolated=not any(a["blocked_read_attempts"] for a in audits.values()),
                           ready=states[nominee]=="DEPLOYMENT_READY"))
