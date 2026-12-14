"""Static proofs precede ASCII plan export. No silicon promotion here."""
from mk_sim.v6.evidence import digest
from mk_sim.v6.frontends import planner
from mk_sim.v6.validation import p9b_guard
from .evidence import PLAN
from .search import differences


def invariants(graph, candidate, comm):
    original = graph.given_plan
    if candidate.fingerprint != original.fingerprint or candidate.cube != original.cube:
        raise ValueError("graph mismatch")
    n = len(graph.tile_op)
    if original.owners(n) != candidate.owners(n):
        raise ValueError("Tier-1A owner or MIX mismatch")
    for a,b in zip(original.lanes,candidate.lanes,strict=True):
        if [u for u in a if u in comm] != [u for u in b if u in comm]:
            raise ValueError("communication order changed")


def certify(ctx, plans, timings):
    p = planner()
    results = {}
    for name,plan in plans.items():
        invariants(ctx.graph,plan,ctx.planner_problem.comm)
        results[name] = dict(plan_sha256=digest(ctx.render(plan)),ranks=[],status="DISCOVERED")
    for rank in range(8):
        problem = ctx.rank(rank) if rank else ctx.planner_problem
        checks,counts = p.direct_stage_checks(problem.ops, problem.by_op, problem.nodes,
                                              problem.lanes, fused=True)
        _,_,bindings = p.transport_contract(problem.ops,problem.by_op,problem.nodes,
                                            problem.lanes,ctx.bundle.captures[rank])
        if not checks or bindings != problem.bindings or bindings != ctx.planner_problem.bindings:
            raise ValueError(f"rank {rank} transport or direct-stage mismatch")
        for name,plan in plans.items():
            row = results[name]
            try:
                audit = problem.validate(plan.lanes)
                if len(audit)!=6 or set(audit.values())!={"PASS"}:
                    raise ValueError("incomplete static proof")
                missing = p.physical_order(plan.lanes,problem.before,checks)
                if missing:
                    raise ValueError(f"missing physical path: {missing[0].label}")
                if digest(p.render_plan(problem,plan.lanes).encode("ascii"))!=row["plan_sha256"]:
                    raise ValueError("rank render mismatch")
            except ValueError as exc:
                row["rejection"] = str(exc)
                continue
            try:
                priority = p.wave7_lane_priority(problem,plan.lanes)
            except ValueError as exc:
                row["rejection"] = "PRIORITY_POLICY_FAILED"
                row["reason"] = str(exc)
                continue
            row["ranks"].append(dict(rank=rank,audit=audit,direct_stage_checks=len(checks),
                                     stage_counts=counts,physical_order="PASS",transport="PASS",
                                     wave7_lane_priority=priority))
        del problem
    for name,row in results.items():
        if len(row["ranks"])!=8:
            continue
        contract = p9b_guard(ctx.origin,row["plan_sha256"],ctx.graph.impl.endpoint,
                             timings[name]["L1_ms"],baseline_plan_sha256=PLAN,
                             static_audit=row["ranks"][0]["audit"])
        row["rank_contract"] = contract
        if (contract["status"]=="PASS" and contract["tier"]=="A_partition"
                and contract["candidate_plan_sha256"]==row["plan_sha256"]):
            row["status"] = "STATIC_VALID"
        else:
            row["rejection"] = "TRACK1_GUARD_FAILED"
    return results


def export(ctx, writer, plans, cert):
    for name in ("best","small","generic"):
        if name not in cert or cert[name]["status"]!="STATIC_VALID":
            continue
        filename = f"candidate_track4_{name}.plan"
        data = ctx.render(plans[name])
        if digest(data)!=cert[name]["plan_sha256"]:
            raise ValueError("plan changed since certification")
        writer.write(filename,data)
        writer.write(filename.replace(".plan",".diff.json"),differences(ctx.graph.given_plan,plans[name]))
        cert[name].update(bytes=len(data),env={
            "MK_GLM53_10T_OWNER_QUEUE": filename,
            "MK_GLM53_10T_OWNER_QUEUE_SHA256":digest(data),
            "DS7_W8_ALLOW_OWNER_QUEUE":"1", "MK_GLM53_10T_CACHE_OWNER_QUEUE_SIGNATURE":"1"})
