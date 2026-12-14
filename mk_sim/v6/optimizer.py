"""P9-B S0 search in the original owner queues."""

from collections import defaultdict
from dataclasses import replace
from time import perf_counter

from .engine import compile_schedule, simulate, tile_costs
from .evidence import digest
from .frontends import planner


def _schedule(original, lanes, policy):
    return replace(original, lanes=tuple(map(tuple, lanes)), policy=policy, source_sha256=None)


def _a2(graph):
    lanes = [list(q) for q in graph.given_plan.lanes]
    changed = []
    for lane, queue in enumerate(lanes[:32]):
        for j in range(len(queue)):
            tile = queue[j]
            op = graph.ops[graph.tile_op[tile]]
            if op.name != "glm53_10t_li_m8_score_shards":
                continue
            pos = j
            while pos:
                previous = graph.ops[graph.tile_op[queue[pos-1]]]
                if (previous.layer != op.layer or previous.output_shapes[-1][-1:] not in ((512,), (16384,))
                        or previous.family != "gemm"):
                    break
                pos -= 1
            if pos < j:
                queue.insert(pos, queue.pop(j))
                changed.append((tile, lane, j-pos))
    if len(changed) != 304:
        raise ValueError(f"A2+ expected 304 LI Score positions, found {len(changed)}")
    return _schedule(graph.given_plan, lanes, "A2+"), changed


S0_HASHES = {
    "S0-A": "9e7462c8b22f2820bffcc14eed8d3160916ad2d8b47cae1f6a0383f90d633029",
    "S0-B": "c00df96fd2b5efd0a803faa6428287f3b738ea201e625f5933efeb42de677db4",
    "S0-A+S0-B": "edee9ad38b9d79fafa630ad58c07f5a2e249156933a873cdbcdc4caeedbeecac",
}


def scatter_after_local_topk(graph, plan=None):
    plan = plan or graph.given_plan
    lanes = [list(q) for q in plan.lanes]
    moves = []
    for queue in lanes[32:]:
        for i in range(len(queue) - 2):
            a, b, c = queue[i:i+3]
            x, y, z = (graph.tile_op[t] for t in (a, b, c))
            if (graph.ops[x].name == "rms_norm_rope_scatter" and y == z
                    and graph.ops[y].name == "glm53_10t_li_m8_local_topk"
                    and graph.ops[x].layer == graph.ops[y].layer):
                queue[i:i+3] = b, c, a
                moves.append(a)
    if len(moves) != 84:
        raise ValueError(f"expected 84 Scatter windows, got {len(moves)}")
    return _schedule(plan, lanes, "S0-A"), moves


def kv_before_qb(graph, plan=None):
    plan = plan or graph.given_plan
    lanes = [list(q) for q in plan.lanes]
    moves = []
    for queue in lanes[:32]:
        for i in range(len(queue) - 1):
            a, b = queue[i:i+2]
            qb, kv = (graph.ops[graph.tile_op[t]] for t in (a, b))
            if (qb.layer == kv.layer and qb.family == kv.family == "gemm"
                    and qb.input_shapes[0][-1:] == (2048,)
                    and qb.output_shapes[-1][-1:] == (16384,)
                    and kv.input_shapes[0][-1:] == (6144,)
                    and kv.output_shapes[-1][-1:] == (512,)):
                queue[i:i+2] = b, a
                moves.append(b)
    if len(moves) != 161:
        raise ValueError(f"expected 161 KV exchanges, got {len(moves)}")
    return _schedule(plan, lanes, "S0-B"), moves


def _controls(graph, problem):
    moved_b, moved_c = [], []
    b, c = [list(q) for q in graph.given_plan.lanes], [list(q) for q in graph.given_plan.lanes]
    for lane, queue in enumerate(graph.given_plan.lanes):
        for i, (a, x) in enumerate(zip(queue, queue[1:])):
            pa, px = problem.ops[graph.tile_op[a]], problem.ops[graph.tile_op[x]]
            if (lane < 32 and lane % 2 == 0 and pa.get("kda_role") == "qkv"
                    and px.get("kda_role") == "f_b" and pa["kda_site"] == px["kda_site"]):
                b[lane][i:i+2] = x, a
                moved_b.append(x)
            if (lane >= 32 and "w13_cube_ub_k1" in pa["op"] and "swiglu_mxfp8_packed_w8" in px["op"]
                    and graph.ops[graph.tile_op[a]].layer == graph.ops[graph.tile_op[x]].layer):
                c[lane][i:i+2] = x, a
                moved_c.append(x)
    return [(_schedule(graph.given_plan, lanes, name), moved) for lanes, name, moved in (
        (b, "B", moved_b), (c, "C", moved_c))]


def _neighbors(graph, problem, base, schedule):
    critical = set(base.critical_path)
    groups = defaultdict(list)
    covered = defaultdict(set)
    queues = graph.given_plan.lanes
    owners = schedule.owners
    positions = [{tile: i for i, tile in enumerate(q)} for q in queues]
    order = {tile: i for i, tile in enumerate(schedule.order)}
    examined = set()

    def has_reverse_constraint(a, b):
        # The applied schedule is acyclic. Any alternate path lies between
        # the two endpoints in its topological order. Ignore only the FIFO
        # edge being replaced; retain semantic edges and all counter joins.
        visited = {a}
        todo = [a]
        while todo:
            node = todo.pop()
            for child in schedule.successors[node]:
                if node == a and child == b and b not in graph.successors[a]:
                    continue
                if child == b:
                    return True
                if order[child] < order[b] and child not in visited:
                    visited.add(child)
                    todo.append(child)
        return False

    for q in queues:
        for a, b in zip(q, q[1:]):
            if (a, b) in examined:
                continue
            examined.add((a, b))
            first, second = (graph.ops[graph.tile_op[tile]] for tile in (a, b))
            if first.name == "rms_norm_rope_scatter" and "_local_topk" in second.name:
                family = "Scatter/TopK"
            elif any("reduce_hin" in op.name or "reduce_mix_sinkhorn" in op.name for op in (first, second)):
                family = "mHC"
            elif max(len(owners[a]), len(owners[b])) == 3:
                family = "MIX"
            else:
                continue
            covered[family].add((a, b))
            if a in problem.comm or b in problem.comm:
                continue
            shared = set(owners[a]) & set(owners[b])
            if any(positions[lane][b] != positions[lane][a]+1 for lane in shared):
                continue
            if has_reverse_constraint(a, b):
                continue
            swaps = tuple((lane, positions[lane][a]) for lane in sorted(shared))
            skew = base.body_start_us[b] - base.finish_us[a]
            groups[family].append((int(a in critical or b in critical), skew, swaps))
    for family, entries in groups.items():
        # Evaluate several cross-layer combinations at different intensities.
        for fraction in (0.25, 0.5, 1.0):
            lanes = [list(q) for q in queues]
            used = set()
            moves = []
            limit = max(1, int(len(entries)*fraction))
            for _, _, swaps in sorted(entries, reverse=True):
                places = {(lane, offset) for lane, pos in swaps for offset in (pos,pos+1)}
                if places & used:
                    continue
                for lane, pos in swaps:
                    lanes[lane][pos:pos+2] = lanes[lane][pos:pos+2][::-1]
                used.update(places)
                moves.append(swaps)
                if len(moves) >= limit:
                    break
            if moves:
                yield _schedule(graph.given_plan, lanes, f"{family}:{fraction:g}"), moves
    coverage = {key: {"examined": len(value), "eligible": len(groups[key])}
                for key, value in covered.items()}
    coverage["mHC_sites"] = sum("reduce_hin_norm" in op.name for op in graph.ops)
    yield coverage, None


def _aiv_readiness(graph, schedule, moves, result, wake_us, wake_per_lane=0.0):
    data_ready = dict.fromkeys((tile for tile, _, _ in moves), 0.0)
    wake_w = {(source, child): w for source, rels in enumerate(schedule.wake_releases) for child, w in rels}
    for source in range(len(graph.successors)):
        for child in graph.successors[source]:
            if child in data_ready:
                w = wake_w.get((source, child), 0)
                delay = (wake_us + wake_per_lane * w) if w else 0.0
                ready_at = result.finish_us[source] + delay
                data_ready[child] = max(data_ready[child], ready_at)
    rows = []
    for tile, _, distance in moves:
        aic, *vectors = schedule.owners[tile]
        ready = result.mix_arrivals_us[tile]
        prev = schedule.lane_predecessors[tile]
        for role, lane in enumerate(vectors, 1):
            upstream = graph.ops[graph.tile_op[prev[lane]]]
            uncertain = "reduce_mix_sinkhorn" in upstream.name or upstream.name == "dynamic_mx_quant"
            earliest_cube = max(ready[0], data_ready[tile])
            rows.append({
                "tile": tile, "layer": graph.ops[graph.tile_op[tile]].layer,
                "cube_lane": aic, "vector_lane": lane, "move_count": distance,
                "vector_predecessor": upstream.name,
                "requires_timing_check": uncertain, "vector_ready_us": ready[role],
                "cube_lane_ready_us": ready[0], "data_ready_us": data_ready[tile],
                "cube_ready_us": earliest_cube, "vector_late_us": max(0, ready[role]-earliest_cube),
            })
    return rows


def _layer_completion(graph, result):
    times = defaultdict(float)
    for tile, op in enumerate(graph.tile_op):
        if 0 <= op < len(graph.ops) and graph.ops[op].layer:
            layer = graph.ops[op].layer
            if layer.startswith("e56_moe_slot_"):
                layer = f"layer{3+int(layer.rsplit('_', 1)[1])}"
            if not layer.removeprefix("layer").isdigit():
                continue
            times[layer] = max(times[layer], result.body_end_us[tile])
    return dict(times)


def _plan_diff(baseline, candidate):
    return [{"lane": lane, "position": i, "old": a, "new": b}
            for lane, (old, new) in enumerate(zip(baseline.lanes, candidate.lanes, strict=True))
            for i, (a, b) in enumerate(zip(old, new, strict=True)) if a != b]


def search(graph, bundle, params, stock_graph, budget_s=120, *, bound_check=None):
    start = perf_counter()
    deadline = start + budget_s
    p = planner()
    if bundle.version != "P9-B" or not bundle.stock_capture or set(bundle.captures) != set(range(8)):
        raise ValueError("S0 search requires P9-B and verified eight-rank prepare")
    ops = p.bind_op_map(bundle.stock_capture["ops"][0], bundle.origin, True, True)
    problem = p.Problem(bundle.native, ops, bundle.stock_capture)
    direct, stage_counts = p.direct_stage_checks(ops, problem.by_op, problem.nodes, problem.lanes, fused=True)
    # All eight applied maps were hashed and structurally compared by the
    # loader. Recheck transport aliasing on each rank (addresses can differ).
    for rank, capture in bundle.captures.items():
        _, _, bindings = p.transport_contract(ops, problem.by_op, problem.nodes, problem.lanes, capture)
        if bindings != problem.bindings:
            raise ValueError(f"rank {rank} has a different binding topology")
    base_plan = graph.given_plan
    base_schedule = compile_schedule(graph, base_plan)
    costs = tile_costs(graph, params, stock_graph)
    base = simulate(graph, base_plan, params, "L1", schedule=base_schedule, costs=costs)
    l0 = simulate(graph, base_plan, params, "L0", schedule=base_schedule, costs=costs)
    base_layers = _layer_completion(graph, base)
    neighborhoods = list(_neighbors(graph, problem, base, base_schedule))
    coverage, _ = neighborhoods.pop()
    s0a, ma = scatter_after_local_topk(graph)
    s0b, mb = kv_before_qb(graph)
    combination, _ = kv_before_qb(graph, s0a)
    combined = replace(combination, policy="S0-A+S0-B")
    proposals = [(s0a, ma), (s0b, mb), (combined, ma+mb),
                 _a2(graph), *_controls(graph, problem), *neighborhoods]
    candidates = []
    winners = []
    exports = {}
    auditors = {}
    for plan, moved in proposals:
        if perf_counter() >= deadline:
            break
        row = {"candidate": plan.policy, "explicit_moves": len(moved) or 1}
        candidates.append(row)
        try:
            schedule = compile_schedule(graph, plan)
            fast = simulate(graph, plan, params, "L0", schedule=schedule, costs=costs)
            row["L0_delta_us"] = (fast.rank_ms[0]-l0.rank_ms[0])*1000
            if plan.policy not in {"S0-A", "S0-B", "S0-A+S0-B", "A2+", "B", "C"} and row["L0_delta_us"] > 0:
                row["status"] = "L0_REGRESSION"
                continue
            audit = problem.validate(plan.lanes)
            priority = p.wave7_lane_priority(problem, plan.lanes)
        except ValueError as error:
            row.update(status="ILLEGAL", error=str(error))
            continue
        result = simulate(graph, plan, params, "L1", schedule=schedule, costs=costs)
        rendered = p.render_plan(problem, plan.lanes)
        candidate_hash = digest(rendered.encode("ascii"))
        if plan.policy in S0_HASHES and candidate_hash != S0_HASHES[plan.policy]:
            raise ValueError(f"reviewed plan SHA256 mismatch: {plan.policy}")
        check = bound_check(result, candidate_hash, audit) if bound_check else {"status": "UNPAIRED"}
        layer_completion = _layer_completion(graph, result)
        cumulative_delta = {layer: layer_completion[layer]-baseline
                            for layer, baseline in base_layers.items()}
        intervals = {}
        last = 0.0
        for layer in sorted(cumulative_delta, key=lambda name: int(name.removeprefix("layer"))):
            current = cumulative_delta[layer]
            intervals[layer] = current-last
            last = current
        row.update(status=check["status"] if check["status"] == "BOUND_VIOLATION" else "SIMULATED",
                   rank_contract=check, audit=audit, priority=priority, validated_ranks=[0],
                   direct_stage_checks=len(direct), U_critical_ms=max(result.rank_ms),
                   L1_delta_us=(max(result.rank_ms)-max(base.rank_ms))*1000,
                   layer_completion_delta_us=cumulative_delta,
                   layer_completion_interval_delta_us=intervals)
        row["plan_sha256"] = candidate_hash
        if plan.policy in S0_HASHES or plan.policy == "A2+":
            exports[plan.policy] = rendered
            auditors[plan.policy] = (plan, row)
        if plan.policy in S0_HASHES:
            row["diff"] = _plan_diff(base_plan, plan)
            row["changed_layers"] = len({graph.ops[graph.tile_op[tile]].layer for tile in moved})
            expected = {"S0-A": 252, "S0-B": 322, "S0-A+S0-B": 574}[plan.policy]
            if len(row["diff"]) != expected:
                raise ValueError(f"reviewed mutation geometry differs for {plan.policy}")
        if plan.policy == "A2+":
            readiness = _aiv_readiness(graph, schedule, moved, result, params.physical.wake_us,
                                       params.provenance.get("wake_per_lane_us", 0.0))
            row["aiv_readiness"] = readiness
            row["aiv_check_count"] = sum(r["requires_timing_check"] for r in readiness)
            row["aiv_late_count"] = sum(r["requires_timing_check"] and r["vector_late_us"] > 0
                                       for r in readiness)
        if plan.policy not in {"A2+", "B", "C"} and check["status"] == "PASS" and row["L1_delta_us"] < -1.0:
            winners.append((row["L1_delta_us"], plan.policy, rendered, plan, row))
    tie_tol_us = 1e-6
    winners.sort(key=lambda item: (round(item[0], 6), item[1]))
    best = winners[0] if winners else None
    exact_ties = [
        {"pair": [winners[i][1], winners[j][1]],
         "deltas_us": [winners[i][0], winners[j][0]],
         "abs_diff_us": abs(winners[i][0] - winners[j][0])}
        for i in range(len(winners)) for j in range(i + 1, len(winners))
        if abs(winners[i][0] - winners[j][0]) <= tie_tol_us
    ]
    if best:
        auditors[best[1]] = best[3:]
    for rank in range(1, 8):
        capture = bundle.stock_captures[rank]
        mapped = p.bind_op_map(capture["ops"][0], bundle.origin, True, True)
        rank_problem = p.Problem(bundle.native, mapped, capture)
        rank_checks, _ = p.direct_stage_checks(mapped, rank_problem.by_op, rank_problem.nodes,
                                               rank_problem.lanes, fused=True)
        for plan, row in auditors.values():
            checks = rank_problem.validate(plan.lanes)
            priority = p.wave7_lane_priority(rank_problem, plan.lanes)
            if checks != row["audit"] or priority != row["priority"] or len(rank_checks) != len(direct):
                raise ValueError(f"static audit differs on rank {rank}: {plan.policy}")
            row["validated_ranks"].append(rank)
        del rank_problem
    changes = _plan_diff(base_plan, best[3]) if best else []
    reports = sorted(candidates, key=lambda row: (round(row.get("L1_delta_us", float("inf")), 6), row["candidate"]))
    controls = {row["candidate"]: (
        "REGRESSION" if row["L1_delta_us"] > 1 else
        "NEAR_ZERO" if abs(row["L1_delta_us"]) <= 1 else "IMPROVEMENT")
        for row in reports if row["candidate"] in {"A2+", "B", "C"} and "L1_delta_us" in row}
    return {"budget_s": budget_s, "elapsed_s": perf_counter()-start, "baseline": base.summary(),
            "coverage": coverage, "direct_stage_pairs": stage_counts, "candidates": reports,
            "best": best[1] if best else None, "tie_tolerance_us": tie_tol_us,
            "exact_ties": exact_ties, "diff": changes,
            "negative_controls": {"near_zero_threshold_us": 1, "outcomes": controls,
                                  "explicit_regressions": list(controls.values()).count("REGRESSION"),
                                  "near_zero": list(controls.values()).count("NEAR_ZERO"),
                                  "total": 3},
            "paired_prediction_error": "requires new eight-rank ABBA"}, (best[2] if best else None), exports
