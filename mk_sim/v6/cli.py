"""Reproducible staged v6 commands."""

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from dataclasses import asdict
from math import isclose, isfinite
from statistics import median
from pathlib import Path

from .families import simulated
from .cost_model import FrozenParams, fit, prior_metadata
from .engine import compile_schedule, replay, simulate, simulate_windows, tile_costs
from .evidence import (
    FROZEN_WAVE2, PLANNER_PATH, RESULTS, ROOT, VERSIONS, ProcessReadAudit, SplitGuard, digest,
    TRACK1_FILES, ensure_writable, historical_structure, load_bundle, protected_hashes,
    p4_reference, seal, simulator_sha256, unseal, wave7_profiles, write_json,
)
from .frontends import (
    cold_weight_witness, k14_isolated_chain, lower, lower_glm52, lower_glm53_45l, lower_zhiyuan,
    weighted_aic_coverage,
)
from .ir import INDEXED_KDA_WRITEBACK, ImplementationSpec, tensor_bytes
from .optimizer import S0_HASHES, kv_before_qb, scatter_after_local_topk, search


def _storage_write_audit(graph):
    entries = {}
    unresolved = Counter()
    implicit = Counter()
    explicit = Counter()
    regions = {}
    for tile, accesses in (graph.memory_accesses or {}).items():
        oid = graph.tile_op[tile]
        if graph.ops[oid].name == INDEXED_KDA_WRITEBACK:
            regions.setdefault(oid, []).append(accesses)
    for oid, op in enumerate(graph.ops):
        outputs = tuple(zip(op.output_shapes, op.dtype[op.input_count:], strict=True))
        inputs = set(zip(op.input_shapes, op.dtype[:op.input_count], strict=True))
        for i, tensor in enumerate(outputs):
            if i not in op.inplace_outputs and tensor in inputs and tensor_bytes(*tensor) >= 1_000_000:
                unresolved[op.name] += 1
        if op.name == INDEXED_KDA_WRITEBACK:
            workers = op.tiling[0]
            indexed = op.indexed_writeback
            head_regions = regions.get(oid, ())
            if indexed is None or len(head_regions) != workers:
                implicit[op.name] += 1
                continue
            reads = sum(acc.nbytes for head in head_regions for acc in head if acc.direction == "read")
            target = sum(acc.nbytes for head in head_regions for acc in head
                         if acc.direction == "write" and acc.tensor_id[0] in ("kda_target_va", "kda_target_row"))
            receipt = sum(acc.nbytes for head in head_regions for acc in head
                          if acc.direction == "write" and acc.tensor_id[0] == "kda_receipt")
            descriptor_writes = [w for w in op.storage_writes if w.output is None and w.input == 2]
            if (len(descriptor_writes) != 1 or
                    reads != target or target != workers*indexed.state_bytes_per_head_all_rows or
                    target != descriptor_writes[0].logical_bytes or
                    receipt != indexed.rows*workers*indexed.receipt_bytes_per_row_head):
                implicit[op.name] += 1
                continue
            explicit[op.name,workers,indexed.rows,len(indexed.active_rows),indexed.descriptors_recorded,
                     reads,target,receipt] += 1
            continue
        if not op.storage_writes:
            continue
        fresh = sum(tensor_bytes(*tensor) for i,tensor in enumerate(outputs) if i not in op.inplace_outputs)
        capacity = sum(tensor_bytes(*outputs[w.output]) for w in op.storage_writes)
        key = op.name,op.tiling[0],fresh,capacity,op.storage_writes
        entries[key] = entries.get(key,0)+1
    return {"inplace_sites": [
        {"kernel":name,"workers":workers,"sites":sites,"new_output_bytes_per_site":fresh,
         "aliased_capacity_bytes_per_site":capacity,
         "logical_aliased_write_bytes_per_site":sum(w.logical_bytes for w in writes),
         "logical_total_write_bytes_per_site":fresh+sum(w.logical_bytes for w in writes),
         "writes":[asdict(w) for w in writes]}
        for (name,workers,fresh,capacity,writes),sites in entries.items()],
        "unresolved_large_same_shape_outputs":dict(unresolved),
        "explicit_address_write_sites": [
            {"kernel": name, "workers": workers, "rows": rows, "active_rows": active, "sites": sites,
             "descriptors_recorded": recorded, "logical_source_read_bytes_per_site": reads,
             "logical_target_write_bytes_per_site": target, "receipt_write_bytes_per_site": receipt}
            for (name,workers,rows,active,recorded,reads,target,receipt),sites in explicit.items()],
        "implicit_address_write_sites":dict(implicit)}


def _audit(graph, bundle):
    plan = graph.given_plan
    physical = len(bundle.native["nodes"])
    owners = plan.owners(physical)
    return {"fingerprint": graph.fingerprint, "plan_sha256": plan.source_sha256,
            "nodes": physical, "physical_tiles": sum(bool(x) for x in owners),
            "lanes": len(plan.lanes), "queue_entries": sum(map(len, plan.lanes)),
            "mix_tiles": sum(len(x) == 3 for x in owners), "counter_joins": len(graph.tile_op)-physical-graph.collective_joins,
            "collective_joins": graph.collective_joins,
            "applied_prepared_ranks": len(bundle.captures),
            "capture_prepared_ranks": bundle.capture_prepared_ranks,
            "endpoint": graph.impl.endpoint,
            "storage_write_audit": _storage_write_audit(graph),
            "recognized_variants": dict(Counter(op.variant for op in graph.ops if
                                                 op.variant.startswith(("K4-", "K7-", "K9-")))),
            "implementation_bindings": [
                {"symbol": name, "kernel": kernel, "hash": checksum, "artifact": artifact, "sites": sites}
                for (name, kernel, checksum, artifact), sites in Counter(
                    (op.name, op.kernel, op.kernel_hash, op.kernel_artifact) for op in graph.ops).items()
            ],
            "missing_or_ambiguous_deployed_hash_ops": sum(op.kernel_hash is None for op in graph.ops)}


def _predict(graph, params, g0, *, compare_stock=False, windows=()):
    out = {}
    costs = tile_costs(graph, params, g0)
    plans = [graph.given_plan]
    if compare_stock:
        plans.append(graph.stock_plan)
    for plan in plans:
        prepared = compile_schedule(graph, plan)
        out[plan.policy] = {}
        for fidelity in ("L0","L1"):
            result = simulate(graph,plan,params,fidelity,schedule=prepared,costs=costs)
            result.activity = simulated(graph,result)
            out[plan.policy][fidelity] = result.summary()
        out[plan.policy]["cost_sources"] = dict(Counter(cost.source for cost in costs))
        out[plan.policy]["cost_bindings"] = [
            {"kernel": name, "hash": kernel_hash, "cost": source, "sites": n}
            for (name, kernel_hash, source), n in Counter(
                (op.name, op.kernel_hash, cost.source) for op, cost in zip(graph.ops, costs, strict=True)).items()
        ]
        out[plan.policy]["bandwidth_conflicts"] = sum(cost.conflict != "" for cost in costs)
        out[plan.policy]["bandwidth_conflict_by_kernel"] = dict(Counter(
            op.name for op, cost in zip(graph.ops, costs, strict=True) if cost.conflict))
        out[plan.policy]["bandwidth_conflict_reasons"] = dict(Counter(
            cost.conflict for cost in costs if cost.conflict))
        if windows and plan.policy == "given_plan":
            ranked = simulate_windows(graph, plan, params, windows, schedule=prepared, costs=costs).summary()
            ranked["single_rank_simulate_ms"] = out[plan.policy]["L1"]["simulate_ms"]
            out[plan.policy]["L1"] = ranked
    return out


def _source_prediction(graph, params):
    out = _predict(graph, params, None)["source_plan"]
    if graph.impl.ep > 1:
        ranks = simulate_windows(graph,graph.given_plan,params,
                                 ({"step":0,"scenario":"synthetic EP routes"},))
        out["L1"] = ranks.summary()
    comparison = {"scope":"source proxy", "native_queue":False}
    if graph.impl.workload.startswith("Zhiyuan"):
        comparison.update(stack=["SGLang","sgl_npu_mega","Blade"],
                          stages=["Draft MK","Verify MK","Draft Extend (separate modelId 62)"],
                          depth_verified=False, effective_context=None,
                          scope="depth sensitivity only" if "Draft" in graph.impl.workload else "Verify MK structure only")
    elif graph.impl.workload=="GLM-5.2":
        comparison.update(effective_context=None,kv_capacity=graph.impl.context_rows)
    else:
        comparison.update(catalog_id="45l-qkv32-mhc-dual", excluded_trace="outputs/glm/trace (duplicate of outputs/52)",
                          statistic="median_of_ordinal_frame_max_rank", exclude_tile_markers=[7777,8888,9999],
                          simulated_statistic="max rank compute-body envelope, one synthetic route window")
    inventory = dict(Counter(op.name for op in graph.ops))
    families = Counter(op.family for op in graph.ops)
    return out | {"comparison":comparison, "implementation": asdict(graph.impl), "graph_sha256": graph.fingerprint,
                  "op_inventory": inventory, "op_families": dict(families),
                  "logical_tiles": sum(op >= 0 and op != 65535 for op in graph.tile_op),
                  "physical_lane_occurrences": sum(map(len, graph.given_plan.lanes)),
                  "counter_edges": len(graph.counter_wakes),
                  "communication_phases": dict(Counter(op.communication for op in graph.ops if op.communication)),
                  "unknown_operator_families": sorted(set(families)-{
                      "vector","gemm","grouped_gemm","router","tp","tp_phase","transport","sfa",
                      "indexer","indexer_share_publish","indexer_share_reuse","mhc","kda_state"}),
                  "unresolved_runtime_assumptions": graph.impl.assumptions,
                  "quality": "source scenario with approximate tiling and owner queues"}


def s0_candidate_integrity(report):
    """Verify the experiment and paired arithmetic independently of its outcome."""
    def close(x, y):
        return isclose(x, y, abs_tol=1e-9, rel_tol=0)

    try:
        ranking = report["coupled_ranking"]
        steps = ranking["window_steps"]
        if steps != [8, 12, 16, 20]:
            return False
        critical = {}
        for name in ("baseline", *S0_HASHES):
            critical[name] = []
            for step, window in zip(steps, report["coupled_windows"][name], strict=True):
                ranks = window["rank_ms"]
                if (window["step"] != step or len(ranks) != 8 or not all(map(isfinite, ranks))
                        or not close(max(ranks), window["U_critical_ms"])):
                    return False
                critical[name].append(max(ranks))
        deltas = {}
        for name, checksum in S0_HASHES.items():
            row, = (r for r in report["candidates"] if r["candidate"] == name)
            contract = row["rank_contract"]
            if not (row["plan_sha256"] == checksum and row["status"] == "SIMULATED"
                    and sorted(row["validated_ranks"]) == list(range(8))
                    and len(row["audit"]) == 6 and set(row["audit"].values()) == {"PASS"}
                    and contract["status"] == "PASS" and contract["tier"] == "A_partition"
                    and contract["candidate_plan_sha256"] == checksum
                    and isfinite(row["L1_delta_us"]) and isfinite(row["U_critical_ms"])):
                return False
            values = [(x-y)*1000 for x,y in zip(critical[name], critical["baseline"], strict=True)]
            deltas[name] = values
            reported = ranking["U_critical_delta_us_per_window"][name]
            if not (all(close(x,y) for x,y in zip(values, reported, strict=True))
                    and close(median(values), ranking["median_delta_us"][name])):
                return False
        return all(close(ab-a-b, value) for a,b,ab,value in zip(
            deltas["S0-A"], deltas["S0-B"], deltas["S0-A+S0-B"],
            ranking["interaction_I_us_per_window"], strict=True))
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
        return False


def _all(output):
    stages = ("fit", "predict", "zero-shot", "optimize", "audit", "replay", "score")
    runner = ROOT / "simulator/mk-sim/run_v6.py"
    stage_results = {}
    for stage in stages:
        proc = subprocess.run([sys.executable,"-X","utf8","-B",str(runner),stage,
                               "--output",str(output)], check=False)
        stage_results[stage] = proc.returncode
        if proc.returncode and (stage != "score" or proc.returncode != 2):
            return proc.returncode

    def read(name):
        return json.loads((output/name).read_bytes())

    scored = read("holdout_score.json")
    optimization = read("optimization.json")
    audits = {stage: read(f"{stage}_read_audit.json") for stage in stages}
    isolated = all(not x["holdout_timing_reads"] and not x["blocked_read_attempts"]
                   and not x["non_allowlisted_experiment_reads"] for x in audits.values())
    fit_track1_opens = sum(count for path, count in audits["fit"]["read_open_counts"].items()
                           if Path(path).name.lower() == TRACK1_FILES[-1].name.lower())
    distinct = len({row["pid"] for row in audits.values()}) == len(stages)
    candidate_gate = s0_candidate_integrity(optimization)
    frozen_plans = {"S0-A": "candidate_p9b_s0a.plan", "S0-B": "candidate_p9b_s0b.plan",
                    "S0-A+S0-B": "candidate_p9b_best.plan"}
    reexports = frozen_plans | {"S0-A+S0-B": "candidate_p9b_s0ab.plan"}
    frozen_hashes = {name: digest((FROZEN_WAVE2/file).read_bytes()) for name,file in frozen_plans.items()}
    exported_hashes = {name: digest((output/file).read_bytes()) for name,file in reexports.items()}
    frozen_ok = frozen_hashes == S0_HASHES == exported_hashes
    calibration = read("calibration_check.json")
    calibration_ok = abs(calibration["signed_gap_pct"]) <= 5 and calibration["k14_isolated"]["pass"]
    gates = {"p4_and_k14_calibration": calibration_ok, "frozen_plan_hashes_match": frozen_ok, "stage_exit_codes": stage_results, "processes_distinct": distinct,
             "holdout_isolation": isolated, "fit_track1_json_opens": fit_track1_opens,
             "s0_candidate_integrity": candidate_gate,
             "forward_acceptance": scored["passed"], "two_percent": scored["two_percent_gate"]}
    write_json(output/"runtime_profile.json", {stage: read(f"{stage}_runtime_profile.json")
               for stage in ("predict","zero-shot")})
    provenance = unseal(output/"frozen_params.json")[0]["provenance"]
    write_json(output/"MANIFEST.json", {"schema_version":"6.0-wave3.2","command":"all",
               "s0_diagnostics": optimization["s0_diagnostics"],
               "planner_sha256": provenance["planner_sha256"],
               "protected_track1_sha256": read("track1_score_protection.json")["sha256"],
               "prior_metadata": provenance["prior_metadata"],
               "holdout_timing_reads":sum(a["holdout_timing_reads"] for a in audits.values()),
               "frozen_plan_sha256": frozen_hashes, "exported_plan_sha256": exported_hashes,
               "audit_receipts": {s:f"{s}_read_audit.json" for s in stages}, "gates":gates})
    return 0 if all((isolated, not fit_track1_opens, distinct, candidate_gate, frozen_ok, calibration_ok,
                     scored["passed"], scored["two_percent_gate"])) else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("all", "audit", "fit", "replay", "predict", "score", "zero-shot", "optimize"))
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args(argv)
    command, output = args.command, args.output.resolve()
    try:
        ensure_writable(output)
    except PermissionError as error:
        parser.error(str(error))
    if command == "all":
        return _all(output)
    audit = ProcessReadAudit(command)
    try:
        source = simulator_sha256() if command in ("predict","zero-shot") else None
        status = _stage(command, output)
    finally:
        receipt = audit.finish()
        receipt["pid"] = os.getpid()
        audit_path = output/f"{command}_read_audit.json"
        write_json(audit_path, receipt)
    if source is not None and status == 0:
        prediction_name, binding_name = (
            ("holdout_predictions.json", "prediction_binding.json") if command == "predict"
            else ("zero_shot_predictions.json", "zero_shot_prediction_binding.json"))
        prediction, checksum = unseal(output/prediction_name)
        seal(output/binding_name, {
            "params_sha256": prediction["params_sha256"], "prediction_sha256": checksum,
            "v6_sha256": source, "audit_sha256": digest(audit_path.read_bytes()),
            "evidence_sha256": digest((output/f"{command}_evidence.json").read_bytes()),
            "fit_audit_sha256": digest((output/"fit_read_audit.json").read_bytes()),
            "predict_pid": receipt["pid"],
        })
    return status


def _seal_prediction(output, stage, name, payload):
    runtime = {}

    def strip(value, path):
        if isinstance(value, dict):
            result = {}
            for key, item in value.items():
                location = f"{path}/{key}"
                if key in {"simulate_ms", "single_rank_simulate_ms"}:
                    runtime[location] = item
                else:
                    result[key] = strip(item, location)
            return result
        if isinstance(value, (list, tuple)):
            return [strip(item, f"{path}/{i}") for i,item in enumerate(value)]
        return value

    seal(output/name, strip(payload, ""))
    write_json(output/f"{stage}_runtime_profile.json", runtime)


def k14_roundtrip(params):
    graph = k14_isolated_chain()
    schedule = compile_schedule(graph, graph.given_plan)
    result = simulate(graph, graph.given_plan, params, schedule=schedule)

    def body(run, start):
        return median(run.body_end_us[u]-run.body_start_us[u] for u in range(start, start+32))

    split = params.anchors["k14_split4_body"]
    combine = params.anchors["k14_combine4_body"]
    split_error = body(result, 0)-split["value"]
    combine_error = body(result, 32)-combine["value"]
    topology = (graph.tile_op == (0,)*32+(1,)*32+(-1,)*8
                and all(not schedule.owners[j] and graph.tile_local[j] == -1
                        and set(graph.successors[j]) == set(range(32+4*r, 36+4*r))
                        and {u for u in range(72) if j in graph.successors[u]} == set(range(4*r, 4*r+4))
                        for r,j in enumerate(range(64,72))))
    weights = [w for w in schedule.edge_wake if w]
    memory = (result.read_bytes, result.write_bytes, result.l2_hits) == (8650752, 4734976, 128)
    span = max(result.body_end_us[:64])-min(result.body_start_us[:64])
    measured = split["whole_chain_body_span_us"]
    return {"endpoint": graph.impl.endpoint, "split_body_us": body(result, 0),
            "combine_body_us": body(result, 32), "split_body_error_us": split_error,
            "combine_body_error_us": combine_error, "counter_topology_ok": topology,
            "wake_weights_ok": weights == [4]*32, "memory_conservation_ok": memory,
            "read_bytes": result.read_bytes, "write_bytes": result.write_bytes,
            "L2_hit_requests": result.l2_hits, "simulated_body_span_us": span,
            "simulated_total_span_us": max(result.finish_us),
            "measured_whole_chain_body_span_us": measured, "whole_chain_span_residual_us": span-measured,
            "pass": topology and weights == [4]*32 and memory
                    and abs(split_error) < 1e-3 and abs(combine_error) < 1e-3}


def _stage(command, output):
    guard = SplitGuard()
    frozen = output / "frozen_params.json"
    prediction = output / "holdout_predictions.json"
    if command == "score":
        from .validation import score, score_zero_shot
        write_json(output/"track1_score_protection.json", {"sha256": protected_hashes()})
        result = score(frozen, prediction)
        zpath = output/"zero_shot_predictions.json"
        if zpath.is_file():
            params = FrozenParams.from_payload(unseal(frozen)[0])

            def tail_replay(delay_us):
                graph = lower_glm52()
                op = next(i for i, spec in enumerate(graph.ops) if spec.communication == "two_shot_allreduce")
                tile = graph.tile_op.index(op)
                return simulate(graph, graph.given_plan, params, delays={tile: delay_us}).summary() | {
                    "injection_site": "first attention AllReduce, structural sensitivity scenario"}

            write_json(output/"zero_shot_score.json", score_zero_shot(frozen,zpath,tail_replay))
        write_json(output / "holdout_score.json", result)
        print(f"holdout score: {'PASS' if result['passed'] else 'FAIL'}")
        return 0 if result["passed"] else 2

    graph_cache = {}

    def get(version):
        if version not in graph_cache:
            bundle = load_bundle(version, guard)
            graph_cache[version] = bundle, lower(bundle)
        return graph_cache[version]

    def params_from_disk():
        return FrozenParams.from_payload(unseal(frozen)[0])

    if command == "audit":
        audited = {v: _audit(graph, bundle) for v in VERSIONS for bundle, graph in (get(v),)}
        write_json(output / "static_audit.json", audited)
        print("static audit: four graphs verified", flush=True)
    if command == "fit":
        _, g0 = get("G0")
        p4, routes = p4_reference(guard)
        params = fit(g0, wave7_profiles(g0, guard), guard, p4)
        params.provenance.update(G1_route_windows=routes, training_evidence=dict(guard.reads),
                                 planner_sha256=digest(PLANNER_PATH.read_bytes()),
                                 prior_metadata=prior_metadata(params.physical, params.provenance))
        seal(frozen, params.payload())
        result = simulate_windows(g0,g0.given_plan,params,routes).summary()
        predicted = result["U_pooled_ms"]
        calibration = {"predicted_ms": predicted, "truth_ms": p4, "L1": result,
                       "k14_isolated": k14_roundtrip(params),
                       "signed_gap_pct": (predicted/p4-1)*100,
                       "route_windows": [{k:v for k,v in row.items() if k!="per_rank_layer_groups"}
                                         for row in routes]}
        write_json(output / "calibration_check.json", calibration)
        print(f"fit: {params.sha256}", flush=True)
    if command == "replay":
        params = params_from_disk()
        _, g0 = get("G0")
        plan = compile_schedule(g0, g0.given_plan)
        replay_rows = [replay(g0, receipt, params, schedule=plan) for receipt in wave7_profiles(g0, guard)]
        replay_gap = max(abs(r["gap_pct"]) for r in replay_rows)
        write_json(output / "wave7_replay.json", {"params_sha256": params.sha256, "ranks": replay_rows})
        calibration_path = output/"calibration_check.json"
        if calibration_path.is_file():
            calibration = json.loads(calibration_path.read_bytes())
            calibration["wave7_replay_max_abs_gap_pct"] = replay_gap
            write_json(calibration_path,calibration)
        print(f"replay: max absolute gap {max(abs(r['gap_pct']) for r in replay_rows):.2f}%", flush=True)
    if command == "predict":
        params = params_from_disk()
        _, g0 = get("G0")
        predictions = {}
        for v in VERSIONS:
            bundle, graph = get(v)
            origin_path = next(key for key in guard.reads if VERSIONS[v][0] in key and "origin-device0-" in key)
            predictions[v] = _predict(graph, params, g0, compare_stock=True, windows=params.provenance["G1_route_windows"]) | {
                "origin_sha256": guard.reads[origin_path]["sha256"],
                "plan_sha256": graph.given_plan.source_sha256, "endpoint": graph.impl.endpoint,
                "cold_weight_witness": cold_weight_witness(graph),
                "head_witness": {"op": graph.ops[-1].name, "shape": graph.ops[-1].shape,
                                 "dtype": graph.ops[-1].dtype, "source": origin_path}}
        _, wave9 = get("R1")
        historical = {
            "R1": _predict(wave9, params, g0)["given_plan"] | {"endpoint": wave9.impl.endpoint},
            "R2": {"endpoint": "op0_to_last_op_without_lmhead",
                   "reason": "归档包含 D2 逐卡审计，缺少对应的 origin、before DAG 和已应用队列"},
        }
        _seal_prediction(output,command,prediction.name, {"params_sha256": params.sha256, "versions": predictions,
                          "holdout_timing_reads": guard.holdout_timing_reads,
                          "historical_retrodiction_reference": historical})
        print("predict: four predictions sealed before scoring", flush=True)
    if command == "zero-shot":
        params = params_from_disk()
        workloads = [lower_glm52(), lower_glm53_45l(), lower_zhiyuan(), lower_zhiyuan(draft=True),
                     lower_zhiyuan(draft=True,steps=3),lower_zhiyuan(draft=True,steps=7)]
        graphs = {g.impl.workload: _source_prediction(g, params) for g in workloads}
        local, pending = historical_structure(guard)
        structure = {"pending_45l_pull": pending}
        if local:
            bundle, metadata = local
            config = metadata["workload"]
            impl = ImplementationSpec(
                "10T BS4 LI-AIV4", config["layers"], config["batch_per_rank"], config["TP"],
                config["EP"], config["hidden"], config["quantization"], config["prefix_tokens"],
                (0,0), (metadata["catalog_id"],), "op0_to_last_op_without_lmhead", config["DP"],
                ("native rank queues verified; balanced expert work where route groups are unavailable",))
            graph = lower(bundle, implementation=impl)
            static = _audit(graph, bundle)
            writeback = static["storage_write_audit"]
            if writeback["implicit_address_write_sites"]:
                raise ValueError("BS4 indexed KDA writebacks have unresolved state traffic")
            schedule = compile_schedule(graph, graph.given_plan)
            window = ({"step": 0, "scenario": "BS4 native structure"},)
            resident = simulate_windows(graph, graph.given_plan, params, window, schedule=schedule).summary()
            cold = lower(bundle, implementation=impl, shadow_read_policy="bypass")
            cold_result = simulate_windows(cold, cold.given_plan, params, window, schedule=schedule).summary()
            structure |= {"implementation": asdict(impl), "static": static,
                          "coverage": weighted_aic_coverage(graph),
                          "native_sha256_by_rank": metadata["native_sha256_by_rank"],
                          "origin_sha256": metadata["origin_sha256"], "graph_id": metadata["graph_id"],
                          "catalog_id": metadata["catalog_id"],
                          "L1": resident,
                          "indexed_kda_writeback_scenarios": {
                              "default": "target_write_only",
                              "row_assumption": ("Use recorded slot and VA pairs when available. "
                                                 "Otherwise assume all captured rows active (4/4 on BS4), "
                                                 "with distinct shadow slots and target regions."),
                              "target_write_only": {
                                  "shadow_read_boundary": "Producer writes admit shadow to capacity-limited LRU. Evictions issue HBM reads.",
                                  "L1": resident,
                              },
                              "cold_read_plus_target_write": {
                                  "shadow_read_boundary": "All shadow reads served by HBM, bypassing L2.",
                                  "L1": cold_result,
                              },
                          }}
        zpath = output / "zero_shot_predictions.json"
        _seal_prediction(output,command,zpath.name, {"params_sha256": params.sha256, "workloads": graphs,
                     "Z-Structure": structure, "holdout_timing_reads": guard.holdout_timing_reads})
        print("zero-shot: source and native predictions sealed before scoring", flush=True)
    if command == "optimize":
        params = params_from_disk()
        _, g0 = get("G0")
        bundle, g9 = get("P9-B")
        from .validation import p9b_guard
        origin_key = next(key for key in guard.reads if "p9b-sub28-20261211/capture/mk-tile-maps/origin-device0-" in key)
        origin_hash = guard.reads[origin_key]["sha256"]

        def bound_check(result, candidate_hash, audit):
            return p9b_guard(origin_hash, candidate_hash, g9.impl.endpoint, max(result.rank_ms),
                             baseline_plan_sha256=g9.given_plan.source_sha256, static_audit=audit)

        report, best, exports = search(g9, bundle, params, g0, bound_check=bound_check)
        report["params_sha256"] = params.sha256
        windows = params.provenance["G1_route_windows"]
        costs = tile_costs(g9, params, g0)
        baseline = simulate_windows(g9, g9.given_plan, params, windows, costs=costs)
        s0a, _ = scatter_after_local_topk(g9)
        s0b, _ = kv_before_qb(g9)
        combined, _ = kv_before_qb(g9, s0a)
        deltas = {}
        report["coupled_windows"] = {"baseline":baseline.windows}
        for name, plan in zip(S0_HASHES, (s0a, s0b, combined), strict=True):
            result = simulate_windows(g9, plan, params, windows, costs=costs)
            report["coupled_windows"][name] = result.windows
            deltas[name] = [(row["U_critical_ms"]-base["U_critical_ms"])*1000
                            for row, base in zip(result.windows, baseline.windows, strict=True)]
        tie_tol_us = 1e-6
        medians = {name: median(vals) for name, vals in deltas.items()}
        ranking = sorted(deltas, key=lambda name: (round(medians[name], 6), name))
        rank_per_window = [sorted(deltas, key=lambda name: (round(deltas[name][i], 6), name))
                           for i in range(len(windows))]
        names = list(deltas)
        exact_ties_median = [
            {"pair": [names[i], names[j]], "deltas_us": [medians[names[i]], medians[names[j]]],
             "abs_diff_us": abs(medians[names[i]] - medians[names[j]])}
            for i in range(len(names)) for j in range(i + 1, len(names))
            if abs(medians[names[i]] - medians[names[j]]) <= tie_tol_us
        ]
        exact_ties_per_window = [
            [{"pair": [names[i], names[j]], "deltas_us": [deltas[names[i]][w], deltas[names[j]][w]],
              "abs_diff_us": abs(deltas[names[i]][w] - deltas[names[j]][w])}
             for i in range(len(names)) for j in range(i + 1, len(names))
             if abs(deltas[names[i]][w] - deltas[names[j]][w]) <= tie_tol_us]
            for w in range(len(windows))
        ]
        interactions = [ab - a - b for a, b, ab in zip(deltas["S0-A"], deltas["S0-B"], deltas["S0-A+S0-B"], strict=True)]
        report["coupled_ranking"] = {
            "window_steps": [w["step"] for w in windows],
            "U_critical_delta_us_per_window": deltas,
            "median_delta_us": medians,
            "interaction_I_us_per_window": interactions,
            "interaction_I_median_us": median(interactions),
            "tie_tolerance_us": tie_tol_us,
            "exact_ties_median": exact_ties_median,
            "exact_ties_per_window": exact_ties_per_window,
            "rank_by_median": ranking, "rank_per_window": rank_per_window,
            "stable_window_ranking": all(row == ranking for row in rank_per_window),
            "all_windows_positive": all(max(values) < 0 for values in deltas.values()),
        }
        output.mkdir(exist_ok=True, parents=True)
        for filename, rendered in (("candidate_p9b_best.plan", best), ("candidate_p9b_a2_plus.plan", exports.get("A2+")),
                                   ("candidate_p9b_s0a.plan", exports.get("S0-A")),
                                   ("candidate_p9b_s0b.plan", exports.get("S0-B")),
                                   ("candidate_p9b_s0ab.plan", exports.get("S0-A+S0-B"))):
            path = output / filename
            ensure_writable(path)
            if rendered:
                path.write_bytes(rendered.encode("ascii"))
            elif path.exists():
                path.unlink()
        report["s0_diagnostics"] = {
            "L1_delta_us": {r["candidate"]: r["L1_delta_us"] for r in report["candidates"]
                            if r["candidate"] in S0_HASHES},
            **report["coupled_ranking"],
        }
        write_json(output / "optimization.json", report)
        diff_path = output / "candidate_p9b_best.diff.json"
        if best:
            write_json(diff_path, report["diff"])
        elif diff_path.exists():
            ensure_writable(diff_path)
            diff_path.unlink()
        for row in report["candidates"]:
            if row["candidate"] in ("S0-A","S0-B") and "diff" in row:
                suffix = row["candidate"].lower().replace("-","")
                write_json(output/f"candidate_p9b_{suffix}.diff.json",row["diff"])
        print(f"optimize: {report['best'] or 'no eligible plan'} in {report['elapsed_s']:.1f}s", flush=True)
    write_json(output/f"{command}_evidence.json", guard.reads)
    return 0
