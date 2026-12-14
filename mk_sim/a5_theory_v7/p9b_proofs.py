"""P9-B proofs. Frozen parsers provide geometry, identities and raw observations only."""
from __future__ import annotations

import hashlib
import json
import tarfile
from collections import Counter, defaultdict
from fractions import Fraction

from mk_sim import a5_resource_theory as frozen
from mk_sim import theoretical_bounds as receipts

from .evidence import ROOT, SKU, digest, integer, sha
from .sku_registry import REGISTRY, link
from .solver import Event, compare, compare_windows, contracts, inherit, solve, time_ns, union_bytes, wave_ns
from .sram_paths import budget

ROUTES = ROOT / "outputs/mk-sim-track1-20261210/p15-116-routing-capture"
DT = REGISTRY["DT32"]
OP = frozen.DS7 / "examples/operators"
SOURCE_RULES = {
    "glm53_10t_k17_lmhead_w8/k17_bf16_nz.cpp": ("CACHE_MODE_DISABLE", "MK_SYNC_WAIT(sync);", "mm(lhs, rhs, dst,"),
    "glm53_10t_k17_lmhead_w8/dp8_shmem.cpp": ("MK_SYNC_WAIT(sync);", "Copy(remote", "shmem_quiet();",
                                            "shmemx_signal_op(ready", "shmem_signal_wait_until(ready"),
    "glm53_10t_w13_cube_ub_v2/w13_cube_ub_v2.cpp": ("kUbEnd == 204288",),
    "glm53_10t_kda_s0_direct_conv/prepare.py": ("batchUbBytes == 156032", "maxConvUb"),
    "glm53_10t_k16_mhc_fast_w8/project.cpp": ("cube.Init(&pipe,1)", "cube.Process("),
    "indexer_decode_prepare_weights/register/op_kernel/indexer_decode_prepare_weights.cpp": ("SetHF32Mode(0)", "Mmad("),
    "glm53_b8_combine_coalesced/operator/register/op_kernel/glm53_b8_inbox.cpp": ("void Send(", "shmemx_signal_op("),
    "glm53_b8_combine_coalesced/operator/register/op_kernel/glm53_b8_combine_fast.cpp": ("shmem_ptr(", "SendSegments(", "shmem_quiet()"),
    "glm53_b8_combine_coalesced/operator/register/op_kernel/moe_combine.h": ("shmem_ptr(", "CopyGmToGmBytes("),
    "glm53_10t_sfa_splits2_w8/geometry.h": ("Capacity = 2056", "MainCandidates = 2048"),
}


def source_witnesses():
    result = {}
    for rel, tokens in SOURCE_RULES.items():
        source = (OP/rel).read_text(encoding="utf8")
        start, lines = 0, []
        for token in tokens:
            pos = source.index(token, start)
            lines.append(source.count("\n", 0, pos)+1)
            start = pos+len(token)
        result[rel] = dict(sha256=sha(OP/rel), lines=lines, symbols=tokens)
    return result


def device_witnesses():
    devices = {}
    for p in sorted((frozen.PROFILE/"profile").rglob("info.json.*")):
        if not p.suffix[1:].isdigit():
            continue
        for row in json.loads(p.read_bytes())["DeviceInfo"]:
            rank = int(row["id"])
            fields = tuple(int(row[k]) for k in ("ai_core_num", "aiv_num", "aic_frequency", "aiv_frequency"))
            if rank in devices or fields != (DT.aic, DT.aiv, DT.clock_mhz, DT.clock_mhz):
                raise ValueError("inconsistent or duplicate device")
            devices[rank] = dict(config=fields, source=p.relative_to(ROOT).as_posix(), sha256=sha(p))
    meta = json.loads((frozen.PROFILE/"summary.json").read_bytes())["capture_metadata"]
    if set(devices) != set(range(8)) or not meta["host"].endswith(".116"):
        raise ValueError("incomplete or mismatched device evidence")
    return dict(host=meta["host"], devices=devices, grade="D", sku_assumption=DT.key,
                absolute_clock_verified=False, memory_variant_verified=False)


def hbm_ms(b, sku=DT):
    return time_ns(b, sku.rate("HBM"), sku, "HBM", "B/s")/10**6


def tx_ns(b, gbs):
    return time_ns(b, link(DT, gbs), DT, "TX", "B/s")


def check_cuts(graph, ids, ops, weighted):
    """Intersection over ALL consumers, not just the first or last queue."""
    stage = frozen._k17_stage_proof(graph, ids)
    if stage["logical_gemm_fanin"] != stage["gemm_tiles"] or graph["block_dim"] != DT.aic:
        raise ValueError("incomplete logical GEMM fan-in")
    nodes = graph["nodes"]
    # The shared-counter witness needs exclusive writers. An extra notify can
    # admit a consumer while the slowest lane still owns its tile.
    for ctr, producer, consumer, before, after in (
            (stage["gather_counter"], ids[0], ids[1], (8, 55), (8, DT.aic)),
            (stage["exchange_counter"], ids[1], ids[2], (55, 8), (DT.aic, 8))):
        for suffix, (writes, waits) in (("before", before), ("after", after)):
            for field, op, count in (("notify_", producer, writes), ("wait_", consumer, waits)):
                actual = [n for n in nodes if ctr in n[field+suffix]]
                if len(actual) != count or any(n["op_id"] != op or n[field+suffix].count(ctr) != 1
                                               for n in actual):
                    raise ValueError("counter shared, duplicated or incomplete")
    reverse = defaultdict(set)
    for i, node in enumerate(nodes):
        if node["id"] != i:
            raise ValueError("invalid node index")
        for j in node["successors"]:
            if not 0 <= j < len(nodes):
                raise ValueError("invalid successor")
            reverse[j].add(i)
    result = {}
    for k in (ids[0], ids[2]):
        consumers = [n["id"] for n in nodes if n["op_id"] == k]
        common = None
        for target in consumers:
            ancestors = frozen._reachable(reverse, target)
            if target in ancestors:
                raise ValueError("cyclic dependency")
            if common is None:
                common = ancestors
            else:
                common.intersection_update(ancestors)
        missed = Counter(n["op_id"] for n in nodes if n["op_id"] < k and n["id"] not in common)
        if any(o in weighted or ops[o]["op"] != "mhc_boundary" for o in missed):
            raise ValueError("missing mandatory prefix predecessor")
        result[ops[k]["op"]] = dict(common_ancestors=len(common), consumers=len(consumers),
                                    excluded_tiles=sum(missed.values()), excluded_boundary_ops=dict(missed))
    return dict(stage=stage, cuts=result)


def actual_cuts(diag, inventory, weights):
    rows = {}
    weighted = {x["op_id"] for x in weights["per_input_allocations"]}
    with tarfile.open(frozen.P9B/"diag-evidence.tgz") as archive:
        for rank, receipt in diag["applied_queue_proofs"].items():
            raw = archive.extractfile(receipt["member"]).read()
            if hashlib.sha256(raw).hexdigest() != receipt["sha256"]:
                raise ValueError("applied queue changed")
            graph = json.loads(raw)
            rows[rank] = dict(member=receipt["member"], sha256=receipt["sha256"],
                              **check_cuts(graph, inventory["k17_op_ids"], inventory["operations"], weighted))
    if set(rows) != set(range(8)):
        raise ValueError("need eight applied queues")
    return rows


def weight_ledger(common, layers, head):
    per_expert = 3*(6144*4096//2 + 6144*4096//32)
    total = integer(layers, 1)*16
    active = -(-total//8)
    full = integer(head, 1)*8
    global_bytes = integer(common, 1)+total*per_expert+full
    return dict(common_weight_bytes=common, expert_weight_bytes=per_expert,
                full_lmhead_bytes=full, shard_lmhead_bytes=head, min_active_layer_experts_rank=active,
                min_active_layer_experts_system=total, global_weight_bytes=global_bytes,
                semantic_weight_bytes=global_bytes+7*common,
                rank_min_weight_bytes=common+active*per_expert+head)


def transport(ledger, layers, gbs=350):
    # Fixed broadcast and equal head TX are present on every rank. Each original
    # token uses at most seven local experts, even without the routing capture.
    dispatch = layers*7*(56*8+128+8*(3072+192))
    min_remote_per_token = 16-7
    remote = layers*8*min_remote_per_token
    returned = remote*6144*2
    ag, ex = ledger["gather_tx_bytes"], ledger["exchange_tx_bytes"]
    total = dispatch+returned+ag+ex
    return dict(link=link(DT, gbs), dispatch_B=dispatch, min_remote_per_token=min_remote_per_token,
                moe_min_remote_rows_rank=remote,
                moe_min_remote_return_bytes=returned, abi_min_tx_bytes=total,
                fixed_only_us=tx_ns(total-returned, gbs)/1000, abi_min_tx_us=tx_ns(total, gbs)/1000,
                assumptions=["max rank >= system mean", "distinct Top16, seven local experts",
                             "one full BF16 return per remote expert row, no coalesced reduction"])


def k17(lm, partition_ms, gbs=350):
    wave = wave_ns(DT, "BF16", lm["tile_count"], lm["tile_flops"])
    memory = hbm_ms(lm["shard_weight_bytes"])*10**6
    ag, ex = (tx_ns(lm[k+"_tx_bytes"], gbs) for k in ("gather", "exchange"))
    chain = ag+max(memory, wave)+ex
    return dict(cube_wave_us=wave/1000, weight_hbm_us=memory/1000, chain_us=chain/1000,
                gather_us=ag/1000, exchange_us=ex/1000, geometry=lm, status="CONDITIONAL",
                conditions=["fixed source and three complete stage barriers", "local TX complete before notify",
                            "cold shard, no early fetch, effective L2 bypass for same RHS",
                            "configured clock and directional TX ceiling"],
                prefix_cut=dict(status="CANDIDATE_ONLY", admitted=False,
                                exchange_only_ms=partition_ms+ex/10**6,
                                full_prefix_ms=partition_ms+(chain-memory)/10**6,
                                verified=["actual queue common ancestors", "stage counters", "source token order"],
                                pending=["compiled load and completion ordering for all charged weights",
                                         "no cross-cut prefetch or resident copies; hint effective on compiled RHS",
                                         "per-rank TX completion and no early issue across barriers"]))


def compute_ledger(demands, layers):
    fixed, coeff = Counter(), Counter()
    seen = Counter()
    for op in demands:
        for d in op:
            seen[d.demand_kind] += 1
            if d.demand_kind == "CUBE_FLOP":
                fixed[d.resource] += d.quantity
            elif d.demand_kind in ("ROUTING_DEPENDENT_CUBE_COEFFICIENT", "CUBE_FLOP_PER_KEY",
                                    "CUBE_QK_FLOP_PER_PAIR", "CUBE_PV_FLOP_PER_PAIR"):
                coeff[d.demand_kind] += d.quantity
    if (coeff["ROUTING_DEPENDENT_CUBE_COEFFICIENT"] != layers*6*6144*4096 or
            coeff["CUBE_FLOP_PER_KEY"] != 19*65536 or
            any(coeff[k] != 19*65536 for k in ("CUBE_QK_FLOP_PER_PAIR", "CUBE_PV_FLOP_PER_PAIR"))):
        raise ValueError("P9-B dynamic coefficients changed")
    events = [Event("static_FP8", "CUBE_MXFP8", fixed["Cube_FP8"], "FLOP"),
              Event("static_BF16", "CUBE_BF16", fixed["Cube_BF16"], "FLOP"),
              Event("K16", "CUBE_FP32_HF32_ENABLED", fixed["Cube_HF32"], "FLOP"),
              Event("indexer_weights", "CUBE_FP32_STRICT", fixed["Cube_FP32"], "FLOP")]
    moe = Event("MoE", "CUBE_MXFP4", 8*16*coeff["ROUTING_DEPENDENT_CUBE_COEFFICIENT"], "FLOP")
    li = Event("LI", "CUBE_FP8", 2240*coeff["CUBE_FLOP_PER_KEY"], "FLOP")
    sfa = Event("SFA", "CUBE_BF16",
                8*2048*(coeff["CUBE_QK_FLOP_PER_PAIR"]+coeff["CUBE_PV_FLOP_PER_PAIR"]), "FLOP")
    return dict(fixed_flops=dict(fixed), coefficient_sums=dict(coeff), demand_counts=dict(seen),
                route_free=solve(DT, events+[moe]), scenario=solve(DT, events+[moe, li, sfa]),
                static=solve(DT, events), work=events+[moe, li, sfa],
                individual_us={e.name: solve(DT, [e])["lower_ns"]/1000
                               for e in (*events[:2], moe, li, sfa)},
                basis="Direct shared MMAD. Mean 128 routed rows/rank/layer by conservation, not observed balance.",
                scenario_only="2240 evaluated LI keys and 2048 valid SFA pairs/query, excluding optional suffix")


def resource_index(inventory, demands, weights, net, layers):
    """Keep per-op quantities reproducible without duplicating identical rule text."""
    templates = frozen.build_p9b_resource_dependency_templates()
    rules, operations, reads = {}, [], []
    per_layer = defaultdict(Counter)
    fixed_tx = 0
    modes = {"Cube_BF16": "CUBE_BF16", "Cube_HF32": "CUBE_FP32_HF32_ENABLED",
             "Cube_FP32": "CUBE_FP32_STRICT", "Cube_FP4_per_routed_row": "CUBE_MXFP4"}
    for i, (row, items) in enumerate(zip(inventory["operations"], demands, strict=True)):
        family = row["family"]
        template = frozen.dependency_template_for_operation(row)
        if row["op_id"] != i or not items or template not in templates[family]:
            raise ValueError("missing operator or dependency witness")
        charges = []
        for d in items:
            if (d.rank, d.op_id, d.family, d.layer) != (0, i, family, items[0].layer):
                raise ValueError("mixed rank or op identity")
            q, kind = integer(d.quantity), d.demand_kind
            if kind == "MANDATORY_HBM_READ":
                reads.append((d.allocation_id, 0, q))
            elif kind == "NETWORK_TX":
                fixed_tx += q
            elif kind.startswith("ROUTING_DEPENDENT_"):
                per_layer[d.layer][kind] += q
            elif kind == "SRAM_LIVE_ALLOCATION" and q > budget(DT, d.resource):
                raise ValueError("infeasible SRAM claim")
            resource = modes.get(d.resource, d.resource)
            if d.resource == "Cube_FP8":
                resource = "CUBE_MXFP8" if row["op"] in frozen.MX_MATRIX_OPS else "CUBE_FP8"
            key = (resource, kind, d.unit, d.proof_rule, d.source_ref, d.conditions)
            rule = rules.setdefault(key, len(rules))
            charges.append(dict(rule=rule, quantity=q, **({"allocation": d.allocation_id}
                                                        if d.allocation_id else {})))
        operations.append(dict(op_id=i, layer=items[0].layer, op=row["op"], family=family,
                               physical_tiles=row["physical_tiles"], template=template, demands=charges))
    expected = {"ROUTING_DEPENDENT_WEIGHT_COEFFICIENT": weights["expert_weight_bytes"],
                "ROUTING_DEPENDENT_CUBE_COEFFICIENT": 6*6144*4096,
                "ROUTING_DEPENDENT_NETWORK_COEFFICIENT": 6144*2}
    if (len(per_layer) != layers or None in per_layer or any(v != expected for v in per_layer.values())
            or fixed_tx+net["moe_min_remote_return_bytes"] != net["abi_min_tx_bytes"]
            or union_bytes(reads) != weights["common_weight_bytes"]+weights["shard_lmhead_bytes"]
            or sum(sum(op["physical_tiles"].values()) for op in operations) != inventory["tile_count"]):
        raise ValueError("rank-0 resource conservation failed")
    return dict(operations=operations, family_templates=templates, fixed_tx_B=fixed_tx,
                static_union_B=union_bytes(reads), per_moe_layer=per_layer,
                rules=[dict(resource=r, kind=k, unit=u, basis=b, source=src, conditions=c)
                       for r, k, u, b, src, c in rules],
                scope="rank-0 ABI template; alias by allocation, logical GM is not HBM, "
                      "per-row and per-key work is a coefficient; template edges apply per tile/peer")


def route_summary(by_rank, *, local_rows=None):
    """Unknown owner provenance allows at most eight local rows per expert."""
    remote = frozen.build_b8_resource_ledger(by_rank)["remote_return_rows_by_rank"]
    active = {r: sum(n > 0 for layer in groups for n in layer) for r, groups in by_rank.items()}
    routed = {r: sum(sum(layer) for layer in groups) for r, groups in by_rank.items()}
    actual = None
    if local_rows is not None:
        if set(local_rows) != set(by_rank):
            raise ValueError("missing rank in local routes")
        actual = {}
        for rank, groups in by_rank.items():
            local = 0
            for layer, origin in zip(groups, local_rows[rank], strict=True):
                for count, owned in zip(layer, origin, strict=True):
                    if integer(owned) > min(8, count) or count-owned > 7*8:
                        raise ValueError("impossible locally sourced rows")
                    local += owned
            actual[rank] = routed[rank]-local
    return dict(active=active, routed=routed, remote_lower=remote, remote_actual=actual,
                hottest_weight_rank=max(active, key=active.get), hottest_cube_rank=max(routed, key=routed.get))


def p4_windows(weights):
    trusted = receipts.load_p15_capture_evidence(ROUTES)
    windows, transfer, pairs = [], [], []
    for step in (8, 12, 16, 20):
        raw = trusted["by_step"][step]
        file = ROUTES/f"w8_routing_receipt_step{step}.json"
        old = json.loads(file.read_bytes())
        v2 = {**raw, **old, "schema_version": "w8_routing_receipt_v2",
              "same_window_observation": {**old["same_window_observation"], "endpoint": "target_graph_device"}}
        # Only the raw pairing and byte ledger are reused; recompute all times in v7.
        checked = receipts.validate_and_bound_w8_routing_receipt_v2(v2, capture_evidence=raw)
        if checked["status"] != "paired" or raw["kda_output_mode"] != "factors_only":
            raise ValueError("unverified P4 window")
        by_rank = {int(r): [tuple(b-a for a, b in zip((0, *g), g)) for g in groups]
                   for r, groups in raw["per_rank_layer_groups"].items()}
        routes = route_summary(by_rank)
        active, remote = routes["active"], routes["remote_lower"]
        ledger = checked["hbm_ledger_bytes"]
        expert = max(active.values())*weights["expert_weight_bytes"]
        if expert != ledger["routed_expert_weights"] or ledger["kda_full_state_write"]:
            raise ValueError("expert or state ledger mismatch")
        obs = max(Fraction(str(v)) for v in raw["per_rank_graph_device_ms"].values())
        lower = hbm_ms(sum(ledger.values()))
        key = digest(raw)
        pairs.append((obs, lower, key, key))
        windows.append(dict(step=step, identity=key, receipt_sha256=sha(file), active=active, routes=routes,
                            hbm_ledger_B=ledger, lower_ms=lower, kda="factors_only", status="paired",
                            routing_digest=digest(raw["per_rank_layer_groups"]),
                            comparison=compare(obs, lower, key, key)))
        cold = weights["common_weight_bytes"]+weights["shard_lmhead_bytes"]+expert
        extra = sum(ledger[k] for k in ("kda_seed_read", "li_unique_pool_read", "sfa_unique_kv_read"))
        transfer.append(dict(step=step, cold_weight_bytes=cold, cold_weight_lower_ms=hbm_ms(cold),
                             cold_seed_li_sfa_ms=hbm_ms(cold+extra), remote_rows_lower=remote,
                             b8_tx_us=tx_ns(75*7*(56*8+128+8*3264)+max(remote.values())*12288, 350)/1000,
                             status="unpaired", same_window_U=None, certified_instance_speedup=None,
                             bound_violation=None))
    return dict(source_sha256=trusted["tarball_sha256"], plan=trusted["owner_plan_sha256"],
                endpoint="target_graph_device", statistic="single_window_max_rank",
                conditions="P4 BS4 common bridge, full head, cold weights/seed/LI/unique KV",
                windows=windows, summary=compare_windows(pairs), p9b_counterfactual=transfer)


def graph_proof(identity, w, computation, network, head):
    levels = contracts(DT, identity)
    terms = [dict(system_weight_ms=hbm_ms(w["global_weight_bytes"])/8),
             dict(replicated_weight_ms=hbm_ms(w["semantic_weight_bytes"])/8),
             dict(hot_rank_ms=hbm_ms(w["rank_min_weight_bytes"])),
             dict(Cube_ms=computation["route_free"]["lower_ns"]/10**6,
                  network_ms=network["abi_min_tx_us"]/1000, k17_ms=head["chain_us"]/1000)]
    proofs = {}
    for i, c in enumerate(levels):
        parent = proofs[levels[i-1].tier] if i else None
        values = terms[i]
        lower = (inherit(levels[i-1], c, parent["lower_ms"], values.values()) if parent
                 else max(values.values()))
        proofs[c.tier] = dict(contract=c, contract_digest=c.identity, parent_digest=digest(parent) if parent else None,
                              proof_class=SKU, status="CONDITIONAL", lower_ms=lower, candidates=values,
                              source="raw capture + source-derived weights + W950",
                              capacity_conditions=[DT.rate("HBM").condition] +
                              (head["conditions"]+network["assumptions"] if i == 3 else []))
    return proofs


def build():
    devices = device_witnesses()
    witnesses = source_witnesses()
    inventory = frozen.extract_p9b_graph_inventory(frozen.load_p9b_capture())
    weights = frozen.build_p9b_weight_inventory(inventory)
    demands = frozen.build_p9b_operation_demands(inventory, weights)
    diag = frozen.extract_p9b_rank_timings(verify_applied_queues=True)
    identity = inventory["identity"]
    counts = Counter(op["op"] for op in inventory["operations"])
    layers = counts["glm53_10t_router_splitk_w8"]
    workload = diag["workload"]
    if (diag["critical"]["plan_sha256"] != identity["plan_sha256"] or diag["host"] != "npu-116"
            or (workload["prefix_tokens"], workload["window_rows"], workload["tensor_parallel"],
                workload["data_parallel"], workload["expert_parallel"]) != (8960, 8, 1, 8, 8)
            or len(demands) != 2452 or
            layers != 75 or counts["glm53_b8_send"] != layers or
            counts["glm53_b8_combine_fast"] + counts["glm53_b8_combine"] != layers):
        raise ValueError("P9-B identity or workload mismatch")
    cuts = actual_cuts(diag, inventory, weights)
    lm = frozen.build_lmhead_resource_ledger()
    head = weights["counts_by_category_bytes"]["K17 local shard"]
    if head != lm["shard_weight_bytes"]:
        raise ValueError("LMHead shard disagrees with geometry")
    w = weight_ledger(weights["common_bytes"], layers, head)
    comp = compute_ledger(demands, layers)
    net = {str(g): transport(lm, layers, g) for g in (350, 400)}
    index = resource_index(inventory, demands, w, net["350"], layers)
    k = {str(g): k17(lm, hbm_ms(w["rank_min_weight_bytes"]), g) for g in (350, 400)}
    tiers = graph_proof(identity, w, comp, net["350"], k["350"])
    obs = diag["critical"]
    expected = (identity["plan_sha256"], "target_graph_device", "median_window_max_rank")
    actual = (obs["plan_sha256"], obs["endpoint"], obs["stat_type"])
    comparisons = compare(obs["ms"], tiers["A_ABI"]["lower_ms"], actual, expected)
    summary = {field: inventory[field] for field in ("op_count", "tile_count", "node_count",
              "mix_count", "queue_occurrences", "family_counts", "source", "origin_evidence")}
    return dict(identity=identity, inventory=summary, devices=devices, sources=witnesses, resource_index=index,
                weight_inventory=dict(categories=weights["counts_by_category_bytes"],
                                      excluded=weights["excluded_from_common"],
                                      role_digest=digest(weights["per_input_allocations"]),
                                      identity_kind=weights["allocation_identity_kind"]),
                weights=w, tiers=tiers, compute=comp, network=net, k17=k, applied_queues=cuts,
                workload=diag["workload"], observation=obs, window_count=diag["window_count"],
                pooled_ms=diag["pooled"]["ms"], conditional_comparison=comparisons,
                p9b_instance=dict(status="unpaired", routing_digest=None, speedup_ceiling=None),
                p4=p4_windows(w),
                migration_ms={key: hbm_ms(w["rank_min_weight_bytes"], sku) for key, sku in REGISTRY.items()
                              if sku.a5})
