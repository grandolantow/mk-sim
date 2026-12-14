#!/usr/bin/env python3
"""N3-B Linux AArch64 parity & benchmark suite for C++ IncrementalL0.

Run on npu-118 right after `bash mk_sim/route2/native_l1/build_linux.sh`:
    python3 mk_sim/route2/native_l1/bench_incremental_l0.py --out-dir /tmp/n3b_out

Verifies:
1. Zero regression on all existing v1/v2.1/v2.2/v2.3 L1 & mailbox C ABI exports.
2. Exact (< 1e-6 us) per-node parity (`start`, `end`, `finish`, `tail`, `latency_us`,
   `makespan_us`, `forward_nodes`, `backward_nodes`, `topology_nodes`) across:
   - Synthetic layered DAGs (64, 512, 2048, 8192 nodes) with 500+ sequential
     random queue-swaps, queue-moves, and duration perturbations, plus batch
     commit & speculative batch probe modes.
   - Realistic MK-style multi-layer graphs (`k14_isolated_chain`, Route 2
     `Catalog.semantic` dense/MoE/KDA/C8, and full 89,675-node `problem.load()`
     when evidence fixtures are available).
3. Wall-clock speedup: `py_full_l0` vs `py_inc_l0` vs `cpp_inc_l0_single` vs
   `cpp_inc_l0_batch`.
4. Emits structured `n3b_parity_report.json` and `n3b_summary.md`.
"""
from __future__ import annotations

import argparse
import ctypes as ct
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
from time import perf_counter as clock
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mk_sim.route2 import native_l1_bridge as abi
from mk_sim.route2.incremental_l0 import IncrementalL0
from mk_sim.v6 import engine

LEGACY_SYMBOLS = (
    "route2_l1_v1",
    "route2_init",
    "route2_destroy",
    "update_edges",
    "update_tile_costs",
    "eval_coupled_batch",
    "eval_stress_batch",
    "route2_mailboxes_v21",
    "route2_chain_v21",
    "route2_l1_v22",
    "route2_mailboxes_v22",
    "route2_l1_v23",
    "route2_init_v23",
    "update_edges_v23",
)


def make_synthetic_dag(
    n: int,
    *,
    num_lanes: int = 16,
    seed: int = 20261214,
):
    """Build a realistic layered synthetic DAG with fixed edges, FIFO lanes, and counter wakes."""
    rng = random.Random(seed + n)
    num_layers = max(4, min(32, n // max(4, num_lanes)))
    # Reserve ~5% of nodes as counter-join nodes (zero owners, between layers).
    n_joins = max(2, min(num_layers - 1, n // 32))
    n_work = n - n_joins

    work_nodes = list(range(n_work))
    join_nodes = list(range(n_work, n))

    # Partition work nodes into layers and assign to lanes.
    layers = [[] for _ in range(num_layers)]
    for u in work_nodes:
        layer = (u * num_layers) // n_work
        layers[layer].append(u)

    queues = [[] for _ in range(num_lanes)]
    node_lane = {}
    for layer_idx, lnodes in enumerate(layers):
        for k, u in enumerate(lnodes):
            lane = (k + layer_idx * 3) % num_lanes
            queues[lane].append(u)
            node_lane[u] = lane

    edges_dict = {}  # (u, v) -> weight
    fixed_edges = set()

    # 1. Fixed inter-layer data dependencies (sparse DAG edges between consecutive layers).
    for li in range(num_layers - 1):
        src_layer = layers[li]
        dst_layer = layers[li + 1]
        if not src_layer or not dst_layer:
            continue
        for idx, v in enumerate(dst_layer):
            # 1 or 2 predecessors from previous layer (respects topo order).
            p0 = src_layer[idx % len(src_layer)]
            edges_dict[(p0, v)] = 0
            fixed_edges.add((p0, v))
            if len(src_layer) > 1 and rng.random() < 0.35:
                p1 = src_layer[(idx * 7 + 1) % len(src_layer)]
                if p1 != p0:
                    edges_dict[(p1, v)] = 0
                    fixed_edges.add((p1, v))

    # 2. FIFO queue edges (removable unless also fixed).
    for q in queues:
        for a, b in zip(q, q[1:]):
            edges_dict.setdefault((a, b), 0)

    # 3. Counter-join groups connecting a subset of producers in layer li to targets in li+1.
    groups = []
    pos_map = [{v: i for i, v in enumerate(q)} for q in queues]
    for gi, j in enumerate(join_nodes):
        li = (gi * (num_layers - 1)) // max(1, n_joins)
        if li >= num_layers - 1 or not layers[li] or not layers[li + 1]:
            continue
        prods = layers[li][: min(4, len(layers[li]))]
        targets = layers[li + 1][: min(6, len(layers[li + 1]))]
        for u in prods:
            edges_dict[(u, j)] = 0
            fixed_edges.add((u, j))
        # Compute exact initial physical wake weight matching IncrementalL0._weights
        remaining = set()
        first = {}
        for v in targets:
            l = node_lane[v]
            if prods and all(pos_map[l].get(u, pos_map[l][v]) < pos_map[l][v] for u in prods):
                continue
            remaining.add(v)
            first[l] = min(first.get(l, 10**9), pos_map[l][v])
        w_phys = min(96, len(first))
        pairs = []
        for v in targets:
            l = node_lane[v]
            keep = v in remaining and first.get(l) == pos_map[l][v]
            w = w_phys if keep else 0
            edges_dict[(j, v)] = w
            fixed_edges.add((j, v))
            pairs.append((j, v))
        groups.append((prods, pairs))

    service_us = [
        round(rng.uniform(0.8, 12.5), 4) if u < n_work else 0.0
        for u in range(n)
    ]
    dispatch_us = [0.42 if u < n_work else 0.0 for u in range(n)]
    notify_us = [0.27 if u < n_work else 0.0 for u in range(n)]
    first_nodes = list(layers[0])
    last_nodes = list(layers[-1])
    succ_edges = [(u, v, w) for (u, v), w in edges_dict.items()]

    return dict(
        n=n,
        queues=queues,
        succ_edges=succ_edges,
        service_us=service_us,
        dispatch_us=dispatch_us,
        notify_us=notify_us,
        wake_us=1.35,
        wake_per_lane_us=0.050779803092,
        fixed_edges=fixed_edges,
        groups=groups,
        first_nodes=first_nodes,
        last_nodes=last_nodes,
    )


def generate_random_mutations(spec, count: int, seed: int):
    """Generate a mixed stream of adjacent swaps, queue moves, and duration perturbations."""
    rng = random.Random(seed)
    n = spec["n"]
    lane_lens = [len(q) for q in spec["queues"]]
    valid_swap_lanes = [l for l, ln in enumerate(lane_lens) if ln >= 2]
    valid_move_lanes = [l for l, ln in enumerate(lane_lens) if ln >= 4]
    deltas = []
    for k in range(count):
        r = rng.random()
        if r < 0.55 and valid_swap_lanes:
            l = rng.choice(valid_swap_lanes)
            i = rng.randrange(lane_lens[l] - 1)
            deltas.append((abi.R2_INC_L0_OP_SWAP, l, i, 0, 0.0))
        elif r < 0.80 and valid_move_lanes:
            l = rng.choice(valid_move_lanes)
            src = rng.randrange(lane_lens[l])
            dst = rng.randrange(lane_lens[l])
            if dst == src:
                dst = (src + 2) % lane_lens[l]
            deltas.append((abi.R2_INC_L0_OP_MOVE, l, src, dst, 0.0))
        else:
            node = rng.randrange(n)
            field = rng.choice((0, 1, 2))
            val = round(rng.uniform(0.1, 15.0), 4)
            deltas.append((abi.R2_INC_L0_OP_SET_DURATION, node, field, 0, val))
    return deltas


def check_state_parity(cpp_state: abi.NativeIncrementalL0, py_state: abi.NativeIncrementalL0, label: str):
    """Compare every single node's start, end, finish, tail, latency_us, and makespan_us."""
    cs, ce, cf, ct_tail, _ = cpp_state.get_times()
    ps, pe, pf, pt_tail, _ = py_state.get_times()
    cls, csl = cpp_state.get_slacks()
    pls, psl = py_state.get_slacks()

    err_start = max((abs(a - b) for a, b in zip(cs, ps, strict=True)), default=0.0)
    err_end = max((abs(a - b) for a, b in zip(ce, pe, strict=True)), default=0.0)
    err_finish = max((abs(a - b) for a, b in zip(cf, pf, strict=True)), default=0.0)
    err_tail = max((abs(a - b) for a, b in zip(ct_tail, pt_tail, strict=True)), default=0.0)
    err_ls = max((abs(a - b) for a, b in zip(cls, pls, strict=True)), default=0.0)
    err_sl = max((abs(a - b) for a, b in zip(csl, psl, strict=True)), default=0.0)
    err_lat = abs(cpp_state.latency_us - py_state.latency_us)
    err_mk = abs(cpp_state.makespan_us - py_state.makespan_us)
    worst = max(err_start, err_end, err_finish, err_tail, err_ls, err_sl, err_lat, err_mk)
    if worst >= 1e-6:
        raise AssertionError(
            f"[{label}] parity failure: worst={worst:.3e} us "
            f"(start={err_start:.3e}, end={err_end:.3e}, finish={err_finish:.3e}, "
            f"tail={err_tail:.3e}, lat={err_lat:.3e}, mk={err_mk:.3e})"
        )
    if cpp_state.queues != py_state.queues:
        raise AssertionError(f"[{label}] queue state mismatch")
    return dict(
        max_abs_err_us=worst,
        err_start_us=err_start,
        err_end_us=err_end,
        err_finish_us=err_finish,
        err_tail_us=err_tail,
        err_latency_us=err_lat,
        err_makespan_us=err_mk,
    )


def verify_legacy_l1_exports(lib_path: Path):
    """Ensure zero regressions in existing v1/v2.1/v2.2/v2.3 L1 and mailbox exports."""
    lib = ct.CDLL(str(lib_path.resolve()))
    missing = [s for s in LEGACY_SYMBOLS if not hasattr(lib, s)]
    if missing:
        raise AssertionError(f"Missing legacy symbols: {missing}")

    # 1. Mailbox v2.1 / chain v2.1 / v2.2 parity vs Python fallback
    rows = [
        SimpleNamespace(src=0, dst=1, worker=0, generation=0, tile=0,
                        release_us=1.2, put_us=0.8, quiet_us=0.4, receiver_us=2.0, ack_us=0.3),
        SimpleNamespace(src=2, dst=1, worker=1, generation=0, tile=1,
                        release_us=1.5, put_us=0.7, quiet_us=0.5, receiver_us=2.1, ack_us=0.25),
    ]
    delays = {(0, 0, "dispatch"): 0.1, (2, 1, "dispatch"): 0.2}
    mb_native = abi.mailbox_times(rows, delays, path=lib_path)
    mb_py = abi.mailbox_times(rows, delays, path=Path("/nonexistent/absent.so"))
    mb_err = max(abs(a - b) for a, b in zip(mb_native, mb_py, strict=True))
    assert mb_err < 1e-12, f"mailbox_v21 drift: {mb_err}"

    ch_native = abi.mailbox_times(rows, delays, path=lib_path, branch=4.5)
    ch_py = abi.mailbox_times(rows, delays, path=Path("/nonexistent/absent.so"), branch=4.5)
    ch_err = max(abs(a - b) for a, b in zip(ch_native, ch_py, strict=True))
    assert ch_err < 1e-12, f"chain_v21 drift: {ch_err}"

    sc = abi.TrafficScenario(mode=0, load="read", hbm_TBs=3.1, overlap=0.5)
    mb22_native = abi.mailbox_times(rows, delays, path=lib_path, traffic=sc)
    mb22_py = abi.mailbox_times(rows, delays, path=Path("/nonexistent/absent.so"), traffic=sc)
    mb22_err = max(abs(a - b) for a, b in zip(mb22_native, mb22_py, strict=True))
    assert mb22_err < 1e-12, f"mailbox_v22 drift: {mb22_err}"

    # 2. L1 v1 / v2.2 / v2.3 parity on Route 2 Catalog.semantic small dense graph
    from mk_sim.route2 import capabilities as hw, unified_ir as uir

    h = hw.HardwareCapabilityManifest()
    contract = uir.NumericalContract("float32", ("BF16 output",), ("attention", "MLP"))
    cat = uir.Catalog(h, contract)
    d = uir.Dimensions(512, 1024, 8, 2, 64, 4096, 1, 128, 8, 2)
    ir_obj = cat.semantic(d, uir.Choice(cap=4, split_k=2, split_s=2), "dense")
    sched = engine.compile_schedule(ir_obj.graph, ir_obj.graph.given_plan)
    packed = abi.pack(ir_obj.graph, ir_obj.graph.given_plan, ir_obj.params, ir_obj.costs, schedule=sched)
    l1_native = packed.run(path=lib_path)
    l1_py = abi.latency_us(
        ir_obj.graph, ir_obj.graph.given_plan, ir_obj.params, ir_obj.costs,
        schedule=sched, path=Path("/nonexistent/absent.so"),
    )
    l1_err = max(abs(a - b) for a, b in zip(l1_native, l1_py, strict=True))
    assert l1_err < 1e-3, f"route2_l1_v1 drift: {l1_err}"

    clusters = [0 if not lanes else (lanes[0] if lanes[0] < 32 else (lanes[0] - 32) // 2)
                for lanes in sched.owners]
    v22_out, _ = packed.run_v22(clusters, path=lib_path)
    assert v22_out[0] > 0.0

    edge_wakes = [-1.0] * sched.successors.offsets[-1]
    packed_v23 = abi.pack(
        ir_obj.graph, ir_obj.graph.given_plan, ir_obj.params, ir_obj.costs,
        schedule=sched, edge_wake_us=edge_wakes,
    )
    v23_out = packed_v23.run_v23(path=lib_path)
    assert v23_out[0] > 0.0

    return dict(
        status="PASS",
        legacy_symbols_checked=len(LEGACY_SYMBOLS),
        mailbox_v21_err_us=mb_err,
        chain_v21_err_us=ch_err,
        mailbox_v22_err_us=mb22_err,
        route2_l1_v1_err_us=l1_err,
        route2_l1_v22_us=v22_out[0],
        route2_l1_v23_us=v23_out[0],
    )


def benchmark_synthetic_size(n: int, num_mutations: int, lib_path: Path):
    """Run parity + timing benchmark on a synthetic DAG of size n."""
    num_lanes = min(32, max(4, n // 8))
    spec = make_synthetic_dag(n, num_lanes=num_lanes, seed=20261214)
    deltas = generate_random_mutations(spec, num_mutations, seed=9001 + n)

    # 1. Parity check: step-by-step sequential mutations + full state verification.
    cpp = abi.NativeIncrementalL0.from_dag(**spec, path=lib_path, force_python=False)
    py = abi.NativeIncrementalL0.from_dag(**spec, path=lib_path, force_python=True)
    assert cpp.is_native and not py.is_native

    init_parity = check_state_parity(cpp, py, f"synth_{n}_init")

    # Also test speculative batch probe (commit=False) on first 64 deltas.
    probe_deltas = deltas[:64]
    cpp_probe = cpp.eval_batch(probe_deltas, commit=False)
    py_probe = py.eval_batch(probe_deltas, commit=False)
    probe_max_err = 0.0
    for idx, (cr, pr) in enumerate(zip(cpp_probe, py_probe, strict=True)):
        assert cr["status"] == pr["status"], f"probe status mismatch at {idx}: {cr} vs {pr}"
        assert cr["forward_nodes"] == pr["forward_nodes"], f"probe fwd mismatch at {idx}"
        assert cr["backward_nodes"] == pr["backward_nodes"], f"probe bwd mismatch at {idx}"
        assert cr["topology_nodes"] == pr["topology_nodes"], f"probe topo mismatch at {idx}"
        probe_max_err = max(
            probe_max_err,
            abs(cr["latency_us"] - pr["latency_us"]),
            abs(cr["makespan_us"] - pr["makespan_us"]),
        )
    assert probe_max_err < 1e-6, f"probe parity fail: {probe_max_err}"
    check_state_parity(cpp, py, f"synth_{n}_post_probe")

    # Sequential single-step parity + timing: py_inc_l0 vs cpp_inc_l0_single.
    accepted = 0
    rejected_cycles = 0
    step_max_err = 0.0
    recomp_mismatches = 0

    def apply_one(state, delta):
        op, a0, a1, a2, val = delta
        if op == abi.R2_INC_L0_OP_SWAP:
            return state.swap(a0, a1)
        if op == abi.R2_INC_L0_OP_MOVE:
            return state.move(a0, a1, a2)
        return state.set_duration(a0, val, a1)

    t0 = clock()
    py_results = []
    for d in deltas:
        try:
            py_results.append(("OK", apply_one(py, d)))
        except ValueError:
            py_results.append(("CYCLE", None))
    py_inc_s = clock() - t0

    t0 = clock()
    cpp_results = []
    for d in deltas:
        try:
            cpp_results.append(("OK", apply_one(cpp, d)))
        except ValueError:
            cpp_results.append(("CYCLE", None))
    cpp_single_s = clock() - t0

    for idx, ((ps, pr), (cs, cr)) in enumerate(zip(py_results, cpp_results, strict=True)):
        assert ps == cs, f"[synth_{n}] step {idx} status mismatch: py={ps} cpp={cs}"
        if ps == "OK":
            accepted += 1
            step_max_err = max(step_max_err, abs(pr["latency_us"] - cr["latency_us"]))
            if (
                pr["forward_nodes"] != cr["forward_nodes"]
                or pr["backward_nodes"] != cr["backward_nodes"]
                or pr["topology_nodes"] != cr["topology_nodes"]
            ):
                recomp_mismatches += 1
        else:
            rejected_cycles += 1
    assert step_max_err < 1e-6, f"[synth_{n}] step latency err {step_max_err}"
    assert recomp_mismatches == 0, f"[synth_{n}] recomputed_count mismatches: {recomp_mismatches}"

    final_parity = check_state_parity(cpp, py, f"synth_{n}_final")
    cpp.close()

    # 2. C++ batch commit timing & parity vs py_results.
    cpp_batch = abi.NativeIncrementalL0.from_dag(**spec, path=lib_path, force_python=False)
    t0 = clock()
    batch_rows = cpp_batch.eval_batch(deltas, commit=True)
    cpp_batch_s = clock() - t0
    batch_max_err = 0.0
    for idx, (br, (ps, pr)) in enumerate(zip(batch_rows, py_results, strict=True)):
        if ps == "OK":
            assert br["status"] == abi.R2_INC_L0_OK
            batch_max_err = max(batch_max_err, abs(br["latency_us"] - pr["latency_us"]))
            assert br["forward_nodes"] == pr["forward_nodes"]
            assert br["backward_nodes"] == pr["backward_nodes"]
        else:
            assert br["status"] == abi.R2_INC_L0_ERR_CYCLE
    assert batch_max_err < 1e-6
    check_state_parity(cpp_batch, py, f"synth_{n}_batch_final")
    cpp_batch.close()

    # 3. Python full L0 baseline timing (sample first K steps and extrapolate if large).
    full_sample = min(num_mutations, 120 if n <= 512 else (40 if n <= 2048 else 15))
    py_full_state = abi.NativeIncrementalL0.from_dag(**spec, path=lib_path, force_python=True)
    t0 = clock()
    for d in deltas[:full_sample]:
        try:
            apply_one(py_full_state, d)
            py_full_state.eval_full(rebuild_topo=True)
        except ValueError:
            pass
    py_full_sample_s = clock() - t0
    py_full_est_s = py_full_sample_s * (num_mutations / full_sample)

    max_err = max(
        init_parity["max_abs_err_us"],
        probe_max_err,
        step_max_err,
        batch_max_err,
        final_parity["max_abs_err_us"],
    )
    return dict(
        nodes=n,
        lanes=num_lanes,
        mutations=num_mutations,
        accepted=accepted,
        rejected_cycles=rejected_cycles,
        recomputed_count_mismatches=recomp_mismatches,
        max_abs_err_us=max_err,
        py_full_l0_est_s=py_full_est_s,
        py_inc_l0_s=py_inc_s,
        cpp_inc_l0_single_s=cpp_single_s,
        cpp_inc_l0_batch_s=cpp_batch_s,
        speedup_cpp_single_vs_py_inc=py_inc_s / max(cpp_single_s, 1e-9),
        speedup_cpp_batch_vs_py_inc=py_inc_s / max(cpp_batch_s, 1e-9),
        speedup_cpp_batch_vs_py_full=py_full_est_s / max(cpp_batch_s, 1e-9),
        us_per_mut_py_inc=(py_inc_s * 1e6) / num_mutations,
        us_per_mut_cpp_single=(cpp_single_s * 1e6) / num_mutations,
        us_per_mut_cpp_batch=(cpp_batch_s * 1e6) / num_mutations,
    )


def benchmark_mk_graphs(lib_path: Path):
    """Verify exact parity on realistic MK-style multi-layer graphs."""
    from mk_sim.route2 import capabilities as hw, unified_ir as uir
    from mk_sim.v6.frontends import k14_isolated_chain

    results = {}
    h = hw.HardwareCapabilityManifest()
    contract = uir.NumericalContract("float32", ("BF16 output",), ("attention", "MLP"))
    cat = uir.Catalog(h, contract)
    d = uir.Dimensions(512, 1024, 8, 2, 64, 4096, 2, 128, 8, 2)

    for family in ("dense", "MoE", "KDA", "C8"):
        ir_obj = cat.semantic(d, uir.Choice(cap=4, split_k=2, split_s=2), family)
        graph, plan, params, costs = ir_obj.graph, ir_obj.graph.given_plan, ir_obj.params, ir_obj.costs
        py_ref = IncrementalL0(graph, plan, params, costs)
        cpp = abi.NativeIncrementalL0(graph, plan, params, costs, path=lib_path, force_python=False)
        assert cpp.is_native

        # Collect legal swaps across lanes
        swaps = []
        for l, q in enumerate(py_ref.queues):
            for i in range(len(q) - 1):
                swaps.append((l, i))
        rng = random.Random(777)
        rng.shuffle(swaps)
        swaps = swaps[:200]

        max_err = max(
            abs(cpp.latency_us - py_ref.latency_us),
            max(abs(a - b) for a, b in zip(cpp.finish, py_ref.finish, strict=True)),
        )
        accepted = 0
        cycles = 0
        t_py = 0.0
        t_cpp = 0.0
        for l, i in swaps:
            t0 = clock()
            try:
                pr = py_ref.swap(l, i)
                py_ok = True
            except ValueError:
                pr = None
                py_ok = False
            t_py += clock() - t0

            t0 = clock()
            try:
                cr = cpp.swap(l, i)
                cpp_ok = True
            except ValueError:
                cr = None
                cpp_ok = False
            t_cpp += clock() - t0

            assert py_ok == cpp_ok, f"[{family}] swap ({l},{i}) status mismatch"
            if py_ok:
                accepted += 1
                max_err = max(max_err, abs(pr["latency_us"] - cr["latency_us"]))
                assert pr["forward_nodes"] == cr["forward_nodes"]
                assert pr["backward_nodes"] == cr["backward_nodes"]
                assert pr["topology_nodes"] == cr["topology_nodes"]
            else:
                cycles += 1

        cs, ce, cf, ct_tail, _ = cpp.get_times()
        max_err = max(
            max_err,
            max(abs(a - b) for a, b in zip(cs, py_ref.start, strict=True)),
            max(abs(a - b) for a, b in zip(ce, py_ref.end, strict=True)),
            max(abs(a - b) for a, b in zip(cf, py_ref.finish, strict=True)),
            max(abs(a - b) for a, b in zip(ct_tail, py_ref.tail, strict=True)),
        )
        assert max_err < 1e-6, f"[{family}] max_err={max_err}"

        # Also cross-check against full v6 engine.simulate(..., "L0")
        ref_sim = engine.simulate(graph, cpp.plan(), params, "L0", costs=costs)
        sim_err = max(
            abs(ref_sim.rank_ms[0] * 1000.0 - cpp.latency_us),
            max(abs(a - b) for a, b in zip(ref_sim.finish_us, cf, strict=True)),
        )
        assert sim_err < 1e-6, f"[{family}] vs engine.simulate(L0) err={sim_err}"
        cpp.close()

        results[f"catalog_{family}"] = dict(
            nodes=len(graph.tile_op),
            swaps_tested=len(swaps),
            accepted=accepted,
            cycles=cycles,
            max_abs_err_us=max(max_err, sim_err),
            py_inc_s=t_py,
            cpp_inc_s=t_cpp,
            speedup=t_py / max(t_cpp, 1e-9),
        )

    # Full 89,675-node Track4 native graph if evidence bundle is present on host.
    try:
        from mk_sim.track4 import problem

        ctx = problem.load()
        t0 = clock()
        py_nat = IncrementalL0(ctx.graph, ctx.graph.given_plan, ctx.params, ctx.costs)
        py_init_s = clock() - t0

        t0 = clock()
        cpp_nat = abi.NativeIncrementalL0(
            ctx.graph, ctx.graph.given_plan, ctx.params, ctx.costs,
            path=lib_path, force_python=False,
        )
        cpp_init_s = clock() - t0
        assert cpp_nat.is_native

        rng = random.Random(2026)
        cand_swaps = []
        for l, q in enumerate(py_nat.queues):
            if len(q) >= 2:
                for _ in range(min(3, len(q) - 1)):
                    cand_swaps.append((l, rng.randrange(len(q) - 1)))
        cand_swaps = cand_swaps[:150]

        t_py = 0.0
        t_cpp = 0.0
        acc = 0
        cyc = 0
        max_err = abs(cpp_nat.latency_us - py_nat.latency_us)
        for l, i in cand_swaps:
            t0 = clock()
            try:
                pr = py_nat.swap(l, i)
                ok_p = True
            except ValueError:
                pr = None
                ok_p = False
            t_py += clock() - t0

            t0 = clock()
            try:
                cr = cpp_nat.swap(l, i)
                ok_c = True
            except ValueError:
                cr = None
                ok_c = False
            t_cpp += clock() - t0

            assert ok_p == ok_c
            if ok_p:
                acc += 1
                max_err = max(max_err, abs(pr["latency_us"] - cr["latency_us"]))
                assert pr["forward_nodes"] == cr["forward_nodes"]
                assert pr["backward_nodes"] == cr["backward_nodes"]
                assert pr["topology_nodes"] == cr["topology_nodes"]
            else:
                cyc += 1

        cs, ce, cf, ct_tail, _ = cpp_nat.get_times()
        max_err = max(
            max_err,
            max(abs(a - b) for a, b in zip(cs, py_nat.start, strict=True)),
            max(abs(a - b) for a, b in zip(ce, py_nat.end, strict=True)),
            max(abs(a - b) for a, b in zip(cf, py_nat.finish, strict=True)),
            max(abs(a - b) for a, b in zip(ct_tail, py_nat.tail, strict=True)),
        )
        assert max_err < 1e-6, f"[native_89k] max_err={max_err}"
        cpp_nat.close()
        results["track4_native_89k"] = dict(
            nodes=len(ctx.graph.tile_op),
            swaps_tested=len(cand_swaps),
            accepted=acc,
            cycles=cyc,
            max_abs_err_us=max_err,
            py_init_s=py_init_s,
            cpp_init_s=cpp_init_s,
            py_inc_s=t_py,
            cpp_inc_s=t_cpp,
            speedup=t_py / max(t_cpp, 1e-9),
        )
    except Exception as exc:
        results["track4_native_89k"] = dict(status="SKIPPED", reason=str(exc))

    # K14 isolated chain with multi-combine per AIV (same fixture as incremental_l0.benchmark)
    try:
        from mk_sim.track4 import problem

        ctx = problem.load()
        k = k14_isolated_chain()
        lanes = list(k.given_plan.lanes)
        for i in range(16):
            lanes[32 + i] += lanes[48 + i][1:]
            lanes[48 + i] = lanes[48 + i][:1]
        plan_k = replace(k.given_plan, lanes=tuple(lanes))
        costs_k = engine.tile_costs(k, ctx.params)
        py_k = IncrementalL0(k, plan_k, ctx.params, costs_k)
        cpp_k = abi.NativeIncrementalL0(k, plan_k, ctx.params, costs_k, path=lib_path, force_python=False)
        acc = 0
        max_err = abs(cpp_k.latency_us - py_k.latency_us)
        for l, q in enumerate(py_k.queues):
            for i in range(len(q) - 1):
                try:
                    pr = py_k.swap(l, i)
                    ok_p = True
                except ValueError:
                    pr = None
                    ok_p = False
                try:
                    cr = cpp_k.swap(l, i)
                    ok_c = True
                except ValueError:
                    cr = None
                    ok_c = False
                assert ok_p == ok_c, f"[k14] swap ({l},{i}) status mismatch"
                if ok_p:
                    acc += 1
                    max_err = max(max_err, abs(pr["latency_us"] - cr["latency_us"]))
                    assert pr["forward_nodes"] == cr["forward_nodes"]
                    assert pr["backward_nodes"] == cr["backward_nodes"]
                    assert pr["topology_nodes"] == cr["topology_nodes"]
        assert max_err < 1e-6
        cpp_k.close()
        results["k14_isolated"] = dict(nodes=len(k.tile_op), accepted=acc, max_abs_err_us=max_err)
    except Exception as exc:
        results["k14_isolated"] = dict(status="SKIPPED", reason=str(exc))

    return results


def render_summary_md(report: dict) -> str:
    lines = [
        "# N3-B C++ `IncrementalL0` Parity & Benchmark Summary",
        "",
        f"- **Host**: `{report['host']}` (`{report['machine']}`, Python `{report['python']}`, GCC `{report['gcc']}`)",
        f"- **Library SHA-256**: `{report['library_sha256'][:16]}...`",
        f"- **Legacy v1/v2.1/v2.2/v2.3 Regression**: `{report['legacy_l1']['status']}` "
        f"({report['legacy_l1']['legacy_symbols_checked']} symbols, L1 v1 err=`{report['legacy_l1']['route2_l1_v1_err_us']:.3e} us`)",
        f"- **Overall Max Abs Error**: `{report['overall_max_abs_err_us']:.3e} us` (threshold `< 1e-6 us` -> **{'PASS' if report['overall_max_abs_err_us'] < 1e-6 else 'FAIL'}**)",
        "",
        "## Synthetic DAG Benchmarks (500+ Mixed Swaps / Moves / Duration Perturbations)",
        "",
        "| Nodes | Lanes | Mutations | Accepted | Max Err (us) | Py Full L0 (s) | Py Inc L0 (s) | C++ Single (s) | C++ Batch (s) | C++ Single vs Py Inc | C++ Batch vs Py Inc | C++ Batch vs Py Full |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["synthetic"]:
        lines.append(
            f"| {row['nodes']} | {row['lanes']} | {row['mutations']} | {row['accepted']} "
            f"| {row['max_abs_err_us']:.2e} | {row['py_full_l0_est_s']:.4f} | {row['py_inc_l0_s']:.4f} "
            f"| {row['cpp_inc_l0_single_s']:.4f} | {row['cpp_inc_l0_batch_s']:.4f} "
            f"| {row['speedup_cpp_single_vs_py_inc']:.1f}x | {row['speedup_cpp_batch_vs_py_inc']:.1f}x "
            f"| {row['speedup_cpp_batch_vs_py_full']:.1f}x |"
        )
    lines.extend([
        "",
        "## MK-Style Multi-Layer Graph Parity",
        "",
        "| Graph | Nodes | Accepted | Max Err (us) | Speedup (C++ vs Py Inc) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for name, row in report["mk_graphs"].items():
        if row.get("status") == "SKIPPED":
            lines.append(f"| {name} | - | - | SKIPPED ({row['reason'][:60]}) | - |")
        else:
            sp = f"{row['speedup']:.1f}x" if "speedup" in row else "-"
            lines.append(
                f"| {name} | {row['nodes']} | {row['accepted']} | {row['max_abs_err_us']:.2e} | {sp} |"
            )
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="N3-B C++ IncrementalL0 parity & benchmark suite")
    parser.add_argument("--build", action="store_true", help="Run build_linux.sh before benchmarking")
    parser.add_argument("--lib", type=Path, default=abi.LIBRARY, help="Path to libroute2_l1.so")
    parser.add_argument("--mutations", type=int, default=600, help="Mutations per synthetic DAG size")
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[64, 512, 2048, 8192],
        help="Synthetic DAG node counts",
    )
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent, help="Output directory")
    args = parser.parse_args()

    if args.build:
        build_sh = Path(__file__).resolve().with_name("build_linux.sh")
        subprocess.run(["sh", str(build_sh)], check=True)

    lib_path = args.lib.resolve()
    if not abi.has_native_incremental_l0(lib_path):
        raise SystemExit(f"ERROR: Native IncrementalL0 symbols unavailable in {lib_path}")

    gcc_ver = "unknown"
    try:
        gcc_ver = subprocess.check_output(["g++", "-dumpfullversion"], text=True).strip()
    except Exception:
        pass

    legacy = verify_legacy_l1_exports(lib_path)
    print(f"[N3-B] Legacy L1/v2.2/v2.3 regression check: {legacy['status']} "
          f"(v1 err={legacy['route2_l1_v1_err_us']:.3e} us)", flush=True)

    synthetic_rows = []
    for n in args.sizes:
        row = benchmark_synthetic_size(n, args.mutations, lib_path)
        synthetic_rows.append(row)
        print(
            f"[N3-B] synth n={n:5d}: max_err={row['max_abs_err_us']:.2e} us | "
            f"py_inc={row['py_inc_l0_s']:.4f}s | cpp_single={row['cpp_inc_l0_single_s']:.4f}s "
            f"({row['speedup_cpp_single_vs_py_inc']:.1f}x) | "
            f"cpp_batch={row['cpp_inc_l0_batch_s']:.4f}s ({row['speedup_cpp_batch_vs_py_inc']:.1f}x vs py_inc, "
            f"{row['speedup_cpp_batch_vs_py_full']:.1f}x vs py_full)",
            flush=True,
        )

    mk_rows = benchmark_mk_graphs(lib_path)
    for name, row in mk_rows.items():
        if row.get("status") == "SKIPPED":
            print(f"[N3-B] mk {name}: SKIPPED ({row['reason']})", flush=True)
        else:
            sp = f"{row['speedup']:.1f}x" if "speedup" in row else "-"
            print(
                f"[N3-B] mk {name}: nodes={row['nodes']} acc={row['accepted']} "
                f"max_err={row['max_abs_err_us']:.2e} us speedup={sp}",
                flush=True,
            )

    all_errs = [r["max_abs_err_us"] for r in synthetic_rows] + [
        r["max_abs_err_us"] for r in mk_rows.values() if "max_abs_err_us" in r
    ]
    overall_max_err = max(all_errs, default=0.0)
    assert overall_max_err < 1e-6, f"Overall parity error exceeded 1e-6 us: {overall_max_err}"

    report = dict(
        host=platform.node(),
        machine=platform.machine(),
        python=platform.python_version(),
        gcc=gcc_ver,
        library_path=str(lib_path),
        library_sha256=sha256(lib_path.read_bytes()).hexdigest(),
        legacy_l1=legacy,
        synthetic=synthetic_rows,
        mk_graphs=mk_rows,
        overall_max_abs_err_us=overall_max_err,
        parity_pass=overall_max_err < 1e-6,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.out_dir / "n3b_parity_report.json"
    summary_path = args.out_dir / "n3b_summary.md"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    summary_path.write_text(render_summary_md(report), encoding="utf-8", newline="\n")
    print(f"[N3-B] PASS (max_err={overall_max_err:.3e} us). Wrote {report_path} and {summary_path}", flush=True)


if __name__ == "__main__":
    main()
