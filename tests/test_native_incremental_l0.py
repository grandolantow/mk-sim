"""Local Windows/Linux unit tests for N3-B C++ IncrementalL0 bridge & C ABI contracts."""
import ctypes as ct
from pathlib import Path
import py_compile
import random
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mk_sim.route2 import capabilities as hw, native_l1_bridge as abi, unified_ir as uir
from mk_sim.route2.incremental_l0 import IncrementalL0
from mk_sim.route2.native_l1 import bench_incremental_l0 as bench
from mk_sim.v6 import engine

CPP_PATH = ROOT / "mk_sim" / "route2" / "native_l1" / "route2_l1.cpp"
BUILD_SH_PATH = ROOT / "mk_sim" / "route2" / "native_l1" / "build_linux.sh"
BENCH_PATH = ROOT / "mk_sim" / "route2" / "native_l1" / "bench_incremental_l0.py"
BRIDGE_PATH = ROOT / "mk_sim" / "route2" / "native_l1_bridge.py"

LEGACY_C_SYMBOLS = (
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

EXPECTED_INC_L0_ARITY = {
    "r2_inc_l0_create": 24,
    "r2_inc_l0_destroy": 1,
    "r2_inc_l0_clone": 1,
    "r2_inc_l0_eval_full": 3,
    "r2_inc_l0_eval_delta": 7,
    "r2_inc_l0_eval_batch": 5,
    "r2_inc_l0_get_times": 6,
    "r2_inc_l0_get_slacks": 3,
    "r2_inc_l0_get_queues": 3,
    "r2_inc_l0_get_order": 2,
}


class TestNativeIncrementalL0ABI(unittest.TestCase):
    def test_ctypes_struct_layouts(self):
        self.assertEqual(ct.sizeof(abi.R2IncL0Result), 32)
        self.assertEqual(ct.sizeof(abi.R2IncL0Delta), 24)

    def test_feature_detect_absent_library(self):
        self.assertFalse(abi.has_native_incremental_l0(ROOT / "nonexistent_libroute2_l1.so"))

    def test_cpp_extern_c_symbols_and_signatures(self):
        src = CPP_PATH.read_text(encoding="utf-8")
        # Every legacy symbol must remain exported (100% backward compatibility).
        for sym in LEGACY_C_SYMBOLS:
            pat = rf'extern\s+"C"\s+[^({{;]*\b{re.escape(sym)}\s*\('
            self.assertRegex(src, pat, f"Missing legacy extern C symbol {sym}")

        # Every new IncrementalL0 symbol must be exported as noexcept with exact arity.
        self.assertEqual(set(abi.R2_INC_L0_SYMBOLS), set(EXPECTED_INC_L0_ARITY.keys()))
        for sym, expected_arity in EXPECTED_INC_L0_ARITY.items():
            pat = rf'extern\s+"C"\s+[^({{;]*\b{re.escape(sym)}\s*\(([^)]*)\)\s*noexcept\s*\{{'
            m = re.search(pat, src, flags=re.DOTALL)
            self.assertIsNotNone(m, f"Missing or non-noexcept extern C symbol {sym}")
            raw_params = m.group(1).strip()
            params = [p.strip() for p in raw_params.split(",") if p.strip()]
            self.assertEqual(
                len(params),
                expected_arity,
                f"Arity mismatch for {sym}: got {len(params)}, expected {expected_arity}",
            )

        # Static layout assertions exist in C++ source.
        self.assertIn("static_assert(sizeof(R2IncL0Result) == 32", src)
        self.assertIn("static_assert(sizeof(R2IncL0Delta) == 24", src)

    def test_unix_lf_and_build_scripts(self):
        for path in (CPP_PATH, BUILD_SH_PATH, BENCH_PATH, BRIDGE_PATH, Path(__file__)):
            raw = path.read_bytes()
            self.assertNotIn(b"\r\n", raw, f"CRLF line endings found in {path.name}")

        build_txt = BUILD_SH_PATH.read_text(encoding="utf-8")
        for flag in ("-std=c++17", "-fno-fast-math", "-ffp-contract=off", "-Werror", "-Wall", "-Wextra"):
            self.assertIn(flag, build_txt)

        py_compile.compile(str(BRIDGE_PATH), doraise=True)
        py_compile.compile(str(BENCH_PATH), doraise=True)


class TestNativeIncrementalL0FallbackParity(unittest.TestCase):
    def test_fallback_exact_parity_catalog_graphs(self):
        h = hw.HardwareCapabilityManifest()
        contract = uir.NumericalContract("float32", ("BF16 output",), ("attention", "MLP"))
        cat = uir.Catalog(h, contract)
        d = uir.Dimensions(512, 1024, 8, 2, 64, 4096, 1, 128, 8, 2)

        for family in ("dense", "MoE", "KDA", "C8"):
            ir_obj = cat.semantic(d, uir.Choice(cap=4, split_k=2, split_s=2), family)
            graph, plan, params, costs = ir_obj.graph, ir_obj.graph.given_plan, ir_obj.params, ir_obj.costs
            ref = IncrementalL0(graph, plan, params, costs)
            wrap = abi.NativeIncrementalL0(
                graph, plan, params, costs, path=ROOT / "absent.so", force_python=True
            )
            self.assertFalse(wrap.is_native)
            self.assertEqual(wrap.latency_us, ref.latency_us)
            self.assertEqual(wrap.start, ref.start)
            self.assertEqual(wrap.end, ref.end)
            self.assertEqual(wrap.finish, ref.finish)
            self.assertEqual(wrap.tail, ref.tail)

            swaps = [(l, i) for l, q in enumerate(ref.queues) for i in range(len(q) - 1)]
            rng = random.Random(101)
            rng.shuffle(swaps)
            for l, i in swaps[:40]:
                try:
                    r_ref = ref.swap(l, i)
                    ok_ref = True
                except ValueError:
                    r_ref = None
                    ok_ref = False
                try:
                    r_wrap = wrap.swap(l, i)
                    ok_wrap = True
                except ValueError:
                    r_wrap = None
                    ok_wrap = False
                self.assertEqual(ok_ref, ok_wrap)
                if ok_ref:
                    self.assertEqual(r_wrap, r_ref)

            self.assertEqual(wrap.start, ref.start)
            self.assertEqual(wrap.end, ref.end)
            self.assertEqual(wrap.finish, ref.finish)
            self.assertEqual(wrap.tail, ref.tail)
            self.assertEqual(wrap.queues, ref.queues)
            self.assertEqual(wrap.plan().lanes, ref.plan().lanes)
            for u in range(min(32, wrap.n)):
                self.assertEqual(wrap.latest_start(u), ref.latest_start(u))
                self.assertEqual(wrap.slack(u), ref.slack(u))

            # Cross-check against full v6 L0 engine
            sim = engine.simulate(graph, wrap.plan(), params, "L0", costs=costs)
            self.assertLess(abs(sim.rank_ms[0] * 1000.0 - wrap.latency_us), 1e-6)
            self.assertLess(max(abs(a - b) for a, b in zip(sim.finish_us, wrap.finish, strict=True)), 1e-6)
            wrap.close()

    def test_synthetic_dag_swaps_moves_durations_batch_and_clone(self):
        spec = bench.make_synthetic_dag(64, num_lanes=8, seed=20261214)
        deltas = bench.generate_random_mutations(spec, 160, seed=4242)

        state = abi.NativeIncrementalL0.from_dag(**spec, force_python=True)

        # Speculative batch probe must leave state 100% unchanged (times, queues, and topo order).
        before_times = state.get_times()
        before_queues = [list(q) for q in state.queues]
        before_order = list(state.order)
        probe_out = state.eval_batch(deltas[:32], commit=False)
        self.assertEqual(len(probe_out), 32)
        self.assertEqual(state.get_times(), before_times)
        self.assertEqual(state.queues, before_queues)
        self.assertEqual(state.order, before_order)

        # Sequential batch commit on `state` must match single-step mutations on `cloned`.
        cloned = state.clone()
        batch_out = state.eval_batch(deltas, commit=True)
        for row, d in zip(batch_out, deltas, strict=True):
            op, a0, a1, a2, val = d
            try:
                if op == abi.R2_INC_L0_OP_SWAP:
                    r = cloned.swap(a0, a1)
                elif op == abi.R2_INC_L0_OP_MOVE:
                    r = cloned.move(a0, a1, a2)
                else:
                    r = cloned.set_duration(a0, val, a1)
                self.assertEqual(row["status"], abi.R2_INC_L0_OK)
                self.assertEqual(row["latency_us"], r["latency_us"])
                self.assertEqual(row["forward_nodes"], r["forward_nodes"])
                self.assertEqual(row["backward_nodes"], r["backward_nodes"])
                self.assertEqual(row["topology_nodes"], r["topology_nodes"])
            except ValueError:
                self.assertEqual(row["status"], abi.R2_INC_L0_ERR_CYCLE)

        self.assertEqual(state.get_times(), cloned.get_times())
        self.assertEqual(state.queues, cloned.queues)

        # Incremental state must match full from-scratch eval_full(rebuild_topo=True) to 0.0 diff!
        inc_times = state.get_times()
        inc_lat = state.latency_us
        inc_mk = state.makespan_us
        state.eval_full(rebuild_topo=True)
        full_times = state.get_times()
        for arr_a, arr_b in zip(inc_times[:4], full_times[:4], strict=True):
            self.assertLess(max(abs(x - y) for x, y in zip(arr_a, arr_b, strict=True)), 1e-12)
        self.assertLess(abs(inc_lat - state.latency_us), 1e-12)
        self.assertLess(abs(inc_mk - state.makespan_us), 1e-12)

        # Error handling checks
        with self.assertRaises(IndexError):
            state.swap(0, 9999)
        with self.assertRaises(IndexError):
            state.move(0, 0, 9999)
        with self.assertRaises(IndexError):
            state.set_duration(9999, 1.0)
        with self.assertRaises(ValueError):
            state.set_duration(0, -1.0)
        with self.assertRaises(ValueError):
            state.set_duration(0, 1.0, field="unknown")

        state.close()
        cloned.close()


if __name__ == "__main__":
    unittest.main()
