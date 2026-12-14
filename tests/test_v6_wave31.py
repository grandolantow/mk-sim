"""Wave 3.1 physical invariants, qprune/W_phys tests, bug-fix checks, and post-freeze receipts."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mk_sim.v6 import cost_model as cm, engine, evidence as ev, frontends as fe
from mk_sim.v6.ir import CSR, GraphIR, ImplementationSpec, OpSpec, SchedulePlan


def receipt(name):
    return json.loads((ev.RESULTS / name).read_bytes())


class Wave31PhysicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.params = cm.FrozenParams.from_payload(ev.unseal(ev.RESULTS / "frozen_params.json")[0])

    def test_g0_wake_ols_calibration_and_empty_wait_filter(self):
        prov = self.params.provenance
        phys = self.params.physical
        self.assertAlmostEqual(phys.wake_us, prov["wake_base_us"], places=12)
        self.assertGreater(prov["wake_base_us"], 0.40)
        self.assertLess(prov["wake_base_us"], 0.60)
        self.assertGreater(prov["wake_per_lane_us"], 0.020)
        self.assertLess(prov["wake_per_lane_us"], 0.040)
        self.assertGreater(prov["wake_r2"], 0.50)
        self.assertGreater(prov["wake_bucket_r2"], 0.90)
        self.assertGreater(prov["wake_samples"], 20_000)
        self.assertEqual(max(int(w) for w in prov["wake_by_w_phys"]), 96)
        self.assertEqual(prov["poll_us"], 0.0)
        self.assertGreater(prov["empty_wait_marker_samples"], 90_000)
        self.assertGreater(prov["G0_marker_samples"][2], 90_000)
        self.assertGreater(prov["no_wait_residual_median_us"], 0.0)
        self.assertIn("wake_base_us", prov["fitted_global_parameters"])
        self.assertIn("wake_per_lane_us", prov["fitted_global_parameters"])

    def test_qprune_and_w_phys_dedup(self):
        # Producer tile 0 on lane 0 notifies join node 129.
        # 128 consumer tiles (1..128) run in 2 waves across 64 AIV lanes (32..95).
        # Tile 129 is join node; W_phys must deduplicate to 64 (not 128),
        # and wave-2 tiles (65..128) must be qpruned by Rule 2b (earlier waiter on same lane).
        op_p = OpSpec("gemm", "p", None, (), (), "NZ", (1, "AIC"), "p", "p", "l0", 0)
        op_c = OpSpec("vector", "c", None, (), (), "ND", (128, "AIV"), "c", "c", "l0", 0)
        lanes = [(0,)] + [()] * 31 + [(1 + i, 65 + i) for i in range(64)]
        plan = SchedulePlan("dedup", tuple(lanes), 32, "given")
        impl = ImplementationSpec("dedup", 1, 1, 1, 1, 1, "test", 1, (0, 0), (), "body", 1)
        rows = [[129]] + [[] for _ in range(128)] + [list(range(1, 129))]
        wakes = frozenset((129, v) for v in range(1, 129))
        graph = GraphIR(impl, plan.fingerprint, (op_p, op_c), (0,) + (1,) * 128 + (-1,),
                        (0,) + tuple(range(128)) + (-1,), CSR.from_rows(rows), wakes, plan, plan)
        sched = engine.compile_schedule(graph, plan)
        self.assertEqual(len(sched.wake_releases[129]), 64)
        self.assertEqual({w for _, w in sched.wake_releases[129]}, {64})
        self.assertEqual(len(sched.plain_releases[129]), 64)

        # Same-lane producer (lane 0) -> single-lane consumer (lane 0): must be pruned!
        # Same-lane producer (lane 0) -> MIX consumer (lanes 0, 32, 33): must NOT be pruned (AIV lanes still wait)!
        op_m = OpSpec("gemm", "m", None, (), (), "NZ", (1, "MIX"), "m", "m", "l0", 0)
        lanes2 = [(0, 1, 2)] + [()] * 31 + [(2,), (2,)] + [()] * 62
        plan2 = SchedulePlan("mixprune", tuple(lanes2), 32, "given")
        # Join 3 has producer 0, waiters 1 (lane 0) and 2 (lanes 0, 32, 33)
        rows2 = [[3], [], [], [1, 2]]
        wakes2 = frozenset({(3, 1), (3, 2)})
        graph2 = GraphIR(impl, plan2.fingerprint, (op_p, op_p, op_m), (0, 1, 2, -1), (0, 0, 0, -1),
                         CSR.from_rows(rows2), wakes2, plan2, plan2)
        sched2 = engine.compile_schedule(graph2, plan2)
        self.assertEqual(sched2.wake_releases[3], ((2, 3),))
        self.assertEqual(sched2.plain_releases[3], (1,))

    def test_replay_l0_l1_dispatch_before_wait_wake_law(self):
        # Producer 0 (lane 0): disp=0.5, body=10.0, notify=0.2 -> done=10.7
        # Consumer 1 (lane 32): disp=0.5, body=2.0, notify=0.2, wake(W=1)=0.4 + 0.03*1 = 0.43
        # visible = 10.7 + 0.43 = 11.13 > ready (0.5), so consumer starts at 11.13, ends at 13.13!
        phys = cm.PhysicalParams(dispatch_us=0.5, notify_us=0.2, wake_us=0.4)
        params = cm.FrozenParams(phys, {}, {}, {"wake_per_lane_us": 0.03, "poll_us": 0.0}, cm.BOUNDARY)
        op0 = OpSpec("gemm", "p", None, (), (), "NZ", (1, "AIC"), "p", "p", "l0", 0)
        op1 = OpSpec("vector", "c", None, (), (), "ND", (1, "AIV"), "c", "c", "l0", 0)
        lanes = [(0,)] + [()] * 31 + [(1,)] + [()] * 63
        plan = SchedulePlan("dbw", tuple(lanes), 32, "given")
        impl = ImplementationSpec("dbw", 1, 1, 1, 1, 1, "test", 1, (0, 0), (), "body", 1)
        graph = GraphIR(impl, plan.fingerprint, (op0, op1), (0, 1, -1), (0, 0, -1),
                        CSR.from_rows([[2], [], [1]]), frozenset({(2, 1)}), plan, plan)
        costs = (cm.TileCost(10.0, 0, 1e6, 0, "t"), cm.TileCost(2.0, 0, 1e6, 0, "t"))
        r0 = engine.simulate(graph, plan, params, "L0", costs=costs)
        r1 = engine.simulate(graph, plan, params, "L1", costs=costs)
        self.assertAlmostEqual(r0.body_start_us[1], 11.13, places=9)
        self.assertAlmostEqual(r1.body_start_us[1], 11.13, places=9)
        self.assertAlmostEqual(r0.body_end_us[1], 13.13, places=9)
        self.assertAlmostEqual(r1.body_end_us[1], 13.13, places=9)

    def test_grouped_asw_nd_ep_dispatch_and_panel_nz_frontend(self):
        # Bug 1 verified: grouped_matmul_w4a4_asw_r04_g0 is packed ND (CubeFormat::ND)
        asw_row = {
            "op": "grouped_matmul_w4a4_asw_r04_g0", "kernel": "grouped_matmul_w4a4_asw",
            "inputs": [[[512, 3072], "torch.uint8"], [[7, 8192, 3072], "torch.uint8"],
                       [[512, 96, 2], "torch.uint8"], [[7, 8192, 96, 2], "torch.uint8"], [[7], "torch.int64"]],
            "outputs": [[[512, 8192], "torch.bfloat16"]],
        }
        asw = fe._op_spec(asw_row, 32, "AIC", {}, {})
        self.assertEqual(asw.layout, "ND")
        self.assertEqual(asw.family, "grouped_gemm")

        # Bug 2 fixed: ep_dispatch aggregate bytes aligned with cost_model._transport
        send_row = {
            "op": "glm53_10t_ep8_inbox_batch_send", "kernel": "glm53_10t_ep8_inbox_batch_send",
            "inputs": [[[56], "torch.int64"], [[4, 3072], "torch.uint8"]],
            "outputs": [[[8, 8], "torch.int32"]],
        }
        send_op = fe._op_spec(send_row, 8, "AIV", {}, {})
        self.assertEqual(send_op.communication, "ep_dispatch")
        self.assertEqual(send_op.traffic_bytes, 64 * (3072 + 192))
        send_cost = cm.estimate(send_op, "AIV", self.params)
        expected_us = cm.HCCS_RTT_US + (64 * (3072 + 192)) / cm.HCCS_BYTES_PER_US + cm.BOUNDARY["ep_software_us"]
        self.assertAlmostEqual(send_cost.service_us, expected_us, places=9)

        # Panel_NZ underscore naming recognition (BS4 O32)
        o32_row = {
            "op": "glm53_10t_kda_o32_panel_nz", "kernel": "glm53_10t_kda_o32_panel_nz",
            "inputs": [[[4, 8192], "torch.float8_e4m3fn"], [[32, 256, 12, 16, 32], "torch.float8_e4m3fn"],
                       [[4, 128, 2], "torch.float8_e8m0fnu"], [[6144, 256], "torch.uint8"]],
            "outputs": [[[4, 6144], "torch.bfloat16"]],
        }
        o32 = fe._op_spec(o32_row, 32, "AIC", {}, {})
        self.assertEqual(o32.family, "gemm")
        self.assertEqual(o32.layout, "PanelNZ")
        self.assertEqual(o32.traffic_bytes, 6144 * 8192 * 33 // 32)
        self.assertEqual(o32.flops, 2 * 4 * 8192 * 6144)

    def test_wave3_frozen_and_118_history_isolated(self):
        self.assertIn(ev.FROZEN_WAVE3, ev.FROZEN_RESULT_TREES)
        with self.assertRaises(PermissionError):
            ev.ensure_writable(ev.FROZEN_WAVE3 / "tamper.json")
        for stage in ("fit", "predict", "zero-shot"):
            audit = ev.ProcessReadAudit(stage)
            try:
                for path in (
                    ev.FROZEN_WAVE3 / "holdout_score.json",
                    ev.ROOT / "outputs/118-bs4-c60436/profiling-raw/mk-stock/foo",
                    ev.ROOT / "outputs/dspark/118-night/118-dspark7-b8-c8-short-0526.tar.gz",
                ):
                    with self.assertRaises(PermissionError):
                        audit._event("open", (str(path), "r", 0))
            finally:
                audit.finish()


class Wave31ReceiptTests(unittest.TestCase):
    def test_replay_convergence_and_s0_ties(self):
        rep = receipt("wave7_replay.json")
        self.assertLess(max(abs(r["gap_pct"]) for r in rep["ranks"]), 1.2)
        opt = receipt("optimization.json")
        cr = opt["coupled_ranking"]
        self.assertEqual(cr["tie_tolerance_us"], 1e-6)
        self.assertEqual(cr["stable_window_ranking"],
                         all(row == cr["rank_by_median"] for row in cr["rank_per_window"]))
        self.assertEqual(cr["all_windows_positive"],
                         all(max(v) < 0 for v in cr["U_critical_delta_us_per_window"].values()))
        self.assertIn("interaction_I_median_us", cr)
        self.assertIn("exact_ties_median", cr)

    def test_post_freeze_reproduction_boundaries_and_118_history(self):
        def frozen(name):
            return json.loads((ev.FROZEN_WAVE31 / name).read_bytes())

        repro = frozen("reproduction_check.json")
        self.assertTrue(all(v["byte_equal"] for v in repro["files"].values()))
        self.assertEqual(len({v["pid"] for v in repro["isolation"].values()}), 6)
        self.assertTrue(all(v["holdout_timing_reads"] == 0 and v["track1_json_opens"] == 0 and v["blocked"] == 0
                            for v in repro["isolation"].values()))
        bounds = frozen("boundary_check.json")["all_frozen"]
        self.assertEqual(bounds["before_sha256"], bounds["after_sha256"])
        self.assertEqual((bounds["added"], bounds["changed"], bounds["lost"]), ([], [], []))
        hist = frozen("history_118_eval.json")
        self.assertEqual(hist["params_sha256"], ev.unseal(ev.FROZEN_WAVE31 / "frozen_params.json")[1])
        pair1 = hist["pairs"]["118-Pair-1_BS4_Stock_vs_LI_AIV4"]
        self.assertTrue(pair1["direction_match_shadow"])
        pair3 = hist["pairs"]["118-Pair-3_BS4_Control_vs_Fixed"]
        self.assertAlmostEqual(pair3["shadow_pred_delta_ms"], 0.0, places=9)
        self.assertEqual(len(hist["w8_2x2_cases"]), 4)
        self.assertEqual(len(hist["w8_2x2_deltas"]), 4)
        for key in ("length_8k_to_255k_baseline_0526_to_0551", "length_8k_to_255k_opt_0626_to_0646"):
            self.assertTrue(hist["w8_2x2_deltas"][key]["direction_match"])
        for case in hist["w8_2x2_cases"].values():
            self.assertGreater(case["coverage"]["analytic_ops"], 4500)


if __name__ == "__main__":
    unittest.main()
