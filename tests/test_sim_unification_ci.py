"""Offline regression thresholds, protocol isolation and conservation."""
import json
import math
import unittest
from statistics import mean
from unittest.mock import patch

from mk_sim.models.glm53_flash_m32 import HardwareProfileV5, WorkloadSpecV5, V5PhysicsSimulator
from benchmarks.glm53_flash_m32 import dataset_3day as dataset
from benchmarks.glm53_flash_m32 import run_blind_validation as runner
from mk_sim.models.glm53_flash_m32.calib_adapters import (
    calibrate_tier2_single_mk_trace, calibrate_tier2_va_transfer, jacobian_svd,
)
from mk_sim.models.glm53_flash_m32.layer_barrier_dag import layer_barrier_ms
from mk_sim.models.glm53_flash_m32.roofline_cold_weight import strip_work


class Protocol(unittest.TestCase):
    def test_midrank(self):
        self.assertEqual(runner.ranks([10, 2, 2, 3]), [4, 1.5, 1.5, 3])
        self.assertAlmostEqual(runner.spearman([1, 2, 2], [1, 2, 3]), math.sqrt(.75))
        self.assertIsNone(runner.spearman([1, 1], [2, 3]))

    def test_rank_admission(self):
        for n in runner.REGIMES:
            spec = WorkloadSpecV5(n)
            self.assertEqual(sum(spec.rank_bs), n)
            self.assertLessEqual(max(spec.rank_bs), 4)
        for n in (0, 33, True):
            with self.assertRaises(ValueError):
                WorkloadSpecV5(n)

    def test_owner_rotation(self):
        rows = (74, 73, 73, 73, 73, 73, 73)
        lanes = [strip_work(rows, rotation=i).lane_items for i in range(75)]
        self.assertEqual(layer_barrier_ms(lanes), 150)
        self.assertLess(max(map(sum, zip(*lanes))), 150)

    def test_reject_contamination(self):
        for bad in (dict(case="wave4b_bs1"), dict(arm="A"), dict(concurrency=8), dict(cases={})):
            with self.assertRaisesRegex(ValueError, "balanced BS4"):
                calibrate_tier2_single_mk_trace(dict(cp={"K8": 5.}, **bad))
        with self.assertRaisesRegex(ValueError, "excludes MK"):
            calibrate_tier2_va_transfer(dict(provenance={"zero_mk_traces_used": False}))

    def test_singular_and_parameter_budget(self):
        self.assertLessEqual(len(HardwareProfileV5().to_dict()), 5)
        with self.assertRaises(ValueError):
            jacobian_svd([[1, 1], [2, 2]])

    def test_tier0_without_dataset(self):
        with patch.object(dataset, "_json", side_effect=AssertionError("dataset read")):
            preds = runner.grid(V5PhysicsSimulator())
            self.assertEqual(len(preds), 14)
            for p in preds.values():
                self.assertIsNone(p.outside_ms)
                self.assertIsNone(p.step_itl_ms)

    def test_sources_fail_closed(self):
        with patch.dict(dataset.FIXTURES, labels="0" * 64):
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                dataset.fixture("labels")

    def test_graph_delta_ignores_host_time(self):
        normal = dataset.fixture("labels")["truth"]
        for lever in ("K8_hybrid_tn384_v2", "W13_v4b"):
            row = normal[lever]
            self.assertAlmostEqual(row["after_ms"] - row["before_ms"], row["main_graph_delta_ms"])

    def test_explicit_cold_panels(self):
        sim = V5PhysicsSimulator()
        with self.assertRaisesRegex(ValueError, "panel_delta_us"):
            sim.predict_lever("k8_v2", 32)
        pred = sim.predict_lever("k8_v2", 32, panel_delta_us=dataset.fixture("panels"))
        truth = dataset.fixture("labels")["truth"]["K8_hybrid_tn384_v2"]
        self.assertAlmostEqual(pred.delta_ms, truth["pressure384_delta_ms"])

    def test_arrival_wait_paid_once(self):
        sim = V5PhysicsSimulator()
        baseline = sim.predict_regime(32)
        skew = sim.predict_regime(WorkloadSpecV5(32, rank_outside_ms=(1.,) * 7 + (3.,)))
        self.assertAlmostEqual(skew.main_graph_ms - baseline.main_graph_ms, 2.)
        self.assertAlmostEqual(skew.step_itl_ms - baseline.main_graph_ms, 3.)

    def test_stock_send_and_s0_idle(self):
        self.assertFalse(WorkloadSpecV5(8).send_early_exit)
        sim = V5PhysicsSimulator()
        stock = sim.predict_regime(8)
        early = sim.predict_regime(WorkloadSpecV5(8, send_early_exit=True))
        self.assertLess(early.ops["Send"].cp_ms, stock.ops["Send"].cp_ms)
        self.assertEqual(stock.diagnostics["s0_wave_us"][1:], (sim.profile.t_issue_us,) * 3)

    def test_queue_requires_evidence(self):
        with self.assertRaisesRegex(ValueError, "physical replays"):
            V5PhysicsSimulator().predict_lever(runner.BONUS, 8)


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = runner.validate()
        cls.suites = cls.result["suites"]

    def test_frozen_prediction_digest(self):
        self.assertEqual(runner.digest(self.result["frozen"]), self.result["frozen_sha256"])
        self.assertTrue(self.result["va_provenance"]["zero_mk_traces_used"])
        self.assertNotIn("cp", self.result["calibration"]["va"]["anchor"])

    def test_split_membership(self):
        self.assertEqual([s["n"] for s in self.suites], [14, 6, 7, 8, 14, 3])
        b = {row["name"] for row in self.suites[1]["rows"]}
        self.assertEqual(b, {runner.key("B", n) for n in runner.REGIMES if n != 32})
        a = {row["name"] for row in self.suites[2]["rows"]}
        self.assertEqual(a, {runner.key("A", n) for n in runner.REGIMES})

    def test_scores_and_gates(self):
        for s in self.suites:
            self.assertAlmostEqual(s["mae"], mean(abs(r["pred"]-r["actual"]) for r in s["rows"]))
            if "checks" in s:
                self.assertEqual(s["verdict"] == "PASS", all(s["checks"].values()))
        levers = self.suites[3]
        self.assertEqual(len(levers["by_family"]), 6)
        self.assertAlmostEqual(levers["family_mae"], mean(levers["by_family"].values()))
        self.assertEqual(len(levers["queue"]["rank_delta_ms"]), 8)

    def test_group_closure(self):
        for row in self.suites[5]["boundaries"].values():
            self.assertEqual(len(row["ops"]), 25)
            self.assertAlmostEqual(sum(v["error"] for v in row["ops"]), row["body"]["error"])
            self.assertAlmostEqual(row["body"]["error"] + row["non_body"]["error"], row["graph"]["error"])
            self.assertGreaterEqual(row["op_gross_ms"] + 1e-8, row["group_gross_ms"])

    def test_advisor_preserves_raw(self):
        advice = self.suites[5]["advisor"]
        self.assertEqual(len(advice), 5)
        for record in advice.values():
            self.assertTrue(record["unchanged"])
            self.assertTrue(set(record["ids"]).intersection(record["required"]))

    def test_dry_run_provenance(self):
        probe = self.suites[5]["probe"]
        self.assertFalse(probe["measured"])
        self.assertEqual(set(probe["mapped"]), set(runner.PARAMETER_NAMES))
        self.assertTrue(probe["default_rejected"])
        self.assertTrue(probe["pipeline_complete"])
        self.assertEqual(probe["tier"], "tier1_synthetic")
        self.assertEqual(probe["count"], 14)

    def test_bs1_handoff_and_dense_card(self):
        self.assertEqual(self.suites[4]["w2_b_wins"]["B/BS1"], 584)
        self.assertIn("EXP-011", self.suites[5]["advisor"]["BS1"]["ids"])

    def test_output_serialization(self):
        restored = json.loads(json.dumps(self.result, allow_nan=False))
        self.assertEqual(runner.report(restored), runner.report(self.result))


    def test_regression(self):
        _, bs1, arm, levers, va, integration = self.suites
        self.assertEqual([bs1["verdict"], arm["verdict"], integration["verdict"]], ["PASS"] * 3)
        self.assertLessEqual(levers["core_mae"], .05)
        self.assertLessEqual(va["mae"], 3.584411)
        self.assertGreaterEqual(va["rho"], .85)
        self.assertTrue({"EXP-006", "EXP-011"} <= set(integration["advisor"]["BS1"]["ids"]))


class Conservation(unittest.TestCase):
    def test_routing_and_wait(self):
        from mk_sim.models.glm53_flash_m32.arm_a_comm_skew import routed_layers, receive_arrival
        for n in runner.REGIMES:
            for arm in ("A", "B"):
                layers = list(routed_layers(WorkloadSpecV5(n, arm), HardwareProfileV5()))
                self.assertEqual(len(layers), 75)
                for layer in layers:
                    self.assertEqual(sum(map(sum, layer)), 128*n)
        release, waits = receive_arrival(range(8), [1]*8)
        self.assertEqual([i + 1 + waits[i] for i in range(8)], [release]*8)

    def test_no_label_imports(self):
        import ast
        from pathlib import Path
        from mk_sim.models import glm53_flash_m32
        for path in Path(glm53_flash_m32.__file__).parent.glob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    self.assertNotRegex(ast.unparse(node), "harness_staging|benchmarks|experience|dataset_3day")

    def test_detached_checkout(self):
        import subprocess
        from pathlib import Path
        import mk_sim
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(Path(mk_sim.__file__).resolve().parent, root / "mk_sim")
        if (root / ".git").exists():
            def git(*args):
                return subprocess.check_output(["git", *args], cwd=root).strip()
            if git("rev-parse", "--abbrev-ref", "HEAD") == b"HEAD":
                self.assertEqual(git("status", "--porcelain", "--untracked-files=all"), b"")
