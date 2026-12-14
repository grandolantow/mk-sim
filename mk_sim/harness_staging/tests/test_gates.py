from unittest import TestCase
import json
from mk_sim.harness_staging.contracts import load
from mk_sim.harness_staging.dry_run_evolve import build
from mk_sim.harness_staging.experiment_design import assess
from mk_sim.harness_staging.gates import duplicate_reviews, generality


class Gates(TestCase):
    def test_bundle_gates(self):
        bundles = build()
        self.assertEqual(len(bundles), 3)
        for name, files in bundles.items():
            r = json.loads(files["gate_report.json"])
            self.assertEqual(r["EG5"], "BLOCKED_MISSING_EVIDENCE")
            self.assertEqual(r["promotion"], "FORBIDDEN")
            for k in ("EG1", "EG3", "EG4"):
                self.assertEqual(r[k], "PASS")
            self.assertEqual(len(r["details"]["scores"]), 10)
            if "MERGED" in name:
                self.assertEqual(r["EG2"], "PASS")
            else:
                missing = {k for k, scores in r["details"]["scores"].items()
                           if not all(scores.values())}
                self.assertEqual(missing, {"t4"} if "EP16" in name else
                                 {"ep16", "CASE-01", "CASE-02"})
                self.assertEqual(r["EG2"], "FAIL")

    def test_rank(self):
        c = load("playbook/modeling_patterns.json")[10]
        self.assertEqual(assess(c, [[1, 1], [2, 2]])["action"], "REQUEST_PROBE")
        self.assertEqual(assess(c, [[1, 0], [1, 1]])["rank"], 2)

    def test_generality_and_review(self):
        c = load("playbook/modeling_patterns.json")[0]
        self.assertTrue(generality(c))
        self.assertTrue(duplicate_reviews([c, dict(c, id="PAT-OTHER")]))
        c["model"]["variables"]["body_per_tile"]["unit"] = "B"
        with self.assertRaises(ValueError):
            generality(c)
