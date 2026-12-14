from unittest import TestCase
from mk_sim.harness_staging.contracts import load
from mk_sim.harness_staging.evidence import replay
from mk_sim.harness_staging.hypotheses import RecordedReasoningProvider


class Search(TestCase):
    def test_regret(self):
        e = replay("t4", load("playbook/modeling_patterns.json"), RecordedReasoningProvider())
        x = e["observation"]
        self.assertEqual(x["delta_us"], {"T4-Small": -99.10, "T4-Best": -41.94})
        self.assertAlmostEqual(x["delta_us"]["T4-Best"] - x["delta_us"]["T4-Small"],
                               x["selection_regret_us"])
        self.assertEqual(x["selection_regret_us"], 57.16)
        self.assertEqual(e["reflection"]["failure_class"], "SELECTION_BIAS")
        self.assertEqual(len(e["reflection"]["considered"]), 9)
