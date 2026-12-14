from unittest import TestCase
from mk_sim.harness_staging.contracts import load
from mk_sim.harness_staging.evidence import replay, verify
from mk_sim.harness_staging.hypotheses import RecordedReasoningProvider
from mk_sim.harness_staging.fixture_wheel import observe


class History(TestCase):
    def test_distinct_endpoints(self):
        e = replay("ep16", load("playbook/modeling_patterns.json"), RecordedReasoningProvider())
        verify(e)
        o = e["observation"]
        self.assertEqual((o["overall_delta_us"], o["main_graph_delta_us"]), (-550, -421))
        self.assertEqual(o["attribution"], "UNRESOLVED")
        self.assertEqual(set(o["competing"]), {"handshake", "contention"})
        self.assertTrue(e["reflection"]["strongest_competing_explanation"])
        e["prediction"]["claim"] = "changed"
        with self.assertRaises(ValueError):
            verify(e)

    def test_missing_freeze(self):
        with self.assertRaises(ValueError):
            observe({}, "")
