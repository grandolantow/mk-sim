from unittest import TestCase
from mk_sim.harness_staging.contracts import load
from mk_sim.harness_staging.deltas import curate, merge
from mk_sim.harness_staging.evidence import replay
from mk_sim.harness_staging.gates import rubric
from mk_sim.harness_staging.hypotheses import RecordedReasoningProvider, decision
from mk_sim.harness_staging.wheel import resolve


class Transfer(TestCase):
    def setUp(self):
        b = load("playbook/modeling_patterns.json")
        self.cards = merge(b, *(curate(replay(k, b, RecordedReasoningProvider()), b)
                                for k in ("ep16", "t4")))

    def test_all_eight(self):
        for i in range(1, 9):
            case = load(f"fixtures/transfer/CASE-{i:02}.json")
            with self.subTest(case=case["id"]):
                actual = decision(self.cards, case["problem"])
                scores = rubric(actual, case["expected"])
                self.assertEqual(sum(scores.values()), 5)
                self.assertFalse(rubric(dict(actual, action="wrong"), case["expected"])["action"])

    def test_opposite_regime(self):
        x = load("fixtures/transfer/CASE-08.json")["problem"]
        self.assertEqual(x["inputs"]["workers"], 128)
        self.assertEqual(x["inputs"]["widths"], [32, 64])
        self.assertEqual(decision(self.cards, x)["value"], 64)

    def test_replace_wheel(self):
        reg = load("playbook/wheel_registry.yaml")
        a, routes = resolve(self.cards, reg)
        b, manual = resolve(self.cards, dict(reg, adapters=[]))
        self.assertEqual(len(manual), 9)
        self.assertNotEqual(routes, manual)
        self.assertEqual(a, b)
        with self.assertRaises(ValueError):
            resolve(self.cards, dict(reg, adapters=["simulator"]))
