from unittest import TestCase
from mk_sim.harness_staging.contracts import load
from mk_sim.harness_staging.retrieval import archive_lru, retrieve
from mk_sim.harness_staging.regime import eligibility
from mk_sim.harness_staging.hypotheses import decision


class Retrieval(TestCase):
    def setUp(self):
        self.c = load("playbook/modeling_patterns.json")[0]
        self.features = {"independent_service": True, "shared_bus_saturated": False}

    def test_unknown(self):
        for domain in load("playbook/regime_map.json")["features"].values():
            self.assertIn("unknown", domain)
        self.assertEqual(eligibility(self.c, {"shared_bus_saturated": "unknown"}), "REQUEST_EVIDENCE")
        self.assertEqual(eligibility(self.c, {"shared_bus_saturated": True}), "EXCLUDED")
        self.assertEqual(decision([self.c], dict(features={}, inputs={}))["escape"][0],
                         "NO_EXISTING_PATTERN_SUFFICIENT")

    def test_lru_and_task_budget(self):
        cards = [dict(self.c, id=str(i), deployment_status="CANARY") for i in range(5)]
        archived = archive_lru(cards, {"0": 10})
        self.assertEqual([c["id"] for c in archived if c["deployment_status"] == "ARCHIVED"],
                         ["1", "2"])
        self.assertTrue(all(c["deployment_status"] == "CANARY" for c in cards))
        cards += [dict(self.c, id=f"ordinary-{i}") for i in range(5, 18)]
        history = {c["id"]: -i for i, c in enumerate(cards)}
        result = retrieve(cards, self.features, last_used=history)
        self.assertEqual(result["canaries"], 2)
        self.assertEqual(len(result["items"]), 6)
        self.assertLessEqual(result["token_estimate"], 4096)
        self.assertEqual(result, retrieve(cards[::-1], self.features, last_used=history))

    def test_suspended_decision(self):
        x = load("fixtures/transfer/CASE-08.json")
        self.assertEqual(decision([self.c], x["problem"], {})["action"], "REVALIDATION_REQUIRED")
