from copy import deepcopy
from unittest import TestCase

from mk_sim.harness_staging.contracts import load
from mk_sim.harness_staging.regime import validity
from mk_sim.harness_staging.retrieval import retrieve, cjk_aware_token_estimate
from mk_sim.harness_staging.gates import duplicate_reviews


class Scope(TestCase):
    def setUp(self):
        self.cards = load("playbook/modeling_patterns.json") + [
            load("fixtures/" + k + "/recorded_delta.json")["card"]
            for k in ("ep16_pass3a", "track4_small_best")]
        self.env = load("fixtures/dependencies.json")

    def test_protocol_change(self):
        self.env["collective_protocol"] = "other"
        stale = [c["id"] for c in self.cards if validity(c, self.env) != "CURRENT"]
        self.assertEqual(stale, ["PAT-CROSS-NODE-COLLECTIVE-SCALING"])

    def test_budget_and_aggregation(self):
        view = retrieve(self.cards, {})
        missing = view["request_evidence"]
        self.assertIn("shared_bus_saturated", missing)
        self.assertEqual(len(missing), len(set(missing)))
        self.assertLessEqual(cjk_aware_token_estimate(view), 4096)
        self.assertLess(cjk_aware_token_estimate("中文"), len("中文".encode()))
        c = deepcopy(self.cards[0])
        c["question"] += "？"
        self.assertTrue(duplicate_reviews([self.cards[0], c]))

    def test_eligibility_precedes_lru(self):
        pool = [dict(deepcopy(self.cards[0]), id=str(i), deployment_status="CANARY")
                for i in range(6)]
        for c in pool[1:]:
            c["regime"]["require_all"]["cross_node_collective"] = True
        x = load("fixtures/transfer/CASE-08.json")["problem"]
        history = [dict(card_id=str(i), episode_id=str(i), eligible=True,
                        feedback="SUCCESS") for i in range(6)]
        self.assertEqual(retrieve(pool, x["features"], self.env, history=history)["items"][0]["id"], "0")

    def test_complementary_topics_and_independent_history(self):
        pool = [dict(deepcopy(self.cards[0]), id=str(i)) for i in range(8)]
        pool[-1]["regime"]["topic_group"] = "another"
        x = load("fixtures/transfer/CASE-08.json")["problem"]
        e = dict(card_id="6", episode_id="one", eligible=True, feedback="HARMFUL")
        view = retrieve(pool, x["features"], self.env, history=[e]*10)
        self.assertEqual([i["id"] for i in view["items"][:2]], ["6", "7"])
        self.assertLessEqual(cjk_aware_token_estimate(view), 4096)
        pool[6]["deployment_status"] = "CANARY"
        self.assertFalse(retrieve(pool, x["features"], self.env, history=[e]*10)["warnings"])
        history = [dict(e, episode_id=str(i), feedback="MISS") for i in range(10)]
        self.assertIn("6 REVIEW", retrieve(pool, x["features"], self.env, history=history)["warnings"])
