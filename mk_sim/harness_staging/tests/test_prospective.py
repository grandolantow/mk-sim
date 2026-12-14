from unittest import TestCase

from mk_sim.harness_staging.contracts import digest, load
from mk_sim.harness_staging.prospective import Registry, c1_review, whole_system_feedback_adjustment
from mk_sim.harness_staging.lineage import rollback


class Prospective(TestCase):
    def setUp(self):
        self.registry = Registry(load("playbook/prospective_registry.json"))

    def add(self, i, outcome="SUCCESS", unit=None, scope="LOCAL_PROBE", family=None, gain=2):
        ticket = dict(ticket_id=str(i), unit_id=unit or str(i), playbook_baseline="V0.1",
                      playbook_candidate="V1", endpoint="total", candidate_set=["a", "b"],
                      competing_predictions=["a faster", "b faster"], margin=1,
                      eval_budget=2, measurement_plan_hash=digest("plan"),
                      verification_scope=scope, incumbent_baseline="a",
                      evidence_source_mode=("PIGGYBACK_BUSINESS" if scope == "END_TO_END"
                                            else "VALUE_POSITIVE_LOCAL_PROBE"),
                      model_family=str(i%2), preregistered_family=family or ["V1"],
                      invalid_reasons=["PREEMPTED"], net_probe_value=1,
                      economic_model=dict(gain=gain, loss=3, cost=1, unit="us",
                                          derivation_ref="paired-cost-scenario-v1"),
                      null_success=0.5, alternative_success=0.8,
                      null_rationale="Symmetric randomized paired sign under no improvement")
        self.registry.freeze(ticket)
        ticket["endpoint"] = "changed"
        if outcome == "TECHNICAL_INVALID":
            self.registry.record(str(i), outcome, invalid_reason="PREEMPTED")
        elif outcome != "PENDING":
            effect = {"SUCCESS": 2, "FAILURE": -2, "NEAR_TIE": 1}[outcome]
            self.registry.record(str(i), outcome, paired_gain=effect)

    def review(self, **kw):
        return c1_review(self.registry, "V1", human_approval=True, **kw)

    def test_one_hit(self):
        self.add(1)
        result = self.review()
        self.assertFalse(result["eligible"])
        self.assertEqual(result["e_value"], 1.6)
        self.assertAlmostEqual(result["p_bound"], 0.04)

    def test_local_economics_sealed_before_trial(self):
        self.add(1, gain=200)
        self.assertEqual(self.review()["verdict"], "C1_DECISION_JUSTIFIED")
        self.assertEqual(self.review()["verified_scope"], "LOCAL_PROBE")
        self.assertTrue(self.review()["caveat"])
        self.assertFalse(self.review(scope="END_TO_END", target="DEFAULT",
                                     protected_zero_regression=True, eg5_passed=True,
                                     gates_passed=True)["eligible"])

    def test_economic_rewrite_rejected(self):
        self.add(1)
        self.assertEqual(self.review(gain=2)["loss_model"]["gain"], 2)
        for key, value in (("gain", 200), ("loss", 1), ("cost", 0)):
            with self.assertRaisesRegex(ValueError, "retrospective"):
                self.review(**{key: value})
        with self.assertRaisesRegex(ValueError, "changed test contract"):
            self.add(2, gain=200)
        state = self.registry.snapshot()
        state["tickets"][0]["ticket"]["economic_model"]["gain"] = 200
        with self.assertRaisesRegex(ValueError, "ticket mutated"):
            Registry(state)

    def test_economic_model_required_in_both_schemas(self):
        self.add(1)
        for key in ("gain", "loss", "cost", "unit", "derivation_ref"):
            state = self.registry.snapshot()
            ticket = state["tickets"][0]["ticket"]
            del ticket["economic_model"][key]
            with self.assertRaises(ValueError):
                Registry({"tickets": []}).freeze(ticket)
            with self.assertRaises(ValueError):
                Registry(state)

    def test_seven_wins_negative_ev_blocks_default(self):
        for i in range(7):
            self.add(i, scope="END_TO_END", gain=2)
        for target in ("DEFAULT", "RECOMMEND"):
            result = self.review(scope="END_TO_END", target=target, eg5_passed=True,
                                 protected_zero_regression=True, gates_passed=True)
            self.assertGreater(result["discounted_e"], 20)
            self.assertLess(result["conservative_ev"], 0)
            self.assertFalse(result["eligible"])

    def test_independence(self):
        self.add(1, unit="same")
        with self.assertRaises(ValueError):
            self.add(2, unit="same")

    def test_family_looks_and_loss(self):
        for i in range(6):
            self.add(i, scope="END_TO_END", gain=10)
        self.assertLess(self.review(scope="END_TO_END")["discounted_e"], 20)
        self.add(6, scope="END_TO_END", gain=10)
        cfg = dict(scope="END_TO_END", target="DEFAULT", eg5_passed=True,
                   protected_zero_regression=True, gates_passed=True)
        for _ in range(10):
            self.assertAlmostEqual(self.review(**cfg)["discounted_e"], 1.6**7)
        self.assertEqual(self.review(**cfg)["verdict"], "C1_STATISTICALLY_CONFIRMED")
        self.assertFalse(self.review(canaries=2, **cfg)["eligible"])
        self.assertEqual(self.review(**cfg)["promotion"], "FORBIDDEN")
        self.assertFalse(self.review(**dict(cfg, eg5_passed=False))["eligible"])

    def test_superseded_hypotheses_count(self):
        for i in range(7):
            self.add(i, family=["V1", "failed", "superseded"])
        self.assertAlmostEqual(self.review()["discounted_e"], 1.6**7/3)

    def test_complete_registry(self):
        outcomes = ["FAILURE", "TECHNICAL_INVALID", "NEAR_TIE", "SUCCESS"]
        for i, outcome in enumerate(outcomes):
            self.add(i, outcome)
        state = self.registry.snapshot()
        self.assertEqual([r["outcome"] for r in state["tickets"]], outcomes)
        self.assertEqual(Registry(state).snapshot(), state)
        self.assertAlmostEqual(self.review()["e_value"], 0.4*0.4*1.6)
        self.assertEqual(self.review()["evidence_units"], 3)
        self.assertEqual(state["tickets"][0]["ticket"]["endpoint"], "total")
        state["tickets"][0]["ticket"]["margin"] = 3
        with self.assertRaises(ValueError):
            Registry(state)
        for key in ("0", "unfrozen"):
            with self.assertRaises(ValueError):
                self.registry.record(key, "SUCCESS")

    def test_selective_omission_and_fabricated_confidence(self):
        self.add(0, gain=200)
        self.add(1, "PENDING", gain=200)
        self.assertFalse(self.review()["eligible"])
        with self.assertRaises(ValueError):
            self.registry.record("1", "TECHNICAL_INVALID", invalid_reason="SLOW")
        with self.assertRaises(ValueError):
            self.registry.record("1", "SUCCESS", paired_gain=-5)
        with self.assertRaises(ValueError):
            self.review(p=0.99)

    def test_nonquantitative_tiers(self):
        self.assertTrue(self.review(target="INFORM", provenance="source", limitations="local")["eligible"])
        self.assertTrue(self.review(target="REQUEST_CHECK", counterexample=True,
                                    scoped_guard=True, gates_passed=True)["eligible"])
        self.assertFalse(self.review(target="REQUEST_CHECK", scoped_guard=True)["eligible"])

    def test_technical_invalid_is_neutral_and_no_floor(self):
        self.add(1, "TECHNICAL_INVALID")
        result = self.review()
        self.assertEqual((result["e_value"], result["evidence_units"]), (1, 0))
        self.assertFalse(result["eligible"])
        self.add(2, "NEAR_TIE")
        self.assertAlmostEqual(self.review()["e_value"], 0.4)

    def test_immediate_feedback_and_inverse(self):
        cards = load("playbook/modeling_patterns.json")
        c = cards[0]
        c.update(decision_authority="RECOMMEND", verified_scope="LOCAL_PROBE")
        event = dict(scope="END_TO_END", feedback="CONTRADICTION", eligible=True,
                     card_id=c["id"], episode_id="whole")
        def adjust(e, history=()):
            return whole_system_feedback_adjustment(cards, c["id"], e, history)
        result = adjust(event)
        self.assertEqual(result["candidate"][0]["decision_authority"], "REQUEST_CHECK")
        self.assertTrue(result["candidate"][0]["fresh_evidence_required"])
        self.assertEqual(rollback(result["candidate"], result["inverse"]), cards)
        self.assertEqual(result["counterexample"]["stance"], "REFUTES")
        severe = adjust(dict(event, severe_l0=True))
        self.assertEqual(severe["delta"]["operations"][0]["op"], "QUARANTINE")
        events = [dict(event, episode_id=str(i), feedback="HARMFUL" if i < 2 else "OK")
                  for i in range(5)]
        self.assertEqual(adjust(events[-1], events[:-1])["candidate"][0]["deployment_status"], "ARCHIVED")
        self.assertIsNone(adjust(events[-1], [events[0]]*5))
