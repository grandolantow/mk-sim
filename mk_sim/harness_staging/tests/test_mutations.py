"""Try to falsify the gates using changes to only the consumed artifacts."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from mk_sim.harness_staging.contracts import canonical, load, schema, validate
from mk_sim.harness_staging.deltas import curate, merge
from mk_sim.harness_staging.dry_run_evolve import build
from mk_sim.harness_staging.evidence import replay
from mk_sim.harness_staging.gates import gates, generality
from mk_sim.harness_staging.hypotheses import RecordedReasoningProvider, decision, execute_card
from mk_sim.harness_staging.lineage import inverse, rollback
from mk_sim.harness_staging.reflection import reflect
from mk_sim.harness_staging.validation import check_card, evaluate, observation_digest


class Mutations(TestCase):
    def setUp(self):
        self.base = load("playbook/modeling_patterns.json")
        self.episodes = [replay(k, self.base, RecordedReasoningProvider()) for k in ("ep16", "t4")]
        self.branches = [curate(e, self.base) for e in self.episodes]
        self.cards = merge(self.base, *self.branches)

    def report(self):
        return gates(self.base, self.cards, self.branches, self.episodes)

    def test_inverted_direction(self):
        term = self.cards[0]["model"]["terms"][0]
        term["expression"] = "ceil(tiles * workers) * (startup + body_per_tile)"
        result = self.report()
        self.assertEqual((result["EG1"], result["EG2"]), ("FAIL", "FAIL"))
        self.assertFalse(result["details"]["scores"]["CASE-08"]["value"])
        term["expression"] = "work * workers"
        result = self.report()
        self.assertEqual((result["EG1"], result["EG2"]), ("FAIL", "FAIL"))

    def test_admit_excluded(self):
        del self.cards[0]["regime"]["exclude_any"]["cross_node_collective"]
        result = self.report()
        self.assertEqual((result["EG1"], result["EG2"]), ("FAIL", "FAIL"))

    def test_narrowing_and_controls(self):
        c = self.cards[0]
        self.assertEqual(c["revision"], 2)
        self.assertEqual(self.branches[0]["operations"][2]["op"], "NARROW_REGIME")
        key = self.episodes[0]["prediction"]
        self.assertIn("supplied_historical_prior", key)
        self.assertEqual(key["v0_playbook_decision"]["action"], "INFORM")
        x = load("fixtures/transfer/CASE-08.json")["problem"]
        y = decision(self.cards, x)
        self.assertLess(y["estimates"]["64"], y["estimates"]["32"])
        self.assertEqual(y["action"], "INFORM")
        x["features"] = dict(cross_node_collective=True, independent_service=True,
                             shared_bus_saturated=False, invariant_coordination_overhead="unknown")
        self.assertIn(decision(self.cards, x)["action"], ("REQUEST_CHECK", "REQUEST_EVIDENCE"))
        self.assertEqual(decision([c], x)["action"], "REQUEST_EVIDENCE")
        restored = rollback(self.cards, inverse(self.base, self.cards))
        self.assertEqual(canonical(restored), canonical(self.base))

    def test_authority(self):
        c = self.cards[0]
        x = load("fixtures/transfer/CASE-08.json")["problem"]["inputs"]
        with self.assertRaises(ValueError):
            execute_card(c, x, requested_action="SELECT_WIDTH")
        with self.assertRaises(ValueError):
            execute_card(dict(c, decision_authority="DEFAULT"), x)
        local = dict(c, decision_authority="RECOMMEND", verified_scope="LOCAL_PROBE")
        self.assertTrue(execute_card(local, x)["caveat"])
        c["decision_procedure"]["directive"] = "SELECT_WIDTH"
        with self.assertRaises(ValueError):
            execute_card(c, x)

    def test_planned_rank_and_condition(self):
        c = self.cards[12]
        design = c["identifiability"]["probe_design"]
        for gap, expected in [(0, "UNIDENTIFIED"), (0.000001, "ILL_CONDITIONED")]:
            design["levels"] = [dict(rounds=1, traffic=1), dict(rounds=2, traffic=2+gap)]
            report = self.report()
            self.assertEqual(report["EG3"], "FAIL")
            self.assertEqual(report["details"]["planned_rank"][c["id"]]["status"], expected)

    def test_reversed_signs(self):
        e = self.episodes[0]
        obs = e["observation"]
        obs.update(overall_delta_us=550, main_graph_delta_us=421)
        reflection = reflect(e, obs)
        self.assertEqual(reflection["classification"], "CONFIRMED")
        self.assertNotIn("failed_hypothesis", reflection)
        self.assertEqual(curate(e, self.base)["operations"], [])
        obs["overall_delta_us"] = 0
        self.assertEqual(reflect(e, obs)["classification"], "INCONCLUSIVE")
        for key in obs["endpoint_contract"]:
            other = deepcopy(obs)
            other["endpoint_contract"][key] = "different"
            self.assertEqual(reflect(e, other)["classification"], "ENDPOINT_INCOMPATIBLE")

    def test_all_cards_independently_execute(self):
        examples = load("fixtures/card_controls.json")
        for card in self.cards:
            with self.subTest(card=card["id"]):
                control = examples[card["id"]]
                out = decision([card], control)
                self.assertEqual(out["terms"], control["expected"])
                self.assertTrue(out["terms"] or out["checks"])
                self.assertTrue(generality(card))
                if out["checks"]:
                    self.assertTrue(any(not s["passed"] for s in out["checks"]))

    def test_safe_numeric_grammar(self):
        self.assertEqual(evaluate("abs(-x) + floor(2.9) + min(3, ceil(1.1))", {"x": 4}), 8)
        for term in ("x.__class__", "eval(x)", "lambda: 1", "x[0]", "2**5", "1/0", "1e999"):
            with self.assertRaises(ValueError):
                evaluate(term, {"x": 2})

    def test_confirmed_prior_skips_bundle(self):
        obs = self.episodes[0]["observation"]
        obs.update(overall_delta_us=550, main_graph_delta_us=421)
        with patch("mk_sim.harness_staging.evidence.observe",
                   side_effect=[obs, self.episodes[1]["observation"]]):
            result = build()
        self.assertEqual(len(result), 1)
        self.assertTrue(next(iter(result)).startswith("PROP-T4-"))

    def test_guard_blocks_unsupported_inference(self):
        c = self.cards[10]
        inputs = dict(load("fixtures/card_controls.json")[c["id"]]["inputs"],
                      nuisance_bounded=True, proxies_agree=True, observed_rows=[[1, 1], [2, 2]])
        self.assertEqual(execute_card(c, inputs)["assessment"], "BLOCKED")
        inputs["observed_rows"] = [[1, 0], [0, 1]]
        self.assertEqual(execute_card(c, inputs)["assessment"], "BLOCKED")

    def test_unselected_conditional_directive_and_unknown_field(self):
        c = self.cards[13]
        for field, directive in [("startup_dominated", "SELECT_WIDTH_64"),
                                 ("unknown_flag", "REQUEST_EVIDENCE"),
                                 ("startup_dominated", "RECOMMEND_PROBE_FIRST")]:
            c["decision_procedure"]["when"] = dict(field=field, directive=directive)
            with self.assertRaises(ValueError):
                validate(c, schema("modeling_pattern"))
            with self.assertRaises(ValueError):
                check_card(c)
            with self.assertRaises(ValueError):
                execute_card(c, {field: False})
            self.assertEqual(self.report()["EG1"], "FAIL")

    def test_authority_specific_directives(self):
        c = self.cards[0]
        for directive in ("CHOOSE_WINNER", "REQUEST_PROTOCOL_CHECK", "RECOMMEND_PROBE_FIRST"):
            c["decision_procedure"]["directive"] = directive
            with self.assertRaises(ValueError):
                check_card(c)
            with self.assertRaises(ValueError):
                execute_card(c, {})

    def test_unknown_check_field(self):
        c = self.cards[13]
        c["decision_procedure"]["checks"][0]["field"] = "always_ok"
        with self.assertRaises(ValueError):
            check_card(c)
        with self.assertRaises(ValueError):
            execute_card(c, {"always_ok": True})

    def test_conditional_control_both_sides(self):
        proc = self.cards[12]["decision_procedure"]
        for branch in (proc, proc["when"]):
            with self.subTest(directive=branch["directive"]):
                original = branch["directive"]
                branch["directive"] = "REQUEST_EVIDENCE"
                result = self.report()
                self.assertEqual((result["EG1"], result["EG2"]), ("FAIL", "FAIL"))
                branch["directive"] = original

    def test_checklist_deletions(self):
        for index in (7, 10, 11, 13):
            c = self.cards[index]
            proc = c["decision_procedure"]
            original = proc["checks"]
            proc["checks"] = original[:1]
            report = self.report()
            self.assertEqual((report["EG1"], report["EG2"]), ("FAIL", "FAIL"))
            if index == 13:
                self.assertFalse(report["details"]["scores"]["t4"]["directive"])
            proc["checks"] = original

    def test_tail_wave_floor_fails(self):
        term = self.cards[0]["model"]["terms"][0]
        term["expression"] = term["expression"].replace("ceil", "floor")
        report = self.report()
        self.assertEqual((report["EG1"], report["EG2"]), ("FAIL", "FAIL"))

    def test_recommend_requires_registered_observed_identification(self):
        card = self.cards[12]
        card.update(decision_authority="RECOMMEND", verified_scope="LOCAL_PROBE")
        card["decision_procedure"]["directive"] = "RECOMMEND_SCOPED_CANDIDATE"
        check_card(card)
        inputs = load("fixtures/card_controls.json")[card["id"]]["inputs"]
        rows = [[1, 0], [2, 10], [1, 10]]
        ref = "REF-999"
        seal = observation_digest(card, ref, rows)
        evidence = dict(source_ref=ref, observation_sha256=seal, probe_rows=rows)
        for extra in ({}, {"observed_rows": rows}, {"observed_evidence": evidence}):
            out = execute_card(card, {**inputs, **extra})
            self.assertEqual(out["action"], "REQUEST_CHECK")
            self.assertEqual(out["directive"], "REQUEST_EVIDENCE")
            self.assertEqual(out["interpretation"], "DIAGNOSTIC_ONLY")
            self.assertEqual(out["identifiability"]["status"], "PLANNED_IDENTIFIABLE")
            self.assertIsNone(out["value"])
            self.assertTrue(out["reason"])
        # Synthetic, in-memory trust anchor only. Never register fabricated evidence.
        record = dict(type="PROSPECTIVE_VALIDATION", stance="SUPPORTS",
                      endpoint_scope="LOCAL_PROBE", observation_sha256=seal)
        with patch("mk_sim.harness_staging.validation.load", return_value={ref: record}):
            result = execute_card(card, dict(inputs, observed_evidence=evidence))
            self.assertEqual(result["identifiability"]["status"], "OBSERVED_IDENTIFIABLE")
            self.assertEqual(result["action"], "RECOMMEND")
            self.assertEqual(result["verified_scope"], "LOCAL_PROBE")
            self.assertEqual(result["value"], 16)
            for bad in (dict(evidence, probe_rows=[[1, 0], [0, 1]]),
                        dict(evidence, observation_sha256="0"*64), dict(evidence, source_ref="REF-1")):
                out = execute_card(card, dict(inputs, observed_evidence=bad))
                self.assertEqual(out["action"], "REQUEST_CHECK")
            changed = dict(card, verified_scope="END_TO_END")
            out = execute_card(changed, dict(inputs, observed_evidence=evidence))
            self.assertEqual(out["action"], "REQUEST_CHECK")

    def test_attributed_but_collinear_measurements(self):
        card = dict(self.cards[12], decision_authority="RECOMMEND", verified_scope="LOCAL_PROBE")
        ref, rows = "REF-999", [[1, 2], [2, 4]]
        seal = observation_digest(card, ref, rows)
        evidence = dict(source_ref=ref, probe_rows=rows, observation_sha256=seal)
        record = dict(type="PROSPECTIVE_VALIDATION", stance="SUPPORTS",
                      endpoint_scope="LOCAL_PROBE", observation_sha256=seal)
        inputs = load("fixtures/card_controls.json")[card["id"]]["inputs"]
        with patch("mk_sim.harness_staging.validation.load", return_value={ref: record}):
            result = execute_card(card, dict(inputs, observed_evidence=evidence))
        self.assertEqual(result["identifiability"]["status"], "UNIDENTIFIED")
        self.assertEqual(result["action"], "REQUEST_CHECK")

    def test_sensitivity_from_terms(self):
        c = self.cards[12]
        c["model"]["terms"][0]["expression"] = "startup * rounds"
        self.assertEqual(self.report()["EG3"], "FAIL")
