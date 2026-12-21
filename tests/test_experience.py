"""Local-only regression tests. No torch imports, devices or production proposals."""
from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
from uuid import uuid4
import unittest
from unittest.mock import Mock, patch

from mk_sim.experience import cards, feedback, sim_advisor
from mk_sim.probes import probe_schema as schema
from mk_sim.probes import probe_950dt_lightweight as probe


import shutil
import tempfile
from dataclasses import replace
from mk_sim.experience.ledger import Ledger, Scope


def all_cards():
    return sorted((c for domain in cards.DOMAINS for c in cards.load_cards(domain=domain)),
                  key=lambda c: c["id"])


class Cards(unittest.TestCase):
    def test_evidence(self):
        self.assertEqual([len(cards.load_cards(domain=d)) for d in cards.DOMAINS], [20, 1, 1])
        self.assertEqual([c["id"] for c in all_cards()], [f"EXP-{i:03}" for i in range(1, 23)])
        self.assertFalse(cards.match_cards({"edit_count": 752, "is_cross_node": True}))

    def test_triggers(self):
        cases = [
            {"bs": 1, "family": "W13"}, {"family": "W13"}, {"family": "K13_SHARED"},
            {"family": "K8"}, {"op_body_us": 4}, {"family": "W2_B"}, {"family": "MHC"},
            {"op_id": 73}, {"bare_dag_ms": 1}, {"natural": True}, {"hbm_eff_pct": .78},
            {"remaining_edge_budget": 21}, {"edit_count": 752}, {"is_cross_node": True},
            {"hotswap_seq_in_proc": 6}, {"family": "S0"}, {"single1": True},
            {"bench_scope": "single_card_abba"}, {"variant": "Opt2C"}, {"framework": "VA"},
            {"calibration_points": 2}, {"family": "W13", "natural": True}]
        for c, ctx in zip(all_cards(), cases, strict=True):
            with self.subTest(c["id"]):
                self.assertTrue(cards.evaluate_predicate(c["trigger_conditions"], ctx))
                self.assertFalse(cards.evaluate_predicate(c["trigger_conditions"], {}))

    def test_language(self):
        for op, v in (("gt", 2), ("gte", 3), ("lt", 4), ("lte", 3), ("eq", 3),
                      ("ne", 4), ("exists", True), ("in", [2, 3])):
            leaf = {"field": "op.n", "op": op, "value": v}
            self.assertTrue(cards.evaluate_predicate(leaf, {"op": {"n": 3}}))
            self.assertFalse(cards.evaluate_predicate(leaf, {}))
        contains = {"field": "tags", "op": "contains", "value": "cold"}
        self.assertTrue(cards.evaluate_predicate(contains, {"tags": ["cold"]}))
        self.assertFalse(cards.evaluate_predicate(dict(contains, op="eq", value=1), {"tags": True}))

    def test_invalid_predicates(self):
        for x in ({"any_of": []}, {"all_of": [], "op": "eq"}, {"field": "__class__", "op": "exists"},
                  {"field": "x", "op": "eval", "value": "x"}, {"field": "x", "op": "gt", "value": True}):
            with self.assertRaises(ValueError):
                cards.evaluate_predicate(x, {})

    def test_invalid_card(self):
        c = cards.load_cards()[0]
        c["empirical_evidence"][0]["path"] = "../escape"
        with self.assertRaises(ValueError):
            cards.validate_card(c)

    def test_cap_and_order(self):
        ctx = dict(family="W13", natural=True, op_id=73, parity_passed=False, edit_count=800,
                   hotswap_seq_in_proc=6, remaining_edge_budget=21, bs=1)
        hits = cards.match_cards(ctx, top_k=200)
        self.assertGreater(len(hits), 4)
        self.assertEqual(hits, cards.match_cards(ctx, list(reversed(cards.load_cards()))))
        self.assertTrue(all(c["severity"] == "BLOCK" for c in hits))


class Advisor(unittest.TestCase):
    def test_bs_labels_and_nullable_features(self):
        for n in range(1, 5):
            for field in ("bs", "target_bs"):
                ctx = {field: f"BS{n}", "features": None}
                self.assertEqual(sim_advisor._snapshot(ctx, {}, "predict_scaling")["bs"], n)

    def test_general_bs1_includes_dense_floor(self):
        for bounds in ({"bs": 1}, {"target_bs": "BS1"}, {"concurrency": 8}, {"concurrency": 8, "arm": "A"}):
            ctx = dict(bounds, task="predict_scaling", features=None)
            hits = self.adv.advise_prediction(ctx, {})["warnings"]
            self.assertIn("EXP-006", [c["id"] for c in hits])
            self.assertIn("EXP-011", [c["id"] for c in hits])

    def setUp(self):
        self.adv = sim_advisor.SimAdvisor()

    def test_dataclass_and_immutability(self):
        @dataclass(frozen=True)
        class Context:
            family: str
            features: dict
        ctx = Context("KDA_S0", {"op_id": 73})
        raw = dict(main_graph_ms=27.8, nested=[{}])
        before = deepcopy((ctx, raw))
        with patch("builtins.open", side_effect=AssertionError("unexpected IO")):
            result = self.adv.advise_prediction(ctx, raw)
        self.assertIs(result["raw_prediction"], raw)
        self.assertEqual(before, (ctx, raw))
        ids = [c["id"] for c in result["warnings"]]
        self.assertIn("EXP-016", ids)
        self.assertIn("EXP-008", ids)

    def test_lever_and_hotswap(self):
        for family, expected in (("W13_v4b", "EXP-002"), ("K13_shared", "EXP-003"),
                                 ("W2_B", "EXP-006"), ("K8_v2", "EXP-004")):
            out = self.adv.advise_lever({}, {"lever": family})
            self.assertIn(expected, [c["id"] for c in out["warnings"]])
        out = self.adv.advise_hotswap({"family": "K8"}, -.1177)
        self.assertEqual(out["raw_prediction"], -.1177)
        self.assertEqual(out["warnings"][0]["id"], "EXP-004")
        self.assertIn("−0.5387875", out["warnings"][0]["warning"])

    def test_interval(self):
        ctx = dict(calibration_residuals_ms=list(range(1, 21)), calibration_matched=True)
        def interval():
            return self.adv.advise_prediction(ctx, {"main_graph_ms": 30})["confidence_interval_90_ms"]
        self.assertEqual(interval(), [11, 49])
        ctx["dependencies_changed"] = True
        self.assertIsNone(interval())

    def test_demo(self):
        output = io.StringIO()
        with redirect_stdout(output):
            sim_advisor.main(["--demo"])
        self.assertEqual(json.loads(output.getvalue())["warnings"][0]["id"], "EXP-004")


class Feedback(unittest.TestCase):
    def test_nullable_features(self):
        row = feedback.record_silicon_observation(10, 10, {"features": None}, emit=False)
        self.assertEqual(row["classification"], "noise")

    def test_classes(self):
        for ctx, kind in (({"physics_violation": True}, "physics_gap"),
                          ({"reference_drift": True, "same_sign_runs": 3}, "calibration_drift"),
                          ({}, "new_experience"), ({"noise_ms": 2}, "noise")):
            row = feedback.record_silicon_observation(20, 21, ctx)
            self.assertEqual(row["classification"], kind)
            self.assertEqual(row["residual_ms"], 1)
            self.assertNotIn("proposal", row)

    def test_proposals_independent_and_idempotent(self):
        root = Path(tempfile.gettempdir()) / uuid4().hex
        self.addCleanup(shutil.rmtree, root)
        ctx = dict(valid=True, endpoint_match=True, receipt_sha256="a" * 64)
        for ticket in ("pending", "other", "other"):
            row = feedback.record_silicon_observation(12, 11, dict(ctx, ticket_id=ticket), state_dir=root)
            self.assertFalse(row["auto_apply"])
        self.assertEqual(len(list((root / "proposals").glob("*.jsonl"))), 2)

    def test_incompatible(self):
        for obj in ({"step_itl_ms": 40}, {"main_graph_ms": float("nan")}):
            with self.assertRaises(ValueError):
                feedback.record_silicon_observation({"main_graph_ms": 30}, obj, {})

    def test_mismatch_overrides_declared_match(self):
        ctx = dict(valid=True, endpoint_match=True, receipt_sha256="a" * 64)
        row = feedback.record_silicon_observation(
            dict(main_graph_ms=28, workload="BS1"),
            dict(main_graph_ms=33, workload="BS4", pure_eager=1), ctx, emit=False)
        self.assertIn("mismatch_workload", row["gates"])
        self.assertIn("invalid_receipt", row["gates"])



class Evolution(unittest.TestCase):
    def setUp(self):
        root = Path(tempfile.gettempdir()) / uuid4().hex
        self.ledger = Ledger(root)
        self.addCleanup(shutil.rmtree, root)
        self.scope = Scope("r1", "glm53_flash_m32", "bs1", "main_graph_ms", "clean")

    def seal(self):
        return self.ledger.seal(self.scope, {"main_graph_ms": 10}, 11, "env", .1, 1,
                                ["EXP-006", "EXP-011"])["ticket_id"]

    def test_pending(self):
        ticket = self.seal()
        self.assertTrue(self.ledger.pending(self.scope))
        with self.assertRaises(ValueError):
            self.ledger.promote(self.scope, "X")
        other = replace(self.scope, revision="r2")
        self.assertEqual(self.ledger.promote(other, "X"), "SHADOW")
        self.assertEqual(self.ledger.promote(other, "X"), "ADVISORY")
        self.assertEqual(self.ledger.record(ticket, {})["state"], "TECHNICAL_INVALID")
        self.assertFalse(self.ledger.pending(self.scope))
        with self.assertRaises(ValueError):
            self.ledger.record(ticket, {})

    def test_quarantine(self):
        for i, (ms, status) in enumerate([(12, "FAILURE"), (11, "NEAR_TIE"), (10, "SUCCESS")]):
            votes = {"EXP-006": "helpful" if i == 1 else "harmful"}
            if not i:
                votes["EXP-011"] = "severe_l0"
            receipt = dict(main_graph_ms=ms, endpoint="main_graph_ms", env_fingerprint="env",
                           valid=True, parity_passed=True, receipt_sha256=str(i)*64,
                           changed_knobs=1, card_feedback=votes)
            self.assertEqual(self.ledger.record(self.seal(), receipt)["state"], status)
            self.assertEqual(len(self.ledger.quarantined(self.scope.domain)), 1 + int(i == 2))
        warnings = sim_advisor.SimAdvisor(ledger=self.ledger).advise_prediction({"bs": 1}, {})["warnings"]
        self.assertEqual(sum("[QUARANTINED]" in w["title"] for w in warnings), 2)

    def test_package_read_only(self):
        with self.assertRaises(ValueError):
            Ledger(Path(cards.__file__).parent)

    def test_snapshot_units_and_tier(self):
        from mk_sim.models.glm53_flash_m32 import Glm53M32Simulator
        sim = Glm53M32Simulator.calibrate_from_tier("tier2_va",
            dict(cold_bw_tbs=3., t_issue_us=1., kappa_route=1.))
        raw = sim.predict_regime(32)
        ctx = sim.build_context_snapshot(raw, "K13_shared")
        self.assertEqual(ctx.features["calibration_points"], 3)
        row = raw.ops["K13_shared"]
        self.assertEqual(ctx.features["overlap_pct"], row.hidden_ms / row.union_ms)
        ids = {w["id"] for w in sim_advisor.SimAdvisor().advise_prediction(ctx, raw)["warnings"]}
        self.assertIn("EXP-020", ids)
        self.assertNotIn("EXP-021", ids)
