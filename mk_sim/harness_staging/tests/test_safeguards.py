"""Negative controls for admission, trial isolation and retrieval."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from mk_sim.harness_staging import evidence
from mk_sim.harness_staging.contracts import canonical, digest, load
from mk_sim.harness_staging.deltas import curate, merge
from mk_sim.harness_staging.gates import behavior
from mk_sim.harness_staging.hypotheses import RecordedReasoningProvider, decision
from mk_sim.harness_staging.retrieval import canary_review, retrieve


class Safeguards(TestCase):
    def setUp(self):
        self.base = load("playbook/modeling_patterns.json")
        self.provider = RecordedReasoningProvider()

    def test_hindsight_poison(self):
        before = evidence.replay("ep16", self.base, self.provider)
        with patch.object(evidence, "observe", return_value={"poison": "future-only"}):
            after = evidence.replay("ep16", self.base, self.provider)
        self.assertNotEqual(before["observation"], after["observation"])
        self.assertEqual(before["freeze_sha256"], after["freeze_sha256"])
        self.assertNotIn(b"future-only", canonical(after["prediction"]))

    def test_fabricated_reseal(self):
        episode = evidence.replay("t4", self.base, self.provider)
        episode["prediction"]["claim"] = "already know the result"
        episode["freeze_sha256"] = digest({k: episode[k] for k in
            ("episode", "problem", "historical_prior", "prediction")})
        with self.assertRaisesRegex(ValueError, "hindsight"):
            behavior(self.base, self.base, [episode])

    def test_sparse_transfer_has_no_fake_bound(self):
        problem = load("fixtures/transfer/CASE-01.json")["problem"]
        self.assertEqual(decision(self.base, problem)["action"], "REQUEST_EVIDENCE")

    def test_opposite_control_generalizes(self):
        problem = load("fixtures/transfer/CASE-08.json")["problem"]
        problem["inputs"].update(widths=[24, 12, 6], workers=48)
        self.assertEqual(decision(self.base, problem)["value"], 24)

    def test_canary_triggers(self):
        self.assertEqual(canary_review(9, []), "CONTINUE")
        self.assertEqual(canary_review(10, []), "REVIEW")
        self.assertEqual(canary_review(1, ["HARMFUL"] * 2 + ["OK"] * 3), "QUARANTINE")
        self.assertEqual(canary_review(1, ["HARMFUL"] * 2 + ["OK"] * 4), "CONTINUE")

    def test_material_dependency_failures(self):
        c = deepcopy(self.base[0])
        c["decision_authority"] = "RECOMMEND"
        env = dict(c["validity_dependencies"])
        env.pop("on_dependency_change")
        env.pop("dependency_scope")
        self.assertEqual(set(env), {"architecture", "calibration_fingerprint"})
        for key in env:
            with self.subTest(dependency=key):
                state = retrieve([c], {"independent_service": True, "shared_bus_saturated": False},
                                 {**env, key: "changed"})["items"][0]
                self.assertEqual(state["validity"], "REVALIDATION_REQUIRED")
                self.assertEqual(state["decision_authority"], "INFORM")
        self.assertEqual(c["decision_authority"], "RECOMMEND")

    def test_oversized_summary_does_not_starve_next(self):
        huge = dict(self.base[0], id="PAT-A", question="长" * 5000)
        result = retrieve([huge, self.base[0]], {"independent_service": True, "shared_bus_saturated": False})
        self.assertEqual([i["id"] for i in result["items"]], [self.base[0]["id"]])

    def test_ranking_never_sees_unknown_or_incompatible(self):
        seen = []
        retrieve(self.base, {"shared_bus_saturated": False, "independent_service": True},
                 score=lambda c: seen.append(c["id"]) or 1)
        self.assertEqual(seen, ["PAT-LINEAR-STRIPING"])

    def test_malicious_append_cannot_leak(self):
        branch = curate(evidence.replay("ep16", self.base, self.provider), self.base)
        branch["operations"][1]["value"] = "use remote-101"
        with self.assertRaises(ValueError):
            merge(self.base, branch)
