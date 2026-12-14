from unittest import TestCase
import hashlib
from mk_sim.harness_staging.contracts import ROOT
from mk_sim.harness_staging.contracts import constitution, digest, load, schema, validate
from mk_sim.harness_staging.validation import check_card, dimension, lint


class Contracts(TestCase):
    def test_evidence_digests_and_archive(self):
        refs = load("playbook/evidence_registry.json")
        types = load("playbook/reasoning_policy.json")["evidence_types"]
        self.assertEqual(len(types), 5)
        for entry in refs.values():
            self.assertIn(entry["type"], types)
            self.assertNotEqual(entry["type"], "PROSPECTIVE_VALIDATION")
            source = (ROOT.parent if entry["source"].endswith(".md") else ROOT) / entry["source"]
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), entry["sha256"])
        root = load("playbook/lineage.jsonl")
        self.assertEqual(root["parents"], [digest(load("playbook/archive/V0/modeling_patterns.json"))])
        self.assertTrue(all(r["rule_zh"] for r in load("constitution/constitution.json")["rules"]))

    def test_canonical(self):
        self.assertEqual(digest({"a": 1, "b": 2}), digest({"b": 2, "a": 1}))
        self.assertEqual(constitution(), load("playbook/lineage.jsonl")["constitution"])
        self.assertEqual(len(load("constitution/constitution.json")["rules"]), 18)

    def test_v0(self):
        cards = load("playbook/modeling_patterns.json")
        self.assertEqual(len({c["id"] for c in cards}), 12)
        for c in cards:
            check_card(c)
            self.assertEqual(c["revision"], 1)

    def test_bad_contract(self):
        c = load("playbook/modeling_patterns.json")[0]
        for patch in ({"revision": True}, {"title": ""}, {"decision_authority": "AUTO"},
                      {"evidence_refs": ["REF-999"]}, {"alternatives": []}, {"hidden": 1}):
            with self.assertRaises(ValueError):
                check_card(dict(c, **patch))
        with self.assertRaises(ValueError):
            validate({"op": "REPLACE_ALL"}, schema("delta"))

    def test_ast(self):
        for text in ("__import__('os')", "f(x)", "x.real", "x[0]", "x**x",
                     "lambda: x", "x if x else 0", "x + y", "x * True", "x/0"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                dimension(text, {"x": (0, 1), "y": (1, 0)})

    def test_leaks(self):
        for token in ("EP16", "Track 4", "remote-118", "run_me.py", "abcdef012345",
                      "10.2.3.4", "AllReduce", "MatMul", "A5"):
            with self.assertRaises(ValueError):
                lint({"nested": [token]})
