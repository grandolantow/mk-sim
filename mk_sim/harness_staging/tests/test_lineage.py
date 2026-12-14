from unittest import TestCase
from copy import deepcopy
from mk_sim.harness_staging.contracts import digest, load
from mk_sim.harness_staging.deltas import curate, merge
from mk_sim.harness_staging.evidence import replay
from mk_sim.harness_staging.hypotheses import RecordedReasoningProvider
from mk_sim.harness_staging.lineage import Archive, rollback


class Lineage(TestCase):
    def setUp(self):
        self.b = load("playbook/modeling_patterns.json")
        self.ops = [curate(replay(k, self.b, RecordedReasoningProvider()), self.b)
                    for k in ("ep16", "t4")]

    def test_merge_and_inverse(self):
        a = Archive(self.b)
        parents = [a.branch(merge(self.b, op), [digest(self.b)]) for op in self.ops]
        merged = merge(self.b, *self.ops)
        self.assertEqual(merged, merge(self.b, *reversed(self.ops)))
        self.assertEqual(len(merged), 14)
        self.assertEqual(merged[11]["revision"], 2)
        self.assertEqual(len(merged[11]["model"]["assumptions"]), 3)
        node = a.branch(merged, parents)
        for edge in a.edges[node]:
            child = rollback(merged, edge)
            self.assertEqual(child, a.read(edge["parent"]))
            self.assertEqual(rollback(child, a.edges[edge["parent"]][0]), self.b)
        merged[0]["revision"] += 1
        with self.assertRaises(ValueError):
            rollback(merged, a.edges[node][0])

    def test_conflicts(self):
        other = deepcopy(self.ops[0])
        other["operations"][0]["value"]["title"] = "different"
        with self.assertRaises(ValueError):
            merge(self.b, self.ops[0], other)
        with self.assertRaises(ValueError):
            merge(self.b, dict(other, base="stale"))
