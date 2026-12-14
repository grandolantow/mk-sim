import json
from itertools import combinations
from statistics import median
from unittest import TestCase

from mk_sim.harness_staging.dry_run_evolve import build_runtime_views
from mk_sim.harness_staging.retrieval import cjk_aware_token_estimate
from mk_sim.harness_staging.runtime_gates import budget
from mk_sim.harness_staging.runtime_projection import ENTRY


class RuntimeBudget(TestCase):
    def test_all_combinations(self):
        for name, files in build_runtime_views().items():
            with self.subTest(view=name):
                stats = json.loads(files["runtime_gate_report.json"])["budget"]
                cards = [v for k, v in files.items() if k.startswith("runtime_cards/")]
                entry = files[ENTRY]
                self.assertEqual(len(cards), 14)
                self.assertLessEqual(max(map(len, cards)), 2600)
                self.assertLessEqual(len(entry), 4096)
                self.assertLessEqual(cjk_aware_token_estimate(entry.decode()), 1400)
                for n, count, limit in [(1, 14, 6500), (2, 91, 9000), (3, 364, 11500)]:
                    batches = [entry + b"".join(group) for group in combinations(cards, n)]
                    sizes = list(map(len, batches))
                    tokens = [cjk_aware_token_estimate(b.decode()) for b in batches]
                    self.assertEqual(len(batches), count)
                    self.assertLessEqual(max(sizes), limit)
                    self.assertEqual(stats[str(n)]["count"], count)
                    self.assertEqual(stats[str(n)]["bytes"]["max"], max(sizes))
                    self.assertEqual(stats[str(n)]["estimated_tokens"]["max"], max(tokens))
                    if n == 2:
                        self.assertLessEqual(median(sizes), 7000)
                        self.assertLessEqual(max(tokens), 3000)
                    if n == 3:
                        self.assertLessEqual(max(tokens), 4096)
                pages = {k: v.decode() for k, v in files.items() if k.endswith(".md")}
                pages["runtime_cards/ranking.md"] += "x" * 2601
                self.assertFalse(budget(pages)[0])
