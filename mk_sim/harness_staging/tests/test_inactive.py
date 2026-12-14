from unittest import TestCase
import contextlib
import io
from pathlib import Path

from mk_sim import harness_staging
from mk_sim.harness_staging.contracts import ROOT, load, policy
from mk_sim.harness_staging.dry_run_evolve import main


class Locks(TestCase):
    def test_inactive(self):
        self.assertIs(harness_staging.ENABLED, False)
        self.assertEqual(harness_staging.STATUS, "STAGED_INACTIVE")
        self.assertIs(policy()["enabled"], False)
        self.assertEqual(policy()["promotion"], "FORBIDDEN")
        self.assertEqual(policy()["allowed_wheels"], ["fixture"])

    def test_refusal(self):
        for args in ([], ["--emit-proposals"], ["--dry-run", "--promote"],
                     ["--dry-run", "--wheel", "production"],
                     ["--dry-run", "--output-root", "../other"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                main(args)
            self.assertEqual(exc.exception.code, 2)

    def test_discovery(self):
        forbidden = {"agents.md", "gemini.md", "skill.md", "plugin.json", "hooks.json"}
        for root in (ROOT, Path(harness_staging.__file__).parent):
            self.assertFalse([p for p in root.rglob("*") if p.name.lower() in forbidden])
        self.assertFalse(load("DRAFT_HOOKS_INACTIVE.json")["enabled"])
        self.assertTrue(load("DRAFT_PLUGIN_INACTIVE.json")["disabled"])
        self.assertLess((ROOT / "DRAFT_RULES_INACTIVE.md").stat().st_size, 2500)
