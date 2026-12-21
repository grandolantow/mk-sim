import os
from unittest import TestCase, skipUnless
import hashlib
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import stat

from mk_sim.harness_staging.dry_run_evolve import OUTPUT, safe_path, build
from mk_sim.harness_staging.contracts import ROOT


class Isolation(TestCase):
    @skipUnless(os.getenv("MK_SIM_CHECK_HISTORICAL_FREEZE") == "1", "historical S0 audit only")
    def test_frozen_simulator(self):
        checkout = Path(__file__).resolve().parents[3]
        lines = (ROOT / "frozen_simulator.sha256").read_text().splitlines()
        self.assertEqual(len(set(lines)), 90)
        for line in lines:
            sha, path = line.split("  ")
            self.assertEqual(hashlib.sha256((checkout / Path(path).relative_to("simulator/mk-sim")).read_bytes()).hexdigest(), sha, path)

    def test_escape(self):
        for path in (OUTPUT.parent, OUTPUT / ".." / "other", OUTPUT.parent / "proposals2"):
            with self.assertRaises(ValueError):
                safe_path(path)

    def test_symlink_and_windows_junction(self):
        for mode, attrs in ((stat.S_IFLNK, 0), (stat.S_IFDIR, stat.FILE_ATTRIBUTE_REPARSE_POINT)):
            with patch.object(Path, "lstat", return_value=SimpleNamespace(
                    st_mode=mode, st_file_attributes=attrs)), self.assertRaises(ValueError):
                safe_path(OUTPUT / "linked" / "bundle")

    def test_reproducible_manifests(self):
        bundles = build()
        self.assertEqual(bundles, build())
        for name, files in bundles.items():
            manifest = files["checksums.sha256"]
            self.assertTrue(name.endswith(hashlib.sha256(manifest).hexdigest()[:16]))
            self.assertEqual(len(manifest.splitlines()), len(files) - 1)
            for line in manifest.decode().splitlines():
                sha, path = line.split("  ")
                self.assertEqual(sha, hashlib.sha256(files[path]).hexdigest())
