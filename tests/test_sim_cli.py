import io
import json
import unittest
from contextlib import redirect_stdout, redirect_stderr
from unittest.mock import patch

from mk_sim.cli import legacy_advice, main


class Entry(unittest.TestCase):
    def call(self, *args):
        with redirect_stdout(io.StringIO()) as out:
            main(["glm53_flash_m32", *args])
        return json.loads(out.getvalue())

    def test_raw(self):
        raw = self.call("predict", "--no-advise")
        result = self.call("predict")
        self.assertEqual(raw, {"raw_prediction": result["raw_prediction"]})
        self.assertLessEqual(len(result["summary"]), 4)
        self.assertTrue({"EXP-006", "EXP-011"} <= {w["id"] for w in result["warnings"]})

    def test_lever(self):
        self.assertIn("EXP-002", self.call("lever", "--lever", "W13_v4b")["summary"])

    def test_probe(self):
        self.assertFalse(self.call("probe", "--dry-run")["measured"])

    def test_stderr(self):
        with patch("mk_sim.cli.os.getenv", return_value="1"), redirect_stderr(io.StringIO()) as err:
            legacy_advice("ep16", {"is_cross_node": True}, {})
        self.assertIn("EXP-014", err.getvalue())

    def test_seal_and_record(self):
        import shutil
        import tempfile
        from pathlib import Path
        from uuid import uuid4
        root = Path(tempfile.gettempdir()) / uuid4().hex
        self.addCleanup(shutil.rmtree, root)
        ticket = self.call("seal", "--state-dir", str(root), "--revision", "v1",
                           "--env-fingerprint", "env", "--validation-scope", "clean",
                           "--baseline-ms", "20")["ticket"]
        receipt = root / "observed.json"
        receipt.write_text(json.dumps(dict(main_graph_ms=19, endpoint="main_graph_ms",
                                           valid=True, parity_passed=True, changed_knobs=1,
                                           receipt_sha256="1"*64, env_fingerprint="env")))
        result = self.call("record", "--state-dir", str(root), "--ticket-id", ticket["ticket_id"],
                           "--receipt", str(receipt))
        self.assertEqual(result["state"], "SUCCESS")
