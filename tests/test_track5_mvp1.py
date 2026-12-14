import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from mk_sim.track5 import backend,blind,blade,rich
from mk_sim.track5.blind_guard import OUT,seal


class Reconstruction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = OUT/"mvp1"
        cls.data = {b:blind.read_sealed(cls.root/b) for b in blind.NAMES}

    def test_guard(self):
        for d in self.data.values():
            audit = d["read_audit"]
            self.assertEqual(audit["forbidden_reads"],0)
            self.assertEqual(audit["denied"],[])
            self.assertTrue(audit["isolated"] and audit["no_site"])
            self.assertEqual(audit["approved_opens"],d["manifest"]["allowed_files"])
            self.assertNotIn("frontends.py",audit["modules"])
            self.assertEqual(len(audit["receipts"]),1)
            self.assertEqual(d["cost_model"]["calibration"]["payload"]["samples"],{})

    def test_negative_read(self):
        script = Path(blind.__file__).with_name("isolated.py")
        subprocess.run([sys.executable,"-I","-B","-S",str(script),"--negative-test"],check=True)

    def test_isolated_reproduction(self):
        # Reuse only approved input receipts. Compare to the seal in the parent.
        script = Path(blind.__file__).with_name("isolated.py")
        for name,d in self.data.items():
            with (self.root/name/"manifest.json").open("rb") as stream:
                raw = subprocess.check_output([sys.executable,"-I","-B","-S",str(script)],stdin=stream)
            replay = json.loads(raw)
            for key in ("nominal_prediction","counter_proofs","schedule","uncertainty_prediction","physical_graph"):
                self.assertEqual(seal(replay[key]),seal(d[key]))

    def test_seal_detects_mutation(self):
        original = Path.read_bytes
        def tamper(path):
            return b"{}" if path.name=="schedule.json" else original(path)
        with patch.object(Path,"read_bytes",tamper):
            with self.assertRaisesRegex(ValueError,"changed prediction"):
                blind.read_sealed(self.root/"c8")

    def test_k14_inside_c8(self):
        p,e = blind.restore(self.data["c8"])
        rows = blind.diagnostics(p,e)["k14"]
        self.assertEqual(len(rows),8)
        for i,r in enumerate(rows):
            self.assertEqual(r["producers"],list(range(4*i,4*i+4)))
            self.assertEqual(r["producers"],r["consumers"])
            self.assertEqual(r["w_phys"],4)
        self.assertEqual(e.result.l2_hits,128)

    def test_semantics(self):
        for name,d in self.data.items():
            p,_ = blind.restore(d)
            c = p.physical.candidate
            self.assertEqual(len(blind.validate_semantics(c,d["macro_graph"])),16 if name=="kda" else 19)
            self.assertEqual(len(c.lane_queues),96)
            self.assertGreaterEqual(sum(len(o.effects) for o in c.macro.ops),2)
            self.assertEqual(seal(c.lane_queues),seal(d["schedule"]))

    def test_gate_replay(self):
        for name,d in self.data.items():
            p,e = blind.restore(d)
            pred = d["nominal_prediction"]
            self.assertLessEqual(abs(e.us-pred["span_us"]),.001)
            candidate = rich.construction(blind.NAMES[name],tuple(pred["selected"]))
            self.assertEqual(backend.prepare(candidate).keys(),p.keys())
            self.assertGreater(1-e.us/pred["stock_us"],.05)
            self.assertTrue(d["uncertainty_prediction"]["vs_stock"]["promote"])

    def test_recipe(self):
        for d in self.data.values():
            p,_ = blind.restore(d)
            doc = json.loads(json.dumps(blade.recipe(p)))
            self.assertTrue(blade.reconcile(p,doc)["structural_match"])
            doc["queue_preferences"][0].append(0)
            self.assertFalse(blade.reconcile(p,doc)["structural_match"])

    def test_reference_status(self):
        scores = json.loads((self.root/"three_way.json").read_bytes())
        self.assertEqual(scores["holdout_timing_reads"],0)
        self.assertEqual(scores["status"],"REFERENCE_NOT_COMPARABLE")
        for name,v in scores["blocks"].items():
            self.assertLessEqual(v["replay_error_us"],.001)
            self.assertGreater(v["reference_us"],0)
            self.assertEqual(v["prediction_seal"],json.loads((self.root/name/"prediction_seal.json").read_bytes())["sha256"])

    def test_rich_domains(self):
        report = json.loads((OUT/"large_space_shootout.json").read_bytes())
        self.assertEqual(len(report["runs"]),120)
        for name,n in zip(rich.NAMES,(2304,4320)):
            self.assertEqual(len({rich.decode(name,k).lane_queues for k in rich.domain(name)}),n)
            self.assertEqual(report["oracles"][name]["distinct_queues"],n)
            scores = dict(zip(rich.domain(name),report["oracles"][name]["values"],strict=True))
            for row in report["runs"]:
                if row["instance"]==name:
                    self.assertAlmostEqual(row["us"],scores[tuple(row["key"])],places=6)
                    self.assertLessEqual(row["evals_l1"],256)

    def test_rich_deterministic(self):
        for name in rich.NAMES:
            a,b = [rich.run(name,"O4",53,budget=8) for _ in range(2)]
            self.assertEqual((a["key"],a["sha"],a["selected"]),(b["key"],b["sha"],b["selected"]))
