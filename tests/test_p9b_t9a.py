"""P9-B offline freeze, physical witnesses and archive-based launch checks."""
import json
from pathlib import Path
import shutil
import sys
import tarfile
from uuid import uuid4
import unittest
from unittest.mock import patch

from mk_sim.route2 import p9b_t9a as t

PLAN = "421339baedb6934b08d9b927df2483fa2120ab92abd3cbe2a4bef5884388a848"
PREDICTIONS = "993c9b7cc03996974911e489fbc7d3afc2067e398674da0d9e75da67e077a9ac"


class Offline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = t.read(t.FREEZE)

    def test_freeze(self):
        for folder in (t.OUT,t.PACK):
            self.assertEqual(t.digest((folder/t.FREEZE).read_bytes()),PREDICTIONS)
            self.assertEqual(t.digest((folder/(t.NEW+".plan")).read_bytes()),PLAN)
        self.assertEqual(t.digest((t.OUT/"certification.json").read_bytes()),self.data["cert_sha256"])
        self.assertEqual(self.data["contract"]["hashes"],t.certificate.EXPECTED_HASHES)
        self.assertEqual(len(t.read("diff.json")),122)

    def test_static_valid(self):
        cert = t.read("certification.json")
        self.assertEqual(cert[t.NEW]["plan_sha256"],PLAN)
        for name in ("small",t.NEW):
            c = cert[name]
            self.assertEqual(c["status"],"STATIC_VALID")
            self.assertEqual(c["rank_contract"]["status"],"PASS")
            self.assertEqual([r["rank"] for r in c["ranks"]],list(range(8)))
            for r in c["ranks"]:
                self.assertEqual(len(r["audit"]),6)
                self.assertEqual(set(r["audit"].values()),{"PASS"})
                self.assertEqual(r["direct_stage_checks"],293)
                self.assertEqual((r["physical_order"],r["transport"]),("PASS","PASS"))
                self.assertTrue(r["wave7_lane_priority"])

    def test_exact_nodes(self):
        seen = set()
        for rank,h,g in t.captures():
            seen.add(rank)
            self.assertEqual(h,self.data["rank_expansions"][str(rank)]["source_sha256"])
            w,d,i,_ = t.counters.expand_after(g,t.POL["OFF"],t.MODEL)
            self.assertEqual(len(g["nodes"]),64743)
            self.assertEqual(i,g["counters_after"])
            self.assertTrue(all((n["id"],n["wait_after"],n["notify_after"])==(j,w[j],d[j])
                                for j,n in enumerate(g["nodes"])))
            self.assertEqual(t.digest(t.encode([g["queue_offsets"],g["queue_tiles"],w,d,i])),
                             self.data["arms"][0]["counts"]["expanded_sha256"])
        self.assertEqual(seen,set(range(8)))

    def test_budgets(self):
        expected = {"OFF":(15931,98657,112940),"A":(20807,194327,17270),
                    "NoS-12":(21055,204199,7398),"E":(20780,195399,16198)}
        for rank in self.data["rank_expansions"].values():
            self.assertEqual(len(rank["arms"]),8)
            for key,s in rank["arms"].items():
                self.assertEqual(s["unsplit"],{})
                self.assertEqual(s["exact_nodes"],64743)
                self.assertEqual((s["physical_counters"],s["notify_edges"],s["remaining_edges"]),
                                 expected[key.split("/")[1]])
                self.assertEqual(s["edge_budget"],s["notify_edges"]+s["remaining_edges"])

    def test_paired(self):
        for m in ("v6","v22"):
            self.assertEqual(self.data["policy_order_zero_based"][m],[7,6,5])
            for i,a in enumerate(self.data["arms"]):
                row = a[m]
                self.assertEqual([w["step"] for w in row["windows"]],[8,12,16,20])
                self.assertTrue(all(len(w["rank_ms"])==8 for w in row["windows"]))
                self.assertEqual(len(row["stress_ms"]),54)
                if i:
                    self.assertEqual(row["stock"]["wins"],54)
                if i>1:
                    self.assertEqual(row["small"]["wins"],54)

    def test_pack(self):
        for line in (t.PACK/"pack.sha256").read_text().splitlines():
            h,name = line.split("  ")
            self.assertEqual(h,t.digest((t.PACK/name).read_bytes()))
        for path in t.PACK.glob("*.sh"):
            src = path.read_text()
            self.assertNotRegex(src,r"/tmp/infer|/root|/home")
            self.assertIn("findmnt",src)
        self.assertIn("ids=(1 7 7 1)",(t.PACK/"t9a_campaign.sh").read_text())

    def test_receipt_checker(self):
        # Replay historical stock and independent routing fixtures only to test
        # the verifier. No historical timings are used to fit or rank arms.
        from contextlib import chdir
        temp = str(t.OUT / uuid4().hex)
        Path(temp).mkdir()
        self.addCleanup(shutil.rmtree,temp)
        with chdir(temp):
            with tarfile.open(t.evidence.UPSTREAM/"measure-evidence.tgz") as tar:
                for m in tar:
                    if not m.isfile() or not m.name.startswith("measure/"):
                        continue
                    dest = Path(m.name.removeprefix("measure/")).resolve()
                    if not dest.is_relative_to(Path(temp)):
                        raise ValueError(dest)
                    if dest.name in ("capture.json","audit.json","warm-decode.json","service.log",
                                     "post-acceptance.json","samples.jsonl") or dest.name.startswith("prepared-static-sync-"):
                        dest.parent.mkdir(parents=True,exist_ok=True)
                        with dest.open("wb") as f:
                            shutil.copyfileobj(tar.extractfile(m),f)
            shutil.copytree(t.FLAGS.parent/"routing-dumps","routing-dumps")
            code = compile(t.VERIFY,"checker","exec")
            with patch.object(sys,"argv",["-",str(t.PACK),"0",temp]):
                with self.assertRaises(FileNotFoundError):
                    exec(code,{})
                # A missing reference must fail closed. Supply a matching test fixture.
                warm = json.loads(Path("result/warm-decode.json").read_bytes())
                samples = list(map(json.loads,Path("result/samples.jsonl").read_text().splitlines()))
                post = json.loads(Path("result/post-acceptance.json").read_bytes())
                tokens = [[r["output_token_ids"] for r in sorted(s["requests"],key=lambda r:r["dp_rank"])]
                          for s in [warm,*samples,post]]
                routes = {p.name:json.loads(p.read_bytes())["ids"] for p in Path("routing-dumps").glob("*.json")
                          if int(p.stem.split("-")[-1]) in (8,12,16,20,24)}
                parity = Path("parity.json")
                parity.write_bytes(t.encode(dict(tokens=tokens,routes=routes)))
                exec(code,{})
                tokens[0][0][0] += 1
                parity.write_bytes(t.encode(dict(tokens=tokens,routes=routes)))
                with self.assertRaisesRegex(SystemExit,"mismatch"):
                    exec(code,{})


if __name__=="__main__":
    unittest.main()

