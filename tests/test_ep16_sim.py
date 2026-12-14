"""CPU-only regression and real capture certificate checks."""
import json
from pathlib import Path
from statistics import mean
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mk_sim.ep16 import OUT, PROFILE
from mk_sim.ep16.capture import bind, certify, digest, metadata, planner, read_ranks
from mk_sim.ep16.model import Model, measured, remote, router
from mk_sim.ep16.run import destination, budget
from mk_sim.track4.problem import load


class Geometry(unittest.TestCase):
    def test_layout(self):
        p = planner()
        self.assertEqual(p.b8_layout(16)["end"],68291584)
        self.assertEqual(p.inbox_tiles(16,True),dict(routes=1,send=16,receive_fused=17,combine=16))
        self.assertEqual(p.ep16_layout["slot_bytes"],435200)
        self.assertEqual(p.ep16_layout["experts"],112)

    def test_nodes(self):
        for r in range(16):
            self.assertEqual(sum(remote(r,s) for s in range(16)),8)
        self.assertFalse(remote(8,15))
        self.assertTrue(remote(7,8))

    def test_refuse_partial_and_escape(self):
        with self.assertRaises(ValueError):
            read_ranks(OUT/"absent")
        with self.assertRaises(ValueError):
            destination(OUT/".."/"unrelated")

    def test_clean_budget(self):
        lo,hi = budget(35.4843,3084.3)
        self.assertAlmostEqual(hi,30)
        self.assertAlmostEqual(lo,29.7)

    def test_profile(self):
        data = measured()
        self.assertEqual(len(data["ranks"]),16)
        self.assertAlmostEqual(data["body_us"],29889.503,places=3)
        self.assertAlmostEqual(data["body_us"]+data["busy_us"]+data["idle_us"],data["period_us"])
        self.assertEqual(data["clean"]["count"],937)


class Physical(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ref = load()
        cls.origin = ref.bundle.origin
        cls.p,cls.q,cls.mapping,indices = bind(PROFILE/"w8-physical",ref)
        cls.model = Model(ref,cls.q,cls.mapping,indices)

    def test_rank_identity_and_transfer(self):
        ranks = self.q.evidence["ranks"]
        self.assertEqual(len({r["native_sha256"] for r in ranks}),16)
        self.assertEqual(len({r["quotient_sha256"] for r in ranks}),1)
        self.assertTrue(all(r["transfer"]=="PASS" for r in ranks))
        self.assertEqual(len(self.q.nodes),65284)
        self.assertEqual(len(self.q.ep_checks),887)

    def test_mapping(self):
        self.assertEqual(len(self.mapping),2452)
        self.assertEqual(self.mapping[85]["outputs"][0][0],[8,112])
        self.assertEqual(self.mapping[86]["inputs"][2][0],[8,112])
        self.assertEqual(self.mapping[90]["outputs"][0][0],[112,16])
        self.assertEqual(self.mapping[90]["outputs"][4][0],[512,3072])
        self.assertEqual(len(self.model.qb),19)

    def test_new_router_geometry(self):
        p = self.p
        aliases = {"matmulA5_f32_bf16":p.K2_SPLIT,"moe_gating_topk":p.K2_REDUCE}
        ops = [dict(x,op=aliases.get(x["op"],x["op"])) for x in self.q.ops]
        for shards in (16,32):
            counts = {i:shards for i,op in enumerate(ops) if op["op"]==p.K2_SPLIT}
            m,_ = metadata(p,ops,self.origin,counts)
            self.assertEqual(m[85]["outputs"][0][0],[shards,8,128])
            self.assertEqual(m[86]["inputs"][0][0],[shards,8,128])
            self.assertEqual(len(m[86]["outputs"]),2)
            self.assertEqual(len(p.bind_op_map(ops,m,True,True)),2452)
        counts[85] = 7
        with self.assertRaises(ValueError):
            metadata(p,ops,self.origin,counts)
        with self.assertRaises(ValueError):
            router(self.model.params,7,5.)

    def test_wrong_binding(self):
        cap = json.loads(next((PROFILE/"w8-physical").glob("*rank0-*/capture.json")).read_bytes())
        cap["bindings"][1]["epoch_address"] += 4
        q = self.q
        with self.assertRaises(ValueError):
            self.p.transport_contract(q.ops,q.by_op,q.nodes,q.lanes,cap,ranks=16)

    def test_bad_permutation(self):
        queues = [row.copy() for row in self.q.stock]
        queues[0][0] = queues[0][1]
        with self.assertRaises(ValueError):
            certify(self.p,self.q,queues)

    def test_counter_and_link(self):
        m = self.model
        s = m.compile(self.q.stock)
        m.extra = 30
        base = m.replay(s)
        self.assertLess(m.replay(s,net=0),base)
        self.assertLess(m.replay(s,cap=8),base)
        self.assertAlmostEqual(mean(m.coupled(s)),base,places=4)

    @unittest.skipUnless((OUT/"MANIFEST.json").exists(),"run optimize to audit exported plans")
    def test_exported_artifacts(self):
        manifest = json.loads((OUT/"MANIFEST.json").read_bytes())
        for name,sha in manifest["sha256"].items():
            self.assertEqual(digest((OUT/name).read_bytes()),sha)
        self.assertLess(abs(manifest["calibration"]["residual_us"]),.01)
        self.assertEqual(set(manifest["plans"]),{"full","conservative"})
        self.assertEqual(len(set(p["sha256"] for p in manifest["plans"].values())),2)
        for plan in manifest["plans"].values():
            raw = (OUT/plan["path"]).read_bytes()
            _,off,tiles = raw.decode("ascii").splitlines()
            a,b = list(map(int,off.split())),list(map(int,tiles.split()))
            rebuilt,audit = certify(self.p,self.q,[b[i:j] for i,j in zip(a,a[1:])])
            self.assertEqual(raw,rebuilt)
            self.assertEqual(plan["sha256"],audit["sha256"])
            self.assertEqual(audit["symmetric_ranks"],16)
            self.assertGreater(min(plan["stress_gain_us"].values()),0)


@unittest.skipUnless((OUT/"pass2_evidence.json").is_file(), "optional Pass 2 evidence")
class SiliconFeedback(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((OUT/"pass2_evidence.json").read_bytes())

    def test_window_isolation(self):
        for key in ("baseline","pass2"):
            p = self.data[key]["profile_us"]
            self.assertEqual(len(p["samples"]),432)
            self.assertFalse(any("MoeDistribute" in name for name in p["kernels"]))
            for r in p["moe"]:
                self.assertEqual(r["before_first"]+r["after_last"],sum(r["events"].values()))
            for x in p["samples"]:
                self.assertAlmostEqual(x["period"],x["main"]+x["busy"]+x["idle"])
            t = self.data[key]["aligned_ms"]
            self.assertAlmostEqual(sum(t[k]["avg"] for k in ("fwd","bridge","smp","gap")),t["itl"]["avg"])

    def test_counter_receipts(self):
        for key,n in (("baseline",32),("pass1",64),("pass2",64)):
            ranks = self.data[key]["physical"]
            self.assertEqual(len(ranks),16)
            for r in ranks:
                self.assertEqual(r["matched_after"],{str((n,1,n,64,n)):73})
                self.assertEqual(r["exact_plan"],key=="pass2")

    def test_feedback_identifiability(self):
        from mk_sim.ep16.feedback import scenarios
        self.assertEqual(self.data["pass1"]["profile_count"],0)
        a,b = (scenarios(self.data,t) for t in (13,22))
        for s in (a,b):
            self.assertAlmostEqual(s["baseline"]-s["r"]+s["penalty64"]-s["q64"],s["pass2"])
        self.assertGreater(a["penalty64"],0)
        self.assertLess(b["penalty64"],0)
        self.assertAlmostEqual(a["full32"],28.218343,places=5)


if __name__=="__main__":
    unittest.main()

