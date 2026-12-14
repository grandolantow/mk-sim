import sys
import unittest
from fractions import Fraction as F
from itertools import product
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mk_sim.a5_theory_v8 import certificate, contracts
from mk_sim.a5_theory_v8.prefetch_lp import solve, verify, head_tail, pipeline


class Exact(unittest.TestCase):
    def test_tiny_optima(self):
        # Exhaust integer schedules, including unnecessary overfetch and idle service.
        for w in product(range(3),repeat=3):
            for t in product(range(2),repeat=3):
                old = max(F(sum(w),2),sum(t))
                previous = None
                for cap in range(3):
                    exact = min(sum(max(t[i],F(w[i]+s[i+1]-s[i],2)) for i in range(3))
                                for a,b in product(range(cap+1),repeat=2)
                                for s in [(0,a,b,0)] if all(w[i]+s[i+1]>=s[i] for i in range(3)))
                    result = solve(w,t,2,cap)
                    self.assertLessEqual(old,result["lower_ms"])
                    self.assertEqual(result["lower_ms"],exact)
                    if previous is not None:
                        self.assertLessEqual(exact,previous)
                    previous = exact

    def test_fractional_caps(self):
        result = solve([0,4,1],[2,0,0],F(5,2),[F(1,3),2,0])
        self.assertEqual(result["lower_ms"],2+F(14,3)*F(2,5))
        self.assertEqual(result["dual"][0][-1],F(2,5))

    def test_dual_tamper(self):
        for row in [(-1,0,0,0),(1,0,0,0),(0,2,1,0),(0,0,1,0),(0,0,0,1)]:
            result = solve([0,5],[2,0],1,1)
            result["dual"][0] = row
            with self.assertRaises(ValueError):
                verify([0,5],[2,0],1,1,result)

    def test_invalid(self):
        for args in [([],[],1,1),([1],[2],0,1),([1],[1],2,-1),([1],[],2,0)]:
            with self.assertRaises(ValueError):
                solve(*args)
        with self.assertRaises(TypeError):
            solve([1],[.5],2,1)

    def test_head_tail(self):
        self.assertEqual(head_tail({"cube":[(2,3,4),(3,2,4)],"bus":[(0,8,0)]}),11)

    def test_chunk_recurrence(self):
        starts,ends = pipeline([10,5,4,2,3,1],[
            (0,1,"CHUNK_READY",3),(1,2,"BUFFER_RELEASE",5),
            (0,3,"ISSUE_ORDER",1),(1,4,"REMOTE_VISIBLE",2),
            (3,4,"COMPLETE_BEFORE_START",0),(2,5,"COUNTER_THRESHOLD",1),
            (4,5,"COUNTER_THRESHOLD",1)])
        self.assertEqual(starts,[0,3,8,1,10,12])
        self.assertLess(ends[1],ends[0])
        with self.assertRaises(ValueError):
            pipeline([1,2],[(0,1,"COUNTER_THRESHOLD",2)])

    def test_ub(self):
        self.assertEqual([m.headroom() for m in contracts.UBExecutionMode],[57856,49664,16896])


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cert = certificate.build()
        cls.proof = cls.cert["proof"]

    def test_causal(self):
        g = self.proof["graph"]
        self.assertEqual((g["nodes"],g["local_chains"],g["cross_layer_chains"],len(g["mhc_hin"]),
                          g["longest_ops"],g["identical_ranks"]),(64743,75,74,156,1349,8))

    def test_ledgers(self):
        self.assertFalse(set("MEU").intersection(self.proof["grade"]))
        self.assertFalse(self.proof["disable_proven"])
        self.assertEqual(len(self.cert["diagnostic"]),5)
        sets = [set(self.cert["contracts"][k]) for k in contracts.TIERS]
        for a,b in zip(sets,sets[1:]):
            self.assertTrue(a<=b)

    def test_all_ranks_both_modes(self):
        self.assertEqual([w["step"] for w in self.proof["windows"]],[8,12,16,20,24])
        for w in self.proof["windows"]:
            self.assertEqual(w["lp_ms"]-w["v71_ms"],F(3872,625000))
            self.assertLessEqual(w["v71_ms"],w["v8_ms"])
            self.assertLessEqual(w["v8_ms"],w["disable_ms"])
            self.assertLessEqual(w["v71_full_cold_ms"],w["v8_full_cold_ms"])
            for key in ("tx_B","rows","active"):
                s = w["routing"][key]
                self.assertLessEqual(s["global_max"],s["layer_max_sum"])
            for r in w["ranks"]:
                for name,cap in [("oracle",certificate.CARRY),("disable_if_proven",0)]:
                    self.assertEqual(verify(r["W_B"],r["T_ms"],certificate.HBM,cap,r[name]),
                                     r[name]["lower_ms"])


class Wave81(unittest.TestCase):
    def test_capacity_drop(self):
        r = solve([0,0,1],[1,0,0],1,[1,0,0])
        self.assertEqual(r["lower_ms"],2)
        self.assertEqual(r["primal"][1],(0,0,0))

    def test_random_caps(self):
        from random import Random
        rng = Random(81213)
        for _ in range(300):
            n = rng.randrange(1,7)
            w,t,c = [[rng.randrange(5) for _ in range(n)] for _ in range(3)]
            rate = rng.randrange(1,5)
            d = {0:F(0)}
            for demand,floor,cap in zip(w,t,c):
                d = {s:min(total+max(floor,F(demand+s-prev,rate)) for prev,total in d.items())
                     for s in range(cap+1)}
            result = solve(w,t,rate,c)
            self.assertEqual(verify(w,t,rate,c,result),min(d.values()))
            self.assertTrue(all(x>=0 for row in result["dual"] for x in row))

    def test_proof_obligations(self):
        for bits in product([True,False],repeat=4):
            self.assertFalse(contracts.K17Proof(*bits).disable_proven)
        with self.assertRaises(ValueError):
            contracts.ProofContract(1,"M","timed","0"*64,(),())
        self.assertEqual([x.grade for x in contracts.UBExecutionMode],["I","D","A/E"])

    def test_receipts(self):
        import run_a5_theory_v8 as runner
        from mk_sim.a5_theory_v8.measured_envelope import load_envelope
        d = load_envelope(runner.calibrate)
        self.assertEqual(len(d["source_sha256"]),4)
        self.assertTrue(d["k17"]["binary_order_verified"])
        self.assertFalse(d["k17"]["disable_proven"])
        self.assertFalse(d["ub"]["confirmed_216"])
        self.assertEqual(len(d["counter"]["lookup"]),64)
        self.assertAlmostEqual(d["bus"]["chi_RW"],2.301,places=3)

    def test_hash_isolation(self):
        from copy import deepcopy
        from unittest.mock import patch
        import json
        expected = certificate.formal_v81(certificate.build())
        raw = json.loads(certificate.SOURCE.read_bytes())
        for w in raw["p9b"]["p9b_instance"]["trial1_unprofiled"]["windows"]:
            w.pop("observed_max_rank_ms")
            w.pop("observed_graph_device_ms_by_rank")
            for k in ("cold_weights","full_cold_read"):
                w[k].pop("comparison")
        raw["p9b"].pop("observation",None)
        raw["measured_envelope"] = {"M":-1,"E":"mutated"}
        fake = deepcopy(raw)
        class Altered:
            @staticmethod
            def read_bytes():
                return json.dumps(fake).encode()
        with patch.object(certificate,"SOURCE",Altered):
            actual = certificate.build(observations=False)
        actual.pop("diagnostic")
        actual.pop("source_sha256")
        self.assertEqual(expected["hashes"],certificate.formal_v81(actual)["hashes"])
        for w in expected["rung1"]["windows"]:
            self.assertEqual(w["k17_increment_us"],F(6144,3125))
            for r in w["ranks"]:
                caps = [certificate.CARRY]*len(r["W_B"])
                caps[-3] = 0
                verify(r["W_B"],r["T_ms"],certificate.HBM,caps,r["k17_scoped_zero"])


from mk_sim.a5_theory_v8 import measured_envelope as measured, causal_epochs as causal
from mk_sim.a5_theory_v8.prefetch_lp import pipeline_response


class Wave82(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import run_a5_theory_v8 as runner
        cls.cert = certificate.build()
        cls.env = measured.load_envelope_v82(runner.calibrate)
        cls.t5 = cls.env["t5"]

    def test_t5_receipt_integrity(self):
        from unittest.mock import patch
        self.assertEqual(len(measured.t5_receipts()),4)
        original = Path.read_bytes
        for name in measured.T5_PINS:
            with patch.object(Path,"read_bytes",lambda p: b"altered" if p.name==name else original(p)):
                with self.assertRaises(ValueError):
                    measured.t5_receipts()
        with patch.object(Path,"read_text",return_value="altered"):
            with self.assertRaises(ValueError):
                measured.t5_receipts()

    def test_k17_transition_asymmetry(self):
        c = self.t5["cache"]
        self.assertEqual(len(c["table"]),6)
        self.assertEqual(c["warm_bypass_penalty_us"],F("9.3505"))
        self.assertEqual(c["disable_first_benefit_us"],F("-.118"))
        self.assertEqual(c["default_benefit_us"],F("3.942"))
        self.assertFalse(c["linear_scaling_validated"])

    def test_k17_incomplete_witness(self):
        from dataclasses import replace
        h = "1"*64
        x = contracts.K17SiteWitness(h,"rhs",4,"X2",(0,),4,True,True,4<<60)
        y = replace(x,pc=8,config_register="X6")
        proof = contracts.K17Proof(True,True,True,True,h,(4,8),(x,y),True,True,True)
        self.assertTrue(proof.disable_proven)
        for sites in ((),(x,),(x,x),(x,replace(y,object_sha256="2"*64)),
                      (x,replace(y,cfg=None)),(x,replace(y,cfg=0)),(x,replace(y,wait_dominates=False))):
            self.assertFalse(replace(proof,sites=sites).disable_proven)
        for field in ("binary_identity_bound","caller_notification_fenced","effective_bypass_proven",
                      "tx_completion_fenced","complete_rhs_coverage","no_other_carry_proven"):
            self.assertFalse(replace(proof,**{field:False}).disable_proven)
        for grade in ("M","E","U"):
            with self.assertRaises(ValueError):
                contracts.ProofContract(1,grade,"claim",h,(),())
        with self.assertRaises(ValueError):
            contracts.ProofContract(1,"S","claim",h,(self.t5["shmem"]["primary"][0],),())

    def test_k17_scoped_cut(self):
        for w in self.cert["proof"]["windows"]:
            profile = causal.straggler_profile(w["routing"])
            self.assertIn(profile["active_delta"],range(1,4))
            self.assertTrue(F("25.2")<=round(profile["rows_delta_pct"],1)<=F("28.7"))
            self.assertTrue(28<=round(F(profile["tx_delta_B"],1000000))<=32)
            for r in w["ranks"]:
                caps = [certificate.CARRY]*len(r["W_B"])
                caps[-3] = 0
                self.assertEqual(verify(r["W_B"],r["T_ms"],certificate.HBM,caps,r["k17"]),
                                 r["oracle"]["lower_ms"]+F(6144,3125000))

    def test_shmem_geometry(self):
        s = self.t5["shmem"]
        self.assertEqual(len(s["primary"]),168)
        self.assertEqual(s["floors_us"],[F("4.1795"),F("5.113")])
        self.assertEqual([round(float(x),4) for x in s["peak_GBs"]],[212.8726,157.8132])
        b = measured.t5_receipts()[2]
        b["sweep"][0]["samples_us"].pop()
        with self.assertRaises(ValueError):
            measured.shmem_envelope(b)

    def test_shmem_contention(self):
        s = self.t5["shmem"]
        self.assertEqual(s["hbm_ratio"],F(187072,187337))
        self.assertEqual(len(s["direct"]),168)
        self.assertEqual(s["ceiling"],"inconclusive")
        self.assertGreater(s["min_overlap"],F(".999989"))
        self.assertEqual([round(float(x),4) for x in s["block_ratios"]],
                         [1.0169,1.0112,1.0167,.9985,1.0002,.979])

    def test_peer_selectivity(self):
        events = causal.peer_events([(0,1,0),(2,1,1)],3)
        self.assertEqual((events[1].src,events[1].dst,events[1].phase),(1,0,"ack"))
        self.assertEqual(causal.delay_response(1,None,9),0)
        self.assertEqual(causal.delay_response(None,2,9),9)
        edges = [(0,2,"REMOTE_VISIBLE",2),(1,3,"BUFFER_RELEASE",1)]
        self.assertEqual(pipeline_response([1]*4,edges,{}, {0:9})["delta"],[9,0,9,0])

    def test_delay_slack(self):
        slack = self.t5["delay"]["4"]["slack_us"]
        self.assertEqual(slack,F("16.958"))
        values = [causal.delay_response(slack,0,d) for d in range(41)]
        self.assertEqual(values[20],F("3.042"))
        self.assertTrue(all(0<=y-x<=1 for x,y in zip(values,values[1:])))
        edges = [(i,2,"COUNTER_THRESHOLD",1) for i in (0,1)]
        self.assertEqual(pipeline_response([1,4,1],edges,{1:1},{0:10})["delta"],[10,0,4])
        self.assertEqual(pipeline_response([1,4,1],edges,{}, {0:10,1:10,2:10})["delta"],[10]*3)

    def test_t5c_raw_reduction(self):
        m,n = self.t5["delay"].values()
        self.assertEqual(m["response"].counts,(48,12,12,12,12))
        values = [m["slopes"][k] for k in ("from0","non0","comm")]+[n["slopes"]["joined"],n["hidden_fraction"]]
        self.assertEqual([round(float(x),5) for x in values],[.99260,.00069,.96794,.59533,.40467])

    def test_v82_proof_isolation(self):
        from unittest.mock import patch
        from mk_sim.a5_theory_v8.residual_waterfall import waterfall,waterfall_v82
        expected = certificate.formal_v81(self.cert)
        paired = waterfall(self.cert,self.env)
        self.assertEqual(waterfall_v82(self.cert,self.env)["windows"],paired["windows"])
        with patch.object(measured,"t5_receipts",side_effect=AssertionError):
            for altered in ({},dict(t5={k:-999 for k in self.t5})):
                cert = dict(self.cert,**altered)
                proof = certificate.formal_v82(cert)
                self.assertEqual(proof["hashes"],certificate.EXPECTED_HASHES)
                for key in ("rung0","rung1"):
                    self.assertEqual(proof[key],expected[key])
                self.assertEqual(waterfall(cert,dict(source_sha256=self.env["source_sha256"],**altered)),paired)

    def test_deployment_witness(self):
        from dataclasses import replace
        from unittest.mock import patch
        p = measured.deployment_proof()
        self.assertEqual(p.rhs_pcs,(0x95c,0xbb4))
        self.assertTrue(p.binary_order_verified and p.complete_rhs_coverage)
        self.assertEqual(p.wait_join_pc,0x864)
        self.assertEqual(p.rank_coverage,tuple((i,32,23) for i in range(8)))
        self.assertEqual((len(p.tx_fence_pcs),p.static_elf_offset,len(p.caller_paths)),(2,0x3b278,6))
        a,b = p.sites
        self.assertEqual((a.cfg,a.config_register,b.config_register),(0x4400005800000100,"X2","X6"))
        self.assertEqual((a.policy_bits,b.policy_bits,b.carry_case_policy_bits),(4,4,5))
        self.assertIn("bit 60",b.condition)
        self.assertFalse(p.binary_identity_bound or p.effective_bypass_proven or p.no_other_carry_proven)
        self.assertFalse(replace(p,binary_identity_bound=True,effective_bypass_proven=True,
                                 no_other_carry_proven=True).disable_proven)
        with patch.object(Path,"read_bytes",return_value=b"changed"):
            with self.assertRaises(ValueError):
                measured.deployment_proof()
            self.assertEqual(certificate.formal_v82(self.cert)["hashes"],certificate.EXPECTED_HASHES)


class Wave83(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import run_a5_theory_v8 as runner
        cls.cert = certificate.build()
        cls.env = measured.load_envelope_v83(runner.calibrate)
        cls.t = cls.env["t7"]
        cls.raw = measured.t7_receipts()

    def test_t7_receipt_integrity(self):
        from unittest.mock import patch
        from hashlib import sha256
        lines = (measured.T7_ROOT/"SHA256SUMS.txt").read_text().splitlines()
        self.assertEqual(len(lines),9)
        for bad in (lines[:-1],lines+["0  extra"],lines+lines[:1]):
            with patch.object(Path,"read_text",return_value="\n".join(bad)),self.assertRaises(ValueError):
                measured.t7_receipts()
        original = Path.read_bytes
        for name in measured.T7_PINS:
            def corrupt(path):
                return b"{}" if path.name==name else original(path)
            with patch.object(Path,"read_bytes",corrupt):
                with self.assertRaisesRegex(ValueError,"receipt mismatch"):
                    measured.t7_receipts()
                if name in ("grid.json","mix.json","long.json"):
                    with patch.dict(measured.T7_PINS,{name:sha256(b"{}").hexdigest()}):
                        manifest = "\n".join(f"{v}  {k}" for k,v in measured.T7_PINS.items())
                        with patch.object(Path,"read_text",return_value=manifest):
                            with self.assertRaisesRegex(ValueError,"inconsistent"):
                                measured.t7_receipts()

    def test_t7_cache_curve(self):
        from statistics import median
        c = self.t["cache"]
        self.assertEqual(len(c["points"]),49)
        for p in c["points"]:
            self.assertEqual(len(p.samples_us),12)
            self.assertEqual(median(p.samples_us),measured.cache_lookup(c,p.bytes,p.previous,p.current))
        self.assertEqual([d["published_us"] for d in c["deltas"]],
                         list(map(F,(".232","1.322","4.471","9.586","9.157","9.200","13.447"))))

    def test_t7_k17_shard(self):
        c = self.t["cache"]
        self.assertEqual((c["k17_delta_us"],c["k17_published_us"]),(F("13.4465"),F("13.447")))
        self.assertNotEqual(c["k17_delta_us"],F("9.586")*237895680/(64<<20))
        for n in (1,80<<20,237895681):
            self.assertIsNone(measured.cache_lookup(c,n,"default","disable"))
        self.assertFalse(c["linear_scaling_validated"] or self.env["k17_deployment"]["disable_proven"])

    def test_t7_dirty_inversion(self):
        self.assertEqual([r["dirty_us"] for r in self.t["cache"]["deltas"][-4:]],
                         list(map(F,("-13.8745","17.770","19.6225","12.526"))))

    def test_t7_ub_runtime(self):
        u = self.t["ub"]
        self.assertEqual([u[k] for k in ("passed","mismatched_B","lower_bound_B","upper_bound_B","confirmed_216")],
                         [20,0,262144,None,False])
        self.assertEqual([x.value for x in contracts.UBExecutionMode],[256,248,216])
        self.assertEqual(len(contracts.UBExecutionMode.__members__),6)

    def test_t7_counter_extension(self):
        rows = self.t["counter"]["rows"]
        self.assertEqual([r["best"] for r in rows],[4,4,8,8,8,12])
        for row in rows:
            self.assertEqual(list(map(len,row["blocks"].values())),[6]*5)
        self.assertEqual(rows[-1]["times"]["12"],F("7.11676"))
        self.assertEqual(len(self.env["counter"]["lookup"]),64)

    def test_t7_hccs_grid(self):
        h = self.t["hccs"]
        self.assertEqual((len(h["points"]),h["checks"],h["ceiling"]),(64,2394,"unknown"))
        self.assertTrue(all(len(p["samples_us"])==12 for p in h["points"]))
        self.assertEqual([(p["A"],round(float(p["GBs"]),2)) for p in h["best"]],[(21,243.18),(21,209.36)])

    def test_t7_coupling_reduction(self):
        from statistics import median
        points = self.t["hccs"]["coupling"]
        self.assertEqual(len(points),8)
        for p in points:
            rows = self.raw["mix.json" if p.passes==1 else "long.json"]["rows"]
            def pairs(load):
                r, = [r for r in rows if (r["mode"],r["load"])==(p.mode,load)]
                s = [max(v["rank_us"]) for v in r["samples"]]
                return [a+b for a,b in zip(s[::2],s[1::2])]
            ratios = tuple(x/y for x,y in zip(pairs(1 if p.load=="read" else 2),pairs(0)))
            self.assertEqual((len(ratios),ratios,median(ratios)),(6,p.block_ratios,p.slowdown))

    def test_t7_regime_isolation(self):
        h = self.t["hccs"]
        self.assertAlmostEqual(float(h["t5_read"]["slowdown"]),.998585,places=6)
        def joint(a,passes,loaded=False):
            key = ("npu-118",0,7,a,16<<20,32,43,"read",passes)
            return measured.joint_time_us(h["coupling"],key,1,0,0,already_loaded=loaded)
        self.assertIsNone(joint(14,1))
        self.assertLess(joint(21,1),joint(21,4))
        with self.assertRaises(ValueError):
            joint(21,4,True)

    def test_v83_waterfall_isolation(self):
        from mk_sim.a5_theory_v8.residual_waterfall import waterfall_v82,waterfall_v83
        new = waterfall_v83(self.cert,self.env)
        self.assertEqual(new["windows"],waterfall_v82(self.cert,self.env)["windows"])
        self.assertFalse(new["t7_diagnostics"]["additive"])

    def test_v83_proof_isolation(self):
        import json
        from hashlib import sha256
        from unittest.mock import patch
        def canonical(value):
            return json.dumps(value,sort_keys=True,default=str,separators=(",",":")).encode()
        archives = [json.loads((certificate.OUT82.parent/d/"proof.json").read_bytes())
                    for d in ("t0_v81","t0_v82")]
        original = Path.read_bytes
        for missing in (True,False):
            def read(path):
                if path.parent==measured.T7_ROOT:
                    if missing:
                        raise FileNotFoundError(path)
                    return b"corrupt"
                return original(path)
            with patch.object(Path,"read_bytes",read):
                with self.assertRaises((FileNotFoundError,ValueError)):
                    measured.t7_receipts()
                proof = certificate.formal_v83(dict(certificate.build(),t7={"fake":-999}))
                self.assertEqual(proof["version"],"8.3")
                for k,digest in certificate.EXPECTED_HASHES.items():
                    raw = canonical(proof[k])
                    self.assertEqual(sha256(raw).hexdigest(),digest)
                    for archive in archives:
                        self.assertEqual(raw,canonical(archive[k]))
