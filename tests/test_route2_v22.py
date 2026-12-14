"""Local T7 acceptance. A compiled native library is required for native sign-off."""
from array import array
from hashlib import sha256
from pathlib import Path
from statistics import median
import unittest

from mk_sim.a5_theory_v8 import measured_envelope as evidence
from mk_sim.route2 import bus_physics as bus, comm, counters, native_l1_bridge as abi
from mk_sim.route2.capabilities import validate_storage_plan
from mk_sim.route2.run_route2 import report_v22


class CalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = report_v22()
        cls.raw = evidence.t7_receipts()

    def test_pins_and_frozen(self):
        from mk_sim.harness_staging.contracts import ROOT
        self.assertEqual(len(self.raw),9)
        self.assertEqual(self.report["t2_pins"]["t2a_countercap.json"],
                         "2beaf8e3e9705b528aadf9f658771d81f475d84ce60353af2a5f1c45e96f2688")
        self.assertEqual(self.report["t5_pins"]["t5b_shmem_rtt.json"],
                         "c6785fc251977a422d095d647b7258cabe89593c5e715c60d68d4e3f03d59503")
        lines = (ROOT/"frozen_simulator.sha256").read_text().splitlines()
        self.assertEqual(len(set(lines)),90)
        for line in lines:
            digest,path = line.split("  ")
            self.assertEqual(sha256((ROOT.parents[2]/path).read_bytes()).hexdigest(),digest,path)

    def test_t8_isolation(self):
        self.assertEqual(self.report["prior_sha256"],"62b040b57d74de04b554a41d12525be440b5e3942cb0d66a973d2d336d9eb4eb")
        data = Path(comm.__file__).with_name("qwen_calibrator.py").read_bytes()
        self.assertEqual(sha256(data).hexdigest(),"7c1c1e12f6232a690b54add9646d5cffa9dfbfdbef5e570f522c3b271b84af43")

    def test_combined_fit(self):
        c = self.report["counter"]
        m = c["model"]
        self.assertEqual((m.G0,m.w0),(16,5))
        for x,y in zip((m.tau_iss,m.beta_w,*m.baseline_ns),(24.374305484,50.779803092,1078.621921349,56.144510093,46.471673947)):
            self.assertAlmostEqual(x,y,places=7)
        self.assertEqual(m.predict(16,16,8),m.predict(16,16,12))
        self.assertAlmostEqual(m.stage_us(32,64,12),counters.CounterPhysicsV22().stage_us(32,64,12))
        score = c["combined"]
        self.assertEqual((score["cells"],score["groups"],c["t7"]["hits"]),(100,22,6))
        self.assertGreaterEqual(score["hits"],20)
        self.assertLessEqual(score["mape_pct"],10.35)
        self.assertLessEqual(score["mae_us"],.516)
        self.assertEqual(c["pw_bank"]["hits"],6)
        self.assertAlmostEqual(c["pw_bank"]["delta_vs_0_mae_us"],.40,delta=.05)

    def test_geometry_holdout(self):
        score = self.report["counter"]["loo"]
        self.assertEqual((score["cells"],score["groups"]),(100,22))
        self.assertGreaterEqual(score["hits"],18)
        self.assertLessEqual(score["mape_pct"],11.6)

    def test_pass13(self):
        policies = self.report["counter"]["policies"]
        self.assertEqual(policies["Policy A"]["exact_nodes"],65959)
        for name,expected in zip(("Policy A","Policy A+","Policy E"),
                                 ((21107,205330,9299,16),(21283,214626,3,16),(21082,206466,8163,12))):
            self.assertEqual(tuple(policies[name][k] for k in
                                   ("physical_counters","notify_edges","remaining_edges","max_w")),expected)
        self.assertAlmostEqual(policies["Policy E"]["delta_us"],-115.114,delta=.002)
        self.assertEqual(self.report["counter"]["guaranteed_savings_us"],0)

    def test_l2(self):
        states = dict(cold="cold",default="warm_default",dirty="dirty_write",disable="previous_disable")
        count = 0
        for row in self.raw["t7a_bypass_curve.json"]["rows"]:
            n = row["bytes"]
            for arm,samples in row["samples_us"].items():
                p,q = arm.split("_")
                self.assertAlmostEqual(bus.transition_time_us(n,states[p],q),float(median(samples)),delta=.001)
                count += 1
            self.assertEqual(bus.transition_time_us(n,"dirty_write","default")>
                             bus.transition_time_us(n,"dirty_write","disable"),n>64<<20)
        self.assertEqual(count,49)
        self.assertEqual(max(bus.transition_table()),237895680)
        self.assertAlmostEqual(self.report["l2"]["crossover_MiB"],78.0304,places=4)
        cross = self.report["l2"]["crossover_MiB"]*2**20
        self.assertAlmostEqual(bus.transition_time_us(cross,"dirty_write","default"),
                               bus.transition_time_us(cross,"dirty_write","disable"))
        for n in (0,237895681):
            self.assertIsNone(bus.transition_time_us(n,"cold","default"))

    def test_dirty_state(self):
        for n in (64<<20,237895680):
            key = ("region",0,n,1)
            for bypass in (True,False):
                cache = bus.DirtyL2(v22=True)
                cache.access(key,n,write=True)
                before = cache.regions.copy()
                cache.access(key,n,bypass=bypass)
                self.assertEqual(cache.last_transition_us,bus.transition_time_us(n,"dirty_write","disable" if bypass else "default"))
                self.assertEqual(cache.penalty_us+cache.drain_stall_us(),0)
                if bypass or n>bus.L2:
                    self.assertEqual(cache.regions,before)
            self.assertFalse(bus.is_disable_eligible("read",resident_or_dirty=True))
            args = dict(opt_in=True,completed=True,ordered=True,correctness_verified=True)
            for k in args:
                self.assertIsNone(bus.experimental_dirty_transition(key,key,**dict(args,**{k:False})))
            self.assertIsNone(bus.experimental_dirty_transition(key,(*key[:3],2),**args))
            self.assertEqual(bus.experimental_dirty_transition(key,key,**args),bus.transition_time_us(n,"dirty_write","disable"))

    def test_frontier(self):
        m = comm.CalibrationV22()
        rows = self.raw["grid.json"]["rows"]
        self.assertEqual(len(rows),64)
        for r in rows:
            args = r["B"],7,r["A"],r["mode"]
            self.assertAlmostEqual(m.shmem_rtt_us(*args),float(r["us"]),places=8)
            self.assertAlmostEqual(m.phases(*args)["quiet_us"],float(median(v["quiet_us"] for v in r["samples"])))
        h = self.report["hccs"]
        self.assertEqual(h["optima"],[[21]*4,[42,35,35,21]])
        self.assertLessEqual(h["interior_mape_pct"],3)
        self.assertEqual(m.endpoint(4<<20,7,16,1)["source"],"v2.1 extrapolated")

    def test_t5_regression(self):
        h = self.report["hccs"]
        self.assertEqual(h["t5"]["points"],168)
        self.assertLessEqual(h["t5"]["mape_pct"],3.5)
        self.assertLessEqual(h["t5"]["mae_us"],1.5)
        a,b = h["delay"]["3"],h["delay"]["4"]
        self.assertGreaterEqual(a["from0"]["slope"],.97)
        self.assertLessEqual(abs(a["non0"]["slope"]),.02)
        self.assertAlmostEqual(a["comm"]["slope"],.9738625)
        self.assertTrue(15<=b["knee_us"]<=19)
        self.assertLessEqual(b["joined"]["mae_us"],.5)
        self.assertAlmostEqual(b["joined"]["slope"],.592265)

    def test_hbm(self):
        anchors = self.report["hbm"]
        self.assertEqual(len(anchors),9)
        for i,p in enumerate(anchors):
            self.assertAlmostEqual(p["predicted"],p["measured"],delta=.001 if i<8 else .002)
            self.assertEqual(comm.hbm_slowdown(p["mode"],p["load"],p["TBs"],0),1.)
        self.assertAlmostEqual(anchors[-1]["measured"],.998585,places=6)

    def test_ub(self):
        self.assertEqual(self.report["ub"]["passed"],20)
        for mode,n in (("reserved",216<<10),("platform",248<<10),("direct_localtensor_verified",262144)):
            self.assertTrue(validate_storage_plan(n,ub_mode=mode)["valid"])
            self.assertFalse(validate_storage_plan(n+1,ub_mode=mode)["valid"])
        self.assertFalse(validate_storage_plan(262144)["valid"])
        with self.assertRaises(ValueError):
            validate_storage_plan(262144,ub_mode="direct_localtensor_verified",dcache_kib=32)

    def test_service_only_coupling(self):
        rows = [comm.Exchange(0,d,1,g,5,1,2,3,10,25) for d,g in ((1,0),(1,1),(8,0))]
        traffic = abi.TrafficScenario(1,"duplex",3.2,1)
        times = comm.replay(rows,{(0,5,0):4},Path("missing"),traffic=traffic)
        for row in rows:
            factor = 1 if row.dst==8 else 1.7725888518026784
            self.assertAlmostEqual(times[row.key("ready")],14+3*factor)
            self.assertAlmostEqual(times[row.key("ack")],25+3*factor)

    @unittest.skipUnless(abi.LIBRARY.is_file(),"compiled Route 2 library unavailable")
    def test_compiled_parity(self):
        rows = [comm.Exchange(0,1,1,g,5,1,2,3,10,25) for g in (0,1)]
        for p in self.report["hbm"]:
            traffic = abi.TrafficScenario(p["mode"],p["load"],p["TBs"],p["overlap"])
            args = rows,{(0,5,0):4}
            native = abi.mailbox_times(*args,abi.LIBRARY,traffic=traffic,branch=28)
            python = abi.mailbox_times(*args,Path("missing"),traffic=traffic,branch=28)
            for x,y in zip(native,python,strict=True):
                self.assertAlmostEqual(x,y,delta=1e-6)
        # Two dependent tiles. A completed write precedes an oversized bypass.
        size = 237895680
        tiles = [1,1,0,0,size,1,0,0,0,0,0,1,0,0,0,0,0,-1,-1,0,
                 1,2,0,0,0,1,0,0,0,0,1,2,0,0,0,0,0,-1,-1,0]
        packed = abi.Packed(1,2,array("d",[0,0,0,0,0,165000,3880000,3650000,bus.L2,0]),
                            array("d",tiles),array("i",[0,1,1]),array("i",[1,12,0]),
                            array("d",[1,size,2,1,size,3]),array("d"),array("d"))
        times,traffic = packed.run_v22([0,1])
        expected = size/211000 + counters.CounterPhysicsV22().beta_w*7/1000 + 73.568
        self.assertAlmostEqual(times[0],expected,delta=1e-6)
        self.assertEqual(traffic[0],(0,211000,0,1))

    def test_native_knot_sources(self):
        import re
        source = abi.LIBRARY.with_name("route2_l1.cpp").read_text(encoding="utf8")
        def table(shape):
            block = source.split("double knots"+shape+"={",1)[1].split("};",1)[0]
            return [tuple(map(float,row.split(","))) for row in re.findall(r"\{([^{}]+)\}",block)]
        arms = [(p,q) for p in ("cold","warm_default","dirty_write","previous_disable")
                for q in ("default","disable") if (p,q)!=("previous_disable","disable")]
        self.assertEqual(table("[7][8]"),[(n,*(v[k] for k in arms)) for n,v in bus.transition_table().items()])
        self.assertEqual(table("[4][6]"),[tuple(x for point in comm.coupling_knots()[m,l] for x in point)
                                          for m in (0,1) for l in ("read","duplex")])

    def test_versioned_lowering(self):
        from mk_sim.route2 import unified_ir as ir
        hw = ir.HardwareCapabilityManifest()
        contract = ir.NumericalContract("float32",("BF16 projection",),("attention add",))
        d = ir.Dimensions(3584,18944,28,4,128,152064,1,704,weight_bytes=2)
        choice = ir.Choice(split_s=16,split_k=2,cap=8)
        before = ir.Catalog(hw,contract).qwen_wave2(d,choice)
        after = ir.Catalog(hw,contract,physics=counters.CounterPhysicsV22()).qwen_wave2(d,choice)
        self.assertTrue(after.params.provenance["counter_ledger_in_costs"])
        self.assertNotIn("route2_v22",before.params.provenance)
        self.assertNotEqual(before.costs,after.costs)
