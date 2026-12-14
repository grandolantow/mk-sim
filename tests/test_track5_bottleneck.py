import json
import unittest
from dataclasses import replace

from mk_sim.a5_theory_v7 import sram_paths
from mk_sim.a5_theory_v7.sku_registry import REGISTRY
from mk_sim.track5 import backend,blocks,bottleneck as bn
from mk_sim.track5.catalog import Builder

HW = REGISTRY["DT32"]


class Analyzer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = backend.prepare(blocks.decode("B2",(2,0,1,0)))
        cls.e = backend.evaluate(cls.p)
        cls.a = bn.analyze_graph(cls.p,cls.e)

    def test_dt32_rates(self):
        for mode in ("BF16","MXFP8"):
            row = bn.theory_bound(HW,mode=mode,flops=2*8*8192*128,workers=16,tiles=32,
                                  weight=1081344,activation=131072)
            self.assertAlmostEqual(row["cube_us"],2*row["flops"]*1e6/HW.rate("CUBE_"+mode).amount_si)
            self.assertAlmostEqual(row["hbm_combined_us"],1212416*1e6/HW.rate("HBM").amount_si)
        with self.assertRaises(ValueError):
            bn.analyze_graph(self.p,self.e,"PR32")

    def test_wave_vs_hardware(self):
        row = bn.theory_bound(HW,flops=33*16384,workers=32,tiles=33)
        self.assertGreater(row["t_theory_abi_us"],row["t_theory_hw_us"])
        self.assertIsNone(bn.theory_bound(HW)["t_theory_hw_us"])

    def test_same_schedule(self):
        for i in range(len(self.p.costs)):
            self.assertAlmostEqual(bn.counterfactual(self.p,i,1).us,self.e.us,places=7)
        self.assertEqual(self.e.us,backend.evaluate(self.p.physical.candidate).us)

    def test_independent_roi(self):
        row = self.a["opportunities"][0]
        c = self.p.physical.candidate
        i = next(i for i,o in enumerate(c.macro.ops) if o.id==row["id"])
        factor = row["theory_target"]["factor"]
        tiles = tuple(replace(t,cost=bn.scale(t.cost,factor)) if t.op_id==i else t for t in c.tiles)
        fresh = backend.evaluate(replace(c,tiles=tiles))
        self.assertAlmostEqual(self.e.us-fresh.us,row["graph_roi_theory_us"],places=6)

    def test_silent_branch(self):
        b = Builder()
        b.task("Entry",[0],1)
        b.task("Long",[1],50,["Entry"])
        b.task("Silent",[2],20,["Entry"],read=14000,layout="NZ")
        b.task("Exit",[0],1,["Long","Silent"])
        p = backend.prepare(b.finish())
        e = backend.evaluate(p)
        row = bn.analyze_graph(p.physical,e)["operations"][2]
        self.assertGreater(row["t_actual_span_us"]-row["t_theory_hw_us"],19)
        self.assertEqual(row["critical_path_us"],0)
        self.assertLess(abs(row["graph_roi_50pct_us"]),.01)
        self.assertLess(abs(e.us-bn.counterfactual(p,2,.5).us),.01)

    def test_bound_conflict(self):
        b = Builder()
        b.task("0.C02",[32],.0001,role="AIV")
        p = backend.prepare(b.finish())
        r = bn.analyze_graph(p,backend.evaluate(p))["operations"][0]
        self.assertTrue(r["bound_violation"])
        self.assertGreater(r["eta"],1)

    def test_memory_limits(self):
        self.assertFalse(bn.storage(HW,999999)["valid"])
        with self.assertRaises(ValueError):
            sram_paths.validate(HW,[sram_paths.Buffer("UB",0,x,0,2,32) for x in ("a","b")])
        i = next(i for i,o in enumerate(self.p.physical.candidate.macro.ops) if o.id.endswith("K07"))
        self.assertEqual(bn.fusion(self.p,self.e,i,i+1,HW,10**6)["deployment_status"],"INFEASIBLE")

    def test_sibling_group(self):
        x,y = self.a["fusions"][:2]
        for row in (x,y):
            self.assertEqual(row["logical_bytes_eliminated"],0)
            self.assertEqual(row["hbm_bytes_eliminated"],0)
            self.assertEqual(row["kind"],"horizontal_group")
        self.assertIsNone(x["breakeven_compute_factor"])
        self.assertEqual(x["bracket"],"NON_MONOTONE")
        lo,hi = y["bracket"]
        self.assertLess(hi-lo,.01)
        self.assertTrue(.51<lo<.53)

    def test_c8_geometry(self):
        p = backend.prepare(blocks.decode("B3",(2,2,1,1,1)))
        brief = bn.analyze_graph(p,backend.evaluate(p))
        by_id = {r["id"]:r for r in brief["operations"]}
        self.assertEqual(by_id["0.C15.combine"]["tracked_read_bytes"],4210688)
        self.assertEqual(by_id["0.C04"]["flops"],2*8*16384*2048)
        self.assertEqual(by_id["0.C05"]["mode"],"BF16")
        self.assertIn("0.C12",by_id)
        self.assertEqual(len(brief["top_five"]),5)

    def test_determinism(self):
        self.assertEqual(self.a["schema_version"],"track5_bottleneck_brief_v1")
        self.assertEqual(len(self.a["operations"]),len(self.p.costs))
        self.assertEqual(json.dumps(self.a,sort_keys=True,allow_nan=False),
                         json.dumps(bn.analyze_graph(self.p,self.e),sort_keys=True,allow_nan=False))
