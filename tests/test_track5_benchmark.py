import unittest
from mk_sim.track5 import benchmark as bm, risk, optimizers, blocks, micro
from mk_sim.track5.backend import evaluate,prepare


class Benchmark(unittest.TestCase):
    def test_e3(self):
        c = bm.certificate("E3")
        self.assertEqual(c["best"],("AB",))
        self.assertAlmostEqual(c["best_us"],28.427975,places=5)
        self.assertEqual(min(c["ranking"],key=lambda k:c["ranking"][k]["L0"]),"Parallel")
        self.assertEqual(c["remaining_nodes"],0)

    def test_exact(self):
        for n in ("E1","E2","E4"):
            c = bm.certificate(n)
            self.assertAlmostEqual(c["best_us"],c["exhaustive_us"],places=6)
            self.assertEqual(c["domain_size"],c["pruned_infeasible"]+c["enumerated_leaves"])

    def test_historical(self):
        h = risk.historical()
        self.assertEqual(h["selected"],"Small")
        self.assertEqual(h["audit"][-1][-1]["cvar90_us"],57.16)
        self.assertFalse(h["audit"][-1][-1]["promote"])

    def test_cvar_fraction(self):
        self.assertAlmostEqual(risk.cvar([0]*13+[1,4]),3)
        self.assertFalse(risk.incremental_gate(100,95,[-10]*19+[12],[-1])["promote"])
        self.assertFalse(risk.incremental_gate(100,95,[-5]*10,[1])["promote"])
        self.assertTrue(risk.incremental_gate(100,95,[-5]*10,[-1])["promote"])

    def test_physical_reversal(self):
        _,meta,runs = bm.shoot(("B5",5,[11],bm.ALGORITHMS,None))
        small,best = meta["physical"]
        self.assertLess(best[0],small[0])
        self.assertGreater(best[1],small[1])
        self.assertTrue(all(r["selected"]==(0,) and r["true_regret_pct"]==0 for r in runs))

    def test_paired_service(self):
        o = blocks.configs("c8_q_b")[2]
        delta = blocks.stress_delta("B5",4.5)
        b = blocks.Builder()
        blocks.projection(b,"qb","c8_q_b",2,[],stress=True)
        p = prepare(b.finish())
        stressed = evaluate(p,costs=blocks.change(p,delta))
        self.assertAlmostEqual(stressed.us-evaluate(p).us,4.5,places=5)
        self.assertNotAlmostEqual(delta,4.5)
        self.assertEqual(blocks.calibrate(o)[2],"TRANSFER")

    def test_unique_domain(self):
        domain = bm.competitive_domain("E2")
        self.assertLess(len(domain),len(micro.domain("E2")))
        keys = [prepare(micro.decode("E2",k)).keys()[3] for k in domain]
        self.assertEqual(len(set(keys)),len(keys))

    def test_cycle(self):
        with self.assertRaisesRegex(ValueError,"cycle"):
            prepare(blocks.decode("B8",(3,0,0,0,1)))

    def test_all_instances(self):
        self.assertEqual(len(bm.NAMES),16)
        for name in bm.NAMES:
            module = bm.source(name)
            c = module.decode(name,module.domain(name)[0])
            self.assertGreater(evaluate(c).us,0)

    def test_determinism(self):
        for algorithm in bm.ALGORITHMS:
            def run():
                s = bm.Search("E2",10)
                k = optimizers.search(s,algorithm,11)
                self.assertLessEqual(len(s.data),10)
                return k,tuple(s.data)
            self.assertEqual(run(),run())
