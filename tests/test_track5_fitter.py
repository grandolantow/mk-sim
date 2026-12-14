import unittest
from dataclasses import replace
from mk_sim.track5 import fitter as f


class Fitter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = f.report()
        cls.rows = [o for o in f.load_observations()[0] if o.kind=="GEMM"]

    def test_inventory(self):
        inv = self.report["inventory"]
        self.assertEqual(len(inv["files"]),6)
        self.assertEqual((inv["raw_mxfp8"],inv["m0_count"],len(self.rows)),(40,14,30))
        self.assertEqual(len({o.identity for o in self.rows}),30)
        self.assertFalse(inv["excluded"])

    def test_spd(self):
        A = [[3.,1.],[1.,4.]]
        b = [6.,5.]
        x = f.solve(f.cholesky(A),b)
        for row,v in zip(A,b):
            self.assertLess(abs(f.dot(row,x)-v)/v,1e-9)

    def test_loo(self):
        self.assertLess(self.report["loo_max_error"],1e-7)
        self.assertLessEqual(self.report["parameters"],12)

    def test_holdouts(self):
        for protocol in ("loso","loto"):
            result = self.report[protocol]
            self.assertEqual(len(result["predictions"]),30)
            for r in result["predictions"]:
                self.assertTrue(r["predicted"]>0 and r["log_variance"]>=0)
            self.assertGreater(result["pooled"]["improvement_pct"],0)
        self.assertEqual(len(self.report["loso"]["folds"]),len({o.shape for o in self.rows}))

    def test_small(self):
        for kind,n in (("SFA",3),("router",4)):
            row = self.report["small"][kind]
            self.assertEqual(row["active"],"INSUFFICIENT_DATA")
            self.assertEqual(len(row["loto"]["folds"]),n)

    def test_selector_is_blind(self):
        model = f.fit(self.rows[:15])
        pool = self.rows[15:]
        a = f.select_experiments(model,pool)
        b = f.select_experiments(model,[replace(x,us=99,mad=88) for x in pool])
        self.assertEqual([o.identity for o in a],[o.identity for o in b])
        self.assertEqual(len({o.identity for o in a}),8)

    def test_common_initialization(self):
        a = self.report["active"]
        for method in ("D","CP","random"):
            self.assertEqual(len(a[method]["curves"]),20)
            self.assertEqual([c[0] for c in a[method]["curves"]],[c[0] for c in a["combined"]["curves"]])

    def test_endpoint(self):
        with self.assertRaises(ValueError):
            f.fit(f.load_observations()[0])
