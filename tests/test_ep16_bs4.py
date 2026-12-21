import unittest

from mk_sim.ep16.bs4 import compare


class RooflineTest(unittest.TestCase):
    def test_254k(self):
        model = compare()
        a, b = model["phase1a"], model["phase1b"]
        for phase in (a, b):
            self.assertEqual(phase["launches"]*phase["global_rows_per_launch"], 512)
            self.assertEqual(phase["launches"]*phase["rows_per_launch"], 32)
            self.assertEqual(phase["launches"]*phase["peak_routes_per_launch"], 512)
            self.assertFalse(phase["exceeds_m512"])
            self.assertEqual(phase["sfa_bytes"], 2051*528*32*19)
        self.assertEqual(a["li_bytes"], 4*65024*132*19)
        self.assertEqual(b["li_bytes"], (64960+4*64)*132*19)
        self.assertEqual(b["b8_packet_bytes"], 105856)
        self.assertEqual(a["b8_bytes_per_peer_per_layer"], 4*27520)
        self.assertAlmostEqual(b["max_peer_us"], 2+105856/25000)
        self.assertGreater(a["resource_floor_ms"], b["resource_floor_ms"])

    def test_reuse(self):
        for kwargs in (dict(shared_prefix=0), dict(l2_reuse=0)):
            model = compare(**kwargs)
            self.assertEqual(model["phase1a"]["li_bytes"], model["phase1b"]["li_bytes"])
        model = compare(shared_prefix=260096)
        self.assertEqual(model["phase1a"]["li_bytes"], model["phase1b"]["li_bytes"]*4)

    def test_skew(self):
        model = compare(zipf=0.25)
        self.assertTrue(model["phase1b"]["exceeds_m512"])
        self.assertFalse(model["phase1a"]["exceeds_m512"])
        for key in ("phase1a", "phase1b"):
            self.assertGreater(model[key]["cube_us"], compare()[key]["cube_us"])
            self.assertGreater(compare(rdma_gbps=100)[key]["b8_us"], model[key]["b8_us"])
            self.assertGreater(compare(dense_bytes=10**9)[key]["hbm_us"], model[key]["hbm_us"])

    def test_invalid(self):
        for kwargs in (dict(l2_reuse=2), dict(context=1), dict(zipf=-1), dict(rdma_gbps=0)):
            with self.assertRaises(ValueError):
                compare(**kwargs)

    def test_replay(self):
        short, long = (compare(accepted=n)["phase1b"] for n in (1, 8))
        self.assertEqual(long["s0_flops"], short["s0_flops"]*8)
        self.assertEqual(long["s0_bytes"]-short["s0_bytes"], 177*2**20*7//8)
        self.assertGreater(long["s0_us"], short["s0_us"])
        self.assertEqual(compare(s0=False)["phase1b"]["s0_us"], 0)
        for opts in (dict(accepted=0), dict(accepted=9), dict(dma_setup_us=-1)):
            with self.assertRaises(ValueError):
                compare(**opts)

    def test_dma_and_cap(self):
        model = compare(zipf=2, dma_setup_us=1)
        b = model["phase1b"]
        self.assertEqual(b["peak_routes_per_launch"], 3584)
        self.assertEqual(b["b8_dma_chunks"], 5)
        self.assertAlmostEqual(b["b8_us"], 75*(4+b["max_peer_us"]))

    def test_c8(self):
        warm = compare()["phase1b"]
        cold = compare(c8_warm=False)["phase1b"]
        self.assertEqual(warm["c8_import_bytes"], 4*19*256*561)
        self.assertEqual(cold["c8_import_bytes"]-warm["c8_import_bytes"], 259840*19*561)
        self.assertEqual(compare(shared_prefix=0)["phase1b"]["c8_import_bytes"], warm["c8_unshared_bytes"])

    def test_profile(self):
        from io import StringIO
        from unittest.mock import patch, mock_open
        from mk_sim.ep16.bs4 import calibrate
        trace = """{"traceEvents":[{"name":"process_name","pid":1,"args":{"name":"Ascend Hardware"}},
        {"name":"pk_static_main_0","pid":1,"ph":"X","dur":12500},
        {"name":"pk_static_main_0","pid":1,"ph":"X","dur":30},
        {"name":"pk_static_main_0","pid":2,"ph":"X","dur":95000}]}"""
        with patch("pathlib.Path.open", mock_open(read_data=trace)):
            result = compare(calibrate_from_profile="trace_view.json")
        self.assertAlmostEqual(result["phase1a"]["calibrated_target_ms"], 50)
        self.assertEqual(calibrate(StringIO(",,,,pk_static_main_0,,,,0,14000"), csv_format=True), 14000)
        with self.assertRaises(ValueError):
            calibrate(StringIO("[]"))


class RawCalibrationTest(unittest.TestCase):
    def test_profile_budget(self):
        from unittest.mock import patch
        from pathlib import Path
        trace = dict(central_ms=dict(target=28), clean_estimate_ms=dict(
            target=28, pre_draft=.1, draft=1.3, residual=3))
        with patch("mk_sim.ep16.mk1255.profile",return_value=trace):
            result = compare(calibrate_from_profile=Path.cwd(),accepted=1)
        prediction = result["forecast"]
        self.assertAlmostEqual(sum(prediction["bs1_family_prior_ms"].values()),28)
        self.assertAlmostEqual(prediction["replay4x8"]["target_ms"],112)
        for mode in ("replay4x8","w32"):
            row = prediction[mode]
            self.assertAlmostEqual(sum(row["components_ms"].values()),row["step_itl_ms"])
        self.assertLess(prediction["w32"]["step_itl_ms"],prediction["replay4x8"]["step_itl_ms"])

    def test_raw_windows(self):
        from unittest.mock import patch
        from mk_sim.ep16.mk1255 import windows
        spans = []
        for i in range(149):
            t = i*32000
            spans.extend([(t,t+28000,54,"pk_static_main_0"),(t+28200,t+28400,54,"pk_static_main_0")])
            spans.extend((t+28100+j*8,t+28108+j*8,0,"FusedInferAttentionScore" if j<3 else "op")
                         for j in range(152))
        with patch("mk_sim.ep16.mk1255.events",return_value=(sorted(spans),1000)):
            row = windows(None,0)[0]
        self.assertAlmostEqual(row["s0_overlap"],row["s0"])
        self.assertAlmostEqual(row["fia"],.024)
        self.assertAlmostEqual(sum(row[k] for k in ("target","pre_draft","draft","post_draft")),32)
