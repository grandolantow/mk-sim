import json
from hashlib import sha256
from pathlib import Path
from statistics import fmean
from uuid import uuid4
from shutil import rmtree
import unittest

from . import qwen_calibrator as cal
from .joint_search import wave2_predictions, wave2_score, WAVE2_LENGTHS
from .unified_ir import Policy, Choice, Catalog, Dimensions, HardwareCapabilityManifest, NumericalContract


class T8(unittest.TestCase):
    def test_geometry(self):
        c = Catalog(HardwareCapabilityManifest(), NumericalContract("float32",("BF16 projection",),("attention add",)))
        for s in (300,322,386):
            d = Dimensions(3584,18944,28,4,128,152064,28,s,weight_bytes=2)
            choice = Choice(split_s=16,split_k=2,cap=0)
            c.qwen_wave2(d,choice)
            self.assertEqual(c.block(d,choice)[2].chunk_steps,7*((s-1+15)//16)/64)
        self.assertEqual(Policy(0).groups(32,2),1)
        self.assertEqual(Policy(8,8,0,4,24).groups(24,9),6)
        self.assertEqual(Policy(8,8,0,4,0,4).groups(16,4),4)
        self.assertEqual(Policy(8,8,3,4,0,4).groups(16,4),1)

    def test_history(self):
        root = Path(__file__).resolve().parents[4]/"outputs/overnight-20261213"
        def pinned(name, expected):
            raw = (root/name).read_bytes()
            self.assertEqual(sha256(raw).hexdigest(),expected)
            return json.loads(raw)
        blind = pinned("t0_v82/route2_qwen_crossmodel_predictions.json",
                       "117e04d30f63989a7c1db6c6074de5cbda0cfcba5c99d2f0000f81cb949a3136")
        controls = pinned("t3_qwen_controls/t3_armswap_control.json",
                          "5b3d19fbd6e2e839c583845e2627dbdc767a4f6f28ddd461117a4bed88172075")
        raw = wave2_score(blind,root/"t3_qwen_wave2")["rows"]
        self.assertFalse(set(cal.H).intersection(WAVE2_LENGTHS+tuple(r["seq"] for r in controls["rows"])))
        rows = []
        for s,a,b in cal.PROBES:
            if a[-1]==b[-1]:
                # Wave 2 has only one construction order here. Mirror it with zero assumed bias.
                means = next(r["measured_us"] for r in raw if r["seq"]==s and r["pair"]=="VF-SP16")
                rows.append(cal.balanced(s,a,b,means,means[::-1]))
            else:
                pair = next(r for r in controls["rows"] if r["seq"]==s and r["name"]==a[:-2])
                rows.append(cal.balanced(s,a,b,*[(v["a"],v["b"]) for v in pair["summaries"]]))
        held = [r for r in raw if r["seq"] not in (128,704,1024) and r["pair"]=="VF-SP16"]
        self.assertEqual(len(held),10)
        tmp = Path(__file__).parent/("test-t8-"+uuid4().hex)
        tmp.mkdir()
        self.addCleanup(rmtree,tmp)
        with self.subTest("historical replay"):
            current = wave2_predictions(WAVE2_LENGTHS)["latency_us"]
            for version,mode in (("archive","blind"),("archive","M5"),("archive","balanced"),
                                 ("v2.2","M5"),("v2.2","balanced")):
                prior = dict(prior_us=blind["latency_us"] if version=="archive" else current)
                model = cal.Route2ResidualCalibrator(prior,tmp,mode if mode!="blind" else "balanced")
                if mode!="blind":
                    model.fit(rows)
                errors, diffs = [], []
                for r in held:
                    s = r["seq"]
                    p = model.predict(s) if mode!="blind" else prior["prior_us"][str(s)]
                    errors.append([100*abs(p[k]/v-1) for k,v in zip(r["arms"],r["measured_us"])])
                    diffs.append(abs(p["vf_4"]-p["sp16_4"]-r["measured_delta_us"]))
                print(version, mode, "MAPE",list(map(fmean,zip(*errors))),cal.np.mean(errors),"MAE",fmean(diffs))
                if mode!="blind":
                    self.assertLess(max(map(fmean,zip(*errors))),1.)
                    self.assertLess(fmean(diffs),10.)
                else:
                    self.assertTrue(150<fmean(diffs)<165)
                    self.assertTrue(all(7.2<x<10.6 for x in map(fmean,zip(*errors))))
            model.prior = json.loads(Path(__file__).with_name("route2_t8_prior.json").read_bytes())
            model.freeze({})
            with self.assertRaises(RuntimeError):
                cal.Route2ResidualCalibrator(model.prior,tmp).fit(rows)
            model.path.write_bytes(b"{}")
            with self.assertRaises(ValueError):
                model.verify({})
