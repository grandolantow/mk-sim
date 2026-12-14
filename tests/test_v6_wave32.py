"""Wave 3.2 measured worker service, isolation, and sealed experiment checks."""
from dataclasses import replace
import json
from math import hypot
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mk_sim.v6 import cli, cost_model as cm, engine, evidence as ev, frontends as fe
from mk_sim.v6.ir import ImplementationSpec


def receipt(name):
    return json.loads((ev.RESULTS / name).read_bytes())


class Wave32Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.params = cm.FrozenParams.from_payload(ev.unseal(ev.RESULTS / "frozen_params.json")[0])
        cls.g0 = fe.lower(ev.load_bundle("G0", ev.SplitGuard()))
        cls.ops = {op.name: op for op in fe.lower(ev.load_bundle("P9-B", ev.SplitGuard())).ops}
        cls.stock = [op for op in cls.g0.ops if op.name == "matmulA5_fp8_transB"
                     and cm._micro_anchor(op, cls.params)]

    def test_pure_body_registry(self):
        expected = {"k1_w2_body": 34.605, "k10_splitk_body": 2.6425, "k10_reduce_body": 2.7535,
                    "k14_split4_body": 31.2338, "k14_combine4_body": 7.7525}
        self.assertEqual(set(expected), set(ev.PURE_BODY_FIELDS))
        anchors = self.params.anchors
        old = ev.unseal(ev.FROZEN_WAVE31 / "frozen_params.json")[0]["anchors"]
        self.assertEqual({k: anchors[k] for k in old}, old)
        for key, value in expected.items():
            a = anchors[key]
            self.assertEqual((a["value"], a["split"], a["is_pure_body"]), (value, "M0", True))
            self.assertEqual(a["frame_count"], 8 if key == "k1_w2_body" else 6)
            self.assertEqual(a["l2_flushed"], key != "k1_w2_body")
            self.assertGreaterEqual(a["body_event_count"], a["tile_count"])
            self.assertEqual(a["sha256"], "e5b71d32fd606f842dac4e0ca0ee4fd99b1b13a89d938e5d83cf23540ebc7593")
            self.assertEqual(ev.ROOT / a["source"], ev.M0_BODY_SUMMARY)
            self.assertTrue(a["pointer"].endswith("/body_tile_median_us_med"))

    def test_pure_body_no_wrapper_or_wave_division(self):
        p = replace(self.params.physical, dispatch_us=50, notify_us=30, prolog_us=100)
        params = replace(self.params, physical=p)
        for name, key in cm.BODY_KEYS.items():
            op = self.ops[name]
            many = replace(op, tiling=(160, op.tiling[1]))
            self.assertEqual(cm._micro_anchor(many, params), (params.anchors[key]["value"], key))
            self.assertEqual(cm.estimate(op, op.tiling[1], params), cm.estimate(op, op.tiling[1], self.params))

    def test_stock_g0_priority(self):
        seen = set()
        for op in self.stock:
            seen.add(cm._micro_anchor(op, self.params)[1])
            self.assertEqual(cm.estimate(op, "AIC", self.params).source, "G0 source-compatible (unverified object)")
        self.assertEqual(seen, cm.STOCK_GEMM_ANCHORS)
        op = replace(self.stock[0], kernel_hash="verified")
        params = replace(self.params, samples={cm._key(op, "AIC"): [0.01, 1]})
        cost = cm.estimate(op, "AIC", params)
        self.assertEqual(cost.source, "G0")
        self.assertTrue(cost.conflict)

    def test_stock_missing_geometry_fallback(self):
        (bundle, _), _ = ev.historical_structure(ev.SplitGuard())
        impl = receipt("zero_shot_predictions.json")["payload"]["Z-Structure"]["implementation"]
        graph = fe.lower(bundle, implementation=ImplementationSpec(**impl))
        stock = [o for o in graph.ops if o.name == "matmulA5_fp8_transB" and cm._micro_anchor(o, self.params)]
        self.assertEqual(len(stock), 196)
        for op in stock:
            self.assertEqual(op.input_shapes[0][0], 4)
            self.assertIsNone(cm._sample(op, "AIC", self.params)[0])
            self.assertIn("_stock]", cm.estimate(op, "AIC", self.params).source)
        batched = next(o for o in graph.ops if o.name == "glm53_c8_indexer_quant_batched")
        self.assertEqual(batched.tiling[0], 4)
        cost = cm.estimate(batched, "AIV", self.params)
        self.assertFalse(cm.with_workers(batched, cost, self.params, 257920).workers)

    def test_stock_identity_mismatch(self):
        for field in ("kernel", "variant", "layout"):
            op = replace(self.stock[0], **{field: "different"})
            self.assertIsNone(cm._sample(op, "AIC", self.params)[0])
            self.assertIn("_stock]", cm.estimate(op, "AIC", self.params).source)

    def test_k1_w2_balanced_roundtrip(self):
        op = self.ops["glm53_10t_w2_mxfp4_k1_panelnz"]
        for p in (self.params.physical, replace(self.params.physical, mixed_bytes_per_us=2e6)):
            c = cm.estimate(op, "AIC", replace(self.params, physical=p))
            read = 93585408 / (p.read_bytes_per_us*p.panel_nz_efficiency)
            self.assertAlmostEqual(hypot(c.compute_us, read)+32*49152/p.mixed_bytes_per_us, 34.605)
            self.assertNotEqual(c.write_bytes, 49152)

    def test_k10_phase_roundtrip(self):
        p = self.params.physical
        for suffix, count, size, body in (("splitk", 30, 61440, 2.6425), ("reduce_epilogue", 3, 3136, 2.7535)):
            op = self.ops[f"glm53_10t_kda_fgb_{suffix}_w8"]
            c = cm.estimate(op, op.tiling[1], self.params)
            read = 6144*320*33/32/(p.read_bytes_per_us*p.nd_efficiency) if count == 30 else 0
            self.assertAlmostEqual(c.write_bytes*count, size)
            self.assertAlmostEqual(hypot(c.compute_us, read)+size/min(count*p.single_bytes_per_us,
                                                                        p.mixed_bytes_per_us), body)

    def test_k14_counter_topology(self):
        g = fe.k14_isolated_chain()
        schedule = engine.compile_schedule(g, g.given_plan)
        self.assertEqual([w for w in schedule.edge_wake if w], [4]*32)
        for i in range(32):
            self.assertEqual(tuple(g.successors[i]), (64+i//4,))
            self.assertEqual(set(schedule.owners[i]), {i, 32+2*i, 33+2*i})
            self.assertEqual(tuple(schedule.owners[32+i]), (32+i,))
        for j in range(64, 72):
            self.assertFalse(schedule.owners[j])
            self.assertEqual(tuple(g.successors[j]), tuple(range(32+4*(j-64), 36+4*(j-64))))

    def test_k14_body_and_memory_roundtrip(self):
        r = cli.k14_roundtrip(self.params)
        self.assertTrue(r["pass"])
        self.assertEqual((r["read_bytes"], r["write_bytes"], r["L2_hit_requests"]), (8650752, 4734976, 128))
        self.assertAlmostEqual(r["split_body_us"], 31.2338)
        self.assertAlmostEqual(r["combine_body_us"], 7.7525)
        self.assertAlmostEqual(r["whole_chain_span_residual_us"], r["simulated_body_span_us"]-42.1175)

    def test_idx_worker_training(self):
        prov = self.params.provenance
        self.assertEqual(prov["indexer_quant_samples"], {"query": 1152, "pool": 144})
        self.assertEqual(prov["indexer_quant_body_us"], {"query": 4.205, "pool": 11.7905})
        self.assertIn(prov["indexer_quant_key"], self.params.samples)

    def test_idx_worker_execution(self):
        op = self.ops[cm.INDEXER]
        cost = cm.estimate(op, "AIV", self.params)
        parent = cm.with_workers(op, cost, self.params, 8960)
        self.assertEqual(replace(parent, workers=()), cost)
        self.assertEqual(len(parent.workers), 9)
        for i, worker in enumerate(parent.workers):
            self.assertEqual(worker.write_bytes, cost.write_bytes_by_tile[i])
            self.assertFalse(worker.write_bytes_by_tile)
            self.assertAlmostEqual(worker.service_us+worker.write_bytes/self.params.physical.single_bytes_per_us,
                                   11.7905 if i == 8 else 4.205)
        self.assertFalse(cm.with_workers(replace(op, kernel="other"), cost, self.params, 8960).workers)

    def test_replay_independent_of_body_anchors(self):
        frame = next(ev.wave7_profiles(self.g0, ev.SplitGuard()))
        params = replace(self.params, anchors={}, samples={})
        schedule = engine.compile_schedule(self.g0, self.g0.given_plan)
        self.assertEqual(engine.replay(self.g0, frame, params, schedule=schedule),
                         engine.replay(self.g0, frame, self.params, schedule=schedule))

    def test_s0_integrity_accepts_zero_delta(self):
        report = receipt("optimization.json")
        ranking = report["coupled_ranking"]
        for row in report["candidates"]:
            if row["candidate"] in cli.S0_HASHES:
                row["L1_delta_us"] = 0
        for name in cli.S0_HASHES:
            report["coupled_windows"][name] = report["coupled_windows"]["baseline"]
            ranking["U_critical_delta_us_per_window"][name] = [0]*4
            ranking["median_delta_us"][name] = 0
        ranking.update(interaction_I_us_per_window=[0]*4, all_windows_positive=False, stable_window_ranking=False)
        self.assertTrue(cli.s0_candidate_integrity(report))

    def test_s0_integrity_rejects_invalid_candidate(self):
        report = receipt("optimization.json")
        self.assertTrue(cli.s0_candidate_integrity(report))
        row = next(r for r in report["candidates"] if r["candidate"] == "S0-A")
        report["candidates"].append(row)
        self.assertFalse(cli.s0_candidate_integrity(report))
        report["candidates"].pop()
        for field, bad in (("validated_ranks", [0]*8), ("status", "FAILED"), ("audit", {}),
                           ("rank_contract", dict(row["rank_contract"], tier="A_semantic")),
                           ("plan_sha256", ""), ("L1_delta_us", float("nan")), ("U_critical_ms", float("inf"))):
            old = row[field]
            row[field] = bad
            self.assertFalse(cli.s0_candidate_integrity(report))
            row[field] = old
        ranking = report["coupled_ranking"]
        for values in (ranking["interaction_I_us_per_window"], ranking["U_critical_delta_us_per_window"]["S0-A"],
                       report["coupled_windows"]["baseline"][0]["rank_ms"]):
            old = values[0]
            values[0] = float("nan")
            self.assertFalse(cli.s0_candidate_integrity(report))
            values[0] = old
        ranking["median_delta_us"]["S0-B"] += 1e-7
        self.assertFalse(cli.s0_candidate_integrity(report))

    def test_experiment_root_default_deny(self):
        for stage in ("fit", "predict", "zero-shot", "optimize"):
            audit = ev.ProcessReadAudit(stage)
            try:
                for rel in ("p9b_4arm_compact.tgz", "pulled-45l.tgz", "microbench_compact.tgz",
                            "REMOTE_ARCHIVE_SHA256SUMS.txt", "pulled-45l/a", "p9b_4arm_compact/a",
                            "microbench_compact/other", "microbench_compact/../other"):
                    name = str(ev.EXP118 / rel).upper()
                    for event, args in (("open", (name, "rb", 0)), ("mk_sim.v6.archive_member", (name, "a"))):
                        with self.assertRaises(PermissionError):
                            audit._event(event, args)
                with self.assertRaises(PermissionError):
                    audit._event("mk_sim.v6.archive_member", (str(ev.M0_BODY_SUMMARY), "a"))
                if stage == "fit":
                    audit._event("open", (str(ev.M0_BODY_SUMMARY), "rb", 0))
                else:
                    with self.assertRaises(PermissionError):
                        audit._event("open", (str(ev.M0_BODY_SUMMARY), "rb", 0))
            finally:
                result = audit.finish()
            self.assertEqual(result["experiment_root_reads"], int(stage == "fit"))
            self.assertEqual(result["non_allowlisted_experiment_reads"], 0)
            self.assertTrue(result["blocked_read_attempts"])

    def test_wave31_immutable(self):
        self.assertIn(ev.FROZEN_WAVE31, ev.FROZEN_RESULT_TREES)
        with self.assertRaises(PermissionError):
            ev.ensure_writable(ev.FROZEN_WAVE31 / "MANIFEST.json")
        self.assertEqual(ev.digest((ev.FROZEN_WAVE31 / "MANIFEST.json").read_bytes()),
                         "f9bc69839a9ec570b517fd0d60397a87267ebdaf4f6fc473687dbca683717f94")
        self.assertEqual(receipt("wave7_replay.json")["ranks"],
                         json.loads((ev.FROZEN_WAVE31 / "wave7_replay.json").read_bytes())["ranks"])

    def test_wave32_reproduction(self):
        self.assertEqual(receipt("MANIFEST.json")["schema_version"], "6.0-wave3.2")
        repro = receipt("reproduction_check.json")
        self.assertEqual(len({r["pid"] for r in repro["isolation"].values()}), 6)
        for key, row in repro["isolation"].items():
            self.assertEqual(row["experiment_root_reads"], int(key.endswith("/fit")))
            self.assertEqual((row["holdout_timing_reads"], row["non_allowlisted_experiment_reads"],
                              row["blocked_read_attempts"]), (0, 0, []))
        for name in ("frozen_params.json", "holdout_predictions.json", "zero_shot_predictions.json"):
            row = repro["files"][name]
            self.assertTrue(row["byte_equal"])
            self.assertEqual(ev.digest((ev.RESULTS / name).read_bytes()), row["reproduction_sha256"])
