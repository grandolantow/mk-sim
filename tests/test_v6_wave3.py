"""Physical invariants and independent, post-freeze Wave 3 receipt checks."""
from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mk_sim.v6 import cost_model as cm, engine, evidence as ev, frontends as fe, work
from mk_sim.v6.families import activity
from mk_sim.v6.ir import ImplementationSpec, OpSpec


def receipt(name):
    return json.loads((ev.RESULTS/name).read_bytes())


class PhysicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.params = cm.FrozenParams.from_payload(ev.unseal(ev.RESULTS/"frozen_params.json")[0])

    def test_li_dynamic_width_and_skip(self):
        op = OpSpec("indexer","li",None,((8,65536),(16,8,2,512)),(),"ND",
                    (128,"AIV"),"glm53_10t_li_m8_local_topk","","",1)
        lengths = work.li_lengths(op,8960)
        histogram = Counter(work.li_class(work.local_topk(op,i,lengths)) for i in range(128))
        self.assertEqual(histogram, {"skip_first":56, "skip_reuse":64, "select":8})
        counts = self.params.provenance["li_samples"]
        self.assertEqual(counts, {k:n*8*18 for k,n in histogram.items()})
        self.assertTrue(work.local_topk(op,0,(511,)*8).early_return)
        self.assertFalse(work.local_topk(op,0,(512,)*8).early_return)
        self.assertEqual(work.local_topk(op,8,(4231,)*8).keys,135)
        base = cm.TileCost(0,2048,140000,0,"synthetic",write_bytes=4096)
        costs = cm.with_workers(op,base,self.params,8960).workers
        self.assertEqual(sum(c.write_bytes for c in costs),8*4096)
        self.assertGreater(costs[0].compute_us,costs[8].compute_us)
        self.assertGreater(costs[8].compute_us,costs[64].compute_us)

    def test_tile_tails_and_sku(self):
        dims = 3,13,41
        for axis,size in zip("MNK",dims):
            tiles = [work.matrix_tile(dims,axis,5,i) for i in range(5)]
            self.assertEqual(sum(x.m*x.n*x.k for x in tiles),3*13*41)
            self.assertEqual(sum(x.early_return for x in tiles),max(0,5-size))
        for dtype,peak in (("bf16",432.5376),("fp8",865.0752),("fp4",1730.1504)):
            self.assertEqual(cm.BOUNDARY[f"cube_{dtype}_flops_per_core_us"]*32/1e6,peak)

    def test_mhc_and_li(self):
        graph = fe.lower_glm53_45l()
        names = Counter(o.name for o in graph.ops)
        for name,n in (("li_bf16_topk_join",11), ("shared_two_shot_allreduce",42),
                       ("attention_layernorm",45), ("ffn_layernorm",45)):
            self.assertEqual(names[name],n)
        for op in graph.ops:
            if op.name == "paged_li":
                self.assertEqual(op.tiling,(4,"MIX"))
                self.assertEqual(op.dtype[1],"bfloat16")
            if op.name == "mhc_splitk_project":
                self.assertEqual((op.tiling,op.split_axis),((4,"MIX"),"K"))
                self.assertEqual(op.shape,((1,4,4096),(24,16384),(4,32)))
                self.assertEqual(op.dtype,("bfloat16","float32","float32"))
                self.assertEqual(work.matrix_tile(work.matrix_geometry(op),"K",4,3).k,4096)
                cost = cm.with_workers(op,cm.estimate(op,"AIC",self.params),self.params,0)
                for tile in cost.workers:
                    self.assertAlmostEqual(tile.compute_us,8*self.params.physical.bf16_k512_us)

    def test_glm52_mix_and_absorb(self):
        graph = fe.lower_glm52()
        ops = {o.name:o for o in graph.ops}
        for name,k,n in (("q_absorb",192,512),("mla_value_absorb",512,256)):
            self.assertEqual(ops[name].shape,((8,8,k),(8,k,n),(8,8,n)))
            self.assertEqual(ops[name].dtype,("bfloat16",)*3)
        self.assertNotIn("expert_swiglu",ops)
        for name in ("expert_gate_up","expert_down"):
            self.assertEqual(ops[name].tiling,(32,"MIX"))
        self.assertEqual(ops["expert_down"].output_shapes,((8,6144),))

    def test_bus_and_poll(self):
        p = self.params.physical
        self.assertEqual(engine.bus_rates(p,1,0),(p.single_bytes_per_us,0))
        r,w = engine.bus_rates(p,64,64)
        self.assertLessEqual((r+w)*64,4e6+1e-8)
        self.assertLess(r*64,p.read_bytes_per_us)
        self.assertLess(w*64,p.mixed_bytes_per_us)
        self.assertEqual(engine.polled_ready(1,0.5,0.25),1)
        self.assertEqual(engine.polled_ready(1,1.3,0.25),1.5)
        self.assertEqual(engine.polled_ready(1,1.3,0),1.3)

    def test_sparse_pipeline(self):
        stages = work.sparse_stages((8,8,576,512,2048,656),32,cm.BOUNDARY,
                                   self.params.provenance["sfa_gather_us_per_byte"])
        self.assertEqual(len(stages),4)
        self.assertTrue(all(t>0 for s in stages for t in s))
        self.assertGreater(work.sparse_pipeline(stages,100),work.sparse_pipeline(stages,0))
        self.assertLess(work.sparse_pipeline(stages,0),sum(map(sum,stages)))

    def test_native_combine_joins_four_producers(self):
        graph = fe.lower(ev.load_bundle("P8-B",ev.SplitGuard()))
        regions = graph.memory_accesses
        producers = {a.region:u for u,access in regions.items() for a in access
                     if a.direction=="write" and a.tensor_id and "sfa_partial" in a.tensor_id}
        joins = 0
        for u,access in regions.items():
            sources = {producers[a.region] for a in access
                       if a.direction=="read" and a.region in producers}
            if sources:
                joins += 1
                self.assertEqual(len(sources),4)
                self.assertTrue(all(u in graph.successors[s] for s in sources))
        self.assertEqual(joins,32*19)

    def test_kda_producer_identity_and_ep_link(self):
        (bundle,_),_ = ev.historical_structure(ev.SplitGuard())
        impl = receipt("zero_shot_predictions.json")["payload"]["Z-Structure"]["implementation"]
        graph = fe.lower(bundle,implementation=ImplementationSpec(**impl))
        accesses = [acc for row in graph.memory_accesses.values() for acc in row if acc.tensor_id]
        shadow = [acc for acc in accesses if acc.tensor_id[0]=="kda_shadow"]
        self.assertEqual({acc.region for acc in shadow if acc.direction=="write"},
                         {acc.region for acc in shadow if acc.direction=="read"})
        self.assertEqual(sum(acc.nbytes for acc in accesses if acc.tensor_id[0]=="kda_state"
                             and acc.direction=="read"),59*4*64*128*128*4)
        combine = next(op for op in graph.ops if op.name=="moe_combine")
        cost = cm.estimate(combine,"AIV",self.params)
        self.assertGreaterEqual(cost.serial_us,combine.tiling[0]*combine.traffic_bytes/cm.HCCS_BYTES_PER_US)
        self.assertEqual(cost.write_bytes,combine.traffic_bytes)

    def test_family_overlap(self):
        op = fe.lower_glm52().ops[0]
        result = activity([op,op],[(0,0,3),(0,2,4),(1,3,5),(1,8,9)])
        self.assertEqual(result["U_f_us"][op.family],7)
        self.assertEqual(result["V_f_us"][op.family],6)
        self.assertEqual(result["no_body_us"],3)


class ReceiptTests(unittest.TestCase):
    def test_event_envelope_is_rank_max_and_verify_is_rank_zero(self):
        scores = receipt("zero_shot_score.json")["workloads"]
        flash = scores["GLM-5.3 Flash 45L 118"]
        self.assertEqual(flash["implementation"]["endpoint"],"MK_AICore_event_envelope")
        self.assertEqual(flash["comparison"]["statistic"],"median_of_ordinal_frame_max_rank")
        self.assertEqual(flash["comparison"]["exclude_tile_markers"],[7777,8888,9999])
        window, = flash["L1"]["routing_windows"]
        self.assertEqual(flash["predicted_ms"],max((b-a)/1000 for a,b in window["compute_tile_body_intervals_us_by_rank"]))
        verify = scores["Zhiyuan Verify"]
        self.assertEqual(verify["predicted_ms"],verify["L1"]["rank_ms"][0])
        for name,row in scores.items():
            self.assertAlmostEqual(row["signed_gap_pct"],100*(row["predicted_ms"]/row["truth_ms"]-1))

    def test_gate_is_computed_from_sealed_predictions(self):
        score = receipt("holdout_score.json")
        manifest = receipt("MANIFEST.json")
        strict = all(abs(y["predicted_ms"]/y["truth_ms"]-1)<=0.02 for y in score["versions"].values())
        self.assertEqual(score["two_percent_gate"],strict)
        self.assertEqual(manifest["gates"]["two_percent"],strict)
        self.assertEqual(manifest["gates"]["forward_acceptance"],score["passed"])
        self.assertEqual(list(manifest["gates"]["stage_exit_codes"])[-1],"score")

    def test_coupled_windows_are_paired(self):
        opt = receipt("optimization.json")
        from statistics import median
        from mk_sim.v6.cli import s0_candidate_integrity
        self.assertTrue(s0_candidate_integrity(opt))
        ranking = opt["coupled_ranking"]
        self.assertEqual(median(ranking["interaction_I_us_per_window"]), ranking["interaction_I_median_us"])
        baseline = opt["coupled_windows"]["baseline"]
        for name,values in opt["coupled_ranking"]["U_critical_delta_us_per_window"].items():
            for base,trial,delta in zip(baseline,opt["coupled_windows"][name],values,strict=True):
                self.assertEqual(base["step"],trial["step"])
                self.assertAlmostEqual(1000*(max(trial["rank_ms"])-max(base["rank_ms"])),delta)
                self.assertTrue(trial["critical_path_family_us"] and trial["U_f_us"] and trial["V_f_us"])

    def test_process_boundaries(self):
        for stage in ("fit","predict","zero-shot"):
            audit = ev.ProcessReadAudit(stage)
            try:
                for p in (ev.LIVE_ABBA/"abba_summary.json", ev.FROZEN_WAVE24/"holdout_score.json",
                          ev.ROOT/"outputs/52/trace/foo", ev.ROOT/"outputs/glm/trace/foo",
                          ev.ROOT/"outputs/zhiyuanGLM53/foo", ev.ROOT/"outputs/night-20261204-bs4/static-profile/foo"):
                    with self.assertRaises(PermissionError):
                        audit._event("open",(str(p),"r",0))
            finally:
                audit.finish()
            row = receipt(stage+"_read_audit.json")
            self.assertEqual((row["holdout_timing_reads"],row["blocked_read_attempts"]),(0,[]))
        for path in ("frozen_params.json","holdout_predictions.json","zero_shot_predictions.json"):
            check = receipt("reproduction_check.json")["files"][path]
            self.assertEqual(ev.digest((ev.RESULTS/path).read_bytes()), check["reproduction_sha256"])

    def test_representative_is_actual_window(self):
        for row in receipt("holdout_predictions.json")["payload"]["versions"].values():
            run = row["given_plan"]["L1"]
            windows = run["routing_windows"]
            mid = median(r["U_critical_ms"] for r in windows)
            rep = min(windows,key=lambda r:round(abs(r["U_critical_ms"]-mid),12))
            self.assertEqual(rep["step"],run["representative"]["step"])
            self.assertEqual(rep["rank_ms"].index(max(rep["rank_ms"])),run["representative"]["rank"])
            for k in ("rank_ms","U_f_us","V_f_us","critical_path_family_us"):
                self.assertEqual(run[k],rep[k])
            for w in windows:
                for family,u in w["U_f_us"].items():
                    self.assertLessEqual(w["V_f_us"][family],u+1e-6)
                self.assertAlmostEqual(sum(w["U_f_us"].values())-w["overlap_us"]+w["no_body_us"],w["body_span_us"])

    def test_unpaired_and_legacy_labels(self):
        score = receipt("zero_shot_score.json")
        self.assertFalse(score["trace_identity"]["valid_for_45l"])
        self.assertEqual(len(score["draft_sensitivity"]),3)
        self.assertTrue(all(x["truth_ms"] is None for x in score["draft_sensitivity"].values()))
        self.assertFalse(any("Draft" in x for x in score["workloads"]))
        self.assertIsNone(score["workloads"]["GLM-5.2"]["comparison"]["effective_context"])
        old = receipt("holdout_score.json")["historical_retrodiction_reference"]["R1"]
        self.assertEqual(old["trial1"]["count"],72)
        self.assertAlmostEqual(old["trial1"]["pooled_ms"],37.74562454223633)
        self.assertAlmostEqual(old["legacy_all_96_ms"],37.71794891357422)
