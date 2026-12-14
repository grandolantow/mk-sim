"""Static evidence, timing isolation, regressions and receipt verification for v6."""

from dataclasses import asdict, replace
from contextlib import nullcontext
from pathlib import Path
import json
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mk_sim.v6.cost_model import BOUNDARY, FrozenParams, PhysicalParams, TileCost, _key, estimate
from mk_sim.v6.cli import _storage_write_audit, k14_roundtrip
from mk_sim.v6.engine import WorkingSet, _coupled_timelines, _route_work, _source_rank_work, compile_schedule, simulate
from mk_sim.v6.evidence import (
    FROZEN_RESULT_TREES, FROZEN_WAVE2, FROZEN_WAVE23, FROZEN_WAVE24, HISTORICAL_CATALOG, PULLED, RESULTS, TRACK1_FILES, VERSIONS, ProcessReadAudit,
    SplitGuard, digest, ensure_writable, historical_structure, load_bundle, seal, simulator_sha256, unseal,
)
from mk_sim.v6.frontends import _native_memory, _op_spec, lower, lower_glm52, lower_glm53_45l, lower_zhiyuan, weighted_aic_coverage
from mk_sim.v6.ir import CSR, INDEXED_KDA_WRITEBACK, GraphIR, ImplementationSpec, MemoryAccess, OpSpec, SchedulePlan
from mk_sim.v6.optimizer import S0_HASHES, _a2
from mk_sim.v6.routing import routed_floor, routed_lanes
from mk_sim.v6.validation import _track1_certificate, _verified_prediction, check_bounds, evaluate, score


def read(name):
    return json.loads((RESULTS / name).read_bytes())


class EngineAndEvidenceTests(unittest.TestCase):
    def test_production_route_geometry_and_conflict_floor(self):
        w13 = OpSpec("routed_gemm", "W13", "old", ((512,3072),), ("uint8",),
                     "PanelNZ", (32,"MIX"), "glm53_10t_w13_cube_ub_k1_panelnz",
                     "W13", "e56_moe_slot_0", 1)
        w2 = replace(w13, name="glm53_10t_w2_mxfp4_k1_panelnz", shape=((512,2048),))
        self.assertNotEqual(_key(w13, "AIC"), _key(replace(w13, kernel_hash="new"), "AIC"))
        self.assertEqual(sorted(map(len, routed_lanes(w13, (18,)*7))), [1]*8+[2]*24)
        adaptive = replace(w13, name="glm53_10t_w13_cube_ub_v2")
        self.assertEqual(sorted(map(len, routed_lanes(adaptive, (18,)*7))), [0]*4+[1]*28)
        for rank, tasks in enumerate(routed_lanes(w2, (0,16,17,32,33,65,1))):
            self.assertEqual([shard for _,shard,_ in tasks], [rank]*7)
            self.assertEqual([n for _,_,n in tasks], [16,17,32,33,64,1,1])
        tails = routed_lanes(w13, (65,0,0,0,0,0,0))
        self.assertGreater(routed_floor(w13,tails[0],BOUNDARY)[0],
                           routed_floor(w13,tails[8],BOUNDARY)[0])
        params = FrozenParams(PhysicalParams(), {}, {"k1_w13":{"value":1}, "k1_w13_bytes":{"value":180e6}},
                              {}, BOUNDARY)
        cost = estimate(w13, "AIC", params)
        self.assertIn("HBM", cost.conflict)
        self.assertGreater(cost.compute_us, 0)
        self.assertGreater(min(cost.aiv_net_us), 0)
        self.assertGreater(cost.dependent_vector_us, 0)

    def test_routed_w13_never_scales_the_g0_sides(self):
        op = OpSpec("routed_gemm","g0",None,((512,3072),),("uint8",),"ND",(32,"MIX"),
                    "glm53_10t_w13_cube_ub_v2","W13","e56_moe_slot_0",1)
        plan = SchedulePlan("routed",tuple((i%32,) for i in range(96)),32,"given")
        graph = GraphIR(None,"routed",(op,),(0,)*32,tuple(range(32)),CSR.from_rows([()]*32),
                        frozenset(),plan,plan)
        cost = TileCost(11,8000,1000,0,"G0",8000,side_envelope_us=(77.560,77.602))
        scenarios = ((18,18,18,18,18,19,19), (60,40,20,8,0,0,0), (70,0,0,0,0,0,0), (0,)*7)
        for rows in scenarios:
            with self.subTest(rows=rows):
                total = 0
                ends = tuple(sum(rows[:i+1]) for i in range(len(rows)))
                projected = _route_work(graph,(cost,),(ends,),BOUNDARY)
                for (value, accesses), lane in zip(projected.values(),routed_lanes(op,rows),strict=True):
                    self.assertIsNone(value.side_envelope_us)
                    self.assertEqual(len(value.strip_services),len(lane))
                    self.assertLess(sum(s[2] for s in value.strip_services),77.560)
                    self.assertEqual(value.miss_bytes,sum(x.nbytes for x in accesses))
                    total += value.write_bytes
                self.assertEqual(total,sum(rows)*2176)

    def test_one_worker_two_requests_get_one_bandwidth_share(self):
        phys = replace(PhysicalParams(),dispatch_us=0,notify_us=0,single_bytes_per_us=1000)
        params = FrozenParams(phys,{}, {}, {}, BOUNDARY)
        impl = ImplementationSpec("two reads",1,1,1,1,1,"test",1,(0,0),(),"body",1)
        op = OpSpec("gemm","test",None,(),(),"NZ",(1,"AIC"),"test","test","",0)
        plan = SchedulePlan("two reads",((0,),)+ ((),)*95,32,"given")
        reads = [MemoryAccess(("weight",i),0,1000,"read") for i in range(2)]
        graph = GraphIR(impl,plan.fingerprint,(op,),(0,),(0,),CSR.from_rows([()]),frozenset(),
                        plan,plan,memory_accesses={0:reads})
        r = simulate(graph,plan,params,costs=(TileCost(0,2000,1000,0,"test"),))
        self.assertEqual(r.finish_us,[2.0])
        self.assertEqual(r.read_bytes,2000)

    def test_k14_isolated_chain_roundtrip(self):
        params = FrozenParams.from_payload(unseal(RESULTS / "frozen_params.json")[0])
        result = k14_roundtrip(params)
        self.assertTrue(result["pass"])
        self.assertLess(abs(result["split_body_error_us"]),1e-3)
        self.assertLess(abs(result["combine_body_error_us"]),1e-3)
        self.assertEqual(result["write_bytes"],4_734_976)

    def test_bs4_native_mapping_and_byte_conservation(self):
        audit = ProcessReadAudit("zero-shot")
        try:
            with self.assertRaises(PermissionError):
                HISTORICAL_CATALOG.read_bytes()
            local, _ = historical_structure(SplitGuard())
        finally:
            audit.finish()
        bundle, metadata = local
        impl = ImplementationSpec("native BS4",78,4,1,8,6144,"W4A4/MXFP8",257920,(0,0),(),
                                  "op0_to_last_op_without_lmhead",8)
        graph = lower(bundle,implementation=impl)
        coverage = weighted_aic_coverage(graph)
        self.assertEqual(coverage["mapped_by_family"],{"gemm":59,"grouped_gemm":150,"transport":375})
        self.assertEqual(coverage["unmapped_weighted_aic_ops"],{})
        self.assertEqual(len(graph.b8_return_tiles),75*8)
        self.assertEqual(len(metadata["native_sha256_by_rank"]),8)
        storage = _storage_write_audit(graph)
        self.assertEqual(storage["implicit_address_write_sites"],{})
        self.assertEqual(storage["unresolved_large_same_shape_outputs"],{})
        writeback, = storage["explicit_address_write_sites"]
        self.assertEqual(writeback, {
            "kernel": INDEXED_KDA_WRITEBACK, "workers": 64, "rows": 4, "active_rows": 4,
            "sites": 59, "descriptors_recorded": False, "logical_source_read_bytes_per_site": 16_777_216,
            "logical_target_write_bytes_per_site": 16_777_216, "receipt_write_bytes_per_site": 8192,
        })
        costs = [TileCost(1,op.traffic_bytes,1e6,0,"test") for op in graph.ops]
        work = _source_rank_work(graph,costs,0,BOUNDARY)
        totals = {}
        for tile,(cost,accesses) in work.items():
            oid = graph.tile_op[tile]
            totals[oid] = totals.get(oid,0)+sum(x.nbytes for x in accesses)
            self.assertEqual(cost.miss_bytes,sum(x.nbytes for x in accesses))
        for oid,(placements,byte_count) in graph.source_expert_rows.items():
            op = graph.ops[oid]
            _,n,k = op.gemm_mnk
            self.assertEqual(sum(map(sum,placements)),4*16*8)
            self.assertEqual(byte_count,n*k*17//32)
            self.assertEqual(totals[oid],op.traffic_bytes)
        for op in (op for op in graph.ops if op.name == "glm53_10t_kda_qkv64_nz_tk512"):
            self.assertEqual(op.traffic_bytes,24576*6144*33//32)
            self.assertEqual(op.flops,2*4*24576*6144)

    def test_indexed_kda_writeback_charges_active_rows_and_all_receipts(self):
        params = FrozenParams(PhysicalParams(),{}, {}, {}, BOUNDARY)
        impl = ImplementationSpec("writeback",1,4,1,1,1,"test",1,(0,0),(),"body",1)
        plan = SchedulePlan("writeback",((),)*32+tuple((i,) for i in range(64)),32,"given")
        heads = tuple(reversed(range(64)))
        invalid = [(0, 0), (1, 33), (-1, 64), (8, 96)]
        for descriptors, expected in ((invalid,0), (invalid[:2]+[(5,4096)]+invalid[3:],4_194_304),
                                      ([(i,4096*(i+1)) for i in range(4)],16_777_216)):
            for policy in ("bypass", "l2_resident"):
                with self.subTest(descriptors=descriptors, policy=policy):
                    row = {"op": INDEXED_KDA_WRITEBACK, "kernel": INDEXED_KDA_WRITEBACK,
                           "inputs": [([8,64,128,128],"float32"), ([4],"int32"), ([4],"int64")],
                           "outputs": [([4,64,8],"int32")], "indexed_writeback_rows": descriptors}
                    op = _op_spec(row,64,"AIV",{}, {},shadow_read_policy=policy)
                    accesses = _native_memory((op,),{0:range(64)},heads)
                    graph = GraphIR(impl,plan.fingerprint,(op,),(0,)*64,heads,CSR.from_rows([()]*64),
                                    frozenset(),plan,plan,memory_accesses=accesses)
                    cost = estimate(op,"AIV",params)
                    result = simulate(graph,plan,params,costs=(cost,))
                    audit = _storage_write_audit(graph)
                    site, = audit["explicit_address_write_sites"]
                    self.assertEqual(audit["implicit_address_write_sites"],{})
                    self.assertEqual(site["logical_source_read_bytes_per_site"],expected)
                    self.assertEqual(site["logical_target_write_bytes_per_site"],expected)
                    self.assertEqual(site["receipt_write_bytes_per_site"],8192)
                    self.assertEqual(cost.logical_bytes*64,expected)
                    self.assertEqual(cost.write_bytes*64,expected+8192)
                    self.assertEqual(result.read_bytes,expected if policy == "bypass" else 0)
                    self.assertEqual(result.write_bytes,expected+8192)
                    if expected == 4_194_304:
                        read, write, *_ = accesses[0]
                        self.assertEqual(read.offset,(5*64+63)*65_536)
                        self.assertEqual((write.tensor_id,write.offset),(("kda_target_va",4096),63*65_536))

    def test_all_frozen_trees_reject_writes(self):
        for root in FROZEN_RESULT_TREES:
            with self.assertRaises(PermissionError):
                ensure_writable(root/"nested"/"test.json")

    def test_c8_indexer_write_scope_is_invariant_to_cache_pages(self):
        params = FrozenParams(PhysicalParams(),{}, {}, {}, BOUNDARY)
        impl = ImplementationSpec("storage",1,4,1,1,1,"test",1,(0,0),(),"body",1)
        plan = SchedulePlan("storage",((),)*32+((0,),(1,),(2,),(3,))+((),)*60,32,"given")
        name = "glm53_c8_indexer_quant_batched"

        def simulate_case(pages, phases):
            cache = [[[pages,32,1,128],"torch.float8_e4m3fn"],
                     [[pages,32,1,1],"torch.float32"], [[pages,4,256],"torch.float32"]]
            op = _op_spec({"op":name,"kernel":name,"inputs":[[[4,32,128],"torch.bfloat16"]]*8+cache,
                           "outputs":[[[4,1,32,128],"torch.float8_e4m3fn"],
                                      [[4,1,32],"torch.float32"]]+cache,
                           "cache_write_phases":phases},4,"AIV",{}, {})
            graph = GraphIR(impl,plan.fingerprint,(op,),(0,)*4,tuple(range(4)),CSR.from_rows([()]*4),
                            frozenset(),plan,plan)
            cost = estimate(op,"AIV",params)
            result = simulate(graph,plan,params,costs=(cost,))
            self.assertEqual(op.inplace_outputs,(2,3,4))
            return cost, result

        for phase,per_row in (("padding",4224),("tail",5248),("pool",4356)):
            with self.subTest(phase=phase):
                a, first = simulate_case(16,[phase]*4)
                b, bigger = simulate_case(64,[phase]*4)
                self.assertEqual((a.write_bytes,b.write_bytes),(per_row,per_row))
                self.assertEqual(first.write_bytes,bigger.write_bytes)
                self.assertEqual(first.finish_us,bigger.finish_us)
        mixed, result = simulate_case(16,["padding","pool","tail","padding"])
        self.assertEqual(mixed.write_bytes_by_tile,(4224,4356,5248,4224))
        self.assertEqual(result.write_bytes,sum(mixed.write_bytes_by_tile))

    def test_w13_same_worker_same_weight_pays_both_cube_strips(self):
        params = FrozenParams(replace(PhysicalParams(),dispatch_us=0,notify_us=0,single_bytes_per_us=1000),
                              {}, {}, {}, BOUNDARY)
        impl = ImplementationSpec("strip",1,4,1,1,1,"test",1,(0,0),(),"body",1)
        lanes = tuple((0,) if i in (0,32,33) else () for i in range(96))
        plan = SchedulePlan("strip",lanes,32,"given")
        op = OpSpec("routed_gemm","strip",None,(),(),"NZ",(1,"MIX"),"w13","w13","test",0)
        weight = MemoryAccess(("weight",),0,100_000,"read")
        cost = TileCost(20,100_000,1000,0,"test",strip_services=((weight.region,10,.1,.1),)*2)
        graph = GraphIR(impl,plan.fingerprint,(op,),(0,),(0,),CSR.from_rows([()]),frozenset(),plan,plan,
                        memory_accesses={0:(weight,)})
        result = simulate(graph,plan,params,costs=(cost,))
        self.assertEqual(result.read_bytes,100_000)
        self.assertGreaterEqual(result.finish_us[0],110.0)
        self.assertAlmostEqual(result.finish_us[0],110.5987562112089,places=9)

    def test_return_wait_releases_before_downstream_bus_work(self):
        impl = ImplementationSpec("test",1,1,1,2,1,"test",1,(0,0),(),"end",2)
        lanes = [(0,)] + [()] * 31 + [(1,), (2,), (3,)] + [()] * 61
        plan = SchedulePlan("test",tuple(lanes),32,"given")
        op = OpSpec("vector","test",None,(),(),"ND",(1,"AIV"),"test","test","l",0)
        graph = GraphIR(impl,"test",(op,op,op),(0,1,1,2),(0,0,1,0),
                        CSR.from_rows(((1,2),(3,),(3,),())),frozenset(),plan,plan,
                        b8_return_tiles={1:(0,(1,2)),2:(1,(1,2))})
        params = FrozenParams(PhysicalParams(),{}, {}, {}, BOUNDARY)
        def cost(us, nbytes=0):
            return TileCost(us,nbytes,1e6,0,"test")
        with patch("mk_sim.v6.engine._route_work", side_effect=lambda g,c,rows,b: {0:(cost(rows),())}):
            timelines, waits = _coupled_timelines(graph,compile_schedule(graph,plan),
                                          (cost(1),cost(2),cost(0,1e6)),params,
                                          {"per_rank_layer_groups":{"0":2,"1":30}})
        a,b = (row[0] for row in timelines)
        self.assertLess(a[0][2], b[0][1])
        self.assertEqual(a[1][2], b[1][1])
        self.assertGreaterEqual(a[0][3], a[2][2])
        self.assertEqual([row[1] for row in timelines], [1e6,1e6])
        self.assertEqual(waits, {"return_pairs": 1, "return_peer_wait_us": 28.0})

    def test_split_blocks_before_reading(self):
        guard = SplitGuard()
        with patch.object(Path, "read_bytes", side_effect=AssertionError("unexpected file open")):
            for path in ("capture/tile-profile.csv", "capture/plan-summary.json",
                         "diag/summary.json", "measure/summary.json",
                         "capture/../w8-owner.plan"):
                with self.subTest(path=path), self.assertRaises(PermissionError):
                    guard.static(Path(path))
        self.assertEqual(guard.holdout_timing_reads, 0)
        self.assertEqual(guard.blocked_holdout_requests, 5)
        self.assertEqual(guard.reads, {})

    def test_process_audit_blocks_unmediated_file_open(self):
        audit = ProcessReadAudit("predict")
        path = PULLED / "p6-nuclear-20261211/capture/plan-summary.json"
        try:
            with self.assertRaises(PermissionError):
                path.read_bytes()
            with self.assertRaises(PermissionError):
                (FROZEN_WAVE2 / "wave2_initial_score.json").read_bytes()
        finally:
            receipt = audit.finish()
        self.assertEqual(receipt["holdout_timing_reads"], 0)
        self.assertEqual(len(receipt["blocked_read_attempts"]), 2)
        self.assertFalse(receipt["read_open_counts"])

    def test_seal_detects_tampering(self):
        path = RESULTS / "frozen.json"
        with patch("mk_sim.v6.evidence.write_json") as writer:
            checksum = seal(path, {"dispatch_us": 0.37})
            _, receipt = writer.call_args.args
        self.assertEqual(receipt["sha256"], checksum)
        with patch.object(Path, "read_bytes", return_value=json.dumps(receipt).encode()):
            self.assertEqual(unseal(path)[1], checksum)
        receipt["payload"]["dispatch_us"] = 0.38
        with patch.object(Path, "read_bytes", return_value=json.dumps(receipt).encode()):
            with self.assertRaisesRegex(ValueError, "SHA256"):
                unseal(path)

    def test_physical_guard_preserves_prediction(self):
        result = check_bounds(7.0, 8.0, compatible=True)
        self.assertEqual(result["status"], "BOUND_VIOLATION")
        self.assertEqual(result["raw_prediction_ms"], 7.0)
        self.assertEqual(result["residual_ms"], -1.0)
        self.assertEqual(check_bounds(7.0, 8.0, compatible=False)["status"], "UNPAIRED")
        self.assertEqual(check_bounds(8.0, 8.0, compatible=True)["status"], "PASS")

    def test_track1_certificate_reader_stops_before_observations(self):
        def lines():
            yield from ('{\n', '  "hardware": {"HBM": 4},\n', '  "inventory": {},\n',
                        '  "theory": {"tiers": {}},\n', '  "observations": {\n')
            raise AssertionError("unexpected read of Track 1 observations")

        with patch.object(Path, "open", return_value=nullcontext(lines())):
            self.assertEqual(_track1_certificate(Path("unused.json")),
                             {"hardware": {"HBM":4}, "theory":{"tiers":{}}})

    def test_increment_and_accuracy_thresholds(self):
        truth = dict(zip(VERSIONS, (29.0, 27.0, 26.0, 25.0), strict=True))

        def plan(ms):
            return {"L1": {"U_pooled_ms": ms}}

        predictions = {key: {"given_plan": plan(time), "stock_plan": plan(time+0.3)}
                       for key, time in truth.items()}
        passed = evaluate(predictions, truth)
        self.assertTrue(passed["gap_gate"])
        self.assertTrue(passed["direction_gate"])
        self.assertTrue(passed["increment_gate"])
        predictions["P9-B"]["given_plan"] = plan(27.0)
        rejected = evaluate(predictions, truth)
        self.assertFalse(rejected["gap_gate"])
        self.assertFalse(rejected["direction_gate"])
        self.assertFalse(rejected["increment_gate"])

    def test_working_set_requires_identity_and_evicts(self):
        cache = WorkingSet(128)
        self.assertEqual(cache.access("A", 64), 64)
        self.assertEqual(cache.access("A", 64), 0)
        self.assertEqual(cache.access(None, 64), 64)
        self.assertEqual(cache.access("B", 96), 96)
        self.assertEqual(cache.access("A", 64), 64)
        self.assertEqual(cache.hits, 1)

    def test_zero_shot_source_geometry(self):
        g52, g53 = lower_glm52(), lower_glm53_45l()
        for graph in (g52, g53, lower_zhiyuan(), lower_zhiyuan(draft=True)):
            with self.subTest(workload=graph.impl.workload):
                self.assertIsInstance(graph, GraphIR)
                compile_schedule(graph, graph.given_plan)
        self.assertEqual((g52.impl.layers, g52.impl.rows, g52.impl.tp, g52.impl.ep), (78, 8, 8, 1))
        self.assertEqual(g52.impl.kv_pages, (1064, 128))
        self.assertEqual(sum(x.family == "indexer_share_publish" for x in g52.ops), 21)
        self.assertEqual(sum(x.family == "indexer_share_reuse" for x in g52.ops), 57)
        self.assertEqual(sum(x.family == "tp" for x in g52.ops), 156)
        self.assertEqual((g53.impl.layers, g53.impl.rows, g53.impl.tp, g53.impl.ep), (45, 1, 8, 8))
        self.assertEqual(sum(x.name == "kda_recurrent" for x in g53.ops), 34)
        self.assertEqual(sum(x.name == "sparse_attention" for x in g53.ops), 11)
        self.assertEqual(sum(x.family == "tp" for x in g53.ops), 90)
        self.assertEqual(sum(x.name == "expert_gate_up" for x in g53.ops), 42)
        self.assertTrue(all(op.dtype == ("float4_e2m1", "float4_e2m1", "bfloat16")
                            and op.accumulator_dtype == "float32"
                            for op in g53.ops if op.family == "grouped_gemm"))
        self.assertEqual(sum(op.tiling[0] for op in g52.ops if op.family in ("tp", "tp_phase")), 9984)
        self.assertEqual(sum(op.name == "mhc_splitk_project" for op in g53.ops), 90)
        self.assertEqual(sum(op.name == "mhc_post" for op in g53.ops), 90)
        self.assertEqual(sum(op.name == "paged_li" for op in g53.ops), 11)
        self.assertTrue(g52.counter_wakes and g53.counter_wakes)
        for steps in (1,3,7):
            draft = lower_zhiyuan(draft=True, steps=steps)
            self.assertEqual(sum(op.name == "draft_token_hidden_state_update" for op in draft.ops), steps)

    def test_p9b_lowers_same_owners_for_a2(self):
        guard = SplitGuard()
        graph = lower(load_bundle("P9-B", guard))
        plan, moves = _a2(graph)
        self.assertEqual(len(moves), 304)
        self.assertEqual(len({graph.ops[graph.tile_op[tile]].layer for tile, _, _ in moves}), 19)
        self.assertEqual(sum(distance == 1 for _, _, distance in moves), 224)
        self.assertEqual(graph.given_plan.owners(len(graph.tile_op)), plan.owners(len(graph.tile_op)))
        compile_schedule(graph, plan)
        self.assertEqual(guard.holdout_timing_reads, 0)


class ArchiveAcceptanceTests(unittest.TestCase):
    def test_static_and_freeze_receipts(self):
        audit = read("static_audit.json")
        for version, (_, _, nodes, queue, mix, plan_hash) in VERSIONS.items():
            with self.subTest(version=version):
                row = audit[version]
                self.assertEqual((row["nodes"], row["queue_entries"], row["mix_tiles"], row["plan_sha256"]),
                                 (nodes, queue, mix, plan_hash))
                self.assertEqual(row["queue_entries"], row["physical_tiles"] + 2*row["mix_tiles"])
        self.assertEqual(read("MANIFEST.json")["holdout_timing_reads"], 0)
        payload, params_hash = unseal(RESULTS / "frozen_params.json")
        predictions, _ = unseal(RESULTS / "holdout_predictions.json")
        self.assertEqual(predictions["holdout_timing_reads"], 0)
        self.assertEqual(predictions["params_sha256"], params_hash)
        self.assertEqual(payload["physical"].keys(), asdict(PhysicalParams()).keys())
        self.assertLessEqual(len(payload["physical"]), 12)
        self.assertTrue(all("wave8a-evidence/summary.json" not in row
                            for row in payload["provenance"]["training_evidence"]))
        anchors = payload["anchors"]
        for stage in ("qkv", "kda_o", "c8_o"):
            self.assertGreater(anchors[f"k8_{stage}_stock"]["value"], anchors[f"k8_{stage}"]["value"])
            self.assertLess(anchors[f"k8_{stage}_paired"]["value"], 0)
        for row in payload["provenance"]["G1_route_windows"]:
            self.assertEqual(len(row["per_rank_layer_groups"]), 8)

    def test_wave7_eight_rank_replay(self):
        replay = read("wave7_replay.json")
        self.assertEqual(replay["params_sha256"], unseal(RESULTS / "frozen_params.json")[1])
        self.assertEqual([row["rank"] for row in replay["ranks"]], list(range(8)))
        for row in replay["ranks"]:
            self.assertEqual(row["occurrences"], 78292)
            self.assertLessEqual(abs(row["gap_pct"]), 5.0)

    def test_forward_gates_and_zero_shot_hash(self):
        result = score(RESULTS / "frozen_params.json", RESULTS / "holdout_predictions.json")
        committed = read("holdout_score.json")
        self.assertEqual(result["versions"], committed["versions"])
        self.assertEqual(result["gap_gate"], all(abs(row["signed_gap_pct"]) <= 5.0
                                                for row in result["versions"].values()))
        self.assertEqual(result["direction_gate"], all(row["direction_ok"] for row in result["increments"]))
        self.assertEqual(result["increment_gate"], all(row["delta_ok"] for row in result["increments"]))
        self.assertEqual(result["passed"], all(result[k] for k in
                         ("gap_gate", "direction_gate", "increment_gate", "physical_gate")))
        self.assertEqual(read("zero_shot_score.json")["params_sha256"], result["params_sha256"])
        self.assertEqual(unseal(RESULTS / "zero_shot_predictions.json")[0]["params_sha256"], result["params_sha256"])
        self.assertFalse(read("zero_shot_score.json")["workloads"]["GLM-5.2"][
            "conditional_tail_replay"]["applies_to_zero_shot_score"])
        for row in unseal(RESULTS / "zero_shot_predictions.json")[0]["workloads"].values():
            self.assertTrue(row["op_inventory"] and row["counter_edges"])
            self.assertGreaterEqual(row["physical_lane_occurrences"], row["logical_tiles"])
            self.assertEqual(row["unknown_operator_families"], [])

    def test_wave2_process_isolation_and_memory(self):
        histories = [read(f"{stage}_read_audit.json") for stage in ("fit", "predict", "score")]
        self.assertEqual(len({row["pid"] for row in histories}), 3)
        for row in histories:
            self.assertEqual(row["holdout_timing_reads"], 0)
            self.assertEqual(row["blocked_read_attempts"], [])
            self.assertTrue(row["read_open_counts"])
            for path in row["read_open_counts"]:
                if any(stem in path for stem, *_ in VERSIONS.values()):
                    self.assertFalse(path.endswith(("tile-profile.csv","plan-summary.json","summary.json")))
        self.assertEqual(digest((FROZEN_WAVE2 / "wave1_holdout_predictions.json").read_bytes()),
                         "0cd1c673b5eb6546c88530ec41bfdd3f7d70328a73372ccdc52aa816f447f873")
        given = unseal(RESULTS/"holdout_predictions.json")[0]["versions"]
        for row in given.values():
            l1 = row["given_plan"]["L1"]
            self.assertGreater(l1["L2_hit_requests"], 0)
            self.assertGreater(l1["HBM_read_bytes"], 0)
            self.assertGreater(l1["HBM_write_bytes"], 0)
            self.assertEqual(len(l1["routing_windows"]), 4)
            self.assertTrue(all(len(w["rank_ms"]) == 8 for w in l1["routing_windows"]))

    def test_optimizer_exports_and_controls(self):
        result = read("optimization.json")
        rows = {row["candidate"]: row for row in result["candidates"]}
        self.assertLessEqual(result["elapsed_s"], 120)
        a2 = rows["A2+"]
        self.assertEqual(a2["explicit_moves"], 304)
        self.assertEqual(len(a2["aiv_readiness"]), 608)
        self.assertEqual(a2["aiv_check_count"], 149)
        self.assertEqual(a2["validated_ranks"], list(range(8)))
        self.assertEqual(set(a2["audit"].values()), {"PASS"})
        self.assertEqual(len(a2["audit"]), 6)
        self.assertEqual(digest((RESULTS / "candidate_p9b_a2_plus.plan").read_bytes()), a2["plan_sha256"])
        self.assertEqual(result["negative_controls"]["outcomes"]["A2+"], "REGRESSION")
        self.assertEqual(result["negative_controls"]["outcomes"]["B"], "REGRESSION")
        for name, filename, expected, count in (
            ("S0-A", "candidate_p9b_s0a.plan", "9e7462c8b22f2820bffcc14eed8d3160916ad2d8b47cae1f6a0383f90d633029", 84),
            ("S0-B", "candidate_p9b_s0b.plan", "c00df96fd2b5efd0a803faa6428287f3b738ea201e625f5933efeb42de677db4", 161),
        ):
            row = rows[name]
            self.assertEqual(digest((RESULTS/filename).read_bytes()), expected)
            self.assertEqual(row["plan_sha256"], expected)
            self.assertEqual(row["validated_ranks"], list(range(8)))
            self.assertEqual(row["explicit_moves"], count)
            self.assertEqual(len(row["diff"]), 252 if name == "S0-A" else 322)
            self.assertEqual(row["changed_layers"], 11 if name == "S0-A" else 19)
            self.assertEqual(row["rank_contract"]["compatible_tiers"], ["A_semantic", "A_partition"])
            self.assertEqual(row["L1_delta_us"], result["s0_diagnostics"]["L1_delta_us"][name])
        for control in ("B", "C"):
            self.assertEqual(rows[control]["status"], "SIMULATED")
            if abs(rows[control]["L1_delta_us"]) <= 1:
                self.assertEqual(result["negative_controls"]["outcomes"][control], "NEAR_ZERO")
            self.assertNotEqual(result["best"], control)
        if result["best"]:
            best = rows[result["best"]]
            self.assertLess(best["L1_delta_us"], -1)
            self.assertEqual(best["rank_contract"]["status"], "PASS")
            self.assertEqual(digest((RESULTS / "candidate_p9b_best.plan").read_bytes()), best["plan_sha256"])
        manifest = read("MANIFEST.json")
        self.assertEqual(manifest["frozen_plan_sha256"], S0_HASHES)
        self.assertEqual(manifest["exported_plan_sha256"], S0_HASHES)
        self.assertTrue(manifest["gates"]["s0_candidate_integrity"])
        self.assertEqual(manifest["s0_diagnostics"], result["s0_diagnostics"])

    def test_binding_checks_independent_audit_and_live_source(self):
        result = read("holdout_score.json")
        self.assertEqual(result["v6_sha256"], simulator_sha256())
        self.assertEqual(result["audit_sha256"], digest((RESULTS/"predict_read_audit.json").read_bytes()))
        self.assertTrue(all(7 < row["lower_ms"] < 8 for row in result["physical_guards"].values()))
        for version in ("P6", "P7-B", "P8-B"):
            self.assertGreater(result["physical_guards"][version]["lower_ms"], 7.8)
        with patch("mk_sim.v6.validation.simulator_sha256", return_value="changed"), self.assertRaises(ValueError):
            score(RESULTS/"frozen_params.json", RESULTS/"holdout_predictions.json")
        read_bytes = Path.read_bytes
        def changed(path):
            data = read_bytes(path)
            return data+b" " if path.name == "predict_read_audit.json" else data
        with patch.object(Path, "read_bytes", changed), self.assertRaises(ValueError):
            score(RESULTS/"frozen_params.json", RESULTS/"holdout_predictions.json")
        zpath = RESULTS/"zero_shot_predictions.json"
        zero, checksum = _verified_prediction(RESULTS/"frozen_params.json",zpath,zero_shot=True)
        previous_zero, _ = unseal(FROZEN_WAVE23/zpath.name)
        last, _ = unseal(FROZEN_WAVE24/zpath.name)
        self.assertEqual(last["workloads"],previous_zero["workloads"])
        self.assertEqual(set(zero["workloads"]),set(last["workloads"]))
        for name, row in zero["workloads"].items():
            for field in ("layers", "rows", "tp", "ep"):
                self.assertEqual(row["implementation"][field],last["workloads"][name]["implementation"][field])
            expected = ("MK_AICore_event_envelope" if name == "GLM-5.3 Flash 45L 118"
                        else last["workloads"][name]["implementation"]["endpoint"])
            self.assertEqual(row["implementation"]["endpoint"],expected)
            self.assertIn("comparison",row)
            self.assertIn("U_f_us",row["L1"])
            self.assertIn("V_f_us",row["L1"])
        self.assertEqual(read("zero_shot_score.json")["prediction_sha256"],checksum)
        for path in ("holdout_predictions.json",zpath.name):
            raw = (RESULTS/path).read_text(encoding="utf-8")
            self.assertNotIn('"simulate_ms"',raw)
            self.assertNotIn('"single_rank_simulate_ms"',raw)
        self.assertTrue(read("runtime_profile.json")["predict"])
        self.assertNotIn("label",zero["Z-Structure"])
        storage = zero["Z-Structure"]["static"]["storage_write_audit"]
        cache, = (row for row in storage["inplace_sites"] if row["kernel"] == "glm53_c8_indexer_quant_batched")
        self.assertEqual((cache["sites"],cache["logical_total_write_bytes_per_site"]),(19,20_992))
        self.assertEqual(storage["unresolved_large_same_shape_outputs"],{})
        self.assertEqual(storage["implicit_address_write_sites"],{})
        writeback, = storage["explicit_address_write_sites"]
        self.assertEqual((writeback["sites"],writeback["active_rows"]),(59,4))
        scenarios = zero["Z-Structure"]["indexed_kda_writeback_scenarios"]
        self.assertEqual(scenarios["default"],"target_write_only")
        resident = scenarios["target_write_only"]["L1"]
        cold = scenarios["cold_read_plus_target_write"]["L1"]
        self.assertEqual(zero["Z-Structure"]["L1"],resident)
        self.assertEqual(cold["HBM_write_bytes"],resident["HBM_write_bytes"])
        self.assertEqual(cold["HBM_read_bytes"]-resident["HBM_read_bytes"],989_855_744)
        for row in read("static_audit.json").values():
            audited = row["storage_write_audit"]
            self.assertEqual(audited["unresolved_large_same_shape_outputs"],{})
            retain, = (entry for entry in audited["inplace_sites"]
                       if entry["kernel"] == "glm53_10t_c8_indexer_quant_retain_w8")
            self.assertEqual(retain["logical_aliased_write_bytes_per_site"],3072)
        self.assertFalse(any(path.endswith(TRACK1_FILES[-1].name)
                             for path in read("fit_read_audit.json")["read_open_counts"]))
        calibration = read("calibration_check.json")
        self.assertTrue(calibration["k14_isolated"]["pass"])
        self.assertLess(abs(calibration["signed_gap_pct"]),5.0)
        self.assertLess(calibration["wave7_replay_max_abs_gap_pct"],5.0)


if __name__ == "__main__":
    unittest.main()
