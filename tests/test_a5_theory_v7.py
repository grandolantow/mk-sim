"""Local, deterministic Track 1 v7 acceptance. Does not run a kernel or write a fixture."""
import csv
import json
import sys
import tarfile
import unittest
from dataclasses import replace
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mk_sim.a5_theory_v7 import certificate, operator_catalog as ops, p9b_proofs as p9
from mk_sim.a5_theory_v7 import solver as s, sram_paths as mem, vector_isa as vf
from mk_sim.a5_theory_v7.certificate import OUT, REPORT, build_certificate
from mk_sim.a5_theory_v7.evidence import HARD, PATH, SKU, KIB, TERA, Capacity, canonical, digest, fmt, sha
from mk_sim.a5_theory_v7.report import render
from mk_sim.a5_theory_v7.sku_registry import MODES, REGISTRY, UNKNOWN, link

DT = REGISTRY["DT32"]
PR = REGISTRY["PR32"]
A3 = REGISTRY["A3"]
B = mem.Buffer
E = s.Event


@lru_cache(maxsize=1)
def cert():
    return build_certificate()


class Hardware(unittest.TestCase):
    def test_dt32_exact(self):
        for mode, value in (("BF16", "432.5376"), ("FP16", "432.5376"), ("MXFP8", "865.0752"),
                            ("FP8", "865.0752"), ("MXFP4", "1730.1504"), ("TF32", "216.2688")):
            self.assertEqual(DT.peak("CUBE_"+mode), F(value)*TERA)

    def test_all_variants(self):
        for key, expected in zip(("DT36","DT32","DT28","PR32","PR28"),
                                 ("486.6048","432.5376","378.4704","432.5376","378.4704")):
            sku = REGISTRY[key]
            self.assertEqual(sku.peak("CUBE_BF16"), F(expected)*TERA)
            self.assertEqual(sku.aiv, 2*sku.aic)
        self.assertEqual(A3.logical_domains, 2)
        self.assertEqual(REGISTRY["A2"].peak("CUBE_BF16"), F("353.8944")*TERA)
        self.assertEqual(A3.metrics()["ideal_balanced_all_domains"]["bf16_tflops"], 752)

    def test_ridges_and_critical_m(self):
        for key in ("PR32", "PR28"):
            a = REGISTRY[key].metrics()
            self.assertEqual(a["ridge_flop_per_B"]["CUBE_BF16"], F("270.336"))
            self.assertEqual(a["weight_only_critical_M"]["MXFP4"], F("287.232"))
        self.assertEqual(DT.metrics()["weight_only_critical_M"]["MXFP8"], F("111.5136"))

    def test_reject_wrong_sku_and_aggregate(self):
        for sku in (DT, PR):
            for x in (487, F("487.424"), 486):
                with self.assertRaises(ValueError):
                    sku.validate_peak("CUBE_BF16", x*TERA)
        with self.assertRaises(ValueError):
            DT.validate_peak("CUBE_BF16", DT.peak("CUBE_BF16"), pool="Cube+Vector")
        with self.assertRaises(ValueError):
            replace(PR, aic=36).peak("CUBE_BF16")

    def test_precision_modes(self):
        self.assertEqual(len(MODES), 8)
        self.assertIsNone(DT.peak("CUBE_FP32_HF32_ENABLED"))
        self.assertIsNone(DT.peak("CUBE_FP32_STRICT"))
        with self.assertRaises(ValueError):
            DT.peak("CUBE_FP32")

    def test_old_generation_native_mx_rejected(self):
        for key in ("A3", "A2", "800I-A3", "800I-A2"):
            with self.assertRaises(ValueError):
                s.solve(REGISTRY[key], ops.dense(8, 64, 32, "MXFP4"))

    def test_si_and_binary_units(self):
        self.assertEqual(DT.peak("HBM"), 4*10**12)
        self.assertEqual(mem.budget(DT, "UB"), 248*1024)
        self.assertNotEqual(96*10**9, 96*1024**3)
        self.assertEqual(DT.memory_gb_options, (144,96))
        self.assertEqual(PR.l2_mib*2**20, 134217728)

    def test_workload_migration(self):
        samples = ops.workloads(REGISTRY)
        self.assertEqual(len(samples), 7)
        self.assertEqual(samples[0]["times_us"]["PR32"]/samples[0]["times_us"]["DT32"], F(5,2))
        self.assertEqual(samples[-1]["times_us"]["PR32"], samples[-1]["times_us"]["DT32"])
        self.assertEqual(samples[3]["intensity"], F("122.88"))
        self.assertEqual(samples[3]["dominant"]["DT32"], ["shared_Cube"])
        self.assertEqual(samples[3]["dominant"]["PR32"], ["HBM"])
        self.assertEqual(samples[5]["dominant"]["PR28"], ["shared_Cube"])


class EvidenceGates(unittest.TestCase):
    def test_diagnostic_values_are_isolated(self):
        original = cert()
        diag = original["hardware_references"]["diagnostics_only"]
        self.assertFalse(diag["admitted"])
        self.assertEqual(diag["fitted"]["alpha"], F("0.3"))
        self.assertEqual(diag["fitted"]["launch_floor_us"], F("1.6"))
        with patch.object(certificate, "excluded_diagnostics", return_value={"alpha":10**12}):
            altered = build_certificate()
        self.assertNotEqual(original["hardware_references"], altered["hardware_references"])
        for key in ("proof_digest", "proof_classes", "workloads", "operators", "p9b"):
            self.assertEqual(original[key], altered[key])
        for grade in ("M", "E", "U"):
            with self.assertRaises(ValueError):
                E("observed_bytes", "HBM", 10**10, "B", grade=grade)

    def test_measured_rate_cannot_be_proven_by_bool(self):
        for grade in ("M", "E", "D", "A"):
            for proof in (HARD, PATH, SKU):
                cap = Capacity("DT32","HBM",1500*10**9,"B/s",grade,"benchmark","PROVEN_UPPER")
                with self.assertRaises(ValueError):
                    cap.rate(proof, "DT32","HBM","B/s")

    def test_unknown_and_invalid_grade(self):
        with self.assertRaises(ValueError):
            replace(DT.rate("HBM"), grade="MEASURED")
        for name in UNKNOWN:
            self.assertIsNone(DT.peak(name))

    def test_clock_not_hard_ceiling(self):
        cap = DT.rate("CUBE_FP16")
        with self.assertRaises(ValueError):
            cap.rate(HARD, "DT32","CUBE_FP16","FLOP/s")
        self.assertFalse(cert()["p9b"]["devices"]["absolute_clock_verified"])
        self.assertIsNone(cert()["proof_classes"][HARD]["lower_ns"])

    def test_forged_and_mismatched_rate(self):
        for cap in (PR.rate("HBM"), replace(DT.rate("HBM"), unit="GB/s"),
                    replace(DT.rate("HBM"), amount_si=10**14)):
            with self.assertRaises(ValueError):
                s.time_ns(1024,cap,DT,"HBM","B/s")
        with self.assertRaises(ValueError):
            link(PR,350)

    def test_empirical_overrides_never_priced(self):
        base = ops.dense(8, 6144, 6144)
        original = s.solve(DT, base)
        for name in ("alpha", "launch_floor", "host_overhead", "llmsim_ratio", "profiling_us"):
            r = s.solve(DT, base+[E(name, name, 10**30, "diagnostic")])
            self.assertEqual(r["lower_ns"], original["lower_ns"])
            self.assertEqual(r["resources_ns"], original["resources_ns"])
            self.assertCountEqual(r["unknown"], original["unknown"] +
                                  [f"{name}: {10**30} diagnostic / P[{name}]"])

    def test_profile_x100_not_in_proof(self):
        p = cert()["p9b"]
        with patch.object(p9.frozen, "load_p9b_profile_observations", side_effect=AssertionError):
            key = p["observation"]["plan_sha256"]
            before = digest(p["tiers"])
            for factor in (1,100):
                s.compare(factor*p["observation"]["ms"],p["tiers"]["A_ABI"]["lower_ms"],key,key)
                fresh = p9.graph_proof(p["identity"],p["weights"],p["compute"],p["network"]["350"],p["k17"]["350"])
                self.assertEqual(digest(fresh),before)

    def test_mixed_unknown_preserves_relaxation(self):
        work = [E("load","MTE2",128,"B")]
        self.assertIsNone(s.solve(DT,work)["lower_ns"])
        out = s.solve(DT,work+[E("w","HBM",4000,"B")])
        self.assertEqual(out["lower_ns"],1)
        self.assertEqual(len(out["unknown"]),1)


class StorageAndRoutes(unittest.TestCase):
    def test_user_ub_boundary(self):
        b = B("UB",0,"x",0,1,253952)
        self.assertEqual(mem.validate(DT,[b])["UB/0"]["margin_B"],0)
        with self.assertRaises(ValueError):
            mem.validate(DT,[replace(b,size=253953)])

    def test_aiv_independence(self):
        buffers = [B("UB",i,"x",0,2,200000) for i in (0,1)]
        self.assertEqual(len(mem.validate(DT,buffers)),2)
        with self.assertRaises(ValueError):
            mem.validate(DT,[replace(buffers[0],size=260000),replace(buffers[1],size=1)])

    def test_sram_plans(self):
        plans = mem.cases(REGISTRY)["plans"]
        self.assertEqual(plans["W13_K1"]["margin_B"],49664)
        self.assertEqual(plans["K12_DS16"]["high_water_B"],169856)
        self.assertEqual(plans["K12_SD"]["high_water_B"],156032)
        self.assertEqual(plans["K17_A3"]["status"],"INFEASIBLE_PLAN")
        with self.assertRaises(ValueError):
            mem.validate(A3,[B("L0C",0,"x",0,1,180224)])
        with self.assertRaises(ValueError):
            mem.k12_bytes(17)

    def test_special_buffers(self):
        for level,size in (("BT",4),("FB0",4),("FB1",2),("L0A",64),("L0B",64),("L1",512)):
            self.assertEqual(mem.budget(DT,level),size*KIB)
        self.assertEqual(mem.validate(DT,[B("SSBuffer",0,"msg",0,1,32)])["SSBuffer/0"]["status"],"SYMBOLIC_ONLY")

    def test_simt(self):
        for kib,expect in ((32,221184),(64,188416),(128,122880)):
            self.assertEqual(mem.budget(DT,"UB",kib),expect)
        with self.assertRaises(ValueError):
            mem.validate(DT,[B("UB",0,"a",1,3,221185)],simt_cores=(0,))
        for k in (8,16,256):
            with self.assertRaises(ValueError):
                mem.budget(DT,"UB",k)
        self.assertEqual([mem.simt_registers(n) for n in (256,257,513,1025)], [127,64,32,16])

    def test_illegal_and_cv_paths(self):
        for route in ("GM->L0A","GM->L0B","L1->GM","UB->GM:ND"):
            with self.assertRaises(ValueError):
                mem.path(DT,route)
        self.assertEqual(mem.path(DT,"L0C->UB"),"FixPipe")
        self.assertEqual(mem.path(DT,"UB->L1"),"MTE3")
        self.assertEqual(mem.path(DT,"L1->UB"),"MTE1")
        self.assertEqual(mem.path(DT,"GM->UB:ND"),"NDDMA")
        with self.assertRaises(ValueError):
            mem.path(A3,"GM->L1","MXFP4")

    def test_bufferid_and_last_consumer(self):
        b = B("UB",1,"id",0,3,128)
        mem.validate(DT,[b,replace(b,start=3,end=4)])
        for other in (replace(b,offset=256),replace(b,buffer_id="other",offset=96),
                      replace(b,start=3,end=4,last_consumer=4),replace(b,offset=7)):
            with self.assertRaises(ValueError):
                mem.validate(DT,[b,other])


class VectorAndOperators(unittest.TestCase):
    def test_all_documented_rates_against_csv(self):
        with vf.FIXTURE.open(encoding="utf8") as stream:
            rows = list(csv.DictReader(line for line in stream if not line.startswith("#")))
        self.assertEqual(len(rows),300)
        for r in rows:
            rate = vf.lookup(r["op"],r["src_dtype"],r["dst_dtype"])
            self.assertEqual(rate.slots,int(r["issue_slots"]))
            self.assertEqual(rate.elements_per_cycle,F(r["elements_per_cycle_single_instruction"]))

    def test_issue_and_width(self):
        for name,dtype,elems,slots in (("Add","fp16",128,2),("Exp","fp32",16,2),("Div","fp32",16,2),
                    ("ReduceMax","fp32",64,1),("ReduceSum","fp32",64,1),("Gather","fp32",32,1),
                    ("StoreAlign","fp16",128,1)):
            rate = vf.lookup(name,dtype)
            self.assertEqual((rate.elements_per_cycle,rate.slots),(elems,slots))
        self.assertEqual(vf.lookup("Cast","fp32","bf16").width_B,4)
        self.assertEqual(vf.lookup("LoadAlign","fp16",mode="strided").slots,1)

    def test_unlisted_modes_and_dtypes(self):
        self.assertIsNone(vf.lookup("LoadAlign","fp16",mode="DIST_DS_B16"))
        self.assertIsNone(vf.lookup("Duplicate","fp32",mode="tensor"))
        self.assertIsNone(vf.lookup("Exp","bf16"))
        self.assertIsNone(vf.lookup("SoftwareApproximation","fp16"))

    def test_ports(self):
        self.assertEqual(vf.port_cycles(2,0,2),1)
        self.assertEqual(vf.port_cycles(1,1,1),1)
        self.assertEqual(vf.port_cycles(0,2,0),2)
        self.assertEqual(vf.port_cycles(0,0,3),2)
        self.assertEqual(vf.port_cycles(65,64,128,64),2)

    def test_latency_not_inferred_from_issue(self):
        events = [E("x","VF/Exp/fp32",2048,"elements"),E("y","VF/Div/fp32",2048,"elements")]
        parallel = s.solve(DT,events)
        serial = s.solve(DT,[events[0],replace(events[1],after=("x",))])
        self.assertEqual(serial["lower_ns"],2*parallel["lower_ns"])
        self.assertEqual(parallel["lower_ns"],F(20,33))

    def test_catalog(self):
        rows = cert()["operators"]
        self.assertGreaterEqual(len(rows),54)
        for name in ("GQA","SFA","PagedAttention","FlashAttention","MLA","KDA","Mamba",
                     "Conv1D","RMSNorm","LayerNorm","SwiGLU","MXQuant","TopK","Sort",
                     "KVCacheUpdate","Sampling","CrossEntropy","RoPE","W13","W2","GroupedMatmul"):
            self.assertIn(name,rows)
        for row in rows.values():
            self.assertTrue(row["tile_limit"])
            self.assertTrue(row["events"])
            self.assertEqual(set(row["bounds"]),{"DT32","PR32"})

    def test_mc2_routes(self):
        for kind in ("AllGatherMatmul","MatmulAllReduce","Dispatch","Combine"):
            a,b = (ops.communication(kind,k) for k in ("CCU","SHMEM"))
            self.assertNotEqual(a,b)
            self.assertIn("CCU",{e.resource for e in a})
            self.assertIn("quiet_signal",{e.resource for e in b})
            self.assertTrue(any("TX" in x for x in s.solve(PR,a)["unknown"]))
        for backend in ("SHMEM", "CCU"):
            self.assertIn("merge", {e.name for e in ops.communication("Combine", backend)})
            self.assertIn("permute", {e.name for e in ops.communication("Dispatch", backend)})

    def test_event_path_legality(self):
        stages = cert()["operators"]["W13"]["events"]
        routes = {e.route for e in stages}
        self.assertTrue({"L0C->UB", "UB->L1", "AIC->AIV:message"} <= routes)
        for engine,route in (("MTE2","GM->L0A"), ("MTE2","L0C->UB"), ("MTE3","L1->GM")):
            with self.assertRaises(ValueError):
                s.solve(DT, [E("illegal",engine,1024,"B",route=route)])

    def test_legal_mx_shapes(self):
        self.assertEqual(ops.matrix_bytes(128,32,"MXFP4"),128*17)
        with self.assertRaises(ValueError):
            ops.matrix_bytes(1,33,"MXFP8")

    def test_sfa_migration(self):
        events = ops.attention(16384,16384,64,512,528,splits=4)
        a,b = (s.solve(sku,events)["resources_ns"] for sku in (DT,PR))
        self.assertGreater(a["shared_Cube"],a["HBM"])
        self.assertLess(b["shared_Cube"],b["HBM"])
        with self.assertRaises(ValueError):
            ops.attention(16384,2047,64,512,528)


class GoldenGraph(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = cert()["p9b"]

    def test_rank0_resource_index(self):
        index = self.p["resource_index"]
        ops_by_id = index["operations"]
        self.assertEqual(len(ops_by_id), self.p["inventory"]["op_count"])
        self.assertEqual(sum(len(o["demands"]) for o in ops_by_id), 11389)
        self.assertEqual(index["fixed_tx_B"], 16867648)
        self.assertEqual(index["static_union_B"], 23440962928 + 237895680)
        self.assertEqual(len(index["per_moe_layer"]), 75)
        reads = []
        for i, row in enumerate(ops_by_id):
            self.assertEqual(i, row["op_id"])
            template = index["family_templates"][row["family"]][row["template"]]
            self.assertTrue(template["edges"])
            self.assertIsNone(template["internal_time_ns"])
            for charge in row["demands"]:
                rule = index["rules"][charge["rule"]]
                if rule["kind"] == "MANDATORY_HBM_READ":
                    reads.append((charge["allocation"], 0, charge["quantity"]))
        self.assertGreater(sum(n for _, _, n in reads), index["static_union_B"])
        self.assertEqual(s.union_bytes(reads), index["static_union_B"])

    def test_cold_weights(self):
        expected = dict(common_weight_bytes=23440962928,expert_weight_bytes=40108032,
                        full_lmhead_bytes=1903165440,shard_lmhead_bytes=237895680,
                        min_active_layer_experts_rank=150,rank_min_weight_bytes=29695063408)
        for k,v in expected.items():
            self.assertEqual(self.p["weights"][k],v)

    def test_nested_goldens(self):
        tiers = self.p["tiers"]
        self.assertEqual(tiers["A_global"]["lower_ms"],F("2.2960552115"))
        for key in s.TIERS[1:]:
            self.assertEqual(tiers[key]["lower_ms"],F("7.423765852"))
        self.assertEqual(self.p["conditional_comparison"]["speedup_ceiling"],F("3.40"))

    def test_pr_migration(self):
        self.assertEqual(fmt(self.p["migration_ms"]["PR32"]),"18.559415")
        self.assertEqual(fmt(self.p["migration_ms"]["PR28"]),"21.210760")
        self.assertNotIn("A3",self.p["migration_ms"])

    def test_head(self):
        k = self.p["k17"]["350"]
        self.assertEqual(k["cube_wave_us"],F("40.96"))
        self.assertEqual(k["weight_hbm_us"],F("59.47392"))
        self.assertEqual(k["chain_us"],F("67.6352"))
        self.assertEqual(k["geometry"]["gather_tx_bytes"],688128)
        self.assertEqual(k["geometry"]["exchange_tx_bytes"],2168320)
        self.assertEqual(cert()["proof_classes"][PATH]["K17_cycles"],67584)

    def test_remote_minimum(self):
        x = self.p["network"]["350"]
        self.assertEqual(x["moe_min_remote_rows_rank"],5400)
        self.assertEqual(x["moe_min_remote_return_bytes"],66355200)
        self.assertEqual(x["abi_min_tx_bytes"],83222848)
        self.assertEqual(fmt(x["abi_min_tx_us"]),"237.779566")
        self.assertEqual(self.p["network"]["400"]["abi_min_tx_us"],F("208.05712"))

    def test_compute_conservation(self):
        c = self.p["compute"]
        self.assertEqual(c["fixed_flops"]["Cube_FP8"],340940292096)
        self.assertEqual(c["fixed_flops"]["Cube_BF16"],23766761472)
        self.assertEqual(c["demand_counts"]["CUBE_FLOP"],873)
        self.assertEqual(len(c["static"]["unknown"]),2)
        self.assertEqual(fmt(c["individual_us"]["MoE"]),"837.818182")
        self.assertEqual(fmt(c["individual_us"]["LI"]),"3.224242")
        self.assertEqual(fmt(c["individual_us"]["SFA"]),"94.332121")
        self.assertEqual(c["route_free"]["lower_ns"],c["static"]["lower_ns"]+1000*c["individual_us"]["MoE"])

    def test_cuts_not_signed(self):
        k = self.p["k17"]["350"]["prefix_cut"]
        self.assertFalse(k["admitted"])
        self.assertTrue(k["pending"])
        self.assertEqual(k["exchange_only_ms"],F("7.429961052"))
        self.assertEqual(k["full_prefix_ms"],F("7.431927132"))
        self.assertLess(self.p["tiers"]["A_ABI"]["lower_ms"],k["exchange_only_ms"])


class Routing(unittest.TestCase):
    def test_p4_goldens(self):
        rows = cert()["p9b"]["p4"]["windows"]
        for row,expected in zip(rows,("11.645163776","11.635136768","11.635136768","11.625109760"),strict=True):
            self.assertEqual(row["lower_ms"],F(expected))
            self.assertEqual(row["hbm_ledger_B"]["kda_full_state_write"],0)
            self.assertEqual(row["hbm_ledger_B"]["kda_seed_read"],247463936)
            self.assertEqual(row["status"],"paired")

    def test_counterfactual_never_paired(self):
        p = cert()["p9b"]
        self.assertEqual(p["p9b_instance"]["status"],"unpaired")
        for row,expected in zip(p["p4"]["p9b_counterfactual"],
                                ("11.163839836","11.153812828","11.153812828","11.143785820"),strict=True):
            self.assertEqual(row["cold_weight_lower_ms"],F(expected))
            self.assertEqual(row["status"],"unpaired")
            self.assertIsNone(row["same_window_U"])
            self.assertIsNone(row["certified_instance_speedup"])

    def test_malformed_routing(self):
        good = {r:[(32,32,32,32,0,0,0)]*75 for r in range(8)}
        for invalid in ((32,32,32,31,0,0,0),(65,63,0,0,0,0,0),(64,64,0,0,0,0),(64,64,0,0,0,0,False)):
            with self.assertRaises(ValueError):
                p9.route_summary({**good,0:[invalid]*75})
        with self.assertRaises(ValueError):
            p9.route_summary({0:good[0]})

    def test_hot_rank_and_actual_return(self):
        rows = {r:[(32,32,32,32,0,0,0)]*75 for r in range(8)}
        rows[0] = [(16,16,16,16,16,16,16)]*75
        rows[1] = [(48,48,48,0,0,0,0)]*75
        local = {r:[(0,)*7]*75 for r in range(8)}
        out = p9.route_summary(rows,local_rows=local)
        self.assertEqual((out["hottest_weight_rank"],out["hottest_cube_rank"]),(0,1))
        self.assertGreater(out["remote_actual"][1],out["remote_lower"][1])
        with self.assertRaises(ValueError):
            p9.route_summary(rows,local_rows={**local,0:[(9,0,0,0,0,0,0)]*75})
        with self.assertRaises(ValueError):
            p9.route_summary({**rows,1:[(64,48,32,0,0,0,0)]*75},local_rows=local)

    def test_p4_mismatched_topk(self):
        raw = p9.receipts.load_p15_capture_evidence(p9.ROUTES)["by_step"][8]
        for k,v in (("topk",15),("gate_sequence",9999),("num_moe_layers",74),("experts_per_rank",8)):
            with self.assertRaises(ValueError):
                p9.receipts.validate_and_bound_w8_routing_receipt_v2(
                    {**raw,"schema_version":"w8_routing_receipt_v2",k:v},capture_evidence=raw)

    def test_compare_per_window_before_aggregation(self):
        out = s.compare_windows([(8,4,"a","a"),(9,1,"b","b"),(10,20,"c","c")])
        self.assertEqual(out["status"],"BOUND_VIOLATION")
        self.assertEqual(out["ratio_of_medians"],F(9,4))
        self.assertEqual(out["median_of_ratios"],2)


class Dependencies(unittest.TestCase):
    def test_actual_queue_intersection(self):
        rows = cert()["p9b"]["applied_queues"]
        self.assertEqual(len(rows),8)
        for row in rows.values():
            self.assertEqual(row["cuts"]["k17_all_gather"]["common_ancestors"],64622)
            self.assertEqual(row["cuts"]["k17_all_to_all"]["common_ancestors"],64687)
            for cut in row["cuts"].values():
                self.assertEqual(cut["excluded_tiles"],48)
                self.assertEqual(set(cut["excluded_boundary_ops"]),{607,862,990,1118,1246,1374})

    def test_barrier_mutations(self):
        witness = cert()["p9b"]["applied_queues"][0]
        with tarfile.open(p9.frozen.P9B/"diag-evidence.tgz") as t:
            g = json.load(t.extractfile(witness["member"]))
        for op,field in ((2449,"notify_after"),(2450,"wait_after"),(2450,"notify_before"),
                         (2450,"wait_before"),(2451,"wait_before")):
            node = next(n for n in g["nodes"] if n["op_id"]==op and n[field])
            old,node[field] = node[field],[]
            with self.assertRaises(ValueError):
                p9.check_cuts(g,[2449,2450,2451],[],set())
            node[field] = old
        g["nodes"][0]["notify_after"].append(witness["stage"]["exchange_counter"])
        with self.assertRaises(ValueError):
            p9.check_cuts(g,[2449,2450,2451],[],set())

    def test_gm_is_not_hbm(self):
        out = s.solve(DT,[E("partial","LogicalGM",10**12,"B")])
        self.assertIsNone(out["lower_ns"])

    def test_no_implicit_serialization(self):
        cold = E("cold","HBM",40000,"B")
        mm = E("mm","CUBE_BF16",4325376,"FLOP")
        self.assertEqual(s.solve(DT,[cold,mm])["lower_ns"],10)
        self.assertEqual(s.solve(DT,[cold,replace(mm,after=("cold",))])["lower_ns"],20)
        with self.assertRaises(ValueError):
            s.solve(DT,[replace(mm,after=("cold",))])
        with self.assertRaises(ValueError):
            s.solve(DT,[replace(mm,after=("mm",))])

    def test_partial_alias_and_prefetch(self):
        areas = [("A",0,1024),("A",256,1024),("B",0,256)]
        self.assertEqual(s.union_bytes(areas),1536)
        self.assertIsNone(s.window_bytes(areas, [1024]))
        self.assertIsNone(s.window_bytes(areas,wait_before_load=True,source_witness="wait"))
        self.assertEqual(s.window_bytes(areas,[1024,256,64],source_witness="all levels"),192)
        self.assertEqual(s.window_bytes(areas,[2048],source_witness="all levels"),0)
        self.assertEqual(s.window_bytes(areas,wait_before_load=True,bypass_verified=True,source_witness="lhs"),1536)

    def test_mix_count_once(self):
        inv = cert()["p9b"]["inventory"]
        self.assertEqual(inv["tile_count"] + 2*inv["mix_count"],inv["queue_occurrences"])
        self.assertEqual(inv["mix_count"],8304)
        self.assertEqual(inv["op_count"],2452)
        count, _ = p9.frozen._rank_occurrences([0,1,2,3],[0,0,0],[dict(id=0,op_id=0,tile_id=0)],1)
        self.assertEqual(count,{"MIX":1})

    def test_traffic_cut(self):
        matrix = [[0,350],[350,0]]
        self.assertEqual(s.network_cut_ns(matrix,DT,350),1)
        cap = Capacity(DT.key, "directed_cut", 175*10**9, "B/s", "A", "two-rank example",
                       condition="single link", scope="cut/0")
        self.assertEqual(s.network_cut_ns(matrix,DT,350,[({0},cap)]),2)
        for invalid in (175*10**9, replace(cap, grade="M"), replace(cap, scope="cut/1")):
            with self.assertRaises(ValueError):
                s.network_cut_ns(matrix,DT,350,[({0},invalid)])

    def test_wave_and_lane(self):
        self.assertEqual(s.wave_ns(DT,"BF16",55,276824064),40960)
        with self.assertRaises(ValueError):
            s.wave_ns(DT,"BF16",55,276824064,36)
        with self.assertRaises(ValueError):
            s.solve(DT,ops.dense(8,64,64),cube_lanes=33)


class Certificates(unittest.TestCase):
    def test_negative_residual_is_not_clamped(self):
        for predicted in (False,True):
            r = s.compare("1.125","2.25","same","same",prediction=predicted)
            self.assertEqual(r["signed_residual_ms"],-F("1.125"))
            self.assertEqual(r["status"],"BOUND_VIOLATION")
            self.assertTrue(r["bound_violation"])
            self.assertIsNone(r["speedup_ceiling"])

    def test_pairing_identity(self):
        key = ("DT32","graph_A","device","max_rank")
        for other in (("PR32",*key[1:]),("DT32","graph_B",*key[2:]),(*key[:2],"host",key[3]),
                      (*key[:3],"pooled"),None):
            self.assertEqual(s.compare(7,3,key,other)["status"],"unpaired")
        self.assertIsNone(s.compare(7,None,key,key)["speedup_ceiling"])

    def test_exact_ratio_ceiling(self):
        self.assertEqual(s.compare(301,300,"x","x")["speedup_ceiling"],F("1.01"))
        self.assertEqual(s.compare(3,2,"x","x")["speedup_ceiling"],F("1.50"))

    def test_contract_nesting_and_no_reverse_inheritance(self):
        tiers = cert()["p9b"]["tiers"]
        levels = [row["contract"] for row in tiers.values()]
        s.validate_contracts(levels)
        for a,b in zip(levels,levels[1:]):
            self.assertEqual(tiers[b.tier]["parent_digest"],digest(tiers[a.tier]))
            with self.assertRaises(ValueError):
                s.inherit(b,a,1,[1])
        for change in (dict(sku="PR32"),dict(endpoint="host"),dict(constraints=levels[0].constraints)):
            with self.assertRaises(ValueError):
                s.validate_contracts(levels[:-1]+[replace(levels[-1],**change)])
        with self.assertRaises(ValueError):
            replace(levels[-1],bindings=levels[-1].bindings+(("DP",4),))
        shadowed = dict(levels[-1].bindings, DP=4)
        with self.assertRaises(ValueError):
            s.validate_contracts(levels[:-1]+[replace(levels[-1], bindings=tuple(shadowed.items()))])

    def test_export_roundtrip_and_frozen_identity(self):
        data = cert()
        self.assertEqual(json.loads(OUT.read_bytes()),json.loads(canonical(data)))
        self.assertEqual(REPORT.read_bytes(),render(data,sha(OUT)).encode("utf8"))
        for name, expected in {
            "a5_resource_theory.py": "c5ace8886ad4a0e2d741f75b0744805c72f85d74dc22f271233cc5a75b861ff2",
            "theoretical_bounds.py": "ea08f3b26a3e948e0338efaae3c32a457d64f293990520eed3accd7aed1dbc04",
            "run_a5_theory_v6.py": "3bb6ba2bd9affcd96b2fefb74fe5b231002c5661b3ffbb715f061808a30af86a",
            "tile_cost_model.py": "dcdc566e256e6fb6566202e9dc127ff2a127582cfac7fedd2605f8fe34eda3c3",
        }.items():
            self.assertEqual(data["source_sha256"][name], expected)
        self.assertEqual(data["previous"]["archive_sha256"],
                         "5d47d3a5d964fb9f7871f3b9e0f056a6e82101b4c2158e45cd396e8bd7b90526")
        self.assertEqual(data["previous"]["bf16_T"],F("487.424"))


if __name__ == "__main__":
    unittest.main()
