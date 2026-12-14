"""v5.1.1 Unit & Regression Suite enforcing all 4 Astra Must-Fix sign-off assertions."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SIM_DIR = Path(__file__).resolve().parents[1]
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

from mk_sim.dag_hbm_sim import (
    build_endpoint_strict_decomposition,
    load_wave7_rank0_graph,
    run_wave7_counterfactual_suite,
    simulate_coupled_hbm_bus,
)
from mk_sim.theoretical_bounds import (
    ObservedHardwareRecord,
    TimedMetric,
    bound_moe_w13_w2,
    bound_sfa_mla,
    bound_splitk_gemm,
    build_p15_routing_audit_and_spec,
    build_priority_operator_nested_bounds,
    ceil_2dp,
    compare_same_endpoint,
    load_and_prove_p15_116_captured_windows,
    prove_w13_adaptive_non_identifiability,
    validate_and_bound_w8_routing_receipt,
    w13_adaptive_schedule_sim,
)
from mk_sim.tile_cost_model import (
    DS7_ROOT,
    OpTileSpec,
    audit_ascendc_operator_dir,
    diagnose_unoptimized_profile,
    predict_gemm_tile_cost,
    predict_sfa_mla_cost,
    run_tile_cost_validation_suite,
)


class TestTrack1NestedTheoreticalBounds(unittest.TestCase):
    def test_cross_endpoint_arithmetic_raises_value_error(self) -> None:
        m_full = TimedMetric(
            metric_id="full",
            label="Full graph E1",
            workload_id="glm53_10t_e56_w8_8960",
            endpoint_id="E1_full_graph_78L_with_lmhead_8960",
            value=7.967079,
            unit="ms",
            stat_type="lower_bound",
            evidence_type="proven_bound",
            provenance="test",
        )
        m_post93 = TimedMetric(
            metric_id="post93",
            label="Post-op93 E2",
            workload_id="glm53_10t_e56_w8_8960",
            endpoint_id="E2_post_op93_steady_body",
            value=25.456,
            unit="ms",
            stat_type="counterfactual_point_est",
            evidence_type="scenario_not_bound",
            provenance="test",
        )
        m_itl = TimedMetric(
            metric_id="itl",
            label="Full round ITL E4",
            workload_id="glm53_10t_e56_w8_8960",
            endpoint_id="E4_full_round_itl_2row_p50_8960",
            value=33.677,
            unit="ms",
            stat_type="p50",
            evidence_type="measured_hardware",
            provenance="test",
        )
        with self.assertRaises(ValueError):
            compare_same_endpoint(m_post93, m_full)
        with self.assertRaises(ValueError):
            compare_same_endpoint(m_itl, m_full)

    def test_must_fix_1_contract_refusal_and_illegal_inputs(self) -> None:
        # 1. SFA must reject impossible unique_physical_rows_lb > unique_physical_rows_ub (Astra repro!)
        with self.assertRaises(ValueError):
            bound_sfa_mla(op_id="bad_uniq", kv_table_pages=2040, unique_physical_rows_lb=1_000_000)
        # 2. SFA must reject non-divisible heads_per_tile and n_kv_heads != 1
        with self.assertRaises(ValueError):
            bound_sfa_mla(op_id="bad_head", heads_total=64, heads_per_tile=10)
        with self.assertRaises(ValueError):
            bound_sfa_mla(op_id="bad_nkv", n_kv_heads=8)

        # 3. Split-K must NOT auto-charge 2*S to HBM merely because S > 128 MiB L2 (unless explicit bypass!)
        big_sk = bound_splitk_gemm(
            op_id="big_splitk_no_bypass",
            m_rows=2048,
            k_dim=6144,
            n_dim=1024,
            t_n=1,
            t_k=32,
            abi_partial_gm_fp32_serial_reduce=True,
            abi_partials_bypass_l2_to_hbm=False,
        )
        self.assertFalse(big_sk.ledgers["partials_fit_l2"])
        self.assertEqual(big_sk.abi.hbm_mandatory_bytes, big_sk.semantic.hbm_mandatory_bytes)

        # 4. Routing mismatch MUST be refused by _audit_observations (never fabricates same-contract ratio!)
        wrong_routing_obs = ObservedHardwareRecord(
            label="wrong_routing_arm",
            measured_us=76.68,
            workload_id="w8_w13_double_scan_128",
            endpoint_id="single_op_cold_8bank_p50",
            role="same_class_U",
            valid_for_tiers=("A_semantic", "A_partition", "A_ABI"),
            contract_note="mismatch test",
            provenance="unit_test",
            routing_tuple=(64, 16, 16, 8, 8, 8, 8),
        )
        rep = bound_moe_w13_w2(
            op_id="routing_guard_test",
            op_kind="W13",
            expert_rows=(33, 19, 18, 17, 15, 14, 12),
            workload_id="w8_w13_double_scan_128",
            endpoint_id="single_op_cold_8bank_p50",
            measured_observations=[wrong_routing_obs],
        )
        self.assertEqual(rep.measured_observations[0]["checks"]["A_semantic"]["status"], "REFUSED_ROUTING_MISMATCH")
        self.assertIsNone(rep.measured_observations[0]["checks"]["A_semantic"]["ratio_ceil_2dp"])

    def test_priority_nested_bounds_monotonic_and_contract_strict(self) -> None:
        reports = build_priority_operator_nested_bounds()
        self.assertEqual(len(reports), 11)
        for r in reports:
            self.assertTrue(r.monotonicity_ok, msg=f"Monotonicity violated in {r.op_id}")
            self.assertLessEqual(r.semantic.lower_bound_us, r.partition.lower_bound_us)
            self.assertLessEqual(r.partition.lower_bound_us, r.abi.lower_bound_us)
            self.assertFalse(r.any_bound_violation, msg=f"Real hardware beat proven L in {r.op_id}")

        by_id = {r.op_id: r for r in reports}
        # Exact archived double-scan-128 routing [33,19,18,17,15,14,12], and ABI mismatch refused!
        ds = by_id["moe_w13_double_scan128_chunk32_forbid_reuse_abi"]
        self.assertEqual(ds.ledgers["expert_rows"], [33, 19, 18, 17, 15, 14, 12])
        self.assertEqual(ds.measured_observations[0]["checks"]["A_ABI"]["status"], "NOT_IN_THIS_TIER_CLASS")
        self.assertEqual(ds.measured_observations[0]["checks"]["A_partition"]["status"], "VALID_SAME_CONTRACT")

        # SFA exact binary MiB & H64 4x tightening & H8 hypothetical no-sharing refused for Wave8A!
        sfa_h64 = by_id["sfa_2040p_h64"]
        self.assertAlmostEqual(sfa_h64.ledgers["kv_table_capacity_mib"], 131.484375, places=4)
        self.assertAlmostEqual(sfa_h64.semantic.lower_bound_us, 4.4058, places=3)
        self.assertAlmostEqual(sfa_h64.partition.lower_bound_us, 17.6231, places=3)
        sfa_24 = by_id["sfa_24p_h64_l2_resident"]
        self.assertAlmostEqual(sfa_24.ledgers["kv_table_capacity_mib"], 1.546875, places=4)
        sfa_h8_hyp = by_id["sfa_2040p_h8_hypothetical_no_sharing_abi"]
        self.assertEqual(sfa_h8_hyp.measured_observations[0]["checks"]["A_ABI"]["status"], "NOT_IN_THIS_TIER_CLASS")

        # Router GEMM-only MUST refuse full-chain observation; sub-work chain floor uses 0.172032 us cold weight only!
        rt_gemm = by_id["router_gemm_only_k2_splitk32"]
        self.assertEqual(rt_gemm.measured_observations[0]["checks"]["A_semantic"]["status"], "REFUSED_CONTRACT_MISMATCH")
        rt_chain = by_id["router_chain_subwork_loose_floor"]
        self.assertAlmostEqual(rt_chain.semantic.lower_bound_us, 0.172032, places=5)

    def test_bound_violation_is_exposed_never_clamped(self) -> None:
        imp_obs = ObservedHardwareRecord(
            label="impossible_fast_run",
            measured_us=10.0,
            workload_id="w8_w13_balanced_128",
            endpoint_id="single_op_cold_8bank_p50",
            role="same_class_U",
            valid_for_tiers=("A_semantic", "A_partition", "A_ABI"),
            contract_note="synthetic violation",
            provenance="unit_test",
            routing_tuple=(19, 19, 18, 18, 18, 18, 18),
        )
        rep = bound_moe_w13_w2(
            op_id="synthetic_violation_check",
            op_kind="W13",
            expert_rows=(19, 19, 18, 18, 18, 18, 18),
            workload_id="w8_w13_balanced_128",
            endpoint_id="single_op_cold_8bank_p50",
            measured_observations=[imp_obs],
        )
        self.assertTrue(rep.any_bound_violation)
        chk = rep.measured_observations[0]["checks"]["A_semantic"]
        self.assertTrue(chk["bound_violation"])
        self.assertLess(chk["residual_U_minus_L_us"], -30.0)
        self.assertGreater(chk["L_us"], 46.0)

    def test_must_fix_3_exact_unrounded_full_graph_and_upward_rounding(self) -> None:
        ledger = build_endpoint_strict_decomposition()
        # 45L exact 0.578523648 ms -> VA <= 30.27x (NEVER 30.24x!), MK <= 18.03x!
        l45 = ledger["glm53_45l_bs1_255k"]
        self.assertAlmostEqual(l45["nested_bounds"][0]["value"], 0.578523648, places=7)
        by_up = {c["upper_id"]: c for c in l45["same_window_comparisons"]}
        self.assertEqual(by_up["l45_U_va_device"]["ratio_ceil_2dp"], 30.27)
        self.assertEqual(by_up["l45_U_mk_device"]["ratio_ceil_2dp"], 18.03)
        self.assertEqual(ceil_2dp(30.266697), 30.27)

        # W8 8,960 vs 255K cleanly split: 255K has empty U list!
        w8_8k = ledger["glm53_10t_e56_w8_8960"]
        w8_255k = ledger["glm53_10t_e56_w8_255k"]
        self.assertEqual(len(w8_255k["same_window_measured_U"]), 0)
        w8_by_up = {c["upper_id"]: c for c in w8_8k["same_window_comparisons"]}
        self.assertEqual(w8_by_up["w8_U_p4_full_graph_8960"]["ratio_ceil_2dp"], 3.86)
        self.assertEqual(w8_by_up["w8_U_p2_d2_exact_graph_8960"]["ratio_ceil_2dp"], 3.85)

    def test_p15_w13_adaptive_non_identifiability_and_wave7_scan(self) -> None:
        proof = prove_w13_adaptive_non_identifiability(inspect_wave7_trace=True)
        self.assertEqual(len(proof["constructive_witnesses"]), 3)
        for w in proof["constructive_witnesses"]:
            self.assertEqual(w["single_expert_result"]["active_experts"], 1)
            self.assertEqual(w["high_active_result"]["short_tiles"], w["single_expert_result"]["short_tiles"])
            self.assertEqual(w["high_active_result"]["total_work"], w["single_expert_result"]["total_work"])
        scan = proof["wave7_8rank_empirical_scan"]
        self.assertIsNotNone(scan)
        self.assertEqual(scan["total_layer_rank_instances"], 600)
        self.assertTrue(scan["all_observed_buckets_covered_by_active1_witness"])
        self.assertEqual(scan["aggregate_short_tiles_histogram"], {"0": 345, "4": 247, "8": 8})
        self.assertGreater(scan["bimodal_separation_ratio"], 20.0)

        audit = build_p15_routing_audit_and_spec(inspect_wave7_trace=False)
        self.assertFalse(audit["archived_w8_routing_found"])
        self.assertTrue(audit["dp8_concurrency_verified"]["all_8_dp_ranks_active"])
        self.assertEqual(audit["zero_overhead_capture_hook_spec"]["retained_gm_bytes_per_rank"], 4200)

    def test_p15_instance_routing_receipt_bounds_and_strict_guards(self) -> None:
        # 1. Valid 8-DP full-saturation receipt (all 525/525 experts active, cumulative `groups: int64[7]`)
        #    Per rank/layer: [18,18,18,18,18,19,19] -> sum=128 -> 8 ranks * 128 = 1024/layer exact!
        bal_rows = [18, 18, 18, 18, 18, 19, 19]
        bal_groups = []
        acc = 0
        for v in bal_rows:
            acc += v
            bal_groups.append(acc)
        receipt_full = {
            "schema_version": "w8_routing_receipt_v1",
            "receipt_id": "unit_test_8dp_full_525",
            "workload_id": "glm53_10t_e56_w8_8960",
            "dp_active_ranks": list(range(8)),
            "window_tokens_per_rank": 8,
            "topk": 16,
            "experts_per_rank": 7,
            "num_moe_layers": 75,
            "prefix_tokens": 8960,
            "includes_lm_head": True,
            "per_rank_layer_groups": {str(r): [list(bal_groups) for _ in range(75)] for r in range(8)},
            "same_window_observation": {
                "label": "P4_ref_test",
                "measured_ms": 30.750,
                "workload_id": "glm53_10t_e56_w8_8960",
                "endpoint_id": "E3_8card_graph_device_p50_8960",
                "provenance": "unit_test",
            },
        }
        res_full = validate_and_bound_w8_routing_receipt(receipt_full)
        self.assertEqual(res_full["hottest_hbm_active_experts"], 525)
        self.assertEqual(res_full["conservation_verified_routed_per_layer"], 1024)
        self.assertAlmostEqual(res_full["L_unconditional_pigeonhole_ms"], 7.966955776, places=6)
        self.assertAlmostEqual(res_full["L_inst_ms"], 11.727083776, places=6)
        self.assertEqual(res_full["same_window_comparison"]["ratio_ceil_2dp"], 2.63)
        self.assertFalse(res_full["same_window_comparison"]["bound_violation"])

        # 2. Valid 8-DP adversarial pigeonhole minimum (all 64 tokens pick same 16 experts = 2 per rank, 64 rows each)
        min_rows = [64, 64, 0, 0, 0, 0, 0]
        receipt_min = {
            **receipt_full,
            "receipt_id": "unit_test_8dp_pigeonhole_150",
            "per_rank_layer_groups": None,
            "per_rank_layer_expert_rows": {str(r): [list(min_rows) for _ in range(75)] for r in range(8)},
            "same_window_observation": None,
        }
        del receipt_min["per_rank_layer_groups"]
        res_min = validate_and_bound_w8_routing_receipt(receipt_min)
        self.assertEqual(res_min["hottest_hbm_active_experts"], 150)
        self.assertAlmostEqual(res_min["L_inst_ms"], res_min["L_unconditional_pigeonhole_ms"], places=6)

        # 3. Valid 1-DP adversarial receipt: active rank 0 gets 0 experts, idle ranks 1..4 get 4 experts each (8 rows each)
        #    Tests A_semantic soundness: idle DP ranks do NOT get charged B_common+B_other!
        rows_1dp = {
            "0": [[0, 0, 0, 0, 0, 0, 0] for _ in range(75)],
            "1": [[8, 8, 8, 8, 0, 0, 0] for _ in range(75)],
            "2": [[8, 8, 8, 8, 0, 0, 0] for _ in range(75)],
            "3": [[8, 8, 8, 8, 0, 0, 0] for _ in range(75)],
            "4": [[8, 8, 8, 8, 0, 0, 0] for _ in range(75)],
            "5": [[0, 0, 0, 0, 0, 0, 0] for _ in range(75)],
            "6": [[0, 0, 0, 0, 0, 0, 0] for _ in range(75)],
            "7": [[0, 0, 0, 0, 0, 0, 0] for _ in range(75)],
        }
        res_1dp = validate_and_bound_w8_routing_receipt(
            {
                "schema_version": "w8_routing_receipt_v1",
                "workload_id": "glm53_10t_e56_w8_8960_1dp",
                "dp_active_ranks": [0],
                "window_tokens_per_rank": 8,
                "prefix_tokens": 8960,
                "includes_lm_head": True,
                "per_rank_layer_expert_rows": rows_1dp,
            }
        )
        self.assertEqual(res_1dp["hottest_hbm_rank"], 0)
        self.assertEqual(res_1dp["hottest_hbm_active_experts"], 0)
        self.assertLess(res_1dp["L_inst_ms"], 7.967)  # Only B_common + B_other on rank 0 (~6.463 ms)

        # 4. Strict guards: broken conservation, non-monotonic groups, impossible per-expert count, cross-workload obs, violation exposure
        bad_cons = {
            **receipt_min,
            "per_rank_layer_expert_rows": {
                **receipt_min["per_rank_layer_expert_rows"],
                "0": [[63, 64, 0, 0, 0, 0, 0]] + [list(min_rows) for _ in range(74)],
            },
        }
        with self.assertRaises(ValueError):
            validate_and_bound_w8_routing_receipt(bad_cons)

        bad_mono = {
            **receipt_full,
            "per_rank_layer_groups": {
                **receipt_full["per_rank_layer_groups"],
                "0": [[20, 10, 30, 40, 50, 60, 128]] + [list(bal_groups) for _ in range(74)],
            },
        }
        with self.assertRaises(ValueError):
            validate_and_bound_w8_routing_receipt(bad_mono)

        bad_obs = {
            **receipt_full,
            "same_window_observation": {
                "label": "wrong_workload",
                "measured_ms": 30.750,
                "workload_id": "glm53_10t_e56_w8_255k",
                "endpoint_id": "E3_8card_graph_device_p50_8960",
            },
        }
        with self.assertRaises(ValueError):
            validate_and_bound_w8_routing_receipt(bad_obs)

        viol_obs = {
            **receipt_full,
            "same_window_observation": {
                "label": "impossible_fast",
                "measured_ms": 5.0,
                "workload_id": "glm53_10t_e56_w8_8960",
                "endpoint_id": "E3_8card_graph_device_p50_8960",
            },
        }
        res_viol = validate_and_bound_w8_routing_receipt(viol_obs)
        self.assertTrue(res_viol["same_window_comparison"]["bound_violation"])
        self.assertLess(res_viol["same_window_comparison"]["signed_residual_exact"], -6.0)

    def test_p15_real_116_4window_frozen_receipts_closed(self) -> None:
        cap = load_and_prove_p15_116_captured_windows()
        self.assertIsNotNone(cap)
        self.assertEqual(cap["windows_proven_count"], 4)
        self.assertTrue(cap["all_300_layers_conservation_exact_1024"])
        self.assertFalse(cap["any_bound_violation"])
        self.assertEqual([w["step"] for w in cap["windows"]], [8, 12, 16, 20])
        self.assertEqual([w["gate_sequence"] for w in cap["windows"]], [23, 27, 31, 35])
        self.assertEqual([w["hottest_hbm_active_experts"] for w in cap["windows"]], [523, 522, 522, 521])
        self.assertEqual(cap['schema_version'], 'w8_routing_receipt_v2')
        self.assertEqual(cap['L_inst_range_ms'], [11.625110, 11.645164])
        self.assertEqual(cap['ceiling_ratio_ceil_2dp_range'], [2.64, 2.66])
        self.assertEqual([round(w['L_inst_ms'], 6) for w in cap['windows']],
                         [11.645164, 11.635137, 11.635137, 11.625110])
        self.assertEqual([w['certified_instance_speedup'] for w in cap['windows']], [2.64, 2.65, 2.65, 2.66])
        historical = cap['historical_1R1W_archive']
        self.assertEqual(historical['L_inst_range_ms'], [11.686976, 11.707030])
        for row in (historical, *historical['windows']):
            self.assertEqual(row['evidence_type'], 'historical_superseded_1r1w')
            self.assertIsNone(row['certified_instance_speedup'])
        for w in cap["windows"]:
            # Live-silicon confirmation of non-identifiability: real active=4 layers occur and STILL land in short_tiles {0,4,8}!
            self.assertIn("4", w["active_experts_per_layer_rank_hist"])
            self.assertTrue(set(w["w13_adaptive_short_tiles_hist"].keys()).issubset({"0", "4", "8"}))


class TestTrack2EmpiricalPredictorAndDagReplay(unittest.TestCase):
    def test_tile_cost_validation_suite_and_non_hardcoded_directions(self) -> None:
        res = run_tile_cost_validation_suite()
        self.assertEqual(res["evidence_layer"], "TRACK2_EMPIRICAL_CALIBRATED_PREDICTOR_NOT_LOWER_BOUND")

        gemm = res["gemm_16shape_validation"]
        self.assertEqual(len(gemm["rows"]), 16)
        self.assertLess(gemm["median_ape_pct"], 7.0)
        self.assertIn("heldout_c8_dense_median_ape_pct", gemm)

        g_m8 = predict_gemm_tile_cost(OpTileSpec("G_m8", "gemm", "AIC", 8, 6144, 8192, 32, "N", k_block=512, dtype_bytes=1.0))
        g_m4096 = predict_gemm_tile_cost(OpTileSpec("G_m4096", "gemm", "AIC", 4096, 6144, 8192, 32, "N", k_block=512, dtype_bytes=1.0))
        self.assertGreater(g_m4096.tile_body_us, g_m8.tile_body_us * 5.0)

        sfa = res["sfa_8point_validation"]
        self.assertEqual(len(sfa["rows"]), 8)
        self.assertLessEqual(sfa["max_ape_pct"], 5.0)
        with self.assertRaises(ValueError):
            predict_sfa_mla_cost(OpTileSpec("bad_sfa", "sfa_mla", "MIX", 8, 512, 512, 8, "HEAD", heads_total=64, heads_per_tile=12))

        self.assertTrue(res["all_directions_matched"])

    def test_unoptimized_profile_diagnosis_requires_target_and_never_clamps_violations(self) -> None:
        d_no_tgt = diagnose_unoptimized_profile(
            op_name="no_target_test",
            raw_measured_us=105.5,
            mandatory_bytes=187_170_816,
            t_tiles_cur=32,
            target_t_tiles=None,
            wait_8888_us=28.8,
            layout="nd",
            working_set_bytes=1_310_195_712,
        )
        self.assertIsNone(d_no_tgt.t_retile_us)
        self.assertFalse(d_no_tgt.bound_violation)

        d_viol = diagnose_unoptimized_profile(
            op_name="l2_hit_violation_test",
            raw_measured_us=20.0,
            mandatory_bytes=187_170_816,
            t_tiles_cur=32,
            target_t_tiles=32,
        )
        self.assertTrue(d_viol.bound_violation)
        self.assertLess(d_viol.signed_residual_above_l_phys_us, -20.0)
        self.assertAlmostEqual(d_viol.clean_cur_us, 20.0, places=2)

    def test_wave7_identity_8rank_check_greedy_observation_and_bus_symmetry(self) -> None:
        bundle = load_wave7_rank0_graph()
        self.assertEqual(bundle.lane_mismatches, 0)
        self.assertEqual(bundle.identity_mismatches, 0)
        self.assertEqual(bundle.role_mismatches, 0)
        self.assertEqual(bundle.total_occurrences, 78292)

        cf = run_wave7_counterfactual_suite(bundle, include_8rank_check=True)
        w8r = cf["wake_sensitivity_and_8rank_check"]
        self.assertEqual(w8r["total_identity_mismatches_8ranks"], 0)
        self.assertEqual(w8r["total_role_mismatches_8ranks"], 0)
        self.assertLess(w8r["max_abs_err_8ranks_ms"], 0.25)

        # Greedy observation only — NO unproved 3.222 ms scheduling upper bound!
        self.assertNotIn("fixed_cost_scheduling_bracket", cf)
        go = cf["fixed_cost_greedy_schedule_observation"]
        self.assertEqual(go["evidence_type"], "heuristic_schedule_observation_not_bound")
        self.assertGreater(go["fifo_minus_greedy_span_delta_ms"], 0.0)

        pr = cf["partial_analytical_body_replacement_replay"]
        self.assertIn("NOT zero-peeking", pr["method_label"])
        self.assertAlmostEqual(pr["replaced_steady_node_share_pct"], 42.6, places=1)

        bus_b_longer = simulate_coupled_hbm_bus(
            stream_a_iso_ms=0.20,
            stream_b_iso_ms=1.50,
            main_stream_saved_ms=0.10,
        )
        self.assertGreaterEqual(bus_b_longer.joint_makespan_ms, bus_b_longer.stream_b_total_ms)

    def test_ascendc_source_scanner_and_doc_html_snapshot_consistency(self) -> None:
        ops_root = DS7_ROOT / "examples/operators"
        q_aud = audit_ascendc_operator_dir(ops_root / "dynamic_mx_quant")
        self.assertGreaterEqual(q_aud.files_scanned, 4)

        # Snapshot consistency guards (v5.1.1 Must-Fix #3 & #4!)
        doc_path = SIM_DIR.parents[1] / "dev_docs/megakernel-performance-model/2026-12-10-track1-strict-bounds.md"
        if doc_path.exists():
            txt = doc_path.read_text(encoding="utf-8")
            self.assertIn("Wave P4", txt)
            self.assertIn("30.27×", txt)
            self.assertNotIn("最多省 0.151 ms", txt)
            self.assertNotIn("<= 3.84×", txt)

        html_path = SIM_DIR.parents[1] / "dev_docs/megakernel-performance-model/megakernel-ceiling-hub.html"
        if html_path.exists():
            htxt = html_path.read_text(encoding="utf-8")
            self.assertIn("131.484 MiB", htxt)
            self.assertIn("1.547 MiB", htxt)
            self.assertIn("30.27×", htxt)
            self.assertNotIn("3.222", htxt)
            self.assertNotIn("137.9 MiB", htxt)
            self.assertNotIn("1.62 MiB", htxt)


if __name__ == "__main__":
    unittest.main()
