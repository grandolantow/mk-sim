"""Unit and integration tests for DeepSeek-V4.1 rewrite rules & 4-arm simulation (C4)."""
from __future__ import annotations

import unittest

from mk_sim.layout_rewrites import (
    A5_3510_DEFAULT_L1_BUDGET_BYTES,
    A5_3510_DEFAULT_UB_BUDGET_BYTES,
    DEFAULT_950DT_116_PROFILE_PATH,
    DS_V41_RULE_MEGAMHC_MEGAGATE_SYMMETRIC_BUFFER,
    DS_V41_RULE_QKV_STRIDED_CARRIER_SCALE,
    DS_V41_SUPPORTED_DECODE_M,
    DSV41MegaMHCMegaGateSymmetricBufferRule,
    DSV41QKVStridedCarrierRule,
    QuantSpec,
    build_dsv41_joint_graph,
    build_dsv41_megamhc_megagate_graph,
    build_dsv41_qkv_graph,
    create_dsv41_rule_registry,
    decompose_segmented_reduction,
    evaluate_4arm_case,
    evaluate_rewrite,
    is_power_of_two,
    resolve_hardware_scenario,
    run_dsv41_4arm_suite,
)
from mk_sim.route2.joint_search_v2 import build_layout_rewrite_candidates


class TestDSV41Rule1QKVStridedCarrier(unittest.TestCase):
    def test_triggers_legally_for_fp8_32x32_and_bf16_across_decode_m(self):
        rule = DSV41QKVStridedCarrierRule()
        self.assertEqual(rule.name, DS_V41_RULE_QKV_STRIDED_CARRIER_SCALE)
        self.assertFalse(is_power_of_two(1280))
        self.assertEqual(decompose_segmented_reduction(1280), (1024, 256))

        dt = resolve_hardware_scenario("Ascend950DT_9581", spill_tier="dram")

        for quant in (QuantSpec.fp8_e4m3_32x32(), QuantSpec.bf16()):
            for m in DS_V41_SUPPORTED_DECODE_M:
                graph = build_dsv41_qkv_graph(m=m, quant=quant)
                res = evaluate_rewrite(rule, graph, bandwidth_model=dt.bandwidth_model)
                self.assertTrue(res.applied, f"expected apply for m={m}, quant={quant.dtype}")
                self.assertTrue(res.legality_ok, res.violations)
                self.assertGreater(res.eliminated_gm_bytes, 0)
                self.assertGreater(res.estimated_scissor_gain_us, 0.0)
                self.assertEqual(
                    set(res.after_propagation.strided_carrier_edges),
                    {"e_qkv_strided_q", "e_qkv_strided_kv", "e_qkv_strided_rope"},
                )
                for eid in ("e_qkv_strided_q", "e_qkv_strided_kv", "e_qkv_strided_rope"):
                    dec = res.after_propagation.decisions[eid]
                    self.assertEqual(dec.status, "STRIDED_CARRIER")
                    self.assertTrue(dec.is_strided_carrier)
                    self.assertEqual(dec.resolved_contract.carrier.strides, (1856, 1))
                    self.assertEqual(dec.resolved_contract.carrier.alignment_bytes, 64)

                # Verify split_qk_norm explicitly annotates 1280 non-power-of-2 segmented reduction
                qk_notes = res.after_graph.nodes["split_qk_norm"].notes
                self.assertIn("power_of_two=false", qk_notes)
                self.assertIn("segmented_reduction=1024+256", qk_notes)
                self.assertIsNotNone(rule.last_audit)
                self.assertTrue(rule.last_audit.eligible)
                self.assertEqual(rule.last_audit.merged_shape, (m, 1856))

    def test_rejects_misaligned_scale_block_or_incompatible_consumer(self):
        rule = DSV41QKVStridedCarrierRule()

        # 1. Misaligned q_down=1290 breaks FP8 32x32 scale block boundary and 64B alignment
        g_bad_dim = build_dsv41_qkv_graph(m=16, quant=QuantSpec.fp8_e4m3_32x32(), q_down=1290)
        res_bad_dim = evaluate_rewrite(rule, g_bad_dim)
        self.assertFalse(res_bad_dim.applied)
        self.assertIsNotNone(rule.last_audit)
        self.assertFalse(rule.last_audit.eligible)
        self.assertTrue(
            any("QUANT_SCALE_BLOCK_TEAR" in r for r in rule.last_audit.rejection_reasons),
            rule.last_audit.rejection_reasons,
        )

        # 2. Consumer disallows strided carrier
        g_no_strided = build_dsv41_qkv_graph(m=16, allow_strided_consumers=False)
        res_no_strided = evaluate_rewrite(rule, g_no_strided)
        self.assertFalse(res_no_strided.applied)
        self.assertTrue(
            any("CONSUMER_DISALLOWS_STRIDED" in r for r in rule.last_audit.rejection_reasons),
            rule.last_audit.rejection_reasons,
        )

        # 3. Consumer split_qk_norm restricted to power_of_two_only rejects q_down=1280
        g_pow2_only = build_dsv41_qkv_graph(m=16, power_of_two_only_qk_norm=True)
        res_pow2_only = evaluate_rewrite(rule, g_pow2_only)
        self.assertFalse(res_pow2_only.applied)
        self.assertTrue(
            any("SPLIT_QK_NORM_NON_POW2_UNSUPPORTED" in r for r in rule.last_audit.rejection_reasons),
            rule.last_audit.rejection_reasons,
        )


class TestDSV41Rule2MegaMHCMegaGateSymmetricBuffer(unittest.TestCase):
    def test_triggers_onchip_promotion_within_216kib_ub_and_512kib_l1(self):
        rule = DSV41MegaMHCMegaGateSymmetricBufferRule()
        self.assertEqual(rule.name, DS_V41_RULE_MEGAMHC_MEGAGATE_SYMMETRIC_BUFFER)
        dt = resolve_hardware_scenario("Ascend950DT_9581", spill_tier="dram")

        for m in DS_V41_SUPPORTED_DECODE_M:
            graph = build_dsv41_megamhc_megagate_graph(m=m, quant=QuantSpec.fp8_e4m3_32x32(), tile_n=512)
            res = evaluate_rewrite(rule, graph, bandwidth_model=dt.bandwidth_model)
            self.assertTrue(res.applied, f"expected Rule 2 apply for m={m}")
            self.assertTrue(res.legality_ok, res.violations)
            self.assertLessEqual(res.ub_peak_bytes, A5_3510_DEFAULT_UB_BUDGET_BYTES)
            self.assertLessEqual(res.l1_peak_bytes, A5_3510_DEFAULT_L1_BUDGET_BYTES)
            self.assertGreater(res.eliminated_gm_bytes, 0)
            self.assertGreater(res.estimated_scissor_gain_us, 0.0)

            self.assertEqual(res.after_graph.edges["e_wo_to_mhc"].tap_out.path, "l0c_to_ub")
            self.assertEqual(res.after_graph.edges["e_mhc_to_moe"].tap_out.path, "ub_to_l1")
            self.assertEqual(res.after_graph.edges["e_mhc_to_gate"].tap_out.path, "ub_resident")
            self.assertEqual(res.after_graph.edges["e_gate_to_moe"].tap_out.path, "ub_to_l1")
            self.assertIsNotNone(rule.last_audit)
            self.assertTrue(rule.last_audit.promoted)
            self.assertFalse(rule.last_audit.fallback_to_gm_l2)

    def test_intercepts_ub_overflow_above_216kib_and_falls_back_to_gm_l2(self):
        rule = DSV41MegaMHCMegaGateSymmetricBufferRule()
        dt = resolve_hardware_scenario("Ascend950DT_9581", spill_tier="dram")

        # Oversized tile (m=32, tile_n=1024 -> 2-slot symmetric UB > 216 KiB)
        oversized = build_dsv41_megamhc_megagate_graph(m=32, quant=QuantSpec.fp8_e4m3_32x32(), tile_n=1024)
        res = evaluate_rewrite(rule, oversized, bandwidth_model=dt.bandwidth_model)
        self.assertFalse(res.applied)
        self.assertTrue(res.legality_ok, res.violations)
        self.assertEqual(res.eliminated_gm_bytes, 0)
        self.assertIsNotNone(rule.last_audit)
        self.assertFalse(rule.last_audit.promoted)
        self.assertTrue(rule.last_audit.fallback_to_gm_l2)
        self.assertGreater(rule.last_audit.required_ub_bytes, A5_3510_DEFAULT_UB_BUDGET_BYTES)
        self.assertTrue(any("UB_BUDGET_EXCEEDED" in v for v in rule.last_audit.violations))
        for eid in ("e_wo_to_mhc", "e_mhc_to_moe", "e_mhc_to_gate", "e_gate_to_moe"):
            self.assertEqual(res.after_graph.edges[eid].tap_out.path, "gm_l2")

        # Also confirm 4-arm evaluation cleanly intercepts and reports 0.0 fair gain + fallback flag
        sim = evaluate_4arm_case(dt, scope="rule2_megamhc_megagate", m=32, tile_n=1024)
        self.assertFalse(sim.applied)
        self.assertTrue(sim.fallback_to_gm_l2)
        self.assertTrue(sim.legality_ok)
        self.assertEqual(sim.fair_net_gain_us, 0.0)
        self.assertEqual(sim.eliminated_gm_bytes, 0)


class TestTwoTierHardwareAnd4ArmSimulation(unittest.TestCase):
    def test_two_tier_hardware_resolution_950dt_grade_m_vs_950pr_grade_d(self):
        self.assertTrue(DEFAULT_950DT_116_PROFILE_PATH.exists())
        dt = resolve_hardware_scenario("Ascend950DT_9581", spill_tier="dram")
        pr = resolve_hardware_scenario("Ascend950PR_9579", spill_tier="dram")

        self.assertEqual(dt.mode, "measured_override")
        self.assertEqual(dt.source_tier, "measured_override")
        self.assertEqual(dt.evidence_grade, "M")
        self.assertGreater(dt.override_count, 10)
        self.assertIsNotNone(dt.profile_digest)
        self.assertAlmostEqual(dt.param("dram_read_peak_tbps"), 4.041044, places=4)
        self.assertAlmostEqual(dt.param("onchip:L0C->UB:tbps"), 13.099433, places=4)
        self.assertEqual(dt.param_tier("dram_read_peak_tbps"), "measured_override")
        self.assertEqual(dt.param_grade("dram_read_peak_tbps"), "M")
        # Analytical pipeline efficiency remains explicitly Grade D spec_default pending N1
        self.assertEqual(dt.param_tier("onchip_pipeline_efficiency"), "spec_default")
        self.assertEqual(dt.param_grade("onchip_pipeline_efficiency"), "D")

        self.assertEqual(pr.mode, "spec_default_only")
        self.assertEqual(pr.source_tier, "spec_default")
        self.assertEqual(pr.evidence_grade, "D")
        self.assertEqual(pr.override_count, 0)
        self.assertIsNone(pr.profile_digest)
        self.assertAlmostEqual(pr.param("dram_read_peak_tbps"), 1.60, places=4)
        self.assertEqual(pr.param_tier("dram_read_peak_tbps"), "spec_default")
        self.assertEqual(pr.param_grade("dram_read_peak_tbps"), "D")

    def test_4arm_determinism_monotonicity_pseudo_gain_and_950pr_amplification(self):
        suite1 = run_dsv41_4arm_suite(m_values=(1, 8, 16, 32), spill_tier="dram", seed=42)
        suite2 = run_dsv41_4arm_suite(m_values=(1, 8, 16, 32), spill_tier="dram", seed=42)
        self.assertEqual(suite1, suite2)

        by_key = {
            (r["scenario_name"], r["scope"], r["m"]): r
            for r in suite1["results"]
        }
        self.assertEqual(len(by_key), 2 * 3 * 4)

        for key, rec in by_key.items():
            # Strict 4-arm monotonicity: T_B <= T_A and T_D <= T_C
            self.assertLessEqual(rec["T_B"], rec["T_A"], f"T_B > T_A for {key}")
            self.assertLessEqual(rec["T_D"], rec["T_C"], f"T_D > T_C for {key}")
            self.assertTrue(rec["applied"], f"expected applied for {key}")
            self.assertTrue(rec["legality_ok"], f"expected legal for {key}")
            self.assertGreater(rec["fair_net_gain_us"], 0.0, f"expected positive fair gain for {key}")
            self.assertGreater(rec["eliminated_gm_bytes"], 0, f"expected eliminated GM bytes for {key}")
            self.assertLessEqual(rec["ub_peak_bytes"], A5_3510_DEFAULT_UB_BUDGET_BYTES)
            self.assertLessEqual(rec["l1_peak_bytes"], A5_3510_DEFAULT_L1_BUDGET_BYTES)

            # Exact algebraic identity: pseudo_gain == (T_A - T_C) - (T_B - T_D)
            expected_raw = rec["T_A"] - rec["T_C"]
            expected_fair = rec["T_B"] - rec["T_D"]
            self.assertAlmostEqual(rec["raw_gain_us"], expected_raw, places=5)
            self.assertAlmostEqual(rec["fair_net_gain_us"], expected_fair, places=5)
            self.assertAlmostEqual(rec["pseudo_gain_us"], expected_raw - expected_fair, places=5)
            self.assertGreaterEqual(rec["pseudo_gain_us"], 0.0)

            # JointSearchV2 closed-loop verification
            self.assertGreater(rec["joint_search_evals"], 0)
            self.assertGreater(rec["surrogate_observations"], 0)

        # Verify 950PR (1.6 TB/s HBM) amplifies absolute net gain & scissor transfer gain across all M,
        # and amplifies relative gain (%) in batched decode (M >= 16) once activation traffic overcomes
        # the M=1 irreducible router/projection weight-read floor.
        for scope in ("rule1_qkv", "rule2_megamhc_megagate", "joint_r1_r2"):
            for m in (1, 8, 16, 32):
                r_dt = by_key[("Ascend950DT_9581", scope, m)]
                r_pr = by_key[("Ascend950PR_9579", scope, m)]
                self.assertGreater(
                    r_pr["fair_net_gain_us"],
                    r_dt["fair_net_gain_us"],
                    f"expected 950PR abs gain > 950DT for {scope} M={m}",
                )
                self.assertGreater(
                    r_pr["scissor_transfer_gain_us"],
                    r_dt["scissor_transfer_gain_us"] * 2.0,
                    f"expected 950PR scissor transfer gain > 2x 950DT for {scope} M={m}",
                )
                if m >= 16:
                    self.assertGreaterEqual(
                        r_pr["fair_net_gain_pct"],
                        r_dt["fair_net_gain_pct"],
                        f"expected 950PR rel gain >= 950DT for {scope} M={m}",
                    )

        # Verify joint rewrite dominates both standalone rules in GM elimination & net gain
        for sku in ("Ascend950DT_9581", "Ascend950PR_9579"):
            for m in (1, 8, 16, 32):
                r1 = by_key[(sku, "rule1_qkv", m)]
                r2 = by_key[(sku, "rule2_megamhc_megagate", m)]
                rj = by_key[(sku, "joint_r1_r2", m)]
                self.assertEqual(
                    rj["eliminated_gm_bytes"],
                    r1["eliminated_gm_bytes"] + r2["eliminated_gm_bytes"],
                )
                self.assertGreater(rj["fair_net_gain_us"], r1["fair_net_gain_us"])
                self.assertGreater(rj["fair_net_gain_us"], r2["fair_net_gain_us"])

    def test_joint_search_v2_candidate_bridge_end_to_end(self):
        dt = resolve_hardware_scenario("Ascend950DT_9581", spill_tier="dram")
        joint_graph = build_dsv41_joint_graph(m=16, quant=QuantSpec.fp8_e4m3_32x32())
        registry = create_dsv41_rule_registry()
        legal, rejected = build_layout_rewrite_candidates(
            joint_graph,
            registry,
            bandwidth_model=dt.bandwidth_model,
            spill_tier="dram",
        )
        self.assertEqual(rejected, [])
        # baseline + rule1 + rule2 + joint = 4 distinct legal OuterCandidates
        self.assertEqual(len(legal), 4)
        joint_cands = [c for c in legal if len(c.rewrite_rules) == 2]
        self.assertEqual(len(joint_cands), 1)
        jc = joint_cands[0]
        self.assertEqual(jc.layout, "StridedCarrier")
        self.assertEqual(jc.quant_mode, "fp8_e4m3")
        self.assertTrue(jc.legality_ok)
        self.assertGreater(jc.eliminated_gm_bytes, 0)
        self.assertGreater(jc.rewrite_gain_us, 0.0)


if __name__ == "__main__":
    unittest.main()
