"""Unit tests for Track 1 v5 strict physical lower bounds, Wave P4 Full progression & AscendC brackets."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

SIM_DIR = Path(__file__).resolve().parents[1]
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

from mk_sim.adapter_llmsim import build_llmsim_decoder, extract_op_records
from mk_sim.kernel_brackets import (
    build_all_kernel_brackets,
    build_dspark7_eight_card_progression,
    parse_wave7_applied_trace,
)
from mk_sim.physical_audit import (
    SheetHardwarePeaks,
    TB_BIN,
    TB_SI,
    audit_10t_e56_bs4,
    audit_10t_e56_w8,
    audit_45l_bs1,
    format_physical_audit_markdown,
    run_all_physical_audits,
)
from run_bounds import PRESETS


class TestStrictPhysicalAuditV4(unittest.TestCase):
    def test_10t_bs4_strict_bounds_astra_fixes_and_clean_observations(self) -> None:
        rep = audit_10t_e56_bs4()
        diag = rep.extra_diagnostics

        self.assertEqual(diag["common_weights_10fam_bytes"], 23_410_397_184)
        self.assertEqual(diag["routed_hottest_rank_experts"], 496)
        self.assertEqual(diag["routed_hottest_ranks"], [4, 6])
        self.assertEqual(diag["li_unique_fp8_min_bytes"], 156_832_384)
        self.assertEqual(diag["li_unique_fp8_median_bytes"], 156_884_672)
        self.assertEqual(diag["sfa_total_rows_4"], 8198)
        self.assertEqual(diag["ep_min_remote_owners"], 2)
        self.assertEqual(diag["ep_comm_pigeonhole_min_bytes"], 75 * 4 * 2 * (3264 + 12288))

        self.assertEqual([b.scope_id for b in rep.strict_bounds], ["A0_weights_only", "A0_strict_full"])
        self.assertTrue(all(b.is_strict_lower_bound and b.tier == "strict_bound" for b in rep.strict_bounds))
        self.assertTrue(all(b.comm_latency_floor_ms is None for b in rep.strict_bounds))
        self.assertTrue(all(b.hbm_bw_tbs_used == 4.0 for b in rep.strict_bounds))

        scen_ids = {s.scope_id for s in rep.restricted_scenarios}
        self.assertEqual(scen_ids, {"SCEN_10t_ep_layer_barrier_525", "SCEN_10t_no_share_stock_rw"})
        self.assertTrue(all(not s.is_strict_lower_bound for s in rep.restricted_scenarios))
        self.assertTrue(all(not e.is_strict_lower_bound and e.tier == "empirical_roof" for e in rep.engineering_scenarios))

        w_only = rep.strict_bounds[0]
        self.assertEqual(w_only.total_hbm_bytes, 43_303_981_056)
        self.assertAlmostEqual(w_only.hbm_floor_ms, 10.825995, places=5)
        self.assertAlmostEqual(w_only.hbm_floor_ms / w_only.binary_1024_hbm_ms, TB_BIN / TB_SI, places=6)

        # Verify RMSNorm weights (2,007,040 B) are NOT dumped into 3L Dense FFN!
        dense_row = next(h for h in rep.headroom_anatomy if "3L Dense FFN" in h.component)
        self.assertEqual(dense_row.mandatory_bytes, 700_710_912 + 3 * (368_050_176 // 156))

        # Verify we do NOT fabricate independent-P50 subtraction rows ("非 W13/W2")
        self.assertFalse(any("非 W13/W2" in h.component for h in rep.headroom_anatomy))

    def test_hc_pre_fp32_weights_not_eliminated_in_adapter(self) -> None:
        cfg = json.loads(PRESETS["10t_bs4"].read_text(encoding="utf-8"))
        decoder, hw = build_llmsim_decoder(
            model_path=cfg["model"],
            hardware_path=cfg["hardware"],
            quant_path=cfg["quant"],
            offload_path=cfg["offload"],
            inf_overrides=cfg["inf_overrides"],
            model_overrides=cfg["model_overrides"],
        )
        ops = extract_op_records(decoder, hw, scope="backbone", unhide_dispatch=True)
        hc_pre_ops = [op for op in ops if op.op_name == "hc_pre"]
        self.assertEqual(len(hc_pre_ops), 156)
        self.assertEqual(int(round(sum(op.mandatory_mem_bytes for op in hc_pre_ops))), 368_050_176)

    def test_45l_bs1_pigeonhole_steady_comm_and_no_falsified_sfa_claim(self) -> None:
        rep = audit_45l_bs1()
        by_name = {e.name: e.total_bytes for e in rep.ledger_entries}
        self.assertEqual(by_name["KDA QKV (34L, TP8 /8)"], 441_188_352)
        self.assertEqual(by_name["KDA B 门投影 (34L, TP8 /8)"], 9_191_424)
        self.assertEqual(by_name["LI P8 索引缓存 (11L, 255K, BF16)"], 183_828_480)
        self.assertEqual(by_name["Pooled SFA KV (11L, Top2048, BF16)"], 23_068_672)
        self.assertEqual(rep.extra_diagnostics["comm_barriers"], 217)

        self.assertEqual([b.scope_id for b in rep.strict_bounds], ["A0_pigeonhole_45l"])
        self.assertAlmostEqual(rep.strict_bounds[0].bound_ms, rep.strict_bounds[0].total_hbm_bytes / (4.0 * TB_SI) * 1e3, places=6)
        self.assertAlmostEqual(rep.strict_bounds[0].bound_ms, 0.579, places=3)
        self.assertIsNone(rep.strict_bounds[0].comm_latency_floor_ms)

        scen_map = {s.scope_id: s for s in rep.restricted_scenarios}
        self.assertAlmostEqual(scen_map["SCEN_45l_frozen_va_comm"].bound_ms, 4.907, places=2)
        self.assertAlmostEqual(scen_map["SCEN_45l_mk_pure_dag_cp"].bound_ms, 7.699, places=3)

        # Regression guard for Astra v3 review: 45L SFA must NOT claim 4-VEC gather halves latency!
        sfa_row = next(h for h in rep.headroom_anatomy if "Pooled SFA" in h.component)
        self.assertNotIn("可压半", sfa_row.lever_assessment)
        self.assertIn("0.0106 ms", sfa_row.lever_assessment)

    def test_10t_w8_strict_150_lmhead_and_latest_p3_progression(self) -> None:
        rep = audit_10t_e56_w8()
        diag = rep.extra_diagnostics

        self.assertEqual(diag["lm_head_bytes"], 154880 * 6144 * 2)
        self.assertAlmostEqual(diag["lm_head_hbm_4t_ms"], 0.4758, places=3)
        self.assertGreater(diag["cube_8dp_64row_ms"], diag["cube_1dp_8row_ms"])

        self.assertEqual(
            [b.scope_id for b in rep.strict_bounds],
            [
                "A0_w8_math_min_backbone_8k",
                "A0_w8_math_min_with_lmhead_8k",
                "A0_w8_math_min_with_lmhead_255k",
            ],
        )
        self.assertAlmostEqual(rep.strict_bounds[0].bound_ms, 7.491, places=2)
        self.assertAlmostEqual(rep.strict_bounds[1].bound_ms, 7.967, places=2)
        self.assertAlmostEqual(rep.strict_bounds[2].bound_ms, 8.006, places=2)
        # 255K bound has NO 255K 8-card U yet -> speedup ceilings MUST be None!
        self.assertIsNone(rep.strict_bounds[2].speedup_ceiling_vs_mk)
        self.assertIsNone(rep.strict_bounds[2].speedup_ceiling_vs_va)

        # Latest Wave P4 Full ITL parsed from summary.json must strictly beat VA+MegaMoE (34.039 ms) & Phase 2 exact (36.259 ms)
        self.assertLess(rep.timing_boundaries["p4_round_itl_2row_ms"], rep.timing_boundaries["va_megamoe_ref_itl_ms"])
        self.assertLess(rep.timing_boundaries["p4_target_graph_ms"], rep.timing_boundaries["va_megamoe_ref_graph_ms"])
        self.assertLess(rep.timing_boundaries["p4_round_itl_2row_ms"], rep.timing_boundaries["p2_exact_round_itl_2row_ms"])
        self.assertAlmostEqual(rep.timing_boundaries["p4_round_itl_2row_ms"], 33.677, places=2)
        self.assertAlmostEqual(rep.timing_boundaries["p4_target_graph_ms"], 30.750, places=2)
        self.assertAlmostEqual(diag["li_255k_minus_8k_hbm_4t_ms"], 0.0393, places=3)
        self.assertGreater(diag["lm_head_cold_tbs_116"], 3.05)

        prev_exp = float("inf")
        for row in rep.committed_token_table:
            self.assertLess(row.expected_489_with_lmhead_ms_per_tok, prev_exp)
            self.assertLess(row.strict_min_with_lmhead_ms_per_tok, row.expected_489_with_lmhead_ms_per_tok)
            prev_exp = row.expected_489_with_lmhead_ms_per_tok

    def test_dspark7_progression_and_ascendc_kernel_brackets(self) -> None:
        stages, p4_meds = build_dspark7_eight_card_progression()
        self.assertEqual(len(stages), 13)  # 12 MK milestones (D2..Wave P4 Full) + 1 VA+MegaMoE reference
        mk_stages = [s for s in stages if not s.is_reference]
        va_ref = next(s for s in stages if s.is_reference)
        # Monotonic 2-row ITL improvement across all 12 MK milestones: D2 (60.9) -> ... -> Wave P4 Full (33.68)
        itls_2 = [s.itl_2row_p50_ms for s in mk_stages]
        self.assertEqual(itls_2, sorted(itls_2, reverse=True))
        self.assertLess(mk_stages[-1].itl_2row_p50_ms, va_ref.itl_2row_p50_ms)
        self.assertIn("prepare", p4_meds)
        self.assertIn("graph_device", p4_meds)
        self.assertIn("stage_stream", p4_meds)

        w7 = parse_wave7_applied_trace()
        self.assertAlmostEqual(w7["steady_span_p50_ms"], 30.285, places=2)
        self.assertEqual(w7["kda_side_late_count"], 0)
        self.assertGreaterEqual(len(w7["families"]), 17)

        brackets = build_all_kernel_brackets()
        by_id = {b.entry_id: b for b in brackets}
        self.assertEqual(len(brackets), 22)  # 18 DSpark-7 W8 (W13 & W2 K1 split cleanly!) + 4 classic 10T BS4 / 45L pillars

        # Verify L_A <= U <= T_cur for positive gain kernels with numeric L_A
        for eid in (
            "w8_w13_cube_ub_v2",
            "w8_w2_mxfp4_v2",
            "w8_kda_s0_direct",
            "w8_li_m8_v4",
            "w8_packed_shared_ffn",
            "w8_mhc_pre_norm_quant",
            "w8_expand_pool_wave8a",
            "w8_k5_mhc_split88",
            "w8_k1_w13_panel_nz",
            "w8_k1_w2_panel_nz",
            "w8_k7_c8_qb_tn512",
            "w8_p4_draft_fused_markov",
            "bs4_w13_owner1_pmu",
            "bs4_li_p8_reorder",
        ):
            b = by_id[eid]
            self.assertIsNotNone(b.u_proven)
            self.assertIsNotNone(b.l_bound)
            self.assertLessEqual(b.l_bound, b.u_proven)
            self.assertLessEqual(b.u_proven, b.t_cur)

        # Verify W8 LI M8 v4 Cube FP8 > 1x shared HBM
        li_w8 = by_id["w8_li_m8_v4"]
        self.assertAlmostEqual(li_w8.l_bound, 4.371, places=2)
        self.assertIn("Cube FP8", li_w8.l_bound_driver)

        # Verify negative counterexamples record regression or falsification
        fgb = by_id["w8_kda_fgb_pack_falsified"]
        self.assertLess(fgb.proven_saving or 0.0, 0.0)
        w8b = by_id["w8_mhc_32mix_fused_falsified"]
        self.assertLess(w8b.proven_saving or 0.0, -10.0)
        sfa_neg = by_id["w8_sfa_multihead_falsified"]
        self.assertEqual(sfa_neg.role, "falsified_counterexample")
        k2_neg = by_id["w8_k2_router_splitk_falsified"]
        self.assertLess(k2_neg.proven_saving or 0.0, 0.0)

    def test_markdown_render_contains_v5_brackets_and_wave_p4(self) -> None:
        reports = run_all_physical_audits(SheetHardwarePeaks())
        md = format_physical_audit_markdown(reports, include_brackets=True)
        for token in (
            "glm53_flash_10t_e56_bs4",
            "glm53_flash_45l_bs1",
            "glm53_flash_10t_e56_w8",
            "BS1 DSpark-7",
            "Wave P4 Full",
            "33.677",
            "30.750",
            "34.039",
            "28.356",
            "W13 MXFP4 Cube-UB v2",
            "mHC 8+8 兄妹拆分",
            "KDA S0 Direct",
            "0.0106 ms",
        ):
            self.assertIn(token, md)
        self.assertNotIn("四 VEC 真 gather 可压半", md)


if __name__ == "__main__":
    unittest.main()
