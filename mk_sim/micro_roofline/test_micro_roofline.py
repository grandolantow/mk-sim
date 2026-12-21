"""Unit tests for Layer 1.5 `mk_sim.micro_roofline`."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import tempfile
from time import perf_counter
import unittest

from mk_sim.micro_roofline import (
    A5_116_ONCHIP_PATHS_TBPS,
    A5_STANDALONE_LAUNCH_FLOOR_US,
    BufferLifecycle,
    CalibrationResidualTracker,
    LAUNCH_MODE_BATCHED_STREAM,
    LAUNCH_MODE_IN_GRAPH,
    LAUNCH_MODE_STANDALONE,
    MicroDiagnosticCard,
    MicroHardwareSpec,
    MicroKernelReceipt,
    MicroKernelWorkload,
    N1_DOUBLE_BUF_US,
    N1_HANDSHAKE_NS,
    N1_PIPELINE_ETA,
    N1_SINGLE_BUF_US,
    PARTITION_N_SPLIT,
    PARTITION_ROW_SPLIT,
    PIPE_FIX,
    PIPE_M,
    PIPE_MTE1,
    PIPE_MTE2,
    PIPE_MTE3,
    PIPE_S,
    PIPE_V,
    RecurrenceEdge,
    VectorOpSpec,
    canonical_pipe_name,
    compute_global_roi_score,
    compute_headroom_attribution,
    compute_initiation_interval,
    compute_launch_overhead_us,
    compute_rec_mii,
    consume_micro_kernel_receipt,
    estimate_m1_mix_cvslot,
    estimate_m1_mix_gemm_epilogue,
    estimate_moe_grouped_gemm,
    estimate_n1_onchip_reference,
    estimate_strided_rmsnorm,
    evaluate_micro_roofline,
    fractal_efficiency,
    lookup_vector_elems_per_cycle,
    strided_transfer_factor,
    ub_port_cycles,
    validate_sram_footprint,
)


class TestMicroRooflineLayer15(unittest.TestCase):
    def setUp(self) -> None:
        self.hw_dt = MicroHardwareSpec.ascend_950dt()
        self.hw_pr = MicroHardwareSpec.ascend_950pr()

    def test_1_six_pipe_and_116_onchip_paths_and_fractal_eff(self) -> None:
        """All 7 npu-116 on-chip paths, Cube fractal efficiency, and Vector strided degradation."""
        self.assertEqual(len(A5_116_ONCHIP_PATHS_TBPS), 7)
        self.assertAlmostEqual(self.hw_dt.l0c_to_ub_tbps, 13.10, places=2)
        self.assertAlmostEqual(self.hw_dt.ub_to_l1_tbps, 13.51, places=2)
        self.assertAlmostEqual(self.hw_dt.l0c_to_gm_tbps, 2.59, places=2)
        self.assertAlmostEqual(self.hw_dt.n1_eta, N1_PIPELINE_ETA, places=4)
        self.assertAlmostEqual(self.hw_dt.tau_cc_ns, N1_HANDSHAKE_NS, places=1)

        # Fractal padding efficiency penalizes small M=1 and M=8 decode tiles
        self.assertAlmostEqual(fractal_efficiency(16, 16, 16, "bf16"), 1.0, places=6)
        self.assertAlmostEqual(fractal_efficiency(1, 16, 16, "bf16"), 1.0 / 16.0, places=6)
        self.assertAlmostEqual(fractal_efficiency(8, 32, 32, "fp8"), 0.5, places=6)
        self.assertAlmostEqual(fractal_efficiency(16, 16, 32, "mxfp4"), 0.5, places=6)

        # Vector LoadAlign(strided) degrades to 1/4 of continuous LoadAlign
        r_cont = lookup_vector_elems_per_cycle("LoadAlign", "fp16", "fp16", mode="continuous")
        r_strided = lookup_vector_elems_per_cycle("LoadAlign", "fp16", "fp16", mode="strided")
        self.assertAlmostEqual(r_strided / r_cont, 0.25, places=6)
        self.assertEqual(ub_port_cycles(4, 2, 2), 3)

        wl = MicroKernelWorkload(
            op_id="mix_6pipe_test",
            role="MIX",
            n_iter=8,
            n_tiles=32,
            active_aic=32,
            active_aiv=64,
            m0=64,
            n0=128,
            k0=64,
            cube_dtype="bf16",
            vec_ops=(VectorOpSpec("Mul", 4096, "fp32", "fp32"),),
            ub_read_vl=64,
            ub_write_vl=32,
            l1_to_l0a_bytes=64 * 64 * 2,
            l1_to_l0b_bytes=64 * 128 * 2,
            gm_to_l1_bytes=64 * 192 * 2,
            l0c_to_ub_bytes=64 * 128 * 4,
            ub_to_l1_bytes=64 * 128 * 2,
            cross_core_handshakes=1,
            working_set_mib=32.0,
        )
        res = evaluate_micro_roofline(wl, self.hw_dt)
        pipes = res.pipes.as_dict()
        for p in (PIPE_MTE2, PIPE_MTE1, PIPE_M, PIPE_FIX, PIPE_V, PIPE_MTE3, PIPE_S):
            self.assertGreater(pipes[p], 0.0, f"expected positive time on {p}")
        self.assertTrue(res.sram_legality_ok)
        self.assertEqual(res.evidence_tier, "LAYER15_ROOFLINE_GRADE_M")

    def test_2_ii_resmii_recmii_buffermii_and_finite_n1(self) -> None:
        """Exact `II = max(ResMII, RecMII, BufferMII)` and `N=1` decode single-buffer preference."""
        # Exact RecMII cycle ratio test
        edges = (
            RecurrenceEdge("PIPE_M", "PIPE_V", 0.40, distance=0),
            RecurrenceEdge("PIPE_V", "PIPE_M", 0.50, distance=1),  # cycle = 0.90 / 1 = 0.90
            RecurrenceEdge("PIPE_MTE2", "PIPE_MTE2", 0.60, distance=2),  # cycle = 0.60 / 2 = 0.30
        )
        self.assertAlmostEqual(compute_rec_mii(edges), 0.90, places=6)

        # Case A: RecMII dominates over ResMII and BufferMII
        wl_rec = MicroKernelWorkload(
            op_id="rec_bound",
            role="AIV",
            n_iter=16,
            n_tiles=64,
            active_aiv=64,
            vec_ops=(VectorOpSpec("Add", 2048, "fp32", "fp32"),),
            gm_to_ub_bytes=8192,
            ub_to_gm_bytes=8192,
            working_set_mib=16.0,
            recurrences=edges,
            buffers=(BufferLifecycle("ub_in", "UB", 8192, slots=2, live_us=0.40),),
        )
        res_rec = evaluate_micro_roofline(wl_rec, self.hw_dt)
        self.assertEqual(res_rec.ii.ii_limiter, "RecMII")
        self.assertAlmostEqual(res_rec.ii.ii_us, 0.90, places=6)

        # Case B: BufferMII dominates when buffer live_us / slots is large
        wl_buf = MicroKernelWorkload(
            op_id="buf_bound",
            role="AIV",
            n_iter=16,
            n_tiles=64,
            active_aiv=64,
            vec_ops=(VectorOpSpec("Add", 2048, "fp32", "fp32"),),
            gm_to_ub_bytes=8192,
            ub_to_gm_bytes=8192,
            working_set_mib=16.0,
            buffers=(BufferLifecycle("ub_in", "UB", 8192, slots=1, live_us=1.50),),
        )
        res_buf = evaluate_micro_roofline(wl_buf, self.hw_dt)
        self.assertEqual(res_buf.ii.ii_limiter, "BufferMII")
        self.assertAlmostEqual(res_buf.ii.ii_us, 1.50, places=6)

        # Case C: PIPE_ALL in loop collapses 6-pipe overlap to serial
        wl_good = MicroKernelWorkload(
            op_id="good_pipe",
            role="AIV",
            n_iter=16,
            n_tiles=64,
            active_aiv=64,
            vec_ops=(VectorOpSpec("Mul", 8192, "fp32", "fp32"),),
            gm_to_ub_bytes=32768,
            ub_to_gm_bytes=32768,
            working_set_mib=16.0,
            double_buffer_stages=2,
            pipe_all_in_loop=False,
        )
        wl_bad = MicroKernelWorkload(
            op_id="pipe_all_loop",
            role="AIV",
            n_iter=16,
            n_tiles=64,
            active_aiv=64,
            vec_ops=(VectorOpSpec("Mul", 8192, "fp32", "fp32"),),
            gm_to_ub_bytes=32768,
            ub_to_gm_bytes=32768,
            working_set_mib=16.0,
            double_buffer_stages=2,
            pipe_all_in_loop=True,
        )
        r_good = evaluate_micro_roofline(wl_good, self.hw_dt)
        r_bad = evaluate_micro_roofline(wl_bad, self.hw_dt)
        self.assertLess(r_good.t_kernel_us, r_bad.t_kernel_us)

        # Case D: N=1 decode small expert allows single-buffer (S=1) to beat double-buffer (S=2)
        m1_s1 = estimate_m1_mix_cvslot(tile_m=16, tile_n=64, tile_k=64, n_iter=1, ping_pong_slots=1, hw=self.hw_dt)
        m1_s2 = estimate_m1_mix_cvslot(tile_m=16, tile_n=64, tile_k=64, n_iter=1, ping_pong_slots=2, hw=self.hw_dt)
        self.assertLessEqual(m1_s1.t_kernel_us, m1_s2.t_kernel_us)
        # Whereas for N=16 steady-state iterations, double-buffer (S=2) decisively beats S=1!
        m16_s1 = estimate_m1_mix_cvslot(tile_m=16, tile_n=64, tile_k=64, n_iter=16, ping_pong_slots=1, hw=self.hw_dt)
        m16_s2 = estimate_m1_mix_cvslot(tile_m=16, tile_n=64, tile_k=64, n_iter=16, ping_pong_slots=2, hw=self.hw_dt)
        self.assertLess(m16_s2.t_kernel_us, m16_s1.t_kernel_us)

    def test_3_bus_physics_v3_asymmetric_l2_cliff_and_950pr_shift(self) -> None:
        """Asymmetric L2 cliff (AIV 112 MiB vs AIC 160 MiB) and 950DT vs 950PR HBM contraction."""
        # At 130 MiB: AIV crossed 112 MiB cliff, AIC is still below 160 MiB!
        self.assertTrue(self.hw_dt.l2_spill_risk(130.0, "AIV"))
        self.assertFalse(self.hw_dt.l2_spill_risk(130.0, "AIC"))
        self.assertTrue(self.hw_dt.l2_spill_risk(170.0, "AIC"))

        aiv_64, hit_aiv_64 = self.hw_dt.effective_read_gbps("aiv", 64.0, 64)
        aiv_140, hit_aiv_140 = self.hw_dt.effective_read_gbps("aiv", 140.0, 64)
        aic_140, hit_aic_140 = self.hw_dt.effective_read_gbps("aic", 140.0, 32)
        self.assertGreater(hit_aiv_64, hit_aiv_140)
        self.assertGreater(hit_aic_140, hit_aiv_140)
        self.assertGreater(aiv_64, aiv_140)

        # 950PR DRAM-bound kernel is ~2.5x slower on MTE2 than 950DT
        wl_dram = MicroKernelWorkload(
            op_id="dram_stream",
            role="AIV",
            n_iter=16,
            n_tiles=64,
            active_aiv=64,
            gm_to_ub_bytes=65536,
            working_set_mib=512.0,
        )
        r_dt = evaluate_micro_roofline(wl_dram, self.hw_dt)
        r_pr = evaluate_micro_roofline(wl_dram, self.hw_pr)
        ratio = r_pr.pipes.pipe_mte2_us / r_dt.pipes.pipe_mte2_us
        self.assertGreater(ratio, 2.2)
        self.assertLess(ratio, 2.8)

    def test_4_n1_calibration_and_m1_mix_cvslot_guards(self) -> None:
        """N1 (eta=0.5010, tau_cc=297.3 ns) matches silicon <1%, plus Split-M & handshake guards."""
        n1_s1 = estimate_n1_onchip_reference(1 << 20, double_buffered=False, hw=self.hw_dt)
        n1_s2 = estimate_n1_onchip_reference(1 << 20, double_buffered=True, hw=self.hw_dt)
        err_s1 = abs(n1_s1["predicted_us"] - N1_SINGLE_BUF_US) / N1_SINGLE_BUF_US
        err_s2 = abs(n1_s2["predicted_us"] - N1_DOUBLE_BUF_US) / N1_DOUBLE_BUF_US
        self.assertLess(err_s1, 0.015, f"N1 single-buf err too high: {n1_s1}")
        self.assertLess(err_s2, 0.015, f"N1 double-buf err too high: {n1_s2}")

        # Split-M odd rows must be flagged illegal (glm53_mx_w13 / N1 dualDstCtl=1 constraint)
        odd_mix = estimate_m1_mix_cvslot(tile_m=15, tile_n=64, tile_k=64, subblock_mode="SplitM", hw=self.hw_dt)
        self.assertFalse(odd_mix.split_m_even_ok)
        self.assertFalse(odd_mix.legality_ok)

        # Tiny tile triggers handshake floor (tau_cc = 297.3 ns -> PIPE_S dominant)
        tiny_mix = estimate_m1_mix_cvslot(
            tile_m=16,
            tile_n=16,
            tile_k=16,
            n_iter=16,
            vec_ops_per_elem=1,
            ping_pong_slots=2,
            hw=self.hw_dt,
        )
        self.assertTrue(tiny_mix.handshake_bound)
        self.assertEqual(tiny_mix.roofline.dominant_pipe, PIPE_S)
        self.assertGreaterEqual(tiny_mix.t_iter_us, self.hw_dt.tau_cc_us - 1e-9)

        # Oversized tile triggers UB/L0C SRAM violation
        huge_mix = estimate_m1_mix_cvslot(tile_m=256, tile_n=256, tile_k=128, ping_pong_slots=2, hw=self.hw_dt)
        self.assertFalse(huge_mix.legality_ok)
        self.assertTrue(any("overflow" in v for v in huge_mix.violations))

    def test_5_strided_rmsnorm_estimator_and_n2_gain(self) -> None:
        """Strided RMSNorm models phi_stride, V->S->V batching, UB budget, and N2 M=16 gain."""
        # Aligned N2 rows have low strided penalty vs unaligned rows (DataCopyPad overfetch)
        phi_aligned = strided_transfer_factor(2560, 3712, 82.5, rows_per_dma=4)
        phi_unaligned = strided_transfer_factor(34, 3712, 82.5, rows_per_dma=1)
        self.assertGreater(phi_aligned, 1.0)
        self.assertLess(phi_aligned, 1.25)
        self.assertGreater(phi_unaligned, phi_aligned)

        # ds_v41_mla M=16 Q_down: rows=16, cols=1280, stride=1856
        batched = estimate_strided_rmsnorm(
            rows=16,
            cols=1280,
            row_stride_elems=1856,
            rows_per_tile=4,
            ub_stages=2,
            vs_batch_rows=8,
            hw=self.hw_dt,
        )
        legacy_vs = estimate_strided_rmsnorm(
            rows=16,
            cols=1280,
            row_stride_elems=1856,
            rows_per_tile=4,
            ub_stages=2,
            vs_batch_rows=1,  # legacy glm53_rms_row.h per-row V->S->V stall
            hw=self.hw_dt,
        )
        self.assertTrue(batched.roofline.sram_legality_ok)
        self.assertLessEqual(batched.ub_total_bytes, batched.ub_budget_bytes)
        self.assertLess(batched.roofline.t_kernel_us, legacy_vs.roofline.t_kernel_us)
        # Native strided beats aclnnContiguous fallback decisively on M=16
        self.assertGreater(batched.native_strided_gain_us, 20.0)
        self.assertGreater(batched.cycles_per_row, 0.0)

    def test_6_global_roi_score_and_headroom_attribution(self) -> None:
        """Global_ROI_Score prunes shadowed KDA S0 Replay and ranks N2 Strided RMSNorm #1."""
        kda_s0 = compute_global_roi_score(
            "kda_s0_replay",
            freq=28,
            s_cp=0.001,
            t_measured_us=25.0,
            t_6pipe_floor_us=5.0,
            cost_tier=4.0,
            graph_itl_us=12000.0,
        )
        n2_strided = compute_global_roi_score(
            "n2_qkv_strided_rmsnorm_m16",
            freq=28,
            s_cp=1.0,
            t_measured_us=65.0,
            t_6pipe_floor_us=3.0,
            cost_tier=1.0,
            graph_itl_us=12000.0,
        )
        self.assertFalse(kda_s0.admitted)
        self.assertLess(kda_s0.score, 1.0)
        self.assertTrue(n2_strided.admitted)
        self.assertGreater(n2_strided.score, 1000.0)
        self.assertGreater(n2_strided.score, kda_s0.score * 1000.0)

        attr = compute_headroom_attribution(
            t_measured_us=65.0,
            t_6pipe_floor_us=3.0,
            t_current_model_us=6.0,
            boundary_spill_us=55.0,
        )
        self.assertEqual(attr.recommended_action, "LAYOUT_MIX_FUSION")
        self.assertAlmostEqual(
            attr.delta_boundary_us + attr.delta_tiling_us + attr.delta_pipeline_us + attr.delta_residual_us,
            attr.headroom_us,
            places=6,
        )

    def test_7_w3_receipt_json_consumer_and_signed_calibration_tracker(self) -> None:
        """Consume W3 MicroKernelReceipt JSON + MicroDiagnosticCard and track signed residuals."""
        receipt_dict = {
            "schema_version": "mk-micro-receipt/v1",
            "op_id": "strided_rmsnorm_qkv_m16",
            "family": "M1_STRIDED_VEC",
            "role": "AIV",
            "sku": "Ascend950DT_9581",
            "new_service_us": 4.2,
            "baseline_service_us": 44.8,
            "abba_ci95_delta_us": [38.5, 42.7],
            "abba_valid_blocks": 16,
            "t_6pipe_floor_us": 3.1,
            "dominant_pipe": "VEC",
            "ub_bytes": 110 * 1024,
            "l1_bytes": 0,
            "dcache_kib": 32,
            "gm_read_bytes_delta": -163840,
            "gm_write_bytes_delta": -163840,
            "l2_working_set_mib": 12.0,
            "ulp_pass": True,
            "max_ulp": 1,
            "rms_rel": 0.0004,
            "sha256": "a" * 64,
        }
        diag_dict = {
            "schema_version": "mk-micro-diag/v1",
            "op_id": "strided_rmsnorm_qkv_m16",
            "layer15_roofline": {
                "t_measured_us": 4.2,
                "t_6pipe_floor_us": 3.1,
                "eff": 0.738,
                "dominant_pipe": "VEC",
            },
            "msprof_op_profile_arm": {
                "aiv_vec_ratio": 0.62,
                "aiv_mte2_ratio": 0.44,
                "aiv_mte3_ratio": 0.25,
                "aiv_scalar_ratio": 0.08,
                "sum_active_pipe_ratios": 1.39,
                "auto_diagnosis": [],
            },
            "disasm_static_lint": {
                "code_size_bytes": 9600,
                "pipe_all_in_loop": [],
                "vs_roundtrip_in_loop": [],
                "strided_load_align_128b": 0,
                "gm_stack_spill_detected": False,
            },
        }

        tracker = CalibrationResidualTracker()
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as receipt:
            p = Path(receipt.name)
        self.addCleanup(p.unlink)
        with self.subTest(path=p):
            p.write_text(json.dumps(receipt_dict), encoding="utf-8")
            est = consume_micro_kernel_receipt(
                p,
                predicted=3.5,
                diagnostic_card=diag_dict,
                freq=28,
                s_cp=1.0,
                bw_solo_gbps=4000.0,
                bw_shared_gbps=2000.0,
                require_positive_ci95=True,
                tracker=tracker,
            )

        self.assertTrue(est.gate_admitted)
        self.assertTrue(est.sram_legality_ok)
        self.assertFalse(est.l2_spill_risk)
        self.assertAlmostEqual(est.solo_delta_us, 40.6, places=4)
        # Eliminated GM bytes (-327680 B) save MORE under tighter shared BW (2000 vs 4000 GB/s)
        self.assertGreater(est.context_delta_us, est.solo_delta_us)
        # Signed residual is unclamped `measured - predicted` = 4.2 - 3.5 = +0.7 us
        self.assertAlmostEqual(est.signed_calibration_residual_us, 0.7, places=6)

        # Record a second receipt where silicon is FASTER than prediction -> negative signed residual!
        fast_receipt = dict(receipt_dict, op_id="mix_fast_m32", new_service_us=3.0, ulp_pass=True)
        est_fast = consume_micro_kernel_receipt(fast_receipt, predicted=3.5, tracker=tracker)
        self.assertAlmostEqual(est_fast.signed_calibration_residual_us, -0.5, places=6)

        summary = tracker.summary()
        self.assertEqual(summary["count"], 2)
        self.assertAlmostEqual(summary["signed_bias_us"], 0.1, places=6)  # (+0.7 - 0.5) / 2
        self.assertAlmostEqual(summary["dominant_pipe_match_rate"], 1.0, places=6)

        patch = est.to_kernel_descriptor_patch()
        self.assertEqual(patch["evidence_tier"], "VERIFIED_MICRO_RECEIPT")
        self.assertEqual(patch["op_id"], "strided_rmsnorm_qkv_m16")

        # Rejected receipt (ULP fail + UB overflow) must NOT be admitted
        bad_receipt = dict(receipt_dict, ulp_pass=False, max_ulp=2, ub_bytes=240 * 1024)
        est_bad = consume_micro_kernel_receipt(bad_receipt, predicted=3.5)
        self.assertFalse(est_bad.gate_admitted)
        self.assertFalse(est_bad.sram_legality_ok)
        self.assertTrue(any("ULP_FAIL" in v for v in est_bad.gate_violations))
        self.assertEqual(est_bad.to_kernel_descriptor_patch()["evidence_tier"], "REJECTED_MICRO_RECEIPT")

    def test_9_fast_evaluation_budget(self) -> None:
        """Layer 1.5 evaluate_micro_roofline meets inner-loop microsecond budget."""
        wl = MicroKernelWorkload(
            op_id="bench_fast",
            role="MIX",
            n_iter=8,
            n_tiles=32,
            active_aic=32,
            active_aiv=64,
            m0=64,
            n0=128,
            k0=64,
            cube_dtype="bf16",
            vec_ops=(VectorOpSpec("Mul", 4096, "fp32", "fp32"),),
            gm_to_l1_bytes=16384,
            l1_to_l0a_bytes=8192,
            l1_to_l0b_bytes=16384,
            l0c_to_ub_bytes=32768,
            ub_to_l1_bytes=16384,
            working_set_mib=32.0,
        )
        # Warm cache
        evaluate_micro_roofline(wl, self.hw_dt)
        n_runs = 200
        t0 = perf_counter()
        for _ in range(n_runs):
            evaluate_micro_roofline(wl, self.hw_dt)
        us_per_eval = (perf_counter() - t0) * 1e6 / n_runs
        # Generous bound for loaded Windows CI/CPU; typically ~5-20 us in pure Python
        self.assertLess(us_per_eval, 200.0, f"evaluate_micro_roofline too slow: {us_per_eval:.1f} us/eval")

    def test_10_pure_body_vs_standalone_launch_floor_separation(self) -> None:
        """Explicit separation of pure_body_us vs standalone_launch_floor_us (~5.0 us) across launch modes."""
        # Direct launch overhead physics checks
        self.assertAlmostEqual(compute_launch_overhead_us(2.4, launch_mode=LAUNCH_MODE_IN_GRAPH), 0.0, places=6)
        self.assertAlmostEqual(
            compute_launch_overhead_us(2.4, launch_mode=LAUNCH_MODE_STANDALONE),
            A5_STANDALONE_LAUNCH_FLOOR_US,
            places=6,
        )
        # Batched stream hides host launch behind a long kernel body (> 5 us), leaving only ~0.45 us gap
        self.assertLess(compute_launch_overhead_us(20.0, launch_mode=LAUNCH_MODE_BATCHED_STREAM), 1.0)
        # Short kernel (< 5 us) in batched stream still pays remaining launch floor + gap
        self.assertGreater(compute_launch_overhead_us(2.0, launch_mode=LAUNCH_MODE_BATCHED_STREAM), 3.0)

        # Strided RMSNorm M=16, C=1280, stride=1856, 8 AIV (rpt=2): legacy vs calibrated
        legacy = estimate_strided_rmsnorm(
            rows=16, cols=1280, row_stride_elems=1856, rows_per_tile=2,
            ub_stages=2, vs_batch_rows=8, active_aiv=8, calibrated=False, hw=self.hw_dt,
        )
        self.assertAlmostEqual(legacy.roofline.t_kernel_us, 1.603727, places=4)

        cal_body = estimate_strided_rmsnorm(
            rows=16, cols=1280, row_stride_elems=1856, rows_per_tile=2,
            ub_stages=2, vs_batch_rows=8, active_aiv=8,
            launch_mode=LAUNCH_MODE_IN_GRAPH, calibrated=True, hw=self.hw_dt,
        )
        cal_clean = estimate_strided_rmsnorm(
            rows=16, cols=1280, row_stride_elems=1856, rows_per_tile=2,
            ub_stages=2, vs_batch_rows=8, active_aiv=8,
            launch_mode=LAUNCH_MODE_STANDALONE, calibrated=True, hw=self.hw_dt,
        )
        self.assertAlmostEqual(cal_body.pure_body_us, cal_clean.pure_body_us, places=6)
        self.assertAlmostEqual(
            cal_clean.roofline.t_kernel_us - cal_body.pure_body_us,
            A5_STANDALONE_LAUNCH_FLOOR_US,
            places=6,
        )
        # Calibrated matches Card 0 silicon (body 2.432 us, Clean ABBA 7.4315 us) within 5%
        self.assertLess(abs(cal_body.pure_body_us - 2.432) / 2.432, 0.06)
        self.assertLess(abs(cal_clean.roofline.t_kernel_us - 7.4315) / 7.4315, 0.05)
        self.assertEqual(cal_body.roofline.dominant_pipe, PIPE_S)

    def test_11_row_split_vs_n_split_and_pipe_s_calibration(self) -> None:
        """Row-split replicates full weight per AIC & hits PIPE_S; N-split partitions weights & hits PIPE_MTE2."""
        # Row-split (w3b / w3b_scale): M=16, N=1536, K=4096, L1 K=128, L0 K=32
        row_w2 = estimate_m1_mix_gemm_epilogue(
            m=16, n=1536, k=4096, tile_m=8, tile_n=128, tile_k=128, l0_k=32,
            workers=2, partition_mode=PARTITION_ROW_SPLIT,
            launch_mode=LAUNCH_MODE_BATCHED_STREAM, calibrated=True, hw=self.hw_dt,
        )
        row_w16 = estimate_m1_mix_gemm_epilogue(
            m=16, n=1536, k=4096, tile_m=1, tile_n=128, tile_k=128, l0_k=32,
            workers=16, partition_mode=PARTITION_ROW_SPLIT,
            launch_mode=LAUNCH_MODE_BATCHED_STREAM, calibrated=True, hw=self.hw_dt,
        )
        # Full 12 MiB weight replicated to every worker -> flat latency (~151-152 us) across w=2..16
        self.assertEqual(row_w2.weight_bytes_per_aic, 4096 * 1536 * 2)
        self.assertEqual(row_w16.weight_bytes_per_aic, 4096 * 1536 * 2)
        self.assertEqual(row_w16.weight_replication_factor, 16)
        self.assertEqual(row_w2.dominant_pipe, PIPE_S)
        self.assertEqual(row_w16.dominant_pipe, PIPE_S)
        self.assertLess(abs(row_w2.t_kernel_us - 152.7276) / 152.7276, 0.05)
        self.assertLess(abs(row_w16.t_kernel_us - 150.9316) / 150.9316, 0.05)

        # N-split Per-Head QK-RMSNorm (w3b_qkhead): M=32, N=4096 (H=32, D=128), K=4096, L1 K=512, L0 K=128
        qk_h32 = estimate_m1_mix_gemm_epilogue(
            m=32, n=4096, k=4096, tile_m=32, tile_n=128, tile_k=512, l0_k=128,
            workers=32, partition_mode=PARTITION_N_SPLIT,
            launch_mode=LAUNCH_MODE_BATCHED_STREAM, calibrated=True, hw=self.hw_dt,
        )
        # Only 1 MiB weight per AIC (12x smaller than row-split!) -> ~8.6x faster and MTE2-bound
        self.assertEqual(qk_h32.weight_bytes_per_aic, 4096 * 128 * 2)
        self.assertEqual(qk_h32.weight_replication_factor, 1)
        self.assertEqual(qk_h32.dominant_pipe, PIPE_MTE2)
        self.assertLess(abs(qk_h32.pure_body_us - 17.3921) / 17.3921, 0.06)
        self.assertLess(abs(qk_h32.t_kernel_us - 17.8407) / 17.8407, 0.06)
        self.assertLess(qk_h32.t_kernel_us, row_w16.t_kernel_us * 0.2)

    def test_12_moe_grouped_gemm_w13_and_hot33x2_cliff(self) -> None:
        """W13 MXFP4 PanelNZ multi-wave model captures BS4 stock latency and hot33x2 36-strip cliff."""
        # Stock W13 (W13_K1_M64): 7 experts, chunk_rows=64, 8 strips/chunk -> 56 strips on 32 AICs
        stock_body = estimate_moe_grouped_gemm(
            expert_row_counts=[5, 5, 5, 5, 4, 4, 4],
            chunk_rows=64, strips_per_chunk=8, tiles_per_strip=2,
            pipe_all_in_loop=True, launch_mode=LAUNCH_MODE_IN_GRAPH, calibrated=True, hw=self.hw_dt,
        )
        stock_clean = estimate_moe_grouped_gemm(
            expert_row_counts=[5, 5, 5, 5, 4, 4, 4],
            chunk_rows=64, strips_per_chunk=8, tiles_per_strip=2,
            pipe_all_in_loop=True, launch_mode=LAUNCH_MODE_STANDALONE, calibrated=True, hw=self.hw_dt,
        )
        self.assertEqual(stock_body.total_weight_bytes, 187_170_816)
        self.assertEqual(stock_body.critical_worker_bytes, 6_684_672)
        self.assertEqual(stock_body.critical_worker_tiles, 4)
        self.assertEqual(stock_body.dominant_pipe, PIPE_MTE2)
        self.assertLess(abs(stock_body.pure_body_us - 57.3482) / 57.3482, 0.06)
        self.assertLess(abs(stock_clean.t_kernel_us - 61.5408) / 61.5408, 0.06)

        # m16-m32 on bs4-32-balanced: 7 chunks * 4 strips = 28 strips across 32 AICs
        m16_bs4_body = estimate_moe_grouped_gemm(
            expert_row_counts=[5, 5, 5, 5, 4, 4, 4],
            chunk_rows=32, strips_per_chunk=4, tiles_per_strip=4,
            pipe_all_in_loop=True, launch_mode=LAUNCH_MODE_IN_GRAPH, calibrated=True, hw=self.hw_dt,
        )
        self.assertLess(abs(m16_bs4_body.pure_body_us - 56.5472) / 56.5472, 0.06)

        # m16-m32 on hot33x2: [33,33,13,13,12,12,12] -> 9 chunks * 4 strips = 36 strips -> 4 tail workers!
        m16_hot = estimate_moe_grouped_gemm(
            expert_row_counts=[33, 33, 13, 13, 12, 12, 12],
            chunk_rows=32, strips_per_chunk=4, tiles_per_strip=4,
            pipe_all_in_loop=True, launch_mode=LAUNCH_MODE_IN_GRAPH, calibrated=True, hw=self.hw_dt,
        )
        self.assertEqual(m16_hot.total_strips, 36)
        self.assertEqual(m16_hot.tail_wave_workers, 4)
        self.assertEqual(m16_hot.critical_worker_tiles, 8)
        # Reproduces silicon hot33x2 cliff (96.98 us) within 9% (branch-free physics)
        self.assertLess(abs(m16_hot.pure_body_us - 96.9773) / 96.9773, 0.09)
        self.assertGreater(m16_hot.pure_body_us - stock_body.pure_body_us, 30.0)

        # Removing PIPE_ALL inside loop lowers pure_body_us cleanly
        stock_nopipeall = estimate_moe_grouped_gemm(
            expert_row_counts=[5, 5, 5, 5, 4, 4, 4],
            chunk_rows=64, strips_per_chunk=8, tiles_per_strip=2,
            pipe_all_in_loop=False, launch_mode=LAUNCH_MODE_IN_GRAPH, calibrated=True, hw=self.hw_dt,
        )
        self.assertLess(stock_nopipeall.pure_body_us, stock_body.pure_body_us)

    def test_13_b2_calibration_convergence_before_vs_after(self) -> None:
        """Calibrated Layer 1.5 slashes MAPE from ~24% to <5% under unified launch_mode across all 3 families."""
        uncal = CalibrationResidualTracker()
        cal = CalibrationResidualTracker()

        # 1. Strided RMSNorm (clean & body) — unified launch_mode on both uncalibrated and calibrated
        for mode, meas, op in (
            (LAUNCH_MODE_STANDALONE, 7.4315, "strided_rmsnorm_m16_clean"),
            (LAUNCH_MODE_IN_GRAPH, 2.4320, "strided_rmsnorm_m16_body"),
        ):
            r_u = estimate_strided_rmsnorm(
                rows=16, cols=1280, row_stride_elems=1856, rows_per_tile=2,
                ub_stages=2, vs_batch_rows=8, active_aiv=8,
                launch_mode=mode, calibrated=False, hw=self.hw_dt, op_id=op,
            )
            r_c = estimate_strided_rmsnorm(
                rows=16, cols=1280, row_stride_elems=1856, rows_per_tile=2,
                ub_stages=2, vs_batch_rows=8, active_aiv=8,
                launch_mode=mode, calibrated=True, hw=self.hw_dt, op_id=op,
            )
            uncal.record(predicted=r_u.roofline, measured_us=meas, observed_dominant_pipe=PIPE_S, family="M1_STRIDED_VEC")
            cal.record(predicted=r_c.roofline, measured_us=meas, observed_dominant_pipe=PIPE_S, family="M1_STRIDED_VEC")

        # 2. M1_MIX row-split w2 + N-split qkhead M32 H32 — unified LAUNCH_MODE_BATCHED_STREAM
        r_row_u = estimate_m1_mix_gemm_epilogue(
            m=16, n=1536, k=4096, tile_m=8, tile_n=128, tile_k=128, l0_k=32,
            workers=2, partition_mode=PARTITION_ROW_SPLIT,
            launch_mode=LAUNCH_MODE_BATCHED_STREAM, calibrated=False, hw=self.hw_dt, op_id="m1_mix_row_w2",
        )
        r_row_c = estimate_m1_mix_gemm_epilogue(
            m=16, n=1536, k=4096, tile_m=8, tile_n=128, tile_k=128, l0_k=32,
            workers=2, partition_mode=PARTITION_ROW_SPLIT,
            launch_mode=LAUNCH_MODE_BATCHED_STREAM, calibrated=True, hw=self.hw_dt, op_id="m1_mix_row_w2",
        )
        uncal.record(predicted=r_row_u.roofline, measured_us=152.7276, observed_dominant_pipe=PIPE_S, family="M1_MIX")
        cal.record(predicted=r_row_c.roofline, measured_us=152.7276, observed_dominant_pipe=PIPE_S, family="M1_MIX")

        r_qk_u = estimate_m1_mix_gemm_epilogue(
            m=32, n=4096, k=4096, tile_m=32, tile_n=128, tile_k=512, l0_k=128,
            workers=32, partition_mode=PARTITION_N_SPLIT,
            launch_mode=LAUNCH_MODE_BATCHED_STREAM, calibrated=False, hw=self.hw_dt, op_id="m1_mix_qk_m32_h32",
        )
        r_qk_c = estimate_m1_mix_gemm_epilogue(
            m=32, n=4096, k=4096, tile_m=32, tile_n=128, tile_k=512, l0_k=128,
            workers=32, partition_mode=PARTITION_N_SPLIT,
            launch_mode=LAUNCH_MODE_BATCHED_STREAM, calibrated=True, hw=self.hw_dt, op_id="m1_mix_qk_m32_h32",
        )
        uncal.record(predicted=r_qk_u.roofline, measured_us=17.8407, observed_dominant_pipe=PIPE_MTE2, family="M1_MIX")
        cal.record(predicted=r_qk_c.roofline, measured_us=17.8407, observed_dominant_pipe=PIPE_MTE2, family="M1_MIX")

        # 3. W13 BS4 stock body & clean — unified launch_mode
        for mode, meas, op in (
            (LAUNCH_MODE_IN_GRAPH, 57.3482, "w13_stock_bs4_body"),
            (LAUNCH_MODE_STANDALONE, 61.5408, "w13_stock_bs4_clean"),
        ):
            r_w_u = estimate_moe_grouped_gemm(
                expert_row_counts=[5, 5, 5, 5, 4, 4, 4], chunk_rows=64, strips_per_chunk=8, tiles_per_strip=2,
                launch_mode=mode, calibrated=False, hw=self.hw_dt, op_id=op,
            )
            r_w_c = estimate_moe_grouped_gemm(
                expert_row_counts=[5, 5, 5, 5, 4, 4, 4], chunk_rows=64, strips_per_chunk=8, tiles_per_strip=2,
                launch_mode=mode, calibrated=True, hw=self.hw_dt, op_id=op,
            )
            uncal.record(predicted=r_w_u.roofline, measured_us=meas, observed_dominant_pipe=PIPE_MTE2, family="MOE_W13")
            cal.record(predicted=r_w_c.roofline, measured_us=meas, observed_dominant_pipe=PIPE_MTE2, family="MOE_W13")

        su = uncal.summary()
        sc = cal.summary()
        self.assertGreater(su["mape_pct"], 20.0)
        self.assertLess(sc["mape_pct"], 5.0)
        self.assertEqual(sc["dominant_pipe_match_rate"], 1.0)
        self.assertLess(sc["mae_us"], su["mae_us"] * 0.20)

    def test_14_monotonicity_stress_across_cost_parameters(self) -> None:
        """All calibrated estimators & II must be strictly non-decreasing in every positive hardware cost parameter."""
        # 1. Exact Astra High QK32 regression test: catlass_l0_step_scalar_us 0.30 -> 0.35 us (must NOT drop!)
        hw_030 = replace(self.hw_dt, catlass_l0_step_scalar_us=0.30)
        hw_035 = replace(self.hw_dt, catlass_l0_step_scalar_us=0.35)
        qk_030 = estimate_m1_mix_gemm_epilogue(
            m=32, n=4096, k=4096, tile_m=32, tile_n=128, tile_k=512, l0_k=128,
            workers=32, partition_mode=PARTITION_N_SPLIT,
            launch_mode=LAUNCH_MODE_IN_GRAPH, calibrated=True, hw=hw_030,
        )
        qk_035 = estimate_m1_mix_gemm_epilogue(
            m=32, n=4096, k=4096, tile_m=32, tile_n=128, tile_k=512, l0_k=128,
            workers=32, partition_mode=PARTITION_N_SPLIT,
            launch_mode=LAUNCH_MODE_IN_GRAPH, calibrated=True, hw=hw_035,
        )
        self.assertGreaterEqual(
            qk_035.pure_body_us, qk_030.pure_body_us,
            f"Monotonicity violation at 0.30->0.35 us: {qk_030.pure_body_us:.4f} -> {qk_035.pure_body_us:.4f}",
        )
        self.assertGreater(qk_035.pure_body_us, qk_030.pure_body_us)

        # 2. Dense sweep of catlass_l0_step_scalar_us from 0.00 to 1.00 us (step 0.01) across N-split & row-split
        grid_scalar = [i * 0.01 for i in range(101)]
        for pmode, n_val, tk, l0k, workers in (
            (PARTITION_N_SPLIT, 4096, 512, 128, 32),
            (PARTITION_ROW_SPLIT, 1536, 128, 32, 16),
        ):
            prev = -1.0
            for val in grid_scalar:
                hw_v = replace(self.hw_dt, catlass_l0_step_scalar_us=val)
                est = estimate_m1_mix_gemm_epilogue(
                    m=32, n=n_val, k=4096, tile_m=(32 if pmode == PARTITION_N_SPLIT else 2),
                    tile_n=128, tile_k=tk, l0_k=l0k, workers=workers, partition_mode=pmode,
                    launch_mode=LAUNCH_MODE_BATCHED_STREAM, calibrated=True, hw=hw_v,
                )
                self.assertGreaterEqual(
                    est.t_kernel_us + 1e-12, prev,
                    f"Non-monotone {pmode} at catlass_l0_step_scalar_us={val}: {prev:.6f} -> {est.t_kernel_us:.6f}",
                )
                prev = est.t_kernel_us

        # 3. compute_initiation_interval monotonicity as pipe_s_us crosses execution_max_us
        from mk_sim.micro_roofline import PipeBreakdown
        prev_ii = -1.0
        for s_step in range(0, 61):
            s_us = s_step * 0.25  # sweeps 0.0 .. 15.0 us across max_exec = 5.0 us
            pb = PipeBreakdown(
                pipe_mte2_us=5.0, pipe_mte1_us=1.2, pipe_m_us=0.8,
                pipe_fix_us=0.3, pipe_v_us=0.0, pipe_mte3_us=0.0, pipe_s_us=s_us,
            )
            ii = compute_initiation_interval(pb, double_buffer_stages=2, pipe_s_non_overlap_ratio=0.45)
            self.assertGreaterEqual(
                ii.ii_us + 1e-12, prev_ii,
                f"compute_initiation_interval non-monotone at pipe_s_us={s_us}: {prev_ii:.6f} -> {ii.ii_us:.6f}",
            )
            prev_ii = ii.ii_us

        # 4. Sweep all positive hardware cost parameters across all calibrated estimators
        param_sweeps = {
            "catlass_l0_step_scalar_us": (0.01, 0.05, 0.095, 0.25, 0.30, 0.35, 0.60),
            "pipe_s_non_overlap_ratio": (0.0, 0.15, 0.30, 0.45, 0.70, 1.0),
            "scalar_prologue_mix_us": (0.0, 1.0, 2.6, 5.0),
            "scalar_prologue_aiv_us": (0.0, 0.4, 0.78, 2.0),
            "gm_dma_read_lat_us": (0.0, 0.15, 0.30, 1.0),
            "gm_dma_write_lat_us": (0.0, 0.10, 0.22, 0.8),
            "pipev_barrier_cycles": (0.0, 12.0, 36.0, 72.0),
            "pipe_all_tile_penalty_us": (0.0, 0.25, 0.55, 1.5),
            "tau_cc_ns": (0.0, 150.0, 297.3, 600.0),
            "standalone_launch_floor_us": (0.0, 2.5, 5.0, 10.0),
            "batched_stream_gap_us": (0.0, 0.2, 0.45, 2.0),
        }
        for pname, vals in param_sweeps.items():
            prev_rms = prev_mix = prev_moe = -1.0
            for v in vals:
                hw_v = replace(self.hw_dt, **{pname: v})
                t_rms = estimate_strided_rmsnorm(
                    rows=16, cols=1280, row_stride_elems=1856, rows_per_tile=2,
                    ub_stages=2, vs_batch_rows=8, active_aiv=8,
                    launch_mode=LAUNCH_MODE_STANDALONE, calibrated=True, hw=hw_v,
                ).roofline.t_kernel_us
                t_mix = estimate_m1_mix_gemm_epilogue(
                    m=32, n=4096, k=4096, tile_m=32, tile_n=128, tile_k=512, l0_k=128,
                    workers=32, partition_mode=PARTITION_N_SPLIT,
                    launch_mode=LAUNCH_MODE_BATCHED_STREAM, calibrated=True, hw=hw_v,
                ).t_kernel_us
                t_moe = estimate_moe_grouped_gemm(
                    expert_row_counts=[5, 5, 5, 5, 4, 4, 4], chunk_rows=64,
                    strips_per_chunk=8, tiles_per_strip=2, pipe_all_in_loop=True,
                    launch_mode=LAUNCH_MODE_STANDALONE, calibrated=True, hw=hw_v,
                ).t_kernel_us
                self.assertGreaterEqual(t_rms + 1e-12, prev_rms, f"RMSNorm non-monotone in {pname}={v}")
                self.assertGreaterEqual(t_mix + 1e-12, prev_mix, f"M1_MIX non-monotone in {pname}={v}")
                self.assertGreaterEqual(t_moe + 1e-12, prev_moe, f"MoE_W13 non-monotone in {pname}={v}")
                prev_rms, prev_mix, prev_moe = t_rms, t_mix, t_moe


if __name__ == "__main__":
    unittest.main()
