"""Unit tests for C5-B BusPhysicsV3: two-tier provenance, asymmetric L2 cliff, B_dup reconciliation, and N1 pipeline."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import unittest

from mk_sim.hardware_probe_profile import (
    load_hardware_probe_profile,
    validate_hardware_probe_profile,
)
from mk_sim.layout_rewrites.ds_v41_rules import (
    DSV41MegaMHCMegaGateSymmetricBufferRule,
    build_dsv41_megamhc_megagate_graph,
)
from mk_sim.layout_rewrites.rules import evaluate_rewrite
from mk_sim.route2 import (
    ASCEND950PR_V3_SPEC_DEFAULTS,
    DEFAULT_V3_SPEC_DEFAULTS,
    BusPhysicsV2,
    BusPhysicsV3,
    load_n1_calibration,
    validate_n1_calibration,
)
from mk_sim.route2.bus_physics_v3 import LEGACY_SPEC_L2_CEILING_GBPS


WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
PROFILE_116_PATH = (
    WORKSPACE_ROOT
    / "mk-hotswap"
    / "mk_hotswap"
    / "probe"
    / "profiles"
    / "ascend950dt_9581_116_cann921.json"
)
N1_PAIRED_118_PATH = (
    WORKSPACE_ROOT
    / "outputs"
    / "n1_onchip_pipeline_118_live"
    / "paired.json"
)


class TestBusPhysicsV3(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.profile_116 = load_hardware_probe_profile(PROFILE_116_PATH)
        cls.n1_118 = load_n1_calibration(N1_PAIRED_118_PATH)
        cls.bus_grade_m = BusPhysicsV3.from_hardware_profile(
            DEFAULT_V3_SPEC_DEFAULTS,
            measured_profile=cls.profile_116,
            n1_calibration=cls.n1_118,
        )
        cls.bus_spec_only = BusPhysicsV3.from_hardware_profile(
            DEFAULT_V3_SPEC_DEFAULTS,
            measured_profile=None,
            n1_calibration=None,
        )
        cls.bus_950pr = BusPhysicsV3.from_hardware_profile(
            ASCEND950PR_V3_SPEC_DEFAULTS,
            measured_profile=None,
            n1_calibration=None,
        )

    # ------------------------------------------------------------------
    # 1. Two-Tier Provenance (spec_default vs measured_override + 950PR)
    # ------------------------------------------------------------------

    def test_two_tier_provenance_spec_only_vs_grade_m(self) -> None:
        # Spec-only mode: zero overrides, all fields Grade D spec_default
        spec_sum = self.bus_spec_only.provenance_summary()
        self.assertEqual(spec_sum["mode"], "spec_default_only")
        self.assertEqual(spec_sum["override_count"], 0)
        self.assertIsNone(spec_sum["measured_profile_digest"])
        self.assertIsNone(spec_sum["n1_calibration_digest"])
        l2_def = self.bus_spec_only.provenance("l2_single_path_tbps")
        self.assertEqual(l2_def["source_tier"], "spec_default")
        self.assertEqual(l2_def["grade"], "D")
        self.assertAlmostEqual(l2_def["value"], 13.52, places=3)

        # Partial override: 116 probe only (no N1)
        bus_116_only = BusPhysicsV3.from_hardware_profile(
            DEFAULT_V3_SPEC_DEFAULTS,
            measured_profile=self.profile_116,
            n1_calibration=None,
        )
        self.assertEqual(bus_116_only.provenance("l2_single_path_tbps")["source_tier"], "measured_override")
        self.assertEqual(bus_116_only.provenance("l2_single_path_tbps")["grade"], "M")
        self.assertEqual(bus_116_only.provenance("onchip_pipeline_efficiency")["source_tier"], "spec_default")
        self.assertEqual(bus_116_only.provenance("cross_core_handshake_ns")["source_tier"], "spec_default")

        # Full Grade M override: 116 probe + 118 N1
        gm_sum = self.bus_grade_m.provenance_summary()
        self.assertEqual(gm_sum["mode"], "measured_override")
        self.assertEqual(gm_sum["measured_profile_digest"], self.profile_116.digest)
        self.assertEqual(gm_sum["n1_calibration_digest"], self.n1_118.digest)
        self.assertGreaterEqual(gm_sum["override_count"], 25)

        for field in (
            "dram_read_peak_tbps",
            "dram_mix_read_tbps",
            "dram_write_peak_tbps",
            "dram_rw_mixed_tbps",
            "per_cluster_read_gbps",
            "l2_single_path_tbps",
            "l2_aiv_cliff_mib",
            "l2_aic_cliff_mib",
            "hot_64b_atomic_ns",
            "atomic_independent_gbps",
            "onchip:L0C->UB:tbps",
            "onchip:UB->L1:tbps",
            "onchip_pipeline_efficiency",
            "cross_core_handshake_ns",
        ):
            prov = self.bus_grade_m.provenance(field)
            self.assertEqual(prov["source_tier"], "measured_override", field)
            self.assertEqual(prov["grade"], "M", field)

        # Check explicit 13.52 -> 5.2808 TB/s delta provenance
        l2_prov = self.bus_grade_m.provenance("l2_single_path_tbps")
        self.assertAlmostEqual(l2_prov["value"], 5.2808, places=3)
        self.assertAlmostEqual(l2_prov["default_value"], 13.52, places=3)
        self.assertLess(l2_prov["delta_vs_default_pct"], -60.0)

    def test_unseen_sku_950pr_and_partial_sdk_fallback(self) -> None:
        pr_sum = self.bus_950pr.provenance_summary()
        self.assertEqual(pr_sum["sku"], "Ascend950PR_9579")
        self.assertEqual(pr_sum["mode"], "spec_default_only")
        self.assertEqual(pr_sum["override_count"], 0)
        self.assertAlmostEqual(self.bus_950pr.config.dram_read_peak_gbps, 1600.0, places=3)
        self.assertAlmostEqual(self.bus_950pr.config.dram_write_gbps, 1480.0, places=3)
        self.assertAlmostEqual(self.bus_950pr.config.dram_rw_mixed_gbps, 1200.0, places=3)
        self.assertAlmostEqual(self.bus_950pr.config.l2_single_path_gbps, 5280.0, places=2)

        # Partial SDK unsupported_in_sdk route falls back cleanly to spec_default
        raw = copy.deepcopy(self.profile_116.raw)
        raw["onchip"]["L1->UB"] = {
            "route": "L1->UB",
            "case_name": "B3c L1 to UB",
            "pipe": "MTE1",
            "status": "unsupported_in_sdk",
            "cores": 32,
            "median_tbps": None,
            "min_tbps": None,
            "max_tbps": None,
            "iqr_tbps": None,
            "b_cycle_core": None,
            "notes": "unavailable",
        }
        partial_profile = validate_hardware_probe_profile(raw)
        bus_partial = BusPhysicsV3.from_hardware_profile(
            DEFAULT_V3_SPEC_DEFAULTS,
            measured_profile=partial_profile,
        )
        self.assertEqual(bus_partial.provenance("onchip:L1->UB:tbps")["source_tier"], "spec_default")
        self.assertEqual(bus_partial.provenance("onchip:L0C->UB:tbps")["source_tier"], "measured_override")

        # Also verify from_files convenience loader
        bus_files = BusPhysicsV3.from_files(
            DEFAULT_V3_SPEC_DEFAULTS,
            profile_path=PROFILE_116_PATH,
            n1_path=N1_PAIRED_118_PATH,
        )
        self.assertEqual(bus_files.config.measured_profile_digest, self.profile_116.digest)
        self.assertEqual(bus_files.config.n1_calibration_digest, self.n1_118.digest)

    # ------------------------------------------------------------------
    # 2. Asymmetric L2 Cliff, Cluster Scaling, and Atomic Contention
    # ------------------------------------------------------------------

    def test_asymmetric_l2_cliff_and_single_path_ceiling(self) -> None:
        bus = self.bus_grade_m
        self.assertAlmostEqual(bus.config.l2_single_path_gbps, 5280.8318, places=2)
        self.assertEqual(bus.config.l2_aiv_cliff_mib, 112.0)
        self.assertEqual(bus.config.l2_aic_cliff_mib, 160.0)

        # Well below both cliffs (64 MiB): both AIC and AIV sit on the 5.28 TB/s single-path plateau
        self.assertAlmostEqual(bus.effective_l2_read_gbps(64.0, "aic"), 5282.19, places=0)
        self.assertAlmostEqual(bus.effective_l2_read_gbps(64.0, "aiv"), 5279.47, places=0)
        self.assertGreater(bus.l2_hit_fraction(64.0, "aic"), 0.99)
        self.assertGreater(bus.l2_hit_fraction(64.0, "aiv"), 0.99)

        # At 112 MiB (AIV cliff): AIV drops to ~5.099 TB/s while AIC stays on 5.282 TB/s plateau
        bw_aiv_112 = bus.effective_l2_read_gbps(112.0, "aiv")
        bw_aic_112 = bus.effective_l2_read_gbps(112.0, "aic")
        self.assertAlmostEqual(bw_aiv_112, 5099.08, places=0)
        self.assertAlmostEqual(bw_aic_112, 5281.65, places=0)
        self.assertLess(bw_aiv_112, bw_aic_112 - 150.0)

        # At 128 MiB (nominal L2): asymmetric cliff is strongest (AIC ~5.28 TB/s vs AIV ~4.79 TB/s)
        bw_aiv_128 = bus.effective_l2_read_gbps(128.0, "aiv")
        bw_aic_128 = bus.effective_l2_read_gbps(128.0, "aic")
        bw_mix_128 = bus.effective_l2_read_gbps(128.0, "mix")
        self.assertAlmostEqual(bw_aiv_128, 4792.73, places=0)
        self.assertAlmostEqual(bw_aic_128, 5282.19, places=0)
        self.assertGreater(bw_aic_128 - bw_aiv_128, 450.0)
        self.assertTrue(bw_aiv_128 < bw_mix_128 < bw_aic_128)

        # At 160 MiB (AIC cliff): AIC drops to ~4.80 TB/s
        bw_aic_160 = bus.effective_l2_read_gbps(160.0, "aic")
        self.assertAlmostEqual(bw_aic_160, 4800.32, places=0)
        self.assertLess(bw_aic_160, 4900.0)

        # At 256 MiB+: fully spilled to DRAM (4.041 / 4.012 / 3.977 TB/s)
        self.assertAlmostEqual(bus.effective_l2_read_gbps(256.0, "aic"), 4041.04, places=0)
        self.assertAlmostEqual(bus.effective_l2_read_gbps(256.0, "aiv"), 4012.28, places=0)
        self.assertAlmostEqual(bus.effective_l2_read_gbps(256.0, "mix"), 3977.10, places=0)
        self.assertAlmostEqual(bus.l2_hit_fraction(256.0, "mix"), 0.0, places=6)

        # Analytical fallback on 950PR (no sweep_curve) preserves asymmetric cliff & monotonicity
        pr_aic_128 = self.bus_950pr.effective_l2_read_gbps(128.0, "aic")
        pr_aiv_128 = self.bus_950pr.effective_l2_read_gbps(128.0, "aiv")
        pr_aiv_256 = self.bus_950pr.effective_l2_read_gbps(256.0, "aiv")
        self.assertGreater(pr_aic_128, pr_aiv_128)
        self.assertAlmostEqual(pr_aic_128, 5280.0, places=1)
        self.assertAlmostEqual(pr_aiv_256, 1600.0, places=1)

    def test_cluster_scaling_and_atomic_contention(self) -> None:
        bus = self.bus_grade_m
        self.assertAlmostEqual(bus.config.per_cluster_read_gbps, 164.8391, places=3)
        # Unsaturated cluster scaling: 1, 8, 16 clusters scale linearly at 164.84 GB/s/cluster
        self.assertAlmostEqual(bus.read_rate([0]), 164.8391, places=2)
        self.assertAlmostEqual(bus.read_rate(range(8)), 8 * 164.8391, places=1)
        self.assertAlmostEqual(bus.read_rate(range(16)), 16 * 164.8391, places=1)
        # 32 clusters: DRAM-capped at 4.041 TB/s when working_set_mib=None, L2-capped at ~5.275 TB/s when ws=64 MiB
        self.assertAlmostEqual(bus.read_rate(range(32)), 4041.0445, places=2)
        self.assertAlmostEqual(bus.read_rate(range(32), working_set_mib=64.0), 32 * 164.8391, places=1)
        # Shared cluster between AIC 0 and AIV 0/1 counts as 1 cluster
        self.assertAlmostEqual(bus.read_rate([0], [0, 1]), 164.8391, places=2)

        # Hot 64B atomic contention (45.51 ns) vs independent atomic bandwidth (1755.19 GB/s)
        self.assertAlmostEqual(bus.estimate_atomic_sync_us(1, hot_contended=True), 0.045508, places=5)
        self.assertAlmostEqual(bus.estimate_atomic_sync_us(4, hot_contended=True), 4 * 0.045508256, places=5)
        self.assertEqual(bus.estimate_atomic_sync_us(0, hot_contended=True), 0.0)
        # Large independent atomic burst is bandwidth-limited at 1755.19 GB/s
        ind_us = bus.estimate_atomic_sync_us(10000, hot_contended=False, payload_bytes=64)
        self.assertAlmostEqual(ind_us, (10000 * 64) / (1000.0 * 1755.18694), places=5)

    # ------------------------------------------------------------------
    # 3. No B_dup Double-Penalization Conservation Invariant
    # ------------------------------------------------------------------

    def test_b_dup_reconciliation_no_double_penalization(self) -> None:
        v2 = BusPhysicsV2()
        v3 = self.bus_grade_m

        rec_dram = v3.reconcile_b_dup(working_set_mib=None, core_type="mix", baseline_v2=v2)
        rec_l2 = v3.reconcile_b_dup(working_set_mib=64.0, core_type="mix", baseline_v2=v2)

        self.assertTrue(rec_dram.double_penalization_avoided)
        self.assertTrue(rec_l2.double_penalization_avoided)

        # Verify explicit 13.52 -> 5.28 compression factor (~2.56x) and naive double-penalization trap (~1222 GB/s)
        self.assertAlmostEqual(rec_dram.legacy_spec_l2_gbps, LEGACY_SPEC_L2_CEILING_GBPS, places=1)
        self.assertAlmostEqual(rec_dram.l2_ceiling_compression_factor, 13520.0 / 5280.8318, places=3)
        self.assertGreater(rec_dram.l2_ceiling_compression_factor, 2.5)
        self.assertLess(rec_dram.naive_double_penalized_b_dup_gbps, 1300.0)

        # Reconciled B_dup matches Grade M DRAM duplex (3025.1 GB/s) and scales cleanly in L2 (~3953 GB/s <= 5281 GB/s)
        self.assertAlmostEqual(rec_dram.reconciled_b_dup_gbps, 3025.10, places=1)
        self.assertGreater(rec_l2.reconciled_b_dup_gbps, rec_dram.reconciled_b_dup_gbps)
        self.assertLessEqual(rec_l2.reconciled_b_dup_gbps, v3.config.l2_single_path_gbps)
        self.assertAlmostEqual(rec_dram.bus_efficiency, 3025.10 / 4041.0445, places=4)

        # DRAM-bound V3 vs V2 ratios stay tightly within [0.90, 1.10] — NEVER 2.5x over-prediction!
        self.assertTrue(0.90 <= rec_dram.v3_over_v2_dram_read_ratio <= 1.10)
        self.assertTrue(0.90 <= rec_dram.v3_over_v2_dram_write_ratio <= 1.10)
        self.assertTrue(0.90 <= rec_dram.v3_over_v2_dram_duplex_ratio <= 1.10)

        # Verify actual duration calls across DRAM-bound and L2-resident traffic regimes
        size_256m = 256 << 20
        v3_dram_read_us = v3.duration(size_256m, 0, 32, 0, working_set_mib=256.0, core_type="aic")
        self.assertAlmostEqual(size_256m / v3_dram_read_us / 1e6, 4.0410, places=3)

        v3_dram_write_us = v3.duration(0, size_256m, 0, 64, working_set_mib=256.0, core_type="aiv")
        self.assertAlmostEqual(size_256m / v3_dram_write_us / 1e6, 3.7698, places=3)

        v3_dram_dup_us = v3.duration(size_256m, size_256m, 32, 64, working_set_mib=256.0, core_type="mix")
        self.assertAlmostEqual((2 * size_256m) / v3_dram_dup_us / 1e6, 3.0251, places=3)

        # L2-resident (64 MiB) must be strictly faster than DRAM-bound and match 5.28 TB/s ceiling
        size_64m = 64 << 20
        v3_l2_read_us = v3.duration(size_64m, 0, 32, 0, working_set_mib=64.0, core_type="aic")
        self.assertAlmostEqual(size_64m / v3_l2_read_us / 1e6, 32 * 0.1648391, places=3)
        v3_l2_dup_us = v3.duration(size_64m // 2, size_64m // 2, 32, 64, working_set_mib=64.0, core_type="mix")
        v3_dram_same_dup_us = v3.duration(size_64m // 2, size_64m // 2, 32, 64, working_set_mib=256.0, core_type="mix")
        self.assertLess(v3_l2_dup_us, v3_dram_same_dup_us)

    # ------------------------------------------------------------------
    # 4. N1 Continuous On-Chip Pipeline Reproduction & Generalization
    # ------------------------------------------------------------------

    def test_n1_three_arm_reproduction_within_tight_tolerance(self) -> None:
        bus = self.bus_grade_m
        payload_1mib = 1 << 20

        # Direct on-chip chain estimator (single vs double)
        single_us = bus.estimate_onchip_chain_us(payload_1mib, double_buffered=False, include_handshake=True)
        double_us = bus.estimate_onchip_chain_us(payload_1mib, double_buffered=True, include_handshake=True)
        self.assertAlmostEqual(single_us, self.n1_118.onchip_single_us, delta=0.005)
        self.assertAlmostEqual(double_us, self.n1_118.onchip_double_us, delta=0.005)

        # Full GM/L2 vs On-Chip scissor comparison at N1 1 MiB L2-resident point
        sc_double = bus.estimate_gm_vs_onchip_scissor_us(
            payload_1mib, working_set_mib=16.0, core_type="aiv", double_buffered=True
        )
        sc_single = bus.estimate_gm_vs_onchip_scissor_us(
            payload_1mib, working_set_mib=16.0, core_type="aiv", double_buffered=False
        )

        # Tight reproduction of N1 118 medians: 1.5373 vs 0.9064 vs 0.4528 us
        self.assertAlmostEqual(sc_double.gm_l2_us, 1.5373, delta=0.005)
        self.assertAlmostEqual(sc_double.onchip_single_us, 0.9064, delta=0.005)
        self.assertAlmostEqual(sc_double.onchip_double_us, 0.4528, delta=0.005)
        self.assertAlmostEqual(sc_double.effective_pipeline_efficiency, 0.5010, delta=0.002)
        self.assertAlmostEqual(sc_double.single_speedup, 1.6942, delta=0.01)
        self.assertAlmostEqual(sc_double.double_speedup, 3.3981, delta=0.02)
        self.assertAlmostEqual(sc_double.double_vs_single_speedup, 2.0042, delta=0.01)
        self.assertAlmostEqual(sc_single.scissor_gain_us, 0.6301, delta=0.005)
        self.assertAlmostEqual(sc_double.scissor_gain_us, 1.0846, delta=0.005)
        self.assertAlmostEqual(float(sc_double), sc_double.scissor_gain_us, places=9)

    def test_n1_handshake_bounding_and_generalization_to_950pr(self) -> None:
        # 1. Under high speculative overlap efficiency (0.85), double-buffered latency MUST be
        #    bounded below by cross-core handshake floor (small payload) and bottleneck hop (large payload)
        spec_hi_eta = dict(DEFAULT_V3_SPEC_DEFAULTS)
        spec_hi_eta["onchip_pipeline_efficiency"] = 0.85
        spec_hi_eta["cross_core_handshake_ns"] = 297.287
        bus_hi = BusPhysicsV3.from_hardware_profile(spec_hi_eta, measured_profile=self.profile_116)

        small_bd = bus_hi.estimate_onchip_chain_breakdown(64 << 10, double_buffered=True, include_handshake=True)
        self.assertTrue(small_bd.handshake_floor_applied)
        self.assertAlmostEqual(small_bd.total_us, 0.297287, places=5)

        large_bd = bus_hi.estimate_onchip_chain_breakdown(16 << 20, double_buffered=True, include_handshake=True)
        self.assertTrue(large_bd.transfer_floor_applied)
        self.assertAlmostEqual(large_bd.total_us, large_bd.transfer_bottleneck_us, places=6)

        # Without handshake, latency drops cleanly without negative artifacts
        no_hs_us = self.bus_grade_m.estimate_onchip_chain_us(1 << 20, double_buffered=True, include_handshake=False)
        with_hs_us = self.bus_grade_m.estimate_onchip_chain_us(1 << 20, double_buffered=True, include_handshake=True)
        self.assertGreater(no_hs_us, 0.0)
        self.assertLess(no_hs_us, with_hs_us)

        # 2. Asymmetric cliff & DRAM spill generalization on 950DT
        sc_aic_128 = self.bus_grade_m.estimate_gm_vs_onchip_scissor_us(1 << 20, 128.0, "aic", True)
        sc_aiv_128 = self.bus_grade_m.estimate_gm_vs_onchip_scissor_us(1 << 20, 128.0, "aiv", True)
        sc_dram_256 = self.bus_grade_m.estimate_gm_vs_onchip_scissor_us(1 << 20, 256.0, "aiv", True)
        self.assertGreater(sc_aiv_128.gm_l2_us, sc_aic_128.gm_l2_us)
        self.assertGreater(sc_dram_256.scissor_gain_us, sc_aiv_128.scissor_gain_us)

        # 3. Ascend 950PR (1.6 TB/s HBM) DRAM-bound scissor amplification
        sc_pr_l2 = self.bus_950pr.estimate_gm_vs_onchip_scissor_us(1 << 20, 16.0, "aiv", True)
        sc_pr_dram = self.bus_950pr.estimate_gm_vs_onchip_scissor_us(1 << 20, 256.0, "aiv", True)
        self.assertGreater(sc_pr_dram.gm_l2_us, sc_pr_l2.gm_l2_us + 1.0)
        self.assertGreater(sc_pr_dram.scissor_gain_us, sc_dram_256.scissor_gain_us + 1.0)
        self.assertGreater(sc_pr_dram.double_speedup, 5.0)

        # 4. Scaling monotonically with payload_bytes (256 KiB < 1 MiB < 4 MiB)
        s_256k = self.bus_grade_m.estimate_gm_vs_onchip_scissor_us(256 << 10, 64.0, "aiv", True)
        s_1m = self.bus_grade_m.estimate_gm_vs_onchip_scissor_us(1 << 20, 64.0, "aiv", True)
        s_4m = self.bus_grade_m.estimate_gm_vs_onchip_scissor_us(4 << 20, 64.0, "aiv", True)
        self.assertTrue(s_256k.onchip_us < s_1m.onchip_us < s_4m.onchip_us)
        self.assertTrue(s_256k.gm_l2_us < s_1m.gm_l2_us < s_4m.gm_l2_us)
        self.assertTrue(s_256k.scissor_gain_us < s_1m.scissor_gain_us < s_4m.scissor_gain_us)

    # ------------------------------------------------------------------
    # 5. Backward Compatibility, Drop-In Integration, and Input Guards
    # ------------------------------------------------------------------

    def test_zero_mutation_of_bus_physics_v2_and_dropin_bridges(self) -> None:
        v2 = BusPhysicsV2()
        self.assertEqual((v2.B_R, v2.B_W, v2.b_r1, v2.b_w1, v2.B_dup), (3880, 3650, 165, 211, 3130))
        self.assertAlmostEqual(v2.duration(256 << 20, 0, 32, 0), (256 << 20) / 3880000.0, places=9)
        self.assertAlmostEqual(v2.duration(256 << 20, 256 << 20, 32, 64), (512 << 20) / 3130000.0, places=9)

        # Export BusPhysicsV2 snapshot from BusPhysicsV3
        v2_from_v3 = self.bus_grade_m.to_bus_physics_v2()
        self.assertIsInstance(v2_from_v3, BusPhysicsV2)
        self.assertAlmostEqual(v2_from_v3.B_R, 4041.0445, places=3)
        self.assertAlmostEqual(v2_from_v3.B_dup, 3025.1000, places=3)

        # Drop-in integration with C1/C4 ScissorBandwidthModel & evaluate_rewrite
        bw_l2 = self.bus_grade_m.to_scissor_bandwidth_model(working_set_mib=64.0, core_type="aiv", spill_tier="l2")
        bw_cliff = self.bus_grade_m.to_scissor_bandwidth_model(working_set_mib=128.0, core_type="aiv", spill_tier="l2")
        self.assertGreater(bw_l2.l2_tbps, bw_cliff.l2_tbps)
        graph = build_dsv41_megamhc_megagate_graph(m=16)
        rule = DSV41MegaMHCMegaGateSymmetricBufferRule()
        res_l2 = evaluate_rewrite(rule, graph, bandwidth_model=bw_l2)
        res_cliff = evaluate_rewrite(rule, graph, bandwidth_model=bw_cliff)
        self.assertTrue(res_l2.legality_ok)
        self.assertTrue(res_cliff.legality_ok)
        self.assertGreater(res_cliff.estimated_scissor_gain_us, res_l2.estimated_scissor_gain_us)

    def test_input_validation_guards(self) -> None:
        bus = self.bus_grade_m
        with self.assertRaises(ValueError):
            bus.duration(1024, 0, 0, 0)
        with self.assertRaises(ValueError):
            bus.duration(-1, 0, 1, 0)
        with self.assertRaises(ValueError):
            bus.effective_l2_read_gbps(-1.0, "aiv")
        with self.assertRaises(ValueError):
            bus.effective_l2_read_gbps(64.0, "gpu")
        with self.assertRaises(ValueError):
            bus.read_rate([32])
        with self.assertRaises(ValueError):
            bus.estimate_onchip_chain_us(-64)
        with self.assertRaises(ValueError):
            bus.estimate_atomic_sync_us(-1)
        with self.assertRaises(ValueError):
            validate_n1_calibration({"median": {"A": -1.0, "single": 0.9, "double": 0.45, "handshake": 0.3}})
        with self.assertRaises(KeyError):
            bus.provenance("nonexistent_field")


if __name__ == "__main__":
    unittest.main()
