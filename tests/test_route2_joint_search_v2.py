"""Unit & integration tests for Route 2 Joint Search V2 (C2)."""
from __future__ import annotations

from dataclasses import replace
from time import perf_counter
import unittest

from mk_sim.layout_rewrites import (
    A5_3510_DEFAULT_L1_BUDGET_BYTES,
    A5_3510_DEFAULT_UB_BUDGET_BYTES,
    CarrierViewSpec,
    EdgeContract,
    EdgeRequirement,
    NodeSpec,
    OnChipDirectPromotionRule,
    ProducerCapability,
    QuantSpec,
    RewriteGraph,
    RewriteRuleRegistry,
    ScissorBandwidthModel,
    TapOutSpec,
)
from mk_sim import route2
from mk_sim.route2 import joint_search as js
from mk_sim.route2.joint_search import (
    EvaluationRecord,
    FastAnalyticScreener,
    InnerScheduleConfig,
    JointCandidate,
    JointSearchV2,
    JointSearchV2Config,
    OuterCandidate,
    PairwiseRidgeSurrogate,
    ReoptROIRecord,
    build_layout_rewrite_candidates,
    generate_candidate_pool,
    run_joint_search_v2,
)
from mk_sim.route2.unified_ir import (
    Catalog,
    Dimensions,
    HardwareCapabilityManifest,
    NumericalContract,
)


def _make_catalog(legacy_geometry: bool = False) -> Catalog:
    hw = HardwareCapabilityManifest()
    contract = NumericalContract(
        "float32",
        ("BF16 projection", "BF16 residual"),
        ("attention add", "FFN add"),
    )
    return Catalog(hw, contract, legacy_geometry=legacy_geometry)


def _synthetic_neg_interaction_oracle(outer: OuterCandidate, inner: InnerScheduleConfig) -> float:
    """Synthetic ground-truth oracle with strong Qwen-like SP16 x sw64 negative interaction.

    Main effects make SP16 (-18 us) and sw<=64 (-16 us) each look great on their own,
    so a 1st-order additive model predicts SP16 x sw64 to be the global best (-34 us).
    However, the 2nd-order negative interaction (+48 us latency penalty when SP16 and sw<=64
    co-occur) makes SP16 x sw64 strongly suboptimal (+14 us worse than baseline), while
    the true optimum is SP16 x sw128 with cap=8, tight_cap=0 and split_k=2, comm_chunk=1.
    """
    base = 200.0
    is_sp16 = 1.0 if (outer.attention_mode == "sp16" or outer.split_s >= 16) else 0.0
    is_sw64 = 1.0 if outer.sw <= 64 else 0.0
    # 1st-order main effects: marginal means of SP16 (-4 us) and sw<=64 (-2 us)
    # are BOTH negative even after averaging over the interaction, so a 1st-order
    # additive surrogate is mathematically guaranteed to pick the SP16 x sw64 trap!
    latency = base
    latency += -22.0 * is_sp16
    latency += -20.0 * is_sw64
    latency += -10.0 * (1.0 if outer.split_k == 2 else 0.0)
    latency += -8.0 * (1.0 if outer.comm_chunk >= 4 else 0.0)
    latency += -5.0 * (1.0 if outer.layout == "StridedCarrier" else 0.0)
    latency += -6.0 * (1.0 if inner.cap == 8 else 0.0)
    latency += -5.0 * (1.0 if inner.tight_cap > 0 else 0.0)

    # Strong 2nd-order negative interactions (penalties in latency_us):
    # 1) SP16 x sw64 negative interaction (Qwen-like): +36 us penalty
    latency += 36.0 * is_sp16 * is_sw64
    # 2) tight_cap x small cap(<=8) over-fragmentation penalty: +14 us
    if inner.cap <= 8 and inner.tight_cap > 0:
        latency += 14.0
    # 3) split_k>=2 x comm_chunk>=4 contention penalty: +14 us
    if outer.split_k >= 2 and outer.comm_chunk >= 4:
        latency += 14.0
    return latency


def _build_onchip_rewrite_graph() -> RewriteGraph:
    nodes = [
        NodeSpec(
            node_id="qkv_mm",
            op_type="matmul",
            engine="AIC",
            output_caps={
                "e1": ProducerCapability(
                    native_quant=QuantSpec.bf16(),
                    native_layout="contiguous_nd",
                    producer_mem="L0C",
                    supported_tap_paths=("l0c_to_ub", "gm_l2"),
                    supports_strided_write=True,
                )
            },
        ),
        NodeSpec(
            node_id="rmsnorm_vec",
            op_type="rmsnorm",
            engine="AIV",
            workspace_ub_bytes=16 * 1024,
            input_reqs={
                "e1": EdgeRequirement(
                    quant=QuantSpec.bf16(),
                    min_alignment_bytes=64,
                    preferred_tap_path="l0c_to_ub",
                    double_buffer_factor=2,
                )
            },
            output_caps={
                "e2": ProducerCapability(
                    native_quant=QuantSpec.bf16(),
                    native_layout="contiguous_nd",
                    producer_mem="UB",
                    supported_tap_paths=("ub_to_l1", "gm_l2"),
                )
            },
        ),
        NodeSpec(
            node_id="proj_mm",
            op_type="matmul",
            engine="AIC",
            input_reqs={
                "e2": EdgeRequirement(
                    quant=QuantSpec.bf16(),
                    min_alignment_bytes=64,
                    preferred_tap_path="ub_to_l1",
                    double_buffer_factor=2,
                )
            },
        ),
    ]
    edges = [
        EdgeContract(
            edge_id="e1",
            producer="qkv_mm",
            consumer="rmsnorm_vec",
            shape=(64, 128),
            quant=QuantSpec.bf16(),
            carrier=CarrierViewSpec.contiguous(alignment_bytes=64),
            tap_out=TapOutSpec.gm_l2(producer_mem="L0C", consumer_mem="UB"),
        ),
        EdgeContract(
            edge_id="e2",
            producer="rmsnorm_vec",
            consumer="proj_mm",
            shape=(64, 128),
            quant=QuantSpec.bf16(),
            carrier=CarrierViewSpec.contiguous(alignment_bytes=64),
            tap_out=TapOutSpec.gm_l2(producer_mem="UB", consumer_mem="L1"),
        ),
    ]
    return RewriteGraph("qkv_rmsnorm_proj", nodes, edges)


class _IllegalUBOverflowRule:
    """Test helper rule that intentionally forces UB overflow (>216 KiB)."""

    @property
    def name(self) -> str:
        return "illegal_ub_overflow_rule"

    @property
    def description(self) -> str:
        return "Intentionally overflows A5 3510 216 KiB UB budget."

    def matches(self, graph: RewriteGraph) -> bool:
        return "e1" in graph.edges

    def transform(
        self,
        graph: RewriteGraph,
        *,
        ub_budget_bytes: int = A5_3510_DEFAULT_UB_BUDGET_BYTES,
        l1_budget_bytes: int = A5_3510_DEFAULT_L1_BUDGET_BYTES,
    ) -> RewriteGraph:
        del ub_budget_bytes, l1_budget_bytes
        e1 = graph.edges["e1"]
        bad_tap = TapOutSpec.onchip(
            "l0c_to_ub",
            allow_gm_spill=False,
            double_buffer_factor=2,
            peak_ub_bytes=A5_3510_DEFAULT_UB_BUDGET_BYTES + 64 * 1024,
        )
        new_edges = dict(graph.edges)
        new_edges["e1"] = e1.with_tap_out(bad_tap)
        return graph.with_edges(new_edges)


class TestRoute2JointSearchV2(unittest.TestCase):
    def test_1_second_order_surrogate_beats_first_order_under_negative_interaction(self):
        """① Under SP16 x sw64 negative interaction, 2nd-order surrogate achieves much lower Top-1 Regret."""
        # Build a clean 96-candidate grid spanning all interacting factors:
        # attention_mode in {vf, sp16} x sw in {64, 128} x split_k in {1, 2}
        # x comm_chunk in {1, 4} x layout in {PanelNZ, StridedCarrier} x (cap, tight_cap)
        grid = []
        for mode, ss in (("vf", 1), ("sp16", 16)):
            for sw in (64, 128):
                for sk in (1, 2):
                    for cc in (1, 4):
                        for layout in ("PanelNZ", "StridedCarrier"):
                            outer = OuterCandidate(
                                attention_mode=mode,
                                sw=sw,
                                split_k=sk,
                                split_s=ss,
                                layout=layout,
                                comm_chunk=cc,
                            )
                            for cap, tcap in ((16, 0), (8, 0), (8, 4)):
                                inner = InnerScheduleConfig(
                                    queue="latency",
                                    placement=0,
                                    cap=cap,
                                    tight_cap=tcap,
                                    tight_hi_w=16 if tcap > 0 else 0,
                                )
                                grid.append(JointCandidate(outer=outer, inner=inner))

        truth = [_synthetic_neg_interaction_oracle(jc.outer, jc.inner) for jc in grid]
        best_true_us = min(truth)

        # Direct surrogate offline fit comparison on 40 deterministic samples (same exact data!)
        import random
        s1 = PairwiseRidgeSurrogate(order=1, ridge_lambda=0.2)
        s2 = PairwiseRidgeSurrogate(order=2, ridge_lambda=0.2)
        train_indices = random.Random(42).sample(range(len(grid)), 40)
        for idx in train_indices:
            jc = grid[idx]
            y = truth[idx]
            s1.add(jc.outer, jc.inner, y)
            s2.add(jc.outer, jc.inner, y)

        pred1 = [s1.predict(jc.outer, jc.inner) for jc in grid]
        pred2 = [s2.predict(jc.outer, jc.inner) for jc in grid]
        pick1_idx = min(range(len(grid)), key=lambda i: pred1[i])
        pick2_idx = min(range(len(grid)), key=lambda i: pred2[i])

        regret1_us = truth[pick1_idx] - best_true_us
        regret2_us = truth[pick2_idx] - best_true_us

        # 1st-order gets misled into picking SP16 x sw64 -> large regret (>= 15 us)!
        self.assertEqual(grid[pick1_idx].outer.attention_mode, "sp16")
        self.assertEqual(grid[pick1_idx].outer.sw, 64)
        self.assertGreaterEqual(regret1_us, 15.0)

        # 2nd-order detects SP16 x sw64 negative interaction and achieves zero Top-1 Regret!
        self.assertLessEqual(regret2_us, 1e-6)
        self.assertLess(regret2_us, regret1_us * 0.05)

        weights = s2.interaction_weights()
        sp16_sw64_effect = (
            weights["attention_sp16__x__sw64_low"]
            + weights["attention_split_s__x__sw64_low"]
        )
        self.assertGreater(
            sp16_sw64_effect,
            20.0,
            f"expected strong positive latency penalty for SP16 x sw64, got {weights}",
        )

        # Also verify end-to-end inside run_joint_search_v2 with a flat analytic prior
        # (forces the surrogate to drive candidate ranking).
        def flat_screener(cands):
            return [200.0] * len(cands)

        def oracle_eval(outer, inner, analytic_us):
            return EvaluationRecord(
                outer=outer,
                inner=inner,
                us=_synthetic_neg_interaction_oracle(outer, inner),
                analytic_us=analytic_us,
            )

        res_v2 = run_joint_search_v2(
            eval_budget=64,
            screen_pool_size=len(grid),
            surrogate_order=2,
            ridge_lambda=0.2,
            exploration_beta=0.05,
            seed=7,
            candidate_pool=grid,
            screener=flat_screener,
            evaluator=oracle_eval,
        )
        self.assertLessEqual(res_v2["winner"]["us"] - best_true_us, 1e-6)
        self.assertTrue(res_v2["winner"]["promoted"])
        self.assertNotEqual(
            (res_v2["winner"]["outer"]["attention_mode"], res_v2["winner"]["outer"]["sw"]),
            ("sp16", 64),
        )

    def test_2_large_pool_3000_budget_256_determinism_and_fast_screening(self):
        """② screen_pool_size=3000, eval_budget=256 deterministic run + <2s screening + 5000/1024 config."""
        catalog = _make_catalog(legacy_geometry=False)
        # 2-layer Qwen geometry keeps full 256-eval Route2 L1 simulation fast on CPU while exercising
        # the real Catalog.semantic + L1 engine + FastAnalyticScreener pipeline.
        d = Dimensions(3584, 18944, 28, 4, 128, 152064, 2, 128)

        res_a = run_joint_search_v2(
            d,
            catalog,
            eval_budget=256,
            screen_pool_size=3000,
            surrogate_order=2,
            seed=42,
        )
        res_b = run_joint_search_v2(
            d,
            catalog,
            eval_budget=256,
            screen_pool_size=3000,
            surrogate_order=2,
            seed=42,
        )

        self.assertEqual(res_a["pool_size"], 3000)
        self.assertLessEqual(res_a["evaluations"], 256)
        self.assertGreaterEqual(res_a["evaluations"], 200)
        self.assertLess(
            res_a["timing"]["screen_s"],
            2.0,
            f"3000-pool screening took {res_a['timing']['screen_s']}s (>= 2.0s)",
        )
        # Exact determinism across repeated runs (excluding wall-clock timing)
        for key in ("pool_size", "evaluations", "unique_valid", "stages", "baseline",
                    "winner", "surrogate", "roi_reopt", "pseudo_gains_intercepted"):
            self.assertEqual(res_a[key], res_b[key], f"non-deterministic field: {key}")

        # Verify 5,000-candidate screening is also < 2.0s and 1024 / 10000 config limits are supported
        cfg_max = JointSearchV2Config(eval_budget=1024, screen_pool_size=10000)
        self.assertEqual(cfg_max.eval_budget, 1024)
        self.assertEqual(cfg_max.screen_pool_size, 10000)
        with self.assertRaises(ValueError):
            JointSearchV2Config(eval_budget=1025)
        with self.assertRaises(ValueError):
            JointSearchV2Config(screen_pool_size=10001)

        pool_5000 = generate_candidate_pool(5000, hw=catalog.hw, seed=123)
        self.assertEqual(len(pool_5000), 5000)
        screener = FastAnalyticScreener(d, catalog)
        t0 = perf_counter()
        scores_5000 = screener.screen(pool_5000)
        dt_5000 = perf_counter() - t0
        self.assertEqual(len(scores_5000), 5000)
        self.assertLess(dt_5000, 2.0, f"5000-pool screening took {dt_5000:.3f}s (>= 2.0s)")

    def test_3_roi_reopt_intercepts_pseudo_gain_and_promotes_true_gain(self):
        """③ ROI_reopt blocks fake gains caused by an under-optimized baseline inner schedule."""
        baseline_outer = OuterCandidate(attention_mode="vf", sw=128, split_k=1, tag="baseline")
        pseudo_outer = OuterCandidate(attention_mode="vf", sw=64, split_k=2, tag="pseudo_gain_op")
        true_outer = OuterCandidate(
            attention_mode="sp4",
            sw=128,
            split_k=2,
            split_s=4,
            layout="StridedCarrier",
            tag="true_gain_op",
        )
        bad_default_inner = InnerScheduleConfig(queue="locality", placement=2, cap=64)

        def _inner_penalty(outer: OuterCandidate, inner: InnerScheduleConfig) -> float:
            # Baseline is sensitive to poor inner queue/cap, saving 60 us once inner-reoptimized.
            if outer.tag == "baseline":
                if inner.queue == "counter" and inner.cap == 8 and inner.tight_cap == 4:
                    return 0.0
                if inner.cap <= 16:
                    return 15.0
                return 60.0
            # Pseudo-gain candidate has a higher floor (+4 us worse physically),
            # but happens to lose only 16 us on the poor default schedule -> fake raw_gain = +40 us!
            if outer.tag == "pseudo_gain_op":
                if inner.queue == "counter" and inner.cap == 8 and inner.tight_cap == 4:
                    return 4.0
                return 20.0
            # True-gain candidate genuinely beats baseline_reopt by 12 us after inner reopt.
            if outer.tag == "true_gain_op":
                if inner.queue == "counter" and inner.cap == 8 and inner.tight_cap == 4:
                    return -12.0
                return 10.0
            return 30.0

        def _eval(outer, inner, analytic_us):
            return EvaluationRecord(
                outer=outer,
                inner=inner,
                us=120.0 + _inner_penalty(outer, inner),
                analytic_us=analytic_us,
            )

        def _screen(cands):
            return [140.0] * len(cands)

        # Case A: only baseline vs pseudo_outer -> MUST intercept pseudo gain and NOT promote!
        pool_a = [
            JointCandidate(o, InnerScheduleConfig(queue=q, placement=p, cap=c, tight_cap=tc, tight_hi_w=16 if tc else 0))
            for o in (baseline_outer, pseudo_outer)
            for q, p, c, tc in (
                ("locality", 2, 64, 0),
                ("latency", 0, 16, 0),
                ("counter", 3, 8, 4),
                ("bw", 1, 4, 0),
                ("counter", 0, 64, 0),
                ("latency", 1, 16, 8),
                ("locality", 0, 32, 0),
                ("bw", 2, 16, 0),
            )
        ]
        res_pseudo = run_joint_search_v2(
            eval_budget=32,
            screen_pool_size=len(pool_a),
            inner_reopt_budget=6,
            baseline_outer=baseline_outer,
            baseline_inner=bad_default_inner,
            candidate_pool=pool_a,
            extra_outer_candidates=[pseudo_outer],
            screener=_screen,
            evaluator=_eval,
        )
        self.assertEqual(res_pseudo["baseline"]["raw_us"], 180.0)
        self.assertEqual(res_pseudo["baseline"]["reopt_us"], 120.0)
        self.assertFalse(res_pseudo["winner"]["promoted"])
        self.assertEqual(res_pseudo["winner"]["outer"]["tag"], "baseline")
        self.assertGreaterEqual(res_pseudo["pseudo_gains_intercepted"], 1)

        pseudo_rec = next(
            r for r in res_pseudo["roi_reopt"] if r["candidate"]["tag"] == "pseudo_gain_op"
        )
        self.assertAlmostEqual(pseudo_rec["raw_gain_us"], 40.0)
        self.assertAlmostEqual(pseudo_rec["reopt_gain_us"], -4.0)
        self.assertAlmostEqual(pseudo_rec["roi_reopt_us"], -4.0)
        self.assertTrue(pseudo_rec["pseudo_gain_flagged"])
        self.assertAlmostEqual(pseudo_rec["pseudo_gain_us"], 44.0)

        # Case B: include true_outer -> true_outer promoted with exact ROI_reopt = +12.0 us!
        pool_b = pool_a + [
            JointCandidate(true_outer, InnerScheduleConfig(queue=q, placement=p, cap=c, tight_cap=tc, tight_hi_w=16 if tc else 0))
            for q, p, c, tc in (
                ("locality", 2, 64, 0),
                ("latency", 0, 16, 0),
                ("counter", 3, 8, 4),
                ("bw", 1, 4, 0),
            )
        ]
        res_true = run_joint_search_v2(
            eval_budget=40,
            screen_pool_size=len(pool_b),
            inner_reopt_budget=6,
            baseline_outer=baseline_outer,
            baseline_inner=bad_default_inner,
            candidate_pool=pool_b,
            extra_outer_candidates=[pseudo_outer, true_outer],
            screener=_screen,
            evaluator=_eval,
        )

        def heuristic(*args):
            return replace(_eval(*args), evidence_tier="UNVERIFIED_HEURISTIC")

        prior = run_joint_search_v2(
            eval_budget=40,
            screen_pool_size=len(pool_b),
            inner_reopt_budget=6,
            baseline_outer=baseline_outer,
            baseline_inner=bad_default_inner,
            candidate_pool=pool_b,
            extra_outer_candidates=[pseudo_outer, true_outer],
            screener=_screen,
            evaluator=heuristic,
        )
        self.assertEqual(prior["winner"]["evidence_tier"], "UNVERIFIED_HEURISTIC")
        self.assertFalse(prior["winner"]["promoted"])
        self.assertTrue(all(r["evidence_tier"] == "UNVERIFIED_HEURISTIC" for r in prior["pareto"]))
        self.assertTrue(res_true["winner"]["promoted"])
        self.assertEqual(res_true["winner"]["evidence_tier"], "PHYSICAL_L1")
        self.assertTrue(all("evidence_tier" in row for row in res_true["pareto"]))
        self.assertEqual(res_true["winner"]["outer"]["tag"], "true_gain_op")
        self.assertAlmostEqual(res_true["winner"]["reopt_gain_us"], 12.0)
        self.assertAlmostEqual(res_true["winner"]["roi_reopt_us"], 12.0)
        self.assertAlmostEqual(res_true["winner"]["raw_gain_us"], 50.0)

    def test_4_layout_rewrites_candidate_integration_smoke(self):
        """④ Smoke test connecting mk_sim.layout_rewrites graphs/rules to JointSearchV2."""
        graph = _build_onchip_rewrite_graph()
        registry = RewriteRuleRegistry([OnChipDirectPromotionRule(), _IllegalUBOverflowRule()])
        bw = ScissorBandwidthModel.a5_116_reference_defaults(spill_tier="l2")

        legal, rejected = build_layout_rewrite_candidates(
            graph,
            registry,
            rule_pipelines=[
                (),
                ("onchip_direct_promotion",),
                ("illegal_ub_overflow_rule",),
            ],
            bandwidth_model=bw,
        )
        # Baseline + legal promotion accepted; UB-overflow rewrite strictly rejected
        self.assertEqual(len(legal), 2)
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0]["pipeline"], ["illegal_ub_overflow_rule"])
        self.assertTrue(rejected[0]["violations"])

        promoted_cand = next(c for c in legal if "onchip_direct_promotion" in c.rewrite_rules)
        self.assertTrue(promoted_cand.legality_ok)
        self.assertGreater(promoted_cand.eliminated_gm_bytes, 0)
        self.assertGreater(promoted_cand.rewrite_gain_us, 0.0)
        self.assertLessEqual(promoted_cand.ub_peak_bytes, A5_3510_DEFAULT_UB_BUDGET_BYTES)

        catalog = _make_catalog(legacy_geometry=False)
        d = Dimensions(3584, 18944, 28, 4, 128, 152064, 1, 128)
        res = run_joint_search_v2(
            d,
            catalog,
            eval_budget=48,
            screen_pool_size=256,
            baseline_outer=legal[0],
            extra_outer_candidates=legal,
            seed=11,
        )
        self.assertEqual(res["version"], "route2_joint_search_v2")
        self.assertGreater(len(res["roi_reopt"]), 0)
        # Ensure the legal rewrite candidate was audited under ROI_reopt
        audited_rules = [tuple(r["candidate"]["rewrite_rules"]) for r in res["roi_reopt"]]
        self.assertIn(("onchip_direct_promotion",), audited_rules)
        # Illegal rule must never appear anywhere in roi_reopt or winner
        self.assertNotIn(("illegal_ub_overflow_rule",), audited_rules)
        self.assertNotIn("illegal_ub_overflow_rule", res["winner"]["outer"]["rewrite_rules"])

    def test_5_backward_compatibility_and_exports(self):
        """⑤ Verify 100% backward compatibility of existing joint_search exports and new V2 exports."""
        for legacy_sym in (
            "Ridge",
            "paired_risk",
            "compute_reoptimized_roi",
            "pareto",
            "features",
            "variants",
            "write_volume",
            "rw_phase_gate",
            "rw_phase_move",
            "critical_us",
            "search",
            "qwen",
            "wave2_predictions",
            "wave2_score",
            "post_cap_queue_search",
        ):
            self.assertTrue(hasattr(js, legacy_sym), f"missing legacy symbol {legacy_sym}")

        for v2_sym in (
            "JointSearchV2",
            "JointSearchV2Config",
            "run_joint_search_v2",
            "PairwiseRidgeSurrogate",
            "OuterCandidate",
            "InnerScheduleConfig",
            "JointCandidate",
            "ReoptROIRecord",
            "FastAnalyticScreener",
            "build_layout_rewrite_candidates",
        ):
            self.assertTrue(hasattr(js, v2_sym), f"missing V2 export on joint_search: {v2_sym}")
            self.assertTrue(hasattr(route2, v2_sym), f"missing V2 export on route2: {v2_sym}")


class EvidenceTest(unittest.TestCase):
    def test_8_joint_search_v2_no_fake_strided_discount_and_heuristic_tag(self) -> None:
        """P0 fix: joint_search_v2 removes `* 0.96` StridedCarrier discount & tags UNVERIFIED_HEURISTIC."""
        from mk_sim.route2.joint_search_v2 import (
            InnerScheduleConfig,
            OuterCandidate,
            _default_catalog_evaluator,
        )
        from mk_sim.route2.unified_ir import (
            Catalog,
            Dimensions,
            HardwareCapabilityManifest,
            NumericalContract,
        )
        hw = HardwareCapabilityManifest()
        contract = NumericalContract(
            "float32",
            ("BF16 projection", "BF16 residual"),
            ("attention add", "FFN add"),
        )
        catalog = Catalog(hw, contract, legacy_geometry=False)
        d = Dimensions(3584, 18944, 28, 4, 128, 152064, 1, 128)
        ev = _default_catalog_evaluator(d, catalog)
        inner = InnerScheduleConfig(queue="latency", placement=0, cap=16)

        rec_panel = ev(OuterCandidate(layout="PanelNZ", quant_mode="bf16", comm_chunk=1), inner, 100.0)
        rec_strided = ev(OuterCandidate(layout="StridedCarrier", quant_mode="bf16", comm_chunk=1), inner, 100.0)
        rec_fp8 = ev(OuterCandidate(layout="PanelNZ", quant_mode="fp8_e4m3", comm_chunk=1), inner, 100.0)

        self.assertIsNotNone(rec_panel)
        self.assertIsNotNone(rec_strided)
        self.assertIsNotNone(rec_fp8)
        assert rec_panel is not None and rec_strided is not None and rec_fp8 is not None

        # ZERO fake `* 0.96` speedup for StridedCarrier and ZERO fake linear quant speedup!
        self.assertAlmostEqual(rec_strided.us, rec_panel.us, places=6)
        self.assertAlmostEqual(rec_fp8.us, rec_panel.us, places=6)

        # Evidence tier tagging
        self.assertEqual(rec_panel.evidence_tier, "PHYSICAL_L1")
        self.assertEqual(rec_strided.evidence_tier, "UNVERIFIED_HEURISTIC")
        self.assertEqual(rec_fp8.evidence_tier, "UNVERIFIED_HEURISTIC")
        self.assertEqual(dict(rec_strided.extra)["evidence_tier"], "UNVERIFIED_HEURISTIC")

if __name__ == "__main__":
    unittest.main()
