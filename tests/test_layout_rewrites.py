"""Unit and integration tests for `mk_sim.layout_rewrites` (C1)."""
from __future__ import annotations

from pathlib import Path
import unittest

from mk_sim.hardware_probe_profile import load_hardware_probe_profile
from mk_sim.layout_rewrites import (
    A5_3510_DEFAULT_L1_BUDGET_BYTES,
    A5_3510_DEFAULT_UB_BUDGET_BYTES,
    CarrierViewSpec,
    ContractViolationError,
    DS_V41_RULE_MEGAMHC_MEGAGATE_SYMMETRIC_BUFFER,
    DS_V41_RULE_QKV_STRIDED_CARRIER_SCALE,
    EdgeContract,
    EdgeRequirement,
    NodeSpec,
    OnChipDirectPromotionRule,
    ProducerCapability,
    QuantSpec,
    RESERVED_C4_RULE_SLOTS,
    RewriteGraph,
    RewriteRuleRegistry,
    ScissorBandwidthModel,
    TapOutSpec,
    evaluate_rewrite,
    propagate_constraints,
)


WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
BASELINE_116_PROFILE_PATH = (
    WORKSPACE_ROOT
    / "mk-hotswap"
    / "mk_hotswap"
    / "probe"
    / "profiles"
    / "ascend950dt_9581_116_cann921.json"
)


class TestQuantSpecByteAccounting(unittest.TestCase):
    def test_bf16_exact_bytes_with_padding_and_metadata(self):
        q = QuantSpec.bf16(metadata_bytes=16)
        bd = q.storage_bytes((64, 128), alignment_bytes=32)
        self.assertEqual(bd.payload_bytes, 64 * 128 * 2)
        self.assertEqual(bd.scale_bytes, 0)
        self.assertEqual(bd.metadata_bytes, 16)
        # 16384 + 16 = 16400 -> padded by 16B to 32B boundary
        self.assertEqual(bd.padding_bytes, 16)
        self.assertEqual(bd.total_bytes, 16416)
        self.assertEqual(int(bd), 16416)

    def test_fp8_e4m3_v41_32x32_ue8m0_and_128x128(self):
        q32 = QuantSpec.fp8_e4m3_32x32()
        self.assertEqual(q32.dtype, "fp8_e4m3")
        self.assertEqual(q32.block_shape, (32, 32))
        self.assertEqual(q32.scale_dtype, "ue8m0")
        bd32 = q32.storage_bytes((64, 128), alignment_bytes=32)
        # payload: 64*128*1 = 8192B (aligned)
        # scale: (64/32)*(128/32)*1 = 8B -> 24B padding to 32B
        self.assertEqual(bd32.payload_bytes, 8192)
        self.assertEqual(bd32.scale_bytes, 8)
        self.assertEqual(bd32.padding_bytes, 24)
        self.assertEqual(bd32.metadata_bytes, 0)
        self.assertEqual(bd32.total_bytes, 8224)

        # Non-multiple shape rounds up block count via ceil
        bd32_odd = q32.storage_bytes((40, 50), alignment_bytes=32)
        # payload: 40*50 = 2000B -> pad 16B to 2016B
        # scale: ceil(40/32)*ceil(50/32)*1 = 2*2*1 = 4B -> pad 28B to 32B
        self.assertEqual(bd32_odd.payload_bytes, 2000)
        self.assertEqual(bd32_odd.scale_bytes, 4)
        self.assertEqual(bd32_odd.padding_bytes, 44)
        self.assertEqual(bd32_odd.total_bytes, 2048)

        q128 = QuantSpec.fp8_e4m3_128x128()
        bd128 = q128.storage_bytes((128, 256), alignment_bytes=32)
        # payload: 32768B, scale: 1*2*4B = 8B -> pad 24B
        self.assertEqual(bd128.payload_bytes, 32768)
        self.assertEqual(bd128.scale_bytes, 8)
        self.assertEqual(bd128.padding_bytes, 24)
        self.assertEqual(bd128.total_bytes, 32800)

    def test_mxfp4_e2m1_1x32_e8m0_exact_bytes(self):
        q = QuantSpec.mxfp4_e2m1()
        self.assertEqual(q.element_bits, 4)
        self.assertEqual(q.block_shape, (1, 32))
        self.assertEqual(q.scale_dtype, "e8m0")
        bd = q.storage_bytes((64, 128), alignment_bytes=32)
        # payload: 64 * (128 * 4 / 8) = 4096B (32B aligned)
        # scale: 64 * (128 / 32) * 1 = 256B (32B aligned)
        self.assertEqual(bd.payload_bytes, 4096)
        self.assertEqual(bd.scale_bytes, 256)
        self.assertEqual(bd.padding_bytes, 0)
        self.assertEqual(bd.total_bytes, 4352)

        # Small shape triggering scale padding
        bd_small = q.storage_bytes((1, 64), alignment_bytes=32)
        self.assertEqual(bd_small.payload_bytes, 32)
        self.assertEqual(bd_small.scale_bytes, 2)
        self.assertEqual(bd_small.padding_bytes, 30)
        self.assertEqual(bd_small.total_bytes, 64)


class TestA5EdgeContractLegality(unittest.TestCase):
    def test_blocks_illegal_a5_3510_paths(self):
        illegal_taps = [
            TapOutSpec(path="gm_to_l0a", allow_gm_spill=True),
            TapOutSpec(path="gm_to_l0b", allow_gm_spill=True),
            TapOutSpec(path="l1_to_gm", allow_gm_spill=True),
            TapOutSpec(path="l0c_to_l1", allow_gm_spill=False),
            TapOutSpec.gm_l2(producer_mem="L1", consumer_mem="UB"),   # implicit L1->GM forbidden
            TapOutSpec.gm_l2(producer_mem="UB", consumer_mem="L0A"),  # implicit GM->L0A forbidden
            TapOutSpec.gm_l2(producer_mem="UB", consumer_mem="L0B"),  # implicit GM->L0B forbidden
        ]
        for tap in illegal_taps:
            edge = EdgeContract(
                edge_id=f"e_{tap.path}",
                producer="p",
                consumer="c",
                shape=(64, 64),
                quant=QuantSpec.bf16(),
                carrier=CarrierViewSpec.contiguous(alignment_bytes=512),
                tap_out=tap,
            )
            violations = edge.validate()
            self.assertTrue(
                any("ILLEGAL_A5_3510_PATH" in v for v in violations),
                f"expected ILLEGAL_A5_3510_PATH for {tap}, got {violations}",
            )
            with self.assertRaises(ContractViolationError):
                edge.assert_valid()

    def test_enforces_a5_3510_tier_alignments(self):
        # L0A requires 512B
        bad_l0a = EdgeContract(
            edge_id="e_l0a_bad",
            producer="l1_loader",
            consumer="cube",
            shape=(64, 64),
            quant=QuantSpec.bf16(),
            carrier=CarrierViewSpec.fractal(layout="fractal_nz", alignment_bytes=64),
            tap_out=TapOutSpec.onchip("l1_to_l0a"),
        )
        self.assertTrue(any("A5_ALIGNMENT_VIOLATION" in v for v in bad_l0a.validate()))

        ok_l0a = bad_l0a.with_carrier(CarrierViewSpec.fractal(layout="fractal_nz", alignment_bytes=512))
        self.assertTrue(ok_l0a.is_valid(), ok_l0a.validate())

        # L0C requires 64B
        bad_l0c = EdgeContract(
            edge_id="e_l0c_bad",
            producer="cube",
            consumer="vec",
            shape=(64, 64),
            quant=QuantSpec.fp32(),
            carrier=CarrierViewSpec.contiguous(alignment_bytes=32),
            tap_out=TapOutSpec.onchip("l0c_to_ub"),
        )
        self.assertTrue(any("A5_ALIGNMENT_VIOLATION" in v for v in bad_l0c.validate()))
        ok_l0c = bad_l0c.with_carrier(CarrierViewSpec.contiguous(alignment_bytes=64))
        self.assertTrue(ok_l0c.is_valid(), ok_l0c.validate())

        # UB->L1 requires 32B
        ok_ub_l1 = EdgeContract(
            edge_id="e_ub_l1",
            producer="vec",
            consumer="cube_next",
            shape=(64, 128),
            quant=QuantSpec.bf16(),
            carrier=CarrierViewSpec.contiguous(alignment_bytes=32),
            tap_out=TapOutSpec.onchip("ub_to_l1", double_buffer_factor=2),
        )
        self.assertTrue(ok_ub_l1.is_valid(), ok_ub_l1.validate())

    def test_strided_carrier_slice_alignment_and_canonical_digest(self):
        # Valid horizontal QKV carrier (64 x 384 bf16, K slice at col 128 -> offset 256B aligned to 64B)
        good_k = EdgeContract(
            edge_id="e_k",
            producer="qkv_proj",
            consumer="rope_k",
            shape=(64, 128),
            quant=QuantSpec.bf16(),
            carrier=CarrierViewSpec.strided(
                strides=(384, 1),
                slice_offset=(0, 128),
                slice_extent=(64, 128),
                carrier_shape=(64, 384),
                alignment_bytes=64,
                carrier_id="qkv_buf",
            ),
            tap_out=TapOutSpec.onchip("l0c_to_ub"),
        )
        self.assertTrue(good_k.is_valid(), good_k.validate())
        d1 = good_k.canonical_digest()
        self.assertEqual(len(d1), 64)
        self.assertEqual(d1, good_k.canonical_digest())
        self.assertNotEqual(d1, good_k.with_quant(QuantSpec.fp8_e4m3_32x32()).canonical_digest())

        # Misaligned horizontal slice offset: col 5 in bf16 = 10B (not 32B aligned)
        bad_k = good_k.with_carrier(
            CarrierViewSpec.strided(
                strides=(384, 1),
                slice_offset=(0, 5),
                slice_extent=(64, 128),
                carrier_shape=(64, 384),
                alignment_bytes=64,
                carrier_id="qkv_buf",
            )
        )
        self.assertTrue(any("SLICE_OFFSET_MISALIGNED" in v for v in bad_k.validate()))


class TestBackwardConstraintPropagation(unittest.TestCase):
    def test_valid_onchip_direct_chain_and_backward_alignment_propagation(self):
        # Chain: cube_mm --(e1: l0c_to_ub)--> vec_epilogue --(e2: ub_to_l1)--> next_mm
        # vec_epilogue propagates 64B alignment backward; both edges double-buffered within 216 KiB UB.
        nodes = [
            NodeSpec(
                node_id="cube_mm",
                op_type="matmul",
                engine="AIC",
                output_caps={
                    "e1": ProducerCapability(
                        native_quant=QuantSpec.fp32(),
                        supported_quants=(QuantSpec.fp32(), QuantSpec.bf16()),
                        native_layout="contiguous_nd",
                        producer_mem="L0C",
                        supported_tap_paths=("l0c_to_ub", "gm_l2"),
                    )
                },
            ),
            NodeSpec(
                node_id="vec_epilogue",
                op_type="vector_epilogue",
                engine="AIV",
                workspace_ub_bytes=16 * 1024,
                propagate_alignment_backward=True,
                input_reqs={
                    "e1": EdgeRequirement(
                        quant=QuantSpec.bf16(),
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
                node_id="next_mm",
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
        # Each edge is 64x128 bf16 = 16 KiB; double-buffered = 32 KiB.
        # At vec_epilogue: workspace 16 KiB + e1 (32 KiB) + e2 (32 KiB) = 80 KiB <= 216 KiB.
        edges = [
            EdgeContract(
                edge_id="e1",
                producer="cube_mm",
                consumer="vec_epilogue",
                shape=(64, 128),
                quant=QuantSpec.fp32(),
                carrier=CarrierViewSpec.contiguous(alignment_bytes=32),
                tap_out=TapOutSpec.gm_l2(producer_mem="L0C", consumer_mem="UB"),
            ),
            EdgeContract(
                edge_id="e2",
                producer="vec_epilogue",
                consumer="next_mm",
                shape=(64, 128),
                quant=QuantSpec.bf16(),
                carrier=CarrierViewSpec.contiguous(alignment_bytes=32),
                tap_out=TapOutSpec.gm_l2(producer_mem="UB", consumer_mem="L1"),
            ),
        ]
        graph = RewriteGraph("valid_chain", nodes, edges)
        report = propagate_constraints(graph)

        self.assertTrue(report.legality_ok, report.violations)
        self.assertEqual(report.reverse_topo_order, ("next_mm", "vec_epilogue", "cube_mm"))
        self.assertEqual(report.decisions["e1"].status, "DIRECT_ONCHIP")
        self.assertEqual(report.decisions["e2"].status, "DIRECT_ONCHIP")
        # Alignment 64B propagated backward from next_mm through vec_epilogue onto e1 (satisfying L0C 64B!)
        self.assertEqual(report.decisions["e1"].resolved_contract.carrier.alignment_bytes, 64)
        self.assertEqual(report.decisions["e2"].resolved_contract.carrier.alignment_bytes, 64)
        self.assertEqual(report.node_ub_peaks["vec_epilogue"], 16 * 1024 + 32 * 1024 + 32 * 1024)
        self.assertLessEqual(report.ub_peak_bytes, A5_3510_DEFAULT_UB_BUDGET_BYTES)

    def test_detects_quant_and_layout_conflicts_without_swallowing(self):
        nodes = [
            NodeSpec(
                node_id="prod",
                op_type="matmul",
                engine="AIC",
                output_caps={
                    "e_conflict": ProducerCapability(
                        native_quant=QuantSpec.bf16(),
                        native_layout="contiguous_nd",
                        producer_mem="L0C",
                        supported_tap_paths=("l0c_to_ub", "gm_l2"),
                        supports_strided_write=False,
                    )
                },
            ),
            NodeSpec(
                node_id="cons",
                op_type="attention",
                engine="AIV",
                input_reqs={
                    "e_conflict": EdgeRequirement(
                        quant=QuantSpec.fp8_e4m3_32x32(),
                        carrier=CarrierViewSpec.strided(
                            strides=(256, 1),
                            slice_offset=(0, 128),
                            slice_extent=(64, 128),
                            carrier_shape=(64, 256),
                            alignment_bytes=64,
                            carrier_id="shared_qkv",
                        ),
                        preferred_tap_path="l0c_to_ub",
                    )
                },
            ),
        ]
        edges = [
            EdgeContract(
                edge_id="e_conflict",
                producer="prod",
                consumer="cons",
                shape=(64, 128),
                quant=QuantSpec.bf16(),
                carrier=CarrierViewSpec.contiguous(alignment_bytes=64),
                tap_out=TapOutSpec.onchip("l0c_to_ub"),
            )
        ]
        report = propagate_constraints(RewriteGraph("conflict_graph", nodes, edges))
        self.assertFalse(report.legality_ok)
        dec = report.decisions["e_conflict"]
        self.assertEqual(dec.status, "MISMATCH")
        op_kinds = {op.op_kind for op in dec.required_ops}
        self.assertIn("quantize", op_kinds)
        self.assertIn("repack", op_kinds)

    def test_ub_overflow_exceeds_216kib_marks_mismatch_and_falls_back_to_gm_l2(self):
        # 256 x 256 bf16 = 128 KiB single buffer -> 256 KiB double-buffered > 216 KiB UB budget!
        nodes = [
            NodeSpec(
                node_id="mm",
                op_type="matmul",
                engine="AIC",
                output_caps={
                    "e_big": ProducerCapability(
                        native_quant=QuantSpec.bf16(),
                        native_layout="contiguous_nd",
                        producer_mem="L0C",
                        supported_tap_paths=("l0c_to_ub", "gm_l2"),
                    )
                },
            ),
            NodeSpec(
                node_id="vec",
                op_type="vector",
                engine="AIV",
                input_reqs={
                    "e_big": EdgeRequirement(
                        quant=QuantSpec.bf16(),
                        preferred_tap_path="l0c_to_ub",
                        allow_gm_spill=True,
                        double_buffer_factor=2,
                    )
                },
            ),
        ]
        edge = EdgeContract(
            edge_id="e_big",
            producer="mm",
            consumer="vec",
            shape=(256, 256),
            quant=QuantSpec.bf16(),
            carrier=CarrierViewSpec.contiguous(alignment_bytes=64),
            tap_out=TapOutSpec.onchip("l0c_to_ub", allow_gm_spill=True, double_buffer_factor=2),
        )
        report = propagate_constraints(
            RewriteGraph("ub_overflow_graph", nodes, [edge]),
            ub_budget_bytes=A5_3510_DEFAULT_UB_BUDGET_BYTES,
            l1_budget_bytes=A5_3510_DEFAULT_L1_BUDGET_BYTES,
        )
        # Never swallowed: flagged MISMATCH with materialize_gm AND resolved_contract falls back to gm_l2
        self.assertFalse(report.legality_ok)
        dec = report.decisions["e_big"]
        self.assertEqual(dec.status, "MISMATCH")
        self.assertTrue(any("UB_BUDGET_EXCEEDED" in r for r in dec.reasons))
        self.assertEqual([op.op_kind for op in dec.required_ops], ["materialize_gm"])
        self.assertTrue(dec.fallback_to_gm_l2)
        self.assertEqual(dec.resolved_contract.tap_out.path, "gm_l2")
        self.assertTrue(dec.resolved_contract.is_valid())

    def test_strided_carrier_horizontal_merge_accepted_when_producer_supports(self):
        nodes = [
            NodeSpec(
                node_id="qkv_mm",
                op_type="matmul",
                engine="AIC",
                output_caps={
                    "e_q": ProducerCapability(
                        native_quant=QuantSpec.bf16(),
                        supported_layouts=("contiguous_nd", "strided_view"),
                        producer_mem="L0C",
                        supported_tap_paths=("gm_l2", "l0c_to_ub"),
                        supports_strided_write=True,
                    )
                },
            ),
            NodeSpec(
                node_id="rope_q",
                op_type="rope",
                engine="AIV",
            ),
        ]
        edge = EdgeContract(
            edge_id="e_q",
            producer="qkv_mm",
            consumer="rope_q",
            shape=(64, 128),
            quant=QuantSpec.bf16(),
            carrier=CarrierViewSpec.strided(
                strides=(384, 1),
                slice_offset=(0, 0),
                slice_extent=(64, 128),
                carrier_shape=(64, 384),
                alignment_bytes=64,
                carrier_id="qkv_carrier",
            ),
            tap_out=TapOutSpec.gm_l2(producer_mem="L0C", consumer_mem="UB"),
        )
        report = propagate_constraints(RewriteGraph("strided_ok", nodes, [edge]))
        self.assertTrue(report.legality_ok, report.violations)
        self.assertEqual(report.decisions["e_q"].status, "STRIDED_CARRIER")
        self.assertTrue(report.decisions["e_q"].is_strided_carrier)

    def test_rejects_cyclic_graph(self):
        nodes = [NodeSpec("a", "op"), NodeSpec("b", "op")]
        e1 = EdgeContract(
            "e1", "a", "b", (32, 32), QuantSpec.bf16(),
            CarrierViewSpec.contiguous(), TapOutSpec.gm_l2(),
        )
        e2 = EdgeContract(
            "e2", "b", "a", (32, 32), QuantSpec.bf16(),
            CarrierViewSpec.contiguous(), TapOutSpec.gm_l2(),
        )
        with self.assertRaises(ValueError):
            RewriteGraph("cyclic", nodes, [e1, e2])


class TestRulesAndHardwareProfileIntegration(unittest.TestCase):
    def test_end_to_end_116_grade_m_profile_scissor_gain(self):
        self.assertTrue(BASELINE_116_PROFILE_PATH.is_file(), f"missing {BASELINE_116_PROFILE_PATH}")
        profile = load_hardware_probe_profile(BASELINE_116_PROFILE_PATH)
        bw = ScissorBandwidthModel.from_hardware_probe_profile(profile)

        self.assertEqual(bw.evidence_grade, "M")
        self.assertEqual(bw.profile_digest, profile.digest)
        self.assertAlmostEqual(bw.l0c_to_ub_tbps, 13.0994, places=3)
        self.assertAlmostEqual(bw.ub_to_l1_tbps, 13.5122, places=3)
        self.assertAlmostEqual(bw.l2_tbps, 5.2808, places=3)
        self.assertAlmostEqual(bw.l0c_to_gm_tbps, 2.5930, places=3)

        # Build a 3-stage pipeline currently spilling both intermediate edges through GM/L2:
        # mm0 (L0C) --e1(64x256 bf16 = 32 KiB)--> vec (UB) --e2(64x256 bf16 = 32 KiB)--> mm1 (L1)
        # Double-buffered: 64 KiB + 64 KiB = 128 KiB <= 216 KiB UB budget.
        nodes = [
            NodeSpec(
                node_id="mm0",
                op_type="matmul",
                engine="AIC",
                output_caps={
                    "e1": ProducerCapability(
                        native_quant=QuantSpec.bf16(),
                        native_layout="contiguous_nd",
                        producer_mem="L0C",
                        supported_tap_paths=("gm_l2", "l0c_to_ub"),
                    )
                },
            ),
            NodeSpec(
                node_id="vec",
                op_type="swiglu_gate",
                engine="AIV",
                workspace_ub_bytes=16 * 1024,
                output_caps={
                    "e2": ProducerCapability(
                        native_quant=QuantSpec.bf16(),
                        native_layout="contiguous_nd",
                        producer_mem="UB",
                        supported_tap_paths=("gm_l2", "ub_to_l1"),
                    )
                },
            ),
            NodeSpec(node_id="mm1", op_type="matmul", engine="AIC"),
        ]
        edges = [
            EdgeContract(
                edge_id="e1",
                producer="mm0",
                consumer="vec",
                shape=(64, 256),
                quant=QuantSpec.bf16(),
                carrier=CarrierViewSpec.contiguous(alignment_bytes=64),
                tap_out=TapOutSpec.gm_l2(producer_mem="L0C", consumer_mem="UB", double_buffer_factor=2),
                evidence_grade="M",
            ),
            EdgeContract(
                edge_id="e2",
                producer="vec",
                consumer="mm1",
                shape=(64, 256),
                quant=QuantSpec.bf16(),
                carrier=CarrierViewSpec.contiguous(alignment_bytes=32),
                tap_out=TapOutSpec.gm_l2(producer_mem="UB", consumer_mem="L1", double_buffer_factor=2),
                evidence_grade="M",
            ),
        ]
        graph = RewriteGraph("a5_onchip_scissor_demo", nodes, edges)

        registry = RewriteRuleRegistry([OnChipDirectPromotionRule()])
        self.assertIn("onchip_direct_promotion", registry.list_rules())
        self.assertEqual(
            RESERVED_C4_RULE_SLOTS,
            (DS_V41_RULE_QKV_STRIDED_CARRIER_SCALE, DS_V41_RULE_MEGAMHC_MEGAGATE_SYMMETRIC_BUFFER),
        )

        res = registry.apply("onchip_direct_promotion", graph, probe_profile=profile)
        self.assertTrue(res.applied)
        self.assertTrue(res.legality_ok, res.violations)
        self.assertEqual(res.after_graph.edges["e1"].tap_out.path, "l0c_to_ub")
        self.assertEqual(res.after_graph.edges["e2"].tap_out.path, "ub_to_l1")

        # Each edge is 32768 B; gm_l2 does write + read = 65536 B per edge -> 131072 B eliminated total
        b = 64 * 256 * 2
        self.assertEqual(res.eliminated_gm_bytes, 4 * b)
        self.assertEqual(res.ub_peak_bytes, 16 * 1024 + 2 * b + 2 * b)
        self.assertLessEqual(res.ub_peak_bytes, A5_3510_DEFAULT_UB_BUDGET_BYTES)

        # Verify exact closed-form Grade M scissor gain
        expected_before_us = (
            b / (bw.l0c_to_gm_tbps * 1e6)
            + b / (bw.l2_tbps * 1e6)
            + b / (bw.ub_to_gm_tbps * 1e6)
            + b / (bw.l2_tbps * 1e6)
        )
        expected_after_us = b / (bw.l0c_to_ub_tbps * 1e6) + b / (bw.ub_to_l1_tbps * 1e6)
        self.assertAlmostEqual(
            res.estimated_scissor_gain_us,
            expected_before_us - expected_after_us,
            places=6,
        )
        self.assertGreater(res.estimated_scissor_gain_us, 0.0)

    def test_registry_accepts_c4_pluggable_rule_and_blocks_illegal_transform(self):
        class ForcedIllegalRule:
            name = DS_V41_RULE_QKV_STRIDED_CARRIER_SCALE
            description = "Test pluggable rule forcing an illegal GM->L0A edge to verify rejection."

            def matches(self, graph: RewriteGraph) -> bool:
                return True

            def transform(self, graph: RewriteGraph, *, ub_budget_bytes: int = 0, l1_budget_bytes: int = 0) -> RewriteGraph:
                new_edges = dict(graph.edges)
                first_id = next(iter(new_edges))
                new_edges[first_id] = new_edges[first_id].with_tap_out(TapOutSpec(path="gm_to_l0a", allow_gm_spill=True))
                return graph.with_edges(new_edges)

        nodes = [NodeSpec("src", "input", "GM"), NodeSpec("cube", "matmul", "AIC")]
        edges = [
            EdgeContract(
                "e0", "src", "cube", (64, 64), QuantSpec.bf16(),
                CarrierViewSpec.contiguous(alignment_bytes=512),
                TapOutSpec.gm_l2(producer_mem="GM", consumer_mem="L1"),
            )
        ]
        graph = RewriteGraph("tiny", nodes, edges)

        registry = RewriteRuleRegistry()
        registry.register(ForcedIllegalRule())
        res = evaluate_rewrite(registry.get(DS_V41_RULE_QKV_STRIDED_CARRIER_SCALE), graph)
        self.assertFalse(res.legality_ok)
        self.assertTrue(any("ILLEGAL_A5_3510_PATH" in v for v in res.violations))


if __name__ == "__main__":
    unittest.main()
