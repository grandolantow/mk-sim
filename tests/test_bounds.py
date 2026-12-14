"""Unit tests and real-board sanity checks for Track 1 (mk_sim.bounds)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

SIM_DIR = Path(__file__).resolve().parents[1]
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

from mk_sim.adapter_llmsim import build_llmsim_decoder, extract_op_records
from mk_sim.bounds import compute_upper_bounds
from mk_sim.calibration import apply_calibration, load_calibration_spec
from mk_sim.schema import FusionSwitches, HardwareSpec, OpRecord
from run_bounds import PRESETS, run_preset


def _make_dummy_op(
    op_id: int,
    op_name: str,
    role: str,
    exec_us: float,
    *,
    head_us: float = 3.0,
    hbm_us: float = 0.0,
    stage: str = "ffn",
    layer_kind: str = "moe",
    family: str = "test",
) -> OpRecord:
    is_comm = role == "COMM"
    return OpRecord(
        op_id=op_id,
        module_name="m0",
        op_name=op_name,
        family=family,
        layer_idx=0,
        stage=stage,
        layer_kind=layer_kind,
        sync_segment_id=0,
        op_role=role,
        is_comm=is_comm,
        in_backbone=True,
        cube_flops=1e9 if role in ("AIC", "MIX") else 0.0,
        vector_flops=1e7 if role in ("AIV", "MIX") else 0.0,
        mem_bytes=1e6,
        mandatory_mem_bytes=1e6 if role != "AIV" else 0.0,
        intermediate_act_bytes=0.0 if role != "AIV" else 1e6,
        comm_bytes=1e6 if is_comm else 0.0,
        head_us=0.0 if is_comm else head_us,
        cube_us=exec_us if role in ("AIC", "MIX") else 0.0,
        vector_us=exec_us if role == "AIV" else 0.0,
        mem_us=hbm_us,
        comm_us=exec_us if is_comm else 0.0,
        rtt_us=2.0 if is_comm else 0.0,
        llmsim_cost_us=(0.0 if is_comm else head_us) + exec_us,
        exec_us=exec_us,
        aic_occ_us=exec_us if role in ("AIC", "MIX") else 0.0,
        aiv_occ_us=exec_us if role in ("AIV", "MIX") else 0.0,
        hbm_us=hbm_us,
        comm_occ_us=exec_us if is_comm else 0.0,
        peak_cube_us=exec_us * 0.75 if role in ("AIC", "MIX") else 0.0,
        peak_vector_us=exec_us * 0.60 if role == "AIV" else 0.0,
        peak_mem_us=hbm_us * 0.70,
        peak_comm_us=exec_us * 0.85 if is_comm else 0.0,
    )


class TestTrack1UpperBounds(unittest.TestCase):
    def test_llmsim_exact_numerical_parity_full_scope(self) -> None:
        """Sum of OpRecord.llmsim_cost_us in full scope matches llm-sim org_total_time exactly."""
        for name, preset_path in PRESETS.items():
            cfg = json.loads(preset_path.read_text(encoding="utf-8"))
            decoder, hw = build_llmsim_decoder(
                model_path=cfg["model"],
                hardware_path=cfg["hardware"],
                quant_path=cfg["quant"],
                offload_path=cfg["offload"],
                inf_overrides=cfg["inf_overrides"],
                model_overrides=cfg["model_overrides"],
            )
            llmsim_org_ms = (decoder.get_cost_time() / hw.vector_cost_ratio) * 1e3
            ops = extract_op_records(decoder, hw, scope="full", unhide_dispatch=True)
            extracted_ms = sum(op.llmsim_cost_us for op in ops) / 1000.0
            self.assertAlmostEqual(
                extracted_ms,
                llmsim_org_ms,
                places=6,
                msg=f"Parity mismatch on {name}: {extracted_ms} vs {llmsim_org_ms}",
            )

    def test_mix_dual_pool_vs_pure_overlap(self) -> None:
        """Pure AIC + pure AIV can overlap; a MIX op occupies BOTH AIC and AIV pools."""
        hw = HardwareSpec(name="test-a5")
        sw = FusionSwitches(ub_act_elim_ratio=0.0, tile_stream_overlap=1.0, stream_tiles=100)

        # Case 1: Pure AIC (100 us) + Pure AIV (100 us) -> can overlap to ~100 us
        ops_pure = [
            _make_dummy_op(0, "op_a", "AIC", 100.0, hbm_us=40.0),
            _make_dummy_op(1, "op_b", "AIV", 100.0, hbm_us=40.0),
        ]
        rep_pure = compute_upper_bounds(ops_pure, hw, scenario_name="pure", switches=sw)
        self.assertAlmostEqual(rep_pure.pool_sums_sched_ms["AIC"], 0.100, places=6)
        self.assertAlmostEqual(rep_pure.pool_sums_sched_ms["AIV"], 0.100, places=6)
        self.assertLess(rep_pure.l_sched_global_ms, 0.110)

        # Case 2: MIX (100 us) + Pure AIV (100 us) -> AIV pool is 200 us, cannot overlap free
        ops_mix = [
            _make_dummy_op(0, "op_mix", "MIX", 100.0, hbm_us=40.0),
            _make_dummy_op(1, "op_vec", "AIV", 100.0, hbm_us=40.0),
        ]
        rep_mix = compute_upper_bounds(ops_mix, hw, scenario_name="mix", switches=sw)
        self.assertAlmostEqual(rep_mix.pool_sums_sched_ms["AIC"], 0.100, places=6)
        self.assertAlmostEqual(rep_mix.pool_sums_sched_ms["AIV"], 0.200, places=6)
        self.assertAlmostEqual(rep_mix.l_sched_global_ms, 0.200, places=6)

    def test_monotonicity_and_real_board_sandwich(self) -> None:
        """Verify strict monotonicity across all presets and real-board sandwich L <= MK <= VA."""
        for name, preset_path in PRESETS.items():
            reports = run_preset(preset_path, mode="both")
            self.assertEqual(len(reports), 2)
            for rep in reports:
                chain = [
                    rep.l_hw_peak_ref_ms,
                    rep.l_fused_global_ms,
                    rep.l_fused_stage_ms,
                    rep.l_sched_stage_ms,
                    rep.l_sched_op_overlap_ms,
                    rep.l_no_launch_ms,
                    rep.t_native_serial_ms,
                ]
                for lo, hi in zip(chain, chain[1:]):
                    self.assertLessEqual(lo, hi + 1e-9, f"Monotonicity violated in {rep.scenario_name}/{rep.calibration_name}: {chain}")
                self.assertLessEqual(rep.l_sched_global_ms, rep.l_sched_stage_ms + 1e-9)
                self.assertLessEqual(rep.l_fused_global_ms, rep.l_sched_global_ms + 1e-9)

            # Calibrated report must sit below real measured MK device span (valid lower bound!)
            cal_rep = reports[1]
            self.assertTrue(cal_rep.calibrated)
            mk_dev = cal_rep.measured_refs_ms["mk_device_ms"]
            va_dev = cal_rep.measured_refs_ms["va_device_ms"]
            self.assertIsNotNone(mk_dev)
            self.assertIsNotNone(va_dev)
            self.assertLess(cal_rep.l_sched_stage_ms, mk_dev)
            self.assertLess(mk_dev, va_dev)

    def test_10t_first_dispatch_skew_preserved_in_calibration(self) -> None:
        """First dispatch layer receives the calibrated 942 us arrival skew so removing it saves ~0.94 ms."""
        cal_rep = run_preset(PRESETS["10t_bs4"], mode="calibrated")[0]
        self.assertAlmostEqual(
            cal_rep.fusion_lever_savings_ms["first_dispatch_skew_saved_ms"],
            0.942,
            places=3,
        )


if __name__ == "__main__":
    unittest.main()
