"""End-to-end tests for Grade M HardwareProfile loading and mk-sim bridges."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest

from mk_sim.hardware_probe_profile import (
    HARDWARE_PROFILE_SCHEMA_VERSION,
    REQUIRED_ONCHIP_ROUTES,
    load_hardware_probe_profile,
    resolve_hardware_capabilities,
    to_route2_bus_params,
    to_track1_onchip_bounds,
    validate_hardware_probe_profile,
)


WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
BASELINE_PROFILE_PATH = (
    WORKSPACE_ROOT
    / "mk-hotswap"
    / "mk_hotswap"
    / "probe"
    / "profiles"
    / "ascend950dt_9581_116_cann921.json"
)


class TestHardwareProbeProfile(unittest.TestCase):
    def test_load_real_116_baseline_profile(self):
        self.assertTrue(BASELINE_PROFILE_PATH.is_file(), f"missing {BASELINE_PROFILE_PATH}")
        profile = load_hardware_probe_profile(BASELINE_PROFILE_PATH)
        self.assertEqual(profile.schema_version, HARDWARE_PROFILE_SCHEMA_VERSION)
        self.assertEqual(profile.provenance["evidence_grade"], "M")
        self.assertTrue(profile.provenance["disasm_verified"])
        self.assertTrue(profile.provenance["mxfp4_disasm_verified"])
        self.assertTrue(profile.provenance["sha256_manifest_verified"])
        self.assertEqual(profile.provenance["sha256_file_count"], 48)
        self.assertEqual(profile.hardware["device"], "Ascend950DT_9581")
        self.assertEqual(profile.hardware["aic_count"], 32)
        self.assertEqual(profile.hardware["aiv_count"], 64)
        self.assertEqual(profile.hardware["l2_mib"], 128)

        # Round-trip digest verification
        profile_checked = load_hardware_probe_profile(
            BASELINE_PROFILE_PATH, expected_digest=profile.digest
        )
        self.assertEqual(profile_checked.digest, profile.digest)

    def test_to_track1_onchip_bounds(self):
        profile = load_hardware_probe_profile(BASELINE_PROFILE_PATH)
        bounds = to_track1_onchip_bounds(profile)
        self.assertEqual(bounds["grade"], "M")
        self.assertEqual(set(bounds["onchip_pipes"].keys()), set(REQUIRED_ONCHIP_ROUTES))
        for route in REQUIRED_ONCHIP_ROUTES:
            entry = bounds["onchip_pipes"][route]
            self.assertEqual(entry["grade"], "M")
            self.assertEqual(entry["status"], "measured")
            self.assertGreater(entry["bw_tbps"], 2.0)
            self.assertIn(profile.digest[:12], entry["source"])

        self.assertAlmostEqual(bounds["onchip_pipes"]["L1->L0A"]["bw_tbps"], 12.9164, places=3)
        self.assertAlmostEqual(bounds["onchip_pipes"]["L1->L0B"]["bw_tbps"], 12.9371, places=3)
        self.assertAlmostEqual(bounds["onchip_pipes"]["L1->UB"]["bw_tbps"], 6.7562, places=3)
        self.assertAlmostEqual(bounds["onchip_pipes"]["L0C->UB"]["bw_tbps"], 13.0994, places=3)
        self.assertAlmostEqual(bounds["onchip_pipes"]["L0C->GM"]["bw_tbps"], 2.5930, places=3)
        self.assertAlmostEqual(bounds["onchip_pipes"]["UB->L1"]["bw_tbps"], 13.5122, places=3)
        self.assertAlmostEqual(bounds["onchip_pipes"]["UB->GM"]["bw_tbps"], 5.2085, places=3)

        self.assertAlmostEqual(bounds["cube"]["BF16"]["tflops"], 424.9225, places=2)
        self.assertAlmostEqual(bounds["cube"]["FP8"]["tflops"], 803.0890, places=2)
        self.assertAlmostEqual(bounds["cube"]["MXFP4"]["tflops"], 1650.7473, places=2)
        self.assertTrue(bounds["cube"]["MXFP4"]["native_isa"])
        self.assertEqual(bounds["cube"]["MXFP4"]["isa_instruction"], "MMAD_MX.e2m1e2m1")

        self.assertTrue(bounds["l2"]["asymmetric_cliff"])
        self.assertEqual(bounds["l2"]["aiv_cliff_mib"], 112)
        self.assertEqual(bounds["l2"]["aic_cliff_mib"], 160)
        self.assertAlmostEqual(bounds["l2"]["single_path_peak_tbps"], 5.2808, places=3)

    def test_to_route2_bus_params_and_diff(self):
        profile = load_hardware_probe_profile(BASELINE_PROFILE_PATH)
        params = to_route2_bus_params(profile)
        self.assertEqual(params["grade"], "M")
        self.assertAlmostEqual(params["per_cluster_read_gbps"], 164.84, places=1)
        self.assertAlmostEqual(params["read_peak_tbps"], 4.0410, places=3)
        self.assertAlmostEqual(params["mix_read_tbps"], 3.9771, places=3)
        self.assertAlmostEqual(params["write_peak_tbps"], 3.7698, places=3)
        self.assertAlmostEqual(params["rw_mixed_tbps"], 3.0251, places=3)
        self.assertAlmostEqual(params["l2_single_path_tbps"], 5.2808, places=3)
        self.assertEqual(params["l2_aiv_cliff_mib"], 112)
        self.assertEqual(params["l2_aic_cliff_mib"], 160)
        self.assertAlmostEqual(params["hot_64b_atomic_ns"], 45.5083, places=3)

        diff = params["diff_vs_bus_physics_v2"]
        # Validate exact BusPhysicsV2 baseline comparisons
        self.assertEqual(diff["b_r1_per_cluster_read"]["baseline"], 165.0)
        self.assertLess(abs(diff["b_r1_per_cluster_read"]["pct_diff"]), 0.5)
        self.assertEqual(diff["B_R_aic_peak"]["baseline"], 3880.0)
        self.assertGreater(diff["B_R_aic_peak"]["delta"], 150.0)
        self.assertEqual(diff["B_W_write_peak"]["baseline"], 3650.0)
        self.assertGreater(diff["B_W_write_peak"]["delta"], 100.0)
        self.assertEqual(diff["B_dup_parameter"]["baseline"], 3130.0)
        self.assertLess(diff["B_dup_parameter"]["delta"], 0.0)
        self.assertGreater(diff["B_dup_duration_model"]["delta"], 150.0)
        self.assertEqual(diff["L2_aiv_cliff_mib"]["delta"], -16.0)
        self.assertEqual(diff["L2_aic_cliff_mib"]["delta"], 32.0)

    def test_rejects_tampered_and_illegal_profiles(self):
        raw = json.loads(BASELINE_PROFILE_PATH.read_text(encoding="utf-8"))

        # 1. Wrong schema_version
        bad = copy.deepcopy(raw)
        bad["schema_version"] = "mk-hardware-profile/v999"
        with self.assertRaises(ValueError):
            validate_hardware_probe_profile(bad)

        # 2. Non-M evidence grade
        bad = copy.deepcopy(raw)
        bad["provenance"]["evidence_grade"] = "E"
        with self.assertRaises(ValueError):
            validate_hardware_probe_profile(bad)

        # 3. Tampered digest expectation
        with self.assertRaises(ValueError):
            load_hardware_probe_profile(BASELINE_PROFILE_PATH, expected_digest="0" * 64)

        # 4. Tampered file SHA256
        with self.assertRaises(ValueError):
            load_hardware_probe_profile(BASELINE_PROFILE_PATH, expected_file_sha256="f" * 64)

        # 5. Tampered scalar vs RateStats median
        bad = copy.deepcopy(raw)
        bad["dram"]["write_tbps"] = 9.99
        with self.assertRaises(ValueError):
            validate_hardware_probe_profile(bad)

        # 6. Tampered sha256_manifest count or invalid hex
        bad = copy.deepcopy(raw)
        bad["provenance"]["sha256_file_count"] = 1
        with self.assertRaises(ValueError):
            validate_hardware_probe_profile(bad)

        # 7. Missing required on-chip route
        bad = copy.deepcopy(raw)
        del bad["onchip"]["UB->L1"]
        with self.assertRaises(ValueError):
            validate_hardware_probe_profile(bad)

        # 8. Negative / physically illegal bandwidth
        bad = copy.deepcopy(raw)
        bad["atomic"]["hot_64b_ns"] = -1.0
        with self.assertRaises(ValueError):
            validate_hardware_probe_profile(bad)

        # 9. Malformed JSON file
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "corrupt.json"
            p.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_hardware_probe_profile(p)

    def test_supports_unsupported_in_sdk_onchip_path(self):
        raw = json.loads(BASELINE_PROFILE_PATH.read_text(encoding="utf-8"))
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
            "notes": "copy_cbuf_to_ubuf unavailable",
        }
        profile = validate_hardware_probe_profile(raw)
        bounds = to_track1_onchip_bounds(profile)
        self.assertEqual(bounds["onchip_pipes"]["L1->UB"]["status"], "unsupported_in_sdk")
        self.assertEqual(bounds["onchip_pipes"]["L1->UB"]["grade"], "U")
        self.assertIsNone(bounds["onchip_pipes"]["L1->UB"]["bw_tbps"])

        # Two-tier resolution: unmeasured L1->UB stays on spec_default while measured fields override to Grade M
        defaults = {
            "onchip:L1->UB:tbps": 6.76,
            "onchip:L0C->UB:tbps": 6.76,
            "l2_single_path_tbps": 13.52,
            "cube:mxfp4:tflops": 865.1,
            "custom_interconnect_gbps": 350.0,
        }
        only_def = resolve_hardware_capabilities(defaults, measured_profile=None, default_grade="D")
        self.assertEqual(only_def["mode"], "spec_default_only")
        self.assertEqual(only_def["override_count"], 0)
        self.assertEqual(only_def["parameters"]["l2_single_path_tbps"]["value"], 13.52)
        self.assertEqual(only_def["parameters"]["l2_single_path_tbps"]["grade"], "D")

        merged = resolve_hardware_capabilities(defaults, measured_profile=profile, default_grade="D")
        self.assertEqual(merged["mode"], "measured_override")
        self.assertEqual(merged["parameters"]["l2_single_path_tbps"]["source_tier"], "measured_override")
        self.assertEqual(merged["parameters"]["l2_single_path_tbps"]["grade"], "M")
        self.assertAlmostEqual(merged["parameters"]["l2_single_path_tbps"]["value"], 5.2808, places=3)
        self.assertAlmostEqual(merged["parameters"]["onchip:L0C->UB:tbps"]["value"], 13.0994, places=3)
        self.assertAlmostEqual(merged["parameters"]["cube:mxfp4:tflops"]["value"], 1650.7473, places=2)
        self.assertEqual(merged["parameters"]["onchip:L1->UB:tbps"]["source_tier"], "spec_default")
        self.assertEqual(merged["parameters"]["onchip:L1->UB:tbps"]["value"], 6.76)
        self.assertEqual(merged["parameters"]["custom_interconnect_gbps"]["source_tier"], "spec_default")
        self.assertEqual(merged["parameters"]["custom_interconnect_gbps"]["value"], 350.0)


if __name__ == "__main__":
    unittest.main()
