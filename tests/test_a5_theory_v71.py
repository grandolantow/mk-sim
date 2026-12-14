"""Local, deterministic Track 1 v7.1 acceptance and adversarial mutation tests."""
import copy
import json
import shutil
import sys
import tempfile
import unittest
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mk_sim.a5_theory_v7 import certificate as v7_cert_mod, solver as s
from mk_sim.a5_theory_v7.certificate import OUT as V7_OUT
from mk_sim.a5_theory_v7.evidence import HARD, PATH, SKU, canonical, fmt, sha
from mk_sim.a5_theory_v7.v71 import (
    ALL_STEPS,
    ARM_DIRS,
    CAPTURE_118,
    FROZEN_V7_SHA256,
    OUT,
    PROFILED_STEPS,
    REPORT,
    TRIAL1_STEPS,
    build_certificate_v71,
    device_witnesses_118,
    parse_timing_records,
    render_v71,
    validate_window_routing,
    verify_four_arm_routing_parity,
)
from mk_sim.a5_theory_v7.v71 import paired_118


@lru_cache(maxsize=1)
def cert():
    return build_certificate_v71()


def _write_sha256sums(root: Path, rel_paths: list[str]) -> dict[str, str]:
    sums = {}
    lines = []
    for rel in sorted(rel_paths):
        h = sha(root / rel)
        sums[rel] = h
        lines.append(f"{h}  {rel}")
    (root / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf8")
    return sums


class DeviceInfo118(unittest.TestCase):
    def test_all_8_ranks_identity_and_cross_host_parity(self):
        p = cert()["p9b"]
        d116 = p["devices"]
        d118 = p["devices_118"]
        self.assertEqual(len(p["devices_verified_hosts"]), 2)
        self.assertTrue(p["devices_verified_hosts"][0].endswith(".116"))
        self.assertTrue(p["devices_verified_hosts"][1].endswith(".118"))
        self.assertEqual(d118["host"], p["devices_verified_hosts"][1])
        self.assertEqual(d118["device_count"], 8)
        self.assertEqual(d118["grade"], "D")
        self.assertEqual(d118["sku_assumption"], "DT32")
        self.assertEqual(d118["core_config"], (32, 64, 1650, 1650))
        self.assertEqual(d118["chip_name"], "Ascend950DT")
        self.assertEqual(d118["npu_name"], "9582")
        self.assertEqual(d118["chip_version"], "V120")
        self.assertEqual(d118["hbm_capacity_mib"], 98304)
        self.assertEqual(d118["hbm_capacity_gib"], 96)
        self.assertEqual(d118["hbm_clock_mhz"], 4000)
        self.assertEqual(d118["cann_version"], "9.2.1")
        self.assertTrue(d118["all_8_idle_before_and_after"])
        self.assertTrue(d118["core_identity_verified"])
        self.assertTrue(d118["chip_name_and_hbm_capacity_verified"])
        # Strict evidence boundary: configured clock is not unconditional physical max clock
        self.assertFalse(d118["absolute_clock_verified"])
        self.assertFalse(d118["hbm_bandwidth_ceiling_verified_by_device"])
        self.assertEqual(set(d118["devices"]), set(range(8)))
        for rank in range(8):
            self.assertEqual(d118["devices"][rank]["config"], d116["devices"][rank]["config"])
            self.assertEqual(d118["devices"][rank]["chip_name"], "Ascend950DT")
            self.assertEqual(d118["devices"][rank]["hbm_capacity_mib"], 98304)

    def test_device_info_118_rejects_mutations(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            shutil.copytree(CAPTURE_118 / "device_info_118", tdir / "device_info_118")
            rels = [
                p.relative_to(tdir).as_posix()
                for p in sorted((tdir / "device_info_118").rglob("*"))
                if p.is_file()
            ]
            _write_sha256sums(tdir, rels)
            # Clean copy passes
            ok = device_witnesses_118(tdir)
            self.assertEqual(ok["device_count"], 8)

            # 1. Tampered info.json.0 without SHA256SUMS update fails
            info0_path = tdir / "device_info_118/info_json/info.json.0"
            orig_info0 = info0_path.read_bytes()
            mut = json.loads(orig_info0)
            mut["DeviceInfo"][0]["ai_core_num"] = 28
            info0_path.write_text(json.dumps(mut), encoding="utf8")
            with self.assertRaises(ValueError):
                device_witnesses_118(tdir)

            # 2. Wrong core count fails even when SHA256SUMS is updated
            _write_sha256sums(tdir, rels)
            with self.assertRaises(ValueError):
                device_witnesses_118(tdir)
            info0_path.write_bytes(orig_info0)

            # 3. Wrong chip name in npu_smi_details.json fails
            smi_path = tdir / "device_info_118/npu_smi_details.json"
            orig_smi = smi_path.read_bytes()
            smi_mut = json.loads(orig_smi)
            smi_mut["3"]["board"] = smi_mut["3"]["board"].replace("Ascend950DT", "Ascend950PR")
            smi_path.write_text(json.dumps(smi_mut), encoding="utf8")
            _write_sha256sums(tdir, rels)
            with self.assertRaises(ValueError):
                device_witnesses_118(tdir)
            smi_path.write_bytes(orig_smi)

            # 4. Non-idle before/after fails
            sum_path = tdir / "device_info_118/device_info_summary.json"
            orig_sum = sum_path.read_bytes()
            sum_mut = json.loads(orig_sum)
            sum_mut["all_8_idle_before_and_after"] = False
            sum_path.write_text(json.dumps(sum_mut), encoding="utf8")
            _write_sha256sums(tdir, rels)
            with self.assertRaises(ValueError):
                device_witnesses_118(tdir)


class FourArmParityAndConservation(unittest.TestCase):
    def test_four_arm_bit_identical_groups_and_ids(self):
        inst = cert()["p9b"]["p9b_instance"]
        parity = inst["four_arm_routing_parity"]
        self.assertEqual(parity["arms_verified"], ["Base", "S0-A", "S0-B", "S0-A+B"])
        self.assertEqual(parity["steps_verified"], list(ALL_STEPS))
        self.assertEqual(parity["raw_dump_files_verified"], 4 * 8 * 8)
        self.assertTrue(parity["token_parity_all_4_arms_identical"])
        self.assertTrue(parity["all_steps_groups_and_ids_bit_identical"])
        for step in ALL_STEPS:
            row = parity["per_step"][str(step)]
            self.assertTrue(row["all_4_arms_groups_identical"])
            self.assertTrue(row["all_4_arms_ids_identical"])
            self.assertEqual(len(row["groups_digest"]), 64)
            self.assertEqual(len(row["ids_digest"]), 64)

    def test_base_arm_plan_origin_and_kda_contract(self):
        p = cert()["p9b"]
        base_id = p["p9b_instance"]["base_arm_identity"]
        self.assertEqual(base_id["plan_sha256"], p["identity"]["plan_sha256"])
        self.assertEqual(base_id["origin_rank0_sha256"], p["identity"]["origin_rank0_sha256"])
        self.assertEqual(base_id["kda_output_mode"], "factors_only")
        self.assertEqual(base_id["lmhead_mode"], "dp8_bf16_shard")
        self.assertEqual(base_id["exit_code"], 0)
        self.assertEqual(base_id["non_finite_count"], 0)
        self.assertEqual(base_id["ranks_applied"], 24)

    def test_window_routing_conservation_mutations_rejected(self):
        arm_base = CAPTURE_118 / "arms/arm1_base"
        receipt = json.loads(
            (arm_base / "w8_routing_receipts/w8_routing_receipt_step8.json").read_bytes(),
            parse_float=F,
        )
        dumps = {
            r: json.loads((arm_base / f"routing-dumps/rank-{r}-step-8.json").read_bytes(), parse_float=F)
            for r in range(8)
        }
        # Baseline valid
        ok = validate_window_routing(dumps, receipt, expected_step=8, expected_profiled=False)
        self.assertEqual(ok["total_routed_rows"], 76800)

        # 1. Flip one expert in ids -> breaks groups==ids consistency
        bad_ids = copy.deepcopy(dumps)
        tok = bad_ids[0]["ids"][0][0]
        replacement = next(e for e in range(56) if e not in tok)
        tok[0] = replacement
        with self.assertRaises(ValueError):
            validate_window_routing(bad_ids, receipt, expected_step=8, expected_profiled=False)

        # 2. Duplicate expert in top-16
        dup_ids = copy.deepcopy(dumps)
        dup_ids[0]["ids"][0][0][0] = dup_ids[0]["ids"][0][0][1]
        with self.assertRaises(ValueError):
            validate_window_routing(dup_ids, receipt, expected_step=8, expected_profiled=False)

        # 3. Out-of-range expert id 56
        oor_ids = copy.deepcopy(dumps)
        oor_ids[0]["ids"][0][0][0] = 56
        with self.assertRaises(ValueError):
            validate_window_routing(oor_ids, receipt, expected_step=8, expected_profiled=False)

        # 4. Profiled flag mismatch (step 8 is unprofiled)
        with self.assertRaises(ValueError):
            validate_window_routing(dumps, receipt, expected_step=8, expected_profiled=True)

        # 5. Profiled step 37 rejected if expected_profiled=False
        rec37 = json.loads(
            (arm_base / "w8_routing_receipts/w8_routing_receipt_step37.json").read_bytes(),
            parse_float=F,
        )
        dumps37 = {
            r: json.loads((arm_base / f"routing-dumps/rank-{r}-step-37.json").read_bytes(), parse_float=F)
            for r in range(8)
        }
        with self.assertRaises(ValueError):
            validate_window_routing(dumps37, rec37, expected_step=37, expected_profiled=False)

        # 6. Mismatched start_pos across ranks
        bad_pos_rec = copy.deepcopy(receipt)
        bad_pos_rec["per_rank_start_positions"]["7"] = 8969
        with self.assertRaises(ValueError):
            validate_window_routing(dumps, bad_pos_rec, expected_step=8, expected_profiled=False)

        # 7. Duplicate request_id across ranks
        bad_req_rec = copy.deepcopy(receipt)
        bad_req_rec["per_rank_request_ids"]["1"] = bad_req_rec["per_rank_request_ids"]["0"]
        with self.assertRaises(ValueError):
            validate_window_routing(dumps, bad_req_rec, expected_step=8, expected_profiled=False)

    def test_four_arm_parity_rejects_single_arm_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            shutil.copy2(CAPTURE_118 / "p9b_4arm_summary.json", tdir / "p9b_4arm_summary.json")
            rels = ["p9b_4arm_summary.json"]
            for _, arm_dir in ARM_DIRS:
                dest_dir = tdir / f"arms/{arm_dir}/routing-dumps"
                dest_dir.mkdir(parents=True, exist_ok=True)
                for r in range(8):
                    rel = f"arms/{arm_dir}/routing-dumps/rank-{r}-step-8.json"
                    shutil.copy2(CAPTURE_118 / rel, tdir / rel)
                    rels.append(rel)
            sums = _write_sha256sums(tdir, rels)
            _, ok_parity = verify_four_arm_routing_parity(tdir, sums, steps=(8,))
            self.assertTrue(ok_parity["all_steps_groups_and_ids_bit_identical"])

            # Mutate one expert in arm4_s0ab rank 0 step 8 and recompute SHA256SUMS
            target = tdir / "arms/arm4_s0ab/routing-dumps/rank-0-step-8.json"
            raw = json.loads(target.read_bytes())
            raw["ids"][0][0][0], raw["ids"][0][0][1] = raw["ids"][0][0][1], raw["ids"][0][0][0]
            target.write_text(json.dumps(raw), encoding="utf8")
            sums = _write_sha256sums(tdir, rels)
            with self.assertRaises(ValueError):
                verify_four_arm_routing_parity(tdir, sums, steps=(8,))


class PairedBoundsAndExactFractions(unittest.TestCase):
    def test_trial1_five_windows_exact_goldens(self):
        inst = cert()["p9b"]["p9b_instance"]
        self.assertEqual(inst["status"], "PAIRED")
        self.assertEqual(inst["comparison_status"], "COMPATIBLE")
        t1 = inst["trial1_unprofiled"]
        self.assertEqual(t1["steps"], list(TRIAL1_STEPS))
        self.assertFalse(t1["tile_profiled"])
        wins = t1["windows"]
        self.assertEqual(len(wins), 5)

        expected_rows = [
            (8, 8967, 2, 524, F("11.173866844"), F("11.242273692"), F("2.26"), F("2.25")),
            (12, 8975, 2, 523, F("11.163839836"), F("11.232246684"), F("2.26"), F("2.25")),
            (16, 8983, 0, 522, F("11.153812828"), F("11.222219676"), F("2.27"), F("2.25")),
            (20, 8991, 2, 522, F("11.153812828"), F("11.222219676"), F("2.26"), F("2.25")),
            (24, 8999, 4, 522, F("11.153812828"), F("11.222219676"), F("2.26"), F("2.25")),
        ]
        for row, (step, pos, hot_r, act, lw, lf, cw_ceil, fc_ceil) in zip(wins, expected_rows, strict=True):
            self.assertEqual(row["step"], step)
            self.assertEqual(row["start_pos"], pos)
            self.assertFalse(row["tile_profiled"])
            self.assertEqual(row["pairing_status"], "PAIRED")
            self.assertEqual(row["hottest_weight_rank"], hot_r)
            self.assertEqual(row["hottest_weight_active_experts"], act)
            self.assertEqual(row["cold_weights"]["lower_ms"], lw)
            self.assertEqual(row["full_cold_read"]["lower_ms"], lf)
            self.assertEqual(lf - lw, F("0.068406848"))
            self.assertEqual(row["full_cold_read"]["hbm_ledger_B"]["kda_full_state_write"], 0)
            self.assertEqual(row["full_cold_read"]["hbm_ledger_B"]["kda_seed_read"], 247463936)
            self.assertEqual(row["full_cold_read"]["hbm_ledger_B"]["li_unique_pool_read"], 5617920)
            self.assertEqual(row["full_cold_read"]["hbm_ledger_B"]["sfa_unique_kv_read"], 20545536)

            c_w = row["cold_weights"]["comparison"]
            c_f = row["full_cold_read"]["comparison"]
            self.assertEqual(c_w["status"], "COMPATIBLE")
            self.assertEqual(c_f["status"], "COMPATIBLE")
            self.assertFalse(c_w["bound_violation"])
            self.assertFalse(c_f["bound_violation"])
            self.assertEqual(c_w["speedup_ceiling"], cw_ceil)
            self.assertEqual(c_f["speedup_ceiling"], fc_ceil)
            self.assertEqual(c_w["signed_residual_ms"], row["observed_max_rank_ms"] - lw)
            self.assertEqual(c_f["signed_residual_ms"], row["observed_max_rank_ms"] - lf)

        cw = t1["summary_cold_weights"]
        fc = t1["summary_full_cold_read"]
        self.assertEqual(cw["status"], "COMPATIBLE")
        self.assertEqual(cw["pairing_status"], "PAIRED")
        self.assertEqual(cw["window_count"], 5)
        self.assertEqual(cw["median_L_ms"], F("11.153812828"))
        self.assertEqual(cw["ratio_of_medians_ceil_2dp"], F("2.26"))
        self.assertEqual(cw["median_of_ratios_ceil_2dp"], F("2.26"))
        self.assertEqual(fc["status"], "COMPATIBLE")
        self.assertEqual(fc["median_L_ms"], F("11.222219676"))
        self.assertEqual(fc["ratio_of_medians_ceil_2dp"], F("2.25"))
        self.assertEqual(fc["median_of_ratios_ceil_2dp"], F("2.25"))

    def test_profiled_frames_strictly_isolated_from_trial1(self):
        inst = cert()["p9b"]["p9b_instance"]
        prof = inst["profiled_body_control"]
        self.assertEqual(prof["steps"], list(PROFILED_STEPS))
        self.assertTrue(prof["tile_profiled"])
        self.assertFalse(prof["included_in_trial1_summary"])
        self.assertTrue(set(prof["steps"]).isdisjoint(set(inst["trial1_unprofiled"]["steps"])))
        expected = [
            (37, 524, F("11.173866844"), F("11.242273692")),
            (38, 525, F("11.183893852"), F("11.252300700")),
            (39, 523, F("11.163839836"), F("11.232246684")),
        ]
        for row, (step, act, lw, lf) in zip(prof["windows"], expected, strict=True):
            self.assertEqual(row["step"], step)
            self.assertTrue(row["tile_profiled"])
            self.assertEqual(row["hottest_weight_active_experts"], act)
            self.assertEqual(row["cold_weights"]["lower_ms"], lw)
            self.assertEqual(row["full_cold_read"]["lower_ms"], lf)
            self.assertGreater(row["observed_max_rank_ms"], 190)

    def test_trial1_full_32_window_baseline_on_118(self):
        t32 = cert()["p9b"]["p9b_instance"]["trial1_full_32_window_baseline"]
        self.assertEqual(t32["window_count"], 32)
        self.assertEqual(t32["positions"][0], 8961)
        self.assertEqual(t32["positions"][-1], 9023)
        self.assertEqual(fmt(t32["critical_median_ms"]), "25.204456")
        self.assertEqual(fmt(t32["pooled_median_ms"]), "25.196835")
        cmp_rf = t32["route_free_a_abi_comparison"]
        self.assertEqual(cmp_rf["status"], "COMPATIBLE")
        self.assertEqual(cmp_rf["speedup_ceiling"], F("3.40"))


class ExactB8RemoteReturn(unittest.TestCase):
    def test_three_column_b8_breakthrough_exact_goldens(self):
        inst = cert()["p9b"]["p9b_instance"]
        t1_expected = [
            (8, 6265, 8928, 8502, "353.481326", "361.642606", "309.296160", "316.437280"),
            (12, 6321, 8965, 8452, "354.780343", "362.941623", "310.432800", "317.573920"),
            (16, 6251, 8848, 8459, "350.672640", "358.833920", "306.838560", "313.979680"),
            (20, 6357, 8997, 8489, "355.903817", "364.065097", "311.415840", "318.556960"),
            (24, 6240, 8843, 8486, "350.497097", "358.658377", "306.684960", "313.826080"),
        ]
        for row, (step, rem_low, rem_act, rem_rx, b8_350, abi_350, b8_400, abi_400) in zip(
            inst["trial1_unprofiled"]["windows"], t1_expected, strict=True
        ):
            b = row["b8_tx"]
            self.assertEqual(row["step"], step)
            self.assertEqual(b["pigeonhole_remote_rows"], 5400)
            self.assertEqual(b["groups_lower_remote_rows"], rem_low)
            self.assertEqual(b["ids_actual_remote_rows_tx"], rem_act)
            self.assertEqual(b["ids_actual_remote_rows_rx"], rem_rx)
            self.assertEqual(b["ids_actual_hottest_tx_rank"], 0)
            self.assertTrue(b["network_cut_verified"])
            self.assertLess(5400, rem_low)
            self.assertLess(rem_low, rem_act)
            self.assertGreater(rem_act, rem_rx)
            m350 = b["by_link_gbs"]["350"]["methods"]
            m400 = b["by_link_gbs"]["400"]["methods"]
            self.assertEqual(fmt(m350["ids_actual"]["b8_only_tx_us"]), b8_350)
            self.assertEqual(fmt(m350["ids_actual"]["full_abi_tx_us"]), abi_350)
            self.assertEqual(fmt(m400["ids_actual"]["b8_only_tx_us"]), b8_400)
            self.assertEqual(fmt(m400["ids_actual"]["full_abi_tx_us"]), abi_400)
            # Check exact ratio between 350 and 400 GB/s
            self.assertEqual(m350["ids_actual"]["full_abi_tx_us"] / m400["ids_actual"]["full_abi_tx_us"], F(400, 350))

    def test_local_plus_remote_exact_conservation(self):
        inst = cert()["p9b"]["p9b_instance"]
        all_wins = inst["trial1_unprofiled"]["windows"] + inst["profiled_body_control"]["windows"]
        self.assertEqual(len(all_wins), 8)
        for row in all_wins:
            routes = row["routes"]
            self.assertEqual(sum(routes["routed"].values()), 76800)
            for rank in range(8):
                self.assertEqual(
                    row["local_rows_by_rank"][rank] + routes["remote_actual"][rank],
                    routes["routed"][rank],
                )
                self.assertGreaterEqual(routes["remote_actual"][rank], routes["remote_lower"][rank])


class StrictGatesAndNoClamping(unittest.TestCase):
    def test_no_clamping_on_bound_violation(self):
        bad = s.compare(F("10.0"), F("11.173866844"), "same", "same")
        self.assertEqual(bad["status"], "BOUND_VIOLATION")
        self.assertTrue(bad["bound_violation"])
        self.assertEqual(bad["signed_residual_ms"], F("-1.173866844"))
        self.assertIsNone(bad["speedup_ceiling"])

        agg = s.compare_windows([(F("25.0"), F("11.15"), "a", "a"), (F("10.0"), F("11.15"), "b", "b")])
        self.assertEqual(agg["status"], "BOUND_VIOLATION")

    def test_timing_records_rejects_duplicate_and_nonpositive(self):
        orig = (CAPTURE_118 / "arms/arm1_base/timing_records.jsonl").read_text(encoding="utf8")
        lines = orig.splitlines()
        with tempfile.TemporaryDirectory() as tmp:
            dup_path = Path(tmp) / "dup.jsonl"
            dup_path.write_text("\n".join([lines[0], lines[0]]) + "\n", encoding="utf8")
            with self.assertRaises(ValueError):
                parse_timing_records(dup_path)

            neg_path = Path(tmp) / "neg.jsonl"
            marker = "DSpark W8 timing "
            obj = json.loads(lines[0].split(marker, 1)[1])
            obj["ms"]["graph_device"] = -1.0
            neg_path.write_text(marker + json.dumps(obj) + "\n", encoding="utf8")
            with self.assertRaises(ValueError):
                parse_timing_records(neg_path)

    def test_hard_spec_and_k17_cuts_remain_strict(self):
        c = cert()
        self.assertEqual(c["proof_classes"][HARD]["status"], "SYMBOLIC_ONLY")
        self.assertIsNone(c["proof_classes"][HARD]["lower_ns"])
        self.assertFalse(c["p9b"]["k17"]["350"]["prefix_cut"]["admitted"])
        self.assertEqual(c["proof_classes"][PATH]["K17_cycles"], 67584)
        self.assertEqual(c["proof_classes"][SKU]["paired_instance_status"], "PAIRED")
        self.assertEqual(c["proof_classes"][SKU]["paired_instance_comparison_status"], "COMPATIBLE")

    def test_empirical_diagnostics_isolated_from_v71(self):
        original = cert()
        with patch.object(v7_cert_mod, "excluded_diagnostics", return_value={"alpha": 10**12}):
            altered = build_certificate_v71()
        self.assertNotEqual(original["hardware_references"], altered["hardware_references"])
        for key in ("proof_digest", "proof_classes", "workloads", "operators", "p9b"):
            self.assertEqual(original[key], altered[key])


class ReproducibilityAndFrozenIntegrity(unittest.TestCase):
    def test_v71_json_and_report_roundtrip(self):
        data = cert()
        self.assertEqual(data["schema_version"], "track1_a5_theory_v7.1")
        out_bytes = OUT.read_bytes()
        self.assertEqual(json.loads(out_bytes), json.loads(canonical(data)))
        self.assertEqual(REPORT.read_bytes(), render_v71(data, sha(OUT)).encode("utf8"))
        # Ensure zero machine-specific absolute paths leak into the JSON certificate
        text = out_bytes.decode("utf8")
        for forbidden in ("D:/projects", "D:\\projects", "C:/Users", "C:\\Users"):
            self.assertNotIn(forbidden, text)

    def test_v70_and_v6_frozen_files_untouched(self):
        data = cert()
        self.assertEqual(sha(V7_OUT), FROZEN_V7_SHA256)
        self.assertEqual(data["previous_v7"]["archive_sha256"], FROZEN_V7_SHA256)
        for name, expected in {
            "a5_resource_theory.py": "c5ace8886ad4a0e2d741f75b0744805c72f85d74dc22f271233cc5a75b861ff2",
            "theoretical_bounds.py": "ea08f3b26a3e948e0338efaae3c32a457d64f293990520eed3accd7aed1dbc04",
            "run_a5_theory_v6.py": "3bb6ba2bd9affcd96b2fefb74fe5b231002c5661b3ffbb715f061808a30af86a",
            "tile_cost_model.py": "dcdc566e256e6fb6566202e9dc127ff2a127582cfac7fedd2605f8fe34eda3c3",
        }.items():
            self.assertEqual(data["source_sha256"][name], expected)
        self.assertEqual(
            data["previous"]["archive_sha256"],
            "5d47d3a5d964fb9f7871f3b9e0f056a6e82101b4c2158e45cd396e8bd7b90526",
        )


if __name__ == "__main__":
    unittest.main()
