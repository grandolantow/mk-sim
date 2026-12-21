"""Local-only regression tests. No torch imports, devices or production proposals."""
from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
from uuid import uuid4
import unittest
from unittest.mock import Mock, patch

from mk_sim.probes import probe_schema as schema
from mk_sim.probes import probe_950dt_lightweight as probe


class Probe(unittest.TestCase):
    def test_incremental_hbm_peak(self):
        npu = Mock()
        total = 128 << 30
        for mib in (4805, 4813):
            free = total - (mib << 20)
            npu.mem_get_info.return_value = free, total
            initial = probe._start_budget(npu)
            self.assertEqual(initial, mib << 20)
            npu.mem_get_info.return_value = free - schema.POOL_BYTES, total
            npu.max_memory_reserved.return_value = 700 << 20
            peak = probe._peak_bytes(npu, initial, 0)
            self.assertEqual(peak, 700 << 20)
            npu.max_memory_reserved.return_value = 0
            self.assertEqual(probe._peak_bytes(npu, initial, peak), peak)
            npu.mem_get_info.return_value = free - schema.MAX_BYTES + 1, total
            self.assertEqual(probe._peak_bytes(npu, initial, peak), schema.MAX_BYTES - 1)
            for delta, reserved in ((schema.MAX_BYTES, 0), (0, schema.MAX_BYTES)):
                npu.mem_get_info.return_value = free - delta, total
                npu.max_memory_reserved.return_value = reserved
                with self.assertRaises(RuntimeError):
                    probe._peak_bytes(npu, initial, peak)

    def test_free_memory_gate(self):
        npu = Mock()
        npu.mem_get_info.return_value = 1_999_999_999, 128 << 30
        with self.assertRaises(RuntimeError):
            probe._start_budget(npu)
        npu.set_per_process_memory_fraction.assert_not_called()
        npu.mem_get_info.return_value = 2_000_000_000, 128 << 30
        probe._start_budget(npu)
        npu.set_per_process_memory_fraction.assert_called_once()

    def test_synthetic_opt_in(self):
        p = probe.dry_run()
        for value in (False, "true", 1):
            with self.assertRaises(ValueError):
                schema.probe_to_tier1_params(p, allow_synthetic_dry_run=value)
        self.assertEqual(schema.probe_to_tier1_params(p, allow_synthetic_dry_run=True), p["values"])

    def test_fixture_and_readback(self):
        p = probe.dry_run()
        self.assertEqual(p, probe.dry_run())
        self.assertFalse(p["measured"])
        self.assertEqual(len(p["p1"]), 12)
        self.assertEqual(set(p["p3"]), {"8", "16", "24", "32"})
        with self.assertRaises(ValueError):
            schema.probe_to_tier1_params(p)
        chosen = schema.probe_to_tier1_params(json.dumps(p), allow_dry_run=True)
        self.assertEqual(set(chosen), {"cold_bw_tbs", "c_eff_l2_ratio", "t_issue_us",
                                       "t_graph_floor_ms", "kappa_route"})
        self.assertEqual(chosen["t_issue_us"], 1.)
        self.assertEqual(chosen["t_graph_floor_ms"], .016)
        self.assertEqual(chosen["c_eff_l2_ratio"], 1.5)

    def test_schema_tamper(self):
        p = probe.dry_run()
        p["values"]["kappa_route"] = 2
        with self.assertRaises(ValueError):
            schema.validate_probe(p)
        for update in (dict(device="npu:1"), dict(elapsed_s=55), dict(peak_bytes=1700000000),
                       dict(p1=[]), dict(p3={}), dict(measured=True)):
            with self.assertRaises(ValueError):
                schema.finalize_probe(dict(p, **update))

    def test_unstable_timing(self):
        p = probe.dry_run()
        p["p4"]["short_us"] = [100] * schema.REPS
        with self.assertRaises(ValueError):
            schema.finalize_probe(p)

    def test_abba(self):
        order = []
        def leg(key):
            order.append(key)
            return (len(order),)
        a, b = probe._abba(lambda: leg("A"), lambda: leg("B"))
        self.assertEqual("".join(order), "ABBA" * schema.REPS)
        self.assertEqual(a, b)

    def test_no_other_device(self):
        for env in ({"ASCEND_RT_VISIBLE_DEVICES": "1"}, {"RANK": "0"}, {"ASCEND_VISIBLE_DEVICES": "0,1"}):
            with self.assertRaises(RuntimeError):
                probe._guard(env)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            probe.main(["--device", "npu:1"])

    def test_remapped_device(self):
        torch = Mock()
        torch.npu.device_count.return_value = 1
        with patch.object(probe.ctypes, "CDLL") as library:
            library.return_value.aclrtGetPhyDevIdByLogicDevId.return_value = 0
            # rc=0 with an unresolved physical id must still fail closed.
            with self.assertRaises(RuntimeError):
                probe._device(torch)
        torch.npu.set_device.assert_not_called()

    def test_validated_wire_mapping(self):
        p = probe.dry_run()
        p.update(mode="silicon", measured=True, physical_id=0, visible_count=1,
                 golden=True, runtime={"torch": "mock", "torch_npu": "mock"})
        p.pop("source_sha256")
        result = schema.finalize_probe(p)
        self.assertEqual(schema.probe_to_tier1_params(result), p["values"])
        with self.assertRaises(ValueError):
            schema.finalize_probe(dict(p, physical_id=1))

    def test_dry_cli(self):
        out = io.StringIO()
        with redirect_stdout(out), patch.object(probe, "_silicon", side_effect=AssertionError):
            probe.main(["--dry-run", "--dtype", "fp8"])
        self.assertEqual(schema.validate_probe(out.getvalue())["p2"]["banks"], 16)


class Adapter(unittest.TestCase):
    def test_dispatch(self):
        from mk_sim.probes.adapters import adapt_probe
        with self.assertRaises(ValueError):
            adapt_probe({})
        with self.assertRaises(ValueError):
            adapt_probe(probe.dry_run())
        self.assertTrue(adapt_probe(probe.dry_run(), allow_synthetic_dry_run=True))

    def test_full_dispatch(self):
        from mk_sim.probes.adapters import adapt_probe, full
        wire = {"schema_version": full.HARDWARE_PROFILE_SCHEMA_VERSION}
        with patch.object(full, "validate_hardware_probe_profile", side_effect=ValueError) as validate:
            with self.assertRaises(ValueError):
                adapt_probe(wire)
            validate.assert_called_once_with(wire)
