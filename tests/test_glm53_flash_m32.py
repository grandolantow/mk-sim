import unittest

from mk_sim.models.glm53_flash_m32 import (
    CalibrationResultV5, Glm53M32Simulator, HardwareProfileV5, V5PhysicsSimulator,
)


class Physics(unittest.TestCase):
    def test_priority(self):
        self.assertIs(V5PhysicsSimulator, Glm53M32Simulator)
        for tier in ("tier0", "explicit", "tier1", "tier1_synthetic", "tier2_va"):
            for anchor, expected, source in [
                ({}, .249694937, "analytical_v24"),
                ({"v24_iso_us": 70}, .07, "serial_iso"),
                ({"v24_iso_us": 70, "counter_ms": 0}, 0, "physical"),
            ]:
                sim = Glm53M32Simulator(CalibrationResultV5(tier, HardwareProfileV5(), anchor=anchor))
                pred = sim.predict_regime(8)
                self.assertAlmostEqual(pred.counter_ms, expected, places=9)
                self.assertEqual(pred.diagnostics["counter_source"], source)
                self.assertAlmostEqual(pred.main_graph_ms, pred.body_ms + pred.non_body_ms)
