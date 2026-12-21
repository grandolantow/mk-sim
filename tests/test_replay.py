import json
from pathlib import Path
import unittest

from mk_sim.replay.counter_v24 import analytical_iso_us, channel_us, replay_counters
from mk_sim.replay.static_graph import StaticGraphReplay


class Replay(unittest.TestCase):
    def setUp(self):
        self.graph = json.loads(Path(__file__).with_name("fixtures").joinpath("fifo.json").read_text())
        self.raw = b"X 0 0_0 0 0 0 1000\nX 0 1_0 0 0 1000 2000"

    def static(self):
        return StaticGraphReplay(self.graph, [], self.raw, first_recv_op_id=73)

    def test_iso(self):
        cost = channel_us(16, 3, 1, 3)
        self.assertEqual((cost.pub_us, cost.wave_us), (0, 0))
        self.assertAlmostEqual(cost.wake_us, .09380776424817367)
        self.assertAlmostEqual(analytical_iso_us(), 249.694937, places=6)

    def test_cp(self):
        cp = self.static()
        self.assertEqual(cp.n_lanes, 96)
        result = replay_counters(self.graph, [1, 2])
        self.assertAlmostEqual(cp.base_replay_ms, result.bare_ms)
        self.assertEqual(result.with_iso_ms, .003)

    def test_cycle(self):
        self.graph["nodes"][1]["successors"] = [0]
        with self.assertRaises(ValueError):
            self.static()

    def test_truncated(self):
        self.raw = self.raw.splitlines()[0]
        with self.assertRaises(ValueError):
            self.static()

    def test_all_lanes_and_dependency(self):
        self.graph["queue_offsets"] = list(range(97))
        self.graph["queue_tiles"] = [0] * 32 + [1] * 64
        self.graph["nodes"][0].update(successors=[1], notify_after=[1])
        self.graph["nodes"][1]["wait_after"] = [1]
        self.raw = "\n".join(f"X 0 {int(i >= 32)}_0 0 {i} 0 1000" for i in range(96)).encode()
        cp = self.static()
        result = replay_counters(self.graph, [1, 1])
        self.assertAlmostEqual(sum(cp.base_cp_share_by_fam.values()), result.bare_ms)
        self.assertGreater(result.with_iso_ms, result.bare_ms)
        self.graph["nodes"][1]["notify_after"] = [2]
        self.graph["nodes"][0]["wait_after"] = [2]
        with self.assertRaisesRegex(ValueError, "cyclic"):
            replay_counters(self.graph, [1, 1])

    def test_sync_sentinel_has_no_fifo_event(self):
        node = dict(op_id=65535, tile_id=1, successors=[1], wait_after=[], notify_after=[])
        self.graph["nodes"].append(node)
        replay = replay_counters(self.graph, [1, 2, 0])
        self.assertAlmostEqual(self.static().base_replay_ms, replay.bare_ms)
        node["op_id"] = 3
        with self.assertRaises(ValueError):
            self.static()
        with self.assertRaises(ValueError):
            replay_counters(self.graph, [1, 2, 0])
