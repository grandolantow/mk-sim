from math import isfinite
from .schema import HardwareProfileV5
from mk_sim.replay.counter_v24 import CounterReplay, analytical_iso_us, replay_counters


def launch_breakdown(hw: HardwareProfileV5, counter_ms: float, graphs: int = 1) -> dict[str, float]:
    if not isfinite(counter_ms) or counter_ms < 0 or graphs < 0:
        raise ValueError("negative service")
    floor = graphs * hw.t_graph_floor_ms
    return dict(counter_ms=counter_ms, graph_floor_ms=floor, non_body_ms=counter_ms + floor)
