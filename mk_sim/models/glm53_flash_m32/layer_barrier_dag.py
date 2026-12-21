"""Layer joins and optional full 96-lane FIFO/AFTER replay."""
from __future__ import annotations

import tarfile
from collections import defaultdict
from math import isfinite
from statistics import mean
from typing import Mapping, Sequence

from .schema import HardwareProfileV5, WorkloadSpecV5
from .arm_a_comm_skew import routed_layers
from .counter_launch_floor import replay_counters
from .roofline_cold_weight import moe_service_ms, strip_work


def layer_barrier_ms(lanes_by_layer: Sequence[Sequence[float]]) -> float:
    return sum(max(row, default=0.) for row in lanes_by_layer)


def replay_trace(ref, *, receive_service_us: float | None = None, tile_service_us=None):
    """Read a v4 TraceRef in place. No extraction, caching or calibration side effects."""
    from mk_sim.replay.trace_loader import parse_trace
    summary, graph, ids = parse_trace(ref, include_sync_obj=True)
    if (summary.lane_count != 96 or summary.lane_mismatches or summary.id_mismatches
            or summary.role_mismatches or summary.non_positive_durations):
        raise ValueError("trace role/queue validation failed")
    with tarfile.open(ref.main_tar, "r:*") as archive:
        raw = archive.extractfile(ref.raw_member).read()
    result = replay_static(graph, ids, raw, summary.clock_mhz,
                           receive_service_us=receive_service_us, tile_service_us=tile_service_us)
    result.update(case=ref.key.case, arm=ref.arm)
    return result


def replay_static(graph, ids, raw: bytes, clock_mhz: float = 1000., *,
                  receive_service_us: float | None = None, tile_service_us=None) -> dict:
    """Each optional substitution supplies actual service by node, never a family multiplier."""
    from mk_sim.replay.static_graph import StaticGraphReplay
    from mk_sim.replay.trace_loader import _union_duration_ns
    if not isfinite(clock_mhz) or clock_mhz <= 0:
        raise ValueError("invalid device clock")
    if receive_service_us is not None and (not isfinite(receive_service_us) or receive_service_us < 0):
        raise ValueError("invalid Receive service")
    replay = StaticGraphReplay(graph, ids, raw, clock_mhz)
    if replay.n_lanes != 96:
        raise ValueError("expected M32 96-lane graph")
    ticks = list(replay.node_base_dur)
    if tile_service_us and any(not 0 <= i < len(ticks) for i in tile_service_us):
        raise ValueError("unknown tile")
    for i, op in enumerate(replay.node_op_id):
        if receive_service_us is not None and op == replay.first_recv_op_id:
            ticks[i] = min(ticks[i], receive_service_us * clock_mhz)
        if tile_service_us is not None and i in tile_service_us:
            ticks[i] = tile_service_us[i] * clock_mhz
    bare, cp = replay._replay_with_cp(ticks, {})
    iso = replay_counters(graph, [t / clock_mhz for t in ticks])
    intervals = defaultdict(list)
    for line in raw.splitlines():
        if not line.startswith(b"X "):
            continue
        parts = line.split()
        op, tile = map(int, parts[2].split(b"_"))
        if tile not in (7777, 8888, 9999):
            start, duration = int(parts[5]), int(parts[6])
            intervals[ids[op].family].append((start, start + duration))
    union = {k: _union_duration_ns(v) * replay.tick_to_ms for k, v in intervals.items()}
    return dict(bare=bare, cp=cp, observed_union=union, first_receive_op_id=replay.first_recv_op_id,
                physical_bare_ms=iso.bare_ms, counter_ms=iso.exposed_ms,
                v24_iso_us=iso.iso_total_us, physical_ms=iso.with_iso_ms)


def fork_join(w2_b: float, combine_a: float, shared: float, w2_a: float,
              combine_b: float) -> dict[str, float]:
    """Relative ready times. Shared path starts in parallel with W2_A."""
    winner = "W2_B" if w2_b >= combine_a else "Combine_A"
    duration = max(w2_b, combine_a)
    if shared > w2_a + duration + combine_b:
        return {"K13_shared": shared}
    return {"W2_A": w2_a, winner: duration, "Combine_B": combine_b}


def replay_layers(spec: WorkloadSpecV5, hw: HardwareProfileV5,
                  service: Mapping[str, float]) -> tuple[dict, dict, dict]:
    """Project a balanced M32 service window onto integer work at each owner.

    Split W2 covers four then three experts. Attribute the waiting part of
    Combine_B exactly once: latest exit minus mean exit. The other families
    get mean local service, so the sum recovers the synchronized wall.
    """
    cp, union = defaultdict(float), defaultdict(float)
    tails, ratios, active, waves, winners = [], [], [], [], []
    barrier = 0.
    active_chunks = 0
    full = (74, 73, 73, 73, 73, 73, 73)
    groups = {"W13": full, "W2_A": full[:4], "W2_B": full[4:], "W2_raw": full}
    counts = {"W13": 75, "W2_A": 73, "W2_B": 73, "W2_raw": 2}
    base = {f: moe_service_ms(r, hw, w13=f == "W13") for f, r in groups.items()}

    def grouped(f, rows):
        # Project only the portion above the compulsory weight floor as
        # row work. Do not scale the entire operator by M.
        duration = moe_service_ms(rows, hw, w13=f == "W13")
        ref = service.get(f, 0.) / counts[f]
        extra = max(0., ref - base[f])
        return duration + extra * sum(rows) / sum(groups[f])

    def push(f, rows, capacity):
        # Fixed issue, variable row payload. Fallback is BF16 at 350 GB/s.
        issue = hw.t_issue_us / 1000
        ref = service.get(f, 0.) / 73
        payload = max(0., ref - issue) / capacity if ref else 6144 * 2 / 350e6
        return issue + rows * payload

    for slot, layer in enumerate(routed_layers(spec, hw)):
        totals = list(map(sum, layer))
        ratios.append(max(totals) / mean(totals))
        arrivals, exits = [], []
        split = 0 < slot < 74
        for rows in layer:
            work = strip_work(rows)
            active_chunks += work.chunks
            active.append(work.experts)
            waves.append(work.waves)
            w13 = grouped("W13", rows)
            local = {"W13": w13}
            if split:
                a, b = grouped("W2_A", rows[:4]), grouped("W2_B", rows[4:])
                ca = push("Combine_A", sum(rows[:4]), sum(full[:4]))
                cb = push("Combine_B", sum(rows[4:]), sum(full[4:]))
                shared = service.get("K13_shared", 0.) / 75
                local.update(W2_A=a, W2_B=b, Combine_A=ca, Combine_B=cb, K13_shared=shared)
                path = fork_join(b, ca, shared, a, cb)
                winners.append(int("W2_B" in path))
                arrivals.append(w13 + a + max(b, ca))
                exits.append(w13 + sum(path.values()))
                cp["W13"] += w13 / 8
                for f, t in path.items():
                    cp[f] += t / 8
            else:
                local["W2_raw"] = grouped("W2_raw", rows)
                for f, t in local.items():
                    cp[f] += t / 8
            for f, t in local.items():
                union[f] += t / 8
        if split:
            # One barrier at the end of the exchange. Entry and exit spreads
            # describe the same interval, so do not charge both.
            tails.append(max(arrivals) - mean(arrivals))
            tail = max(exits) - mean(exits)
            barrier += tail
            cp["Combine_B"] += tail
            union["Combine_B"] += tail
    stats = dict(combine_entry_skew_ms=sum(tails),
                 combine_barrier_ms=barrier,
                 max_rank_over_mean=mean(ratios),
                 active_experts_ratio=mean(active) / 7, max_strip_waves=max(waves),
                 m_tiles_per_expert_ratio=active_chunks / max(1, sum(active)),
                 scanned_experts=active_chunks / 8,
                 w2_b_wins=sum(winners), split_pairs=len(winners))
    return dict(cp), dict(union), stats
