"""Target-independent GLM-5.3 M32 DP8 prediction. No label or fixture imports."""
from __future__ import annotations

from math import isfinite
from statistics import median
from typing import Sequence

from .schema import (LABELS, REGIMES, CalibrationResultV5, HardwareProfileV5,
                      LeverPredictionV5, OpBreakdownV5, SimContextSnapshot,
                      SimPredictionV5, WorkloadSpecV5)
from .arm_a_comm_skew import receive_arrival, routed_layers
from .calib_adapters import calibrate_from_tier, calibrate_tier0_analytical
from .counter_launch_floor import CounterReplay, analytical_iso_us, launch_breakdown
from .layer_barrier_dag import layer_barrier_ms, replay_layers, replay_trace
from .roofline_cold_weight import (K8_BYTES, K8_PANELS, W13_BYTES, c8_work, classify_op,
                                   cold_weight_ms, kda_steady_us, kda_wave_work, moe_service_ms,
                                   s0_startup_us, s0_waves_us, strip_work)


def _spec(workload, arm, concurrency):
    if isinstance(workload, WorkloadSpecV5):
        if concurrency is not None or (arm and arm != workload.arm):
            raise ValueError("conflicting workload and regime")
        return workload
    if workload is not None and concurrency is not None:
        raise ValueError("ambiguous request count")
    n = workload if workload is not None else concurrency
    if isinstance(n, str):
        n = {label.lower(): k for k, label in LABELS.items()}.get(n.lower(), n)
    return WorkloadSpecV5(32 if n is None else n, arm or "B")


def _analytical(hw, attention):
    """Only known model geometry; unsupported bodies are not synthesized from Clean."""
    static_dense = 23_410_397_184 - K8_BYTES
    issue = hw.t_issue_us / 1000
    return {
        "K8": max(cold_weight_ms(K8_BYTES, hw), 137 * issue),
        "OtherProjections": max(cold_weight_ms(static_dense, hw), (449 - 137) * issue),
        "mHC": max(cold_weight_ms(156 * 24 * 24576 * 4, hw), 156 * issue),
        **{name: work[2] for name, work in attention.items()},
        "Send": 75 * (issue + (960 + 3264 * 32) / 350e6),
        "Receive": 75 * issue,
    }


def _branch_services(calibration: CalibrationResultV5) -> dict[str, float]:
    service = dict(calibration.anchor.get("union", {}))
    if "K13_shared" not in service:
        # GLM-5.3: one W8 gate/up/down shared expert. Its transfer is already
        # in the common projection budget, only use the duration for the join.
        service["K13_shared"] = cold_weight_ms(75 * 3 * 6144 * 4096 * 33 // 32, calibration.profile)
    va = calibration.anchor.get("va")
    if va:
        # VA observes the aggregate only. Split the reference equally; push()
        # then projects each branch's variable payload by its own row count.
        service["Combine_A"] = service["Combine_B"] = va["combine_ms"] / 2
    return service


class Glm53M32Simulator:
    def __init__(self, calibration: CalibrationResultV5 | HardwareProfileV5 | None = None):
        if isinstance(calibration, HardwareProfileV5):
            calibration = CalibrationResultV5("explicit", calibration)
        self.calibration = calibration or calibrate_tier0_analytical()
        self.profile = self.calibration.profile

    @classmethod
    def calibrate_from_tier(cls, tier: str, data=None) -> V5PhysicsSimulator:
        return cls(calibrate_from_tier(tier, data))

    @classmethod
    def from_bs4_trace(cls, ref, *, receive_service_us: float, main_graph_ms: float | None = None):
        metrics = replay_trace(ref, receive_service_us=receive_service_us)
        if main_graph_ms is not None:
            metrics["main_graph_ms"] = main_graph_ms
        return cls.calibrate_from_tier("tier2_mk", metrics)

    def predict_regime(self, workload: WorkloadSpecV5 | int | str | None = None,
                       arm: str | None = None, *, concurrency: int | None = None) -> SimPredictionV5:
        spec = _spec(workload, arm, concurrency)
        hw = self.profile
        anchor = self.calibration.anchor
        reference = anchor.get("cp", {})
        service = _branch_services(self.calibration)
        va = anchor.get("va")
        branch, local, stats = replay_layers(spec, hw, service)
        attention = c8_work(spec.actual_m, hw)
        if reference:
            cp = {f: t for f, t in reference.items() if f not in local and f != "W2"}
            cp["K8"] = max(cp.get("K8", 0.), cold_weight_ms(K8_BYTES, hw))
        else:
            cp = _analytical(hw, attention)
            if va:
                # Same-layer KV reuse bounds the compulsory read. The vector
                # boundary is static and the top-k stays constant per request.
                fraction = max(spec.rank_bs) / va["rows"]
                cp["Indexer_C8_LI"] = max(cp["Indexer_C8_LI"], va["index_ms"] *
                                          spec.actual_m / va["rows"] * 8961 / va["context"])
                cp["SFA"] = max(cp["SFA"], va["sfa_ms"] * fraction)
                extra_rows = 16 * max(0., spec.actual_m - va["rows"])
                cp["Receive"] = 75 * (va["dispatch_us"] / 1000 + extra_rows * 6144 * 33 / 32 / 350e6)
                cp["VectorBoundary"] = va["vector_ms"]
                del cp["mHC"]  # included in VectorBoundary
        if spec.send_early_exit and "Send" in cp:
            cp["Send"] *= (960 + 3264 * spec.actual_m) / (960 + 3264 * 32)
        # Use the same cold service in both the forward and inverse M32 model.
        steady = kda_steady_us(hw)
        if va:
            steady = max(steady, va["state_ms"] * 1000 / (59 * va["rows"]))
        if "KDA_S0" in reference:
            steady = max(steady, (reference["KDA_S0"] * 1000 / 59 - s0_startup_us(hw)) / 4)
        active = max(spec.rank_bs)
        waves = s0_waves_us(active, steady, hw, stripped=spec.stripped_idle)
        cp["KDA_S0"] = 59 * sum(waves) / 1000
        traffic, flops = kda_wave_work()
        stats["logical_bytes"] = {name: w[0] for name, w in attention.items()}
        stats["logical_bytes"]["KDA_S0"] = 59 * active * traffic
        stats["flops"] = {name: w[1] for name, w in attention.items()}
        stats["flops"]["KDA_S0"] = 59 * active * flops
        stats.update(s0_startup_us=s0_startup_us(hw), s0_active_waves=active, s0_idle_waves=4 - active)
        cp.update(branch)
        for f in local:
            cp.setdefault(f, 0.)
        ops = {}
        # Cold bytes count unique read payload only. Temporary GM traffic and
        # repeated gathers remain separate in logical_bytes.
        cold = {"K8": K8_BYTES, "W13": W13_BYTES * stats["scanned_experts"],
                "KDA_S0": 59 * active * 64 * 128 * 128 * 4,
                "Indexer_C8_LI": 19 * active * (8961 // 4) * 132,
                "SFA": 19 * active * (2048 + 8) * 528}
        for f, t in cp.items():
            u = local.get(f, service.get(f, t))
            if f in ("Send", "KDA_S0"):
                u = t
            ops[f] = OpBreakdownV5(f, classify_op(f), max(t, u), t, cold.get(f, 0.),
                                    stats["max_strip_waves"] if f == "W13" else 0)
        body = sum(x.cp_ms for x in ops.values())
        iso_us = anchor.get("v24_iso_us")
        source = "physical" if "counter_ms" in anchor else "serial_iso" if iso_us is not None else "unknown"
        if source == "unknown" and self.calibration.tier in {"tier0", "explicit", "tier1", "tier1_synthetic", "tier2_va"}:
            iso_us = analytical_iso_us()
            source = "analytical_v24"
        counter = anchor.get("counter_ms", (iso_us or 0.) / 1000)
        boundary = launch_breakdown(hw, counter)
        outside = spec.outside_ms
        if spec.rank_outside_ms:
            # Common graph prefix cancels in relative waits. Charge the wait
            # inside the graph once, without changing the bare device body.
            release, waits = receive_arrival(spec.rank_outside_ms, (0.,) * 8)
            outside = median(spec.rank_outside_ms)
            boundary["non_body_ms"] += median(waits)
            stats.update(first_receive_wait_ms=waits, arrival_skew_ms=median(waits),
                         first_receive_release_ms=release)
        graph = body + boundary["non_body_ms"]
        stats.update(first_receive_op_id=73, s0_wave_us=waves, bare_dag_ms=body,
                     v24_iso_us=iso_us, counter_source=source,
                     routing_source="supplied" if spec.expert_rows else
                     "balanced" if spec.arm == "B" else "synthetic_top16",
                     coverage="BS4 service projection" if reference else
                     "VA transfer" if va else "architectural roofline and static joins" if iso_us else "partial geometry",
                     notes=self.calibration.notes)
        return SimPredictionV5(spec, graph, body, outside_ms=outside,
                               step_itl_ms=None if outside is None else graph + outside,
                               ops=ops, diagnostics=stats, tier=self.calibration.tier, **boundary)

    def predict_all_regimes(self, arm: str | None = None) -> list[SimPredictionV5]:
        return [self.predict_regime(n, route) for route in (("B", "A") if arm is None else (arm,))
                for n in REGIMES]

    def predict_lever(self, lever: str, workload: WorkloadSpecV5 | int | str | None = None,
                      arm: str | None = None, *, concurrency: int | None = None,
                      panel_delta_us: Sequence[float] | None = None,
                      plan_pair: tuple[CounterReplay, CounterReplay] | None = None) -> LeverPredictionV5:
        """Candidate minus reference. Graph effects never absorb an outside delta."""
        op = lever.lower()
        if op == "s0_early_exit" and workload is None and concurrency is None:
            concurrency = 8
        spec = _spec(workload, arm, concurrency)
        if op in ("k8_v2", "k8_hybrid_tn384_v2"):
            if panel_delta_us is None:
                raise ValueError("provide explicit panel_delta_us for the requested K8 shape")
            if len(panel_delta_us) != 3 or not all(map(isfinite, panel_delta_us)):
                raise ValueError("three K8 panel deltas required")
            delta = sum(n * d for (n, _, _), d in zip(K8_PANELS, panel_delta_us)) / 1000
            reason = "Card-0 cold panel transfer, exposed serial panels"
        elif op in ("w13", "w13_rotation", "w13_v4b"):
            before, after = [], []
            for slot, layer in enumerate(routed_layers(spec, self.profile)):
                original, rotated = [], []
                for rows in layer:
                    work = strip_work(rows)
                    per_wave = moe_service_ms(rows, self.profile, w13=True) / max(work.waves, 1)
                    original.extend(x * per_wave for x in work.lane_items)
                    shift = 0 if op == "w13_v4b" else slot
                    rotated.extend(x * per_wave for x in strip_work(rows, rotation=shift).lane_items)
                before.append(original)
                after.append(rotated)
            delta = layer_barrier_ms(after) - layer_barrier_ms(before)
            reason = "Owner permutation preserves each layer maximum. Five-input ABI disables rotation."
        elif op in ("kda_s0", "s0", "s0_early_exit"):
            prediction = self.predict_regime(spec)
            base = (self.predict_regime(32, spec.arm).ops["KDA_S0"].cp_ms
                    if op == "s0_early_exit" else 59 * 4 * self.profile.t_issue_us / 1000)
            delta = prediction.ops["KDA_S0"].cp_ms - base
            reason = "S0 active plus idle waves relative to " + ("full M32" if op == "s0_early_exit" else "empty dispatch")
        elif op in ("w2", "w2_b", "w2_b / combine_a", "w2_handoff"):
            if workload is None and concurrency is None:
                spec = WorkloadSpecV5(8, spec.arm)
            def w2_cp(pred):
                return sum(row.cp_ms for f, row in pred.ops.items() if f.startswith("W2"))
            delta = w2_cp(self.predict_regime(spec)) - w2_cp(self.predict_regime(32, spec.arm))
            reason = "W2 critical-path attribution change only, not a graph intervention"
        elif op in ("k13_shared", "k13_shared_minus25"):
            services = _branch_services(self.calibration)
            before = replay_layers(spec, self.profile, services)[0]
            changed = dict(services, K13_shared=services["K13_shared"] * .75)
            after = replay_layers(spec, self.profile, changed)[0]
            delta = sum(after.values()) - sum(before.values())
            reason = "25% shared service reduction with branch re-selection"
        elif op == "bonus_s1_sa_before_comba":
            if not plan_pair or len(plan_pair) != 2 or not all(isinstance(p, CounterReplay) for p in plan_pair):
                raise ValueError("a queue change requires baseline and candidate physical replays")
            delta = plan_pair[1].with_iso_ms - plan_pair[0].with_iso_ms
            reason = "paired FIFO and counter replay"
        else:
            raise ValueError(f"unknown lever {lever}")
        return LeverPredictionV5(lever, delta, reason, spec)

    def build_context_snapshot(self, prediction: SimPredictionV5, family: str = "",
                               task: str = "predict") -> SimContextSnapshot:
        spec = prediction.workload
        features = dict(prediction.diagnostics, condition_number=self.calibration.condition_number,
                        natural=spec.arm == "A", has_cross_rank_barrier=True,
                        calibration_points=self.calibration.calibration_points)
        if family in prediction.ops:
            row = prediction.ops[family]
            if row.union_ms:
                features["overlap_pct"] = row.hidden_ms / row.union_ms
        return SimContextSnapshot(spec.arm, spec.concurrency, spec.actual_m,
                                  prediction.tier, features, family, task)


V5PhysicsSimulator = Glm53M32Simulator


def predict_regime(*args, calibration=None, **kwargs):
    return V5PhysicsSimulator(calibration).predict_regime(*args, **kwargs)


def predict_lever(*args, calibration=None, **kwargs):
    return V5PhysicsSimulator(calibration).predict_lever(*args, **kwargs)
