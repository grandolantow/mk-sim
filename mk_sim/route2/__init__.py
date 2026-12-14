"""Route 2 v2.3 — physics-calibrated in-graph simulation, native C++17 L1 engine, and P9-B T9A."""

from importlib import import_module

_EXPORTS = {
    "post_cap_queue_search": ("joint_search", "post_cap_queue_search"),
    "JointSearchV2": ("joint_search_v2", "JointSearchV2"),
    "JointSearchV2Config": ("joint_search_v2", "JointSearchV2Config"),
    "run_joint_search_v2": ("joint_search_v2", "run_joint_search_v2"),
    "PairwiseRidgeSurrogate": ("joint_search_v2", "PairwiseRidgeSurrogate"),
    "OuterCandidate": ("joint_search_v2", "OuterCandidate"),
    "InnerScheduleConfig": ("joint_search_v2", "InnerScheduleConfig"),
    "JointCandidate": ("joint_search_v2", "JointCandidate"),
    "ReoptROIRecord": ("joint_search_v2", "ReoptROIRecord"),
    "FastAnalyticScreener": ("joint_search_v2", "FastAnalyticScreener"),
    "build_layout_rewrite_candidates": ("joint_search_v2", "build_layout_rewrite_candidates"),
    "CounterLayoutBucket": ("counters", "CounterLayoutBucket"),
    "PACKED_4B_V23": ("counters", "PACKED_4B_V23"),
    "COMPACT_64B_V23_DIAG": ("counters", "COMPACT_64B_V23_DIAG"),
    "COMPACT_64B_V23_G0_ANCHOR": ("counters", "COMPACT_64B_V23_G0_ANCHOR"),
    "CounterPhysicsV23": ("counters", "CounterPhysicsV23"),
    "GuardedPolicy": ("counters", "GuardedPolicy"),
    "LoweredCounterDeltas": ("counters", "LoweredCounterDeltas"),
    "bucket_for": ("counters", "bucket_for"),
    "wake_us": ("counters", "wake_us"),
    "channel_terms_us": ("counters", "channel_terms_us"),
    "lower_graph_deltas": ("counters", "lower_graph_deltas"),
    "apply_to_schedule_and_costs": ("counters", "apply_to_schedule_and_costs"),
    "BusPhysicsV2": ("bus_physics", "BusPhysicsV2"),
    "BusPhysicsV3": ("bus_physics_v3", "BusPhysicsV3"),
    "BusPhysicsV3Config": ("bus_physics_v3", "BusPhysicsV3Config"),
    "BDupReconciliation": ("bus_physics_v3", "BDupReconciliation"),
    "N1PipelineCalibration": ("bus_physics_v3", "N1PipelineCalibration"),
    "OnChipChainBreakdown": ("bus_physics_v3", "OnChipChainBreakdown"),
    "ScissorComparison": ("bus_physics_v3", "ScissorComparison"),
    "DEFAULT_V3_SPEC_DEFAULTS": ("bus_physics_v3", "DEFAULT_V3_SPEC_DEFAULTS"),
    "ASCEND950PR_V3_SPEC_DEFAULTS": ("bus_physics_v3", "ASCEND950PR_V3_SPEC_DEFAULTS"),
    "load_n1_calibration": ("bus_physics_v3", "load_n1_calibration"),
    "validate_n1_calibration": ("bus_physics_v3", "validate_n1_calibration"),
    "DirtyL2": ("bus_physics", "DirtyL2"),
    "is_disable_eligible": ("bus_physics", "is_disable_eligible"),
    "transition": ("bus_physics", "transition"),
    "transition_table": ("bus_physics", "transition_table"),
    "transition_time_us": ("bus_physics", "transition_time_us"),
    "warm_bypass_penalty": ("bus_physics", "warm_bypass_penalty"),
    "CalibrationV21": ("comm", "CalibrationV21"),
    "CalibrationV22": ("comm", "CalibrationV22"),
    "CommTask": ("comm", "CommTask"),
    "coupling_knots": ("comm", "coupling_knots"),
    "frontier_v22": ("comm", "frontier_v22"),
    "hbm_slowdown": ("comm", "hbm_slowdown"),
    "CounterCap": ("counters", "CounterCap"),
    "CounterGroup": ("counters", "CounterGroup"),
    "CounterPhysicsV2": ("counters", "CounterPhysicsV2"),
    "CounterPhysicsV22": ("counters", "CounterPhysicsV22"),
    "Policy": ("counters", "Policy"),
    "pass13_audit": ("counters", "pass13_audit"),
    "Packed": ("native_l1_bridge", "Packed"),
    "PreparedNative": ("native_l1_bridge", "PreparedNative"),
    "TrafficScenario": ("native_l1_bridge", "TrafficScenario"),
    "pack": ("native_l1_bridge", "pack"),
    "prepare_windows_linux": ("native_l1_bridge", "prepare_windows_linux"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    return getattr(import_module(f".{mod_name}", __name__), attr_name)
