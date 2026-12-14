"""Track 1 v7.1 paired npu-118 certificate extension subpackage."""
from .certificate import FROZEN_V7_SHA256, OUT, REPORT, build_certificate_v71
from .paired_118 import (
    ALL_STEPS,
    ARM_DIRS,
    CAPTURE_118,
    PROFILED_STEPS,
    TRIAL1_STEPS,
    build_p9b_paired_instance,
    device_witnesses_118,
    parse_timing_records,
    validate_window_routing,
    verify_base_arm_identity,
    verify_four_arm_routing_parity,
)
from .report import render_v71

__all__ = [
    "ALL_STEPS",
    "ARM_DIRS",
    "CAPTURE_118",
    "FROZEN_V7_SHA256",
    "OUT",
    "PROFILED_STEPS",
    "REPORT",
    "TRIAL1_STEPS",
    "build_certificate_v71",
    "build_p9b_paired_instance",
    "device_witnesses_118",
    "parse_timing_records",
    "render_v71",
    "validate_window_routing",
    "verify_base_arm_identity",
    "verify_four_arm_routing_parity",
]
