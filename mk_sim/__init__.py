"""mk_sim: Operator-anchored MegaKernel upper-bound & tile-DAG simulator."""

from mk_sim.schema import (
    CalibrationSpec,
    FamilyAblation,
    FusionSwitches,
    HardwareSpec,
    OpRecord,
    SegmentBound,
    UpperBoundReport,
)
from mk_sim.bounds import compute_upper_bounds

__all__ = [
    "CalibrationSpec",
    "FamilyAblation",
    "FusionSwitches",
    "HardwareSpec",
    "OpRecord",
    "SegmentBound",
    "UpperBoundReport",
    "compute_upper_bounds",
]
