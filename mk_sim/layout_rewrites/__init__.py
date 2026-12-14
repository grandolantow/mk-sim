"""Ascend A5 (dav-3510) MegaKernel IR layout & tap-out rewrite subsystem.

Pure standard-library incremental extension of `simulator/mk-sim` with zero edits
to frozen simulator files.
"""
from mk_sim.layout_rewrites.contracts import (
    A5_3510_DEFAULT_L1_BUDGET_BYTES,
    A5_3510_DEFAULT_UB_BUDGET_BYTES,
    A5_3510_LEGAL_HOPS,
    A5_3510_MEM_ALIGNMENT_BYTES,
    CarrierViewSpec,
    ContractViolationError,
    EdgeContract,
    ONCHIP_DIRECT_PATHS,
    QuantSpec,
    StorageBreakdown,
    TapOutSpec,
    canonical_json,
    canonical_sha256,
)
from mk_sim.layout_rewrites.propagation import (
    ConversionOp,
    EdgePropagationDecision,
    EdgeRequirement,
    NodeSpec,
    ProducerCapability,
    PropagationReport,
    RewriteGraph,
    propagate_constraints,
)
from mk_sim.layout_rewrites.rules import (
    DS_V41_RULE_MEGAMHC_MEGAGATE_SYMMETRIC_BUFFER,
    DS_V41_RULE_QKV_STRIDED_CARRIER_SCALE,
    OnChipDirectPromotionRule,
    RESERVED_C4_RULE_SLOTS,
    RewriteResult,
    RewriteRule,
    RewriteRuleRegistry,
    ScissorBandwidthModel,
    evaluate_rewrite,
)

__all__ = [
    "A5_3510_DEFAULT_L1_BUDGET_BYTES",
    "A5_3510_DEFAULT_UB_BUDGET_BYTES",
    "A5_3510_LEGAL_HOPS",
    "A5_3510_MEM_ALIGNMENT_BYTES",
    "CarrierViewSpec",
    "ContractViolationError",
    "ConversionOp",
    "DS_V41_RULE_MEGAMHC_MEGAGATE_SYMMETRIC_BUFFER",
    "DS_V41_RULE_QKV_STRIDED_CARRIER_SCALE",
    "EdgeContract",
    "EdgePropagationDecision",
    "EdgeRequirement",
    "NodeSpec",
    "ONCHIP_DIRECT_PATHS",
    "OnChipDirectPromotionRule",
    "ProducerCapability",
    "PropagationReport",
    "QuantSpec",
    "RESERVED_C4_RULE_SLOTS",
    "RewriteGraph",
    "RewriteResult",
    "RewriteRule",
    "RewriteRuleRegistry",
    "ScissorBandwidthModel",
    "StorageBreakdown",
    "TapOutSpec",
    "canonical_json",
    "canonical_sha256",
    "evaluate_rewrite",
    "propagate_constraints",
]
