"""Ascend 950DT (A5) Theory v8.3 — strict Rung 0/1 lower bounds & Grade M envelopes."""

from importlib import import_module

_EXPORTS = {
    "build": ("certificate", "build"),
    "formal_v81": ("certificate", "formal_v81"),
    "formal_v82": ("certificate", "formal_v82"),
    "formal_v83": ("certificate", "formal_v83"),
    "write": ("certificate", "write"),
    "write_v81": ("certificate", "write_v81"),
    "write_v82": ("certificate", "write_v82"),
    "write_v83": ("certificate", "write_v83"),
    "GRADES": ("contracts", "GRADES"),
    "CacheTransitionPoint": ("contracts", "CacheTransitionPoint"),
    "CouplingPoint": ("contracts", "CouplingPoint"),
    "CrossRankBarrierContract": ("contracts", "CrossRankBarrierContract"),
    "DelayResponse": ("contracts", "DelayResponse"),
    "K17Proof": ("contracts", "K17Proof"),
    "K17SiteWitness": ("contracts", "K17SiteWitness"),
    "ProofContract": ("contracts", "ProofContract"),
    "ShmemPoint": ("contracts", "ShmemPoint"),
    "UBExecutionMode": ("contracts", "UBExecutionMode"),
    "UBRuntimeEvidence": ("contracts", "UBRuntimeEvidence"),
    "build_contracts": ("contracts", "contracts"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    return getattr(import_module(f".{mod_name}", __name__), attr_name)
