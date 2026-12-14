"""Nested feasible sets. Assumptions must be inherited on restriction."""
from enum import Enum
from fractions import Fraction
from dataclasses import dataclass

TIERS = ("A_global","A_semantic","A_partition","A_ABI","A_plan","A_binary")
GRADES = dict(W="official specification", I="INI transcription", D="device configuration",
              S="source or static graph", A="explicit scenario", M="measurement",
              E="empirical assumption", U="unknown")


class UBExecutionMode(Enum):
    PHYSICAL_256K = 256
    DT32_248K = 248
    DT32_216K_DCACHE32 = 216
    PHYSICAL = PHYSICAL_256K
    USER = DT32_248K
    DCACHE32 = DT32_216K_DCACHE32

    @property
    def grade(self):
        return {256:"I",248:"D",216:"A/E"}[self.value]

    def headroom(self, used=204288):
        return self.value*1024-used


def contracts(p):
    result = {}
    inherited = []
    for tier in TIERS:
        if tier in p["tiers"]:
            inherited.extend(p["tiers"][tier]["contract"]["constraints"])
        elif tier=="A_plan":
            inherited.append("fixed native queues "+p["identity"]["plan_sha256"])
        else:
            inherited.append("fixed executable and effective cache semantics require binary witness")
        result[tier] = list(dict.fromkeys(inherited))
    return result


@dataclass(frozen=True)
class ProofContract:
    rung: int
    grade: str
    scope: str
    source_sha256: str
    assumptions: tuple
    proof_obligations: tuple

    def __post_init__(self):
        if (not isinstance(self.scope,str) or not isinstance(self.assumptions,tuple)
                or not isinstance(self.proof_obligations,tuple)
                or not all(isinstance(x,str) for x in (*self.assumptions,*self.proof_obligations))):
            raise ValueError("proof statements must be text")
        if self.grade not in ("W","I","D","S","A"):
            raise ValueError("empirical input in proof")
        if len(self.source_sha256)!=64 or len(bytes.fromhex(self.source_sha256))!=32:
            raise ValueError("source digest")


@dataclass(frozen=True)
class K17SiteWitness:
    object_sha256: str
    symbol: str
    pc: int
    config_register: str
    reaching_defs: tuple[int, ...]
    policy_bits: int
    wait_dominates: bool
    all_paths_verified: bool
    cfg: int | None = None
    condition: str = ""
    carry_case_policy_bits: int | None = None


@dataclass(frozen=True)
class ShmemPoint:
    implementation: str
    mode: int
    peers: int
    aiv: int
    bytes_per_peer: int
    rtt_us: Fraction
    mad_us: Fraction
    phases_us: tuple[Fraction, ...]
    samples_us: tuple[Fraction, ...]


@dataclass(frozen=True)
class DelayResponse:
    mode: int
    injection_us: tuple
    comm_us: tuple
    joined_us: tuple
    from0_us: tuple
    non0_us: tuple
    branch_us: tuple
    arrival_us: tuple
    counts: tuple


@dataclass(frozen=True)
class CrossRankBarrierContract:
    src: int
    dst: int
    generation: int
    phase: str
    lane: int

    def __post_init__(self):
        if min(self.src,self.dst,self.generation,self.lane)<0 or self.phase not in ("ready","ack"):
            raise ValueError("invalid publication")


@dataclass(frozen=True)
class K17Proof:
    binary_order_verified: bool = False
    binary_identity_bound: bool = False
    effective_bypass_proven: bool = False
    no_other_carry_proven: bool = False

    object_sha256: str = ""
    rhs_pcs: tuple = ()
    sites: tuple[K17SiteWitness, ...] = ()
    complete_rhs_coverage: bool = False
    tx_completion_fenced: bool = False
    caller_notification_fenced: bool = False
    wait_join_pc: int | None = None
    rank_coverage: tuple = ()
    tx_object_sha256: tuple = ()
    tx_fence_pcs: tuple = ()
    caller_sha256: str = ""
    static_elf_offset: int | None = None
    caller_paths: tuple = ()

    @property
    def disable_proven(self):
        flags = (self.binary_order_verified,self.binary_identity_bound,self.effective_bypass_proven,
                 self.no_other_carry_proven,self.complete_rhs_coverage,self.tx_completion_fenced,
                 self.caller_notification_fenced)
        if not all(x is True for x in flags):
            return False
        if len(self.object_sha256)!=64 or any(x not in "0123456789abcdef" for x in self.object_sha256):
            return False
        # PCs must come from the bound object's inventory, never a different rebuild.
        if (len(set(self.rhs_pcs))<2 or len(self.sites)!=len(set(self.rhs_pcs))
                or {s.pc for s in self.sites}!=set(self.rhs_pcs)):
            return False
        return all(s.object_sha256==self.object_sha256 and s.symbol and s.config_register
                   and s.reaching_defs and s.wait_dominates is True and s.all_paths_verified is True
                   and not s.condition and s.cfg is not None and 0<=s.cfg<2**64 and ((s.cfg>>60)&7)==s.policy_bits==4
                   for s in self.sites)


@dataclass(frozen=True)
class UBRuntimeEvidence:
    lower_bound_B: int
    upper_bound_B: int | None
    tested_KiB: tuple[int, ...]
    variants: tuple[str, ...]
    passed: int
    mismatched_B: int
    grade: str = "M"
    rung: int = 2


@dataclass(frozen=True)
class CacheTransitionPoint:
    bytes: int
    previous: str
    current: str
    median_us: Fraction
    samples_us: tuple[Fraction, ...]


@dataclass(frozen=True)
class CouplingPoint:
    host: str
    mode: int
    peers: int
    aiv: int
    bytes_per_peer: int
    background_aic: int
    background_aiv: int
    load: str
    passes: int
    logical_hbm_TBs: Fraction
    overlap: Fraction
    baseline_us: Fraction
    loaded_us: Fraction
    block_ratios: tuple[Fraction, ...]
    slowdown: Fraction
