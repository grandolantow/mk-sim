"""Pluggable layout/tap-out RewriteRule protocol, registry, and Grade M scissor-gain estimator.

Connects `mk_sim.hardware_probe_profile.HardwareProbeProfile` (Grade M real silicon
measurements: L0C->UB 13.10 TB/s, UB->L1 13.51 TB/s, L2 5.28 TB/s, L0C->GM 2.59 TB/s, ...)
directly to graph-level layout rewrite evaluation.

Pre-wires clean registry hooks for DS V4.1 rewrite rules:
  1. `ds_v41_qkv_strided_carrier_scale` (QKV x Strided Carrier x Scale)
  2. `ds_v41_megamhc_megagate_symmetric_buffer` (MegaMHC x MegaGate x Symmetric Buffer)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

from mk_sim.hardware_probe_profile import (
    HardwareProbeProfile,
    to_route2_bus_params,
    to_track1_onchip_bounds,
)
from mk_sim.layout_rewrites.contracts import (
    A5_3510_DEFAULT_L1_BUDGET_BYTES,
    A5_3510_DEFAULT_UB_BUDGET_BYTES,
    A5_3510_LEGAL_HOPS,
    EdgeContract,
    TapOutSpec,
)
from mk_sim.layout_rewrites.propagation import (
    PropagationReport,
    RewriteGraph,
    propagate_constraints,
)


DS_V41_RULE_QKV_STRIDED_CARRIER_SCALE = "ds_v41_qkv_strided_carrier_scale"
DS_V41_RULE_MEGAMHC_MEGAGATE_SYMMETRIC_BUFFER = "ds_v41_megamhc_megagate_symmetric_buffer"
RESERVED_C4_RULE_SLOTS: Tuple[str, ...] = (
    DS_V41_RULE_QKV_STRIDED_CARRIER_SCALE,
    DS_V41_RULE_MEGAMHC_MEGAGATE_SYMMETRIC_BUFFER,
)

_ONCHIP_ENDPOINT_TO_PATH: Dict[Tuple[str, str], str] = {
    ("L0C", "UB"): "l0c_to_ub",
    ("UB", "L1"): "ub_to_l1",
    ("L1", "UB"): "l1_to_ub",
    ("L1", "L0A"): "l1_to_l0a",
    ("L1", "L0B"): "l1_to_l0b",
    ("UB", "UB"): "ub_resident",
}


@dataclass(frozen=True)
class ScissorBandwidthModel:
    """On-chip vs L2/GM bandwidth scissor-gap model (TB/s) backed by Grade M probe profiles."""

    l0c_to_ub_tbps: float
    ub_to_l1_tbps: float
    l1_to_ub_tbps: float
    l1_to_l0a_tbps: float
    l1_to_l0b_tbps: float
    l0c_to_gm_tbps: float
    ub_to_gm_tbps: float
    l2_tbps: float
    dram_read_tbps: float
    dram_write_tbps: float
    spill_tier: str = "l2"  # "l2" (conservative L2-hit bound) or "dram"
    evidence_grade: str = "D"
    profile_digest: Optional[str] = None
    source: str = "a5_116_reference_default"

    def __post_init__(self) -> None:
        if self.spill_tier not in ("l2", "dram"):
            raise ValueError(f"spill_tier must be 'l2' or 'dram', got {self.spill_tier!r}")
        for name in (
            "l0c_to_ub_tbps",
            "ub_to_l1_tbps",
            "l1_to_ub_tbps",
            "l1_to_l0a_tbps",
            "l1_to_l0b_tbps",
            "l0c_to_gm_tbps",
            "ub_to_gm_tbps",
            "l2_tbps",
            "dram_read_tbps",
            "dram_write_tbps",
        ):
            val = getattr(self, name)
            if val <= 0.0:
                raise ValueError(f"{name} must be > 0, got {val!r}")

    @classmethod
    def a5_116_reference_defaults(cls, *, spill_tier: str = "l2") -> "ScissorBandwidthModel":
        """Reference defaults matching Ascend950DT_9581 (116) probe magnitudes (Grade D fallback)."""
        return cls(
            l0c_to_ub_tbps=13.10,
            ub_to_l1_tbps=13.51,
            l1_to_ub_tbps=6.76,
            l1_to_l0a_tbps=12.92,
            l1_to_l0b_tbps=12.94,
            l0c_to_gm_tbps=2.59,
            ub_to_gm_tbps=5.21,
            l2_tbps=5.28,
            dram_read_tbps=4.04,
            dram_write_tbps=3.77,
            spill_tier=spill_tier,
            evidence_grade="D",
            profile_digest=None,
            source="a5_116_reference_default",
        )

    @classmethod
    def from_hardware_probe_profile(
        cls,
        profile: HardwareProbeProfile,
        *,
        spill_tier: str = "l2",
        allow_partial_fallback: bool = True,
    ) -> "ScissorBandwidthModel":
        """Build a Grade M ScissorBandwidthModel directly from a validated HardwareProbeProfile."""
        t1 = to_track1_onchip_bounds(profile)
        r2 = to_route2_bus_params(profile)
        pipes = t1["onchip_pipes"]
        defaults = cls.a5_116_reference_defaults(spill_tier=spill_tier)

        def _pick(route: str, fallback: float) -> Tuple[float, bool]:
            info = pipes.get(route, {})
            if info.get("status") == "measured" and info.get("bw_tbps") is not None:
                return float(info["bw_tbps"]), True
            if not allow_partial_fallback:
                raise ValueError(f"HardwareProbeProfile missing measured on-chip route {route!r}")
            return fallback, False

        l0c_ub, m1 = _pick("L0C->UB", defaults.l0c_to_ub_tbps)
        ub_l1, m2 = _pick("UB->L1", defaults.ub_to_l1_tbps)
        l1_ub, m3 = _pick("L1->UB", defaults.l1_to_ub_tbps)
        l1_l0a, m4 = _pick("L1->L0A", defaults.l1_to_l0a_tbps)
        l1_l0b, m5 = _pick("L1->L0B", defaults.l1_to_l0b_tbps)
        l0c_gm, m6 = _pick("L0C->GM", defaults.l0c_to_gm_tbps)
        ub_gm, m7 = _pick("UB->GM", defaults.ub_to_gm_tbps)

        all_measured = all((m1, m2, m3, m4, m5, m6, m7))
        grade = "M" if all_measured else "S"

        return cls(
            l0c_to_ub_tbps=l0c_ub,
            ub_to_l1_tbps=ub_l1,
            l1_to_ub_tbps=l1_ub,
            l1_to_l0a_tbps=l1_l0a,
            l1_to_l0b_tbps=l1_l0b,
            l0c_to_gm_tbps=l0c_gm,
            ub_to_gm_tbps=ub_gm,
            l2_tbps=float(r2["l2_single_path_tbps"]),
            dram_read_tbps=float(r2["read_peak_tbps"]),
            dram_write_tbps=float(r2["write_peak_tbps"]),
            spill_tier=spill_tier,
            evidence_grade=grade,
            profile_digest=profile.digest,
            source=f"{profile.schema_version}:{profile.hardware['device']}:{profile.digest[:12]}",
        )

    def hop_bandwidth_tbps(self, src_mem: str, dst_mem: str) -> float:
        """Return effective bandwidth (TB/s) for a single legal physical memory hop."""
        hop = (src_mem.upper(), dst_mem.upper())
        if hop == ("L0C", "UB"):
            return self.l0c_to_ub_tbps
        if hop == ("UB", "L1"):
            return self.ub_to_l1_tbps
        if hop == ("L1", "UB"):
            return self.l1_to_ub_tbps
        if hop == ("L1", "L0A"):
            return self.l1_to_l0a_tbps
        if hop == ("L1", "L0B"):
            return self.l1_to_l0b_tbps
        if hop == ("L0C", "GM"):
            return self.l0c_to_gm_tbps if self.spill_tier == "l2" else min(self.l0c_to_gm_tbps, self.dram_write_tbps)
        if hop == ("UB", "GM"):
            return self.ub_to_gm_tbps if self.spill_tier == "l2" else self.dram_write_tbps
        if hop in (("GM", "UB"), ("GM", "L1")):
            return self.l2_tbps if self.spill_tier == "l2" else self.dram_read_tbps
        if hop in (("UB", "UB"), ("GM", "GM")):
            return float("inf")
        return self.l2_tbps if self.spill_tier == "l2" else self.dram_read_tbps

    def edge_gm_bytes(self, edge: EdgeContract) -> int:
        """Count total GM/L2 traffic bytes (write + read) induced by `edge`."""
        total = edge.storage_breakdown().total_bytes
        gm_bytes = 0
        for src, dst in edge.tap_out.hops():
            if src == "GM" and dst == "GM":
                continue
            if src == "GM" or dst == "GM":
                gm_bytes += total
        return gm_bytes

    def edge_transfer_time_us(self, edge: EdgeContract) -> float:
        """Estimate serialized theoretical transfer duration (microseconds) for `edge`."""
        total = edge.storage_breakdown().total_bytes
        time_us = 0.0
        for src, dst in edge.tap_out.hops():
            bw_tbps = self.hop_bandwidth_tbps(src, dst)
            if bw_tbps != float("inf"):
                # bytes / (TB/s * 1e12 B/s) * 1e6 us/s == bytes / (bw_tbps * 1e6)
                time_us += total / (bw_tbps * 1e6)
        return time_us

    def graph_gm_bytes(self, graph: RewriteGraph) -> int:
        return sum(self.edge_gm_bytes(e) for e in graph.edges.values())

    def graph_transfer_time_us(self, graph: RewriteGraph) -> float:
        return sum(self.edge_transfer_time_us(e) for e in graph.edges.values())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "evidence_grade": self.evidence_grade,
            "profile_digest": self.profile_digest,
            "source": self.source,
            "spill_tier": self.spill_tier,
            "l0c_to_ub_tbps": self.l0c_to_ub_tbps,
            "ub_to_l1_tbps": self.ub_to_l1_tbps,
            "l1_to_ub_tbps": self.l1_to_ub_tbps,
            "l1_to_l0a_tbps": self.l1_to_l0a_tbps,
            "l1_to_l0b_tbps": self.l1_to_l0b_tbps,
            "l0c_to_gm_tbps": self.l0c_to_gm_tbps,
            "ub_to_gm_tbps": self.ub_to_gm_tbps,
            "l2_tbps": self.l2_tbps,
            "dram_read_tbps": self.dram_read_tbps,
            "dram_write_tbps": self.dram_write_tbps,
        }


@dataclass(frozen=True)
class RewriteResult:
    """Verified outcome of applying a RewriteRule to a RewriteGraph."""

    rule_name: str
    before_graph: RewriteGraph
    after_graph: RewriteGraph
    eliminated_gm_bytes: int
    estimated_scissor_gain_us: float
    ub_peak_bytes: int
    l1_peak_bytes: int
    legality_ok: bool
    violations: Tuple[str, ...]
    before_propagation: PropagationReport
    after_propagation: PropagationReport
    bandwidth_model: ScissorBandwidthModel
    applied: bool
    notes: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_name": self.rule_name,
            "applied": self.applied,
            "before_graph_digest": self.before_graph.canonical_digest(),
            "after_graph_digest": self.after_graph.canonical_digest(),
            "eliminated_gm_bytes": self.eliminated_gm_bytes,
            "estimated_scissor_gain_us": round(self.estimated_scissor_gain_us, 6),
            "ub_peak_bytes": self.ub_peak_bytes,
            "l1_peak_bytes": self.l1_peak_bytes,
            "legality_ok": self.legality_ok,
            "violations": list(self.violations),
            "bandwidth_model": self.bandwidth_model.to_dict(),
            "notes": list(self.notes),
        }


@runtime_checkable
class RewriteRule(Protocol):
    """Pluggable protocol for MegaKernel IR layout & tap-out rewrite rules."""

    @property
    def name(self) -> str:
        ...

    @property
    def description(self) -> str:
        ...

    def matches(self, graph: RewriteGraph) -> bool:
        ...

    def transform(
        self,
        graph: RewriteGraph,
        *,
        ub_budget_bytes: int = A5_3510_DEFAULT_UB_BUDGET_BYTES,
        l1_budget_bytes: int = A5_3510_DEFAULT_L1_BUDGET_BYTES,
    ) -> RewriteGraph:
        ...


def evaluate_rewrite(
    rule: RewriteRule,
    graph: RewriteGraph,
    *,
    bandwidth_model: Optional[ScissorBandwidthModel] = None,
    probe_profile: Optional[HardwareProbeProfile] = None,
    spill_tier: str = "l2",
    ub_budget_bytes: int = A5_3510_DEFAULT_UB_BUDGET_BYTES,
    l1_budget_bytes: int = A5_3510_DEFAULT_L1_BUDGET_BYTES,
) -> RewriteResult:
    """Apply `rule` to `graph`, verify legality via backward propagation, and estimate scissor gain."""
    if bandwidth_model is not None:
        bw = bandwidth_model
    elif probe_profile is not None:
        bw = ScissorBandwidthModel.from_hardware_probe_profile(probe_profile, spill_tier=spill_tier)
    else:
        bw = ScissorBandwidthModel.a5_116_reference_defaults(spill_tier=spill_tier)

    before_prop = propagate_constraints(
        graph,
        ub_budget_bytes=ub_budget_bytes,
        l1_budget_bytes=l1_budget_bytes,
    )

    notes: List[str] = []
    if not rule.matches(graph):
        after_graph = graph
        after_prop = before_prop
        applied = False
        notes.append("rule did not match input graph; graph unchanged")
    else:
        after_graph = rule.transform(
            graph,
            ub_budget_bytes=ub_budget_bytes,
            l1_budget_bytes=l1_budget_bytes,
        )
        after_prop = propagate_constraints(
            after_graph,
            ub_budget_bytes=ub_budget_bytes,
            l1_budget_bytes=l1_budget_bytes,
        )
        applied = after_graph.canonical_digest() != graph.canonical_digest()

    violations: List[str] = list(after_prop.violations)
    for eid in sorted(after_graph.edges):
        edge = after_graph.edges[eid]
        for v in edge.validate(ub_budget_bytes=ub_budget_bytes, l1_budget_bytes=l1_budget_bytes):
            if v not in violations:
                violations.append(v)

    before_gm = bw.graph_gm_bytes(graph)
    after_gm = bw.graph_gm_bytes(after_graph)
    before_us = bw.graph_transfer_time_us(graph)
    after_us = bw.graph_transfer_time_us(after_graph)

    return RewriteResult(
        rule_name=rule.name,
        before_graph=graph,
        after_graph=after_graph,
        eliminated_gm_bytes=before_gm - after_gm,
        estimated_scissor_gain_us=before_us - after_us,
        ub_peak_bytes=after_prop.ub_peak_bytes,
        l1_peak_bytes=after_prop.l1_peak_bytes,
        legality_ok=(len(violations) == 0 and after_prop.legality_ok),
        violations=tuple(violations),
        before_propagation=before_prop,
        after_propagation=after_prop,
        bandwidth_model=bw,
        applied=applied,
        notes=tuple(notes),
    )


class RewriteRuleRegistry:
    """Extensible registry for layout/tap-out rewrite rules (ready for C4 DS V4.1 rules)."""

    def __init__(self, rules: Optional[Iterable[RewriteRule]] = None) -> None:
        self._rules: Dict[str, RewriteRule] = {}
        if rules is not None:
            for rule in rules:
                self.register(rule)

    def register(self, rule: RewriteRule, *, overwrite: bool = False) -> None:
        if not isinstance(rule, RewriteRule):
            raise TypeError(f"object {rule!r} does not satisfy RewriteRule protocol")
        if not overwrite and rule.name in self._rules:
            raise ValueError(f"rewrite rule {rule.name!r} is already registered")
        self._rules[rule.name] = rule

    def unregister(self, name: str) -> None:
        if name not in self._rules:
            raise KeyError(f"rewrite rule {name!r} is not registered")
        del self._rules[name]

    def has(self, name: str) -> bool:
        return name in self._rules

    def get(self, name: str) -> RewriteRule:
        if name not in self._rules:
            raise KeyError(f"rewrite rule {name!r} is not registered")
        return self._rules[name]

    def list_rules(self) -> Tuple[str, ...]:
        return tuple(self._rules.keys())

    def apply(
        self,
        name: str,
        graph: RewriteGraph,
        *,
        bandwidth_model: Optional[ScissorBandwidthModel] = None,
        probe_profile: Optional[HardwareProbeProfile] = None,
        spill_tier: str = "l2",
        ub_budget_bytes: int = A5_3510_DEFAULT_UB_BUDGET_BYTES,
        l1_budget_bytes: int = A5_3510_DEFAULT_L1_BUDGET_BYTES,
    ) -> RewriteResult:
        rule = self.get(name)
        return evaluate_rewrite(
            rule,
            graph,
            bandwidth_model=bandwidth_model,
            probe_profile=probe_profile,
            spill_tier=spill_tier,
            ub_budget_bytes=ub_budget_bytes,
            l1_budget_bytes=l1_budget_bytes,
        )

    def apply_pipeline(
        self,
        rule_names: Sequence[str],
        graph: RewriteGraph,
        *,
        bandwidth_model: Optional[ScissorBandwidthModel] = None,
        probe_profile: Optional[HardwareProbeProfile] = None,
        spill_tier: str = "l2",
        ub_budget_bytes: int = A5_3510_DEFAULT_UB_BUDGET_BYTES,
        l1_budget_bytes: int = A5_3510_DEFAULT_L1_BUDGET_BYTES,
        stop_on_illegal: bool = True,
    ) -> List[RewriteResult]:
        """Sequentially apply a list of registered rules, feeding each legal graph to the next."""
        results: List[RewriteResult] = []
        current = graph
        for name in rule_names:
            res = self.apply(
                name,
                current,
                bandwidth_model=bandwidth_model,
                probe_profile=probe_profile,
                spill_tier=spill_tier,
                ub_budget_bytes=ub_budget_bytes,
                l1_budget_bytes=l1_budget_bytes,
            )
            results.append(res)
            if not res.legality_ok:
                if stop_on_illegal:
                    break
            else:
                current = res.after_graph
        return results


class OnChipDirectPromotionRule:
    """Built-in rule promoting eligible `gm_l2` edges to direct Ascend A5 on-chip paths.

    Promotes `L0C->GM->UB` -> `l0c_to_ub`, `UB->GM->L1` -> `ub_to_l1`, `L1->GM->UB` -> `l1_to_ub`
    only when producer capabilities, A5 3510 alignment, and UB/L1 budgets remain strictly legal.
    """

    def __init__(self, *, name: str = "onchip_direct_promotion") -> None:
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return "Promote eligible GM/L2 intermediate edges to direct Ascend A5 on-chip handoffs within UB/L1 budgets."

    def _candidate_path(self, graph: RewriteGraph, edge: EdgeContract) -> Optional[str]:
        if edge.tap_out.path != "gm_l2":
            return None
        endpoints = edge.tap_out.resolved_endpoints()
        cand = _ONCHIP_ENDPOINT_TO_PATH.get(endpoints)
        if cand is None or endpoints not in A5_3510_LEGAL_HOPS:
            return None
        prod_cap = graph.nodes[edge.producer].output_caps.get(edge.edge_id)
        if prod_cap is not None and not prod_cap.can_use_tap_path(cand):
            return None
        return cand

    def matches(self, graph: RewriteGraph) -> bool:
        return any(self._candidate_path(graph, e) is not None for e in graph.edges.values())

    def transform(
        self,
        graph: RewriteGraph,
        *,
        ub_budget_bytes: int = A5_3510_DEFAULT_UB_BUDGET_BYTES,
        l1_budget_bytes: int = A5_3510_DEFAULT_L1_BUDGET_BYTES,
    ) -> RewriteGraph:
        current = graph
        for eid in sorted(graph.edges):
            edge = current.edges[eid]
            cand_path = self._candidate_path(current, edge)
            if cand_path is None:
                continue
            promoted_tap = TapOutSpec.onchip(
                cand_path,
                allow_gm_spill=False,
                double_buffer_factor=edge.tap_out.double_buffer_factor,
                peak_ub_bytes=edge.tap_out.peak_ub_bytes,
                peak_l1_bytes=edge.tap_out.peak_l1_bytes,
            )
            trial_edge = edge.with_tap_out(promoted_tap)
            if not trial_edge.is_valid(ub_budget_bytes=ub_budget_bytes, l1_budget_bytes=l1_budget_bytes):
                continue
            trial_edges = dict(current.edges)
            trial_edges[eid] = trial_edge
            trial_graph = current.with_edges(trial_edges)
            report = propagate_constraints(
                trial_graph,
                ub_budget_bytes=ub_budget_bytes,
                l1_budget_bytes=l1_budget_bytes,
            )
            if report.legality_ok:
                current = trial_graph
        return current
