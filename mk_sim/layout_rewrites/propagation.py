"""Consumer-backward constraint propagation over MegaKernel RewriteGraphs.

Walks the DAG in reverse topological order (sink consumers -> upstream producers):
  1. Collects consumer-side QuantSpec, CarrierViewSpec (layout/alignment/slice),
     and TapOutSpec requirements (including backward propagation through layout-
     or alignment-preserving intermediate nodes).
  2. Evaluates each edge against producer capabilities, Ascend A5 (dav-3510)
     path/alignment legality, and per-edge + per-node UB (216 KiB) / L1 (512 KiB)
     residency budgets.
  3. Classifies each edge deterministically:
       - DIRECT_ONCHIP: legal zero-copy on-chip handoff (l0c_to_ub / ub_to_l1 / l1_to_ub / ...)
       - STRIDED_CARRIER: legal zero-copy horizontal-merge strided carrier view
       - GM_L2_OK: legal explicit GM/L2 handoff
       - MISMATCH: explicit contract/legality/budget conflict with minimal required
         conversion operators (`quantize`, `repack`, `materialize_gm`). Never silent.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from mk_sim.layout_rewrites.contracts import (
    A5_3510_DEFAULT_L1_BUDGET_BYTES,
    A5_3510_DEFAULT_UB_BUDGET_BYTES,
    A5_3510_LEGAL_HOPS,
    A5_3510_MEM_ALIGNMENT_BYTES,
    CarrierViewSpec,
    EdgeContract,
    ONCHIP_DIRECT_PATHS,
    QuantSpec,
    TapOutSpec,
    canonical_sha256,
)


VALID_ENGINES = frozenset({"AIC", "AIV", "MIX", "GM"})
VALID_PROP_STATUSES = frozenset({"DIRECT_ONCHIP", "STRIDED_CARRIER", "GM_L2_OK", "MISMATCH"})
VALID_CONVERSION_OPS = frozenset({"repack", "quantize", "materialize_gm"})


@dataclass(frozen=True)
class EdgeRequirement:
    """Consumer-side requirement on an incoming edge."""

    quant: Optional[QuantSpec] = None
    carrier: Optional[CarrierViewSpec] = None
    required_layout: Optional[str] = None
    min_alignment_bytes: Optional[int] = None
    preferred_tap_path: Optional[str] = None
    consumer_mem: Optional[str] = None
    allow_gm_spill: Optional[bool] = None
    double_buffer_factor: Optional[int] = None
    extra_ub_bytes: int = 0
    extra_l1_bytes: int = 0
    allow_strided_carrier: bool = True

    def __post_init__(self) -> None:
        if self.consumer_mem is not None:
            object.__setattr__(self, "consumer_mem", self.consumer_mem.strip().upper())
        if self.preferred_tap_path is not None:
            object.__setattr__(self, "preferred_tap_path", self.preferred_tap_path.strip().lower())
        if self.extra_ub_bytes < 0 or self.extra_l1_bytes < 0:
            raise ValueError("extra_ub_bytes and extra_l1_bytes must be >= 0")


@dataclass(frozen=True)
class ProducerCapability:
    """Producer-side native emission & zero-copy adaptation capability on an outgoing edge."""

    native_quant: Optional[QuantSpec] = None
    supported_quants: Tuple[QuantSpec, ...] = ()
    native_layout: Optional[str] = None
    supported_layouts: Tuple[str, ...] = ()
    supported_alignments: Tuple[int, ...] = (32, 64, 512)
    producer_mem: Optional[str] = None
    supported_tap_paths: Tuple[str, ...] = ()
    supports_strided_write: bool = False

    def __post_init__(self) -> None:
        if self.producer_mem is not None:
            object.__setattr__(self, "producer_mem", self.producer_mem.strip().upper())
        if self.supported_tap_paths:
            object.__setattr__(
                self,
                "supported_tap_paths",
                tuple(p.strip().lower() for p in self.supported_tap_paths),
            )

    def can_emit_quant(self, quant: QuantSpec) -> bool:
        if self.native_quant is None and not self.supported_quants:
            return True
        if self.native_quant == quant:
            return True
        return quant in self.supported_quants

    def can_emit_carrier(self, carrier: CarrierViewSpec) -> bool:
        if carrier.layout == "strided_view" and not self.supports_strided_write:
            if "strided_view" not in self.supported_layouts and self.native_layout != "strided_view":
                return False
        if self.native_layout is not None or self.supported_layouts:
            allowed = set(self.supported_layouts)
            if self.native_layout is not None:
                allowed.add(self.native_layout)
            if carrier.layout not in allowed:
                return False
        if self.supported_alignments and carrier.alignment_bytes not in self.supported_alignments:
            return False
        return True

    def can_use_tap_path(self, path: str) -> bool:
        if not self.supported_tap_paths:
            return True
        return path.strip().lower() in self.supported_tap_paths


@dataclass(frozen=True)
class NodeSpec:
    """DAG operator node participating in layout/tap-out constraint propagation."""

    node_id: str
    op_type: str
    engine: str = "AIV"
    input_reqs: Mapping[str, EdgeRequirement] = field(default_factory=dict)
    output_caps: Mapping[str, ProducerCapability] = field(default_factory=dict)
    workspace_ub_bytes: int = 0
    workspace_l1_bytes: int = 0
    propagate_alignment_backward: bool = False
    propagate_layout_backward: bool = False
    propagate_quant_backward: bool = False
    notes: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.node_id, str) or not self.node_id.strip():
            raise ValueError("NodeSpec.node_id must be a non-empty string")
        if not isinstance(self.op_type, str) or not self.op_type.strip():
            raise ValueError("NodeSpec.op_type must be a non-empty string")
        eng = self.engine.strip().upper()
        if eng not in VALID_ENGINES:
            raise ValueError(f"NodeSpec.engine must be one of {sorted(VALID_ENGINES)}, got {self.engine!r}")
        object.__setattr__(self, "engine", eng)
        object.__setattr__(self, "input_reqs", dict(self.input_reqs))
        object.__setattr__(self, "output_caps", dict(self.output_caps))
        if self.workspace_ub_bytes < 0 or self.workspace_l1_bytes < 0:
            raise ValueError("workspace_ub_bytes and workspace_l1_bytes must be >= 0")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "op_type": self.op_type,
            "engine": self.engine,
            "workspace_ub_bytes": self.workspace_ub_bytes,
            "workspace_l1_bytes": self.workspace_l1_bytes,
            "propagate_alignment_backward": self.propagate_alignment_backward,
            "propagate_layout_backward": self.propagate_layout_backward,
            "propagate_quant_backward": self.propagate_quant_backward,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class RewriteGraph:
    """Directed acyclic graph of NodeSpecs connected by typed EdgeContracts."""

    graph_id: str
    nodes: Dict[str, NodeSpec]
    edges: Dict[str, EdgeContract]

    def __init__(
        self,
        graph_id: str,
        nodes: Mapping[str, NodeSpec] | Sequence[NodeSpec],
        edges: Mapping[str, EdgeContract] | Sequence[EdgeContract],
    ) -> None:
        if not isinstance(graph_id, str) or not graph_id.strip():
            raise ValueError("RewriteGraph.graph_id must be a non-empty string")
        if isinstance(nodes, Mapping):
            node_map = dict(nodes)
        else:
            node_map = {n.node_id: n for n in nodes}
            if len(node_map) != len(nodes):
                raise ValueError("duplicate node_id in RewriteGraph.nodes")
        if isinstance(edges, Mapping):
            edge_map = dict(edges)
        else:
            edge_map = {e.edge_id: e for e in edges}
            if len(edge_map) != len(edges):
                raise ValueError("duplicate edge_id in RewriteGraph.edges")

        for eid, edge in edge_map.items():
            if edge.edge_id != eid:
                raise ValueError(f"edge map key {eid!r} != edge.edge_id {edge.edge_id!r}")
            if edge.producer not in node_map:
                raise ValueError(f"edge {eid!r} references missing producer node {edge.producer!r}")
            if edge.consumer not in node_map:
                raise ValueError(f"edge {eid!r} references missing consumer node {edge.consumer!r}")
            if edge.producer == edge.consumer:
                raise ValueError(f"edge {eid!r} forms self-loop on node {edge.producer!r}")

        object.__setattr__(self, "graph_id", graph_id)
        object.__setattr__(self, "nodes", node_map)
        object.__setattr__(self, "edges", edge_map)
        # Enforce DAG acyclicity immediately
        self.topological_order()

    def incoming_edges(self, node_id: str) -> Tuple[EdgeContract, ...]:
        return tuple(e for e in self.edges.values() if e.consumer == node_id)

    def outgoing_edges(self, node_id: str) -> Tuple[EdgeContract, ...]:
        return tuple(e for e in self.edges.values() if e.producer == node_id)

    def topological_order(self) -> Tuple[str, ...]:
        """Deterministic Kahn topological order; raises ValueError if graph has a cycle."""
        in_degree: Dict[str, int] = {nid: 0 for nid in self.nodes}
        adj: Dict[str, List[str]] = {nid: [] for nid in self.nodes}
        for edge in self.edges.values():
            adj[edge.producer].append(edge.consumer)
            in_degree[edge.consumer] += 1

        ready = deque(sorted(nid for nid, deg in in_degree.items() if deg == 0))
        order: List[str] = []
        while ready:
            nid = ready.popleft()
            order.append(nid)
            for nxt in sorted(adj[nid]):
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    ready.append(nxt)
            if len(ready) > 1:
                ready = deque(sorted(ready))

        if len(order) != len(self.nodes):
            raise ValueError(f"RewriteGraph {self.graph_id!r} contains a cycle")
        return tuple(order)

    def reverse_topological_order(self) -> Tuple[str, ...]:
        return tuple(reversed(self.topological_order()))

    def with_edges(
        self,
        new_edges: Mapping[str, EdgeContract] | Sequence[EdgeContract],
        *,
        graph_id: Optional[str] = None,
    ) -> "RewriteGraph":
        return RewriteGraph(
            graph_id=graph_id if graph_id is not None else self.graph_id,
            nodes=self.nodes,
            edges=new_edges,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "graph_id": self.graph_id,
            "nodes": {nid: self.nodes[nid].to_dict() for nid in sorted(self.nodes)},
            "edges": {eid: self.edges[eid].to_dict() for eid in sorted(self.edges)},
        }

    def canonical_digest(self) -> str:
        return canonical_sha256(self.to_dict())


@dataclass(frozen=True)
class ConversionOp:
    """Minimal explicit conversion operator required to repair a MISMATCH edge."""

    op_kind: str  # "repack" | "quantize" | "materialize_gm"
    edge_id: str
    reason: str
    from_spec: str
    to_spec: str
    estimated_bytes: int

    def __post_init__(self) -> None:
        if self.op_kind not in VALID_CONVERSION_OPS:
            raise ValueError(f"invalid ConversionOp.op_kind {self.op_kind!r}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "op_kind": self.op_kind,
            "edge_id": self.edge_id,
            "reason": self.reason,
            "from_spec": self.from_spec,
            "to_spec": self.to_spec,
            "estimated_bytes": self.estimated_bytes,
        }


@dataclass(frozen=True)
class EdgePropagationDecision:
    """Detailed backward-propagation outcome for a single graph edge."""

    edge_id: str
    status: str  # "DIRECT_ONCHIP" | "STRIDED_CARRIER" | "GM_L2_OK" | "MISMATCH"
    demanded_contract: EdgeContract
    resolved_contract: EdgeContract
    is_onchip_direct: bool
    is_strided_carrier: bool
    fallback_to_gm_l2: bool
    edge_ub_bytes: int
    edge_l1_bytes: int
    reasons: Tuple[str, ...]
    required_ops: Tuple[ConversionOp, ...]

    def __post_init__(self) -> None:
        if self.status not in VALID_PROP_STATUSES:
            raise ValueError(f"invalid status {self.status!r}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "status": self.status,
            "is_onchip_direct": self.is_onchip_direct,
            "is_strided_carrier": self.is_strided_carrier,
            "fallback_to_gm_l2": self.fallback_to_gm_l2,
            "edge_ub_bytes": self.edge_ub_bytes,
            "edge_l1_bytes": self.edge_l1_bytes,
            "reasons": list(self.reasons),
            "required_ops": [op.to_dict() for op in self.required_ops],
            "demanded_tap_out": self.demanded_contract.tap_out.path,
            "resolved_tap_out": self.resolved_contract.tap_out.path,
        }


@dataclass(frozen=True)
class PropagationReport:
    """Aggregate result of consumer-backward constraint propagation over a RewriteGraph."""

    graph_id: str
    reverse_topo_order: Tuple[str, ...]
    ub_budget_bytes: int
    l1_budget_bytes: int
    decisions: Dict[str, EdgePropagationDecision]
    resolved_graph: RewriteGraph
    node_ub_peaks: Dict[str, int]
    node_l1_peaks: Dict[str, int]
    ub_peak_bytes: int
    l1_peak_bytes: int
    legality_ok: bool
    violations: Tuple[str, ...]

    @property
    def mismatch_edges(self) -> Tuple[str, ...]:
        return tuple(eid for eid, dec in self.decisions.items() if dec.status == "MISMATCH")

    @property
    def direct_onchip_edges(self) -> Tuple[str, ...]:
        return tuple(eid for eid, dec in self.decisions.items() if dec.is_onchip_direct)

    @property
    def strided_carrier_edges(self) -> Tuple[str, ...]:
        return tuple(eid for eid, dec in self.decisions.items() if dec.is_strided_carrier)

    def required_conversions(self) -> Tuple[ConversionOp, ...]:
        ops: List[ConversionOp] = []
        for eid in sorted(self.decisions):
            ops.extend(self.decisions[eid].required_ops)
        return tuple(ops)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "graph_id": self.graph_id,
            "reverse_topo_order": list(self.reverse_topo_order),
            "ub_budget_bytes": self.ub_budget_bytes,
            "l1_budget_bytes": self.l1_budget_bytes,
            "ub_peak_bytes": self.ub_peak_bytes,
            "l1_peak_bytes": self.l1_peak_bytes,
            "legality_ok": self.legality_ok,
            "mismatch_edges": list(self.mismatch_edges),
            "direct_onchip_edges": list(self.direct_onchip_edges),
            "strided_carrier_edges": list(self.strided_carrier_edges),
            "violations": list(self.violations),
            "node_ub_peaks": dict(self.node_ub_peaks),
            "node_l1_peaks": dict(self.node_l1_peaks),
            "decisions": {eid: self.decisions[eid].to_dict() for eid in sorted(self.decisions)},
        }


def _next_legal_alignment(min_bytes: int) -> int:
    for cand in (32, 64, 512):
        if cand >= min_bytes:
            return cand
    return 512


def _build_demanded_contract(
    edge: EdgeContract,
    req: Optional[EdgeRequirement],
    inherited_min_align: int,
    inherited_layout: Optional[str],
    inherited_quant: Optional[QuantSpec],
) -> EdgeContract:
    """Merge consumer EdgeRequirement + backward-propagated constraints onto `edge`."""
    quant = edge.quant
    if req is not None and req.quant is not None:
        quant = req.quant
    elif inherited_quant is not None:
        quant = inherited_quant

    carrier = edge.carrier
    if req is not None and req.carrier is not None:
        carrier = req.carrier
    else:
        target_layout = carrier.layout
        if req is not None and req.required_layout is not None:
            target_layout = req.required_layout
        elif inherited_layout is not None:
            target_layout = inherited_layout

        req_align = carrier.alignment_bytes
        if req is not None and req.min_alignment_bytes is not None:
            req_align = max(req_align, req.min_alignment_bytes)
        if inherited_min_align > req_align:
            req_align = inherited_min_align
        req_align = _next_legal_alignment(req_align)

        if target_layout != carrier.layout or req_align != carrier.alignment_bytes:
            carrier = replace(carrier, layout=target_layout, alignment_bytes=req_align)

    tap = edge.tap_out
    if req is not None:
        new_path = req.preferred_tap_path if req.preferred_tap_path is not None else tap.path
        new_c_mem = req.consumer_mem if req.consumer_mem is not None else tap.consumer_mem
        new_allow_gm = req.allow_gm_spill if req.allow_gm_spill is not None else tap.allow_gm_spill
        new_db = req.double_buffer_factor if req.double_buffer_factor is not None else tap.double_buffer_factor
        # If preferred_tap_path explicitly switches endpoints (e.g., gm_l2 -> l0c_to_ub), let TapOutSpec re-parse
        if new_path != tap.path:
            tap = TapOutSpec(
                path=new_path,
                allow_gm_spill=new_allow_gm,
                double_buffer_factor=new_db,
                peak_ub_bytes=tap.peak_ub_bytes,
                peak_l1_bytes=tap.peak_l1_bytes,
                producer_mem=tap.producer_mem if new_path == "gm_l2" else None,
                consumer_mem=new_c_mem if new_path == "gm_l2" else None,
            )
        else:
            tap = replace(
                tap,
                consumer_mem=new_c_mem,
                allow_gm_spill=new_allow_gm,
                double_buffer_factor=new_db,
            )

    return EdgeContract(
        edge_id=edge.edge_id,
        producer=edge.producer,
        consumer=edge.consumer,
        shape=edge.shape,
        quant=quant,
        carrier=carrier,
        tap_out=tap,
        evidence_grade=edge.evidence_grade,
    )


def _make_gm_fallback_tap(edge: EdgeContract, prod_cap: Optional[ProducerCapability]) -> Optional[TapOutSpec]:
    """Construct a legal Ascend A5 3510 `gm_l2` fallback TapOutSpec if endpoints support GM hops."""
    src_mem, dst_mem = edge.tap_out.resolved_endpoints()
    if prod_cap is not None and prod_cap.producer_mem is not None:
        src_mem = prod_cap.producer_mem
    candidate = TapOutSpec.gm_l2(
        producer_mem=src_mem,
        consumer_mem=dst_mem,
        double_buffer_factor=edge.tap_out.double_buffer_factor,
        peak_ub_bytes=0,
        peak_l1_bytes=0,
    )
    # Only offer fallback if both GM hops are legal on Ascend A5 3510 (e.g., L1->GM is forbidden)
    if all(hop in A5_3510_LEGAL_HOPS for hop in candidate.hops()):
        return candidate
    return None


def propagate_constraints(
    graph: RewriteGraph,
    *,
    ub_budget_bytes: int = A5_3510_DEFAULT_UB_BUDGET_BYTES,
    l1_budget_bytes: int = A5_3510_DEFAULT_L1_BUDGET_BYTES,
) -> PropagationReport:
    """Propagate consumer constraints backward across `graph` in reverse topological order.

    Enforces Ascend A5 3510 hardware path legality, alignment requirements, producer/consumer
    compatibility, and per-edge + per-node UB (default 216 KiB) / L1 (default 512 KiB) budgets.
    Any conflict or budget overflow is explicitly marked `MISMATCH` with minimal required
    conversion operators (`quantize`, `repack`, `materialize_gm`) and never silently swallowed.
    """
    if ub_budget_bytes <= 0 or l1_budget_bytes <= 0:
        raise ValueError("ub_budget_bytes and l1_budget_bytes must be positive ints")

    rev_order = graph.reverse_topological_order()
    # Backward-inherited constraints collected per node from its downstream outgoing edges
    inherited_align: Dict[str, int] = {nid: 32 for nid in graph.nodes}
    inherited_layout: Dict[str, Optional[str]] = {nid: None for nid in graph.nodes}
    inherited_quant: Dict[str, Optional[QuantSpec]] = {nid: None for nid in graph.nodes}

    decisions: Dict[str, EdgePropagationDecision] = {}
    resolved_edges: Dict[str, EdgeContract] = {}

    # Track live on-chip UB / L1 bytes accumulated per node
    node_ub_accum: Dict[str, int] = {nid: n.workspace_ub_bytes for nid, n in graph.nodes.items()}
    node_l1_accum: Dict[str, int] = {nid: n.workspace_l1_bytes for nid, n in graph.nodes.items()}

    for consumer_id in rev_order:
        consumer_node = graph.nodes[consumer_id]
        incoming = sorted(graph.incoming_edges(consumer_id), key=lambda e: e.edge_id)

        for edge in incoming:
            producer_node = graph.nodes[edge.producer]
            req = consumer_node.input_reqs.get(edge.edge_id)
            prod_cap = producer_node.output_caps.get(edge.edge_id)

            inh_align = inherited_align[consumer_id] if consumer_node.propagate_alignment_backward else 32
            inh_layout = inherited_layout[consumer_id] if consumer_node.propagate_layout_backward else None
            inh_quant = inherited_quant[consumer_id] if consumer_node.propagate_quant_backward else None

            demanded = _build_demanded_contract(edge, req, inh_align, inh_layout, inh_quant)
            storage = demanded.storage_breakdown()
            tensor_bytes = storage.total_bytes

            extra_ub = req.extra_ub_bytes if req is not None else 0
            extra_l1 = req.extra_l1_bytes if req is not None else 0
            edge_ub = demanded.tap_out.effective_ub_bytes(tensor_bytes) + (
                extra_ub if demanded.tap_out.is_onchip_direct() and demanded.tap_out.touches_ub() else 0
            )
            edge_l1 = demanded.tap_out.effective_l1_bytes(tensor_bytes) + (
                extra_l1 if demanded.tap_out.is_onchip_direct() and demanded.tap_out.touches_l1() else 0
            )

            reasons: List[str] = []
            required_ops: List[ConversionOp] = []
            resolved_contract = demanded
            fallback_to_gm_l2 = False

            # --- 1. Ascend A5 3510 physical hop & alignment & carrier checks ---
            hops = demanded.tap_out.hops()
            illegal_hops = [h for h in hops if h not in A5_3510_LEGAL_HOPS]
            if illegal_hops:
                hop_str = ", ".join(f"{a}->{b}" for a, b in illegal_hops)
                reasons.append(f"ILLEGAL_A5_3510_PATH:{hop_str}")
                required_ops.append(
                    ConversionOp(
                        op_kind="materialize_gm",
                        edge_id=edge.edge_id,
                        reason=f"illegal direct Ascend A5 3510 hop ({hop_str})",
                        from_spec=demanded.tap_out.path,
                        to_spec="legal_staged_path",
                        estimated_bytes=tensor_bytes,
                    )
                )

            if demanded.tap_out.is_gm_spill() and not demanded.tap_out.allow_gm_spill:
                reasons.append("GM_SPILL_FORBIDDEN")

            req_align = demanded.required_alignment_bytes()
            if demanded.carrier.alignment_bytes < req_align or (demanded.carrier.alignment_bytes % req_align) != 0:
                reasons.append(
                    f"ALIGNMENT_MISMATCH:carrier_{demanded.carrier.alignment_bytes}B_lt_required_{req_align}B"
                )
                required_ops.append(
                    ConversionOp(
                        op_kind="repack",
                        edge_id=edge.edge_id,
                        reason=f"hardware requires {req_align}B alignment, carrier has {demanded.carrier.alignment_bytes}B",
                        from_spec=f"align={demanded.carrier.alignment_bytes}B",
                        to_spec=f"align={req_align}B",
                        estimated_bytes=tensor_bytes,
                    )
                )

            carrier_errs = demanded.carrier.validate_for_shape(demanded.shape, demanded.quant)
            if carrier_errs:
                for ce in carrier_errs:
                    reasons.append(ce)
                if not any(op.op_kind == "repack" for op in required_ops):
                    required_ops.append(
                        ConversionOp(
                            op_kind="repack",
                            edge_id=edge.edge_id,
                            reason="; ".join(carrier_errs),
                            from_spec=demanded.carrier.layout,
                            to_spec="aligned_carrier_view",
                            estimated_bytes=tensor_bytes,
                        )
                    )

            # --- 2. Producer vs consumer QuantSpec / CarrierViewSpec / TapOut compatibility ---
            if prod_cap is not None:
                if not prod_cap.can_emit_quant(demanded.quant):
                    from_q = prod_cap.native_quant.dtype if prod_cap.native_quant else "unknown"
                    reasons.append(f"QUANT_MISMATCH:{from_q}->{demanded.quant.dtype}")
                    required_ops.append(
                        ConversionOp(
                            op_kind="quantize",
                            edge_id=edge.edge_id,
                            reason=f"producer cannot natively emit {demanded.quant.dtype} "
                            f"(block={demanded.quant.block_shape}, scale={demanded.quant.scale_dtype})",
                            from_spec=from_q,
                            to_spec=f"{demanded.quant.dtype}:{demanded.quant.block_shape}:{demanded.quant.scale_dtype}",
                            estimated_bytes=tensor_bytes,
                        )
                    )

                if not prod_cap.can_emit_carrier(demanded.carrier):
                    from_l = prod_cap.native_layout or "unknown"
                    reasons.append(
                        f"LAYOUT_MISMATCH:{from_l}->{demanded.carrier.layout}(align={demanded.carrier.alignment_bytes}B)"
                    )
                    if not any(op.op_kind == "repack" for op in required_ops):
                        required_ops.append(
                            ConversionOp(
                                op_kind="repack",
                                edge_id=edge.edge_id,
                                reason=f"producer layout/alignment incompatible with {demanded.carrier.layout} "
                                f"(align={demanded.carrier.alignment_bytes}B)",
                                from_spec=from_l,
                                to_spec=f"{demanded.carrier.layout}:{demanded.carrier.alignment_bytes}B",
                                estimated_bytes=tensor_bytes,
                            )
                        )

                if not prod_cap.can_use_tap_path(demanded.tap_out.path):
                    reasons.append(f"TAP_PATH_UNSUPPORTED:{demanded.tap_out.path}")
                    if not any(op.op_kind == "materialize_gm" for op in required_ops):
                        required_ops.append(
                            ConversionOp(
                                op_kind="materialize_gm",
                                edge_id=edge.edge_id,
                                reason=f"producer does not support tap path {demanded.tap_out.path!r}",
                                from_spec=demanded.tap_out.path,
                                to_spec="gm_l2",
                                estimated_bytes=tensor_bytes,
                            )
                        )

            if req is not None and not req.allow_strided_carrier and demanded.carrier.is_strided_horizontal_slice():
                reasons.append("STRIDED_CARRIER_DISALLOWED_BY_CONSUMER")
                if not any(op.op_kind == "repack" for op in required_ops):
                    required_ops.append(
                        ConversionOp(
                            op_kind="repack",
                            edge_id=edge.edge_id,
                            reason="consumer disallows strided carrier view",
                            from_spec="strided_view",
                            to_spec="contiguous_nd",
                            estimated_bytes=tensor_bytes,
                        )
                    )

            # --- 3. UB (216 KiB) and L1 (512 KiB) capacity checks (per-edge and per-node aggregate) ---
            proj_consumer_ub = node_ub_accum[consumer_id] + (edge_ub if demanded.tap_out.touches_ub() else 0)
            proj_producer_ub = node_ub_accum[edge.producer] + (
                edge_ub if demanded.tap_out.is_onchip_direct() and demanded.tap_out.resolved_endpoints()[0] == "UB" else 0
            )
            proj_consumer_l1 = node_l1_accum[consumer_id] + (edge_l1 if demanded.tap_out.touches_l1() else 0)
            proj_producer_l1 = node_l1_accum[edge.producer] + (
                edge_l1 if demanded.tap_out.is_onchip_direct() and demanded.tap_out.resolved_endpoints()[0] == "L1" else 0
            )

            ub_overflow = (
                edge_ub > ub_budget_bytes
                or proj_consumer_ub > ub_budget_bytes
                or proj_producer_ub > ub_budget_bytes
            )
            l1_overflow = (
                edge_l1 > l1_budget_bytes
                or proj_consumer_l1 > l1_budget_bytes
                or proj_producer_l1 > l1_budget_bytes
            )

            if ub_overflow:
                peak_req_ub = max(edge_ub, proj_consumer_ub, proj_producer_ub)
                reasons.append(f"UB_BUDGET_EXCEEDED:{peak_req_ub}B>{ub_budget_bytes}B")
                if not any(op.op_kind == "materialize_gm" for op in required_ops):
                    required_ops.append(
                        ConversionOp(
                            op_kind="materialize_gm",
                            edge_id=edge.edge_id,
                            reason=f"on-chip UB requirement {peak_req_ub}B exceeds {ub_budget_bytes}B budget",
                            from_spec=demanded.tap_out.path,
                            to_spec="gm_l2",
                            estimated_bytes=tensor_bytes,
                        )
                    )
            if l1_overflow:
                peak_req_l1 = max(edge_l1, proj_consumer_l1, proj_producer_l1)
                reasons.append(f"L1_BUDGET_EXCEEDED:{peak_req_l1}B>{l1_budget_bytes}B")
                if not any(op.op_kind == "materialize_gm" for op in required_ops):
                    required_ops.append(
                        ConversionOp(
                            op_kind="materialize_gm",
                            edge_id=edge.edge_id,
                            reason=f"on-chip L1 requirement {peak_req_l1}B exceeds {l1_budget_bytes}B budget",
                            from_spec=demanded.tap_out.path,
                            to_spec="gm_l2",
                            estimated_bytes=tensor_bytes,
                        )
                    )

            # Handle explicit fallback to gm_l2 ONLY when overflow occurs AND allow_gm_spill is True;
            # status remains MISMATCH with explicit materialize_gm op so overflow is NEVER silent.
            if (ub_overflow or l1_overflow) and demanded.tap_out.allow_gm_spill and not illegal_hops:
                fb_tap = _make_gm_fallback_tap(demanded, prod_cap)
                if fb_tap is not None:
                    resolved_contract = demanded.with_tap_out(fb_tap)
                    fallback_to_gm_l2 = True
                    edge_ub = 0
                    edge_l1 = 0

            # Commit UB/L1 accumulation if edge stays on-chip
            if not fallback_to_gm_l2 and not illegal_hops:
                if demanded.tap_out.touches_ub() and edge_ub > 0:
                    node_ub_accum[consumer_id] += edge_ub
                    if demanded.tap_out.is_onchip_direct() and demanded.tap_out.resolved_endpoints()[0] == "UB":
                        node_ub_accum[edge.producer] += edge_ub
                if demanded.tap_out.touches_l1() and edge_l1 > 0:
                    node_l1_accum[consumer_id] += edge_l1
                    if demanded.tap_out.is_onchip_direct() and demanded.tap_out.resolved_endpoints()[0] == "L1":
                        node_l1_accum[edge.producer] += edge_l1

            # --- 4. Classify edge status ---
            is_onchip = (
                not reasons
                and resolved_contract.tap_out.is_onchip_direct()
                and resolved_contract.tap_out.path in ONCHIP_DIRECT_PATHS
            )
            is_strided = (
                not reasons
                and resolved_contract.carrier.is_strided_horizontal_slice()
            )
            if reasons:
                status = "MISMATCH"
            elif is_onchip:
                status = "DIRECT_ONCHIP"
            elif is_strided:
                status = "STRIDED_CARRIER"
            else:
                status = "GM_L2_OK"

            decisions[edge.edge_id] = EdgePropagationDecision(
                edge_id=edge.edge_id,
                status=status,
                demanded_contract=demanded,
                resolved_contract=resolved_contract,
                is_onchip_direct=is_onchip,
                is_strided_carrier=is_strided,
                fallback_to_gm_l2=fallback_to_gm_l2,
                edge_ub_bytes=edge_ub,
                edge_l1_bytes=edge_l1,
                reasons=tuple(reasons),
                required_ops=tuple(required_ops),
            )
            resolved_edges[edge.edge_id] = resolved_contract

            # --- 5. Propagate backward constraints to upstream producer node ---
            eff_req_align = max(demanded.carrier.alignment_bytes, demanded.required_alignment_bytes())
            if eff_req_align > inherited_align[edge.producer]:
                inherited_align[edge.producer] = eff_req_align
            if inherited_layout[edge.producer] is None:
                inherited_layout[edge.producer] = demanded.carrier.layout
            if inherited_quant[edge.producer] is None:
                inherited_quant[edge.producer] = demanded.quant

    resolved_graph = graph.with_edges(resolved_edges)
    ub_peak = max(node_ub_accum.values(), default=0)
    l1_peak = max(node_l1_accum.values(), default=0)

    all_violations: List[str] = []
    for eid in sorted(decisions):
        dec = decisions[eid]
        if dec.status == "MISMATCH":
            for r in dec.reasons:
                all_violations.append(f"{eid}:{r}")

    return PropagationReport(
        graph_id=graph.graph_id,
        reverse_topo_order=rev_order,
        ub_budget_bytes=ub_budget_bytes,
        l1_budget_bytes=l1_budget_bytes,
        decisions=decisions,
        resolved_graph=resolved_graph,
        node_ub_peaks=node_ub_accum,
        node_l1_peaks=node_l1_accum,
        ub_peak_bytes=ub_peak,
        l1_peak_bytes=l1_peak,
        legality_ok=len(all_violations) == 0,
        violations=tuple(all_violations),
    )
