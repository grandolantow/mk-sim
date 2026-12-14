"""DeepSeek-V4.1 automatic graph rewrite rules for Ascend A5 (dav-3510).

Implements the two reserved C4 rule slots in `mk_sim.layout_rewrites.rules`:
  1. `ds_v41_qkv_strided_carrier_scale` (`DSV41QKVStridedCarrierRule`):
     Horizontal QKV projection merge (`hidden=5120 -> Q_down=1280, KV_down=512, RoPE=64`)
     with zero-copy `STRIDED_CARRIER` output views, 32B/64B offset & stride alignment
     verification, FP8 32x32 ue8m0 / BF16 `QuantSpec` block-boundary checks, and explicit
     non-power-of-2 segmented reduction contract annotation for `split_qk_norm` (`1280 = 1024 + 256`).
  2. `ds_v41_megamhc_megagate_symmetric_buffer` (`DSV41MegaMHCMegaGateSymmetricBufferRule`):
     MegaMHC (`hc_mult=4, sinkhorn=20`) x MegaGate (`384 experts, Top-6, sqrtsoftplus`)
     with 2-slot symmetric ping-pong on-chip handoff (`L0C->UB->Vector->UB->L1`),
     enforcing hard Ascend A5 `UB <= 216 KiB` and `L1 <= 512 KiB` gates with explicit
     overflow interception and fallback to `gm_l2`.

Pure standard-library incremental module; zero edits to frozen simulator files.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from mk_sim.layout_rewrites.contracts import (
    A5_3510_DEFAULT_L1_BUDGET_BYTES,
    A5_3510_DEFAULT_UB_BUDGET_BYTES,
    CarrierViewSpec,
    EdgeContract,
    QuantSpec,
    TapOutSpec,
)
from mk_sim.layout_rewrites.propagation import (
    EdgeRequirement,
    NodeSpec,
    ProducerCapability,
    RewriteGraph,
    propagate_constraints,
)
from mk_sim.layout_rewrites.rules import (
    DS_V41_RULE_MEGAMHC_MEGAGATE_SYMMETRIC_BUFFER,
    DS_V41_RULE_QKV_STRIDED_CARRIER_SCALE,
    RewriteRuleRegistry,
)


# ---------------------------------------------------------------------------
# DeepSeek-V4.1 Architectural Constants (Model Spec Defaults, Grade D)
# ---------------------------------------------------------------------------

DS_V41_HIDDEN_DIM: int = 5120
DS_V41_Q_DOWN_DIM: int = 1280      # Non-power-of-2! Requires segmented reduction (1024 + 256)
DS_V41_KV_DOWN_DIM: int = 512
DS_V41_ROPE_DIM: int = 64
DS_V41_QKV_MERGED_DIM: int = DS_V41_Q_DOWN_DIM + DS_V41_KV_DOWN_DIM + DS_V41_ROPE_DIM  # 1856
DS_V41_SUPPORTED_DECODE_M: Tuple[int, ...] = (1, 8, 16, 32)

DS_V41_MHC_MULT: int = 4
DS_V41_MHC_SINKHORN_ITERS: int = 20
DS_V41_MOE_NUM_EXPERTS: int = 384
DS_V41_MOE_TOP_K: int = 6
DS_V41_MOE_GATE_ACT: str = "sqrtsoftplus"
DS_V41_DEFAULT_TILE_N: int = 512   # 5120 / 512 = 10 stripes across 32 AIC / 64 AIV clusters


def is_power_of_two(n: int) -> bool:
    return isinstance(n, int) and not isinstance(n, bool) and n > 0 and (n & (n - 1)) == 0


def decompose_segmented_reduction(dim: int) -> Tuple[int, ...]:
    """Decompose a positive dimension into descending power-of-two reduction segments.

    For DeepSeek-V4.1 `q_lora_rank = 1280`, returns `(1024, 256)` so vector kernels such as
    `split_qk_norm` never fall back due to a strict `_power_of_two` fast-path guard.
    """
    if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
        raise ValueError(f"dim must be a positive int, got {dim!r}")
    segs: List[int] = []
    rem = dim
    while rem > 0:
        bit = 1 << (rem.bit_length() - 1)
        segs.append(bit)
        rem -= bit
    return tuple(segs)


def format_non_pow2_norm_contract(dim: int) -> str:
    """Emit canonical consumer contract annotation for `split_qk_norm`."""
    if is_power_of_two(dim):
        return f"dim={dim};power_of_two=true;reduction=single_pow2({dim})"
    segs = "+".join(str(s) for s in decompose_segmented_reduction(dim))
    return (
        f"dim={dim};power_of_two=false;segmented_reduction={segs};"
        "contract=split_qk_norm_segmented_reduce_required"
    )


# ---------------------------------------------------------------------------
# Graph Builders for DS V4.1 Subgraphs (Rule 1, Rule 2, and Joint Block)
# ---------------------------------------------------------------------------


def build_dsv41_qkv_graph(
    m: int = 16,
    quant: Optional[QuantSpec] = None,
    *,
    hidden: int = DS_V41_HIDDEN_DIM,
    q_down: int = DS_V41_Q_DOWN_DIM,
    kv_down: int = DS_V41_KV_DOWN_DIM,
    rope_dim: int = DS_V41_ROPE_DIM,
    alignment_bytes: int = 64,
    allow_strided_consumers: bool = True,
    power_of_two_only_qk_norm: bool = False,
    evidence_grade: str = "S",
) -> RewriteGraph:
    """Build baseline DS V4.1 QKV projection subgraph before horizontal Strided-Carrier merge.

    Baseline topology (unrewritten):
      `input_rms` (AIV, UB) -> [GM/L2] -> 3 separate AIC projections (`qkv_proj_q`,
      `qkv_proj_kv`, `qkv_proj_rope`, reading `[M, 5120]` 3 separate times from GM) ->
      explicit `qkv_staging_copy` (AIV GM->UB->GM contiguous staging/repack) ->
      consumers (`split_qk_norm` [M, 1280], `kv_norm_writer` [M, 512], `rope_apply` [M, 64]).
    """
    if isinstance(m, bool) or not isinstance(m, int) or m <= 0:
        raise ValueError(f"m must be a positive int, got {m!r}")
    q_spec = quant if quant is not None else QuantSpec.fp8_e4m3_32x32()
    norm_contract = format_non_pow2_norm_contract(q_down)
    qk_notes = norm_contract
    if power_of_two_only_qk_norm:
        qk_notes += ";power_of_two_only=true"

    nodes: List[NodeSpec] = [
        NodeSpec(
            node_id="qkv_input_rms",
            op_type="rms_norm_quant",
            engine="AIV",
            workspace_ub_bytes=16 * 1024,
            output_caps={
                "e_qkv_in_q": ProducerCapability(
                    native_quant=q_spec,
                    supported_quants=(q_spec,),
                    native_layout="contiguous_nd",
                    producer_mem="UB",
                    supported_tap_paths=("gm_l2",),
                ),
                "e_qkv_in_kv": ProducerCapability(
                    native_quant=q_spec,
                    supported_quants=(q_spec,),
                    native_layout="contiguous_nd",
                    producer_mem="UB",
                    supported_tap_paths=("gm_l2",),
                ),
                "e_qkv_in_rope": ProducerCapability(
                    native_quant=q_spec,
                    supported_quants=(q_spec,),
                    native_layout="contiguous_nd",
                    producer_mem="UB",
                    supported_tap_paths=("gm_l2",),
                ),
            },
            notes=f"ds_v41_qkv_input;hidden={hidden};m={m}",
        ),
        NodeSpec(
            node_id="qkv_proj_q",
            op_type="qkv_branch_matmul",
            engine="AIC",
            output_caps={
                "e_qkv_raw_q": ProducerCapability(
                    native_quant=q_spec,
                    supported_quants=(q_spec,),
                    native_layout="contiguous_nd",
                    supported_layouts=("contiguous_nd", "strided_view"),
                    producer_mem="L0C",
                    supported_tap_paths=("gm_l2", "l0c_to_ub"),
                    supports_strided_write=True,
                )
            },
            notes=f"branch=q_down;hidden={hidden};out_dim={q_down}",
        ),
        NodeSpec(
            node_id="qkv_proj_kv",
            op_type="qkv_branch_matmul",
            engine="AIC",
            output_caps={
                "e_qkv_raw_kv": ProducerCapability(
                    native_quant=q_spec,
                    supported_quants=(q_spec,),
                    native_layout="contiguous_nd",
                    supported_layouts=("contiguous_nd", "strided_view"),
                    producer_mem="L0C",
                    supported_tap_paths=("gm_l2", "l0c_to_ub"),
                    supports_strided_write=True,
                )
            },
            notes=f"branch=kv_down;hidden={hidden};out_dim={kv_down}",
        ),
        NodeSpec(
            node_id="qkv_proj_rope",
            op_type="qkv_branch_matmul",
            engine="AIC",
            output_caps={
                "e_qkv_raw_rope": ProducerCapability(
                    native_quant=q_spec,
                    supported_quants=(q_spec,),
                    native_layout="contiguous_nd",
                    supported_layouts=("contiguous_nd", "strided_view"),
                    producer_mem="L0C",
                    supported_tap_paths=("gm_l2", "l0c_to_ub"),
                    supports_strided_write=True,
                )
            },
            notes=f"branch=rope;hidden={hidden};out_dim={rope_dim}",
        ),
        NodeSpec(
            node_id="qkv_staging_copy",
            op_type="qkv_staging_copy",
            engine="AIV",
            workspace_ub_bytes=8 * 1024,
            output_caps={
                "e_qkv_out_q": ProducerCapability(
                    native_quant=q_spec,
                    native_layout="contiguous_nd",
                    producer_mem="UB",
                    supported_tap_paths=("gm_l2",),
                ),
                "e_qkv_out_kv": ProducerCapability(
                    native_quant=q_spec,
                    native_layout="contiguous_nd",
                    producer_mem="UB",
                    supported_tap_paths=("gm_l2",),
                ),
                "e_qkv_out_rope": ProducerCapability(
                    native_quant=q_spec,
                    native_layout="contiguous_nd",
                    producer_mem="UB",
                    supported_tap_paths=("gm_l2",),
                ),
            },
            notes="baseline_separate_copy_and_concat_split",
        ),
        NodeSpec(
            node_id="split_qk_norm",
            op_type="split_qk_norm",
            engine="AIV",
            workspace_ub_bytes=16 * 1024,
            input_reqs={
                "e_qkv_out_q": EdgeRequirement(
                    quant=q_spec,
                    min_alignment_bytes=alignment_bytes,
                    consumer_mem="UB",
                    allow_strided_carrier=allow_strided_consumers,
                )
            },
            notes=qk_notes,
        ),
        NodeSpec(
            node_id="kv_norm_writer",
            op_type="kv_norm_writer",
            engine="AIV",
            workspace_ub_bytes=12 * 1024,
            input_reqs={
                "e_qkv_out_kv": EdgeRequirement(
                    quant=q_spec,
                    min_alignment_bytes=alignment_bytes,
                    consumer_mem="UB",
                    allow_strided_carrier=allow_strided_consumers,
                )
            },
            notes=f"dim={kv_down};power_of_two={str(is_power_of_two(kv_down)).lower()}",
        ),
        NodeSpec(
            node_id="rope_apply",
            op_type="rope_apply",
            engine="AIV",
            workspace_ub_bytes=8 * 1024,
            input_reqs={
                "e_qkv_out_rope": EdgeRequirement(
                    quant=q_spec,
                    min_alignment_bytes=alignment_bytes,
                    consumer_mem="UB",
                    allow_strided_carrier=allow_strided_consumers,
                )
            },
            notes=f"dim={rope_dim};power_of_two={str(is_power_of_two(rope_dim)).lower()}",
        ),
    ]

    edges: List[EdgeContract] = [
        # Three separated GM reads of [M, hidden] into three separate AIC GEMMs
        EdgeContract(
            edge_id="e_qkv_in_q",
            producer="qkv_input_rms",
            consumer="qkv_proj_q",
            shape=(m, hidden),
            quant=q_spec,
            carrier=CarrierViewSpec.contiguous(alignment_bytes=alignment_bytes),
            tap_out=TapOutSpec.gm_l2(producer_mem="UB", consumer_mem="L1"),
            evidence_grade=evidence_grade,
        ),
        EdgeContract(
            edge_id="e_qkv_in_kv",
            producer="qkv_input_rms",
            consumer="qkv_proj_kv",
            shape=(m, hidden),
            quant=q_spec,
            carrier=CarrierViewSpec.contiguous(alignment_bytes=alignment_bytes),
            tap_out=TapOutSpec.gm_l2(producer_mem="GM", consumer_mem="L1"),
            evidence_grade=evidence_grade,
        ),
        EdgeContract(
            edge_id="e_qkv_in_rope",
            producer="qkv_input_rms",
            consumer="qkv_proj_rope",
            shape=(m, hidden),
            quant=q_spec,
            carrier=CarrierViewSpec.contiguous(alignment_bytes=alignment_bytes),
            tap_out=TapOutSpec.gm_l2(producer_mem="GM", consumer_mem="L1"),
            evidence_grade=evidence_grade,
        ),
        # Separate L0C->GM->UB output writes into staging copy
        EdgeContract(
            edge_id="e_qkv_raw_q",
            producer="qkv_proj_q",
            consumer="qkv_staging_copy",
            shape=(m, q_down),
            quant=q_spec,
            carrier=CarrierViewSpec.contiguous(alignment_bytes=alignment_bytes),
            tap_out=TapOutSpec.gm_l2(producer_mem="L0C", consumer_mem="UB"),
            evidence_grade=evidence_grade,
        ),
        EdgeContract(
            edge_id="e_qkv_raw_kv",
            producer="qkv_proj_kv",
            consumer="qkv_staging_copy",
            shape=(m, kv_down),
            quant=q_spec,
            carrier=CarrierViewSpec.contiguous(alignment_bytes=alignment_bytes),
            tap_out=TapOutSpec.gm_l2(producer_mem="L0C", consumer_mem="UB"),
            evidence_grade=evidence_grade,
        ),
        EdgeContract(
            edge_id="e_qkv_raw_rope",
            producer="qkv_proj_rope",
            consumer="qkv_staging_copy",
            shape=(m, rope_dim),
            quant=q_spec,
            carrier=CarrierViewSpec.contiguous(alignment_bytes=alignment_bytes),
            tap_out=TapOutSpec.gm_l2(producer_mem="L0C", consumer_mem="UB"),
            evidence_grade=evidence_grade,
        ),
        # Staging copy writes contiguous slices back to GM for downstream norm/RoPE consumers
        EdgeContract(
            edge_id="e_qkv_out_q",
            producer="qkv_staging_copy",
            consumer="split_qk_norm",
            shape=(m, q_down),
            quant=q_spec,
            carrier=CarrierViewSpec.contiguous(alignment_bytes=alignment_bytes),
            tap_out=TapOutSpec.gm_l2(producer_mem="UB", consumer_mem="UB"),
            evidence_grade=evidence_grade,
        ),
        EdgeContract(
            edge_id="e_qkv_out_kv",
            producer="qkv_staging_copy",
            consumer="kv_norm_writer",
            shape=(m, kv_down),
            quant=q_spec,
            carrier=CarrierViewSpec.contiguous(alignment_bytes=alignment_bytes),
            tap_out=TapOutSpec.gm_l2(producer_mem="UB", consumer_mem="UB"),
            evidence_grade=evidence_grade,
        ),
        EdgeContract(
            edge_id="e_qkv_out_rope",
            producer="qkv_staging_copy",
            consumer="rope_apply",
            shape=(m, rope_dim),
            quant=q_spec,
            carrier=CarrierViewSpec.contiguous(alignment_bytes=alignment_bytes),
            tap_out=TapOutSpec.gm_l2(producer_mem="UB", consumer_mem="UB"),
            evidence_grade=evidence_grade,
        ),
    ]
    return RewriteGraph(f"ds_v41_qkv_m{m}_{q_spec.dtype}", nodes, edges)


def build_dsv41_megamhc_megagate_graph(
    m: int = 16,
    quant: Optional[QuantSpec] = None,
    *,
    tile_n: int = DS_V41_DEFAULT_TILE_N,
    hidden: int = DS_V41_HIDDEN_DIM,
    hc_mult: int = DS_V41_MHC_MULT,
    sinkhorn_iters: int = DS_V41_MHC_SINKHORN_ITERS,
    num_experts: int = DS_V41_MOE_NUM_EXPERTS,
    top_k: int = DS_V41_MOE_TOP_K,
    mhc_workspace_ub_bytes: int = 24 * 1024,
    gate_workspace_ub_bytes: int = 16 * 1024,
    moe_workspace_l1_bytes: int = 32 * 1024,
    evidence_grade: str = "S",
) -> RewriteGraph:
    """Build baseline DS V4.1 MegaMHC x MegaGate -> MegaMoE symmetric-buffer subgraph.

    Represents one per-cluster on-chip stripe `(M, tile_n)` (`ceil(hidden / tile_n)` stripes
    in parallel across 32 AIC / 64 AIV clusters):
      - `attn_wo_proj` (AIC, L0C) --[e_wo_to_mhc: (M, tile_n) BF16]--> `megamhc_vec` (AIV, UB)
      - `megamhc_vec` (AIV, UB) --[e_mhc_to_moe: (M, tile_n) FP8/BF16]--> `megamoe_symm_l1` (AIC, L1)
      - `megamhc_vec` (AIV, UB) --[e_mhc_to_gate: (M, num_experts) BF16]--> `megagate_router` (AIV, UB)
      - `megagate_router` (AIV, UB) --[e_gate_to_moe: (M, num_experts) BF16 + Top-6 meta]--> `megamoe_symm_l1` (AIC, L1)

    In baseline, all four edges spill through `gm_l2`. Rule 2 promotes them to a 2-slot
    symmetric ping-pong on-chip handoff (`L0C->UB->Vector->UB->L1` + UB-resident tap-out)
    strictly within `UB <= 216 KiB` and `L1 <= 512 KiB`, intercepting any UB overflow and
    explicitly rolling back to `gm_l2`.
    """
    if isinstance(m, bool) or not isinstance(m, int) or m <= 0:
        raise ValueError(f"m must be a positive int, got {m!r}")
    if isinstance(tile_n, bool) or not isinstance(tile_n, int) or tile_n <= 0:
        raise ValueError(f"tile_n must be a positive int, got {tile_n!r}")

    moe_in_quant = quant if quant is not None else QuantSpec.fp8_e4m3_32x32()
    bf16_q = QuantSpec.bf16()
    # Router output carries BF16 scores + Top-6 (index int32 + weight fp32 = 8B/slot) metadata
    gate_meta_bytes = m * top_k * 8
    gate_out_quant = QuantSpec.bf16(metadata_bytes=gate_meta_bytes)

    n_tiles = math.ceil(hidden / tile_n)

    nodes: List[NodeSpec] = [
        NodeSpec(
            node_id="attn_wo_proj",
            op_type="attn_wo_matmul",
            engine="AIC",
            output_caps={
                "e_wo_to_mhc": ProducerCapability(
                    native_quant=bf16_q,
                    supported_quants=(bf16_q,),
                    native_layout="contiguous_nd",
                    producer_mem="L0C",
                    supported_tap_paths=("gm_l2", "l0c_to_ub"),
                )
            },
            notes=f"hidden={hidden};tile_n={tile_n};n_tiles={n_tiles}",
        ),
        NodeSpec(
            node_id="megamhc_vec",
            op_type="megamhc",
            engine="AIV",
            workspace_ub_bytes=mhc_workspace_ub_bytes,
            input_reqs={
                "e_wo_to_mhc": EdgeRequirement(
                    quant=bf16_q,
                    min_alignment_bytes=64,
                    consumer_mem="UB",
                    double_buffer_factor=2,
                )
            },
            output_caps={
                "e_mhc_to_moe": ProducerCapability(
                    native_quant=moe_in_quant,
                    supported_quants=(moe_in_quant, bf16_q),
                    native_layout="contiguous_nd",
                    producer_mem="UB",
                    supported_tap_paths=("gm_l2", "ub_to_l1"),
                ),
                "e_mhc_to_gate": ProducerCapability(
                    native_quant=bf16_q,
                    supported_quants=(bf16_q,),
                    native_layout="contiguous_nd",
                    producer_mem="UB",
                    supported_tap_paths=("gm_l2", "ub_resident"),
                ),
            },
            notes=(
                f"hc_mult={hc_mult};sinkhorn={sinkhorn_iters};"
                f"symmetric_pingpong_slots=2;tile_n={tile_n};n_tiles={n_tiles}"
            ),
        ),
        NodeSpec(
            node_id="megagate_router",
            op_type="megagate",
            engine="AIV",
            workspace_ub_bytes=gate_workspace_ub_bytes,
            input_reqs={
                "e_mhc_to_gate": EdgeRequirement(
                    quant=bf16_q,
                    min_alignment_bytes=32,
                    consumer_mem="UB",
                    double_buffer_factor=2,
                )
            },
            output_caps={
                "e_gate_to_moe": ProducerCapability(
                    native_quant=gate_out_quant,
                    supported_quants=(gate_out_quant,),
                    native_layout="contiguous_nd",
                    producer_mem="UB",
                    supported_tap_paths=("gm_l2", "ub_to_l1"),
                )
            },
            notes=(
                f"experts={num_experts};top_k={top_k};act={DS_V41_MOE_GATE_ACT};"
                "precision=bf16_preserved;symmetric_subband=1"
            ),
        ),
        NodeSpec(
            node_id="megamoe_symm_l1",
            op_type="megamoe_dispatch_l1",
            engine="AIC",
            workspace_l1_bytes=moe_workspace_l1_bytes,
            input_reqs={
                "e_mhc_to_moe": EdgeRequirement(
                    quant=moe_in_quant,
                    min_alignment_bytes=32,
                    consumer_mem="L1",
                    double_buffer_factor=2,
                ),
                "e_gate_to_moe": EdgeRequirement(
                    quant=gate_out_quant,
                    min_alignment_bytes=32,
                    consumer_mem="L1",
                    double_buffer_factor=2,
                ),
            },
            notes=f"symmetric_buffer=2slot_pingpong;subband0=mhc_act;subband1=gate_topk;experts={num_experts}",
        ),
    ]

    edges: List[EdgeContract] = [
        EdgeContract(
            edge_id="e_wo_to_mhc",
            producer="attn_wo_proj",
            consumer="megamhc_vec",
            shape=(m, tile_n),
            quant=bf16_q,
            carrier=CarrierViewSpec.contiguous(alignment_bytes=64),
            tap_out=TapOutSpec.gm_l2(producer_mem="L0C", consumer_mem="UB", double_buffer_factor=2),
            evidence_grade=evidence_grade,
        ),
        EdgeContract(
            edge_id="e_mhc_to_moe",
            producer="megamhc_vec",
            consumer="megamoe_symm_l1",
            shape=(m, tile_n),
            quant=moe_in_quant,
            carrier=CarrierViewSpec.contiguous(alignment_bytes=32, carrier_id="symm_buf_subband0"),
            tap_out=TapOutSpec.gm_l2(producer_mem="UB", consumer_mem="L1", double_buffer_factor=2),
            evidence_grade=evidence_grade,
        ),
        EdgeContract(
            edge_id="e_mhc_to_gate",
            producer="megamhc_vec",
            consumer="megagate_router",
            shape=(m, num_experts),
            quant=bf16_q,
            carrier=CarrierViewSpec.contiguous(alignment_bytes=32, carrier_id="mhc_gate_tapout"),
            tap_out=TapOutSpec.gm_l2(producer_mem="UB", consumer_mem="UB", double_buffer_factor=2),
            evidence_grade=evidence_grade,
        ),
        EdgeContract(
            edge_id="e_gate_to_moe",
            producer="megagate_router",
            consumer="megamoe_symm_l1",
            shape=(m, num_experts),
            quant=gate_out_quant,
            carrier=CarrierViewSpec.contiguous(alignment_bytes=32, carrier_id="symm_buf_subband1"),
            tap_out=TapOutSpec.gm_l2(producer_mem="UB", consumer_mem="L1", double_buffer_factor=2),
            evidence_grade=evidence_grade,
        ),
    ]
    return RewriteGraph(f"ds_v41_megamhc_gate_m{m}_tn{tile_n}_{moe_in_quant.dtype}", nodes, edges)


def build_dsv41_joint_graph(
    m: int = 16,
    quant: Optional[QuantSpec] = None,
    *,
    tile_n: int = DS_V41_DEFAULT_TILE_N,
    alignment_bytes: int = 64,
    allow_strided_consumers: bool = True,
    evidence_grade: str = "S",
) -> RewriteGraph:
    """Build combined DS V4.1 decoder block subgraph containing both Rule 1 and Rule 2 motifs."""
    g1 = build_dsv41_qkv_graph(
        m=m,
        quant=quant,
        alignment_bytes=alignment_bytes,
        allow_strided_consumers=allow_strided_consumers,
        evidence_grade=evidence_grade,
    )
    g2 = build_dsv41_megamhc_megagate_graph(
        m=m,
        quant=quant,
        tile_n=tile_n,
        evidence_grade=evidence_grade,
    )
    nodes = dict(g1.nodes)
    nodes.update(g2.nodes)
    edges = dict(g1.edges)
    edges.update(g2.edges)
    q_tag = (quant or QuantSpec.fp8_e4m3_32x32()).dtype
    return RewriteGraph(f"ds_v41_joint_m{m}_tn{tile_n}_{q_tag}", nodes, edges)


# ---------------------------------------------------------------------------
# Rule 1: QKV Horizontal Merge x Strided Carrier x Scale
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QKVStridedAudit:
    """Detailed audit metadata emitted by Rule 1 validation."""

    eligible: bool
    merged_shape: Optional[Tuple[int, int]]
    branch_slices: Dict[str, Tuple[int, int]]
    alignment_bytes: int
    quant_dtype: str
    q_down_non_pow2_contract: Optional[str]
    rejection_reasons: Tuple[str, ...] = ()


class DSV41QKVStridedCarrierRule:
    """Rule 1 (`ds_v41_qkv_strided_carrier_scale`): QKV Horizontal Merge x Strided Carrier x Scale.

    Merges separated DS V4.1 Q_down (1280) + KV_down (512) + RoPE (64) projections sharing the
    same `[M, 5120]` input into a single horizontal carrier `[M, 1856]` and replaces the
    separated staging/copy roundtrip with zero-copy `STRIDED_CARRIER` views.

    Hard checks performed prior to transformation:
      1. Shared input `[M, hidden]` and identical `QuantSpec` across branches (`fp8_e4m3` 32x32
         ue8m0 or `bf16`).
      2. For block-quantized FP8 (`32x32`), every branch column width must be an exact multiple
         of `block_shape[1]` (32) so horizontal slicing never tears a scale block.
      3. Every slice byte offset and merged row stride must satisfy both 32B and target
         alignment (64B for L0C/FixPipe).
      4. Consumer contract validation: downstream consumers must allow strided carrier views,
         and `split_qk_norm` must not enforce `power_of_two_only=true` when `Q_down` (1280) is
         non-power-of-2 (explicitly annotated with segmented reduction contract `1024 + 256`).
    """

    def __init__(self, *, target_alignment_bytes: int = 64) -> None:
        if target_alignment_bytes not in (32, 64):
            raise ValueError(f"target_alignment_bytes must be 32 or 64, got {target_alignment_bytes!r}")
        self._target_alignment = target_alignment_bytes
        self.last_audit: Optional[QKVStridedAudit] = None

    @property
    def name(self) -> str:
        return DS_V41_RULE_QKV_STRIDED_CARRIER_SCALE

    @property
    def description(self) -> str:
        return (
            "Horizontally merge DS V4.1 QKV projections (5120 -> 1280+512+64) into a single "
            "aligned StridedCarrier buffer with scale-block legality and split_qk_norm non-pow2 contract."
        )

    def _find_pattern(self, graph: RewriteGraph) -> Optional[Dict[str, Any]]:
        required_nodes = (
            "qkv_input_rms",
            "qkv_proj_q",
            "qkv_proj_kv",
            "qkv_proj_rope",
            "qkv_staging_copy",
            "split_qk_norm",
            "kv_norm_writer",
            "rope_apply",
        )
        if not all(nid in graph.nodes for nid in required_nodes):
            return None
        required_edges = (
            "e_qkv_in_q",
            "e_qkv_in_kv",
            "e_qkv_in_rope",
            "e_qkv_raw_q",
            "e_qkv_raw_kv",
            "e_qkv_raw_rope",
            "e_qkv_out_q",
            "e_qkv_out_kv",
            "e_qkv_out_rope",
        )
        if not all(eid in graph.edges for eid in required_edges):
            return None
        return {
            "in_edges": (
                graph.edges["e_qkv_in_q"],
                graph.edges["e_qkv_in_kv"],
                graph.edges["e_qkv_in_rope"],
            ),
            "raw_edges": (
                ("q", graph.edges["e_qkv_raw_q"], graph.edges["e_qkv_out_q"], "split_qk_norm"),
                ("kv", graph.edges["e_qkv_raw_kv"], graph.edges["e_qkv_out_kv"], "kv_norm_writer"),
                ("rope", graph.edges["e_qkv_raw_rope"], graph.edges["e_qkv_out_rope"], "rope_apply"),
            ),
        }

    def audit(self, graph: RewriteGraph) -> QKVStridedAudit:
        pat = self._find_pattern(graph)
        if pat is None:
            return QKVStridedAudit(
                eligible=False,
                merged_shape=None,
                branch_slices={},
                alignment_bytes=self._target_alignment,
                quant_dtype="unknown",
                q_down_non_pow2_contract=None,
                rejection_reasons=("PATTERN_NOT_FOUND",),
            )

        reasons: List[str] = []
        in_edges: Tuple[EdgeContract, ...] = pat["in_edges"]
        raw_edges = pat["raw_edges"]

        # 1. Verify shared input shape and quant across all 3 projections
        base_in_shape = in_edges[0].shape
        base_quant = in_edges[0].quant
        if len(base_in_shape) != 2:
            reasons.append(f"UNSUPPORTED_INPUT_RANK:{base_in_shape}")
        for ie in in_edges[1:]:
            if ie.shape != base_in_shape:
                reasons.append(f"INPUT_SHAPE_MISMATCH:{ie.edge_id}:{ie.shape}!={base_in_shape}")
            if ie.quant != base_quant:
                reasons.append(f"INPUT_QUANT_MISMATCH:{ie.edge_id}")

        if base_quant.dtype not in ("fp8_e4m3", "bf16"):
            reasons.append(f"UNSUPPORTED_QKV_QUANT:{base_quant.dtype}")

        m = base_in_shape[0]
        total_n = 0
        branch_slices: Dict[str, Tuple[int, int]] = {}
        align = max(self._target_alignment, 64)  # L0C FixPipe requires >= 64B

        for tag, raw_e, out_e, consumer_id in raw_edges:
            if len(raw_e.shape) != 2 or raw_e.shape != out_e.shape or raw_e.shape[0] != m:
                reasons.append(f"BRANCH_SHAPE_MISMATCH:{tag}:{raw_e.shape}/{out_e.shape}")
                continue
            if raw_e.quant != base_quant or out_e.quant != base_quant:
                reasons.append(f"BRANCH_QUANT_MISMATCH:{tag}")

            col_n = raw_e.shape[1]
            # Check FP8 32x32 scale block boundary preservation on horizontal split
            if base_quant.is_quantized and base_quant.block_shape is not None:
                bn = base_quant.block_shape[1]
                if col_n % bn != 0 or total_n % bn != 0:
                    reasons.append(f"QUANT_SCALE_BLOCK_TEAR:{tag}:offset={total_n},width={col_n},bn={bn}")

            # Check 32B and 64B byte offset alignment of every horizontal slice
            offset_bits = total_n * base_quant.element_bits
            if offset_bits % 8 != 0:
                reasons.append(f"SLICE_OFFSET_SUBBYTE:{tag}:{total_n}")
            else:
                offset_bytes = offset_bits // 8
                if offset_bytes % 32 != 0 or offset_bytes % align != 0:
                    reasons.append(f"SLICE_OFFSET_MISALIGNED:{tag}:{offset_bytes}B_not_{align}B")

            # Check consumer strided-carrier contract
            c_node = graph.nodes[consumer_id]
            c_req = c_node.input_reqs.get(out_e.edge_id)
            if c_req is not None and not c_req.allow_strided_carrier:
                reasons.append(f"CONSUMER_DISALLOWS_STRIDED:{consumer_id}")
            if c_req is not None and c_req.quant is not None and c_req.quant != base_quant:
                reasons.append(f"CONSUMER_QUANT_MISMATCH:{consumer_id}")

            branch_slices[tag] = (total_n, col_n)
            total_n += col_n

        # Check merged row stride alignment (32B and 64B)
        row_bits = total_n * base_quant.element_bits
        if row_bits % 8 != 0 or (row_bits // 8) % 32 != 0 or (row_bits // 8) % align != 0:
            reasons.append(f"MERGED_STRIDE_MISALIGNED:{total_n}_elems_({row_bits / 8:.1f}B)_not_{align}B")

        # Check split_qk_norm non-power-of-2 segmented reduction contract (e.g. Q_down=1280)
        q_dim = branch_slices.get("q", (0, 0))[1]
        norm_contract = format_non_pow2_norm_contract(q_dim) if q_dim > 0 else None
        qk_node = graph.nodes["split_qk_norm"]
        if q_dim > 0 and not is_power_of_two(q_dim) and "power_of_two_only=true" in qk_node.notes:
            reasons.append(f"SPLIT_QK_NORM_NON_POW2_UNSUPPORTED:dim={q_dim}")

        return QKVStridedAudit(
            eligible=len(reasons) == 0,
            merged_shape=(m, total_n) if total_n > 0 else None,
            branch_slices=branch_slices,
            alignment_bytes=align,
            quant_dtype=base_quant.dtype,
            q_down_non_pow2_contract=norm_contract,
            rejection_reasons=tuple(reasons),
        )

    def matches(self, graph: RewriteGraph) -> bool:
        return self._find_pattern(graph) is not None

    def transform(
        self,
        graph: RewriteGraph,
        *,
        ub_budget_bytes: int = A5_3510_DEFAULT_UB_BUDGET_BYTES,
        l1_budget_bytes: int = A5_3510_DEFAULT_L1_BUDGET_BYTES,
    ) -> RewriteGraph:
        audit = self.audit(graph)
        self.last_audit = audit
        if not audit.eligible or audit.merged_shape is None:
            return graph

        m, total_n = audit.merged_shape
        align = audit.alignment_bytes
        in_q = graph.edges["e_qkv_in_q"]
        q_spec = in_q.quant
        hidden = in_q.shape[1]

        # Build updated node set: keep unrelated nodes (e.g. in joint graph), replace 3 branch
        # matmuls + staging copy with single merged horizontal projection `qkv_merged_proj`.
        drop_nodes = {"qkv_proj_q", "qkv_proj_kv", "qkv_proj_rope", "qkv_staging_copy"}
        drop_edges = {
            "e_qkv_in_q",
            "e_qkv_in_kv",
            "e_qkv_in_rope",
            "e_qkv_raw_q",
            "e_qkv_raw_kv",
            "e_qkv_raw_rope",
            "e_qkv_out_q",
            "e_qkv_out_kv",
            "e_qkv_out_rope",
        }

        new_nodes: Dict[str, NodeSpec] = {
            nid: node for nid, node in graph.nodes.items() if nid not in drop_nodes
        }
        new_edges: Dict[str, EdgeContract] = {
            eid: edge for eid, edge in graph.edges.items() if eid not in drop_edges
        }

        # Update input_rms output cap to emit one shared input edge `e_qkv_in_merged`
        old_in_node = graph.nodes["qkv_input_rms"]
        new_in_caps = {
            k: v for k, v in old_in_node.output_caps.items() if k not in drop_edges
        }
        new_in_caps["e_qkv_in_merged"] = ProducerCapability(
            native_quant=q_spec,
            supported_quants=(q_spec,),
            native_layout="contiguous_nd",
            producer_mem="UB",
            supported_tap_paths=("gm_l2",),
        )
        new_nodes["qkv_input_rms"] = NodeSpec(
            node_id=old_in_node.node_id,
            op_type=old_in_node.op_type,
            engine=old_in_node.engine,
            input_reqs=old_in_node.input_reqs,
            output_caps=new_in_caps,
            workspace_ub_bytes=old_in_node.workspace_ub_bytes,
            workspace_l1_bytes=old_in_node.workspace_l1_bytes,
            propagate_alignment_backward=old_in_node.propagate_alignment_backward,
            propagate_layout_backward=old_in_node.propagate_layout_backward,
            propagate_quant_backward=old_in_node.propagate_quant_backward,
            notes=old_in_node.notes + ";merged_qkv_single_read=true",
        )

        # Single merged horizontal projection node
        merged_caps: Dict[str, ProducerCapability] = {}
        for eid in ("e_qkv_strided_q", "e_qkv_strided_kv", "e_qkv_strided_rope"):
            merged_caps[eid] = ProducerCapability(
                native_quant=q_spec,
                supported_quants=(q_spec,),
                native_layout="strided_view",
                supported_layouts=("strided_view", "contiguous_nd"),
                supported_alignments=(32, 64, 512),
                producer_mem="L0C",
                supported_tap_paths=("gm_l2", "l0c_to_ub"),
                supports_strided_write=True,
            )
        new_nodes["qkv_merged_proj"] = NodeSpec(
            node_id="qkv_merged_proj",
            op_type="qkv_merged_matmul",
            engine="AIC",
            output_caps=merged_caps,
            notes=(
                f"merged_horizontal_qkv;hidden={hidden};carrier_shape=({m},{total_n});"
                f"strides=({total_n},1);align={align}B;quant={q_spec.dtype}"
            ),
        )

        # Update downstream consumers' input_reqs to bind to the zero-copy strided edges
        branch_meta = (
            ("q", "e_qkv_out_q", "e_qkv_strided_q", "split_qk_norm"),
            ("kv", "e_qkv_out_kv", "e_qkv_strided_kv", "kv_norm_writer"),
            ("rope", "e_qkv_out_rope", "e_qkv_strided_rope", "rope_apply"),
        )
        carrier_id = f"ds_v41_qkv_carrier_m{m}_{total_n}"

        for tag, old_eid, new_eid, cid in branch_meta:
            col_off, col_ext = audit.branch_slices[tag]
            strided_carrier = CarrierViewSpec.strided(
                strides=(total_n, 1),
                slice_offset=(0, col_off),
                slice_extent=(m, col_ext),
                carrier_shape=(m, total_n),
                alignment_bytes=align,
                carrier_id=carrier_id,
            )
            c_old = new_nodes[cid]
            c_reqs = {k: v for k, v in c_old.input_reqs.items() if k != old_eid}
            c_reqs[new_eid] = EdgeRequirement(
                quant=q_spec,
                carrier=strided_carrier,
                min_alignment_bytes=align,
                consumer_mem="UB",
                allow_strided_carrier=True,
            )
            extra_note = ""
            if cid == "split_qk_norm" and audit.q_down_non_pow2_contract:
                if audit.q_down_non_pow2_contract not in c_old.notes:
                    extra_note = ";" + audit.q_down_non_pow2_contract
                extra_note += ";strided_carrier_verified=true"
            else:
                extra_note = ";strided_carrier_verified=true"

            new_nodes[cid] = NodeSpec(
                node_id=c_old.node_id,
                op_type=c_old.op_type,
                engine=c_old.engine,
                input_reqs=c_reqs,
                output_caps=c_old.output_caps,
                workspace_ub_bytes=c_old.workspace_ub_bytes,
                workspace_l1_bytes=c_old.workspace_l1_bytes,
                propagate_alignment_backward=c_old.propagate_alignment_backward,
                propagate_layout_backward=c_old.propagate_layout_backward,
                propagate_quant_backward=c_old.propagate_quant_backward,
                notes=c_old.notes + extra_note,
            )
            new_edges[new_eid] = EdgeContract(
                edge_id=new_eid,
                producer="qkv_merged_proj",
                consumer=cid,
                shape=(m, col_ext),
                quant=q_spec,
                carrier=strided_carrier,
                tap_out=TapOutSpec.gm_l2(producer_mem="L0C", consumer_mem="UB"),
                evidence_grade=in_q.evidence_grade,
            )

        # Single shared input edge `[M, 5120]` (eliminates 2 redundant GM input reads)
        new_edges["e_qkv_in_merged"] = EdgeContract(
            edge_id="e_qkv_in_merged",
            producer="qkv_input_rms",
            consumer="qkv_merged_proj",
            shape=(m, hidden),
            quant=q_spec,
            carrier=CarrierViewSpec.contiguous(alignment_bytes=align),
            tap_out=TapOutSpec.gm_l2(producer_mem="UB", consumer_mem="L1"),
            evidence_grade=in_q.evidence_grade,
        )

        candidate = RewriteGraph(f"{graph.graph_id}__qkv_strided", new_nodes, new_edges)
        rep = propagate_constraints(
            candidate,
            ub_budget_bytes=ub_budget_bytes,
            l1_budget_bytes=l1_budget_bytes,
        )
        if not rep.legality_ok:
            self.last_audit = QKVStridedAudit(
                eligible=False,
                merged_shape=audit.merged_shape,
                branch_slices=audit.branch_slices,
                alignment_bytes=align,
                quant_dtype=q_spec.dtype,
                q_down_non_pow2_contract=audit.q_down_non_pow2_contract,
                rejection_reasons=rep.violations,
            )
            return graph
        return candidate


# ---------------------------------------------------------------------------
# Rule 2: MegaMHC x MegaGate x 2-Slot Symmetric Buffer On-Chip Handoff
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SymmetricBufferAudit:
    """Detailed UB/L1 budget & interception audit emitted by Rule 2."""

    promoted: bool
    fallback_to_gm_l2: bool
    promoted_edges: Tuple[str, ...]
    required_ub_bytes: int
    ub_budget_bytes: int
    required_l1_bytes: int
    l1_budget_bytes: int
    violations: Tuple[str, ...] = ()


class DSV41MegaMHCMegaGateSymmetricBufferRule:
    """Rule 2 (`ds_v41_megamhc_megagate_symmetric_buffer`):
    MegaMHC (hc_mult=4, sinkhorn=20) x MegaGate (384 experts, Top-6, sqrtsoftplus) x
    2-slot symmetric ping-pong on-chip handoff (`L0C->UB->Vector->UB->L1`).

    Under hard Ascend A5 `UB <= 216 KiB` and `L1 <= 512 KiB` gates:
      - Promotes `e_wo_to_mhc` (`L0C->GM->UB` -> `l0c_to_ub`),
      - Promotes `e_mhc_to_moe` (`UB->GM->L1` -> `ub_to_l1`, symmetric sub-band 0),
      - Promotes `e_mhc_to_gate` (`UB->GM->UB` -> `ub_resident` tap-out),
      - Promotes `e_gate_to_moe` (`UB->GM->L1` -> `ub_to_l1`, symmetric sub-band 1).
    When peak 2-slot symmetric UB or L1 exceeds hardware budget, explicitly intercepts
    the promotion, records `fallback_to_gm_l2=True` in `last_audit`, and keeps the
    safe `gm_l2` edges so UB/L1 hard gates are NEVER violated.
    """

    _TARGET_PROMOTIONS: Tuple[Tuple[str, str], ...] = (
        ("e_wo_to_mhc", "l0c_to_ub"),
        ("e_mhc_to_moe", "ub_to_l1"),
        ("e_mhc_to_gate", "ub_resident"),
        ("e_gate_to_moe", "ub_to_l1"),
    )

    def __init__(self, *, double_buffer_factor: int = 2) -> None:
        if double_buffer_factor < 1:
            raise ValueError(f"double_buffer_factor must be >= 1, got {double_buffer_factor!r}")
        self._double_buffer_factor = double_buffer_factor
        self.last_audit: Optional[SymmetricBufferAudit] = None

    @property
    def name(self) -> str:
        return DS_V41_RULE_MEGAMHC_MEGAGATE_SYMMETRIC_BUFFER

    @property
    def description(self) -> str:
        return (
            "Promote DS V4.1 MegaMHC (hc_mult=4, sinkhorn=20) x MegaGate (384 experts, Top-6, "
            "sqrtsoftplus) GM/L2 spills to 2-slot symmetric ping-pong on-chip handoff "
            "(L0C->UB->Vector->UB->L1) under hard UB<=216 KiB and L1<=512 KiB gates."
        )

    def matches(self, graph: RewriteGraph) -> bool:
        req_nodes = ("attn_wo_proj", "megamhc_vec", "megagate_router", "megamoe_symm_l1")
        if not all(nid in graph.nodes for nid in req_nodes):
            return False
        if not all(eid in graph.edges for eid, _ in self._TARGET_PROMOTIONS):
            return False
        # Matches whenever at least one target edge is still spilling through gm_l2
        return any(graph.edges[eid].tap_out.path == "gm_l2" for eid, _ in self._TARGET_PROMOTIONS)

    def transform(
        self,
        graph: RewriteGraph,
        *,
        ub_budget_bytes: int = A5_3510_DEFAULT_UB_BUDGET_BYTES,
        l1_budget_bytes: int = A5_3510_DEFAULT_L1_BUDGET_BYTES,
    ) -> RewriteGraph:
        if not self.matches(graph):
            self.last_audit = SymmetricBufferAudit(
                promoted=False,
                fallback_to_gm_l2=False,
                promoted_edges=(),
                required_ub_bytes=0,
                ub_budget_bytes=ub_budget_bytes,
                required_l1_bytes=0,
                l1_budget_bytes=l1_budget_bytes,
                violations=("PATTERN_NOT_FOUND",),
            )
            return graph

        # Construct atomic 2-slot symmetric on-chip handoff candidate
        trial_edges = dict(graph.edges)
        promoted_ids: List[str] = []
        for eid, target_path in self._TARGET_PROMOTIONS:
            edge = trial_edges[eid]
            if edge.tap_out.path != "gm_l2":
                continue
            promoted_tap = TapOutSpec.onchip(
                target_path,
                allow_gm_spill=False,
                double_buffer_factor=self._double_buffer_factor,
                peak_ub_bytes=edge.tap_out.peak_ub_bytes,
                peak_l1_bytes=edge.tap_out.peak_l1_bytes,
            )
            trial_edges[eid] = edge.with_tap_out(promoted_tap)
            promoted_ids.append(eid)

        trial_graph = graph.with_edges(trial_edges, graph_id=f"{graph.graph_id}__symm_onchip")
        report = propagate_constraints(
            trial_graph,
            ub_budget_bytes=ub_budget_bytes,
            l1_budget_bytes=l1_budget_bytes,
        )

        # Compute exact required UB/L1 peak across the trial promotion (even if it overflowed)
        req_ub = report.ub_peak_bytes
        req_l1 = report.l1_peak_bytes
        for dec in report.decisions.values():
            if dec.edge_id in promoted_ids:
                req_ub = max(req_ub, dec.edge_ub_bytes)
                req_l1 = max(req_l1, dec.edge_l1_bytes)
        # Also evaluate per-node aggregate peak on megamhc_vec / megagate_router / megamoe_symm_l1
        mhc_req_ub = graph.nodes["megamhc_vec"].workspace_ub_bytes
        gate_req_ub = graph.nodes["megagate_router"].workspace_ub_bytes
        moe_req_l1 = graph.nodes["megamoe_symm_l1"].workspace_l1_bytes
        for eid in promoted_ids:
            te = trial_edges[eid]
            t_bytes = te.storage_breakdown().total_bytes
            e_ub = te.tap_out.effective_ub_bytes(t_bytes)
            e_l1 = te.tap_out.effective_l1_bytes(t_bytes)
            if te.consumer == "megamhc_vec" or (te.producer == "megamhc_vec" and te.tap_out.resolved_endpoints()[0] == "UB"):
                mhc_req_ub += e_ub
            if te.consumer == "megagate_router" or (te.producer == "megagate_router" and te.tap_out.resolved_endpoints()[0] == "UB"):
                gate_req_ub += e_ub
            if te.consumer == "megamoe_symm_l1":
                moe_req_l1 += e_l1
        req_ub = max(req_ub, mhc_req_ub, gate_req_ub)
        req_l1 = max(req_l1, moe_req_l1)

        edge_violations: List[str] = list(report.violations)
        for eid in promoted_ids:
            for v in trial_edges[eid].validate(
                ub_budget_bytes=ub_budget_bytes,
                l1_budget_bytes=l1_budget_bytes,
            ):
                if v not in edge_violations:
                    edge_violations.append(v)

        if not report.legality_ok or edge_violations or req_ub > ub_budget_bytes or req_l1 > l1_budget_bytes:
            # Explicit hard-gate interception: fall back cleanly to `gm_l2`
            if req_ub > ub_budget_bytes and not any("UB_BUDGET_EXCEEDED" in v for v in edge_violations):
                edge_violations.append(f"UB_BUDGET_EXCEEDED:{req_ub}B>{ub_budget_bytes}B")
            if req_l1 > l1_budget_bytes and not any("L1_BUDGET_EXCEEDED" in v for v in edge_violations):
                edge_violations.append(f"L1_BUDGET_EXCEEDED:{req_l1}B>{l1_budget_bytes}B")
            self.last_audit = SymmetricBufferAudit(
                promoted=False,
                fallback_to_gm_l2=True,
                promoted_edges=(),
                required_ub_bytes=req_ub,
                ub_budget_bytes=ub_budget_bytes,
                required_l1_bytes=req_l1,
                l1_budget_bytes=l1_budget_bytes,
                violations=tuple(edge_violations),
            )
            return graph

        self.last_audit = SymmetricBufferAudit(
            promoted=True,
            fallback_to_gm_l2=False,
            promoted_edges=tuple(promoted_ids),
            required_ub_bytes=req_ub,
            ub_budget_bytes=ub_budget_bytes,
            required_l1_bytes=req_l1,
            l1_budget_bytes=l1_budget_bytes,
            violations=(),
        )
        return trial_graph


def create_dsv41_rule_registry(
    *,
    qkv_alignment_bytes: int = 64,
    double_buffer_factor: int = 2,
) -> RewriteRuleRegistry:
    """Create a RewriteRuleRegistry pre-populated with both C4 DS V4.1 rules."""
    return RewriteRuleRegistry(
        [
            DSV41QKVStridedCarrierRule(target_alignment_bytes=qkv_alignment_bytes),
            DSV41MegaMHCMegaGateSymmetricBufferRule(double_buffer_factor=double_buffer_factor),
        ]
    )
