"""Lower static BlockRT exports and source-defined zero-shot workloads."""

from collections import Counter
from functools import lru_cache
import importlib.util
import re
from math import prod

from .evidence import DS7, PLANNER_PATH, ROOT, VERSIONS, WAVE7_PLAN_HASH, digest
from .ir import (
    CSR, INDEXED_KDA_WRITEBACK, GraphIR, ImplementationSpec, IndexedKdaWriteback,
    MemoryAccess, OpSpec, SchedulePlan, StorageWrite, tensor_bytes,
)


@lru_cache
def planner():
    path = PLANNER_PATH
    spec = importlib.util.spec_from_file_location("mk_v6_w8_planner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _queues(offsets, tiles):
    if (not offsets or offsets[0] != 0 or offsets[-1] != len(tiles)
            or any(a > b for a, b in zip(offsets, offsets[1:]))):
        raise ValueError("invalid lane offsets")
    return tuple(tuple(tiles[a:b]) for a, b in zip(offsets, offsets[1:]))


LEGACY_EP = {
    "glm53_10t_ep8_inbox_batch_routes_parallel": "ep_local_routes",
    "glm53_10t_ep8_inbox_batch_send": "ep_dispatch",
    "glm53_10t_ep8_inbox_batch_receive": "ep_receive_meta",
    "glm53_10t_ep8_inbox_batch_receive_copy": "ep_local_copy",
    "moe_combine": "ep_combine",
}


def weighted_aic_coverage(graph):
    """Expose unknown matrix entrypoints without treating arbitrary FP32 scratch as weights."""
    required = Counter()
    missing = Counter()
    by_family = Counter()
    for op in graph.ops:
        if op.expert_count or op.name == "glm53_10t_kda_qkv64_nz_tk512" or op.name in LEGACY_EP:
            required[op.variant] += 1
            by_family[op.family] += 1
        matrix_entry = re.search(r"gemm|matmul|qkv|proj|panel_?nz", op.name, re.I)
        if (op.tiling[1] in {"AIC","MIX","mixed-worker-classes"} and matrix_entry
                and op.family == "vector" and len(op.input_shapes) >= 2
                and prod(op.input_shapes[1]) >= 256*256
                and (not op.traffic_bytes or not op.flops)):
            missing[op.name] += 1
    return {"mapped_sites": dict(required), "mapped_by_family": dict(by_family),
            "unmapped_weighted_aic_ops": dict(missing)}


def _storage_writes(name, inputs, outputs, phases=None):
    """Lower source-declared aliases and their logical write extents."""
    indexers = {"glm53_c8_indexer_quant", "glm53_c8_indexer_quant_batched",
                "glm53_c8_indexer_quant_split_query", "glm53_10t_c8_indexer_quant_retain_w8"}
    if name in indexers:
        rows = inputs[0][0][0]
        key, scale, tail = (3,4,5) if name.endswith("_retain_w8") else (2,3,4)
        if phases is None:
            phases = ("tail",)*rows
            suffix = " scenario (static phase unavailable)"
        else:
            phases = tuple(phases)
            if len(phases) != rows or not set(phases) <= {"padding","tail","pool"}:
                raise ValueError("invalid indexer row phases")
            suffix = ""
        tail_rows = tuple(i for i, phase in enumerate(phases) if phase == "tail")
        pool_rows = tuple(i for i, phase in enumerate(phases) if phase == "pool")
        tail_address = "tail_page, phase slot pos%4"
        if name.endswith("_retain_w8"):
            # Its pool worker flushes each of the three dirty tail phases
            # once per shared page after processing all live rows.
            tail_rows = tail_rows[:3]
            tail_address = "shared tail_page, up to three distinct dirty phase slots"
        return (
            StorageWrite(key,8,pool_rows,tensor_bytes(outputs[key][0][2:], outputs[key][1]),
                         "table[pool//32], key slot pool%32", "pool"+suffix),
            StorageWrite(scale,9,pool_rows,tensor_bytes(outputs[scale][0][2:], outputs[scale][1]),
                         "table[pool//32], scale slot pool%32", "pool"+suffix),
            StorageWrite(tail,10,tail_rows,tensor_bytes(outputs[tail][0][-1:], outputs[tail][1]),
                         tail_address, "tail"+suffix),
        )
    if name == "rms_norm_rope_scatter":
        return (StorageWrite(0,4,tuple(range(prod(inputs[5][0]))),
                             tensor_bytes(outputs[0][0][-2:],outputs[0][1]),
                             "cache_index, packed entry","valid indexed rows"),)
    if name in {"causal_conv1d_update_indexed","glm53_10t_kda_conv_tiles"}:
        slot_input, index_input = 2,3
    elif name in {"glm53_10t_kda_recurrent_vf","glm53_10t_kda_recurrent_tiles",
                  "glm53_10t_kda_recurrent_native_state","fused_sigmoid_gating_delta_rule_update_packed_indexed"}:
        slot_input, index_input = 5,6
    else:
        return ()
    return (StorageWrite(1,slot_input,tuple(range(prod(inputs[index_input][0]))),
                         tensor_bytes(outputs[1][0][1:],outputs[1][1]),
                         "nonnegative index, state slot","all captured rows active"),)


def _indexed_kda_writeback(shape, dtype, count, role, descriptors, shadow_read_policy):
    state, slots, addresses, receipt = shape
    rows = slots[0]
    if (count != 64 or role != "AIV" or state[1:] != (64,128,128)
            or not 2 <= rows <= min(8,state[0]) or state[0] > 4096
            or slots != (rows,) or addresses != slots or receipt != (rows,64,8)
            or tuple(dt.removeprefix("torch.") for dt in dtype) != ("float32","int32","int64","int32")):
        raise ValueError("invalid indexed KDA writeback geometry")
    if shadow_read_policy not in ("l2_resident", "bypass"):
        raise ValueError("invalid indexed KDA shadow read policy")
    if descriptors is None:
        active = tuple((row, row, None) for row in range(rows))
    else:
        if len(descriptors) != rows:
            raise ValueError("indexed KDA requires a slot and address for each row")
        active = tuple((row, slot, address) for row, (slot, address) in enumerate(descriptors)
                       if 0 <= slot < state[0] and 0 < address < 2**63 and address % 32 == 0)
    return IndexedKdaWriteback(rows, active, tensor_bytes(state[2:],dtype[0]),
                               tensor_bytes(receipt[2:],dtype[3]), descriptors is not None,
                               shadow_read_policy)


def _op_spec(row, count, roles, flags, hashes, context_rows=8960, *, shadow_read_policy="l2_resident"):
    name, kernel = row["op"], row["kernel"]
    inputs = row.get("inputs", [])
    outputs = row.get("outputs", [])
    shape = tuple(tuple(dim) for dim, _ in inputs + outputs)
    dtype = tuple(dt for _, dt in inputs + outputs)
    weight = shape[1] if len(inputs) > 1 else ()
    variant = name
    binary = {"mega_matmulA5_fp8_2d": "matmulA5_fp8_2d",
              "tiled_matmul_columnmajorA5": "matmulA5",
              "tiled_matmul_transpose": "matmul_transpose",
              "rms_norm_forward": "rms_norm",
              "mega_rms_norm_rope_scatter": "rms_norm_rope_scatter",
              "tiled_dynamic_mx_quant_mk": "dynamic_mx_quant",
              "tiled_dynamic_mx_quant_mxfp4_mk": "dynamic_mx_quant_mxfp4",
              "mhc_boundary_forward": "mhc_boundary",
              "tiled_glm53_mhc_batch_splitk_project": "glm53_mhc_batch_splitk_project"
              }.get(kernel, kernel)
    layout = "PanelNZ" if "panelnz" in name or "panel_nz" in name else (
        "NZ" if name in ("k16_proj_fp32_nz", "k17_bf16_nz") else "ND")
    if name == "matmul_lmheadA5" and weight == (154880, 6144):
        layout = "ND-columnmajor-LMHead"
    if name == "glm53_b8_combine_fast":
        variant = f"K4-combine-T{count}"
    if "k9" in name and "combine" in name:
        variant = f"K9-combine-T{count}"
    if (name == "matmulA5_fp8_transB" and weight == (16384, 2048)
            and count == 32 and flags.get("DS7_K7_QB_TN512") == "1"):
        variant = "K7-q_b-T32"
    if (name == "dynamic_mx_quant" and shape[0][-1:] == (128,)
            and count == 1 and any(flags.get(key) == "1" for key in
                                    ("DS7_K7_TINY_QUANT", "DS7_K7_TINY_MX_QUANT"))):
        variant = "K7-tiny_quant-T1"
    kernel_hash, artifact = _deployed_object(binary, flags, hashes)
    if name == "expand_pool_topk_and_append_tail" and kernel_hash == (
        "bd59141f7a3c909dda15a73afe437a493f199bf7f46369389ffdb8927ce3051b"
    ):
        variant = "K7-expand_pool"
    comm = ""
    flops, traffic = 0, 0
    sfa_geometry = ()
    matrix = None
    experts = 0
    if name == "grouped_matmul_w4a4_asw_r04_g0":
        m, packed_k = shape[0]
        experts,n,kb = weight
        k = 2*packed_k
        if kb != packed_k or shape[3] != (experts,n,k//64,2) or shape[4] != (experts,):
            raise ValueError("BS4 grouped weights/scales do not match the captured K/N")
        role = {(6144,8192): "W13", (4096,6144): "W2"}.get((k,n))
        if role is None:
            raise ValueError("unknown grouped projection input roles")
        variant = f"{name}:{role}"
        matrix = (m,n,k)
        # Verified packed ND storage (CubeFormat::ND / dn_ext_layout_ptn, fmt in {0,2}):
        # grouped_matmul_mxfp4.py:1,12,24, mxfp4.py:1,61,98,102, grouped_matmul_w4a4_asw.cpp:42-44,83-84.
        family = "grouped_gemm"
        traffic = tensor_bytes(weight,dtype[1])+tensor_bytes(shape[3],dtype[3])
        # 4 tokens per origin, 16 routes each, over eight equally loaded owners.
        # This default is replaced by the per-owner rows in the native frontend.
        flops = 2*(4*16)*n*k
    elif name == "glm53_10t_kda_qkv64_nz_tk512":
        m,k = shape[0]
        n,scale_k = shape[3]
        if (count != 64 or prod(weight) != n*k or k != scale_k*32
                or shape[-1] != (m,n)):
            raise ValueError("invalid packed 64T QKV weights/scales")
        matrix, layout = (m,n,k), "NZ"
        family, flops = "gemm", 2*m*n*k
        traffic = tensor_bytes(weight,dtype[1])+tensor_bytes(shape[3],dtype[3])
    elif (name == "matmul_transpose" and len(weight) == 3 and len(shape[0]) == 3
          and weight[0] == shape[0][1] and weight[1] == shape[0][2]):
        heads,k,n = weight
        m = shape[0][0]
        family, flops = "gemm", 2*m*heads*n*k
        traffic = tensor_bytes(weight,dtype[1])
        matrix = (m,heads*n,k)
    elif name in LEGACY_EP:
        family, comm = "transport", LEGACY_EP[name]
        if comm == "ep_dispatch":
            # Aggregate HCCS injection payload across all 8 EP peers, matching
            # cost_model._transport (line 324), _SourceGraph ep8_dispatch, and moe_combine.
            traffic = 64 * (3072 + 192)
        elif comm == "ep_combine":
            traffic = tensor_bytes(shape[-1],dtype[-1])//count
        elif comm == "ep_receive_meta":
            traffic = sum(tensor_bytes(s,dt) for s,dt in inputs)
        else:
            traffic = ((64*(3072+192)) if comm == "ep_local_copy"
                       else sum(tensor_bytes(s,dt) for s,dt in outputs))//count
    elif name.startswith("glm53_b8_") or name.startswith("k17_all_") or "k9" in name and "combine" in name:
        family, comm = "transport", name
    elif "mhc" in name or name.startswith("k16_"):
        family = "mhc"
        if name == "k16_proj_fp32_nz" or "splitk_project" in name:
            traffic = tensor_bytes(weight, dtype[1])
    elif "sfa" in name or "sparse_flash_attention" in name:
        family = "sfa"
        if "combine" not in name:
            # The device pool carries latent values plus scale and rope metadata.
            rows, _, heads, dim = shape[0]
            stride = shape[1][-1]
            sfa_geometry = (rows, heads, dim, dim, 2048, stride)
            traffic = rows * 2048 * stride
    elif "_li_" in name or "indexer" in name or "expand_pool" in name:
        family = "indexer"
        if "score_shards" in name:
            # Pool contains one key per four tokens. Score storage is a capacity.
            traffic = min(context_rows // 4, prod(shape[-1]) // shape[0][0]) * 128
    elif "w13_cube" in name or "w2_mxfp4" in name:
        family = "routed_gemm"
        # The tensors include E56 banks. A balanced window is a declared
        # scenario until rank/slot group lists have been supplied.
        if len(inputs) > 2:
            traffic = 16 * (6144 * 4096) * (1 if "w13" in name else 0.5)
            traffic = int(traffic)
    elif "router" in name or name == "moe_gating_topk":
        family = "router"
    elif name == "glm53_10t_kda_recurrent_vf":
        # Keep the historical family taxonomy for comparisons. State is read
        # once per active row. The returned shadow is already an output write.
        family = "vector"
        traffic = tensor_bytes(shape[5], dtype[5])
        flops = 8 * prod(shape[5])
    elif "kda_s0" in name or "kda_fgb_reduce" in name:
        family = "kda_state"
    elif (name.startswith(("matmulA5", "matmul_lmhead", "k17_bf16"))
          or "panelnz" in name or "panel_nz" in name or "fgb_splitk" in name):
        family = "gemm"
        if weight:
            traffic = tensor_bytes(weight, dtype[1])
            if "float8_e4m3" in dtype[1]:
                traffic += traffic//32
            if len(weight) > 2 and layout == "ND" and "fgb_splitk" not in name:
                traffic = 0  # runtime tensor is not established to be a packed weight
            if outputs and traffic and len(shape[0]) == 2 and len(shape[-1]) == 2:
                flops = 2 * shape[0][0] * shape[0][1] * shape[-1][-1]
    else:
        family = "vector"
    writes = _storage_writes(name, inputs, outputs, row.get("cache_write_phases"))
    inplace = tuple(write.output for write in writes)
    if any(outputs[w.output] != inputs[w.input] for w in writes):
        raise ValueError(f"{name}: declared cache alias differs from captured tensor")
    indexed = None
    if name == INDEXED_KDA_WRITEBACK:
        indexed = _indexed_kda_writeback(shape, dtype, count, roles, row.get("indexed_writeback_rows"),
                                         shadow_read_policy)
        writes = (StorageWrite(None, 2, tuple(row for row, _, _ in indexed.active_rows),
                               count * indexed.state_bytes_per_head, "va_addresses[row] + headOffset",
                               "recorded descriptors" if indexed.descriptors_recorded else "all rows active"),)
    return OpSpec(family, variant, kernel_hash, shape, dtype, layout, (count, roles),
                  name, kernel, row.get("layer", ""), len(inputs), flops, traffic, comm,
                  kernel_artifact=artifact, inplace_outputs=inplace, gemm_mnk=matrix, expert_count=experts,
                  storage_writes=writes, indexed_writeback=indexed, sfa_geometry=sfa_geometry)


def _deployed_object(binary, flags, hashes):
    candidates = [(path, h) for path, h in hashes.items()
                  if path.endswith(f"/{binary}.o") and "/tmp/" not in path
                  and not path.startswith("tmp/")]
    registered_build = {
        "glm53_b8_inbox": ("DS7_W8_B8_BUILD", "libglm53_b8.so"),
        "glm53_b8_receive_fused": ("DS7_W8_B8_RECEIVE_FUSED_BUILD", "libglm53_b8_receive_fused.so"),
        "glm53_b8_combine_fast": ("DS7_W8_B8_COMBINE_FAST_BUILD", "libglm53_b8_combine_fast.so"),
    }
    registration = [v for k, v in flags.items() if k.endswith("_REGISTRATION")
                    and v.endswith(f"/lib{binary}.so")]
    if binary in registered_build:
        flag, lib = registered_build[binary]
        if flag in flags:
            registration.append(f"{flags[flag]}/{lib}")
    if binary.startswith("glm53_10t_mhc_batch_splitk_reduce_") and flags.get("DS7_W8_MHC_SPLIT88") == "1":
        split88 = flags.get("DS7_W8_MHC_SPLIT88_REGISTRATION")
        if split88 and binary.endswith(("hin_norm_mxquant", "mix_sinkhorn")):
            registration.append(split88)
    for registered in registration:
        # Match the selected path, including the runtime directory, before considering
        # the staged copy. Build directories include alternate benchmark objects.
        paths = [p for p in hashes if registered.endswith(f"/{p}")]
        if binary == "glm53_b8_inbox" and not paths:
            paths = [p for p in hashes if p.startswith("runtime/artifacts/")
                     and registered.endswith(f"/{p.removeprefix('runtime/')}")]
        if len(paths) == 1:
            library = paths[0]
            nearby = [(p,h) for p,h in candidates if p.startswith(library.rsplit("/", 1)[0]+"/")]
            if len({h for _,h in nearby}) == 1:
                path, checksum = nearby[0]
                return checksum, path
            if not nearby:
                return hashes[library], library
    installed = [(p,h) for p,h in candidates if p.startswith("runtime/mk-runtime/")]
    choices = installed or candidates
    if len({h for _,h in choices}) == 1:
        path, checksum = choices[0]
        return checksum, path
    return None, ""


def _native_memory(ops, physical_ids, tile_local=()):
    """Build explicit regions from allocation roles witnessed in source."""
    accesses = {}
    shadow_producers = {}
    for idx, op in enumerate(ops):
        ids = physical_ids.get(idx, ())
        if not ids:
            continue
        if op.name == "glm53_10t_kda_recurrent_vf":
            shadow_producers[op.layer] = idx
            rows, heads, h, w = op.output_shapes[-1]
            if len(ids) != rows*heads:
                raise ValueError("expected one recurrent tile per active row and head")
            size = tensor_bytes((h,w), op.dtype[-1])
            for tile in ids:
                offset = tile_local[tile]*size
                accesses[tile] = [MemoryAccess(("kda_state",idx), offset,size,"read"),
                                  MemoryAccess(("kda_shadow",idx), offset,size,"write")]
        if op.indexed_writeback is not None:
            indexed = op.indexed_writeback
            producer = shadow_producers.get(op.layer)
            policy = indexed.shadow_read_policy
            if producer is not None and policy == "l2_resident":
                policy = "allocate"  # real producer seeds LRU, intervening traffic may evict
            heads = op.tiling[0]
            if {tile_local[tile] for tile in ids} != set(range(heads)):
                raise ValueError("indexed KDA requires one worker for each head")
            state_bytes = indexed.state_bytes_per_head
            receipt_bytes = indexed.receipt_bytes_per_row_head
            for tile in ids:
                head = tile_local[tile]
                regions = []
                for row, slot, address in indexed.active_rows:
                    regions.append(MemoryAccess(("kda_shadow", producer if producer is not None else idx),
                                                (slot*heads+head)*state_bytes, state_bytes, "read", policy))
                    target = ("kda_target_va", address) if address is not None else ("kda_target_row", idx, row)
                    regions.append(MemoryAccess(target, head*state_bytes, state_bytes, "write", "bypass"))
                for row in range(indexed.rows):
                    regions.append(MemoryAccess(("kda_receipt", idx), (row*heads+head)*receipt_bytes,
                                                receipt_bytes, "write", "bypass"))
                accesses[tile] = regions
        if op.traffic_bytes and op.family == "gemm":
            size = op.traffic_bytes
            policy = "bypass" if op.name == "k17_bf16_nz" else "allocate"
            for i, tile in enumerate(ids):
                start, stop = size*i//len(ids), size*(i+1)//len(ids)
                accesses[tile] = [MemoryAccess((op.layer, "weight", idx), start, stop-start, "read", policy)]
        if (op.name == "glm53_10t_sfa_k14_split4" and idx+1 < len(ops)
                and ops[idx+1].name == "glm53_10t_sfa_k14_combine4"
                and op.output_shapes[0] == (8,4,32896) and op.output_shapes[0] in ops[idx+1].input_shapes
                and len(ids) == len(physical_ids[idx+1]) == 32):
            # The partial layout is [query, split, head extent].
            shard_bytes = 32896*4//4
            for offset,tile in enumerate(ids):
                for head_group in range(4):
                    region = MemoryAccess((op.layer,"sfa_partial",idx), (offset*4+head_group)*shard_bytes,
                                          shard_bytes,"write")
                    accesses.setdefault(tile,[]).append(region)
                    consumer = physical_ids[idx+1][4*(offset//4)+head_group]
                    accesses.setdefault(consumer,[]).append(MemoryAccess(region.tensor_id,region.offset,
                                                                         region.nbytes,"read"))
        if op.name not in ("glm53_mhc_batch_splitk_project", "k16_proj_fp32_nz"):
            continue
        total_bytes = tensor_bytes(op.output_shapes[0], op.dtype[op.input_count])
        writes = []
        for i, tile in enumerate(ids):
            start, stop = total_bytes*i//len(ids), total_bytes*(i+1)//len(ids)
            put = MemoryAccess((op.layer, "mhc_partial", idx), start, stop-start, "write")
            writes.append(put)
            accesses.setdefault(tile, []).append(put)
        for target in range(idx+1, min(idx+4, len(ops))):
            consumer = ops[target]
            if consumer.layer != op.layer or "mhc_batch_splitk_reduce" not in consumer.name:
                break
            if op.output_shapes[0] not in consumer.input_shapes:
                continue
            # A reducer consumes all split-K partials. Distinct output op IDs
            # prevent aliasing same-shaped projection workspaces across sites.
            reads = [MemoryAccess(x.tensor_id, x.offset, x.nbytes, "read") for x in writes]
            for tile in physical_ids[target]:
                accesses.setdefault(tile, []).extend(reads)
    return {tile: tuple(regions) for tile, regions in accesses.items()}


def k14_isolated_chain():
    """Production 32+32 tile geometry with eight row counters and private L2."""
    query = [[8,1,64,512], "torch.bfloat16"]
    cache = [[2049,128,1,528], "torch.uint8"]
    partial = [[8,4,32896], "torch.float32"]
    names = ("glm53_10t_sfa_k14_split4", "glm53_10t_sfa_k14_combine4")
    ops = tuple(_op_spec({"op": name,"kernel": name,"inputs": inputs,"outputs": outputs},
                         32, role, {}, {})
                for name,inputs,outputs,role in zip(
                    names, ((query,cache,cache),(partial,)), ((partial,),(query,)), ("MIX","AIV"), strict=True))
    lanes = [(tile,) for tile in range(32)]
    lanes.extend((i//2, 32+i) if i < 32 else (i//2,) for i in range(64))
    plan = SchedulePlan("K14 split4 isolated",tuple(lanes),32,"isolated")
    impl = ImplementationSpec("K14 split4 isolated",1,8,1,1,6144,"MXFP8",8960,(0,0),(),
                              "first dispatch to final notify",1)
    rows = [(64+i//4,) for i in range(32)] + [()]*32
    rows.extend(range(32+4*r,36+4*r) for r in range(8))
    wakes = frozenset((64+i//4,32+i) for i in range(32))
    return GraphIR(impl,plan.fingerprint,ops,(0,)*32+(1,)*32+(-1,)*8,tuple(range(32))*2+(-1,)*8,
                   CSR.from_rows(rows),wakes,plan,plan,
                   memory_accesses=_native_memory(ops,{0:range(32),1:range(32,64)}))


def cold_weight_witness(graph):
    """Count source-backed, distinct matrix allocations in the captured full graph."""
    allocations = Counter()
    for op in graph.ops:
        name = op.name
        if name == "matmul_lmheadA5" and op is graph.ops[-1]:
            continue
        if name in ("matmulA5_fp8_transB", "glm53_10t_k8_panelnz_w8",
                    "glm53_10t_k11_panelnz_ext_w8", "glm53_10t_k13_shared_panelnz_w8",
                    "glm53_10t_kda_fgb_splitk_w8", "glm53_10t_kda_fbgb_panelnz_w8"):
            if op.dtype[1] == "torch.float8_e4m3fn" and op.dtype[3] == "torch.uint8":
                codes = tensor_bytes(op.shape[1], op.dtype[1])
                scales = tensor_bytes(op.shape[3], op.dtype[3])
                if codes == 32*scales:
                    allocations[name] += codes+scales
        elif ((name == "matmul_lmheadA5" and op.shape[1] in ((4096,2048), (128,6144)))
              or (name == "matmul_transpose" and op.shape[1] in ((64,256,512), (64,512,256)))
              or name in ("glm53_mhc_batch_splitk_project", "glm53_10t_router_splitk_w8",
                          "indexer_decode_prepare_weights")
              or (name == "matmulA5_f32_bf16" and op.shape[1] == (56,6144))):
            allocations[name] += tensor_bytes(op.shape[1], op.dtype[1])
        elif name == "glm53_10t_kda_s0_factors_direct_pool_conv_v3_mxquant":
            for index in (3,4,5,10):
                allocations[name] += tensor_bytes(op.shape[index], op.dtype[index])
    routed = Counter((op.layer, "w13" if "w13" in op.name else "w2") for op in graph.ops
                     if op.family == "routed_gemm")
    return {"matrix_bytes_by_kernel": dict(allocations), "common_weight_bytes": sum(allocations.values()),
            "routed_slots": len(routed)//2 if routed and set(routed.values()) == {1}
            and all((layer, "w13") in routed and (layer, "w2") in routed for layer, _ in routed) else 0,
            "ranks": graph.impl.ranks, "rows_per_rank": graph.impl.rows}


def lower(bundle, *, implementation=None, shadow_read_policy="l2_resident"):
    native, mapping = bundle.native, bundle.origin
    nodes = native["nodes"]
    cube = native["block_dim"]
    native_lanes = _queues(native["queue_offsets"], native["queue_tiles"])
    if bundle.plan:
        header, raw_offsets, raw_tiles = bundle.plan.decode("ascii").splitlines()
        magic, op_count, count, plan_cube, fingerprint = header.split()
        if (magic != planner().MAGIC or (int(op_count), int(count), int(plan_cube))
                != (len(mapping), len(nodes), cube)):
            raise ValueError("plan header and origin/native graph differ")
        given_lanes = _queues(list(map(int, raw_offsets.split())), list(map(int, raw_tiles.split())))
        plan_hash = digest(bundle.plan)
    elif implementation is not None:
        given_lanes, plan_hash = native_lanes, None
        fingerprint = str(planner().queue_fingerprint(native, len(mapping)))
    else:
        raise ValueError("native queue without an explicit structure workload")
    if bundle.version == "G0":
        if plan_hash != WAVE7_PLAN_HASH:
            raise ValueError("G0 plan SHA256 mismatch")
    elif str(planner().queue_fingerprint(native, len(mapping))) != fingerprint:
        raise ValueError("plan fingerprint differs from stock graph")
    stock = SchedulePlan(fingerprint, native_lanes, cube, "stock_plan")
    given = SchedulePlan(fingerprint, given_lanes, cube, "given_plan", plan_hash)
    old, new = stock.owners(len(nodes)), given.owners(len(nodes))
    if any(len(a) != len(b) or len(a) == 3 and a != b for a, b in zip(old, new, strict=True)):
        raise ValueError("applied plan changes tile multiplicity")
    if bundle.applied:
        applied = _queues(bundle.applied["queue_offsets"], bundle.applied["queue_tiles"])
        if applied != given.lanes:
            raise ValueError("applied prepare queues differ from archived plan")
        for capture in bundle.captures.values():
            if [(r["op_id"], r["op"]) for r in capture["ops"][0]] != [
                (r["op_id"], r["op"]) for r in mapping
            ]:
                raise ValueError("applied prepare operation map differs")
        planner().counter_edges(bundle.applied, new, "after")
    elif bundle.version == "G0" and given.lanes != stock.lanes:
        raise ValueError("G0 plan differs from applied trace queues")
    if bundle.version in VERSIONS:
        _, _, expected_nodes, positions, mix, _ = VERSIONS[bundle.version]
        if (len(nodes), sum(map(len, given.lanes)), sum(len(x) == 3 for x in new)) != (
                expected_nodes, positions, mix):
            raise ValueError("graph dimensions differ from reviewed inventory")

    op_tiles, identities, physical_ids = Counter(), set(), {}
    roles = {}
    adjacency = []
    for i, (node, lanes) in enumerate(zip(nodes, new)):
        op, local = node["op_id"], node["tile_id"]
        if (node["id"] != i or bool(lanes) != (op != 65535)
                or (lanes and (op, local) in identities)):
            raise ValueError(f"invalid node identity at {i}")
        if lanes:
            identities.add((op, local))
            op_tiles[op] += 1
            physical_ids.setdefault(op, []).append(i)
            role = "MIX" if len(lanes) == 3 else ("AIC" if lanes[0] < cube else "AIV")
            if roles.setdefault(op, role) != role:
                roles[op] = "mixed-worker-classes"
        children = node["successors"]
        if any(not 0 <= child < len(nodes) for child in children):
            raise ValueError(f"bad successor at node {i}")
        adjacency.append(set(children))
    if set(op_tiles) - set(range(len(mapping))):
        raise ValueError("native op does not exist in origin")
    if any(row["op_id"] != i for i, row in enumerate(mapping)):
        raise ValueError("origin op IDs are not in session order")
    for source, target in native.get("workspace_reuse_edges", ()):
        adjacency[source].add(target)
    planner().counter_edges(native, old, "after")
    before = planner().counter_edges(native, old, "before")
    planner().append_tile_counter_edges(adjacency, before)
    wakes = frozenset((len(nodes)+key, i) for i, keys in enumerate(before[1]) for key in keys)
    context_rows = implementation.context_rows if implementation is not None else 8960
    ops = tuple(_op_spec(row, op_tiles[i], roles.get(i, "none"), bundle.flags, bundle.artifacts, context_rows,
                         shadow_read_policy=shadow_read_policy)
                for i, row in enumerate(mapping))
    endpoint = "op0_to_last_op_full_logits" if any(
        "lmhead" in op.name or op.name == "k17_all_to_all" for op in ops[-3:]
    ) else "op0_to_last_op_without_lmhead"
    impl = implementation or ImplementationSpec("10t-e56-bs1-w8-8960", 78, 8, 1, 8, 6144,
                              "MXFP8/MXFP4", 8960, (0, 0), ("origin-device0",),
                              endpoint, 8, ("rank0 structure replicated for prediction",
                                            "balanced expert-row scenario"))
    if impl.endpoint != endpoint:
        raise ValueError("native graph endpoint differs from requested structure workload")
    collective_joins = 0
    peer_barriers = []
    returns = {}
    b8_send, b8_receive = [], []
    expert_work = {}
    for idx, op in enumerate(ops):
        if op.expert_count:
            # Symmetric 64 assignments per owner across seven local experts.
            # Rotate the extra row by layer and owner without changing totals.
            assignments = impl.rows*16
            q, remainder = divmod(assignments,op.expert_count)
            layer = (3 + int(op.layer.rsplit("_", 1)[-1]) if op.layer.startswith("e56_moe_slot_")
                     else int(op.layer.removeprefix("layer")))
            placements = tuple(tuple(q+((expert-rank-layer) % op.expert_count < remainder)
                               for expert in range(op.expert_count)) for rank in range(impl.ranks))
            expert_work[idx] = (placements, op.traffic_bytes//op.expert_count)
        if op.name == "glm53_b8_send" or op.communication == "ep_dispatch":
            b8_send.append(idx)
        elif op.name in ("glm53_b8_receive", "glm53_b8_receive_fused") or op.communication == "ep_receive_meta":
            b8_receive.append(idx)
        elif op.name in ("glm53_b8_combine", "glm53_b8_combine_fast", "glm53_b8_combine_coalesced", "moe_combine"):
            tiles = physical_ids[idx]
            workers, remainder = divmod(len(tiles), impl.ranks)
            if not workers or remainder:
                raise ValueError("B8 Return/Combine peer geometry mismatch")
            by_local = {nodes[tile]["tile_id"]: tile for tile in tiles}
            for local, tile in by_local.items():
                peer, worker = divmod(local, workers)
                returns[tile] = peer, tuple(by_local[r*workers+worker] for r in range(impl.ranks))
    # Identical ranks admit a quotient of the peer send/receive graph.
    # Each rank's metadata publication still follows the eight send tiles.
    for src, dst in zip(b8_send, b8_receive, strict=True):
        if ops[src].layer != ops[dst].layer or len(physical_ids[src]) != 8:
            raise ValueError("B8 send/receive slot geometry mismatch")
        final_meta = max(physical_ids[dst], key=lambda tile: nodes[tile]["tile_id"])
        join = len(adjacency)
        adjacency.append({final_meta})
        collective_joins += 1
        peer_barriers.append(join)
        for source in physical_ids[src]:
            adjacency[source].add(join)
    if tuple(op.name for op in ops[-3:]) == ("k17_all_gather", "k17_bf16_nz", "k17_all_to_all"):
        for idx in (len(ops)-3, len(ops)-2):
            join = len(adjacency)
            adjacency.append(set(physical_ids[idx+1]))
            collective_joins += 1
            peer_barriers.append(join)
            for source in physical_ids[idx]:
                adjacency[source].add(join)
    pad = (-1,) * (len(adjacency) - len(nodes))
    tile_local = tuple(n["tile_id"] for n in nodes)+pad
    memory = _native_memory(ops, physical_ids, tile_local)
    # Combine cannot consume a partial until all contributing splits publish.
    # Keep the captured DAG including workspace and FIFO constraints.
    producers = {acc.region: u for u, accesses in memory.items() for acc in accesses
                 if acc.direction == "write" and acc.tensor_id and "sfa_partial" in acc.tensor_id}
    for u, accesses in memory.items():
        for acc in accesses:
            if acc.direction == "read" and acc.region in producers:
                adjacency[producers[acc.region]].add(u)
    after_counters = (tuple(tuple(n["notify_after"]) for n in nodes),
                      tuple(tuple(n["wait_after"]) for n in nodes))
    return GraphIR(impl, fingerprint, ops, tuple(n["op_id"] for n in nodes)+pad,
                   tile_local, CSR.from_rows(adjacency),
                   wakes, given, stock, collective_joins=collective_joins,
                   memory_accesses=memory, peer_barriers=tuple(peer_barriers),
                   b8_return_tiles=returns, source_expert_rows=expert_work,
                   after_counters=after_counters)


class _SourceGraph:
    def __init__(self, impl):
        self.impl = impl
        self.ops, self.edges, self.ids, self.local = [], [], [], []
        self.queues = [[] for _ in range(96)]
        self.wakes = set()
        self.join_lanes = {}
        self.peer_barriers = []
        self.expert_work = {}

    def op(self, layer, name, family, deps=(), *, tiles=1, cube=False, mix=False,
           traffic=0, flops=0, shape=(), dtype=(), accum="", comm="", split_axis="", sfa_geometry=()):
        idx = len(self.ops)
        role = "MIX" if mix else "AIC" if cube else "AIV"
        self.ops.append(OpSpec(family, name, None, shape, dtype, "source", (tiles, role),
                               name, name, str(layer), max(0, len(shape)-1), flops, traffic,
                               comm, accum, split_axis=split_axis, sfa_geometry=sfa_geometry))
        op_tiles = []
        op_lanes = []
        for i in range(tiles):
            node = len(self.edges)
            self.edges.append([])
            self.ids.append(idx)
            self.local.append(i)
            op_tiles.append(node)
            if mix:
                lane = i % 32
                lanes = (lane, 32+2*lane, 33+2*lane)
            else:
                lanes = (i % 32 if cube else 32+i % 64,)
            op_lanes.append(lanes)
            for lane in lanes:
                self.queues[lane].append(node)
        for parent in deps:
            self.edges[parent].extend(op_tiles)
            producer_lanes = self.join_lanes[parent]
            self.wakes.update((parent, tile) for tile, lanes in zip(op_tiles, op_lanes, strict=True)
                              if not producer_lanes.issubset(lanes))
        join = len(self.edges)
        for node in op_tiles:
            self.edges[node].append(join)
        self.edges.append([])
        self.ids.append(-1)
        self.local.append(-1)
        self.join_lanes[join] = {lane for lanes in op_lanes for lane in lanes}
        if comm.startswith(("two_shot_", "ep_", "tp_")):
            self.peer_barriers.append(join)
        return join

    def gemm(self, layer, name, deps, n, k, quant="mxfp8", *, tiles=None, mix=False,
             experts=()):
        m = self.impl.rows
        lhs, rhs = {"w4a8": ("float8_e4m3fn", "float4_e2m1"),
                    "w4a4": ("float4_e2m1", "float4_e2m1"),
                    "bf16": ("bfloat16", "bfloat16")}.get(quant, ("float8_e4m3fn", "float8_e4m3fn"))
        width = 0.5 if rhs == "float4_e2m1" else 2 if rhs == "bfloat16" else 1
        scale = 0 if width == 2 else n*k//32
        local = experts[0] if experts else ()
        rows = sum(local) if experts else m
        occupied = sum(x > 0 for x in local) if experts else 1
        tiles = tiles if tiles is not None else min(96, max(1, (n+191)//192))
        oid = len(self.ops)
        output, output_type = (rows,n), "bfloat16"
        if experts and quant == "w4a8" and mix:
            if name == "expert_gate_up":
                output, output_type = (rows,n//2), "float8_e4m3fn"
            else:
                output = (m,n)
        join = self.op(layer, name, "grouped_gemm" if experts else "gemm", deps, tiles=tiles,
                       cube=True, mix=mix, traffic=int((n*k*width+scale)*occupied),
                       flops=2*rows*n*k, shape=((rows,k),(n,k),output),
                       dtype=(lhs,rhs,output_type), accum="float32", split_axis="N")
        if experts:
            self.expert_work[oid] = (tuple(experts), int(n*k*width+scale))
        return join

    def allreduce(self, layer, name, deps, payload):
        scatter = self.op(layer, name+"_reduce_scatter", "tp_phase", deps, tiles=32,
                          traffic=payload, comm="two_shot_reduce_scatter")
        return self.op(layer, name, "tp", (scatter,), tiles=32, traffic=payload,
                       comm="two_shot_allreduce")

    def finish(self):
        fingerprint = digest(repr((self.impl, self.ops, self.edges, self.expert_work)).encode())
        schedule = SchedulePlan(fingerprint, tuple(map(tuple, self.queues)), 32, "source_plan")
        memory = {}
        for node, oid in enumerate(self.ids):
            if oid >= 0 and self.ops[oid].family in ("gemm", "grouped_gemm"):
                op = self.ops[oid]
                n = op.tiling[0]
                shard = self.local[node]
                start, stop = op.traffic_bytes*shard//n, op.traffic_bytes*(shard+1)//n
                memory[node] = (MemoryAccess((op.layer, "weight", oid), start, stop-start, "read"),)
        return GraphIR(self.impl, fingerprint, tuple(self.ops), tuple(self.ids), tuple(self.local),
                       CSR.from_rows(self.edges), frozenset(self.wakes), schedule, schedule,
                       collective_joins=len(self.peer_barriers), memory_accesses=memory,
                       peer_barriers=tuple(self.peer_barriers), source_expert_rows=self.expert_work)


GLM52_MODEL = "megakernel/python/blockrt/models/glm_5_2"
GLM52_XLSX = "megakernel_glm53_flash/glm5.2\u7b97\u5b50\u5206\u6790.xlsx"
FLASH_MODEL = "megakernel/python/blockrt/models/glm_5_3_flash"
DOC45 = "dev_docs/glm53-flash-w4a4-va/2026-11-22-118-255k-decode-40pct.md"


def _quant(g, layer, name, deps, width, tiles=None):
    rows = g.impl.rows
    return g.op(layer, name, "vector", deps, tiles=tiles or rows, traffic=rows*width*2,
                shape=((rows,width),(rows,width)), dtype=("bfloat16","float8_e4m3fn"))


def _routing_rows(layer, rows, topk, experts, ep, owner=0):
    result = [0]*experts
    # Deterministic stratified input scenario. Owner follows contiguous
    # placement. The rotation is independent of every latency label.
    for token in range(rows):
        for selected in range(topk):
            expert = (layer*17+token*19+selected*29) % experts
            if ep == 1 or expert//(experts//ep) == owner:
                result[expert] += 1
    return tuple(result)


def _expert_ffn(g, layer, norm, *, experts, quant, intermediate, shared=True):
    impl = g.impl
    m, hidden, tp = impl.rows, impl.hidden, impl.tp
    router = g.gemm(layer, "router_projection", (norm,), experts, hidden, "bf16")
    candidates = g.op(layer, "moe_gating_topk", "router", (router,), tiles=m,
                      traffic=m*experts*4, flops=m*experts*8)
    init = g.op(layer, "moe_init_routing", "router", (norm,candidates), tiles=32, traffic=m*8*16)
    groups = g.op(layer, "moe_group_list", "router", (init,), tiles=8, traffic=experts*8)
    expanded = g.op(layer, "moe_expand_rows", "vector", (norm,init), tiles=32, traffic=m*8*hidden*2)
    if impl.ep > 1:
        expanded = g.op(layer, "ep8_dispatch", "transport", (expanded,groups), tiles=8,
                        traffic=m*8*hidden, comm="ep_dispatch")
    shard = intermediate // (tp if impl.ep == 1 else 1)
    routing = tuple(_routing_rows(layer,m,8,experts,impl.ep,rank)
                    for rank in range(impl.ranks))
    qa = _quant(g,layer,"routed_activation_quant",(expanded,),hidden,32)
    fused = quant == "w4a8" and impl.ep == 1
    up = g.gemm(layer, "expert_gate_up", (qa,groups), 2*shard, hidden, quant,
                tiles=32 if fused else 64, experts=routing, mix=True)
    if fused:
        # W4A8 SwiGLU and finalization are MIX epilogues.
        mx = up
    else:
        act = g.op(layer, "expert_swiglu", "vector", (up,), tiles=32, traffic=m*8*shard*4)
        mx = _quant(g,layer,"expert_swiglu_quant",(act,),shard,32)
    down = g.gemm(layer, "expert_down", (mx,), hidden, shard, quant,
                  tiles=32 if fused else 64, experts=routing, mix=fused)
    if impl.ep > 1:
        down = g.op(layer, "ep8_combine", "transport", (down,groups), tiles=8,
                    traffic=m*8*hidden*2, comm="ep_combine")
    branches = [down, init, candidates]
    if shared:
        shared_up = g.gemm(layer, "shared_gate_up", (norm,), 2*intermediate//tp, hidden)
        shared_act = g.op(layer, "shared_swiglu", "vector", (shared_up,), tiles=16,
                          traffic=m*intermediate//tp*4)
        shared_mx = _quant(g,layer,"shared_swiglu_quant",(shared_act,),intermediate//tp,16)
        shared_out = g.gemm(layer, "shared_down", (shared_mx,), hidden, intermediate//tp)
        if impl.ep > 1 and quant == "w4a4":
            shared_out = g.allreduce(layer, "shared_two_shot_allreduce", (shared_out,), m*hidden*2)
        branches.append(shared_out)
    if fused or (impl.ep > 1 and quant == "w4a4"):
        return g.op(layer, "shared_routed_add", "vector", branches, tiles=m, traffic=m*hidden*6)
    return g.op(layer, "moe_finalize", "vector", branches, tiles=32, traffic=m*8*hidden*2)


def _dense_ffn(g, layer, norm):
    tp = g.impl.tp
    width = 12288//tp
    gate = g.gemm(layer, "dense_gate", (norm,), width, g.impl.hidden)
    up = g.gemm(layer, "dense_up", (norm,), width, g.impl.hidden)
    activation = g.op(layer, "dense_swiglu", "vector", (gate,up), tiles=32,
                      traffic=g.impl.rows*width*6)
    mx = _quant(g,layer,"dense_swiglu_quant",(activation,),width,32)
    return g.gemm(layer, "dense_down", (mx,), g.impl.hidden, width)


def _dsa(g, layer, hidden, old_topk, *, pool, refresh, index_heads=32, bf16_split_li=False):
    m, width, heads = g.impl.rows, g.impl.hidden, 64//g.impl.tp
    q_dim = 1536 if pool else 2048
    kv_dim = 512 if pool else 576
    mx = _quant(g,layer,"attn_input_quant",(hidden,),width,32)
    qa = g.gemm(layer, "q_a_projection", (mx,), q_dim, width)
    qn = g.op(layer,"qa_rms_norm","vector",(qa,),tiles=m,traffic=m*q_dim*4)
    qmx = _quant(g,layer,"qa_quant",(qn,),q_dim,16)
    qb = g.gemm(layer, "q_b_projection", (qmx,), heads*256, q_dim)
    kv = g.gemm(layer, "kv_a_projection", (mx,), kv_dim, width)
    kn = g.op(layer,"kv_rms_norm","vector",(kv,),tiles=m,traffic=m*kv_dim*4)
    cache = g.op(layer, "kv_rope_scatter", "vector", (kn,), tiles=16, traffic=m*kv_dim*2)
    nope = 256 if pool else 192
    q_absorb = g.op(layer, "q_absorb", "gemm", (qb,), tiles=32, cube=True,
                    traffic=heads*nope*512*2, flops=2*m*heads*nope*512,
                    shape=((m,heads,nope),(heads,nope,512),(m,heads,512)),
                    dtype=("bfloat16",)*3, accum="float32", split_axis="N")
    q_rope = g.op(layer, "q_rope", "vector", (q_absorb,), tiles=16, traffic=m*heads*576)
    if bf16_split_li:
        iq = g.gemm(layer,"indexer_q_projection",(qn,),index_heads*128,q_dim,"bf16")
        ik = g.gemm(layer,"indexer_k_projection",(hidden,),128,width,"bf16")
        iw = g.gemm(layer,"indexer_weight_projection",(hidden,),index_heads,width,"bf16")
        keys = g.op(layer,"kpool_update_compress","indexer",(ik,),tiles=m,traffic=m*128*2)
        nkeys = g.impl.context_rows // 4
        score = g.op(layer,"paged_li","indexer",(iq,keys,iw),tiles=4,mix=True,
                     shape=((m,index_heads,128),(nkeys,128),(2,32768)),
                     dtype=("bfloat16","bfloat16","int32"),
                     traffic=nkeys*128*2,flops=2*m*index_heads*128*nkeys)
        merged = g.op(layer,"li_bf16_topk_join","indexer",(score,),tiles=1,
                      shape=((2,32768),(m,512)),dtype=("int32","int32"),traffic=nkeys*4)
        indices = g.op(layer,"expand_topk_append_tail","indexer_share_publish",(merged,),
                       tiles=m,traffic=m*2048*4)
    elif refresh:
        iq = g.gemm(layer, "indexer_q_projection", (qn,),index_heads*128,q_dim)
        ik = g.gemm(layer, "indexer_k_projection", (mx,),128,width)
        iw = g.gemm(layer, "indexer_weight_projection", (hidden,),index_heads,width,"bf16")
        q8 = _quant(g,layer,"indexer_q_quant",(iq,),index_heads*128,16)
        k8 = _quant(g,layer,"indexer_k_quant",(ik,),128,m)
        meta = g.op(layer,"indexer_prepare_metadata_weights","indexer",(iw,k8),tiles=16,
                    traffic=m*index_heads*4)
        keys = g.op(layer,"kpool_update_compress" if pool else "qli_k_cache_update",
                    "indexer",(k8,meta),tiles=16,traffic=m*128*4)
        index_rows = (g.impl.context_rows+3)//4 if pool else g.impl.context_rows
        score = g.op(layer,"paged_li" if pool else "qli_score","indexer",(q8,keys,meta),tiles=32,
                     mix=True,traffic=index_rows*128,flops=2*m*index_heads*128*index_rows)
        top = g.op(layer,"qli_local_topk","indexer",(score,),tiles=64,traffic=m*index_rows*4)
        merged = g.op(layer,"qli_merge_topk","indexer",(top,),tiles=8,traffic=m*2048*8)
        indices = g.op(layer,"expand_topk_append_tail" if pool else "indexer_topk","indexer_share_publish",
                       (merged,),tiles=m,traffic=m*2048*4)
    else:
        indices = g.op(layer,"indexer_reuse","indexer_share_reuse",(old_topk,),tiles=m)
    sfa = g.op(layer,"sparse_attention","sfa",(q_rope,cache,indices),tiles=32,mix=True,
               traffic=m*2048*(576 if pool else 656),flops=4*m*2048*heads*512,
               sfa_geometry=(m,heads,512 if pool else 576,512,2048,576 if pool else 656),
               shape=((m,heads,512 if pool else 576),(m,2048),(m,heads,512)),
               dtype=("bfloat16","int32","bfloat16"))
    value = g.op(layer,"mla_value_absorb","gemm",(sfa,),tiles=32,cube=True,
                 traffic=heads*512*256*2,flops=2*m*heads*512*256,
                 shape=((m,heads,512),(heads,512,256),(m,heads,256)),
                 dtype=("bfloat16",)*3, accum="float32", split_axis="N")
    out = g.gemm(layer,"attention_output",(_quant(g,layer,"mla_output_quant",(value,),heads*256,16),),
                 width,heads*256)
    return out, indices


def _kda(g, layer, norm):
    hidden, m, heads = g.impl.hidden, g.impl.rows, 64//g.impl.tp
    mx = _quant(g,layer,"kda_input_quant",(norm,),hidden,16)
    qkv = g.gemm(layer,"kda_qkv32",(mx,),3*heads*128,hidden,tiles=32)
    beta = g.gemm(layer,"kda_beta",(mx,),heads,hidden)
    fa = g.gemm(layer,"kda_f_a",(mx,),128,hidden)
    ga = g.gemm(layer,"kda_g_a",(mx,),128,hidden)
    fb = g.gemm(layer,"kda_f_b",(_quant(g,layer,"kda_f_a_quant",(fa,),128),),heads*128,128)
    gb = g.gemm(layer,"kda_g_b",(_quant(g,layer,"kda_g_a_quant",(ga,),128),),heads*128,128)
    conv = g.op(layer,"causal_conv_update","kda_state",(qkv,),tiles=32,traffic=3*heads*128*m*8)
    state = g.op(layer,"kda_recurrent","kda_state",(conv,fb,beta),tiles=heads,mix=True,
                 traffic=heads*128**2*8,flops=8*m*heads*128**2)
    norm = g.op(layer,"kda_gated_rms_norm","vector",(state,gb),tiles=16,traffic=m*heads*128*6)
    oz = _quant(g,layer,"kda_o_quant",(norm,),heads*128,16)
    return g.gemm(layer,"kda_output",(oz,),hidden,heads*128)


def _mhc_pre(g, layer, name, resid):
    hidden, rows = g.impl.hidden, g.impl.rows
    projection = g.op(layer,"mhc_splitk_project","gemm",(resid,),tiles=4,mix=True,
                      shape=((rows,4,hidden),(24,4*hidden),(4,rows*32)),
                      dtype=("bfloat16","float32","float32"), accum="float32",
                      traffic=24*4*hidden*4,flops=2*rows*24*4*hidden,split_axis="K")
    norm = g.op(layer,"mhc_splitk_reduce_hin","mhc",(projection,resid),tiles=1,
                traffic=4*hidden*rows*2)
    mix = g.op(layer,"mhc_splitk_reduce_mix","mhc",(projection,),tiles=1,flops=rows*4**2*40)
    return g.op(layer,name+"_layernorm","vector",(norm,),tiles=rows,traffic=rows*hidden*4),mix


def _mhc_post(g, layer, residual, mix, projected):
    return g.op(layer,"mhc_post","mhc",(residual,mix,projected),tiles=32,
                traffic=g.impl.rows*4*g.impl.hidden*4)


def _head(g, layer, last):
    m, hidden, tp = g.impl.rows, g.impl.hidden, g.impl.tp
    norm = g.op(layer,"final_rms_norm","vector",(last,),tiles=m,traffic=m*hidden*4)
    shard = g.gemm(layer,"lmhead",(norm,),154880//tp,hidden,"bf16",tiles=64)
    return g.op(layer,"logit_allgather","transport",(shard,),tiles=8,
                traffic=m*154880*2//tp,comm="tp_allgather")


def lower_glm52_target(impl):
    g = _SourceGraph(impl)
    m, hidden = impl.rows, impl.hidden
    last = g.op(-1,"embedding","vector",traffic=m*hidden*2)
    ids = last
    for layer in range(impl.layers):
        attn_norm = g.op(layer,"input_rms_norm","vector",(last,),tiles=m,traffic=m*hidden*4)
        attn, ids = _dsa(g,layer,attn_norm,ids,pool=False,refresh=max(layer-2,0)%4==0)
        attn = g.allreduce(layer,"attention_two_shot_allreduce",(attn,),m*hidden*2)
        resid = g.op(layer,"attention_residual_add","vector",(attn,last),tiles=m,traffic=m*hidden*6)
        norm = g.op(layer,"ffn_rms_norm","vector",(resid,),tiles=m,traffic=m*hidden*4)
        ffn = (_dense_ffn(g,layer,norm) if layer<3 else _expert_ffn(
            g,layer,norm,experts=256,quant="w4a8",intermediate=2048))
        ffn = g.allreduce(layer,"ffn_two_shot_allreduce",(ffn,),m*hidden*2)
        last = g.op(layer,"ffn_residual_add","vector",(resid,ffn),tiles=m,traffic=m*hidden*6)
    _head(g,impl.layers,last)
    return g.finish()


def lower_glm53_45l_255k(impl):
    g = _SourceGraph(impl)
    m, hidden = impl.rows, impl.hidden
    last = g.op(-1,"embedding","vector",traffic=m*hidden*2)
    for layer in range(impl.layers):
        norm,mix = _mhc_pre(g,layer,"attention",last)
        attn = (_kda(g,layer,norm) if (layer+1)%4 else
                _dsa(g,layer,norm,norm,pool=True,refresh=True,bf16_split_li=(m == 1))[0])
        ar = g.allreduce(layer,"attention_two_shot_allreduce",(attn,),m*hidden*2)
        last = _mhc_post(g,layer,last,mix,ar)
        norm,mix = _mhc_pre(g,layer,"ffn",last)
        ffn = (_dense_ffn(g,layer,norm) if layer<3 else _expert_ffn(
            g,layer,norm,experts=288,quant="w4a4",intermediate=2048))
        ar = g.allreduce(layer,"ffn_two_shot_allreduce",(ffn,),m*hidden*2) if layer<3 else ffn
        last = _mhc_post(g,layer,last,mix,ar)
    _head(g,impl.layers,last)
    return g.finish()


def lower_zhiyuan_verify(impl):
    if impl.rows != 8:
        raise ValueError("Zhiyuan Verify consumes eight rows")
    return lower_glm53_45l_255k(impl)


def lower_zhiyuan_draft(impl, steps):
    if steps not in (1, 3, 7):
        raise ValueError("unsupported pre-registered NextN depth")
    g = _SourceGraph(impl)
    hidden = impl.hidden
    last = g.op(-1,"draft_embedding","vector",traffic=hidden*2)
    indices = last
    for step in range(steps):
        token = g.op(step,"draft_embedding_lookup","vector",(last,),traffic=hidden*2)
        en = g.op(step,"draft_embedding_norm","vector",(token,),traffic=hidden*4)
        hn = g.op(step,"draft_recurrent_hidden_norm","vector",(last,),traffic=hidden*4)
        eh = g.gemm(step,"draft_eh_projection",(en,hn),hidden,2*hidden,"bf16")
        attention, indices = _dsa(g,step,eh,indices,pool=True,refresh=step==0)
        attention = g.allreduce(step,"draft_attn_two_shot",(attention,),hidden*2)
        ffn = _expert_ffn(g,step,attention,experts=288,quant="bf16",intermediate=2048)
        ffn = g.allreduce(step,"draft_ffn_two_shot",(ffn,),hidden*2)
        logits = _head(g,step,ffn)
        token = g.op(step,"draft_argmax","vector",(logits,),tiles=32,traffic=154880*2)
        last = g.op(step,"draft_token_hidden_state_update","vector",(token,ffn,indices),
                    traffic=hidden*2+2048*4)
    return g.finish()


def lower_glm52():
    pages = (1064, 128)  # audited workbook C/D/H metadata only, no timing workbook access
    impl = ImplementationSpec("GLM-5.2",78,8,8,1,6144,"MXFP8/W4A8",pages[0]*pages[1],
                              pages,(GLM52_MODEL,GLM52_XLSX),"static_kernel_span",8,
                              ("KV capacity scenario only (1064 x 128), effective context unknown",
                               "historical physical owner queues unavailable"))
    return lower_glm52_target(impl)


def lower_glm53_45l():
    impl = ImplementationSpec("GLM-5.3 Flash 45L 118",45,1,8,8,4096,"MXFP8/W4A4",255*1024,
                              (0,0),(FLASH_MODEL,DOC45),"MK_AICore_event_envelope",8,
                              ("synthetic EP routes, rank 0 owner scenario",
                               "historical physical owner queues unavailable"))
    return lower_glm53_45l_255k(impl)


def lower_zhiyuan(*, draft=False, steps=1):
    tag = "Zhiyuan Draft" if steps == 1 else f"Zhiyuan Draft steps={steps}"
    impl = ImplementationSpec(tag if draft else "Zhiyuan Verify",steps if draft else 45,
                              1 if draft else 8,8,8,4096,"BF16" if draft else "MXFP8/W4A4",
                              16384,(0,0),(FLASH_MODEL,),"pk_static_main_0",8,
                              ("16K assumed context", "synthetic expert routing",
                               "recursive depth unconfirmed") if draft else
                              ("16K assumed context", "historical physical owner queues unavailable"))
    from dataclasses import replace
    impl = replace(impl, assumptions=impl.assumptions + (
        "SGLang + sgl_npu_mega + Blade: Draft MK / Verify MK / separate Draft Extend",
        "Seven candidate positions do not establish internal depth. 16K is unverified.",
        "Surrogate graph only. Deployed precision, routes and DAG unknown."))
    return lower_zhiyuan_draft(impl,steps) if draft else lower_zhiyuan_verify(impl)
