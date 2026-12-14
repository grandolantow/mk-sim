"""Executable examples of fixed algorithms, separate from the P9-B graph proof.

Each example declares a cold footprint and a full-stage (single chunk) schedule.
Traffic internal to a chunk is logical unless its boundary explicitly requires HBM.
"""
from fractions import Fraction
from math import ceil

from .evidence import integer
from .sku_registry import MODES, WIDTH
from .solver import Event, solve


def matrix_bytes(n, k, mode):
    integer(n, 1)
    integer(k, 1)
    if mode.startswith("MX") and k % 32:
        raise ValueError("requires explicitly padded MX scale groups")
    return ceil(n*k*WIDTH[mode])


def dense(m, n, k, mode="BF16", *, external_io=False):
    integer(m, 1)
    weight = matrix_bytes(n, k, mode)
    io = matrix_bytes(m, k, mode) + 2*m*n if external_io else 0
    return [Event("cold", "HBM", weight+io, "B"),
            Event("load", "MTE2", weight, "B", route="GM->L1"),
            Event("stage", "MTE1", weight, "B", ("load",), route="L1->L0B"),
            Event("mmad", "CUBE_"+mode, 2*m*n*k, "FLOP", ("stage",)),
            Event("store", "FixPipe", m*n, "elements", ("mmad",), route="L0C->GM")]


def grouped(rows, k, n, phase):
    if phase not in ("W13", "W2", "GroupedMatmul") or not rows:
        raise ValueError("invalid grouped projection")
    m = sum(integer(x) for x in rows)
    active = sum(x > 0 for x in rows)
    width = (2 if phase == "W13" else 1)*n
    wb = active*matrix_bytes(width, k, "MXFP4")
    events = [Event("groups", "Scalar", len(rows), "groups"), Event("cold", "HBM", wb, "B"),
              Event("weights", "MTE2", wb, "B", ("groups",), route="GM->L1"),
              Event("stage", "MTE1", wb, "B", ("weights",), route="L1->L0B"),
              Event("projection", "CUBE_MXFP4", 2*m*k*width, "FLOP", ("stage",)),
              Event("fix", "FixPipe", m*width, "elements", ("projection",),
                    route="L0C->UB" if phase == "W13" else "L0C->GM")]
    if phase == "W13":
        events += [Event("handoff", "SSBuffer", 1, "events", ("fix",), route="AIC->AIV:message"),
                   Event("gate", "VF/Exp/fp32", m*n, "elements", ("handoff",)),
                   Event("silu", "VF/Div/fp32", m*n, "elements", ("gate",)),
                   Event("up", "VF/Mul/fp32", m*n, "elements", ("silu",)),
                   Event("amax", "VF/ReduceMax/fp32", m*n, "elements", ("up",)),
                   Event("pack", "MXPack", m*n, "elements", ("amax",)),
                   Event("to_L1", "MTE3", matrix_bytes(m, n, "MXFP4"), "B", ("pack",), route="UB->L1")]
    return events


def attention(pairs, unique_rows, heads, dim, kv_bytes, *, paged=False, splits=1, queries=8):
    """pairs counts valid query-key pairs before expanding query heads."""
    for x in (pairs, unique_rows, heads, dim, kv_bytes, splits, queries):
        integer(x, 1)
    if unique_rows > pairs or pairs > unique_rows*queries:
        raise ValueError("invalid distinct KV union for per-query distinct keys")
    count = pairs*heads
    q = 2*count*dim
    events = [Event("cold_KV", "HBM", unique_rows*kv_bytes, "B"),
              Event("indices", "SIMT" if paged else "Scalar", pairs, "keys"),
              Event("kv", "MTE2", unique_rows*kv_bytes, "B", ("indices",)),
              Event("QK", "CUBE_BF16", q, "FLOP", ("kv",)),
              Event("to_UB", "FixPipe", count, "elements", ("QK",), route="L0C->UB"),
              Event("max", "VF/ReduceMax/fp32", count, "elements", ("to_UB",)),
              Event("exp", "VF/Exp/fp32", count, "elements", ("max",)),
              Event("sum", "VF/ReduceSum/fp32", count, "elements", ("exp",)),
              Event("to_L1", "MTE3", 2*count, "B", ("sum",), route="UB->L1"),
              Event("PV", "CUBE_BF16", q, "FLOP", ("to_L1",))]
    if splits > 1:
        events += [Event("partial", "LogicalGM", 2*queries*splits*heads*(dim+2)*4, "B", ("PV",)),
                   Event("combine", "VF/Mul/fp32", queries*splits*heads*dim, "elements", ("partial",))]
    return events


def communication(kind, backend, m=8, k=6144, n=6144, ranks=8):
    if backend not in ("CCU", "SHMEM") or kind not in (
            "AllGatherMatmul", "MatmulAllReduce", "Dispatch", "Combine"):
        raise ValueError("unsupported protocol")
    for x in (m, k, n, ranks):
        integer(x, 1)
    integer(ranks, 2)
    gather = kind == "AllGatherMatmul"
    if gather:
        tx = (ranks-1)*m*k*2
    elif kind == "MatmulAllReduce":
        tx, rem = divmod(2*(ranks-1)*m*n*2, ranks)
        if rem:
            raise ValueError("uneven RS/AG partition")
    else:
        tx = m*k*2  # m remote rows, no local traffic
    events = []
    if kind == "MatmulAllReduce":
        events.extend(dense(m, n, k))
    if kind == "Dispatch":
        events += [Event("histogram", "Scalar", m, "row_ids"),
                   Event("permute", "MTE2", tx, "B", ("histogram",), route="GM->UB")]
    if kind == "Combine":
        events.append(Event("owner_map", "Scalar", m, "row_ids"))
    after = (events[-1].name,) if events else ()
    if backend == "CCU":
        events += [Event("mission", "CCU", 1, "missions", after),
                   Event("comm_stage", "MemorySlice", tx, "B", ("mission",))]
    else:
        events += [Event("peer", "Scalar", ranks-1, "peers", after),
                   Event("comm_stage", "MTE3", tx, "B", ("peer",))]
    events.append(Event("send", "TX", tx, "B", (events[-1].name,)))
    if kind == "MatmulAllReduce":
        events.append(Event("reduce", "CCU_Reduce" if backend == "CCU" else "VF/Add/bf16",
                            tx//4, "elements", ("store",)))
    deps = ("send", "reduce") if kind == "MatmulAllReduce" else ("send",)
    events.append(Event("ready", "CCU" if backend == "CCU" else "quiet_signal", 1, "events", deps))
    if kind == "Combine":
        events += [Event("return_rows", "MTE2", tx, "B", ("ready",), route="GM->UB"),
                   Event("weight", "VF/Mul/fp32", m*k, "elements", ("return_rows",)),
                   Event("merge", "VF/Add/fp32", (m-1)*k, "elements", ("weight",))]
    if gather:
        events += dense(m*ranks, n, k)
        # A may wait for remote chunks while local B is prefetched.
        events[-2] = Event("mmad", "CUBE_BF16", 2*m*ranks*n*k, "FLOP", ("stage", "ready"))
    return events


# FP32, full-row barriers. Counts describe one fixed decomposition, not minimal
# semantics over all possible approximations or equivalent algorithms.
VECTOR = {
    "Add": "Add", "Cast": "Cast", "RMSNorm": "Mul ReduceSum Div Sqrt Div Mul",
    "AddRMSNorm": "Add Mul ReduceSum Div Sqrt Div Mul",
    "LayerNorm": "ReduceSum Div Sub Mul ReduceSum Div Sqrt Div Mul Add",
    "Softmax": "ReduceMax Sub Exp ReduceSum Div",
    "OnlineSoftmax": "ReduceMax Sub Exp ReduceSum Rescale",
    "SwiGLU": "Neg Exp Adds Div Mul", "GELU": "Mul Mul TanhApprox Mul",
    "Quant": "Abs ReduceMax Scale Mul CastInt8", "Dequant": "CastIn Mul",
    "MXQuant": "Abs ReduceMax Exponent MXPack", "ReduceSum": "ReduceSum",
    "ArgMax": "ReduceMax TieBreak", "TopK": "LocalTopK Merge", "Sort": "LocalSort Merge",
    "RoPE": "RotatePairs Mul Add", "Sampling": "ReduceMax Sub Exp ReduceSum RNG SelectK",
    "CrossEntropy": "ReduceMax Sub Exp ReduceSum Ln TargetGather",
    "CrossEntropyBackward": "Sub Mul", "AdamW": "Mul Add Sqrt Div Sub",
    "Permute": "PrefixSum Gather",
}
LIMITS = {
    "reduce": "归约轴长度、UB 多版本、单发归约和跨块合并",
    "gemm": "L0C 累加版本、L0A/B 分槽、L1 双缓冲与尾波",
    "sparse": "页表、128 B sector、DCache 和离散访问冲突",
    "cv": "L0C→UB 双缓冲、UB→L1 反压、BufferID 生命周期",
    "comm": "最热链路、分块 ready、epoch 和通信缓冲复用",
    "state": "状态分片、时间递推深度和历史窗口重排",
    "vf": "寄存器写回、UB 端口与 bank 冲突",
}


def vector_events(name, rows, width):
    """Charge a mandatory cold primary input only; extra operands are relaxed."""
    count = integer(rows, 1)*integer(width, 1)
    elem = 2 if name == "Dequant" else 4
    events = [Event("cold_X", "HBM", count*elem, "B"),
              Event("load", "MTE2", count*elem, "B", route="GM->UB")]
    # Independent of VF issue, a single contiguous VF must at least read X.
    # Counts are full VL (partial tail relaxed), per device before lane distribution.
    if name != "Permute":
        reads = count*elem//256
        writes = 0
        if name == "Add":
            reads *= 2
            writes = count*elem//256
        events.append(Event("ports", "UB_VL", reads+writes, "VL",
                            port_counts=(reads, writes, reads)))
    predecessor = "load"
    n = count
    for i, op in enumerate(VECTOR[name].split()):
        resource = {"Cast": "VF/Cast/fp32/fp16", "CastInt8": "VF/Cast/fp32/int8",
                    "CastIn": "VF/Cast/fp16/fp32"}.get(op, "VF/"+op+"/fp32")
        if op in ("Sub", "Mul", "Div", "Gather", "MXPack") and (
                op != "Div" or name in ("Softmax", "SwiGLU", "AdamW") or "Sqrt" in VECTOR[name].split()[:i]):
            n = count
        if op in ("Rescale", "TargetGather", "RNG", "SelectK", "TieBreak", "Merge"):
            n = rows
        if name == "MXQuant" and op == "Exponent":
            n = rows*ceil(Fraction(width, 32))
        events.append(Event(f"{i}_{op}", resource, n, "elements", (predecessor,)))
        predecessor = events[-1].name
        if op in ("ReduceSum", "ReduceMax"):
            n = rows
    return events


def catalog():
    examples = {}

    def put(name, events, limit, assumption):
        examples[name] = dict(events=events, tile_limit=LIMITS[limit], scope=assumption)

    for mode in MODES:
        put("Dense_"+mode, dense(8, 6144, 6144, mode), "gemm", "M8 N6144 K6144，权重冷读")
    for name in ("GroupedMatmul", "W13", "W2"):
        k, n = (4096, 6144) if name == "W2" else (6144, 4096)
        put(name, grouped((8, 4, 0, 2), k, n, name), "cv" if name == "W13" else "gemm",
            f"专家行数 [8,4,0,2]，MXFP4，K={k}，N={n}" +
            ("，双投影、SwiGLU 与组量化" if name == "W13" else ""))
    for kind in ("MatmulAllReduce", "AllGatherMatmul", "Dispatch", "Combine"):
        for backend in ("SHMEM", "CCU"):
            put(kind+"_"+backend, communication(kind, backend), "comm",
                "8 rank，M8 K=N6144，BF16，" + {"MatmulAllReduce":"分散归约再收集",
                "AllGatherMatmul":"收集后计算", "Dispatch":"重排并发送 8 行",
                "Combine":"互发 8 行，每端将收到的 8 行加权为一行"}[kind])
    for name, h, dim, kv in (("FlashAttention", 64, 128, 64*128*4), ("GQA", 64, 128, 8*128*4),
                              ("MLA", 64, 512, 528), ("PagedAttention", 64, 128, 8*128*4),
                              ("SFA", 64, 512, 528)):
        paged = name in ("PagedAttention", "SFA")
        put(name, attention(8*2048, 2048, h, dim, kv, paged=paged, splits=4 if name == "SFA" else 1),
            "sparse" if paged else "cv", f"8 查询共享 2048 个冷 KV 行，每行 {kv} B，BF16 QK/PV")
    put("LightningIndexer", [Event("keys", "HBM", 2240*132, "B"),
        Event("dot", "CUBE_FP8", 2240*65536, "FLOP"),
        Event("weight", "VF/Mul/fp32", 8*32*2240, "elements", ("dot",)),
        Event("topk", "SelectK", 8*2240, "scores", ("weight",))], "sparse", "2240 个 pool key，W8")
    for name, state, steps in (("KDA", 64*128*128, 8), ("Mamba", 6144*16, 8), ("Conv1D", 6144*3, 8)):
        events = [Event("seed", "HBM", state*(2 if name == "Conv1D" else 4), "B")]
        for i in range(steps):
            events.append(Event(f"update{i}", "VF/Mul/fp32", state, "elements", (events[-1].name,)))
        put(name, events, "state", f"顺序实现，每步至少一次 {state} 元素乘法，冷 seed，无整状态写回")
    for name, seq in VECTOR.items():
        category = "reduce" if "Reduce" in seq or name in ("TopK", "Sort") else "vf"
        put(name, vector_events(name, 8, 4096), category, "8×4096，主输入冷读，固定 VF 分解，未知指令不定价")
    size = 8*4096*4
    put("Transpose", [Event("cold_X","HBM",size,"B"),
                      Event("reorder","NDDMA",size,"B",route="GM->UB:ND"),
                      Event("store","MTE3",size,"B",("reorder",),route="UB->GM")],
        "sparse", "8×4096 FP32，冷输入，规则重排读，逻辑 GM 输出")
    for name in ("Embedding", "Scatter", "KVCacheUpdate"):
        events = [Event("address", "SIMT", 8, "slots"),
                  Event("read", "NDDMA" if name == "KVCacheUpdate" else "MTE2",
                        8*512, "B", ("address",), route="GM->UB:ND" if name == "KVCacheUpdate" else "GM->UB"),
                  Event("publish", "MTE3", 8*512, "B", ("read",), route="UB->GM"),
                  Event("cold_or_flush", "HBM", 8*512, "B")]
        put(name, events, "sparse", "8 个互异行，512 B/行，Embedding 冷读或更新强制写回，NDDMA 仅重排读")
    return examples


def evaluate_catalog(registry):
    examples = catalog()
    for row in examples.values():
        row["bounds"] = {}
        for key in ("DT32", "PR32"):
            row["bounds"][key] = solve(registry[key], row["events"], tx_gbs=350 if key == "DT32" else None)
    return examples


def workloads(registry):
    result = []
    for label, m in (("Decode", 1), ("Verify W8", 8), ("Verify gathered", 64),
                     ("Prefill", 128), ("Prefill", 256), ("Prefill", 512), ("Prefill", 2048)):
        events = dense(m, 6144, 6144, external_io=True)
        bounds = {key: solve(sku, events) for key, sku in registry.items()}
        result.append(dict(workload=label, m=m, n=6144, k=6144, HBM_B=events[0].quantity,
                           FLOP=events[3].quantity, intensity=Fraction(events[3].quantity, events[0].quantity),
                           times_us={key: r["lower_ns"]/1000 for key, r in bounds.items()},
                           resources_ns={key: r["resources_ns"] for key, r in bounds.items()},
                           dominant={key: [d for d in r["dominant"] if d != "critical_path"]
                                     for key, r in bounds.items()}))
    return result
