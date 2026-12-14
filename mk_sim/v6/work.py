"""Per-worker geometry derived only from tensor metadata and input lengths."""
from math import ceil
from .ir import TileWork


def partition(size, parts, index):
    if parts < 1 or not 0 <= index < parts or size < 0:
        raise ValueError("invalid tile extent")
    return size // parts + int(index < size % parts)


def matrix_tile(mnk, axis, parts, index):
    dims = list(mnk)
    dim = ("M", "N", "K").index(axis)
    dims[dim] = partition(dims[dim], parts, index)
    return TileWork(*dims, early_return=not all(dims), wave=index // 32)


def matrix_geometry(op):
    if op.gemm_mnk:
        return op.gemm_mnk
    x, w = op.input_shapes[:2]
    if op.split_axis == "K":
        return x[0], w[0], w[1]
    if len(w) == 3:
        return x[0], w[0]*w[2], w[1]
    return x[0], w[0], x[-1]


def local_topk(op, index, lengths):
    rows, capacity = op.input_shapes[0]
    splits, out_rows, _, k = op.output_shapes[0]
    if (rows != out_rows or len(lengths) != rows or capacity % splits
            or not 0 <= index < rows*splits):
        raise ValueError("invalid LI split metadata")
    width = capacity // splits
    active = min(capacity, max(0, lengths[index % rows]))
    valid = min(width, max(0, active - index // rows * width))
    return TileWork(keys=valid, early_return=active < k or valid == 0, wave=index // 64)


def li_class(work):
    if work.early_return:
        return "skip_reuse" if work.wave else "skip_first"
    return "select"


def li_lengths(op, context, supplied=None):
    # The native LI pool is populated per complete group of four tokens.
    return supplied if supplied is not None else (context // 4,) * op.input_shapes[0][0]


def cube_time(work, rate):
    # A lower bound on useful work. Do not charge padded rows to exact micro anchors.
    return 2 * work.m * work.n * work.k / rate


def sparse_stages(geometry, workers, boundary, gather_per_byte):
    """One sequence row/head group per worker or a split of its key axis.
    128 keys per stage (register_kv_quant_sparse_flash_attention.cpp).
    The two vector sides share gather and softmax. Both matrix phases share Cube.
    """
    rows, heads, qk, value, keys, stride = geometry
    splits = max(1, workers // rows)
    blocks = ceil(keys / splits)
    stages = []
    for start in range(0, blocks, 128):
        n = min(128, blocks - start)
        gather = n * stride * gather_per_byte
        score = 2 * heads * qk * n / boundary["cube_bf16_flops_per_core_us"]
        softmax = 5 * heads * n / (2 * boundary["vector_effective_flops_per_core_us"])
        pv = 2 * heads * value * n / boundary["cube_bf16_flops_per_core_us"]
        stages.append((gather, score, softmax, pv))
    return tuple(stages)


def sparse_pipeline(stages, read_us):
    """Stream blocks from GM. Overlap the next gather with the current Cube work."""
    cube = vector = 0.0
    for i, (gather, score, softmax, pv) in enumerate(stages):
        ready = read_us * (i+1) / len(stages)
        gather_end = max(vector, ready) + gather
        qk_end = max(cube, gather_end) + score
        vector = qk_end + softmax
        cube = vector + pv
    return cube
