"""Source geometry of the 32-worker grouped W13 and W2 kernels."""

from math import ceil


def routed_lanes(op, rows):
    workers = op.tiling[0]
    if workers != 32 or any(n < 0 for n in rows):
        raise ValueError("invalid grouped W13/W2 routing geometry")
    if "w2_mxfp4" in op.name:
        # Source: glm53_10t_w2_mxfp4_v2.cpp, ProjectExpert and W2_IMPL.
        return tuple(tuple((expert, shard, min(block, nr-first))
                           for expert, nr in enumerate(rows) if nr
                           for block in (16 if nr <= 16 else 32 if nr <= 32 else 64,)
                           for first in range(0, nr, block)) for shard in range(workers))
    # Source: w13_cube_ub_v2_tiling.h and WorkSchedule::Load/PickChunkRows.
    if "_k1_" in op.name:
        strips, chunk = 8, 64
    else:
        strips = 4
        capacity = workers // strips

        def chunks(cap):
            return sum(ceil(n/cap) for n in rows)

        chunk = 16 if chunks(16) <= capacity else 32
        if chunks(32) > capacity:
            chunk = next((c for c in range(33, 65) if chunks(c) <= capacity), 64)
        elif sum(n > 0 for n in rows) <= 4:
            chunk = next(c for c in range(8, chunk+1) if chunks(c) <= capacity)
    tasks = tuple((expert, strip, min(chunk, nr-first))
                  for expert, nr in enumerate(rows)
                  for first in range(0, nr, chunk)
                  for strip in range(strips))
    return tuple(tasks[lane::workers] for lane in range(workers))


def routed_floor(op, work, boundary):
    w13 = "w13" in op.name
    strip_n = (1024 if "_k1_" in op.name else 2048) if w13 else 192
    k = 2*op.input_shapes[0][-1]  # MXFP4 codes are packed two per byte.
    rows = sum(n for _, _, n in work)
    cube = 2*rows*strip_n*k/boundary["cube_fp4_flops_per_core_us"]
    if not w13:
        return cube, 0.0
    # Consume FP32 gate and up partials from UB, one half of M per paired AIV.
    aiv_rows = sum(ceil(n/2) for _, _, n in work)
    side = 4*aiv_rows*strip_n/boundary["w13_vector_ub_bytes_per_aiv_us"]
    return cube, side
