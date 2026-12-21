"""950DT physical quantities. SI TB/s, ms, and physical bytes including MX scales."""
from dataclasses import dataclass
from math import ceil, isfinite
from typing import Sequence

from mk_sim.a5_resource_theory import DECLARED_PEAKS, build_c8_resource_ledger, build_kda_resource_ledger
from mk_sim.micro_roofline.roofline import MicroHardwareSpec
from .schema import HardwareProfileV5

K8_PANELS = ((59, 24576, 6144), (59, 6144, 8192), (19, 6144, 16384))
K8_BYTES = sum(count * n * k * 33 // 32 for count, n, k in K8_PANELS)
W13_BYTES = 8192 * 6144 * 17 // 32
W2_BYTES = 6144 * 4096 * 17 // 32


def classify_op(family: str) -> str:
    if family.startswith(("W13", "W2", "SwiGLU", "MXQuant", "Router")):
        return "moe"
    if family.startswith(("SFA", "Indexer", "KDA")):
        return "attention"
    if family.startswith(("Combine", "Receive", "Send", "Inbox", "Routes", "Sync", "Counter")):
        return "sync"
    return "dense"


def cold_weight_ms(weight_bytes: float, hw: HardwareProfileV5, *, resident: float = 0.) -> float:
    """A warm byte sees the measured L2 speedup. Never discount compulsory misses."""
    if not isfinite(weight_bytes) or weight_bytes < 0 or not 0 <= resident <= 1:
        raise ValueError("invalid byte count or resident fraction")
    return weight_bytes * (1 - resident + resident / hw.c_eff_l2_ratio) / (hw.cold_bw_tbs * 1e9)


def roofline_ms(hw: HardwareProfileV5, weight_bytes: float, flops: float, peak_tflops: float,
                *, resident: float = 0., sync_us: float = 0.) -> float:
    if (not all(map(isfinite, (flops, peak_tflops, sync_us)))
            or flops < 0 or peak_tflops <= 0 or sync_us < 0):
        raise ValueError("invalid work or service rate")
    return max(cold_weight_ms(weight_bytes, hw, resident=resident),
               flops / (peak_tflops * 1e9), hw.t_issue_us / 1000) + sync_us / 1000


@dataclass(frozen=True)
class StripWork:
    experts: int
    chunks: int
    active_strips: int
    waves: int
    lane_items: tuple[int, ...]


def strip_work(rows: Sequence[int], strips_per_chunk: int = 8, n_cores: int = 32,
               rotation: int = 0) -> StripWork:
    if n_cores <= 0 or strips_per_chunk <= 0 or any(type(x) is not int or x < 0 for x in rows):
        raise ValueError("invalid M128 work")
    chunks = sum((x + 127) // 128 for x in rows)
    strips = chunks * strips_per_chunk
    full, tail = divmod(strips, n_cores)
    lanes = tuple(full + ((i + rotation) % n_cores < tail) for i in range(n_cores))
    return StripWork(sum(x > 0 for x in rows), chunks, strips, ceil(strips / n_cores), lanes)


def moe_service_ms(rows: Sequence[int], hw: HardwareProfileV5, *, w13: bool) -> float:
    """One scan per M128 chunk. A partial wave cannot exceed its active AIC ports."""
    work = strip_work(rows, 8 if w13 else 32)
    size = W13_BYTES if w13 else W2_BYTES
    strips = 8 if w13 else 32
    full, rem = divmod(work.active_strips, 32)
    transfer = cold_weight_ms(full * 32 * size / strips, hw)
    if rem:
        # 140 GB/s per AIC (Ascend950DTProfile.hbm_single_core_gbs).
        transfer += max(cold_weight_ms(rem * size / strips, hw), size / strips / 140e6)
    flops = 2 * sum(rows) * 6144 * (8192 if w13 else 4096)
    return max(transfer, flops / 1949.696e9, hw.t_issue_us / 1000)


def s0_startup_us(hw: HardwareProfileV5) -> float:
    """First recurrent head's FP32 seed DMA latency plus one issue."""
    return hw.t_issue_us + cold_weight_ms(128 * 128 * 4, hw) * 1000


def kda_wave_work() -> tuple[int, int]:
    """One W8 request, 64 head tiles. S0 writes factors, not full state replay."""
    ledger = build_kda_resource_ledger(layers=1, cold_seed=True)
    tokens, heads, dim, taps = 8, 64, 128, 4
    channels = 3 * heads * dim
    # Direct-conv reads BF16 QKV, three history rows and depthwise weights.
    inputs = (tokens + taps - 1 + taps) * channels * 2
    outputs = (ledger["factors_logical_write_bytes"] + ledger["conv_tail_logical_write_bytes"]
               + tokens * heads * dim * (2 + 1) + tokens * heads * (dim // 32))
    # State decay, K prediction, rank-one update, Q projection. MAC = 2 FLOPs.
    recurrent = tokens * heads * dim**2 * (1 + 2 + 2 + 2)
    conv = tokens * channels * taps * 2
    return ledger["seed_read_payload_bytes"] + inputs + outputs, recurrent + conv


def kda_steady_us(hw: HardwareProfileV5) -> float:
    traffic, flops = kda_wave_work()
    # Seed and history must arrive before the first recurrent update. Only
    # token traffic overlaps the recurrence. MX output follows the last row.
    pre = 64 * 128 * 128 * 4 + (3 + 4) * 24576 * 2
    post = 8 * 64 * (128 + 128 // 32)
    token_io = (traffic - pre - post) / 8
    # Eight dependent rows: first row fills the pipeline, last row drains it.
    dma = cold_weight_ms(token_io, hw)
    compute = flops / 8 / (MicroHardwareSpec.vec_fp32_tflops * 1e9)
    pipeline = dma + compute + 7 * max(dma, compute)
    return max(hw.t_issue_us, 1000 * (cold_weight_ms(pre + post, hw) + pipeline))


def c8_work(m: int, hw: HardwareProfileV5) -> dict[str, tuple[int, int, float]]:
    """Logical GM bytes, FLOPs and service ms per step, no empirical cache credits.

    W8 shares one pool scan across eight index queries. Split4 writes four
    partials and the combine path reads them before writing the BF16 result.
    """
    if m not in (8, 16, 24, 32):
        raise ValueError("expected one to four W8 requests")
    ledger = build_c8_resource_ledger()
    panels = m // 8
    layers, pool = ledger["layers"], ledger["li_pool_rows"]
    queries = layers * m
    # glm53_10t_li_m8_shared: 16 score shards, local TopK, merge, expand.
    # A shard with no live keys exits; each live one emits 512 I32 pairs.
    shard_width = max(512, ceil(pool / (16 * 128)) * 128)
    pairs_bytes = queries * ceil(pool / shard_width) * 512 * 2 * 4
    score_bytes = (panels * ledger["li_pool_logical_unique_bytes"]
                   + queries * (32 * (128 + 4 + 2) + pool * 4))
    local_bytes = queries * pool * 4 + pairs_bytes
    merge_bytes = pairs_bytes + queries * 512 * 4
    expand_bytes = queries * (512 + 2056) * 4
    li_bytes = score_bytes + local_bytes + merge_bytes + expand_bytes
    li_flops = queries * pool * 2 * 32 * 128
    # 2048 selected keys plus the unpooled causal suffix, up to 2056.
    pairs = layers * panels * sum(2048 + t for t in range(1, 9))
    partial = panels * ledger["partial_logical_gm_rw_bytes"] // 2
    combine_bytes = partial + queries * 64 * 512 * 2
    split_bytes = pairs * (528 + 4) + queries * 64 * 512 * 2 + partial
    sfa_bytes = split_bytes + combine_bytes
    sfa_flops = pairs * 4 * 64 * 512

    def service(traffic, flops=0, dtype="FP8", waves=1):
        # Use the existing SKU instruction ceilings, never fitted throughput.
        return max(cold_weight_ms(traffic, hw), flops * 1000 / DECLARED_PEAKS[dtype],
                   layers * panels * waves * hw.t_issue_us / 1000)

    # One W8 panel at a time. 128 scheduled local TopK tiles on 64 AIV.
    li_ms = (service(score_bytes, li_flops) + service(local_bytes, waves=2)
             + service(merge_bytes) + service(expand_bytes))
    sfa_ms = service(split_bytes, sfa_flops, "BF16") + service(combine_bytes)
    return {"Indexer_C8_LI": (li_bytes, li_flops, li_ms),
            "SFA": (sfa_bytes, sfa_flops, sfa_ms)}


def s0_waves_us(active: int, steady_us: float, hw: HardwareProfileV5, *,
                stripped: bool = False) -> tuple[float, ...]:
    """Both idle implementations share the issue floor until independently resolved."""
    if type(active) is not int or not 0 <= active <= 4 or not isfinite(steady_us) or steady_us < 0:
        raise ValueError("invalid S0 wave geometry")
    return tuple(max(hw.t_issue_us, steady_us) + (s0_startup_us(hw) if i == 0 else 0.)
                 if i < active else hw.t_issue_us for i in range(4))
