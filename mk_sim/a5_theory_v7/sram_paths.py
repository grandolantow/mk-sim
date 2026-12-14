"""Fixed-plan legality. Each interval is [acquire, release) on an ordered event timeline."""
from dataclasses import dataclass

from .evidence import KIB, integer

A5_KIB = dict(L1=512, L0A=64, L0B=64, L0C=256, UB=248, BT=4, FB0=4, FB1=2)
OLD_KIB = dict(L1=512, L0A=64, L0B=64, L0C=128, UB=192, BT=1)
UB_PHYSICAL = 256*KIB
DCACHES = (32, 64, 128)
PATHS = {"GM->L1": "MTE2", "GM->UB": "MTE2", "UB->GM": "MTE3", "L1->L0A": "MTE1",
         "L1->L0B": "MTE1", "L0C->GM": "FixPipe", "L1->BT": "MTE1", "UB->Reg": "VLD",
         "Reg->UB": "VST"}
CV = {"L0C->UB": "FixPipe", "UB->L1": "MTE3", "L1->UB": "MTE1",
      "GM->UB:ND": "NDDMA", "GM->DCache": "SIMT", "DCache->GM": "SIMT",
      "AIC->AIV:message": "SSBuffer", "AIV->AIC:message": "SSBuffer"}


def path(sku, route, mode=None):
    sku.validate()
    if mode and not sku.supports(mode):
        raise ValueError(f"unsupported native mode {mode}")
    routes = PATHS | CV if sku.a5 else {k: v for k, v in PATHS.items() if "Reg" not in k}
    if route not in routes:
        raise ValueError(f"illegal or unverified {route} on {sku.arch}")
    return routes[route]


def simt_registers(threads):
    if integer(threads, 1) > 2048:
        raise ValueError("thread block too large")
    return next(r for n, r in ((256, 127), (512, 64), (1024, 32), (2048, 16)) if threads <= n)


def budget(sku, level, dcache_kib=0):
    sku.validate()
    if integer(dcache_kib) and (not sku.a5 or level != "UB" or dcache_kib not in DCACHES):
        raise ValueError("illegal SIMT cache partition")
    limits = A5_KIB if sku.a5 else OLD_KIB
    if level == "SSBuffer" and sku.a5:
        return None  # message path confirmed, reported 256 KiB is not a proven limit
    if level not in limits:
        raise ValueError("unknown memory level")
    return (limits[level] - dcache_kib)*KIB


@dataclass(frozen=True)
class Buffer:
    level: str
    core: int
    buffer_id: str
    start: int
    end: int
    size: int
    offset: int = 0
    alignment: int = 32
    last_consumer: int | None = None


def validate(sku, buffers, *, dcache=None, simt_cores=()):
    caches = dict(dcache or {})
    for c in simt_cores:
        caches.setdefault(c, 32)
    for core, kib in caches.items():
        if integer(core) >= (sku.aiv or 0) or integer(kib, 1) not in DCACHES:
            raise ValueError("invalid SIMT core/cache")
        budget(sku, "UB", kib)
    domains = {}
    for b in buffers:
        limit = sku.aiv if b.level == "UB" else sku.aic
        if integer(b.core) >= (limit if limit is not None else 1):
            raise ValueError("unavailable core")
        if (not b.buffer_id or integer(b.end) <= integer(b.start) or
                integer(b.offset) % integer(b.alignment, 1) or
                (b.last_consumer is not None and not b.start <= integer(b.last_consumer) < b.end)):
            raise ValueError("invalid acquire, consumer, release or alignment")
        size = -(-integer(b.size, 1)//b.alignment)*b.alignment
        cap = budget(sku, b.level, caches.get(b.core, 0) if b.level == "UB" else 0)
        high = b.offset + size
        if cap is not None and high > cap:
            raise ValueError(f"{b.level} end {high} exceeds {cap}")
        domain = domains.setdefault((b.level, b.core), [])
        for other, upper in domain:
            if b.start < other.end and other.start < b.end:
                if b.buffer_id == other.buffer_id or (other.offset < high and b.offset < upper):
                    raise ValueError("live address collision or BufferID reacquired before release")
        domain.append((b, high))
    summary = {}
    for (level, core), items in domains.items():
        cap = budget(sku, level, caches.get(core, 0) if level == "UB" else 0)
        peak = max(sum(h-b.offset for b, h in items if b.start <= t < b.end)
                   for t in (b.start for b, _ in items))
        high = max(h for _, h in items)
        summary[f"{level}/{core}"] = dict(usable_B=cap, peak_live_B=peak, high_water_B=high,
                                        margin_B=cap-high if cap is not None else None,
                                        status="VALID" if cap is not None else "SYMBOLIC_ONLY")
    return summary


def k12_bytes(native_rows=0):
    if integer(native_rows) > 16:
        raise ValueError("K12 native_rows > 16")
    return 156032 + (3*128*(2*native_rows+4) if native_rows else 0)


def cases(registry):
    dt = registry["DT32"]
    plans = {}
    for name, level, size in (("W13_K1", "UB", 204288), ("K12_SD", "UB", k12_bytes()),
                              ("K12_DS16", "UB", k12_bytes(16)), ("K17", "L0C", 2*64*352*4)):
        plans[name] = validate(dt, [Buffer(level, 0, name, 0, 1, size)])[level+"/0"]
    a3 = budget(registry["A3"], "L0C")
    plans["K17_A3"] = dict(usable_B=a3, high_water_B=plans["K17"]["high_water_B"],
                           status="INFEASIBLE_PLAN" if plans["K17"]["high_water_B"] > a3 else "VALID")
    return dict(plans=plans, physical_ub_B=UB_PHYSICAL, A5_KiB=A5_KIB, DAV_2201_KiB=OLD_KIB,
                dcache_to_user_B={str(k): budget(dt, "UB", k) for k in DCACHES},
                simt_rf_B=128*KIB, schedulers=4, warp_threads=32,
                threads_to_regs={str(n): simt_registers(n) for n in (256, 512, 1024, 2048)},
                ports=PATHS | CV, SSBuffer=dict(reported_KiB=256, grade="E", capacity_B=None),
                bank=dict(banks=16, subbanks=64, groups=8, block_B=32,
                          mapping=None, penalty=None, grade="I"), sources=["INI", "PR", "351x", "SIMT"])
