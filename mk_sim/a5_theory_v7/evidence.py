"""Evidence admission, exact units and reproducible output."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, is_dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OPS = Path(os.environ.get("CANNBOT_OPS_ROOT",
                         str(ROOT / "ops")))
EST = OPS / "ops-theoretical-performance-estimation"
CONFIG = ROOT / "simulator/llm-sim/config/hardware"
ARCHIVE = ROOT / "outputs/mk-sim-v6-archive-20261211/track1_a5_theory_v6.json"
NS, GIGA, TERA, KIB = 10**9, 10**9, 10**12, 1024
GRADES = dict(W="official specification", I="INI transcription", D="device configuration",
              S="source or static graph", A="explicit scenario", M="measurement",
              E="empirical assumption", U="unknown")
HARD, PATH, SKU = "L_hard_spec", "L_arch_path", "L_sku_param"
# Device observations describe configurations, never an upper clock by themselves.
ALLOWED = {HARD: {"W", "I"}, PATH: {"W", "I", "S"}, SKU: {"W", "I", "S", "A"}}
WHITEPAPER = ("https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/"
              "%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf")
SOURCES = {
    "W950": WHITEPAPER + " tables 3-1, 4-2; sections 4.1, 4.3, 4.6.4",
    "HBM": "https://www.huawei.com/cn/news/2025/9/hc-xu-keynote-speech",
    "SIMT": "https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_10_10052.html",
    "351x": "CANN 9.0.0-beta2 Ascend C 算子开发指南 §2.6.2.4 pp.155-156",
    "ports": "https://asc.gitcode.com/api/appendix/reg_vector_compute_interface_instruction_single_dual_issue_summary.html",
    "ISA": "https://asc.gitcode.com/api/appendix/reg_vector_compute_interface_theoretical_perf_summary.html",
    "MX": "https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/ascendcopapi/docs/en/api/SIMD-API/basic_api/cube_compute_ISASI/mmad_compute/MmadMx.md",
    "INI": "npu-arch/references/npu-hardware-params.md:82-124,197-206",
    "geometry": "npu-arch/references/npu-arch-guide.md:100-168",
    "PR": "ops-theoretical-performance-estimation/references/hardware/ascend950pr.json:19-48,89-216",
}


def integer(n, minimum=0):
    if type(n) is not int or n < minimum:
        raise ValueError(f"expected integer >= {minimum}, got {n!r}")
    return n


def exact(n):
    if type(n) not in (int, Fraction, str):
        raise ValueError("exact integer, decimal string or Fraction required")
    return Fraction(n)


def fmt(n, places=6):
    n = exact(n)
    with localcontext() as ctx:
        ctx.prec = 60
        return f"{Decimal(n.numerator) / Decimal(n.denominator):.{places}f}"


def encode(value):
    if isinstance(value, Fraction):
        return {"numerator": value.numerator, "denominator": value.denominator,
                "decimal": fmt(value, 15)}
    if is_dataclass(value):
        return asdict(value)
    raise TypeError(type(value))


def canonical(obj):
    return json.dumps(obj, default=encode, sort_keys=True, ensure_ascii=False,
                      allow_nan=False, separators=(",", ":")).encode("utf-8")


def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class Capacity:
    sku: str
    resource: str
    amount_si: int | Fraction | None
    unit: str
    grade: str
    source: str
    kind: str = "DECLARED_UPPER"
    condition: str = ""
    scope: str = "logical_device"

    def __post_init__(self):
        if self.grade not in GRADES or not self.source or not self.scope:
            raise ValueError("missing provenance or invalid grade")
        if self.amount_si is not None and (type(self.amount_si) not in (int, Fraction)
                                           or self.amount_si <= 0):
            raise ValueError("positive exact capacity required")

    def rate(self, proof_class, sku, resource, unit):
        if (sku, resource, unit) != (self.sku, self.resource, self.unit):
            raise ValueError("SKU, resource or unit mismatch")
        if self.grade == "U" and self.amount_si is None:
            return None
        if self.grade not in ALLOWED[proof_class]:
            raise ValueError(f"forbidden evidence {self.grade} for {proof_class}")
        if self.kind == "DECLARED_UPPER":
            if proof_class != SKU or not self.condition:
                raise ValueError("scenario needs explicit assumptions")
        elif self.kind != "PROVEN_UPPER" or self.grade == "A":
            raise ValueError("not a proven ceiling")
        if self.amount_si is None:
            raise ValueError("missing capacity")
        return Fraction(self.amount_si)
