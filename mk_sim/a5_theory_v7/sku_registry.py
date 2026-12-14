"""The numbers on the product sheet are kept separate from clock scenarios."""
from dataclasses import dataclass
from fractions import Fraction
import json

from .evidence import Capacity, CONFIG, GIGA, SKU, TERA, integer

MODES = ("BF16", "FP16", "FP8", "MXFP8", "MXFP4", "TF32", "FP32_HF32_ENABLED", "FP32_STRICT")
WIDTH = {"BF16": 2, "FP16": 2, "FP8": 1, "MXFP8": Fraction(33, 32),
         "MXFP4": Fraction(17, 32), "TF32": 4, "FP32_HF32_ENABLED": 4, "FP32_STRICT": 4}
UNKNOWN = ("MTE1", "MTE2", "MTE3", "FixPipe", "Scalar", "CCU", "L2_READ", "L2_WRITE",
           "L2_LATENCY", "NDDMA", "SIMT", "BANK", "SSBuffer", "BufferID", "ICache", "SDMA")
# Official integer labels, not exact ceilings. Order: BF16, FP8, MXFP4, TF32, V16, V32.
LABELS = {36: (486, 973, 1946, 243, 60, 30), 32: (432, 865, 1730, 216, 54, 27),
          28: (378, 756, 1513, 189, 47, 23)}


@dataclass(frozen=True)
class HardwareSKU:
    key: str
    name: str
    arch: str
    aic: int | None
    aiv: int | None
    clock_mhz: int | None
    memory_gb_options: tuple[int, ...]
    memory_type: str
    l2_mib: int
    hbm_gbs: int
    logical_domains: int
    source: str
    config_fp16_t: int | None = None
    vector16_t: int | None = None

    @property
    def a5(self):
        return self.arch == "DAV_3510"

    def validate(self):
        if self != REGISTRY.get(self.key):
            raise ValueError("SKU configuration differs from registered geometry")
        return self

    def supports(self, mode):
        if mode not in MODES:
            raise ValueError(f"unknown MMAD mode {mode}")
        return self.a5 or mode not in ("MXFP4", "MXFP8", "FP8")

    def rate(self, resource):
        self.validate()
        value, source = None, self.source
        condition = "listed product bandwidth as SI upper ceiling" if self.a5 else "llm-sim scenario per logical domain"
        grade = "W" if self.a5 else "A"
        unit = "FLOP/s"
        if resource == "HBM":
            value, unit = self.hbm_gbs * GIGA, "B/s"
        elif resource.startswith("CUBE_"):
            mode = resource[5:]
            if not self.supports(mode):
                raise ValueError(f"no native {mode} on {self.arch}")
            multiplier = {"BF16": 1, "FP16": 1, "FP8": 2, "MXFP8": 2,
                          "MXFP4": 4, "TF32": Fraction(1, 2)}.get(mode)
            if multiplier and (self.a5 or mode in ("BF16", "FP16")):
                if self.config_fp16_t is not None:
                    value = self.config_fp16_t * TERA
                    condition += ", FP16 used as BF16 proxy"
                else:
                    value = Fraction(self.aic * 16**3 * 2 * self.clock_mhz * 10**6) * multiplier
                    condition = "configured clock as ceiling, direct MMAD and precision multiplier"
                    source += "; geometry"
                grade = "A"
        elif resource in ("VECTOR_FP16", "VECTOR_FP32"):
            grade = "A"
            if self.a5:
                value = self.aiv * 128 * 2 * 2 * self.clock_mhz * 10**6
                if resource == "VECTOR_FP32":
                    value //= 2
                condition = "dual issue FMA only, configured clock as ceiling"
            elif resource == "VECTOR_FP16":
                value = (self.vector16_t * TERA if self.vector16_t else
                         self.aiv * 128 * 2 * self.clock_mhz * 10**6)
                condition = "legacy Vector FP16 scenario"
        elif resource in UNKNOWN:
            unit = "unknown"
        else:
            raise ValueError(f"no registered resource {resource}")
        if value is None:
            return Capacity(self.key, resource, None, unit, "U", source, "UNKNOWN")
        return Capacity(self.key, resource, value, unit, grade, source, condition=condition)

    def peak(self, resource):
        cap = self.rate(resource)
        return cap.rate(SKU, self.key, resource, cap.unit)

    def validate_peak(self, resource, value, pool="Cube"):
        if (pool != "Cube" or not resource.startswith("CUBE_") or
                type(value) not in (int, Fraction) or self.peak(resource) != value):
            raise ValueError("inconsistent SKU or mixed issue pool")

    def metrics(self):
        rates = {}
        for mode in MODES:
            if self.supports(mode):
                rates["CUBE_" + mode] = self.rate("CUBE_" + mode)
        for name in ("HBM", "VECTOR_FP16", "VECTOR_FP32", *UNKNOWN):
            rates[name] = self.rate(name)
        ridges = {r: self.peak(r) / self.peak("HBM") for r, cap in rates.items()
                  if cap.unit == "FLOP/s" and cap.amount_si}
        return dict(hardware=self, paper_labels_T=LABELS.get(self.aic) if self.a5 else None,
                    rates=rates, ridge_flop_per_B=ridges,
                    weight_only_critical_M={m: ridges["CUBE_" + m] * WIDTH[m] / 2
                                            for m in MODES if "CUBE_" + m in ridges},
                    unsupported_modes=[m for m in MODES if not self.supports(m)],
                    ideal_balanced_all_domains=dict(
                        bf16_tflops=self.peak("CUBE_BF16") * self.logical_domains / TERA,
                        hbm_gbs=self.hbm_gbs * self.logical_domains))


def _register():
    result = {}
    for model, count in (("DT", 36), ("DT", 32), ("DT", 28), ("PR", 32), ("PR", 28)):
        dt = model == "DT"
        key = model + str(count)
        form = "" if dt else (" Server 9589" if count == 32 else " PCIe 957b")
        result[key] = HardwareSKU(key, "Ascend950" + model + form, "DAV_3510", count, count*2,
                                  1650, (144, 96) if dt else (count*4,),
                                  "HiZQ 2.0" if dt else "HiBL 1.0", 128 if dt else count*4,
                                  4000 if dt else count*50, 1, "W950; INI; HBM")
    for key, name, filename, f16 in (
        ("A3", "Ascend910C A3 POD", "A3-POD-8P.json", 376),
        ("800I-A3", "800I A3", "800I-A3-16P.json", 280),
        ("800I-A2", "800I A2", "800I-A2-8P.json", 376),
    ):
        cfg = json.loads((CONFIG / filename).read_bytes(), parse_float=Fraction)
        if (cfg["cube_fp16"], cfg["mem_bw"], cfg["dies"], cfg["mem_size"], cfg["l2_cache"],
                cfg["vector_fp16"]) != (f16, Fraction(8, 5), 2 if "A3" in key else 1,
                                        64, 192, 31 if "A3" in key else 23):
            raise ValueError(f"review changed scenario {filename}")
        result[key] = HardwareSKU(key, name, "DAV_2201", None, None, None, (64,), "HBM", 192,
                                  1600, cfg["dies"], filename, f16, cfg["vector_fp16"])
    result["A2"] = HardwareSKU("A2", "Ascend910B2", "DAV_2201", 24, 48, 1800, (64,), "HBM",
                               192, 1600, 1, "INI; geometry; 800I-A2-8P.json bandwidth scenario")
    return result


REGISTRY = _register()


def link(sku, gbs):
    sku.validate()
    if sku.key != "DT32" or integer(gbs, 1) not in (350, 400):
        raise ValueError("no matching deployment topology")
    return Capacity(sku.key, "TX", gbs * GIGA, "B/s", "A", "A5-POD-DT-8P.json:13-14",
                    condition=f"8P directional {gbs} GB/s scenario", scope="rank/TX")
