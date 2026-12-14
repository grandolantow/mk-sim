"""Whitelist only documented Regbase rows. No efficiency, launch or fitted overlap."""
import csv
import json
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

from .evidence import EST, integer, sha

DATABASE = EST / "references/vector_instruction_types.json"
FIXTURE = EST / "tests/offline/fixtures/asc_devkit_instruction_rates.csv"


@dataclass(frozen=True)
class Rate:
    elements_per_cycle: Fraction
    slots: int
    width_B: Fraction
    source: str = "ISA + ports"

    def cycles(self, elements, cores):
        return Fraction(integer(elements), integer(cores, 1)*self.slots) / self.elements_per_cycle


def _resolve(db, op, src, dst):
    entry = db["instructions"][op]
    if "documented_performance_pairs" in entry:
        if f"{src}->{dst}" not in entry["documented_performance_pairs"]:
            raise ValueError("undocumented conversion")
    elif src not in entry["documented_performance_dtypes"]:
        raise ValueError("undocumented dtype")
    override = entry.get("dtype_execution_models", {}).get(src, {})
    model = override.get("default_execution_model", entry["default_execution_model"])
    if op == "Cast":
        for cond in entry["conditional_execution_models"]:
            fields = cond["when_field_equals"]
            if src in fields["src_dtype"] and dst in fields["dst_dtype"]:
                model = cond["default_execution_model"]
                break
    params = db["execution_model_defaults"][model] | override
    width = db["dtype_bytes"][src]
    if params["dtype_byte_rule"] == "max(src_dtype_bytes, dst_dtype_bytes)":
        width = max(width, db["dtype_bytes"][dst])
    per_cycle = db["bytes_per_instruction"] / Fraction(width) / params["throughput_cycles"]
    return Rate(per_cycle, params["issue_slots"], Fraction(width))


@lru_cache(maxsize=1)
def load_isa():
    db = json.loads(DATABASE.read_bytes(), parse_float=Fraction)
    if db["bytes_per_instruction"] != 256:
        raise ValueError("unexpected register vector length")
    rates = {}
    with FIXTURE.open(encoding="utf8") as f:
        for row in csv.DictReader(line for line in f if not line.startswith("#")):
            key = row["op"], row["src_dtype"], row["dst_dtype"]
            actual = _resolve(db, *key)
            if (key in rates or actual.slots != int(row["issue_slots"])
                    or actual.elements_per_cycle != Fraction(row["elements_per_cycle_single_instruction"])):
                raise ValueError(f"ISA fixture mismatch: {key} {actual} {row}")
            rates[key] = actual
    if len(rates) != 300:
        raise ValueError("review changed ISA fixture")
    return rates


def lookup(op, src, dst=None, mode="default"):
    dst = dst or ("MaskReg" if op in ("Compare", "Compares") else src)
    if op in ("LoadAlign", "StoreAlign", "Gather") and src == dst and src in ("fp16", "fp32"):
        width = 2 if src == "fp16" else 4
        if mode not in ("default", "continuous", "strided") or (op == "Gather" and mode != "default"):
            return None
        single = op != "LoadAlign" or mode == "strided"
        vl = 128 if mode == "strided" or op == "Gather" else 256
        return Rate(Fraction(vl, width), 1 if single else 2, Fraction(width))
    return load_isa().get((op, src, dst)) if mode == "default" else None


def port_cycles(read_vl, write_vl, reg_writes, cores=1):
    """Integer cycles for a fixed contiguous stream, optimistic distribution."""
    r, w, g = map(integer, (read_vl, write_vl, reg_writes))
    v = integer(cores, 1)
    return max(-(-(r+w)//(2*v)), -(-w//v), -(-g//(2*v)))


def manifest():
    return dict(database_sha256=sha(DATABASE), fixture_sha256=sha(FIXTURE),
                revision=json.loads(DATABASE.read_bytes())["source_documents"]["asc_devkit_reg_performance"]["revision"],
                documented_rows=len(load_isa()), vl_B=256, max_read_vl=2, max_write_vl=1,
                max_reg_writes=2, shared_ub_limit="R+W <= 2 VL/cycle/AIV, W <= 1",
                table={"|".join(k): v for k, v in load_isa().items()},
                supplemental={op: lookup(op, "fp32") for op in ("LoadAlign", "StoreAlign", "Gather")})
