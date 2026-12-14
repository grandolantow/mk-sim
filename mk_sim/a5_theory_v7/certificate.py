"""Single source for the JSON and Markdown. No run timestamps or machine paths in hashes."""
import json
from fractions import Fraction
from pathlib import Path

from . import operator_catalog, p9b_proofs, sram_paths, vector_isa
from .evidence import (ARCHIVE, CONFIG, EST, GRADES, HARD, OPS, PATH, ROOT, SKU,
                       SOURCES, TERA, digest, sha)
from .sku_registry import REGISTRY, UNKNOWN

OUT = ROOT / "outputs/mk-sim-v7-20261212/track1_a5_theory_v7.json"
REPORT = ROOT / "dev_docs/megakernel-performance-model/2026-12-12-track1-a5-resource-theory-v7.md"


def excluded_diagnostics(common):
    """One-way audit data. Neither a Capacity nor a solver input."""
    measured = common["gm_bandwidth_measured"]
    return dict(admitted=False, grade="M", sku="PR32", source=measured["source"],
                l2_read_Bps=measured["l2_read_bandwidth_bytes_per_s"],
                l2_write_Bps=measured["l2_write_bandwidth_bytes_per_s"],
                residency_knee_B=measured["l2_residency_knee_bytes"],
                fitted=dict(grade="E", alpha=measured["rw_contention_alpha"],
                            launch_floor_us=common["overheads"]["min_launch_floor_us"],
                            launch_source=common["overheads"]["min_launch_floor_source"]))


def hardware_references():
    db_path = EST/"references/hardware/ascend950pr.json"
    db = json.loads(db_path.read_bytes(), parse_float=Fraction)
    common = db["common"]
    if any(common["memory_capacity_bytes_per_core"][k.lower()] != v*1024
           for k, v in sram_paths.A5_KIB.items()):
        raise ValueError("SRAM reference drift")
    banks = common["alignment"]
    if [banks[x] for x in ("ub_bank_num", "ub_subbank_num", "ub_bank_group_num", "ub_block_bytes")] != [16,64,8,32]:
        raise ValueError("bank geometry drift")
    for key, variant in (("PR32", "ascend950pr_9589"), ("PR28", "ascend950pr_957b")):
        row, sku = db["variants"][variant], REGISTRY[key]
        counts, freq = row["core_counts"], row["frequency"]
        if (counts["cube_core"], counts["vector_core"], freq["cube_freq_mhz"], freq["vector_freq_mhz"],
                row["memory_capacity_bytes"]["l2"], row["peak"]["gm_bandwidth_bytes_per_s"]) != (
                sku.aic, sku.aiv, sku.clock_mhz, sku.clock_mhz, sku.l2_mib*2**20, sku.hbm_gbs*10**9):
            raise ValueError("PR reference drift")
    configs = {}
    for pattern in ("A5-POD-*.json", "A5-Server-PR*.json", "800I-A*.json", "A3-POD-*.json"):
        for file in sorted(CONFIG.glob(pattern)):
            cfg = json.loads(file.read_bytes(), parse_float=Fraction)
            configs[file.name] = {k: cfg[k] for k in ("cube_fp16", "vector_fp16", "l2_cache",
                                  "mem_bw", "mem_size", "total_mem_size", "total_chips", "dies", "intra_bw_8p")}
            configs[file.name]["sha256"] = sha(file)
    return dict(ini_transcription_sha256=sha(db_path), diagnostics_only=excluded_diagnostics(common),
                ini_paths_audit_only={name: row["ini_memory_rates_gb_per_s_per_core"]
                                      for name, row in db["variants"].items()},
                arch_sha256=sha(OPS/"npu-arch/references/npu-hardware-params.md"),
                llmsim_audit_only=configs,
                note="Internal rate units, direction, concurrency and ceilings not established. "
                     "Config ratios, measurements and timing excluded. 8P link is conditional.")


def baseline(identity):
    legacy = json.loads(ARCHIVE.read_bytes())
    if legacy["inventory"]["identity"] != identity:
        raise ValueError("cannot compare different graph captures")
    theory = legacy["theory"]

    def ratio(row):
        return Fraction(row["numerator"], row["denominator"])

    def peak(mode):
        return Fraction(legacy["hardware"]["rates"]["Cube_"+mode]["value_si"], TERA)

    fixed = next(r for r in theory["abi_candidate_certificates"] if r["rule_id"] == "resource_work")
    return dict(archive_sha256=sha(ARCHIVE), use="comparison only",
                bf16_T=peak("BF16"), fp8_T=peak("FP8"), fp4_T=peak("FP4"),
                w13_usable_B=legacy["ub_w13_k1_liveness"]["usable_bytes"],
                software_budget_B=legacy["hardware"]["software_ub_budget_bytes"],
                fixed_cube_us=ratio(fixed["lower_ns"])/1000,
                k17_wave_us=ratio(theory["k17"]["cube_wave"]["lower_ns"])/1000,
                fixed_tx_us=ratio(theory["abi_network_certificate"]["lower_ns"])/1000,
                abi_ms=ratio(theory["tiers"]["A_ABI"]["lower_ns"])/10**6,
                profile_ms=ratio(legacy["observations"]["profile"]["persistent_kernel"]["ms"]))


def build_certificate():
    refs = hardware_references()
    p9b = p9b_proofs.build()
    isa = vector_isa.manifest()
    operators = operator_catalog.evaluate_catalog(REGISTRY)
    sku_metrics = {k: sku.metrics() for k, sku in REGISTRY.items()}
    # Independent of clock: exact per-core work in cycles for the K17 fixed tiling.
    k17 = p9b["k17"]["350"]["geometry"]
    waves = -(-k17["tile_count"]//REGISTRY["DT32"].aic)
    proof_classes = {
        HARD: dict(status="SYMBOLIC_ONLY", lower_ns=None, grade="W",
                   expression="mandatory in-window rank bytes / B_HBM_max",
                   numerator_B=None,
                   reason="no unconditional in-window residency or maximum clock evidence"),
        PATH: dict(status="CONDITIONAL", grade="S", K17_equal_tile_waves=waves,
                   K17_cycles=Fraction(waves*k17["tile_flops"], 2*16**3),
                   condition="fixed non-preemptive tiles, one direct BF16 array per lane"),
        SKU: dict(status="CONDITIONAL", lower_ms=p9b["tiers"]["A_ABI"]["lower_ms"],
                  assumptions="see per-tier contracts, capacity conditions and endpoint"),
    }
    code = Path(__file__).resolve().parent
    return dict(schema_version="track1_a5_theory_v7.0", proof_classes=proof_classes,
                evidence_grades=GRADES, references=SOURCES, hardware_references=refs,
                source_sha256={p.name: sha(p) for p in [*sorted(code.glob("*.py")),
                               code.parents[1]/"run_a5_theory_v7.py", code.parents[1]/"run_a5_theory_v6.py",
                               code.parent/"tile_cost_model.py",
                               code.parent/"a5_resource_theory.py", code.parent/"theoretical_bounds.py"]},
                internal_symbolic=UNKNOWN, sram=sram_paths.cases(REGISTRY), isa=isa, skus=sku_metrics,
                workloads=operator_catalog.workloads(REGISTRY), operators=operators, p9b=p9b,
                proof_digest=digest({"tiers": p9b["tiers"], "resource_index": p9b["resource_index"],
                                     "compute": p9b["compute"],
                                     "network": p9b["network"], "k17": p9b["k17"]}),
                previous=baseline(p9b["identity"]))
