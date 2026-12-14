"""Single source for Track 1 v7.1 JSON certificate and Markdown report.

Keeps Track 1 v7.0 files and outputs byte-for-byte frozen while extending the
certificate with npu-118 8-card DeviceInfo verification and the first official
PAIRED P9-B same-window routing instance lower-bound certificate.
"""
from __future__ import annotations

from pathlib import Path

from ..certificate import OUT as V7_OUT, build_certificate as build_v7_certificate
from ..evidence import ROOT, SKU, digest, sha
from .paired_118 import CAPTURE_118, build_p9b_paired_instance, device_witnesses_118

OUT = ROOT / "outputs/mk-sim-v71-20261212/track1_a5_theory_v71.json"
REPORT = ROOT / "dev_docs/megakernel-performance-model/2026-12-12-track1-a5-resource-theory-v71.md"
FROZEN_V7_SHA256 = "036b7b8496f5d03d2fd03af07d5cf24894bd382f855880ffe5ce29e662ca2034"


def _v7_baseline(v7_cert: dict) -> dict:
    if not V7_OUT.is_file():
        raise ValueError(f"missing frozen v7.0 certificate: {V7_OUT}")
    actual_sha = sha(V7_OUT)
    if actual_sha != FROZEN_V7_SHA256:
        raise ValueError(
            f"frozen v7.0 certificate modified: expected {FROZEN_V7_SHA256}, got {actual_sha}"
        )
    p = v7_cert["p9b"]
    return dict(
        schema_version=v7_cert["schema_version"],
        archive_sha256=actual_sha,
        proof_digest=v7_cert["proof_digest"],
        use="comparison only (frozen v7.0 baseline)",
        route_free_abi_ms=p["tiers"]["A_ABI"]["lower_ms"],
        route_free_obs_116_ms=p["observation"]["ms"],
        route_free_speedup_ceiling=p["conditional_comparison"]["speedup_ceiling"],
        route_free_pigeonhole_remote_rows=p["network"]["350"]["moe_min_remote_rows_rank"],
        route_free_abi_tx_us_350=p["network"]["350"]["abi_min_tx_us"],
        route_free_abi_tx_us_400=p["network"]["400"]["abi_min_tx_us"],
        p9b_instance_status=p["p9b_instance"]["status"],
        devices_116_verified=True,
        devices_118_verified=False,
    )


def build_certificate_v71(capture_dir: Path = CAPTURE_118) -> dict:
    """Build the complete Track 1 v7.1 certificate on top of the verified v7.0 foundation."""
    v7 = build_v7_certificate()
    prev_v7 = _v7_baseline(v7)

    dev118 = device_witnesses_118(capture_dir)
    paired = build_p9b_paired_instance(v7["p9b"], capture_dir)

    p9b = {
        **v7["p9b"],
        "devices_118": dev118,
        "devices_by_host": {
            "npu-116": v7["p9b"]["devices"],
            "npu-118": dev118,
        },
        "devices_verified_hosts": [v7["p9b"]["devices"]["host"], dev118["host"]],
        "p9b_instance": paired,
    }

    cw = paired["trial1_unprofiled"]["summary_cold_weights"]
    fc = paired["trial1_unprofiled"]["summary_full_cold_read"]
    proof_classes = {
        **v7["proof_classes"],
        SKU: {
            **v7["proof_classes"][SKU],
            "paired_instance_status": paired["status"],
            "paired_instance_comparison_status": cw["status"],
            "paired_instance_cold_weights_median_ms": cw["median_L_ms"],
            "paired_instance_full_cold_median_ms": fc["median_L_ms"],
            "paired_instance_speedup_ceiling": cw["ratio_of_medians_ceil_2dp"],
            "paired_instance_speedup_ceiling_full_cold": fc["ratio_of_medians_ceil_2dp"],
        },
    }

    v71_dir = Path(__file__).resolve().parent
    v7_dir = v71_dir.parent
    source_sha256 = {
        **v7["source_sha256"],
        **{f"v71/{p.name}": sha(p) for p in sorted(v71_dir.glob("*.py"))},
        "run_a5_theory_v71.py": sha(v7_dir.parents[1] / "run_a5_theory_v71.py"),
    }

    return dict(
        schema_version="track1_a5_theory_v7.1",
        proof_classes=proof_classes,
        evidence_grades=v7["evidence_grades"],
        references=v7["references"],
        hardware_references=v7["hardware_references"],
        source_sha256=source_sha256,
        internal_symbolic=v7["internal_symbolic"],
        sram=v7["sram"],
        isa=v7["isa"],
        skus=v7["skus"],
        workloads=v7["workloads"],
        operators=v7["operators"],
        p9b=p9b,
        proof_digest=digest(
            {
                "tiers": p9b["tiers"],
                "resource_index": p9b["resource_index"],
                "compute": p9b["compute"],
                "network": p9b["network"],
                "k17": p9b["k17"],
                "devices_118": dev118,
                "p9b_instance": paired,
            }
        ),
        previous=v7["previous"],
        previous_v7=prev_v7,
    )
