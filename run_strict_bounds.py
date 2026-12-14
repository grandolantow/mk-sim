#!/usr/bin/env python3
"""CLI entry point for Track 1 v2: Strict, Auditable Physical Lower Bounds (L_A).

Examples:
    python run_strict_bounds.py
    python run_strict_bounds.py --scenario all --out-md report.md --out-json bounds.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SIM_DIR = Path(__file__).resolve().parent
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

from mk_sim.kernel_brackets import (
    build_all_kernel_brackets,
    build_dspark7_eight_card_progression,
)
from mk_sim.physical_audit import (
    SheetHardwarePeaks,
    audit_10t_e56_bs4,
    audit_10t_e56_w8,
    audit_45l_bs1,
    format_physical_audit_markdown,
)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenario",
        choices=["10t_bs4", "45l_bs1", "10t_w8", "all"],
        default="all",
        help="Which audited scenario(s) to compute",
    )
    parser.add_argument("--out-md", type=Path, help="Optional Markdown report path")
    parser.add_argument("--out-json", type=Path, help="Optional JSON output path")
    args = parser.parse_args()

    hw = SheetHardwarePeaks()
    builders = {
        "10t_bs4": audit_10t_e56_bs4,
        "45l_bs1": audit_45l_bs1,
        "10t_w8": audit_10t_e56_w8,
    }
    names = list(builders.keys()) if args.scenario == "all" else [args.scenario]
    reports = [builders[n](hw) for n in names]

    md_text = format_physical_audit_markdown(reports, include_brackets=(args.scenario == "all"))
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md_text, encoding="utf-8")
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        brackets = build_all_kernel_brackets()
        dspark7_stages, p3_stages = build_dspark7_eight_card_progression()
        payload = {
            "reports": [r.to_dict() for r in reports],
            "dspark7_eight_card_progression": [s.to_dict() for s in dspark7_stages],
            "dspark7_p3_stage_medians_ms": p3_stages,
            "kernel_brackets": [b.to_dict() for b in brackets],
        }
        args.out_json.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    print(md_text)


if __name__ == "__main__":
    main()
