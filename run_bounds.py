#!/usr/bin/env python3
"""CLI entry point for Track 1: Operator-Anchored MegaKernel Theoretical Upper Bounds.

Examples:
    python run_bounds.py --preset all
    python run_bounds.py --preset 10t_bs4 --mode both --out-md report.md
    python run_bounds.py --model models/glm5.3-flash.json --hardware hardware/A5-POD-DT-8P.json --quant quantization/part_w4a4.json --mbs 1 --ep 8 --attn-tp 8 --cache-len 261120
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SIM_DIR = Path(__file__).resolve().parent
CONFIGS_DIR = SIM_DIR / "configs"
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

from mk_sim.adapter_llmsim import build_llmsim_decoder, extract_op_records
from mk_sim.bounds import compute_upper_bounds
from mk_sim.calibration import apply_calibration, load_calibration_spec
from mk_sim.report import write_reports
from mk_sim.schema import FusionSwitches, UpperBoundReport

PRESETS = {
    "10t_bs4": CONFIGS_DIR / "preset_10t_e56_bs4.json",
    "45l_bs1": CONFIGS_DIR / "preset_45l_bs1.json",
}


def run_preset(
    preset_path: Path,
    *,
    mode: str = "both",
    scope_override: str | None = None,
) -> list[UpperBoundReport]:
    cfg = json.loads(preset_path.read_text(encoding="utf-8"))
    scope = scope_override or cfg.get("scope", "backbone")
    decoder, hw = build_llmsim_decoder(
        model_path=cfg["model"],
        hardware_path=cfg["hardware"],
        quant_path=cfg["quant"],
        offload_path=cfg.get("offload", "offload/no_offload.json"),
        inf_overrides=cfg.get("inf_overrides"),
        model_overrides=cfg.get("model_overrides"),
    )
    raw_ops = extract_op_records(decoder, hw, scope=scope, unhide_dispatch=True)
    switches = FusionSwitches(**cfg.get("fusion_switches", {}))

    reports: list[UpperBoundReport] = []
    if mode in ("raw", "both"):
        # In pure uncalibrated llm-sim mode, do not subtract board-specific first-dispatch skew
        raw_switches = FusionSwitches(
            ub_act_elim_ratio=switches.ub_act_elim_ratio,
            li_page_reuse_ratio=switches.li_page_reuse_ratio,
            li_mem_sensitivity_f=switches.li_mem_sensitivity_f,
            remove_first_dispatch_skew_us=0.0,
            tile_stream_overlap=switches.tile_stream_overlap,
            stream_tiles=switches.stream_tiles,
        )
        reports.append(
            compute_upper_bounds(
                raw_ops,
                hw,
                scenario_name=cfg["name"],
                scope=scope,
                switches=raw_switches,
                calibration=None,
            )
        )

    if mode in ("calibrated", "both") and cfg.get("calibration"):
        cal_path = CONFIGS_DIR / cfg["calibration"]
        cal_spec = load_calibration_spec(cal_path)
        cal_ops = apply_calibration(raw_ops, cal_spec)
        reports.append(
            compute_upper_bounds(
                cal_ops,
                hw,
                scenario_name=cfg["name"],
                scope=scope,
                switches=switches,
                calibration=cal_spec,
            )
        )
    return reports


def run_custom(args: argparse.Namespace) -> list[UpperBoundReport]:
    inf_overrides = {
        "mBS": args.mbs,
        "total_bs": args.mbs * args.dp,
        "total_npu": args.dp * args.attn_tp,
        "dp": args.dp,
        "attn_tp": args.attn_tp,
        "lm_head_tp": args.lm_head_tp,
        "moe_tp": args.moe_tp,
        "ep": args.ep,
        "pp": 1,
        "cp": 1,
        "seq_len": args.mtp + 1,
        "chunk_size": args.mtp + 1,
        "cache_len": args.cache_len,
        "mtp": args.mtp,
        "mtp_adp": args.mtp + 1,
        "ep_ratio": args.ep_ratio,
    }
    decoder, hw = build_llmsim_decoder(
        model_path=args.model,
        hardware_path=args.hardware,
        quant_path=args.quant,
        offload_path=args.offload,
        inf_overrides=inf_overrides,
    )
    raw_ops = extract_op_records(decoder, hw, scope=args.scope, unhide_dispatch=True)
    switches = FusionSwitches(
        ub_act_elim_ratio=args.ub_act_elim,
        li_page_reuse_ratio=args.li_reuse,
        li_mem_sensitivity_f=args.li_f,
        tile_stream_overlap=args.tile_stream,
    )
    cal_spec = load_calibration_spec(args.calibration) if args.calibration else None
    ops = apply_calibration(raw_ops, cal_spec) if cal_spec else raw_ops
    return [
        compute_upper_bounds(
            ops,
            hw,
            scenario_name=Path(args.model).stem,
            scope=args.scope,
            switches=switches,
            calibration=cal_spec,
        )
    ]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=["10t_bs4", "45l_bs1", "all"], help="Built-in audited benchmark preset")
    parser.add_argument("--mode", choices=["raw", "calibrated", "both"], default="both", help="Run raw llm-sim, profiling-calibrated, or both")
    parser.add_argument("--scope", choices=["backbone", "full"], default=None, help="Device backbone only vs full step (incl. lm_head/sampling)")
    parser.add_argument("--model", help="Path to llm-sim model JSON (custom mode)")
    parser.add_argument("--hardware", default="hardware/A5-POD-DT-8P.json")
    parser.add_argument("--quant", default="quantization/part_w4a4.json")
    parser.add_argument("--offload", default="offload/no_offload.json")
    parser.add_argument("--calibration", help="Optional calibration JSON path (custom mode)")
    parser.add_argument("--mbs", type=int, default=1)
    parser.add_argument("--dp", type=int, default=1)
    parser.add_argument("--attn-tp", type=int, default=8)
    parser.add_argument("--moe-tp", type=int, default=1)
    parser.add_argument("--lm-head-tp", type=int, default=8)
    parser.add_argument("--ep", type=int, default=8)
    parser.add_argument("--cache-len", type=int, default=261120)
    parser.add_argument("--mtp", type=int, default=0)
    parser.add_argument("--ep-ratio", type=float, default=1.08)
    parser.add_argument("--ub-act-elim", type=float, default=1.0)
    parser.add_argument("--li-reuse", type=float, default=0.0)
    parser.add_argument("--li-f", type=float, default=0.5)
    parser.add_argument("--tile-stream", type=float, default=0.85)
    parser.add_argument("--out-md", type=Path, help="Optional Markdown report output path")
    parser.add_argument("--out-json", type=Path, help="Optional JSON output path")
    args = parser.parse_args()

    reports: list[UpperBoundReport] = []
    if args.preset:
        names = list(PRESETS.keys()) if args.preset == "all" else [args.preset]
        for name in names:
            reports.extend(run_preset(PRESETS[name], mode=args.mode, scope_override=args.scope))
    elif args.model:
        args.scope = args.scope or "backbone"
        reports.extend(run_custom(args))
    else:
        parser.error("Provide --preset {10t_bs4,45l_bs1,all} or --model <path>")

    md_text = write_reports(reports, out_json=args.out_json, out_md=args.out_md)
    print(md_text)


if __name__ == "__main__":
    main()
