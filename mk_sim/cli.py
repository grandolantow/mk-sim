"""Model-scoped simulation and explicit prospective validation."""
import argparse
import json
import os
from pathlib import Path
import sys

from .experience import SimAdvisor
from .experience.ledger import Ledger, Scope, encode
from .models.glm53_flash_m32 import Glm53M32Simulator


def legacy_advice(domain, context, result):
    """Call after the existing CLI has finished and frozen any predictions."""
    if os.getenv("MK_SIM_ADVISE") != "1":
        return
    try:
        advice = SimAdvisor(domain=domain).advise_prediction(context, result)
        for warning in advice["warnings"]:
            print(encode(warning), file=sys.stderr)
    except Exception:
        # An optional diagnostic must never change the legacy exit status.
        return


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=["glm53_flash_m32"])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("probe", "validate"):
        commands.add_parser(name, add_help=False)
    for name in ("predict", "lever", "seal", "record"):
        p = commands.add_parser(name)
        p.add_argument("--state-dir", type=Path, default=os.getenv("MK_SIM_STATE_DIR"))
        if name == "record":
            p.add_argument("--ticket-id", required=True)
            p.add_argument("--receipt", type=Path, required=True)
            continue
        p.add_argument("--concurrency", type=int, default=8)
        p.add_argument("--arm", choices=["A", "B"], default="B")
        p.add_argument("--advise", action=argparse.BooleanOptionalAction, default=True)
        p.add_argument("--tier", choices=["tier0", "tier1", "tier2_va", "tier2_mk"], default="tier0")
        p.add_argument("--calibration", type=Path)
        p.add_argument("--lever", required=name == "lever")
        p.add_argument("--panel-delta-us", nargs="+", type=float)
        p.add_argument("--seal", action="store_true", default=name == "seal")
        p.add_argument("--revision")
        p.add_argument("--env-fingerprint")
        p.add_argument("--validation-scope")
        p.add_argument("--baseline-ms", type=float)
        p.add_argument("--margin-ms", type=float, default=.01)
        p.add_argument("--budget", type=int, default=1)
    args, extra = parser.parse_known_args(argv)
    if args.command == "probe":
        from .probes.probe_950dt_lightweight import main as probe
        return probe(extra)
    if args.command == "validate":
        from benchmarks.glm53_flash_m32.run_blind_validation import main as validate
        return validate(extra)
    if extra:
        parser.error(f"Unexpected arguments {extra}")
    if (args.command == "record" or args.seal) and not args.state_dir:
        parser.error("specify --state-dir")
    if args.command == "record":
        receipt = json.loads(args.receipt.read_text(encoding="utf8"))
        print(encode(Ledger(args.state_dir).record(args.ticket_id, receipt)))
        return
    data = json.loads(args.calibration.read_text(encoding="utf8")) if args.calibration else None
    if args.tier != "tier0" and data is None:
        parser.error("supply --calibration for measured priors")
    sim = Glm53M32Simulator.calibrate_from_tier(args.tier, data)
    point = sim.predict_regime(args.concurrency, args.arm)
    raw = (sim.predict_lever(args.lever, point.workload, panel_delta_us=args.panel_delta_us)
           if args.lever else point)
    result = {"raw_prediction": raw.to_dict()}
    ledger = Ledger(args.state_dir) if args.seal else None
    if args.advise:
        if ledger is None and args.state_dir and (args.state_dir / "ledger.sqlite").is_file():
            ledger = Ledger(args.state_dir)
        advisor = SimAdvisor(ledger=ledger)
        ctx = sim.build_context_snapshot(point, args.lever or "")
        advise = advisor.advise_lever if args.lever else advisor.advise_prediction
        result.update(advise(ctx, raw))
        result["raw_prediction"] = raw.to_dict()
    if args.seal:
        if not (args.revision and args.env_fingerprint and args.validation_scope and args.baseline_ms is not None):
            parser.error("seal requires --revision --env-fingerprint --validation-scope --baseline-ms")
        conditions = encode([point.workload.to_dict(), args.env_fingerprint, args.lever, args.tier])
        endpoint = "delta_main_graph_ms" if args.lever else "main_graph_ms"
        scope = Scope(args.revision, args.domain, conditions, endpoint, args.validation_scope)
        result["ticket"] = ledger.seal(scope, raw.to_dict(), args.baseline_ms, args.env_fingerprint,
                                       args.margin_ms, args.budget, [c["id"] for c in result.get("warnings", [])])
    print(encode(result))
