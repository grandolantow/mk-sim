"""Track 4. Stages recompute dependencies in memory, never read prior results."""
import argparse
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from mk_sim.v6.evidence import digest
from . import certification, counterfactual, problem, reporting, robustness, search
from .evidence import OUT, ProcessReadAudit, Writer, destination


def run(command, output=OUT, budget_s=240, seed=42, mode="both"):
    destination(output,"MANIFEST.json")
    audits = {}

    @contextmanager
    def stage(name):
        start = perf_counter()
        audit = ProcessReadAudit(name)
        writer = Writer(output,name)
        try:
            yield writer
        finally:
            receipt = audit.finish()
            receipt["elapsed_s"] = perf_counter()-start
            audits[name] = receipt
            writer.write("audits/"+name+".json",receipt)
            print(f"{name}: {receipt['elapsed_s']:.2f}s, blocked={len(audit.blocked)}",flush=True)
        if audit.blocked:
            raise PermissionError(name)

    with stage("inputs") as w:
        ctx = problem.load()
        w.write("frozen_inputs.json",ctx.receipts)
    if command=="what-if":
        with stage("what-if") as w:
            counterfactual.run(ctx,w)
        return 0
    if command=="discover":
        base = reporting.measure(ctx,ctx.graph.given_plan)[0]
    else:
        with stage("baseline") as w:
            base = reporting.baseline(ctx,w)
    if command=="baseline":
        return 0
    with stage("discover") as w:
        plans,coverage = search.discover(ctx,budget_s,seed,mode)
        table = reporting.candidates(ctx,plans,base)
        w.write("search_coverage.json",coverage)
        w.write("search_receipt.json",dict(mode=mode,budget_s=budget_s,seed=seed,
                                           plan_sha256={k:v["plan_sha256"] for k,v in table.items()}))
        w.write("candidates.json",table)
    if command=="discover":
        return 0
    with stage("certify") as w:
        cert = certification.certify(ctx,plans,table)
        certification.export(ctx,w,plans,cert)
        w.write("certification.json",cert)
        if not all(cert[k]["status"]=="STATIC_VALID" for k in ("best","small")):
            raise ValueError("reference static certification failed")
        paired = reporting.coupled(ctx,plans,table,base)
        w.write("coupled_predictions.json",paired)
    if command=="certify":
        return 0
    nominee = "best"
    if ("generic" in cert and cert["generic"]["status"]=="STATIC_VALID"
            and paired["generic"]["median_delta_us"]<paired["best"]["median_delta_us"]-1e-6
            and paired["generic"]["all_improve"]):
        nominee = "generic"
    with stage("robustness") as w:
        robust = robustness.evaluate(ctx,plans[nominee],seed,table[nominee]["L1_delta_us"])
        robust.update(candidate=nominee,plan_sha256=table[nominee]["plan_sha256"])
        w.write("robustness.json",robust)
    if command=="all":
        with stage("what-if") as w:
            counterfactual.run(ctx,w)
    manifest = reporting.manifest(ctx,table,cert,paired,robust,audits,nominee)
    Writer(output).write("MANIFEST.json",manifest)
    import os
    if os.getenv("MK_SIM_ADVISE") == "1":
        from mk_sim.cli import legacy_advice
        legacy_advice("track4", {"edit_count": table[nominee].get("changed_positions", 0)}, manifest)
    return 0 if all(manifest["gates"].values()) else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("baseline","discover","certify","robustness","what-if","all"))
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--budget-s",type=float,default=240)
    parser.add_argument("--mode",choices=("reference","generic","both"),default="both")
    args = parser.parse_args(argv)
    if args.mode=="generic" and args.command!="discover":
        parser.error("generic-only mode is research discovery. Use both for reference certification")
    return run(args.command,args.output.resolve(),args.budget_s,args.seed,args.mode)
