"""Append-only business observations. Replay derives every statistical result."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal, localcontext
from statistics import median
import hashlib
import json
import math
import os
from pathlib import Path

from .contracts import ROOT, canonical, digest, require
from .dry_run_evolve import safe_path
from .prospective import Registry, c1_review
from .s2_packaging import PINNED_BUNDLE_ID, PINNED_CHECKSUMS_SHA256, _check_no_links_in_ancestry

SHADOW = ROOT / "proposals/shadow"
DEFAULT_LEDGER = SHADOW / "shadow_ledger.jsonl"
GENESIS = "0" * 64
SAFETY = dict(status="STAGED_INACTIVE", promotion="FORBIDDEN", EG5="BLOCKED_MISSING_EVIDENCE",
              dedicated_npu_hours=0, diagnostic_target_only=True, overall_admission_authorized=False)
SEAL_FIELDS = ("ticket regime_tag bundle_id bundle_sha256 dedicated_npu_hours bare_decision "
               "v021_decision v021_rv6 measurement_contract")
PLAN_FIELDS = ("metric_name metric_unit direction aggregation comparison_window workload_identity "
               "decimal_places action_metric_keys identical_action_rule abstention_rule")
MAX_DECIMAL_PLACES = 6
MAX_MAGNITUDE = Decimal("100000000")
UNOBSERVED = "COUNTERFACTUAL_UNOBSERVED"


def _unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate JSON key: " + key)
        result[key] = value
    return result


def _invalid(token):
    raise ValueError("nonfinite JSON number: " + token)


def strict_json(raw):
    value = json.loads(raw, parse_constant=_invalid, object_pairs_hook=_unique)
    canonical(value)  # Also rejects overflowing floats and lone surrogates.
    return value


def strict_json_decimal(raw):
    return json.loads(raw, parse_constant=_invalid, parse_float=Decimal, object_pairs_hook=_unique)


def _checked_decimal(value, places):
    require(type(value) in (int, Decimal), "non-decimal measurement")
    number = Decimal(value) if type(value) is int else value
    require(number.is_finite() and abs(number) <= MAX_MAGNITUDE, "measurement out of range")
    exp = number.normalize().as_tuple().exponent
    require(isinstance(exp, int) and -exp <= places, "unsupported metric precision")
    return number


def _fields(obj, names):
    require(isinstance(obj, dict) and obj.keys() == set(names.split()), "expected fields: " + names)


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _resolve_ledger(path):
    path = Path(path).absolute()
    require(".." not in path.parts, "ledger traversal")
    _check_no_links_in_ancestry(path)
    safe_path(path)
    require(path.is_relative_to(SHADOW) and path != SHADOW
            and path.resolve().is_relative_to(SHADOW.resolve()), "outside proposals/shadow")
    for name in path.parts[1:]:
        require(name.rstrip(" .") == name and ":" not in name and name.casefold() not in
                {"skill.md", "agents.md", "gemini.md", "plugin.json", "hooks.json"},
                "unsafe ledger path")
    if path.exists():
        require(path.is_file() and path.stat().st_nlink == 1, "unsafe ledger file")
    return path


def cohort_contract(seal):
    ticket, plan = seal["ticket"], seal["measurement_contract"]
    keys = ("verification_scope", "playbook_baseline", "incumbent_baseline", "endpoint",
            "margin", "null_success", "alternative_success", "economic_model")
    return dict({k: ticket[k] for k in keys}, bundle_sha256=PINNED_CHECKSUMS_SHA256,
                regime_tag=seal["regime_tag"], metric_name=plan["metric_name"],
                aggregation=plan["aggregation"], comparison_window=plan["comparison_window"],
                workload_identity=plan["workload_identity"], metric_unit=plan["metric_unit"],
                direction=plan["direction"], decimal_places=plan["decimal_places"])


def _validate_seal(data, raw_decimal=None):
    _fields(data, SEAL_FIELDS)
    ticket, plan = data["ticket"], data["measurement_contract"]
    hours = data["dedicated_npu_hours"]
    require(_number(hours) and hours == 0 and ticket["evidence_source_mode"] == "PIGGYBACK_BUSINESS",
            "only zero-hour business piggyback allowed")
    require(data["bundle_id"] == PINNED_BUNDLE_ID and data["bundle_sha256"] == PINNED_CHECKSUMS_SHA256
            and _text(data["regime_tag"]), "wrong bundle or regime")
    require(ticket["playbook_candidate"] == PINNED_BUNDLE_ID and ticket["playbook_baseline"] == "BARE",
            "unbound playbook identity")
    _fields(plan, PLAN_FIELDS)
    places = plan["decimal_places"]
    require(type(places) is int and 0 <= places <= MAX_DECIMAL_PLACES, "invalid decimal_places")
    require(plan["direction"] in ("lower_is_better", "higher_is_better")
            and all(_text(plan[k]) for k in plan if k not in ("action_metric_keys", "decimal_places"))
            and digest(plan) == ticket["measurement_plan_hash"], "invalid measurement plan")
    margin_raw = (raw_decimal["ticket"]["margin"] if raw_decimal is not None
                  else Decimal(str(ticket["margin"])))
    margin_dec = _checked_decimal(margin_raw, places)
    require(float(margin_dec) == ticket["margin"], "margin precision mismatch")
    keys = plan["action_metric_keys"]
    candidates = ticket["candidate_set"]
    require(isinstance(candidates, list) and all(map(_text, candidates))
            and isinstance(keys, list) and keys and all(map(_text, keys))
            and len(keys) == len(set(keys)) and set(keys) <= set(candidates), "action_metric_keys")
    for decision in (data["bare_decision"], data["v021_decision"]):
        _fields(decision, "action predicted_direction predicted_gain abstain rationale")
        require(all(_text(decision[k]) for k in ("action", "predicted_direction", "rationale"))
                and decision["action"] in keys and decision["action"] in candidates
                and type(decision["abstain"]) is bool
                and _number(decision["predicted_gain"]), "invalid decision")
    rule = plan["abstention_rule"]
    require(rule in ("use_incumbent", "use_bare_action"), "unknown abstention rule")
    bare, v021 = data["bare_decision"], data["v021_decision"]
    incumbent = ticket["incumbent_baseline"]
    require(not bare["abstain"] or bare["action"] == incumbent, "bare abstention mismatch")
    fallback = incumbent if rule == "use_incumbent" else bare["action"]
    require(not v021["abstain"] or v021["action"] == fallback, "V021 abstention mismatch")
    rv = data["v021_rv6"]
    _fields(rv, "reads bytes cards_opened")
    require(all(type(rv[k]) is int and rv[k] >= 0 for k in ("reads", "bytes"))
            and isinstance(rv["cards_opened"], list) and all(map(_text, rv["cards_opened"])), "RV6")


class _Replay:
    def __init__(self):
        self.head = GENESIS
        self.seq = self.notes = self.unhelpful = 0
        self.registries = {}
        self.contracts = {}
        self.seals = {}
        self.units = set()
        self.settled = set()
        self.noted_metrics = {}

    def seal(self, data, raw_decimal=None):
        _validate_seal(data, raw_decimal=raw_decimal)
        ticket = data["ticket"]
        key = ticket["ticket_id"]
        require(key not in self.seals and ticket["unit_id"] not in self.units, "duplicate ticket or unit")
        contract = cohort_contract(data)
        cid = digest(contract)
        if cid not in self.registries:
            self.registries[cid] = Registry({"tickets": []})
            self.contracts[cid] = contract
        freeze = self.registries[cid].freeze(ticket)
        event = dict(data, event="SEAL", cohort_id=cid, freeze_sha256=freeze)
        self.seals[key] = event
        self.units.add(ticket["unit_id"])
        return event

    def observe(self, key, receipt_raw, *, note=False, notes="", invalid_reason=None,
                unhelpful_retrieval=False, regret_notes=""):
        require(key in self.seals and key not in self.settled, "unknown or settled ticket")
        seal = self.seals[key]
        ticket = seal["ticket"]
        # Preserve the exact UTF-8 receipt so replay can independently verify its byte hash.
        raw = receipt_raw.decode("utf-8")
        receipt_dec = strict_json_decimal(raw)
        receipt = strict_json(raw)
        require(isinstance(receipt, dict) and {"ticket_id", "measurement_plan_hash"} <= receipt.keys()
                and receipt.keys() <= {"ticket_id", "measurement_plan_hash", "observed_metrics",
                                       "invalid_reason", "anchor_head"}, "unexpected receipt fields")
        require(receipt["ticket_id"] == key and
                receipt["measurement_plan_hash"] == ticket["measurement_plan_hash"], "receipt mismatch")
        require(receipt.get("anchor_head") == seal["anchor"], "receipt seal anchor mismatch")
        metrics = receipt.get("observed_metrics", {})
        metrics_dec = receipt_dec.get("observed_metrics", {})
        plan = seal["measurement_contract"]
        places = plan["decimal_places"]
        require(isinstance(metrics, dict) and isinstance(metrics_dec, dict)
                and metrics.keys() <= set(plan["action_metric_keys"])
                and all(map(_number, metrics.values())), "invalid or undeclared metrics")
        previous = self.noted_metrics.get(key, {})
        if invalid_reason is not None:
            require(not metrics and not previous, "cannot invalidate after measurement")
        values = {action: _checked_decimal(value, places) for action, value in metrics_dec.items()}
        require(previous.items() <= values.items(), "prior observation missing or changed")
        bare, v021 = seal["bare_decision"]["action"], seal["v021_decision"]["action"]
        observed = {bare, v021}.intersection(metrics)
        common = dict(ticket_id=key, freeze_sha256=seal["freeze_sha256"],
                      receipt_sha256=hashlib.sha256(receipt_raw).hexdigest(), receipt_raw=raw)
        require(receipt.get("invalid_reason") == invalid_reason, "receipt exclusion mismatch")
        if note:
            require(invalid_reason is None and not unhelpful_retrieval and not regret_notes
                    and isinstance(notes, str) and len(observed) == 1 and bare != v021,
                    "note requires exactly one observed arm")
            self.noted_metrics[key] = values
            self.notes += 1
            return dict(common, event="NOTE", note_type=UNOBSERVED,
                        observed_actions=sorted(observed), notes=notes)
        require(type(unhelpful_retrieval) is bool and isinstance(regret_notes, str), "diagnostics")
        reg = self.registries[seal["cohort_id"]]
        if invalid_reason is not None:
            require(invalid_reason in ticket["invalid_reasons"], "unregistered exclusion")
            outcome = "TECHNICAL_INVALID"
            result = dict(invalid_reason=invalid_reason)
        else:
            require({bare, v021} <= metrics.keys(), "missing arm, use " + UNOBSERVED + " note")
            if bare == v021:
                require(plan["identical_action_rule"] == "zero_gain_if_observed", "identical action rule")
            # Exact decimal classification, verified isomorphic with Registry binary64 bounds.
            with localcontext() as context:
                context.prec = 50
                gain = values[bare] - values[v021]
                if plan["direction"] == "higher_is_better":
                    gain = -gain
                margin = _checked_decimal(Decimal(str(ticket["margin"])), places)
                outcome = "SUCCESS" if gain > margin else "FAILURE" if gain < -margin else "NEAR_TIE"
            gain_float = float(gain)
            margin_float = ticket["margin"]
            require((gain_float > margin_float) == (gain > margin)
                    and (gain_float < -margin_float) == (gain < -margin),
                    "precision mismatch with registry boundary")
            result = dict(paired_gain=gain_float)
        reg.record(key, outcome, **result)
        self.settled.add(key)
        self.unhelpful += unhelpful_retrieval
        return dict(common, event="SETTLE", outcome=outcome, **result,
                    unhelpful_retrieval=unhelpful_retrieval, regret_notes=regret_notes)

    def envelope(self, event, created_at_utc):
        row = dict(event, seq=self.seq + 1, prev_entry_sha256=self.head,
                   ledger_version=1, created_at_utc=created_at_utc)
        self.head = row["entry_sha256"] = digest(row)
        self.seq += 1
        if event["event"] == "SEAL":
            self.seals[event["ticket"]["ticket_id"]] = dict(event, anchor=self.anchor())
        return row

    def anchor(self):
        return f"{self.seq}:{self.head}"

    def replay(self, row, row_dec=None):
        # Reconstruct the entire envelope, including the native freeze, derived fields
        # and hash chain. Canonical equality also rejects extra fields and bool/int swaps.
        require(isinstance(row, dict) and type(row.get("ledger_version")) is int and row["ledger_version"] == 1,
                "unsupported ledger version")
        stamp = row.get("created_at_utc")
        require(isinstance(stamp, str) and stamp.endswith("Z") and stamp[10:11] == "T",
                "expected UTC event timestamp")
        datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%S.%fZ" if "." in stamp else "%Y-%m-%dT%H:%M:%SZ")
        kind = row["event"]
        if kind == "SEAL":
            event = self.seal({k: row[k] for k in SEAL_FIELDS.split()}, raw_decimal=row_dec)
        else:
            require(kind in ("NOTE", "SETTLE") and isinstance(row["receipt_raw"], str), "bad event")
            event = self.observe(row["ticket_id"], row["receipt_raw"].encode(),
                                 note=kind == "NOTE", notes=row.get("notes", ""),
                                 invalid_reason=row.get("invalid_reason"),
                                 unhelpful_retrieval=row.get("unhelpful_retrieval", False),
                                 regret_notes=row.get("regret_notes", ""))
        require(canonical(row) == canonical(self.envelope(event, stamp)), "ledger integrity failure")

    def summary(self, anchor_head):
        cohorts = {}
        counts = Counter()
        for cid, reg in self.registries.items():
            rows = reg.snapshot()["tickets"]
            counts.update(r["outcome"] for r in rows)
            candidates = sorted({r["ticket"]["playbook_candidate"] for r in rows})
            scope = self.contracts[cid]["verification_scope"]
            reviews = {c: c1_review(reg, c, scope=scope, human_approval=False) for c in candidates}
            cohorts[cid] = dict(cohort_contract=self.contracts[cid], total_tickets=len(rows),
                                c1_review=reviews)
        rv = [s["v021_rv6"] for s in self.seals.values()]
        reads = [r["reads"] for r in rv]
        sizes = [r["bytes"] for r in rv]
        cards = sum(len(r["cards_opened"]) for r in rv)
        pending = self.seals.keys() - self.settled
        return dict(SAFETY, internal_chain_valid=True,
                    anchor_head_verified="unanchored" if anchor_head is None else True,
                    anchor_covers_full_ledger=anchor_head == self.anchor(),
                    pending_regimes=sorted({self.seals[k]["regime_tag"] for k in pending}),
                    settled_regimes=sorted({self.seals[k]["regime_tag"] for k in self.settled}),
                    valid_independent_units=len(self.settled) - counts["TECHNICAL_INVALID"],
                    c1_diagnostic_note="Per-cohort C1 only; cross-cohort multiplicity is NOT "
                                       "adjusted and remains diagnostic.",
                    head=self.anchor(), total_tickets=len(rv), settled=len(self.settled),
                    pending=len(rv) - len(self.settled), counterfactual_unobserved_notes=self.notes,
                    regimes_covered=sorted({s["regime_tag"] for s in self.seals.values()}),
                    outcome_counts=dict(counts), unhelpful_retrieval_count=self.unhelpful,
                    rv6_summary=dict(reads=sum(reads), bytes=sum(sizes), cards_opened=cards,
                                     median_reads=median(reads) if reads else 0,
                                     median_bytes=median(sizes) if sizes else 0,
                                     max_reads=max(reads, default=0), max_bytes=max(sizes, default=0),
                                     total_cards_opened=cards),
                    cohorts=cohorts)


class AnchorMismatch(ValueError):
    pass


def _read(path, anchor_head):
    state = _Replay()
    verified = anchor_head == state.anchor()
    if path.exists():
        with path.open("rb") as stream:
            for line in stream:
                require(line.endswith(b"\n"), "incomplete ledger line")
                text = line.decode("utf-8")
                state.replay(strict_json(text), strict_json_decimal(text))
                verified |= anchor_head == state.anchor()
    if anchor_head is not None and not verified:
        raise AnchorMismatch("anchor not found in ledger history")
    return state


def report(ledger=DEFAULT_LEDGER, *, anchor_head=None):
    path = _resolve_ledger(ledger)
    return _read(path, anchor_head).summary(anchor_head)


def append(command, source, *, ledger=DEFAULT_LEDGER,
           anchor_head=None, ticket_id=None, **options):
    path = _resolve_ledger(ledger)
    require(command in ("seal", "settle", "note"), "unknown command")
    require(not path.name.casefold().endswith(".lock"), "reserved lock path")
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(path.name + ".lock")
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        state = _read(_resolve_ledger(path), anchor_head)
        if command == "seal":
            require(not options and ticket_id is None, "unexpected seal options")
            raw_text = source.decode("utf-8") if isinstance(source, (bytes, bytearray)) else source
            event = state.seal(strict_json(raw_text), raw_decimal=strict_json_decimal(raw_text))
        else:
            event = state.observe(ticket_id, source, note=command == "note", **options)
        stamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        row = state.envelope(event, stamp)
        line = canonical(row) + b"\n"
        with _resolve_ledger(path).open("ab") as stream:
            stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())
        return dict(SAFETY, seq=state.seq, entry_sha256=state.head, head=state.anchor(),
                    **{k: row[k] for k in ("event", "freeze_sha256", "receipt_sha256", "cohort_id",
                                           "outcome", "paired_gain", "note_type") if k in row})
    finally:
        os.close(fd)
        lock.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("seal", "settle", "note", "report"):
        p = commands.add_parser(name, allow_abbrev=False)
        p.add_argument("--ledger", default=DEFAULT_LEDGER, type=Path)
        if name in ("report", "settle", "note"):
            p.add_argument("--anchor-head")
        if name == "seal":
            p.add_argument("--input", required=True, type=Path)
        if name in ("settle", "note"):
            p.add_argument("--ticket-id", required=True)
            p.add_argument("--receipt", required=True, type=Path)
        if name == "note":
            p.add_argument("--notes", default="")
        if name == "settle":
            choice = p.add_mutually_exclusive_group()
            choice.add_argument("--invalid-reason", choices=("PREEMPTED", "INFRA_FAILURE"))
            choice.add_argument("--counterfactual-unobserved", action="store_true")
            p.add_argument("--unhelpful-retrieval", action="store_true")
            p.add_argument("--regret-notes", default="")
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    try:
        if command == "report":
            result = report(**args)
        else:
            source = args.pop("input" if command == "seal" else "receipt").read_bytes()
            if args.pop("counterfactual_unobserved", False):
                command = "note"
                args["notes"] = args.pop("regret_notes")
            result = append(command, source, **args)
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 0
    except (ValueError, KeyError, TypeError, OSError, OverflowError, RecursionError) as exc:
        print(json.dumps(dict(SAFETY, error=str(exc), internal_chain_valid=isinstance(exc, AnchorMismatch),
                              anchor_covers_full_ledger=False,
                              anchor_head_verified=False if args.get("anchor_head") is not None
                              else "unanchored")))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
