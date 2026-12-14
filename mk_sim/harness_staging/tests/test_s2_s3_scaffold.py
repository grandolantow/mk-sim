"""Offline scaffold checks. Only disposable fixtures may receive writes."""
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import shutil
import stat
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

from mk_sim.harness_staging import s2_packaging as s2, shadow_ledger as s3
from mk_sim.harness_staging.contracts import ROOT, canonical, digest, load


@contextmanager
def fixture_dir(prefix="shadow_test_"):
    directory = Path(tempfile.gettempdir()) / (prefix + uuid4().hex)
    s2._outside(directory)
    directory.mkdir()
    try:
        yield directory
    finally:
        shutil.rmtree(directory)


def cli(main, args, code=0):
    output = io.StringIO()
    with redirect_stdout(output):
        actual = main(args)
    if actual != code:
        raise AssertionError(output.getvalue())
    return json.loads(output.getvalue())


class Packaging(unittest.TestCase):
    def test_audit_and_real_inverse(self):
        with patch.object(s2.lineage, "rollback", wraps=s2.lineage.rollback) as rollback:
            result = cli(s2.main, ["--audit-only"])
            rollback.assert_called_once()
        self.assertEqual(result["restored_parent_sha256"], digest(load("playbook/modeling_patterns.json")))
        self.assertEqual(result["checksums_sha256"],
                         "5ff74411af5bec764ef80e630606e2b9fb056070abcc86ca19c80c03580a493f")
        self.assertEqual(result["verified_files"], 17)
        self.assertEqual(list(result["runtime_gates"].values()), ["PASS"] * 5)
        self.assertEqual(result["EG5"], "BLOCKED_MISSING_EVIDENCE")
        self.assertFalse(result["permissions"]["runtime_permission_enforcement_verified"])
        self.assertEqual(result["permissions"]["hooks"], [])
        self.assertEqual(result["permissions"]["allowed_read_scope"], "bundle_dir_only")
        self.assertEqual(result["permissions"]["promotion"], "FORBIDDEN")

    def test_roundtrip(self):
        def snapshot():
            return {p: p.read_bytes() for p in s2.BUNDLE.rglob("*") if p.is_file()}

        before = snapshot()
        real_verify = s2._verify_tree
        packages = []

        def inspect(directory, expected):
            real_verify(directory, expected)
            if directory.name == "skill_pkg":
                packages.append(directory)
                self.assertFalse(directory.resolve().is_relative_to(ROOT.parents[2]))
                self.assertTrue(directory.parent.name.startswith("s2_optA_audit_"))
                self.assertEqual(len(expected), 15)
                self.assertIn("SKILL.md", expected)
                self.assertEqual(len(list((directory / "runtime_cards").glob("*.md"))), 14)
                self.assertFalse({p.name for p in directory.rglob("*")} & s2.FORBIDDEN)
                for name in expected:
                    src = s2.DRAFT if name == "SKILL.md" else name
                    self.assertEqual((directory / name).read_bytes(), before[s2.BUNDLE / src])

        with patch.object(tempfile, "TemporaryDirectory", side_effect=fixture_dir) as make, \
                patch.object(s2, "_verify_tree", side_effect=inspect):
            result = cli(s2.main, ["--verify-rollback"])
            make.assert_called_once_with(prefix="s2_optA_audit_")
        self.assertEqual(len(packages), 1)
        self.assertFalse(packages[0].exists())
        self.assertTrue(result["source_reverified"])
        self.assertEqual(snapshot(), before)

    def test_checksum_paths(self):
        raw = (s2.BUNDLE / s2.CHECKSUMS).read_bytes()
        for name in ("../x.md", "/x.md", "C:/x.md", "a\\x.md", "runtime_manifest.json",
                     "RUNTIME_MANIFEST.json"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                s2._entries(raw.replace(s2.DRAFT.encode(), name.encode()))
        with patch.object(s2, "PINNED_CHECKSUMS_SHA256", "0" * 64):
            self.assertEqual(cli(s2.main, ["--audit-only"], 1)["result"], "FAIL")

    def test_unsafe_sandbox_and_links(self):
        for path in (ROOT, Path(s2.__file__).parent, Path.home() / ".agents", Path.home() / ".gemini"):
            with self.assertRaises(ValueError):
                s2._outside(path / "tmp")
        with patch("os.path.islink", return_value=True), self.assertRaises(ValueError):
            s2._check_no_links_in_ancestry(ROOT)
        with patch.object(Path, "lstat") as info, self.assertRaises(ValueError):
            info.return_value.st_mode = stat.S_IFDIR
            info.return_value.st_file_attributes = stat.FILE_ATTRIBUTE_REPARSE_POINT
            s2._check_no_links_in_ancestry(ROOT)

    def test_file_set_and_hash(self):
        with fixture_dir() as d:
            (d / "extra").write_bytes(b"x")
            with self.assertRaises(ValueError):
                s2._verify_tree(d, {})
            with self.assertRaises(ValueError):
                s2._verify_tree(d, {"extra": "0" * 64})

    def test_cli_refusals(self):
        for main, args in [(s2.main, []), (s2.main, ["--audit-only", "--verify-rollback"]),
                           *((s2.main, ["--audit-only", flag]) for flag in
                             ("--install", "--target", "--activate", "--promote")),
                           *((s3.main, ["report", flag]) for flag in
                             ("--promote", "--human-approval", "--eg5-passed", "--allow-external-dir")),
                           *((s3.main, ["settle", "--ticket-id", "x", "--receipt", "x", flag, "1"])
                             for flag in ("--outcome", "--paired-gain"))]:
            with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as e:
                main(args)
            self.assertEqual(e.exception.code, 2)


def seal(i=1, direction="lower_is_better", regime="decode", same=False):
    plan = dict(metric_name="latency", metric_unit="us", direction=direction, aggregation="median",
                comparison_window="paired", workload_identity="w", decimal_places=6,
                action_metric_keys=["a", "b"], identical_action_rule="zero_gain_if_observed",
                abstention_rule="use_incumbent")
    ticket = dict(ticket_id=str(i), unit_id="unit" + str(i), playbook_baseline="BARE",
                  playbook_candidate=s2.PINNED_BUNDLE_ID, endpoint="total", candidate_set=["a", "b"],
                  competing_predictions=["a faster", "b faster"], eval_budget=2,
                  measurement_plan_hash=digest(plan), verification_scope="END_TO_END",
                  evidence_source_mode="PIGGYBACK_BUSINESS", incumbent_baseline="a",
                  margin=1, model_family="M", preregistered_family=[s2.PINNED_BUNDLE_ID], null_success=0.5,
                  alternative_success=0.8, null_rationale="paired sign", invalid_reasons=["PREEMPTED"],
                  net_probe_value=0, economic_model=dict(gain=2, loss=1, cost=0, unit="us",
                                                        derivation_ref="paired"))
    decision = dict(action="a", predicted_direction="lower", predicted_gain=0,
                    abstain=False, rationale="baseline")
    return dict(ticket=ticket, measurement_contract=plan, regime_tag=regime,
                bare_decision=decision, v021_decision=dict(decision, action="a" if same else "b"),
                bundle_id=s2.PINNED_BUNDLE_ID, bundle_sha256=s2.PINNED_CHECKSUMS_SHA256,
                dedicated_npu_hours=0, v021_rv6=dict(reads=2, bytes=25, cards_opened=["ranking"]))


def replan(data, **changes):
    data["measurement_contract"].update(changes)
    data["ticket"]["measurement_plan_hash"] = digest(data["measurement_contract"])
    return data


class Ledger(unittest.TestCase):
    def setUp(self):
        tmp = fixture_dir()
        root = tmp.__enter__()
        self.addCleanup(tmp.__exit__, None, None, None)
        shadow = root / "proposals/shadow"
        for target, value in (("shadow_ledger.SHADOW", shadow), ("dry_run_evolve.ROOT", root),
                              ("dry_run_evolve.OUTPUT", root / "proposals")):
            override = patch("mk_sim.harness_staging." + target, value)
            override.start()
            self.addCleanup(override.stop)
        self.path = shadow / "ledger.jsonl"
        self.kw = dict(ledger=self.path)
        self.anchors = {}

    def add(self, data):
        result = s3.append("seal", canonical(data), **self.kw)
        self.anchors[data["ticket"]["ticket_id"]] = result["head"]
        return result

    def receipt(self, data, **changes):
        t = data["ticket"]
        return dict(dict(ticket_id=t["ticket_id"], measurement_plan_hash=t["measurement_plan_hash"],
                         anchor_head=self.anchors.get(t["ticket_id"]),
                         observed_metrics={"a": 10, "b": 7}), **changes)

    def observe(self, raw, kind="settle", **opts):
        return s3.append(kind, canonical(raw), ticket_id=raw["ticket_id"], **self.kw, **opts)

    def report(self, **opts):
        return s3.report(**self.kw, **opts)

    def test_empty_and_external_path(self):
        with patch.object(s3.os, "open", side_effect=AssertionError), \
                patch.object(Path, "mkdir", side_effect=AssertionError):
            r = self.report()
        self.assertEqual(r["total_tickets"], 0)
        self.assertEqual(r["anchor_head_verified"], "unanchored")
        self.assertFalse(r["overall_admission_authorized"])
        self.assertFalse(r["cohorts"])
        cli(s3.main, ["report", "--ledger", str(s3.SHADOW.parent / "external.jsonl")], 1)
        cli(s3.main, ["report", "--ledger", str(s3.SHADOW / "../escape")], 1)
        self.assertFalse(self.path.parent.exists())

    def test_cohorts_and_direction(self):
        for data, expected in [(seal(), "SUCCESS"), (seal(2, "higher_is_better"), "FAILURE"),
                               (seal(3), "SUCCESS"), (seal(4, regime="other"), "SUCCESS")]:
            self.add(data)
            result = self.observe(self.receipt(data), unhelpful_retrieval=True)
            self.assertEqual(result["outcome"], expected)
        r = self.report()
        self.assertEqual(set(r["cohorts"]), {digest(s3.cohort_contract(d)) for d in
                                             [seal(), seal(2, "higher_is_better"), seal(4, regime="other")]})
        reviews = [v["c1_review"][s2.PINNED_BUNDLE_ID] for v in r["cohorts"].values()]
        self.assertEqual(sorted(v["evidence_units"] for v in reviews), [1, 1, 2])
        self.assertFalse(any(v["eligible"] for v in reviews))
        self.assertEqual(r["unhelpful_retrieval_count"], 4)
        self.assertEqual(r["rv6_summary"], {"reads": 8, "bytes": 100, "cards_opened": 4,
                                            "median_reads": 2, "median_bytes": 25, "max_reads": 2,
                                            "max_bytes": 25, "total_cards_opened": 4})

    def test_global_duplicates(self):
        self.add(seal())
        for k in ("ticket_id", "unit_id"):
            data = seal(2, regime="other")
            data["ticket"][k] = seal()["ticket"][k]
            with self.assertRaises(ValueError):
                self.add(data)
        self.assertEqual(self.report()["total_tickets"], 1)

    def test_seal_refusals(self):
        for section, key, value in [(None, "dedicated_npu_hours", 1), (None, "bundle_id", "wrong"),
                                    (None, "bundle_sha256", "0" * 64), (None, "promotion", True),
                                    ("ticket", "evidence_source_mode", "VALUE_POSITIVE_LOCAL_PROBE"),
                                    ("ticket", "measurement_plan_hash", "0" * 64),
                                    ("ticket", "eval_budget", 0), ("v021_rv6", "reads", True),
                                    ("bare_decision", "abstain", 1), ("v021_rv6", "bytes", -1)]:
            data = seal()
            (data[section] if section else data)[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.add(data)
        self.assertFalse(self.path.exists())

    def test_strict_json(self):
        self.path.parent.mkdir(parents=True)
        for bad in (b'{"x":{"k":1,"k":2}}', b'NaN', b'Infinity', b'-Infinity', b'1e999'):
            with self.assertRaises(ValueError):
                s3.strict_json(bad)
            self.path.write_bytes(bad + b"\n")
            with self.assertRaises(ValueError):
                self.report()

    def test_tampering(self):
        self.add(seal())
        original = self.path.read_bytes()
        for section, key, value in [("bare_decision", "action", "b"), ("v021_rv6", "bytes", 30),
                                    (None, "seq", 2), (None, "prev_entry_sha256", "0"),
                                    (None, "entry_sha256", "a" * 64), (None, "freeze_sha256", "bad"),
                                    (None, "unexpected", 1)]:
            row = json.loads(original)
            (row[section] if section else row)[key] = value
            self.path.write_bytes(canonical(row) + b"\n")
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.report()

    def test_receipt_and_recomputed_hash(self):
        self.add(seal())
        for change in [dict(measurement_plan_hash="a" * 64), dict(anchor_head="bad"),
                       dict(paired_gain=1), dict(outcome="SUCCESS"), dict(observed_metrics={"a": True})]:
            with self.assertRaises(ValueError):
                self.observe(self.receipt(seal(), **change))
        with self.assertRaises(ValueError):
            s3.append("settle", canonical(self.receipt(seal(2))), ticket_id="1", **self.kw)
        raw = canonical(self.receipt(seal())) + b"\r\n"
        result = s3.append("settle", raw, ticket_id="1", **self.kw)
        self.assertEqual(result["receipt_sha256"], hashlib.sha256(raw).hexdigest())
        first, last = self.path.read_bytes().splitlines()
        for field in ("receipt_sha256", "outcome", "unknown"):
            row = json.loads(last)
            row[field] = "0" * 64
            del row["entry_sha256"]
            row["entry_sha256"] = digest(row)
            self.path.write_bytes(first + b"\n" + canonical(row) + b"\n")
            with self.assertRaises(ValueError):
                self.report()

    def test_ties_and_abstention(self):
        for i, b in enumerate([9, 10, 11, None]):
            data = seal(i, same=b is None)
            metrics = {"a": 10}
            if b is None:
                data["v021_decision"]["abstain"] = True
            else:
                metrics["b"] = b
            self.add(data)
            event = self.observe(self.receipt(data, observed_metrics=metrics))
            self.assertEqual(event["outcome"], "NEAR_TIE")
        self.assertEqual(event["paired_gain"], 0)
        self.assertEqual(self.report()["settled"], 4)

    def test_note_pending(self):
        self.add(seal())
        partial = self.receipt(seal(), observed_metrics={"a": 10})
        with self.assertRaisesRegex(ValueError, s3.UNOBSERVED):
            self.observe(partial)
        self.observe(partial, "note", notes="only a")
        r = self.report()
        self.assertEqual(r["pending"], 1)
        self.assertEqual(r["outcome_counts"], {"PENDING": 1})
        self.assertEqual(r["counterfactual_unobserved_notes"], 1)
        self.observe(self.receipt(seal()))
        with self.assertRaises(ValueError):
            self.observe(self.receipt(seal()))

    def test_infrastructure(self):
        self.add(seal())
        with self.assertRaises(ValueError):
            self.observe(self.receipt(seal()), invalid_reason="PREEMPTED")
        with self.assertRaises(ValueError):
            self.observe(self.receipt(seal(), invalid_reason="INFRA_FAILURE"), invalid_reason="INFRA_FAILURE")
        self.observe(self.receipt(seal(), invalid_reason="PREEMPTED", observed_metrics={}),
                     invalid_reason="PREEMPTED")
        self.assertEqual(self.report()["outcome_counts"], {"TECHNICAL_INVALID": 1})

    def test_anchor_and_truncation(self):
        head = self.add(seal())["head"]
        prefix = self.path.read_bytes()
        last = self.observe(self.receipt(seal(), anchor_head=head), anchor_head=head)["head"]
        self.assertTrue(self.report(anchor_head=head)["anchor_head_verified"])
        self.path.write_bytes(prefix)
        with self.assertRaises(s3.AnchorMismatch):
            self.report(anchor_head=last)
        with self.assertRaises(s3.AnchorMismatch):
            self.observe(self.receipt(seal()), anchor_head=last)
        self.assertEqual(self.path.read_bytes(), prefix)

    def test_exclusive_lock(self):
        lock = self.path.with_name(self.path.name + ".lock")
        lock.parent.mkdir(parents=True)
        lock.touch()
        with self.assertRaises(FileExistsError):
            self.add(seal())
        self.assertTrue(lock.exists())
        lock.unlink()
        self.add(seal())
        self.assertFalse(lock.exists())

    def test_no_selective_invalidation(self):
        self.add(seal())
        for metrics in ({"a": 1, "b": 100}, {"b": 100}):
            with self.assertRaisesRegex(ValueError, "cannot invalidate"):
                self.observe(self.receipt(seal(), observed_metrics=metrics, invalid_reason="PREEMPTED"),
                             invalid_reason="PREEMPTED")
        self.observe(self.receipt(seal(), observed_metrics={"b": 100}), "note")
        with self.assertRaisesRegex(ValueError, "cannot invalidate"):
            self.observe(self.receipt(seal(), observed_metrics={}, invalid_reason="PREEMPTED"),
                         invalid_reason="PREEMPTED")
        self.assertEqual(self.report()["pending"], 1)

    def test_closed_action_mapping(self):
        for keys in ({"a": "a", "b": "b"}, ["a", "b", "b"], ["a", "b", ""], ["a"],
                     ["a", "b", "outside"]):
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                self.add(replan(seal(), action_metric_keys=keys))
        for arm in ("bare_decision", "v021_decision"):
            data = replan(seal(), action_metric_keys=["a", "b", "outside"])
            data[arm]["action"] = "outside"
            with self.assertRaises(ValueError):
                self.add(data)
        self.add(seal())
        for kind, metrics in (("note", {"a": 2, "other": 1}), ("settle", {"a": 2, "b": 3, "other": 1})):
            with self.assertRaisesRegex(ValueError, "undeclared"):
                self.observe(self.receipt(seal(), observed_metrics=metrics), kind)

    def test_prior_observations_are_binding(self):
        self.add(seal())
        self.observe(self.receipt(seal(), observed_metrics={"a": 100}), "note")
        for kind, metrics in (("note", {"b": 90}), ("note", {"a": 10}),
                              ("settle", {"a": 10, "b": 90})):
            with self.assertRaisesRegex(ValueError, "prior observation"):
                self.observe(self.receipt(seal(), observed_metrics=metrics), kind)
        self.observe(self.receipt(seal(), observed_metrics={"a": 100.0}), "note")
        result = self.observe(self.receipt(seal(), observed_metrics={"a": 100, "b": 90}))
        self.assertEqual(result["outcome"], "SUCCESS")
        self.assertEqual(self.report()["valid_independent_units"], 1)
        lines = self.path.read_bytes().splitlines()
        row = json.loads(lines[-1])
        raw = json.loads(row["receipt_raw"])
        raw["observed_metrics"]["a"] = 10
        row["receipt_raw"] = canonical(raw).decode()
        row["receipt_sha256"] = hashlib.sha256(canonical(raw)).hexdigest()
        row.update(paired_gain=-80.0, outcome="FAILURE")
        del row["entry_sha256"]
        row["entry_sha256"] = digest(row)
        self.path.write_bytes(b"\n".join(lines[:-1] + [canonical(row)]) + b"\n")
        with self.assertRaisesRegex(ValueError, "prior observation"):
            self.report()

    def test_abstention_rules(self):
        with self.assertRaises(ValueError):
            self.add(replan(seal(), abstention_rule="arbitrary"))
        for rule in ("use_incumbent", "use_bare_action"):
            for arm in ("bare_decision", "v021_decision"):
                data = replan(seal(), abstention_rule=rule)
                data[arm].update(abstain=True, action="b")
                with self.assertRaisesRegex(ValueError, "abstention mismatch"):
                    self.add(data)
        data = replan(seal(), abstention_rule="use_bare_action")
        data["bare_decision"]["action"] = "b"
        data["v021_decision"]["abstain"] = True
        self.add(data)
        self.assertEqual(self.observe(self.receipt(data, observed_metrics={"b": 3}))["paired_gain"], 0)

    def test_complete_cohort_identity(self):
        for i, change in enumerate(({}, {"aggregation": "P99"}, {"comparison_window": "next"},
                                    {"metric_name": "other"}, {"workload_identity": "w2"},
                                    {"decimal_places": 3})):
            data = replan(seal(i), **change)
            self.add(data)
            self.observe(self.receipt(data))
        cohorts = self.report()["cohorts"]
        self.assertEqual(len(cohorts), 6)
        for cohort in cohorts.values():
            self.assertEqual(cohort["c1_review"][s2.PINNED_BUNDLE_ID]["evidence_units"], 1)

    def test_unbound_playbooks(self):
        for changes in (dict(playbook_candidate="other", preregistered_family=["other"]),
                        dict(playbook_baseline="bare")):
            data = seal()
            data["ticket"].update(changes)
            with self.assertRaisesRegex(ValueError, "unbound"):
                self.add(data)

    def test_decimal_margin(self):
        for i, direction in enumerate(("lower_is_better", "higher_is_better")):
            data = seal(i, direction)
            data["ticket"]["margin"] = 0.1
            self.add(data)
            result = self.observe(self.receipt(data, observed_metrics={"a": 1.1, "b": 1.0}))
            self.assertEqual(result["outcome"], "NEAR_TIE")
            self.assertEqual(result["paired_gain"], 0.1 if i == 0 else -0.1)
        self.assertEqual(self.report()["outcome_counts"], {"NEAR_TIE": 2})

    def test_lossless_decimal_precision(self):
        for bad_places in (-1, 7, True, "6"):
            with self.subTest(bad_places=bad_places), self.assertRaises(ValueError):
                self.add(replan(seal(10), decimal_places=bad_places))
        # Reject unsupported margin precision in raw SEAL JSON before float rounding.
        data_m = seal(11)
        raw_seal = canonical(data_m).replace(b'"margin":1', b'"margin":1.0000000000000001')
        with self.assertRaisesRegex(ValueError, "precision"):
            s3.append("seal", raw_seal, **self.kw)
        # Case 1: NOTE with 1.0000000000000001 rejected before float rounding; 1.000001 != 1.0 rejected.
        data1 = seal(12)
        head1 = self.add(data1)["head"]
        t1 = data1["ticket"]
        raw_note_bad = (
            f'{{"anchor_head":"{head1}","measurement_plan_hash":"{t1["measurement_plan_hash"]}",'
            f'"observed_metrics":{{"a":1.0000000000000001}},"ticket_id":"12"}}'
        ).encode("utf-8")
        with self.assertRaisesRegex(ValueError, "precision"):
            s3.append("note", raw_note_bad, ticket_id="12", **self.kw)
        self.observe(self.receipt(data1, observed_metrics={"a": 1.000001}), "note")
        with self.assertRaisesRegex(ValueError, "prior observation"):
            self.observe(self.receipt(data1, observed_metrics={"a": 1.0, "b": 0.5}))
        # Case 2: 1.2 - 0.19999999999999996 rejected before rounding; valid 6-dp 1.2 - 0.199999 -> SUCCESS.
        data2 = seal(13)
        head2 = self.add(data2)["head"]
        t2 = data2["ticket"]
        raw_settle_bad = (
            f'{{"anchor_head":"{head2}","measurement_plan_hash":"{t2["measurement_plan_hash"]}",'
            f'"observed_metrics":{{"a":1.2,"b":0.19999999999999996}},"ticket_id":"13"}}'
        ).encode("utf-8")
        with self.assertRaisesRegex(ValueError, "precision"):
            s3.append("settle", raw_settle_bad, ticket_id="13", **self.kw)
        ok = self.observe(self.receipt(data2, observed_metrics={"a": 1.2, "b": 0.199999}))
        self.assertEqual(ok["outcome"], "SUCCESS")
        self.assertEqual(ok["paired_gain"], 1.000001)

    def test_required_seal_anchor_and_coverage(self):
        first = self.add(seal())["head"]
        second = self.add(seal(2, regime="prefill"))["head"]
        for kind, metrics in (("note", {"a": 10}), ("settle", {"a": 10, "b": 7})):
            raw = self.receipt(seal(), observed_metrics=metrics)
            del raw["anchor_head"]
            with self.assertRaisesRegex(ValueError, "seal anchor"):
                self.observe(raw, kind)
            with self.assertRaisesRegex(ValueError, "seal anchor"):
                self.observe(dict(raw, anchor_head=second), kind)
        partial = self.path.parent / "receipt.json"
        partial.write_bytes(canonical(self.receipt(seal(), observed_metrics={"a": 10})))
        cli(s3.main, ["note", "--ticket-id", "1", "--ledger", str(self.path), "--receipt",
                      str(partial), "--anchor-head", second])
        last = self.observe(self.receipt(seal()))["head"]
        self.assertFalse(self.report()["anchor_covers_full_ledger"])
        prefix = self.report(anchor_head=first)
        self.assertTrue(prefix["anchor_head_verified"])
        self.assertFalse(prefix["anchor_covers_full_ledger"])
        self.assertTrue(self.report(anchor_head=last)["anchor_covers_full_ledger"])
        self.assertEqual(prefix["pending_regimes"], ["prefill"])
        self.assertEqual(prefix["settled_regimes"], ["decode"])
        self.assertEqual(prefix["valid_independent_units"], 1)
        self.assertEqual(prefix["c1_diagnostic_note"], "Per-cohort C1 only; cross-cohort multiplicity "
                         "is NOT adjusted and remains diagnostic.")

    def test_version_and_utc_are_hashed_and_validated(self):
        self.add(seal())
        self.observe(self.receipt(seal(), observed_metrics={"a": 10}), "note")
        self.observe(self.receipt(seal()))
        lines = self.path.read_bytes().splitlines()
        for line in lines:
            event = json.loads(line)
            self.assertEqual(event["ledger_version"], 1)
            self.assertTrue(event["created_at_utc"].endswith("Z"))
            self.assertEqual(event.pop("entry_sha256"), digest(event))
        for key, value in (("ledger_version", 2), ("ledger_version", True),
                           ("created_at_utc", "2025-02-30T12:30:00Z"), ("created_at_utc", "bad")):
            row = json.loads(lines[0])
            row[key] = value
            del row["entry_sha256"]
            row["entry_sha256"] = digest(row)
            self.path.write_bytes(canonical(row) + b"\n")
            with self.assertRaises(ValueError):
                self.report()

    def test_post_lock_path_recheck(self):
        lock = self.path.with_name(self.path.name + ".lock")
        original = s3._check_no_links_in_ancestry

        def reject_after_lock(path):
            if lock.exists():
                raise ValueError("changed path")
            original(path)

        with patch.object(s3, "_check_no_links_in_ancestry", side_effect=reject_after_lock):
            with self.assertRaisesRegex(ValueError, "changed path"):
                self.add(seal())
        self.assertFalse(self.path.exists())
        self.assertFalse(lock.exists())
