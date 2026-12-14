"""Offline Option A audit. The only export is a disposable roundtrip."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile

from . import lineage
from .contracts import ROOT, digest, load, require
from .dry_run_evolve import safe_path

PINNED_BUNDLE_ID = "PROP-RUNTIME-V0.2.1-5ff74411af5bec76"
PINNED_CHECKSUMS_SHA256 = "5ff74411af5bec764ef80e630606e2b9fb056070abcc86ca19c80c03580a493f"
MERGED_PROPOSAL_PREFIX = "PROP-MERGED-V1-"
BUNDLE = ROOT / "proposals/runtime_views" / PINNED_BUNDLE_ID
CHECKSUMS = "checksums.sha256"
DRAFT = "DRAFT_SKILL_INACTIVE.md"
FORBIDDEN = {"runtime_manifest.json", "runtime_gate_report.json", CHECKSUMS,
             "candidate.json", "constitution.json", "HARNESS_POLICY.yaml"}
PERMISSIONS = dict(option="Option A (explicit-invoke on-demand Skill)",
                   status="STAGED_INACTIVE", promotion="FORBIDDEN", read_only_payload=True,
                   allowed_read_scope="bundle_dir_only",
                   hooks=[], auto_triggers=[], write_tools_allowed=False, network_allowed=False,
                   execution_allowed=False, runtime_permission_enforcement_verified=False)


def _check_no_links_in_ancestry(path):
    for part in (path, *path.parents):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        require(not os.path.islink(part) and not stat.S_ISLNK(info.st_mode)
                and not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT,
                "link or reparse point: " + str(part))


def _entries(raw):
    entries = {}
    seen = set()
    for line in raw.decode("ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  ((?:runtime_cards/)?[A-Za-z0-9_-]+\.(?:md|json))", line)
        require(match, "unsafe checksum entry")
        sha, name = match.groups()
        require(name.casefold() not in seen, "duplicate checksum path")
        seen.add(name.casefold())
        entries[name] = sha
    require(len(entries) == 17, "expected 17 checksums")
    return entries


def _verify_tree(directory, expected):
    _check_no_links_in_ancestry(directory)
    files = {}
    for item in directory.iterdir():
        _check_no_links_in_ancestry(item)
        if item.name == "runtime_cards":
            require(item.is_dir(), "missing card directory")
            for card in item.iterdir():
                _check_no_links_in_ancestry(card)
                files["runtime_cards/" + card.name] = card
        else:
            files[item.name] = item
    require(files.keys() == expected.keys(), "unexpected file set")
    for name, path in files.items():
        require(path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected[name],
                "checksum mismatch: " + name)


def _source():
    path = safe_path(BUNDLE / CHECKSUMS)
    _check_no_links_in_ancestry(path)
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == PINNED_CHECKSUMS_SHA256, "wrong checksum pin")
    entries = _entries(raw)
    _verify_tree(BUNDLE, {**entries, CHECKSUMS: PINNED_CHECKSUMS_SHA256})
    cards = {k: v for k, v in entries.items() if k.startswith("runtime_cards/") and k.endswith(".md")}
    require(len(cards) == 14 and set(entries) - cards.keys() ==
            {DRAFT, "runtime_manifest.json", "runtime_gate_report.json"}, "wrong payload")
    export = {"SKILL.md": entries[DRAFT], **cards}
    require(not any(Path(k).name in FORBIDDEN for k in export), "governance export")
    return export


def audit_bundle():
    export = _source()
    gates = load(BUNDLE / "runtime_gate_report.json")
    manifest = load(BUNDLE / "runtime_manifest.json")
    rv = ("RV1_determinism", "RV2_semantic_fidelity", "RV3_isolation",
          "RV4_budget", "RV5_cross_regime_hygiene")
    require(all(gates[k] == "PASS" for k in rv), "runtime gate failed")
    # The frozen view stores governance fields in the manifest.
    for key, value in (("EG5", "BLOCKED_MISSING_EVIDENCE"), ("promotion", "FORBIDDEN")):
        require(manifest[key] == value and gates.get(key, value) == value, key)
    matches = list((ROOT / "proposals").glob(MERGED_PROPOSAL_PREFIX + "*"))
    require(len(matches) == 1, "expected one merged proposal")
    candidate = load(safe_path(matches[0] / "candidate.json"))
    patch = load(safe_path(matches[0] / "inverse.json"))
    require(digest(candidate) == manifest["parent_candidate_digest"], "wrong merged candidate")
    parent = lineage.rollback(candidate, patch)
    require(parent == load("playbook/modeling_patterns.json") and digest(parent) == patch["parent"],
            "wrong restored playbook")
    return dict(result="PASS", bundle_id=PINNED_BUNDLE_ID, checksums_sha256=PINNED_CHECKSUMS_SHA256,
                verified_files=17, runtime_gates={k: gates[k] for k in rv}, EG5=manifest["EG5"],
                promotion=manifest["promotion"], export_manifest=sorted(export),
                permissions=PERMISSIONS, restored_parent_sha256=digest(parent))


def _outside(path):
    resolved = path.resolve()
    module = Path(__file__).resolve().parent
    require(not any(resolved.is_relative_to(p.resolve()) for p in
                    (ROOT, module, module.parents[3], Path.home() / ".agents", Path.home() / ".gemini"))
            and not {".agents", ".gemini"}.intersection(x.casefold() for x in resolved.parts),
            "unsafe temporary directory")


def verify_rollback_roundtrip():
    report = audit_bundle()
    export = _source()
    _outside(Path(tempfile.gettempdir()))
    with tempfile.TemporaryDirectory(prefix="s2_optA_audit_") as tmp:
        directory = Path(tmp)
        _outside(directory)
        _check_no_links_in_ancestry(directory)
        pkg = directory / "skill_pkg"
        pkg.mkdir()
        (pkg / "runtime_cards").mkdir()
        for name in export:
            source = BUNDLE / (DRAFT if name == "SKILL.md" else name)
            shutil.copyfile(source, pkg / name)
        _verify_tree(pkg, export)
        shutil.rmtree(pkg)
        require(not pkg.exists() and not os.path.lexists(pkg), "rollback residue")
    require(_source() == export, "source changed")
    return dict(report, rollback="PASS", residue=False, source_reverified=True)


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--audit-only", action="store_true")
    group.add_argument("--verify-rollback", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = audit_bundle() if args.audit_only else verify_rollback_roundtrip()
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(json.dumps(dict(result="FAIL", error=str(exc))))
        return 1
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
