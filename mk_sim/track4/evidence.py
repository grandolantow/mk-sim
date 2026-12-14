"""Fail closed on data opens, including tar member extraction by v6."""
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import sys

from mk_sim.v6 import evidence as ev

OUT = ev.ROOT / "outputs/mk-sim-track4-20261212"
PARAMS = ev.RESULTS / "frozen_params.json"
SOURCE = "a3d8afc452d04c21379f31f2280afd1c6fa803fc87794c2dbde77fb6dbbf4001"
PAYLOAD = "ba17e02185bce5d51aee93817f4e330fe9522ce8552b5d6c153edced8b99f76b"
PLAN = "32a5c8ac98e907f276e252664a0c5707b9f24fad9cd14cbcd9b95401150700c9"
MK = ev.ROOT / "simulator/mk-sim"
LOCAL = ev.PULLED / "p9b-sub28-20261211"
UPSTREAM = ev.DS7 / "ds7-116-p9b-sub28-8card-evidence"
TARS = {UPSTREAM / name for name in ("capture-evidence.tgz", "diag-evidence.tgz")}


def frozen():
    payload, checksum = ev.unseal(PARAMS)
    if checksum != PAYLOAD or ev.simulator_sha256() != SOURCE:
        raise ValueError("Wave 3.2 binding mismatch")
    return payload


def destination(root, name):
    root = Path(root).resolve()
    path = (root / name).resolve()
    if (OUT.resolve() != OUT or not root.is_relative_to(OUT)
            or not path.is_relative_to(root) or path == root
            or ":" in str(path.relative_to(root))):
        raise PermissionError(path)
    return path


class Writer:
    def __init__(self, root=OUT, stage="baseline"):
        self.root, self.stage = root, stage

    def write(self, name, data):
        path = destination(self.root, name)
        if path.suffix == ".plan":
            if self.stage != "certify" or path.parent != self.root or not isinstance(data, bytes):
                raise PermissionError("only certification exports plans")
            raw = data
        elif path.suffix == ".json":
            raw = (json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+"\n").encode()
        else:
            raise PermissionError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = destination(self.root, str(path.relative_to(self.root))+".tmp")
        with tmp.open("xb") as stream:
            stream.write(raw)
        os.replace(tmp, path)


def inputs():
    return {ev.PLANNER_PATH.parents[1]/"acceptance/summarize_10t_mk_profile.py",
            ev.PLANNER_PATH.parents[1]/"acceptance/estimate_10t_owner_schedule.py", PARAMS, ev.PLANNER_PATH, MK/"run_v6.py", ev.G0/"wave7.plan",
            LOCAL/"w8-owner-opt-wave-p9b.plan", LOCAL/"capture/flags.env", *TARS,
            ev.one(ev.G0.glob("mk-tile-profile/device_0/worker_*/metadata/static_sync_*_earliest_ready.json")),
            ev.one((ev.PULLED/"tmp").glob("wave7-applied-trace.*/runs/*/mk-tile-maps/origin-device0-*.json")),
            ev.one(LOCAL.glob("capture/mk-tile-maps/origin-device0-*.json")),
            ev.one(LOCAL.glob("capture/mk-tile-profile/device_0/worker_*/metadata/static_sync_*_critical_path.json"))}


class ProcessReadAudit:
    def __init__(self, stage):
        self.stage = stage
        self.allowed = inputs()
        self.allowed.update(Path(importlib.util.cache_from_source(str(p))) for p in tuple(self.allowed)
                            if p.suffix==".py")
        if stage == "certify":
            self.allowed.add(ev.TRACK1_FILES[-1])
        self.blocked, self.reads = [], {}
        self.active = True
        sys.addaudithook(self._event)

    def _event(self, event, args):
        if not self.active or event not in ("open", "mk_sim.v6.archive_member"):
            return
        if isinstance(args[0], int):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        key = path.as_posix()
        if event == "open":
            if args[2] & 3 == os.O_WRONLY and path.is_relative_to(OUT):
                return
            source = (path.is_relative_to(MK/"mk_sim") or path.is_relative_to(Path(sys.base_prefix)/"Lib"))
            allowed = (path in self.allowed or source and path.suffix in (".py", ".pyc", ".pyd"))
        else:
            member = PurePosixPath(args[1])
            key += "::"+str(member)
            allowed = (path in TARS and not member.is_absolute() and ".." not in member.parts
                       and (str(member) == "artifacts.sha256" or
                            ("w8-physical" in member.parts and ev.STATIC.fullmatch(member.name)
                             and (member.name == "capture.json" or member.name.startswith("prepared-static-sync-")))))
        if not allowed:
            self.blocked.append(key)
            raise PermissionError(f"{self.stage}: outside static input set: {key}")
        self.reads[key] = self.reads.get(key, 0)+1

    def finish(self):
        self.active = False
        return dict(stage=self.stage, pid=os.getpid(), read_open_counts=self.reads,
                    blocked_read_attempts=self.blocked, silicon_timing_reads=0)
