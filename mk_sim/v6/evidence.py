"""Static archive ingestion and field-level timing input registry."""

from dataclasses import dataclass, field
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path, PurePosixPath
import re
import sys
import tarfile

from .ir import ProfileReceipt


ROOT = Path(__file__).resolve().parents[4]
ARCHIVE = ROOT / "outputs/mk-sim-v6-archive-20261211"
PULLED = ARCHIVE / "pulled-116"
RESULTS = ARCHIVE / "v6_sim_results_wave32"
FROZEN_WAVE31 = ARCHIVE / "v6_sim_results_wave31"
EXP118 = ROOT / "outputs/mk-sim-118-exp-20261212"
M0_BODY_SUMMARY = EXP118 / "microbench_compact/microbench_summary.json"
FROZEN_WAVE3 = ARCHIVE / "v6_sim_results_wave3"
FROZEN_WAVE24 = ARCHIVE / "v6_sim_results_wave24"
LIVE_ABBA = ARCHIVE / "live-118-abba-p9b"
FROZEN_WAVE23 = ARCHIVE / "v6_sim_results_wave23"
FROZEN_WAVE22 = ARCHIVE / "v6_sim_results_wave22"
FROZEN_WAVE21 = ARCHIVE / "v6_sim_results_wave21"
FROZEN_WAVE2 = ARCHIVE / "v6_sim_results_wave2_frozen"
FROZEN_RESULT_TREES = (FROZEN_WAVE2, FROZEN_WAVE21, FROZEN_WAVE22, FROZEN_WAVE23, FROZEN_WAVE24, FROZEN_WAVE3, LIVE_ABBA, FROZEN_WAVE31)
DS7 = ROOT / ".glm53-integration/mk-dspark-118"
PLANNER_PATH = DS7 / "examples/models/glm_5_3_flash/decode_255k/dspark/optimize_w8_plan.py"
TRACK1_FILES = (ROOT/"simulator/mk-sim/mk_sim/a5_resource_theory.py",
                ROOT/"simulator/mk-sim/mk_sim/theoretical_bounds.py",
                ROOT/"simulator/mk-sim/run_a5_theory_v6.py",
                ARCHIVE/"track1_a5_theory_v6.json")
HISTORICAL_CATALOG = ARCHIVE/"historical_datasets_nov21_dec09.json"
G0 = DS7 / "ds7-116-wave7-applied-trace/frames"
VERSIONS = {
    "P6": ("p6-nuclear", "p6", 67085, 80257, 7848, "28db7442cb53a15af740b31552b951a2c6d8c938ee7f63d10945443b4d97bc40"),
    "P7-B": ("p7b-sub30", "p7b", 63600, 76909, 7848, "a102f2ee59e1b0b962dd3e796c7d4360b7c2bb4070e10a039b4838d155bbe582"),
    "P8-B": ("p8b-sub29", "p8b", 64925, 79342, 8304, "a6c97409a09aaa0ed27e9e5105d4461e1f3d949f1332b1a811dd8692113656fb"),
    "P9-B": ("p9b-sub28", "p9b", 64743, 79158, 8304, "32a5c8ac98e907f276e252664a0c5707b9f24fad9cd14cbcd9b95401150700c9"),
}
WAVE7_PLAN_HASH = "328b06cf860b1b4854259b887b6f08c76641efd7f33a00c7f9654064689cd07c"
HOLDOUT_STEMS = tuple(stem for stem, *_ in VERSIONS.values())
HOLDOUT_TIMING_FILES = frozenset({"tile-profile.csv", "plan-summary.json", "summary.json"})
STATIC = re.compile(
    r"(?:origin-device\d+-[\w-]+\.json|static_sync_\d+_\d+_\d+_(?:critical_path|earliest_ready)\.json|"
    r"prepared-static-sync-\d+-\d+-\d+\.json|capture\.json|"
    r"flags\.env|artifacts\.sha256|[\w-]+\.plan)"
)


def digest(raw):
    return sha256(raw).hexdigest()


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def ensure_writable(path):
    resolved = path.resolve()
    if (not resolved.is_relative_to(RESULTS.resolve())
            or any(resolved.is_relative_to(frozen.resolve()) for frozen in FROZEN_RESULT_TREES)
            or any(resolved == protected.resolve() for protected in TRACK1_FILES)):
        raise PermissionError(f"frozen archive is read-only: {resolved}")


def protected_hashes():
    fingerprints = {}
    for path in TRACK1_FILES:
        with path.open("rb") as stream:
            fingerprints[path.relative_to(ROOT).as_posix()] = sha256_file(stream)
    return fingerprints


def sha256_file(stream):
    checksum = sha256()
    for chunk in iter(lambda: stream.read(1024*1024), b""):
        checksum.update(chunk)
    return checksum.hexdigest()


def write_json(path, data):
    ensure_writable(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def seal(path, payload):
    checksum = digest(canonical(payload))
    write_json(path, {"sha256": checksum, "payload": payload})
    return checksum


def unseal(path):
    obj = json.loads(path.read_bytes())
    if digest(canonical(obj["payload"])) != obj["sha256"]:
        raise ValueError(f"SHA256 mismatch in {path}")
    return obj["payload"], obj["sha256"]


@dataclass
class SplitGuard:
    holdout_timing_reads: int = 0
    blocked_holdout_requests: int = 0
    reads: dict = field(default_factory=dict)

    def check_static(self, name):
        path = PurePosixPath(str(name).replace("\\", "/"))
        if ".." in path.parts or not STATIC.fullmatch(path.name):
            self.blocked_holdout_requests += 1
            raise PermissionError(f"outside static evidence allowlist: {path}")

    def _record(self, key, raw):
        self.reads[str(key)] = {"sha256": digest(raw), "bytes": len(raw)}
        return raw

    def static(self, path):
        self.check_static(path)
        return self._record(path.relative_to(ROOT).as_posix(), path.read_bytes())

    def members(self, path, accept):
        with tarfile.open(path, "r|*") as archive:
            for member in archive:
                if member.isfile() and accept(PurePosixPath(member.name)):
                    self.check_static(member.name)
                    sys.audit("mk_sim.v6.archive_member", str(path), member.name)
                    data = archive.extractfile(member).read()
                    yield member.name, self._record(f"{path.relative_to(ROOT).as_posix()}::{member.name}", data)


class ProcessReadAudit:
    """Observe interpreter file opens and extraction of allowed tar members."""

    def __init__(self, stage):
        self.stage = stage
        self.open_counts = {}
        self.blocked = []
        self.experiment_reads = 0
        self.non_allowlisted = 0
        self.experiment = EXP118.resolve().as_posix().casefold()
        self.summary = M0_BODY_SUMMARY.resolve().as_posix().casefold()
        self.active = True
        sys.addaudithook(self._event)

    def _event(self, event, args):
        if not self.active or event not in ("open", "mk_sim.v6.archive_member"):
            return
        name = args[0]
        if not isinstance(name, (str, bytes)):
            return
        if isinstance(name, bytes):
            name = name.decode(errors="replace")
        name = name.replace("\\", "/")
        flags = args[2] if event == "open" else 0
        write_only = event == "open" and flags & 3 == 1
        member = args[1] if event == "mk_sim.v6.archive_member" else None
        path = PurePosixPath(member or name)
        qualified = os.path.abspath(name).replace("\\", "/").lower()
        holdout = any(stem in qualified for stem in HOLDOUT_STEMS)
        archive = path.name in ("capture-evidence.tgz", "diag-evidence.tgz")
        protected_stage = self.stage in ("fit", "predict", "zero-shot", "optimize")
        key = name if member is None else f"{name}::{member}"
        resolved = Path(name).resolve().as_posix().casefold().removeprefix("//?/")
        paths = [qualified, resolved]
        if member is not None:
            paths.append(Path(member).resolve().as_posix().casefold().removeprefix("//?/"))
        if any(x == self.experiment or x.startswith(self.experiment + "/") for x in paths):
            allowed = (self.stage == "fit" and event == "open" and flags & 3 == os.O_RDONLY
                       and resolved == self.summary and qualified == self.summary)
            if protected_stage and not allowed:
                self.blocked.append(key)
                raise PermissionError(f"{self.stage}: forbidden experiment read {key}")
            self.experiment_reads += 1
            self.non_allowlisted += int(not allowed)
        if write_only:
            return
        external = any(x in candidate for candidate in paths for x in (
            "/live-118-abba-p9b/", "/outputs/52/", "/outputs/glm/", "/outputs/zhiyuanglm53/",
            "/mhc-branches/", "/diag-opt-unpacked/", "/v6_sim_results_wave2",
            "/v6_sim_results_wave3/", "/v6_sim_results_wave31/", "/p9b_4arm_compact/", "/118-bs4-c60436/", "/118-night/",
        ))
        bs4 = "/night-20261204-bs4/" in qualified
        if protected_stage and (external or path.name == HISTORICAL_CATALOG.name
                                or (bs4 and (self.stage != "zero-shot" or not STATIC.fullmatch(path.name)))
                                or path.name.lower().endswith("_score.json")):
            self.blocked.append(name if member is None else f"{name}::{member}")
            raise PermissionError(f"{self.stage}: forbidden historical score read {self.blocked[-1]}")
        if self.stage == "fit" and path.name == TRACK1_FILES[-1].name:
            self.blocked.append(name)
            raise PermissionError(f"fit: forbidden Track 1 export read {name}")
        unconditional_timing = path.name.lower() in ("tile-profile.csv", "plan-summary.json")
        if unconditional_timing or (holdout and (self.stage == "fit" or not (archive or STATIC.fullmatch(path.name)))):
            self.blocked.append(name if member is None else f"{name}::{member}")
            raise PermissionError(f"{self.stage}: forbidden holdout read {self.blocked[-1]}")
        self.open_counts[key] = self.open_counts.get(key, 0) + 1

    def finish(self):
        self.active = False
        # The audit hook runs before open/extract, so the blocked requests
        # cannot contribute bytes to training, prediction or scoring.
        timing_reads = sum(count for key, count in self.open_counts.items()
                           if any(stem in key.lower() for stem in HOLDOUT_STEMS)
                           and PurePosixPath(key.rsplit("::",1)[-1]).name in HOLDOUT_TIMING_FILES)
        return {"experiment_root_reads": self.experiment_reads,
                "non_allowlisted_experiment_reads": self.non_allowlisted,
                "stage": self.stage, "holdout_timing_reads": timing_reads,
                "blocked_read_attempts": self.blocked, "read_open_counts": self.open_counts}


def simulator_sha256():
    modules = sorted(Path(__file__).parent.glob("*.py"))
    files = [*modules, ROOT / "simulator/mk-sim/run_v6.py", PLANNER_PATH]
    return digest(canonical({p.relative_to(ROOT).as_posix(): digest(p.read_bytes()) for p in files}))


@dataclass
class Bundle:
    version: str
    native: dict
    origin: list
    plan: bytes
    flags: dict
    artifacts: dict
    applied: dict
    captures: dict
    capture_prepared_ranks: int = 0
    stock_capture: dict | None = None
    stock_captures: dict = field(default_factory=dict)


def one(items):
    item, = items
    return item


def parse_flags(raw):
    return {key.strip(): value.strip().strip("'\042")
            for line in raw.decode().splitlines() if "=" in line and not line.lstrip().startswith("#")
            for key, value in [line.removeprefix("export ").split("=", 1)]}


def _prepared(path, guard):
    files = dict(guard.members(path, lambda p: "w8-physical" in p.parts and p.name.endswith(".json")
                               and (p.name == "capture.json" or p.name.startswith("prepared-static-sync-"))))
    if not files:
        return {}, {}
    captures, reference, shared = {}, None, None
    for name, raw in files.items():
        if not name.endswith("/capture.json"):
            continue
        capture = json.loads(raw)
        rec = capture["native_prepare"]
        pid, rank = capture["pid"], capture["rank"]
        native = files[f"{name.rsplit('/', 1)[0]}/native-prepare/"
                       f"prepared-static-sync-{pid}-{rec['graph_id']}-{rec['revision']}.json"]
        if rank in captures or digest(native) != rec["sha256"]:
            raise ValueError(f"invalid native prepare receipt on rank {rank}")
        normalized = native
        for field, value in (("prepare_pid", pid), ("prepare_revision", rec["revision"])):
            pattern = rb'("' + field.encode() + rb'"\s*:\s*)' + str(value).encode() + rb'(?=\s*[,}])'
            normalized, count = re.subn(pattern, rb"\g<1>0", normalized, count=1)
            if count != 1:
                raise ValueError(f"incorrect native {field} on rank {rank}")
        if reference is None:
            reference, shared = digest(normalized), json.loads(native)
        if digest(normalized) != reference:
            raise ValueError(f"native prepare structure differs on rank {rank}")
        captures[rank] = capture
    if set(captures) != set(range(8)):
        raise ValueError(f"incomplete physical capture {path}")
    return shared, captures


def load_bundle(version, guard):
    if version == "G0":
        return Bundle(version,
                      json.loads(guard._record("G0 rank0 static_sync", one(G0.glob(
                          "mk-tile-profile/device_0/worker_*/metadata/static_sync_*_earliest_ready.json")).read_bytes())),
                      json.loads(guard.static(one((PULLED / "tmp").glob(
                          "wave7-applied-trace.*/runs/*/mk-tile-maps/origin-device0-*.json")))),
                      guard.static(G0 / "wave7.plan"), {}, {}, {}, {})
    if version == "R1":
        directory = PULLED / "runs/wave9abcd-local2-short-capture.EArmUpTd"
        sync = one(directory.glob("mk-tile-profile/device_0/worker_*/metadata/static_sync_*_critical_path.json"))
        plan = ROOT / "outputs/dspark/116-wave9abcd-20261209/pulled/w8-owner-opt.plan"
        raw = guard.static(plan)
        if digest(raw) != "2810dbf32cc46b9358d0bbaa65a1a1e9e919219e3319de46a1fdd1f5be206f33":
            raise ValueError("Wave 9D plan SHA256 mismatch")
        return Bundle(version, json.loads(guard.static(sync)),
                      json.loads(guard.static(one(directory.glob("mk-tile-maps/origin-device0-*.json")))),
                      raw, {}, {}, {}, {})
    stem, suffix, _, _, _, expected = VERSIONS[version]
    local = PULLED / f"{stem}-20261211"
    upstream = DS7 / f"ds7-116-{stem}-8card-evidence"
    plan_name = f"w8-owner-opt-wave-{suffix}.plan"
    plan = guard.static(local / plan_name)
    if digest(plan) != expected:
        raise ValueError(f"{version} plan SHA256 mismatch against reviewed inventory")
    sync = one(local.glob("capture/mk-tile-profile/device_0/worker_*/metadata/static_sync_*_critical_path.json"))
    origin = one(local.glob("capture/mk-tile-maps/origin-device0-*.json"))
    cap = upstream / "capture-evidence.tgz"
    manifest = one(raw for _, raw in guard.members(cap, lambda p: str(p) == "artifacts.sha256"))
    artifacts = {}
    for line in manifest.decode().splitlines():
        checksum, path = line.split(maxsplit=1)
        if not re.fullmatch("[a-f0-9]{64}", checksum):
            raise ValueError(f"malformed sha256 for {path}")
        artifacts[path] = checksum
    captured, stock_captures = _prepared(cap, guard) if version in ("P8-B", "P9-B") else ({}, {})
    applied, captures = (_prepared(upstream / "diag-evidence.tgz", guard)
                         if version != "P6" else ({}, {}))
    native = json.loads(guard.static(sync))
    for other in (captured, applied):
        if other:
            fields = ("counters_before",)
            node_fields = ("id", "op_id", "tile_id", "successors", "notify_before", "wait_before")
            if (any(other[k] != native[k] for k in fields)
                    or any(any(a[k] != b[k] for k in node_fields)
                           for a, b in zip(other["nodes"], native["nodes"], strict=True))):
                raise ValueError(f"{version} prepared DAG differs from native dependencies")
    flags = parse_flags(guard.static(local / "capture/flags.env"))
    return Bundle(version, native, json.loads(guard.static(origin)), plan, flags, artifacts,
                  applied, captures, len(stock_captures), stock_captures.get(0), stock_captures)


def historical_structure(guard):
    """Read only static evidence from the catalogued local Tier-A BS4 frame."""
    root = ROOT/"outputs/night-20261204-bs4/li-aiv4/production/candidate"
    paths = sorted(root.glob("static-profile/device_*/worker_*/metadata/static_sync_*_*_8_earliest_ready.json"))
    pending = {"cohort": "45L", "selector": "Tier-A",
               "status": ("Static 45L mhc-branches/measure captured locally under "
                          "outputs/mk-sim-118-exp-20261212/pulled-45l/. Native lowering deferred "
                          "to a dedicated frontend wave for non-origin static/DOT reconciliation."),
               "catalog_locator": HISTORICAL_CATALOG.relative_to(ROOT).as_posix(),
               "required": ["native static_sync", "matching origin map", "queue policy or applied plan",
                            "endpoint and capture identity"]}
    if len(paths) != 8 or any(not path.is_file() for path in paths):
        return None, pending
    rank_digests = {}
    for rank, path in enumerate(paths):
        raw = guard.static(path)
        rank_digests[rank] = digest(raw)
        if rank == 0:
            native = json.loads(raw)
    if len(set(rank_digests.values())) != 1:
        raise ValueError("the BS4 static queues differ across the captured ranks")
    ops = max(n["op_id"] for n in native["nodes"] if n["op_id"] != 65535)+1
    pid = paths[0].name.removeprefix("static_sync_").split("_", 1)[0]
    origins = sorted((paths[0].parents[4]/"graphs").glob(f"origin-device0-{pid}-*.json"))
    origin, origin_hash = one((doc, digest(raw)) for p in origins if
                              len(doc := json.loads(raw := guard.static(p))) == ops)
    return (Bundle("Z-Structure BS4", native, origin, b"", {}, {}, {}, {}),
            {"catalog_id": "bs4-li-aiv4", "native_sha256_by_rank": rank_digests, "origin_sha256": origin_hash,
             "graph_id": native["graph_id"],
             "workload": {"layers": 78, "batch_per_rank": 4, "TP": 1, "EP": 8, "DP": 8,
                          "hidden": 6144, "prefix_tokens": 257920, "quantization": "W4A4/MXFP8"}}), pending


def _trace_events(raw, graph):
    queues = [[] for _ in range(96)]
    markers = {}
    for line in raw.splitlines():
        if not line.startswith(b"X "):
            continue
        _, role, ident, _, lane, start, duration, *_ = line.split()
        op, tile = map(int, ident.split(b"_"))
        lane, start, duration = int(lane), int(start), int(duration)
        if tile in (7777, 8888):
            markers[lane, tile] = duration
        elif tile == 9999:
            if queues[lane]:
                queues[lane][-1][-1] = duration
        else:
            expected = b"aic_op" if lane < 32 else b"aiv_op"
            if role != expected:
                raise ValueError(f"G0 trace role mismatch on lane {lane}")
            queues[lane].append([op, tile, start, duration, markers.pop((lane, 7777), 0),
                                 markers.pop((lane, 8888), 0), 0])
    for lane, queue in enumerate(queues):
        for event, tile in zip(queue, graph.given_plan.lanes[lane], strict=True):
            if tuple(event[:2]) != (graph.tile_op[tile], graph.tile_local[tile]):
                raise ValueError(f"G0 trace identity mismatch on lane {lane}")
    return tuple(tuple(tuple(e) for e in lane) for lane in queues)


def wave7_profiles(graph, guard):
    for rank in range(8):
        path = one(G0.glob(f"mk-tile-profile/device_{rank}/worker_*/raw/aicore/raw_profile_aicore_static*.data"))
        static = one(G0.glob(f"mk-tile-profile/device_{rank}/worker_*/metadata/static_sync_*_earliest_ready.json"))
        graph_bytes = guard._record(f"G0 rank{rank} static_sync", static.read_bytes())
        sync = json.loads(graph_bytes)
        offsets = sync["queue_offsets"]
        lanes = tuple(tuple(sync["queue_tiles"][a:b]) for a, b in zip(offsets, offsets[1:]))
        if lanes != graph.given_plan.lanes:
            raise ValueError(f"G0 rank {rank} queue mismatch")
        raw = guard._record(path.relative_to(ROOT).as_posix(), path.read_bytes())
        yield ProfileReceipt(rank, digest(graph_bytes), digest(raw), _trace_events(raw, graph))

# A leaf in one approved independent fixture. No inventory-wide timing scan.
MICRO_FIELDS = {
    "k1_w13": ("M0", "ds7-116-k1-w13w2-evidence/summary.json", "/w13/timing/balanced-128/w13-nz/candidate_us_per_layer", "8-bank one-op replay, per site"),
    "k1_w2": ("M0", "ds7-116-k1-w13w2-evidence/summary.json", "/w2/timing/balanced-128/w2-nz/candidate_us_per_layer", "8-bank one-op replay, per site"),
    "k1_w13_bytes": ("M0", "ds7-116-k1-w13w2-evidence/summary.json", "/w13/timing/balanced-128/w13-nz/useful_weight_and_scale_bytes_per_layer", "balanced 128 rows"),
    "k1_w2_bytes": ("M0", "ds7-116-k1-w13w2-evidence/summary.json", "/w2/timing/balanced-128/w2-nz/useful_weight_and_scale_bytes_per_layer", "balanced 128 rows"),
    "k4_local_stock": ("M0", "ds7-116-k4-b8-combine-evidence/summary.json", "/performance/row_candidate_vs_stock/uniform~1direct=0~1finalize=0~1t32/stock_p50_us", "single card local readiness"),
    "k4_local": ("M0", "ds7-116-k4-b8-combine-evidence/summary.json", "/performance/row_candidate_vs_stock/uniform~1direct=0~1finalize=0~1t32/candidate_p50_us", "single card local readiness"),
    "k5_chain_stock": ("M0", "ds7-116-k5-mhc88-evidence/summary.json", "/timing/primary/chain/stock_p50_us_per_site", "chained mixed mHC consumer, per site"),
    "k5_chain": ("M0", "ds7-116-k5-mhc88-evidence/summary.json", "/timing/primary/chain/candidate_p50_us_per_site", "chained mixed mHC consumer, per site"),
    "k6_stock": ("M0", "ds7-116-k6-kda-zerocopy-evidence/summary.json", "/timing/combined_59_layer/stock_p50_us", "59-layer isolated S0 chain"),
    "k6": ("M0", "ds7-116-k6-kda-zerocopy-evidence/summary.json", "/timing/combined_59_layer/candidate_p50_us", "59-layer isolated S0 chain"),
    "k7_qb": ("M0", "ds7-116-k7-qb-quant-evidence/summary.json", "/qb_card3/stock_and_candidate_p50_us/1", "9 banks; isolated launch includes wrapper"),
    "k7_expand": ("M1", "ds7-116-wave8a-evidence/card0-summary.json", "/expand/255K/new_us", "isolated launch; context differs from 8960"),
    "k7_expand_stock": ("M1", "ds7-116-wave8a-evidence/card0-summary.json", "/expand/255K/old_us", "isolated launch; context differs from 8960"),
    "k8_qkv": ("M0", "ds7-118-k8-panelnz-evidence/summary.json", "/fastest_exact/kda_qkv/candidate_p50_us_per_layer", "rotating independent weights"),
    "k8_kda_o": ("M0", "ds7-118-k8-panelnz-evidence/summary.json", "/fastest_exact/kda_o/candidate_p50_us_per_layer", "rotating independent weights"),
    "k8_c8_o": ("M0", "ds7-118-k8-panelnz-evidence/summary.json", "/fastest_exact/c8_o/candidate_p50_us_per_layer", "rotating independent weights"),
    "k9_local_stock": ("M0", "ds7-118-k9-combine-finalize-evidence/summary.json", "/cases/8~1uniform/k9_a/timing/baseline_p50_us_per_slot", "chain including finalize; loopback only"),
    "k9_local": ("M0", "ds7-118-k9-combine-finalize-evidence/summary.json", "/cases/8~1uniform/k9_a/timing/candidate_p50_us_per_slot", "chain including finalize; loopback only"),
    "k10_chain": ("M0", "ds7-118-k10-kda-fgb-evidence/summary.json", "/cases/chain/metrics/candidate_p50_us_per_layer", "8-layer cold split plus reduce and relay"),
    "k10_fgb": ("M0", "ds7-118-k10-kda-fgb-evidence/summary.json", "/cases/single/metrics/candidate_p50_us_per_layer", "cold FGB split and reduce followed by two stock FB/GB projections"),
    "k10_short": ("M0", "ds7-118-k10-kda-fgb-evidence/summary.json", "/cases/short/metrics/candidate_p50_us_per_call", "rotating single-op"),
    "k11_qb": ("M0", "ds7-118-k11-panelnz-ext-evidence/summary.json", "/reported_configs/c8_q_b/candidate_p50_us_per_layer", "rotating independent weights"),
    "k11_qa": ("M0", "ds7-118-k11-panelnz-ext-evidence/summary.json", "/reported_configs/c8_q_a/candidate_p50_us_per_layer", "rotating independent weights"),
    "k11_dense_up": ("M0", "ds7-118-k11-panelnz-ext-evidence/summary.json", "/reported_configs/dense_gate_up/candidate_p50_us_per_layer", "rotating independent weights"),
    "k11_dense_down": ("M0", "ds7-118-k11-panelnz-ext-evidence/summary.json", "/reported_configs/dense_down/candidate_p50_us_per_layer", "rotating independent weights"),
    "k12_s0_delta": ("M0", "ds7-118-k12-direct-conv-evidence/summary.json", "/cases/sd_dense_matrix/timing/59_layer_kernel_only/paired_p50_saving_us", "cold 59-layer kernel-only delta; staged copy removed by the graph"),
    "k14_split2": ("M0", "ds7-118-k14-sfa-splits2-evidence/summary.json", "/variants/split2/candidate_p50_us_per_layer", "8-stage chain split plus combine"),
    "k14_split4": ("M0", "ds7-118-k14-sfa-splits2-evidence/summary.json", "/variants/split4/candidate_p50_us_per_layer", "8-stage chain split plus combine"),
    "k16_post": ("M0", "ds7-118-k16-mhc-fast-evidence/summary.json", "/operators/post/variants/register_64t/chain/candidate_p50_us", "8-site chain"),
    "k16_proj": ("M0", "ds7-118-k16-mhc-fast-evidence/summary.json", "/operators/proj/variants/fp32_nz/chain/candidate_p50_us", "8-site cold projection chain"),
    "k2_router": ("M0", "ds7-118-k2v2-router-evidence/summary.json", "/results_by_cube_tiles/16/cold_l2_abba/8/fused_us_per_layer", "8-layer router including route construction"),
    "k13_up": ("M0", "ds7-118-k13-shared-panelnz-evidence/summary.json", "/panel_configs/shared_gate_up/0/timing/candidate_p50_us_per_layer", "rotating shared gate/up"),
    "k13_down": ("M0", "ds7-118-k13-shared-panelnz-evidence/summary.json", "/panel_configs/shared_down/1/timing/candidate_p50_us_per_layer", "rotating shared down TN192/TK1024"),
    "k16_proj_saving": ("M0", "ds7-118-k16-mhc-fast-evidence/summary.json", "/operators/proj/variants/fp32_nz/chain/paired_saving_p50_us", "8-site paired per-site savings"),
    "k16_post_saving": ("M0", "ds7-118-k16-mhc-fast-evidence/summary.json", "/operators/post/variants/register_64t/chain/paired_saving_p50_us", "8-site paired per-site savings"),
    "k17_local": ("M0", "ds7-118-k17-lmhead-evidence/summary.json", "/arm_2a/local/variants/bf16_panel_nz/timing/candidate/p50_us", "local shard GEMM only"),
    "k17_dp8": ("M0", "ds7-118-k17-lmhead-evidence/summary.json", "/arm_2a/dp8/timing/candidate/p50_us", "max-rank DP8 gather/GEMM/all-to-all"),
    'k8_qkv_stock': ('M0', 'ds7-118-k8-panelnz-evidence/summary.json', '/fastest_exact/kda_qkv/stock_p50_us_per_layer', 'same rotating ABBA fixture as candidate'),
    'k8_qkv_paired': ('M0', 'ds7-118-k8-panelnz-evidence/summary.json', '/fastest_exact/kda_qkv/paired_delta_p50_us_per_layer', 'same rotating ABBA fixture as candidate'),
    'k8_kda_o_stock': ('M0', 'ds7-118-k8-panelnz-evidence/summary.json', '/fastest_exact/kda_o/stock_p50_us_per_layer', 'same rotating ABBA fixture as candidate'),
    'k8_kda_o_paired': ('M0', 'ds7-118-k8-panelnz-evidence/summary.json', '/fastest_exact/kda_o/paired_delta_p50_us_per_layer', 'same rotating ABBA fixture as candidate'),
    'k8_c8_o_stock': ('M0', 'ds7-118-k8-panelnz-evidence/summary.json', '/fastest_exact/c8_o/stock_p50_us_per_layer', 'same rotating ABBA fixture as candidate'),
    'k8_c8_o_paired': ('M0', 'ds7-118-k8-panelnz-evidence/summary.json', '/fastest_exact/c8_o/paired_delta_p50_us_per_layer', 'same rotating ABBA fixture as candidate'),
    'k7_tiny_quant_stock': ('M0', 'ds7-116-k7-qb-quant-evidence/summary.json', '/tiny_mx_quant_card3/stock_and_candidate_p50_us/serial_16_launches_per_call/0', 'amortized 16 launches per call'),
    'k7_tiny_quant_candidate': ('M0', 'ds7-116-k7-qb-quant-evidence/summary.json', '/tiny_mx_quant_card3/stock_and_candidate_p50_us/serial_16_launches_per_call/1', 'amortized 16 launches per call'),
    's0_59_layer_s0_to_o_stock': ('M1', 'ds7-118-s0-direct-mx-evidence/summary.json', '/timing/59_layer_s0_to_o/direct_p50_us_per_layer', 'independent 59_layer_s0_to_o ABBA, per layer'),
    's0_59_layer_s0_to_o_candidate': ('M1', 'ds7-118-s0-direct-mx-evidence/summary.json', '/timing/59_layer_s0_to_o/fused_p50_us_per_layer', 'independent 59_layer_s0_to_o ABBA, per layer'),
    's0_59_layer_s0_to_o_paired': ('M1', 'ds7-118-s0-direct-mx-evidence/summary.json', '/timing/59_layer_s0_to_o/paired_delta_p50_us_per_layer', 'independent 59_layer_s0_to_o ABBA, per layer'),
    's0_single_layer_s0_mx_stock': ('M1', 'ds7-118-s0-direct-mx-evidence/summary.json', '/timing/single_layer_s0_mx/direct_p50_us_per_layer', 'independent single_layer_s0_mx ABBA, per layer'),
    's0_single_layer_s0_mx_candidate': ('M1', 'ds7-118-s0-direct-mx-evidence/summary.json', '/timing/single_layer_s0_mx/fused_p50_us_per_layer', 'independent single_layer_s0_mx ABBA, per layer'),
    's0_single_layer_s0_mx_paired': ('M1', 'ds7-118-s0-direct-mx-evidence/summary.json', '/timing/single_layer_s0_mx/paired_delta_p50_us_per_layer', 'independent single_layer_s0_mx ABBA, per layer'),
    's0_single_layer_s0_to_o_stock': ('M1', 'ds7-118-s0-direct-mx-evidence/summary.json', '/timing/single_layer_s0_to_o/direct_p50_us_per_layer', 'independent single_layer_s0_to_o ABBA, per layer'),
    's0_single_layer_s0_to_o_candidate': ('M1', 'ds7-118-s0-direct-mx-evidence/summary.json', '/timing/single_layer_s0_to_o/fused_p50_us_per_layer', 'independent single_layer_s0_to_o ABBA, per layer'),
    's0_single_layer_s0_to_o_paired': ('M1', 'ds7-118-s0-direct-mx-evidence/summary.json', '/timing/single_layer_s0_to_o/paired_delta_p50_us_per_layer', 'independent single_layer_s0_to_o ABBA, per layer'),
    's0_59_layer_s0_mx_stock': ('M1', 'ds7-118-s0-direct-mx-evidence/summary.json', '/timing/59_layer_s0_mx/direct_p50_us_per_layer', 'independent 59_layer_s0_mx ABBA, per layer'),
    's0_59_layer_s0_mx_candidate': ('M1', 'ds7-118-s0-direct-mx-evidence/summary.json', '/timing/59_layer_s0_mx/fused_p50_us_per_layer', 'independent 59_layer_s0_mx ABBA, per layer'),
    's0_59_layer_s0_mx_paired': ('M1', 'ds7-118-s0-direct-mx-evidence/summary.json', '/timing/59_layer_s0_mx/paired_delta_p50_us_per_layer', 'independent 59_layer_s0_mx ABBA, per layer'),
    'k2_router_stock': ('M0', 'ds7-118-k2v2-router-evidence/summary.json', '/results_by_cube_tiles/16/cold_l2_abba/8/stock_us_per_layer', '8-layer router including route construction'),
    'k10_short_stock': ('M0', 'ds7-118-k10-kda-fgb-evidence/summary.json', '/cases/short/metrics/stock_p50_us_per_call', 'cold per FB/GB call'),
}


def _field(data, pointer):
    for key in pointer.split("/")[1:]:
        key = key.replace("~1", "/").replace("~0", "~")
        data = data[int(key)] if isinstance(data, list) else data[key]
    if isinstance(data, bool) or not isinstance(data, (int, float)):
        raise ValueError(f"expected numeric calibration leaf at {pointer}")
    return data


PURE_BODY_FIELDS = {
    "k1_w2_body": ("k1_w2_panelnz_8layer_cold", "0:glm53_10t_w2_mxfp4_k1_panelnz", 8),
    "k10_splitk_body": ("k10_1layer_cold_l2", "0:glm53_10t_kda_fgb_splitk_w8", 6),
    "k10_reduce_body": ("k10_1layer_cold_l2", "1:glm53_10t_kda_fgb_reduce_epilogue_w8", 6),
    "k14_split4_body": ("k14_1layer_cold_l2", "0:glm53_10t_sfa_k14_split4", 6),
    "k14_combine4_body": ("k14_1layer_cold_l2", "1:glm53_10t_sfa_k14_combine4", 6),
}


def micro_anchors(guard):
    files, anchors = {}, {}
    for name, (split, relative, pointer, scope) in MICRO_FIELDS.items():
        if relative not in files:
            path = DS7 / relative
            raw = guard._record(path.relative_to(ROOT).as_posix(), path.read_bytes())
            files[relative] = json.loads(raw), digest(raw)
        data, checksum = files[relative]
        anchors[name] = {"split": split, "source": relative, "sha256": checksum,
                         "pointer": pointer, "scope": scope, "value": _field(data, pointer)}
    source = M0_BODY_SUMMARY.relative_to(ROOT).as_posix()
    raw = guard._record(source, M0_BODY_SUMMARY.read_bytes())
    checksum = digest(raw)
    if checksum != "e5b71d32fd606f842dac4e0ca0ee4fd99b1b13a89d938e5d83cf23540ebc7593":
        raise ValueError("unexpected M0 body summary SHA256")
    data = json.loads(raw)
    measurement = "body_tile_median_us_med"
    for name, (benchmark, operation, frames) in PURE_BODY_FIELDS.items():
        bench = data["benchmarks"][benchmark]
        profile = bench["profile"]
        op = profile["ops_median"][operation]
        prefix = f"/benchmarks/{benchmark}/profile"
        pointer = f"{prefix}/ops_median/{operation}/{measurement}"
        value = _field(data, pointer)
        if (not isfinite(value) or value <= 0 or profile["frame_count"] != frames
                or f"{op['op_id']}:{op['op_name']}" != operation):
            raise ValueError(f"invalid M0 anchor {pointer}")
        anchors[name] = {
            "split": "M0", "is_pure_body": True, "measurement": measurement,
            "source": source, "pointer": pointer, "sha256": checksum, "value": value,
            "frame_count": frames, "tile_count": op["tile_count"],
            "body_event_count": op["body_event_count"], "l2_flushed": bench["l2_flushed"],
            "scope": "8-layer weight rotation" if frames == 8 else "cold L2",
        }
        if name == "k14_split4_body":
            anchors[name].update(whole_chain_body_span_us=profile["body_span_median_us"],
                                 diagnostic_pointer=prefix + "/body_span_median_us")
    return anchors


microbenchmarks = micro_anchors

def p4_reference(guard):
    """G1 whole-graph reference and four P1.5 routing scenarios."""
    path = DS7 / "ds7-116-p4-full-8card-evidence/summary.json"
    raw = guard._record(path.relative_to(ROOT).as_posix(), path.read_bytes())
    row = json.loads(raw)["diag"]["trial1_traces_ms"]["graph_device"]
    if row["count"] != 256:
        raise ValueError("G1 P4 trial1 must have 256 rank samples")
    windows = []
    route_dir = ROOT / "outputs/mk-sim-track1-20261210/p15-116-routing-capture"
    for step in (8, 12, 16, 20):
        path = route_dir / f"w8_routing_receipt_step{step}.json"
        groups = json.loads(guard._record(path.relative_to(ROOT).as_posix(),
                                         path.read_bytes()))["per_rank_layer_groups"]
        if set(groups) != set(map(str, range(8))) or {len(x) for x in groups.values()} != {75}:
            raise ValueError("incomplete G1 routing window")
        for slot in range(75):
            if sum(x[slot][-1] for x in groups.values()) != 1024:
                raise ValueError("G1 EP8 probability routes are not conserved")
            if any(len(x[slot]) != 7 or x[slot] != sorted(x[slot]) for x in groups.values()):
                raise ValueError("G1 prefix-sum routing geometry mismatch")
        windows.append({"step": step, "slots": 75, "ranks": 8, "route_assignments_per_slot": 1024,
                        "per_rank_layer_groups": groups})
    return row["p50_ms"], windows
