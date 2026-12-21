"""Robust V4 M=32 DSpark-7 AICore trace archive loader.

Fixes all three loader pitfalls identified in the Wave 5 Astra XHigh forensic audit:
1. Dynamic detection of the first ``glm53_b8_receive_fused`` operator
   (``op_id=73`` in V4 graphs; NEVER hardcodes legacy ``op_id=93``!).
2. Joint ``(case, worker_pid, device_id)`` matching across paired main
   ``.tar.gz`` and ``_maps.tar.gz`` archives (NEVER uses blind ``next()``!).
3. Operator identity resolution by ``op_id`` + execution queue identity
   (handles ``mega_matmulA5_fp8_2d`` <-> ``tiled_matmulA5_fp8_transB_matmul``,
   ``mega_rms_norm_rope_scatter`` <-> ``rms_norm_rope_scatter``,
   ``glm53_b8_routes/send/combine`` <-> ``glm53_b8_inbox``, etc.).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
import hashlib
from pathlib import Path
import re
import statistics
import tarfile
from typing import Any, Iterator

DEFAULT_ARCHIVE_DIR = Path("2026-12-20_m32_dspark7_v4_traces")

# Canonical case registry mapping logical case name -> (main_tar, maps_tar_or_None, prefix, clean_receipt_path, cap_label, arm)
CASE_SPECS: dict[str, dict[str, Any]] = {
    "wave4a_arm_b": {
        "main_tar": "wave4a.tar.gz",
        "maps_tar": "wave4a_maps.tar.gz",
        "prefix": "wave4a/profile/",
        "clean_member": "wave4a/receipts/wave4a_arm_b_balanced_clean.json",
        "arm": "B",
        "counter_cap": None,  # Cap OFF
        "policy": "critical_path",
        "expected_ranks": [0],
    },
    "wave4a_arm_a": {
        "main_tar": "wave4a.tar.gz",
        "maps_tar": "wave4a_maps.tar.gz",
        "prefix": "wave4a/arm_a_sealed/profile/",
        "clean_member": "wave4a/arm_a_sealed/receipts/wave4a_arm_a_clean.json",
        "arm": "A",
        "counter_cap": None,  # Cap OFF
        "policy": "critical_path",
        "expected_ranks": [0],
    },
    "wave4d_arm_b": {
        "main_tar": "wave4d.tar.gz",
        "maps_tar": "wave4d_maps.tar.gz",
        "prefix": "wave4d/default/profile/",
        "clean_member": "wave4d/default/receipts/wave4d_arm_b_clean.json",
        "arm": "B",
        "counter_cap": 32,
        "policy": "earliest_ready",
        "expected_ranks": [0],
    },
    "wave4d_arm_a": {
        "main_tar": "wave4d.tar.gz",
        "maps_tar": "wave4d_maps.tar.gz",
        "prefix": "wave4d/profile/",
        "clean_member": "wave4d/receipts/wave4d_arm_a_clean.json",
        "arm": "A",
        "counter_cap": 32,
        "policy": "earliest_ready",
        "expected_ranks": [0],
    },
    "wave5_b24": {
        "main_tar": "wave5_b24.tar.gz",
        "maps_tar": None,
        "prefix": "wave5/run/b24/",
        "clean_member": "wave5/run/b24/receipts/wave5_arm_b_clean.json",
        "arm": "B",
        "counter_cap": 24,
        "policy": "earliest_ready",
        "expected_ranks": list(range(8)),
    },
    "wave5_b32": {
        "main_tar": "wave5_b32.tar.gz",
        "maps_tar": None,
        "prefix": "wave5/run/b32/",
        "clean_member": "wave5/run/b32/receipts/wave5_arm_b_clean.json",
        "arm": "B",
        "counter_cap": 32,
        "policy": "earliest_ready",
        "expected_ranks": list(range(8)),
    },
    "wave5b_nosampler": {
        "main_tar": "wave5b_w5b_nosampler.tar.gz",
        "maps_tar": None,
        "prefix": "wave5b/run/w5b_nosampler/",
        "clean_member": "wave5b/run/w5b_nosampler/receipts/wave5_arm_b_clean.json",
        "arm": "B",
        "counter_cap": 32,
        "policy": "earliest_ready",
        "expected_ranks": list(range(8)),
    },
}

# Clean-only case (no raw .data trace collected due to cutoff)
CLEAN_ONLY_CASES: dict[str, dict[str, Any]] = {
    "wave5b_pin": {
        "main_tar": "wave5b_w5b_pin.tar.gz",
        "clean_member": "wave5b/run/w5b_pin/receipts/wave5_arm_b_clean.json",
        "arm": "B",
        "counter_cap": 32,
        "policy": "earliest_ready",
    }
}

# Regexes keyed by (device_id, worker_pid)
_RE_RAW = re.compile(r"device_(\d+)/worker_(\d+)/raw/aicore/raw_profile_aicore_static_(\d+)_(\d+)_(\d+)_(\d+)\.data$")
_RE_SYNC = re.compile(r"device_(\d+)/worker_(\d+)/metadata/static_sync_(\d+)_(\d+)_(\d+)_([a-z_]+)\.json$")
_RE_OPS = re.compile(r"device_(\d+)/worker_(\d+)/metadata/static_ops_(\d+)_(\d+)_(\d+)_(\d+)\.txt$")
_RE_PSTAT = re.compile(r"device_(\d+)/worker_(\d+)/metadata/profile_static_(\d+)_(\d+)_(\d+)_(\d+)\.json$")
_RE_ORIGIN = re.compile(r"origin-device(\d+)-(\d+)-[0-9a-f]+\.json$")


def classify_op_family(origin_op: str, origin_kernel: str, runtime_name: str) -> str:
    """Classify an operator into canonical V4 M=32 calibration families."""
    rt = runtime_name or ""
    op = origin_op or ""
    kn = origin_kernel or ""

    if rt == "glm53_10t_w13_cube_ub_k1_panelnz" or "w13" in rt:
        return "W13"
    if rt == "glm53_10t_k8_panelnz_w8":
        return "K8"
    if rt == "glm53_10t_mhc_batch_splitk_fused_w8":
        return "mHC"
    if rt == "glm53_10t_k13_shared_panelnz_w8":
        return "K13_shared"
    if rt == "pkg2_w2_a":
        return "W2_A"
    if rt == "pkg2_w2_b":
        return "W2_B"
    if rt == "glm53_10t_w2_mxfp4_k1_panelnz":
        return "W2_raw"
    if rt == "pkg2_combine_a_push":
        return "Combine_A"
    if rt == "glm53_b8_combine_fast":
        return "Combine_B"
    if rt == "kv_quant_sparse_flash_attention":
        return "SFA"
    if rt == "glm53_10t_kda_s0_factors_direct_pool_conv_v3_mxquant":
        return "KDA_S0"
    if rt == "glm53_10t_moe_finalize_mhc_post_w8":
        return "Finalize_Post_64t"
    if rt in ("glm53_10t_router_splitk_w8", "glm53_10t_router_reduce_topk_w8"):
        return "Router"
    if rt == "glm53_b8_receive_fused" or op == "glm53_b8_receive_fused":
        return "Receive"
    if rt == "glm53_b8_inbox":
        # Distinguish origin role when needed while keeping unified Inbox family
        return "Inbox"
    if rt in ("glm53_10t_kda_fgb_splitk_w8", "glm53_10t_kda_fgb_reduce_epilogue_w8"):
        return "KDA_FGB"
    if rt == "tiled_matmulA5_fp8_transB_matmul" or kn == "mega_matmulA5_fp8_2d":
        return "MatMul_FP8"
    if rt == "glm53_10t_swiglu_mxfp8_packed_w8":
        return "SwiGLU"
    if rt == "k16_post_register_64t":
        return "PostReg_64t"
    if rt in (
        "glm53_10t_c8_cast_hidden_w8",
        "glm53_10t_c8_indexer_quant_retain_w8",
        "glm53_10t_li_m8_local_topk",
        "glm53_10t_li_m8_merge_topk",
        "glm53_10t_li_m8_score_shards",
        "expand_pool_topk_and_append_tail",
        "indexer_decode_prepare_weights",
    ):
        return "Indexer_C8_LI"
    if rt == "glm53_10t_k11_panelnz_ext_w8":
        return "K11_ext"
    if rt in ("tiled_dynamic_mx_quant_mxfp4_mk", "tiled_dynamic_mx_quant_mk"):
        return "MXQuant"
    if rt in ("tiled_matmul_columnmajorA5", "tiled_matmul_transpose"):
        return "MatMul_Other"
    if rt in ("rms_norm_rope_scatter", "rms_norm_forward", "mhc_boundary_forward"):
        return "Norm_Rope_Boundary"
    return "Other"


@dataclass(frozen=True)
class TraceKey:
    """Unique identifier joining main archive and _maps archive entries."""
    case: str
    worker_pid: int
    device_id: int


@dataclass(frozen=True)
class OpIdentity:
    """Joined operator metadata resolved strictly by op_id + queue identity."""
    op_id: int
    layer: int
    origin_op: str
    origin_kernel: str
    runtime_name: str
    family: str
    inputs: tuple[Any, ...]
    outputs: tuple[Any, ...]


@dataclass
class TraceRef:
    """Archive member locations for one verified (case, worker_pid, device_id) trace."""
    key: TraceKey
    main_tar: Path
    maps_tar: Path
    raw_member: str
    sync_member: str
    ops_member: str
    profile_static_member: str
    origin_member: str
    graph_id: int
    timestamp: str
    policy: str
    counter_cap: int | None
    arm: str


@dataclass
class CleanReceiptSummary:
    """Exact Clean Arm measurement recomputed from rank_stats across 3 reps."""
    case: str
    arm: str
    counter_cap: int | None
    policy: str
    step_itl_ms: float
    main_graph_ms: float
    outside_ms: float
    rep_step_ms: tuple[float, ...]
    rep_graph_ms: tuple[float, ...]
    n_reps: int
    n_ranks: int


@dataclass
class ParsedTraceSummary:
    """Complete per-trace hardware execution summary verified against static_sync."""
    ref: TraceRef
    clock_mhz: float
    first_receive_op_id: int
    all_receive_op_ids: tuple[int, ...]
    op_id_93_runtime_name: str
    op_count: int
    node_count: int
    event_count: int
    lane_count: int
    lane_mismatches: int
    id_mismatches: int
    role_mismatches: int
    non_positive_durations: int
    policy: str
    counter_cap_pass_delta: int
    first_start_ns: int
    last_end_ns: int
    span_ms: float
    first_recv_start_ns: int
    first_recv_end_ns: int
    first_recv_max_tile_ms: float
    post_first_recv_ms: float
    # Per-op-family aggregates (all durations in ms / us)
    family_stats: dict[str, dict[str, Any]]
    # Compact alias mapping proving origin <-> runtime join
    origin_runtime_aliases: dict[str, list[str]]
    # Per-op-id exact stats for DAG critical-path analysis
    first_recv_all_tile_stats: dict[str, float]
    # Per-lane busy/wait/idle breakdown
    lane_busy_mean_ms: float
    lane_busy_max_ms: float
    lane_aic_busy_mean_ms: float
    lane_aic_busy_max_ms: float
    lane_aiv_busy_mean_ms: float
    lane_aiv_busy_max_ms: float


def _match_origin_member(
    origin_candidates: list[tuple[str, int, int]],
    device_id: int,
    worker_pid: int,
) -> str:
    hits = [m for m, dev, pid in origin_candidates if dev == device_id and pid == worker_pid]
    if len(hits) != 1:
        raise ValueError(
            f"Expected exactly 1 origin JSON for (device={device_id}, pid={worker_pid}), got {hits}"
        )
    return hits[0]


def discover_trace_refs(archive_dir: Path | str = DEFAULT_ARCHIVE_DIR) -> list[TraceRef]:
    """Discover all 28 trace references using joint (case, worker_pid, device_id) matching."""
    root = Path(archive_dir)
    refs: list[TraceRef] = []

    for case, spec in CASE_SPECS.items():
        main_tar = root / spec["main_tar"]
        maps_tar = root / spec["maps_tar"] if spec["maps_tar"] else main_tar
        prefix = spec["prefix"]

        with tarfile.open(main_tar, "r:gz") as tf_main:
            main_names = [n for n in tf_main.getnames() if n.startswith(prefix)]

        if maps_tar == main_tar:
            maps_names = main_names
        else:
            with tarfile.open(maps_tar, "r:gz") as tf_maps:
                maps_names = [n for n in tf_maps.getnames() if n.startswith(prefix)]

        # Index by (device_id, worker_pid)
        raw_idx: dict[tuple[int, int], tuple[str, int, str]] = {}
        for n in main_names:
            m = _RE_RAW.search(n)
            if not m:
                continue
            dev, pid, fpid, fdev, gid, ts = m.groups()
            if dev != fdev or pid != fpid:
                raise ValueError(f"Mismatched raw filename identity: {n}")
            key = (int(dev), int(pid))
            if key in raw_idx:
                raise ValueError(f"Duplicate raw trace in case={case} for {key}: {n} vs {raw_idx[key][0]}")
            raw_idx[key] = (n, int(gid), ts)

        sync_idx: dict[tuple[int, int], tuple[str, str]] = {}
        ops_idx: dict[tuple[int, int], str] = {}
        pstat_idx: dict[tuple[int, int], str] = {}
        origin_cands: list[tuple[str, int, int]] = []

        for n in maps_names:
            if (m := _RE_SYNC.search(n)):
                dev, pid, fpid, fdev, _gid, pol = m.groups()
                if dev == fdev and pid == fpid:
                    sync_idx[(int(dev), int(pid))] = (n, pol)
            elif (m := _RE_OPS.search(n)):
                dev, pid, fpid, fdev, _gid, _ts = m.groups()
                if dev == fdev and pid == fpid:
                    ops_idx[(int(dev), int(pid))] = n
            elif (m := _RE_PSTAT.search(n)):
                dev, pid, fpid, fdev, _gid, _ts = m.groups()
                if dev == fdev and pid == fpid:
                    pstat_idx[(int(dev), int(pid))] = n
            elif (m := _RE_ORIGIN.search(n)):
                dev, pid = m.groups()
                origin_cands.append((n, int(dev), int(pid)))

        found_ranks = sorted(dev for dev, _ in raw_idx)
        if found_ranks != spec["expected_ranks"]:
            raise ValueError(f"Case {case}: expected ranks {spec['expected_ranks']}, found {found_ranks}")

        for (dev, pid), (raw_mem, gid, ts) in sorted(raw_idx.items()):
            sync_mem, pol = sync_idx[(dev, pid)]
            ops_mem = ops_idx[(dev, pid)]
            pstat_mem = pstat_idx[(dev, pid)]
            orig_mem = _match_origin_member(origin_cands, dev, pid)
            refs.append(
                TraceRef(
                    key=TraceKey(case=case, worker_pid=pid, device_id=dev),
                    main_tar=main_tar,
                    maps_tar=maps_tar,
                    raw_member=raw_mem,
                    sync_member=sync_mem,
                    ops_member=ops_mem,
                    profile_static_member=pstat_mem,
                    origin_member=orig_mem,
                    graph_id=gid,
                    timestamp=ts,
                    policy=pol,
                    counter_cap=spec["counter_cap"],
                    arm=spec["arm"],
                )
            )

    return refs


def load_clean_receipts(archive_dir: Path | str = DEFAULT_ARCHIVE_DIR) -> dict[str, CleanReceiptSummary]:
    """Recompute exact Clean Arm step/main-graph/outside medians across all cases."""
    root = Path(archive_dir)
    out: dict[str, CleanReceiptSummary] = {}
    all_specs = {**CASE_SPECS, **CLEAN_ONLY_CASES}
    for case, spec in all_specs.items():
        tar_path = root / spec["main_tar"]
        with tarfile.open(tar_path, "r:gz") as tf:
            doc = json.loads(tf.extractfile(spec["clean_member"]).read().decode("utf-8"))
        reps = doc["clean_reps"]
        rep_steps, rep_graphs, rep_outs = [], [], []
        n_ranks = 0
        for r in reps:
            rs = list(r["rank_stats"].values()) if isinstance(r["rank_stats"], dict) else r["rank_stats"]
            n_ranks = len(rs)
            s = statistics.median(float(v["step_median_ms"]) for v in rs)
            g = statistics.median(float(v["graph_median_ms"]) for v in rs)
            rep_steps.append(s)
            rep_graphs.append(g)
            rep_outs.append(s - g)
        out[case] = CleanReceiptSummary(
            case=case,
            arm=spec["arm"],
            counter_cap=spec["counter_cap"],
            policy=spec["policy"],
            step_itl_ms=statistics.median(rep_steps),
            main_graph_ms=statistics.median(rep_graphs),
            outside_ms=statistics.median(rep_outs),
            rep_step_ms=tuple(rep_steps),
            rep_graph_ms=tuple(rep_graphs),
            n_reps=len(reps),
            n_ranks=n_ranks,
        )
    return out


def build_op_identities(
    origin_ops: list[dict[str, Any]],
    static_ops: list[str],
    sync_nodes: list[dict[str, Any]],
) -> tuple[list[OpIdentity], dict[str, list[str]]]:
    """Join origin-device JSON and static_ops strictly by op_id + queue presence."""
    if len(origin_ops) != len(static_ops):
        raise ValueError(f"origin_ops ({len(origin_ops)}) != static_ops ({len(static_ops)})")

    present_op_ids = {int(nd["op_id"]) for nd in sync_nodes}
    identities: list[OpIdentity] = []
    aliases: dict[str, set[str]] = defaultdict(set)

    for idx, (orig, rt_name) in enumerate(zip(origin_ops, static_ops, strict=True)):
        op_id = int(orig["op_id"])
        if op_id != idx:
            raise ValueError(f"Non-contiguous origin op_id={op_id} at index={idx}")
        if op_id not in present_op_ids:
            # Keep record for index alignment even if folded/dead
            pass
        op_name = str(orig.get("op", ""))
        kern_name = str(orig.get("kernel", ""))
        fam = classify_op_family(op_name, kern_name, rt_name)
        if op_name != rt_name or (kern_name and kern_name != rt_name):
            aliases[f"{op_name}|{kern_name}"].add(rt_name)
        raw_layer = orig.get("layer", -1)
        layer_val = int(raw_layer) if isinstance(raw_layer, int) or (isinstance(raw_layer, str) and raw_layer.lstrip("-").isdigit()) else -1
        identities.append(
            OpIdentity(
                op_id=op_id,
                layer=layer_val,
                origin_op=op_name,
                origin_kernel=kern_name,
                runtime_name=rt_name,
                family=fam,
                inputs=tuple(orig.get("inputs", ())),
                outputs=tuple(orig.get("outputs", ())),
            )
        )
    return identities, {k: sorted(v) for k, v in sorted(aliases.items())}


def find_receive_op_ids(identities: list[OpIdentity]) -> tuple[int, tuple[int, ...]]:
    """Dynamically locate ALL glm53_b8_receive_fused op_ids (never hardcode 93!)."""
    recv_ids = tuple(
        ident.op_id
        for ident in identities
        if ident.runtime_name == "glm53_b8_receive_fused" or ident.origin_op == "glm53_b8_receive_fused"
    )
    if not recv_ids:
        raise ValueError("No glm53_b8_receive_fused operator found in graph!")
    return recv_ids[0], recv_ids


def _union_duration_ns(intervals: list[tuple[int, int]]) -> int:
    if not intervals:
        return 0
    intervals.sort()
    total = 0
    cur_s, cur_e = intervals[0]
    for s, e in intervals[1:]:
        if s > cur_e:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
        elif e > cur_e:
            cur_e = e
    total += cur_e - cur_s
    return total


def _percentile(sorted_vals: list[int | float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def parse_trace(ref: TraceRef, include_sync_obj: bool = False) -> ParsedTraceSummary | tuple[ParsedTraceSummary, dict[str, Any], list[OpIdentity]]:
    """Parse one trace bundle strictly matching (case, worker_pid, device_id)."""
    # Read metadata from maps_tar (which may equal main_tar)
    with tarfile.open(ref.maps_tar, "r:gz") as tf_maps:
        origin_ops = json.loads(tf_maps.extractfile(ref.origin_member).read().decode("utf-8"))
        static_ops = tf_maps.extractfile(ref.ops_member).read().decode("utf-8").splitlines()
        pstat = json.loads(tf_maps.extractfile(ref.profile_static_member).read().decode("utf-8"))
        sync_obj = json.loads(tf_maps.extractfile(ref.sync_member).read().decode("utf-8"))

    clock_mhz = float(pstat.get("clock_mhz", 1000.0))
    ns_per_tick = 1000.0 / clock_mhz  # 1.0 ns when clock_mhz == 1000
    tick_to_us = ns_per_tick / 1000.0
    tick_to_ms = ns_per_tick / 1e6

    nodes = sync_obj["nodes"]
    identities, aliases = build_op_identities(origin_ops, static_ops, nodes)
    first_recv_op_id, all_recv_op_ids = find_receive_op_ids(identities)
    op_93_rt = identities[93].runtime_name if len(identities) > 93 else ""

    # Read raw AICore event stream from main_tar
    with tarfile.open(ref.main_tar, "r:gz") as tf_main:
        raw_bytes = tf_main.extractfile(ref.raw_member).read()

    n_lanes = len(sync_obj["queue_offsets"]) - 1
    if n_lanes != 96:
        raise ValueError("expected 96 lanes")
    lane_events: list[list[tuple[int, int, str, int, int, int, int, int]]] = [[] for _ in range(n_lanes)]
    # Compact last event index for 9999 post-wait attachment
    last_ev_idx = [-1] * n_lanes
    cur_7777 = [0] * n_lanes
    cur_8888 = [0] * n_lanes

    first_start = 10**30
    last_end = 0
    first_recv_start = 10**30
    first_recv_end = 0
    first_recv_durs: list[int] = []
    non_pos = 0
    event_count = 0

    for line in raw_bytes.splitlines():
        if not line.startswith(b"X "):
            continue
        parts = line.split()
        role_b = parts[1]
        op_b, tid_b = parts[2].split(b"_", 1)
        op_id = int(op_b)
        tid = int(tid_b)
        lane = int(parts[4])
        if not 0 <= lane < n_lanes:
            raise ValueError("lane outside trace")
        st = int(parts[5])
        dur = int(parts[6])

        if tid == 7777:
            cur_7777[lane] = dur
        elif tid == 8888:
            cur_8888[lane] = dur
        elif tid == 9999:
            li = last_ev_idx[lane]
            if li >= 0:
                prev = lane_events[lane][li]
                lane_events[lane][li] = (prev[0], prev[1], prev[2], prev[3], prev[4], prev[5], prev[6], dur)
        else:
            event_count += 1
            if dur <= 0:
                non_pos += 1
            role = "aic_op" if role_b == b"aic_op" else "aiv_op"
            d7 = cur_7777[lane]
            d8 = cur_8888[lane]
            cur_7777[lane] = 0
            cur_8888[lane] = 0
            lane_events[lane].append((op_id, tid, role, st, dur, d7, d8, 0))
            last_ev_idx[lane] = len(lane_events[lane]) - 1
            en = st + dur
            if st < first_start:
                first_start = st
            if en > last_end:
                last_end = en
            if op_id == first_recv_op_id:
                if st < first_recv_start:
                    first_recv_start = st
                if en > first_recv_end:
                    first_recv_end = en
                first_recv_durs.append(dur)

    # Verify exact (lane, op_id, tile_id, role) identity against static_sync
    q_off = sync_obj["queue_offsets"]
    q_tiles = sync_obj["queue_tiles"]
    lane_mismatches = 0
    id_mismatches = 0
    role_mismatches = 0

    fam_durs: dict[str, list[int]] = defaultdict(list)
    fam_intervals: dict[str, list[tuple[int, int]]] = defaultdict(list)
    fam_lane_busy: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    fam_wait7: dict[str, int] = defaultdict(int)
    fam_wait8: dict[str, int] = defaultdict(int)
    fam_wait9: dict[str, int] = defaultdict(int)
    fam_op_ids: dict[str, set[int]] = defaultdict(set)
    fam_aic_tiles: dict[str, int] = defaultdict(int)
    fam_aiv_tiles: dict[str, int] = defaultdict(int)

    lane_busy = [0] * n_lanes
    op_fams = [ident.family for ident in identities]

    for lane in range(n_lanes):
        seq = q_tiles[q_off[lane] : q_off[lane + 1]]
        evs = lane_events[lane]
        if len(evs) != len(seq):
            raise ValueError("FIFO count mismatch")
        exp_role = "aic_op" if lane < 32 else "aiv_op"
        lbusy = 0
        for nid, ev in zip(seq, evs, strict=True):
            ev_op, ev_tid, ev_role, st, dur, d7, d8, d9 = ev
            nd = nodes[nid]
            if nd["op_id"] != ev_op or nd["tile_id"] != ev_tid:
                raise ValueError("FIFO identity mismatch")
            if ev_role != exp_role:
                role_mismatches += 1
            fam = op_fams[ev_op]
            fam_durs[fam].append(dur)
            fam_intervals[fam].append((st, st + dur))
            fam_lane_busy[fam][lane] += dur
            fam_wait7[fam] += d7
            fam_wait8[fam] += d8
            fam_wait9[fam] += d9
            fam_op_ids[fam].add(ev_op)
            if lane < 32:
                fam_aic_tiles[fam] += 1
            else:
                fam_aiv_tiles[fam] += 1
            lbusy += dur
        lane_busy[lane] = lbusy

    family_stats: dict[str, dict[str, Any]] = {}
    for fam in sorted(fam_durs):
        durs = fam_durs[fam]
        durs_sorted = sorted(durs)
        busy_sum_ticks = sum(durs)
        union_ticks = _union_duration_ns(fam_intervals[fam])
        lb = list(fam_lane_busy[fam].values())
        lanes_used = len(lb)
        lb_mean_ticks = busy_sum_ticks / lanes_used if lanes_used else 0.0
        lb_max_ticks = max(lb) if lb else 0
        skew_ratio = (lb_max_ticks / lb_mean_ticks) if lb_mean_ticks > 0 else 1.0
        family_stats[fam] = {
            "op_count": len(fam_op_ids[fam]),
            "tile_count": len(durs),
            "aic_tiles": fam_aic_tiles[fam],
            "aiv_tiles": fam_aiv_tiles[fam],
            "lanes_used": lanes_used,
            "union_ms": union_ticks * tick_to_ms,
            "busy_sum_ms": busy_sum_ticks * tick_to_ms,
            "lane_mean_ms": lb_mean_ticks * tick_to_ms,
            "lane_max_ms": lb_max_ticks * tick_to_ms,
            "lane_skew_ratio": skew_ratio,
            "lane_skew_excess_ms": (lb_max_ticks - lb_mean_ticks) * tick_to_ms,
            "tile_p50_us": _percentile(durs_sorted, 0.50) * tick_to_us,
            "tile_p90_us": _percentile(durs_sorted, 0.90) * tick_to_us,
            "tile_p95_us": _percentile(durs_sorted, 0.95) * tick_to_us,
            "tile_p99_us": _percentile(durs_sorted, 0.99) * tick_to_us,
            "tile_max_us": float(durs_sorted[-1]) * tick_to_us,
            "tile_mean_us": (busy_sum_ticks / len(durs)) * tick_to_us,
            "wait_7777_sum_ms": fam_wait7[fam] * tick_to_ms,
            "wait_8888_sum_ms": fam_wait8[fam] * tick_to_ms,
            "wait_9999_sum_ms": fam_wait9[fam] * tick_to_ms,
            "wait_7777_per_lane_ms": (fam_wait7[fam] / lanes_used) * tick_to_ms if lanes_used else 0.0,
            "wait_9999_per_lane_ms": (fam_wait9[fam] / lanes_used) * tick_to_ms if lanes_used else 0.0,
        }

    fr_sorted = sorted(first_recv_durs)
    first_recv_tile_stats = {
        "op_id": float(first_recv_op_id),
        "tiles": float(len(fr_sorted)),
        "p50_us": _percentile(fr_sorted, 0.50) * tick_to_us,
        "p95_us": _percentile(fr_sorted, 0.95) * tick_to_us,
        "max_ms": (fr_sorted[-1] * tick_to_ms) if fr_sorted else 0.0,
        "mean_us": (sum(fr_sorted) / len(fr_sorted) * tick_to_us) if fr_sorted else 0.0,
    }

    aic_busy = lane_busy[:32]
    aiv_busy = lane_busy[32:]
    summary = ParsedTraceSummary(
        ref=ref,
        clock_mhz=clock_mhz,
        first_receive_op_id=first_recv_op_id,
        all_receive_op_ids=all_recv_op_ids,
        op_id_93_runtime_name=op_93_rt,
        op_count=len(identities),
        node_count=len(nodes),
        event_count=event_count,
        lane_count=n_lanes,
        lane_mismatches=lane_mismatches,
        id_mismatches=id_mismatches,
        role_mismatches=role_mismatches,
        non_positive_durations=non_pos,
        policy=str(sync_obj.get("policy", ref.policy)),
        counter_cap_pass_delta=int(sync_obj.get("counter_cap_pass_delta", 0)),
        first_start_ns=first_start,
        last_end_ns=last_end,
        span_ms=(last_end - first_start) * tick_to_ms,
        first_recv_start_ns=first_recv_start,
        first_recv_end_ns=first_recv_end,
        first_recv_max_tile_ms=first_recv_tile_stats["max_ms"],
        post_first_recv_ms=(last_end - first_recv_end) * tick_to_ms,
        family_stats=family_stats,
        origin_runtime_aliases=aliases,
        first_recv_all_tile_stats=first_recv_tile_stats,
        lane_busy_mean_ms=(sum(lane_busy) / len(lane_busy)) * tick_to_ms,
        lane_busy_max_ms=max(lane_busy) * tick_to_ms,
        lane_aic_busy_mean_ms=(sum(aic_busy) / len(aic_busy)) * tick_to_ms,
        lane_aic_busy_max_ms=max(aic_busy) * tick_to_ms,
        lane_aiv_busy_mean_ms=(sum(aiv_busy) / len(aiv_busy)) * tick_to_ms,
        lane_aiv_busy_max_ms=max(aiv_busy) * tick_to_ms,
    )
    if include_sync_obj:
        return summary, sync_obj, identities
    return summary


def iter_all_traces(
    archive_dir: Path | str = DEFAULT_ARCHIVE_DIR,
    cases: set[str] | None = None,
) -> Iterator[ParsedTraceSummary]:
    """Stream-parse all discovered traces matching optional case filter."""
    for ref in discover_trace_refs(archive_dir):
        if cases is not None and ref.key.case not in cases:
            continue
        yield parse_trace(ref)



def graph_ticks(root, expected):
    """Recover max role duration per node using the dataset's first receive rule."""
    sync, = root.rglob("static_sync*.json")
    raw, = root.rglob("*.data")
    data = raw.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(str(raw))
    graph = json.loads(sync.read_bytes())
    nodes = graph["nodes"]
    offsets = graph["queue_offsets"]
    if len(offsets) != 97 or offsets[0] or offsets[-1] != len(graph["queue_tiles"]) or offsets != sorted(offsets):
        raise ValueError("invalid 96-lane offsets")
    cursor = offsets[:-1]
    ticks = [0] * len(nodes)
    for line in data.splitlines():
        if not line.startswith(b"X "):
            continue
        parts = line.split()
        op, tile = map(int, parts[2].split(b"_"))
        if tile in (7777, 8888, 9999):
            continue
        lane, duration = int(parts[4]), int(parts[6])
        if not 0 <= lane < 96 or cursor[lane] >= offsets[lane+1] or duration < 0:
            raise ValueError("invalid FIFO event")
        nid = graph["queue_tiles"][cursor[lane]]
        cursor[lane] += 1
        if (op, tile) != (nodes[nid]["op_id"], nodes[nid]["tile_id"]):
            raise ValueError("FIFO identity mismatch")
        if op == 73:
            duration = min(11000, duration)
        ticks[nid] = max(ticks[nid], duration)
    if cursor != offsets[1:]:
        raise ValueError("incomplete FIFO")
    return graph, [t / 1000 for t in ticks]
