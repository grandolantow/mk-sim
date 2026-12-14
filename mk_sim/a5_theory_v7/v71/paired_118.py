"""Track 1 v7.1 paired npu-118 DeviceInfo and P9-B same-window routing proofs.

All numeric bounds use exact int / Fraction arithmetic with zero empirical
constants and zero clamping of bound violations.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from fractions import Fraction
from math import ceil
from pathlib import Path
from statistics import median

from mk_sim import a5_resource_theory as frozen

from ..evidence import ROOT, digest, exact, integer, sha
from ..p9b_proofs import DT, hbm_ms, route_summary, tx_ns
from ..sku_registry import link
from ..solver import compare, compare_windows, network_cut_ns

CAPTURE_118 = ROOT / "outputs/mk-sim-118-exp-20261212/p9b_4arm_compact"
TRIAL1_STEPS = (8, 12, 16, 20, 24)
PROFILED_STEPS = (37, 38, 39)
ALL_STEPS = TRIAL1_STEPS + PROFILED_STEPS
ARM_DIRS = (
    ("Base", "arm1_base"),
    ("S0-A", "arm2_s0a"),
    ("S0-B", "arm3_s0b"),
    ("S0-A+B", "arm4_s0ab"),
)

# Fixed P9-B geometry constants (verified against frozen P9-B inventory / ledgers).
RANKS = 8
MOE_LAYERS = 75
WINDOW_ROWS = 8
TOPK = 16
EXPERTS_PER_RANK = 7
TOTAL_EXPERTS = RANKS * EXPERTS_PER_RANK  # 56
PREFIX_TOKENS = 8960
RETURN_ROW_BYTES = 6144 * 2  # 12,288 B BF16 per remote expert row
DISPATCH_PEER_BYTES = MOE_LAYERS * (TOTAL_EXPERTS * WINDOW_ROWS + 128 + WINDOW_ROWS * (3072 + 192))
DISPATCH_RANK_BYTES = (RANKS - 1) * DISPATCH_PEER_BYTES  # 14,011,200 B
PIGEONHOLE_REMOTE_ROWS = MOE_LAYERS * WINDOW_ROWS * (TOPK - EXPERTS_PER_RANK)  # 5,400


def _rel(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _ceil_2dp(value: Fraction) -> Fraction:
    value = exact(value)
    return Fraction(ceil(100 * value), 100)


def _load_sha256sums(capture_dir: Path) -> dict[str, str]:
    manifest = capture_dir / "SHA256SUMS.txt"
    if not manifest.is_file():
        raise ValueError(f"missing SHA256SUMS.txt in {capture_dir}")
    table: dict[str, str] = {}
    for line in manifest.read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2 or not re.fullmatch(r"[0-9a-f]{64}", parts[0]):
            raise ValueError(f"malformed SHA256SUMS entry: {line!r}")
        digest_hex, rel_path = parts
        if rel_path in table:
            raise ValueError(f"duplicate SHA256SUMS entry: {rel_path}")
        table[rel_path] = digest_hex
    return table


def _verify_file(capture_dir: Path, rel_path: str, sums: dict[str, str]) -> str:
    if rel_path not in sums:
        raise ValueError(f"file not covered by SHA256SUMS.txt: {rel_path}")
    file_path = capture_dir / rel_path
    if not file_path.is_file():
        raise ValueError(f"missing evidence file: {rel_path}")
    actual = sha(file_path)
    if actual != sums[rel_path]:
        raise ValueError(f"SHA256 mismatch for {rel_path}: expected {sums[rel_path]}, got {actual}")
    return actual


def _extract_field(text: str, label: str) -> str:
    match = re.search(rf"{re.escape(label)}\s*:\s*([^\r\n]+)", text)
    if not match:
        raise ValueError(f"missing npu-smi field {label!r}")
    return match.group(1).strip()


def device_witnesses_118(capture_dir: Path = CAPTURE_118) -> dict:
    """Verify native 8-card DeviceInfo and npu-smi identity on npu-118."""
    sums = _load_sha256sums(capture_dir)
    dev_dir = capture_dir / "device_info_118"
    summary_rel = "device_info_118/device_info_summary.json"
    smi_rel = "device_info_118/npu_smi_details.json"
    summary_sha = _verify_file(capture_dir, summary_rel, sums)
    smi_sha = _verify_file(capture_dir, smi_rel, sums)
    before_sha = _verify_file(capture_dir, "device_info_118/npu_smi_before.txt", sums)
    after_sha = _verify_file(capture_dir, "device_info_118/npu_smi_after.txt", sums)

    summary = json.loads((capture_dir / summary_rel).read_bytes())
    smi = json.loads((capture_dir / smi_rel).read_bytes())
    host = summary.get("host")
    if (not isinstance(host, str) or not host.endswith(".118")
            or summary.get("device_count") != RANKS
            or summary.get("all_8_idle_before_and_after") is not True):
        raise ValueError("invalid npu-118 device_info_summary metadata")
    if set(summary.get("devices", {})) != {str(r) for r in range(RANKS)}:
        raise ValueError("incomplete devices in device_info_summary.json")
    if set(smi) != {str(r) for r in range(RANKS)}:
        raise ValueError("incomplete devices in npu_smi_details.json")

    devices: dict[int, dict] = {}
    cann_versions = set()
    for rank in range(RANKS):
        info_rel = f"device_info_118/info_json/info.json.{rank}"
        info_sha = _verify_file(capture_dir, info_rel, sums)
        raw_info = json.loads((capture_dir / info_rel).read_bytes())
        dev_rows = raw_info.get("DeviceInfo")
        if not isinstance(dev_rows, list) or len(dev_rows) != 1:
            raise ValueError(f"expected single DeviceInfo entry for rank {rank}")
        row = dev_rows[0]
        if int(row["id"]) != rank:
            raise ValueError(f"mismatched DeviceInfo id for rank {rank}: {row['id']}")
        config = tuple(int(row[k]) for k in ("ai_core_num", "aiv_num", "aic_frequency", "aiv_frequency"))
        if config != (DT.aic, DT.aiv, DT.clock_mhz, DT.clock_mhz):
            raise ValueError(f"npu-118 rank {rank} core/clock config {config} != DT32 {(DT.aic, DT.aiv, DT.clock_mhz, DT.clock_mhz)}")
        if summary["devices"][str(rank)].get("DeviceInfo") != dev_rows:
            raise ValueError(f"device_info_summary.json disagrees with raw info.json.{rank}")

        smi_row = smi[str(rank)]
        board_txt, common_txt, mem_txt = smi_row["board"], smi_row["common"], smi_row["memory"]
        chip_name = _extract_field(board_txt, "Chip Name")
        npu_name = _extract_field(board_txt, "NPU Name")
        chip_version = _extract_field(board_txt, "Chip Version")
        hbm_cap_mb = int(_extract_field(mem_txt, "HBM Capacity(MB)"))
        hbm_clk_mhz = int(_extract_field(mem_txt, "HBM Clock Speed(MHz)"))
        smi_aic_count = int(_extract_field(common_txt, "Aicore Count"))
        smi_aic_freq = int(_extract_field(common_txt, "Aicore Freq(MHZ)"))
        if (chip_name != "Ascend950DT" or npu_name != "9582" or chip_version != "V120"
                or hbm_cap_mb != 98304 or hbm_clk_mhz != 4000
                or smi_aic_count != DT.aic or smi_aic_freq != DT.clock_mhz):
            raise ValueError(f"unexpected npu-smi hardware identity on rank {rank}")

        cann_ver = str(raw_info.get("cannVersion", ""))
        cann_versions.add(cann_ver)
        devices[rank] = dict(
            config=config,
            chip_name=chip_name,
            npu_name=npu_name,
            chip_version=chip_version,
            hbm_capacity_mib=hbm_cap_mb,
            hbm_clock_mhz=hbm_clk_mhz,
            cann_version=cann_ver,
            hwts_frequency=str(row.get("hwts_frequency", "")),
            source=_rel(capture_dir / info_rel),
            sha256=info_sha,
        )

    if len(cann_versions) != 1:
        raise ValueError(f"heterogeneous CANN versions across 118 ranks: {sorted(cann_versions)}")

    return dict(
        host=host,
        device_count=RANKS,
        grade="D",
        sku_assumption=DT.key,
        core_config=(DT.aic, DT.aiv, DT.clock_mhz, DT.clock_mhz),
        chip_name="Ascend950DT",
        npu_name="9582",
        chip_version="V120",
        hbm_capacity_mib=98304,
        hbm_capacity_gib=96,
        hbm_clock_mhz=4000,
        cann_version=next(iter(cann_versions)),
        all_8_idle_before_and_after=True,
        core_identity_verified=True,
        chip_name_and_hbm_capacity_verified=True,
        absolute_clock_verified=False,
        hbm_bandwidth_ceiling_verified_by_device=False,
        summary_source=_rel(capture_dir / summary_rel),
        summary_sha256=summary_sha,
        npu_smi_details_source=_rel(capture_dir / smi_rel),
        npu_smi_details_sha256=smi_sha,
        npu_smi_before_sha256=before_sha,
        npu_smi_after_sha256=after_sha,
        devices=devices,
        boundary_note="All 8 npu-118 devices directly witnessed as Ascend950DT (9582, 96 GiB HBM, "
                      "32 AIC / 64 AIV / 1650 MHz, grade D). Configured clock is not an unconditional "
                      "upper boost ceiling, and 4 TB/s HBM bandwidth remains a conditional SKU sheet rate (W).",
    )


def parse_timing_records(path: Path) -> dict:
    """Parse DSpark W8 timing_records.jsonl using exact Fractions with zero float drift."""
    marker = "DSpark W8 timing "
    by_key: dict[tuple[int, str, int], Fraction] = {}
    trial1_by_pos: dict[int, dict[int, Fraction]] = defaultdict(dict)
    total_lines = 0
    for line in path.read_text(encoding="utf8").splitlines():
        if marker not in line:
            continue
        total_lines += 1
        row = json.loads(line.split(marker, 1)[1], parse_float=Fraction)
        rank = integer(row["rank"])
        pos = integer(row["position"], 1)
        req = row["request"]
        if not isinstance(req, str) or not req or not 0 <= rank < RANKS:
            raise ValueError(f"invalid timing row metadata: {row!r}")
        gd = row.get("ms", {}).get("graph_device")
        if gd is None:
            raise ValueError(f"missing graph_device in timing row for rank {rank}, req {req}, pos {pos}")
        gd_exact = exact(gd)
        if gd_exact <= 0:
            raise ValueError(f"non-positive graph_device timing: {gd_exact}")
        key = (rank, req, pos)
        if key in by_key:
            raise ValueError(f"duplicate timing row for {key}")
        by_key[key] = gd_exact

        match = re.fullmatch(r"cmpl-10t-round-trial1-([0-7])-\d+-[0-9a-f]+", req)
        if match:
            if int(match[1]) != rank:
                raise ValueError(f"trial1 request rank mismatch: {req} vs rank {rank}")
            if rank in trial1_by_pos[pos]:
                raise ValueError(f"duplicate trial1 position {pos} rank {rank}")
            trial1_by_pos[pos][rank] = gd_exact

    if not by_key:
        raise ValueError("no timing rows found")

    positions = sorted(trial1_by_pos)
    if (len(positions) != 32
            or positions != list(range(positions[0], positions[0] + 64, 2))
            or any(set(ranks) != set(range(RANKS)) for ranks in trial1_by_pos.values())):
        raise ValueError("118 Base trial1 timing does not form 32 aligned 8-rank 2-commit windows")

    per_window_max = [max(trial1_by_pos[p].values()) for p in positions]
    pooled = [v for p in positions for v in trial1_by_pos[p].values()]
    return dict(
        record_count=total_lines,
        by_key=by_key,
        trial1_window_count=len(positions),
        trial1_positions=positions,
        trial1_critical_median_ms=median(per_window_max),
        trial1_pooled_median_ms=median(pooled),
        trial1_min_max_rank_ms=min(per_window_max),
        trial1_max_max_rank_ms=max(per_window_max),
    )


def verify_base_arm_identity(capture_dir: Path, expected_identity: dict, sums: dict[str, str]) -> dict:
    """Verify npu-118 Base arm executes the exact audited P9-B graph, plan, and factors-only KDA contract."""
    arm_rel = "arms/arm1_base"
    verified_rel = f"{arm_rel}/arm_verified.ok"
    env_rel = f"{arm_rel}/result/effective-env.json"
    audit_rel = f"{arm_rel}/w8-physical/audit.json"
    timing_rel = f"{arm_rel}/timing_records.jsonl"

    verified_sha = _verify_file(capture_dir, verified_rel, sums)
    env_sha = _verify_file(capture_dir, env_rel, sums)
    audit_sha = _verify_file(capture_dir, audit_rel, sums)
    timing_sha = _verify_file(capture_dir, timing_rel, sums)

    verified = json.loads((capture_dir / verified_rel).read_bytes())
    env = json.loads((capture_dir / env_rel).read_bytes())
    audit = json.loads((capture_dir / audit_rel).read_bytes())

    plan_sha = expected_identity["plan_sha256"]
    origin_sha = expected_identity["origin_rank0_sha256"]
    if (verified.get("exit_code") != 0 or verified.get("non_finite_count") != 0
            or verified.get("plan_sha256") != plan_sha
            or verified.get("routing_dump_files") != RANKS * len(ALL_STEPS)):
        raise ValueError("arm1_base arm_verified.ok fails P9-B identity or exit gates")

    required_env = {
        "MK_GLM53_10T_OWNER_QUEUE_SHA256": plan_sha,
        "DS7_W8_K17_DP8_LMHEAD": "1",
        "DS7_W8_K12_S0_DIRECT_CONV": "1",
        "GLM53_MK_DSPARK_TARGET_HEAD": "mk",
        "DS7_W8_KDA_S0_DIRECT": "1",
    }
    for key, expected_val in required_env.items():
        if env.get(key) != expected_val:
            raise ValueError(f"arm1_base effective-env mismatch for {key}: {env.get(key)!r} != {expected_val!r}")
    if not env.get("DS7_W8_KDA_DIRECT_VA_REPLAY_REGISTRATION"):
        raise ValueError("arm1_base missing separate KDA VA replay registration (factors_only proof)")

    # Verify origin graph file matches frozen P9-B rank-0 origin SHA256.
    origin_files = sorted((capture_dir / arm_rel / "mk-tile-maps").glob("origin-device0-*.json"))
    if len(origin_files) != 1:
        raise ValueError(f"expected one rank-0 origin map in arm1_base, found {len(origin_files)}")
    origin_rel = origin_files[0].relative_to(capture_dir).as_posix()
    actual_origin_sha = _verify_file(capture_dir, origin_rel, sums)
    if actual_origin_sha != origin_sha:
        raise ValueError(f"arm1_base origin SHA256 {actual_origin_sha} != audited P9-B {origin_sha}")

    # Verify prepared-static-sync applies the exact frozen P9-B owner queue.
    prep_files = sorted((capture_dir / arm_rel / "w8-physical").glob("prepared-static-sync-*.json"))
    if len(prep_files) != 1:
        raise ValueError(f"expected one prepared-static-sync in arm1_base, found {len(prep_files)}")
    prep_rel = prep_files[0].relative_to(capture_dir).as_posix()
    prep_sha = _verify_file(capture_dir, prep_rel, sums)
    prepared = json.loads(prep_files[0].read_bytes())
    _, offsets_line, queue_line = (frozen.P9B / frozen.PLAN).read_text(encoding="utf8").splitlines()
    expected_offsets = list(map(int, offsets_line.split()))
    expected_queue = list(map(int, queue_line.split()))
    if (prepared.get("queue_offsets") != expected_offsets
            or prepared.get("queue_tiles") != expected_queue
            or prepared.get("block_dim") != DT.aic
            or len(prepared.get("nodes", [])) != 64743):
        raise ValueError("arm1_base prepared-static-sync does not apply audited P9-B wave8.plan")

    if audit.get("physical_tiles") != 62550 or audit.get("queue_occurrences") != 79158:
        raise ValueError("arm1_base w8-physical audit tile/occurrence mismatch")

    return dict(
        arm="Base",
        arm_dir=arm_rel,
        plan_sha256=plan_sha,
        origin_rank0_sha256=actual_origin_sha,
        origin_rank0_source=_rel(capture_dir / origin_rel),
        prepared_sync_source=_rel(capture_dir / prep_rel),
        prepared_sync_sha256=prep_sha,
        effective_env_source=_rel(capture_dir / env_rel),
        effective_env_sha256=env_sha,
        arm_verified_sha256=verified_sha,
        audit_sha256=audit_sha,
        timing_records_source=_rel(capture_dir / timing_rel),
        timing_records_sha256=timing_sha,
        kda_output_mode="factors_only",
        lmhead_mode="dp8_bf16_shard",
        exit_code=0,
        non_finite_count=0,
        ranks_applied=verified["ranks_applied_lines"],
    )


def verify_four_arm_routing_parity(
    capture_dir: Path,
    sums: dict[str, str],
    steps: tuple[int, ...] = ALL_STEPS,
) -> tuple[dict[int, dict[int, dict]], dict]:
    """Read raw routing dumps of all 4 arms and prove bit-identical groups & ids across all steps."""
    summary_rel = "p9b_4arm_summary.json"
    summary_sha = _verify_file(capture_dir, summary_rel, sums)
    summary = json.loads((capture_dir / summary_rel).read_bytes())
    if summary.get("token_parity_all_4_arms_identical") is not True:
        raise ValueError("p9b_4arm_summary reports non-identical 4-arm token parity")
    summary_host = summary.get("host")
    if not isinstance(summary_host, str) or not summary_host.endswith(".118"):
        raise ValueError(f"unexpected summary host {summary_host!r}")

    base_dumps_by_step: dict[int, dict[int, dict]] = {}
    step_parity: dict[str, dict] = {}
    files_verified = 0

    for step in steps:
        arm_groups: dict[str, dict[str, list]] = {}
        arm_ids: dict[str, dict[str, list]] = {}
        base_dumps: dict[int, dict] = {}

        for arm_label, arm_dir in ARM_DIRS:
            groups_map: dict[str, list] = {}
            ids_map: dict[str, list] = {}
            for rank in range(RANKS):
                dump_rel = f"arms/{arm_dir}/routing-dumps/rank-{rank}-step-{step}.json"
                dump_sha = _verify_file(capture_dir, dump_rel, sums)
                files_verified += 1
                raw = json.loads((capture_dir / dump_rel).read_bytes(), parse_float=Fraction)
                if raw.get("rank") != rank or raw.get("p15_w8_step") != step:
                    raise ValueError(f"routing dump rank/step mismatch in {dump_rel}")
                groups_map[str(rank)] = raw["groups"]
                ids_map[str(rank)] = raw["ids"]
                if arm_label == "Base":
                    raw["_sha256"] = dump_sha
                    raw["_source"] = _rel(capture_dir / dump_rel)
                    base_dumps[rank] = raw
            arm_groups[arm_label] = groups_map
            arm_ids[arm_label] = ids_map

        base_groups = arm_groups["Base"]
        base_ids = arm_ids["Base"]
        for arm_label, _ in ARM_DIRS[1:]:
            if arm_groups[arm_label] != base_groups:
                raise ValueError(f"4-arm groups mismatch at step {step} for arm {arm_label}")
            if arm_ids[arm_label] != base_ids:
                raise ValueError(f"4-arm ids mismatch at step {step} for arm {arm_label}")

        g_digest = digest(base_groups)
        i_digest = digest(base_ids)
        # Cross-check against p9b_4arm_summary.json recorded digests
        sum_step = summary["routing_parity_common_steps"][str(step)]
        if (sum_step.get("all_4_arms_groups_identical") is not True
                or sum_step.get("all_4_arms_ids_identical") is not True
                or any(v != g_digest for v in sum_step["groups_digests"].values())):
            raise ValueError(f"p9b_4arm_summary digest mismatch at step {step}")
        sum_base = summary["arms"]["Base"]["routing_summary"][str(step)]
        if sum_base["groups_digest"] != g_digest or sum_base["ids_digest"] != i_digest:
            raise ValueError(f"Base summary groups/ids digest mismatch at step {step}")

        base_dumps_by_step[step] = base_dumps
        step_parity[str(step)] = dict(
            all_4_arms_groups_identical=True,
            all_4_arms_ids_identical=True,
            groups_digest=g_digest,
            ids_digest=i_digest,
        )

    parity_cert = dict(
        summary_source=_rel(capture_dir / summary_rel),
        summary_sha256=summary_sha,
        arms_verified=[label for label, _ in ARM_DIRS],
        steps_verified=list(steps),
        raw_dump_files_verified=files_verified,
        token_parity_all_4_arms_identical=True,
        all_steps_groups_and_ids_bit_identical=True,
        per_step=step_parity,
    )
    return base_dumps_by_step, parity_cert


def validate_window_routing(
    dumps_by_rank: dict[int, dict],
    receipt: dict,
    *,
    expected_step: int,
    expected_profiled: bool,
) -> dict:
    """Validate full exact MoE routing conservation, groups==ids consistency, and local-row bounds."""
    if set(dumps_by_rank) != set(range(RANKS)):
        raise ValueError("routing window requires all 8 ranks 0..7")

    # Validate receipt geometry contract
    if (receipt.get("dp_active_ranks") != list(range(RANKS))
            or receipt.get("window_tokens_per_rank") != WINDOW_ROWS
            or receipt.get("topk") != TOPK
            or receipt.get("experts_per_rank") != EXPERTS_PER_RANK
            or receipt.get("num_moe_layers") != MOE_LAYERS
            or receipt.get("prefix_tokens") != PREFIX_TOKENS
            or receipt.get("includes_lm_head") is not True
            or receipt.get("tile_profiled") is not expected_profiled):
        raise ValueError(f"step {expected_step} receipt geometry or profiled-flag mismatch")

    gate_seq = integer(receipt["gate_sequence"])
    positions = receipt["per_rank_start_positions"]
    requests = receipt["per_rank_request_ids"]
    if set(positions) != {str(r) for r in range(RANKS)} or set(requests) != {str(r) for r in range(RANKS)}:
        raise ValueError(f"step {expected_step} missing rank position or request id")
    pos_values = {integer(positions[str(r)], PREFIX_TOKENS) for r in range(RANKS)}
    if len(pos_values) != 1:
        raise ValueError(f"step {expected_step} ranks disagree on start_pos: {sorted(pos_values)}")
    start_pos = next(iter(pos_values))
    req_values = [requests[str(r)] for r in range(RANKS)]
    if any(not isinstance(v, str) or not v for v in req_values) or len(set(req_values)) != RANKS:
        raise ValueError(f"step {expected_step} requires 8 distinct non-empty request IDs")

    counts_from_groups: dict[int, list[tuple[int, ...]]] = {}
    groups_map: dict[str, list] = {}
    ids_map: dict[str, list] = {}

    for rank in range(RANKS):
        dump = dumps_by_rank[rank]
        if (dump.get("rank") != rank or dump.get("p15_w8_step") != expected_step
                or dump.get("gate_sequence") != gate_seq
                or dump.get("graph_id") != 1
                or dump.get("count") != WINDOW_ROWS
                or dump.get("start_pos") != start_pos
                or dump.get("request_id") != requests[str(rank)]
                or dump.get("tile_profiled") is not expected_profiled):
            raise ValueError(f"step {expected_step} rank {rank} dump metadata disagrees with receipt")
        if not expected_profiled:
            m = re.fullmatch(r"cmpl-10t-round-trial1-([0-7])-\d+-[0-9a-f]+", dump["request_id"])
            if not m or int(m[1]) != rank or dump.get("tile_profile_frame") != 0:
                raise ValueError(f"step {expected_step} rank {rank} violates unprofiled trial1 contract")

        groups = dump["groups"]
        ids = dump["ids"]
        if groups != receipt["per_rank_layer_groups"][str(rank)]:
            raise ValueError(f"step {expected_step} rank {rank} groups differ from receipt")
        if not isinstance(groups, list) or len(groups) != MOE_LAYERS:
            raise ValueError(f"step {expected_step} rank {rank} expected {MOE_LAYERS} MoE layers in groups")
        if not isinstance(ids, list) or len(ids) != MOE_LAYERS:
            raise ValueError(f"step {expected_step} rank {rank} expected {MOE_LAYERS} MoE layers in ids")

        layer_counts: list[tuple[int, ...]] = []
        for layer_idx, (prefix_row, layer_ids) in enumerate(zip(groups, ids, strict=True)):
            if not isinstance(prefix_row, list) or len(prefix_row) != EXPERTS_PER_RANK:
                raise ValueError(f"step {expected_step} rank {rank} layer {layer_idx} invalid group width")
            prev = 0
            c_row = []
            for p_val in prefix_row:
                val = integer(p_val)
                if val < prev:
                    raise ValueError(f"step {expected_step} rank {rank} layer {layer_idx} non-monotonic prefix sum")
                delta = val - prev
                if delta > RANKS * WINDOW_ROWS:
                    raise ValueError(f"step {expected_step} rank {rank} layer {layer_idx} expert count > 64")
                c_row.append(delta)
                prev = val
            layer_counts.append(tuple(c_row))

            if not isinstance(layer_ids, list) or len(layer_ids) != WINDOW_ROWS:
                raise ValueError(f"step {expected_step} rank {rank} layer {layer_idx} expected {WINDOW_ROWS} token rows")
            for tok_idx, tok_experts in enumerate(layer_ids):
                if not isinstance(tok_experts, list) or len(tok_experts) != TOPK:
                    raise ValueError(f"step {expected_step} rank {rank} layer {layer_idx} tok {tok_idx} len != {TOPK}")
                seen_eids = set()
                for eid in tok_experts:
                    e = integer(eid)
                    if not 0 <= e < TOTAL_EXPERTS:
                        raise ValueError(f"expert id {e} out of range [0, {TOTAL_EXPERTS})")
                    if e in seen_eids:
                        raise ValueError(f"duplicate expert id {e} in top-{TOPK}")
                    seen_eids.add(e)

        counts_from_groups[rank] = layer_counts
        groups_map[str(rank)] = groups
        ids_map[str(rank)] = ids

    # Reconstruct per-(owner, layer, slot) total and local counts from ids[8, 16] across all 8 ranks
    # AND build the exact 8x8 directed remote-return row matrix [owner][src].
    local_rows_by_rank: dict[int, list[tuple[int, ...]]] = {r: [] for r in range(RANKS)}
    remote_matrix_rows = [[0] * RANKS for _ in range(RANKS)]
    total_routed_rows = 0

    for layer_idx in range(MOE_LAYERS):
        total_by_eid: Counter[int] = Counter()
        local_by_eid: Counter[int] = Counter()
        for src_rank in range(RANKS):
            for tok_experts in dumps_by_rank[src_rank]["ids"][layer_idx]:
                for eid in tok_experts:
                    owner = eid // EXPERTS_PER_RANK
                    total_by_eid[eid] += 1
                    if owner == src_rank:
                        local_by_eid[eid] += 1
                    else:
                        remote_matrix_rows[owner][src_rank] += 1

        layer_total = sum(total_by_eid.values())
        if layer_total != RANKS * WINDOW_ROWS * TOPK:
            raise ValueError(f"step {expected_step} layer {layer_idx} total routed rows {layer_total} != 1024")
        total_routed_rows += layer_total

        for owner in range(RANKS):
            expected_counts = tuple(total_by_eid[owner * EXPERTS_PER_RANK + slot] for slot in range(EXPERTS_PER_RANK))
            local_counts = tuple(local_by_eid[owner * EXPERTS_PER_RANK + slot] for slot in range(EXPERTS_PER_RANK))
            if expected_counts != counts_from_groups[owner][layer_idx]:
                raise ValueError(
                    f"step {expected_step} layer {layer_idx} rank {owner}: "
                    f"ids reconstruction {expected_counts} != groups {counts_from_groups[owner][layer_idx]}"
                )
            for tot, loc in zip(expected_counts, local_counts, strict=True):
                if not 0 <= loc <= min(WINDOW_ROWS, tot) or tot - loc > (RANKS - 1) * WINDOW_ROWS:
                    raise ValueError(f"step {expected_step} layer {layer_idx} rank {owner}: impossible local rows")
            local_rows_by_rank[owner].append(local_counts)

    if total_routed_rows != RANKS * MOE_LAYERS * WINDOW_ROWS * TOPK:
        raise ValueError(f"step {expected_step} window routed rows {total_routed_rows} != 76800")

    # Delegate to v7.0's own route_summary (checks frozen B8 conservation + local-row bounds).
    routes = route_summary(counts_from_groups, local_rows=local_rows_by_rank)
    tx_rows_by_rank = {r: sum(remote_matrix_rows[r]) for r in range(RANKS)}
    rx_rows_by_rank = {r: sum(remote_matrix_rows[o][r] for o in range(RANKS)) for r in range(RANKS)}
    local_total_by_rank = {r: routes["routed"][r] - routes["remote_actual"][r] for r in range(RANKS)}
    if tx_rows_by_rank != routes["remote_actual"]:
        raise ValueError(f"step {expected_step} remote matrix TX disagrees with route_summary remote_actual")

    # Cross-check against receipt summary_metrics if present.
    sm = receipt.get("summary_metrics")
    if sm is not None:
        for r in range(RANKS):
            sr = str(r)
            if (routes["active"][r] != sm["active_experts_per_rank"][sr]
                    or routes["routed"][r] != sm["routed_rows_per_rank"][sr]
                    or routes["remote_lower"][r] != sm["remote_rows_lower_per_rank"][sr]
                    or routes["remote_actual"][r] != sm["remote_rows_actual_per_rank"][sr]):
                raise ValueError(f"step {expected_step} rank {r} disagrees with receipt summary_metrics")

    return dict(
        step=expected_step,
        gate_sequence=gate_seq,
        start_pos=start_pos,
        tile_profiled=expected_profiled,
        request_ids_by_rank={r: requests[str(r)] for r in range(RANKS)},
        total_routed_rows=total_routed_rows,
        routes=routes,
        local_rows_by_rank=local_total_by_rank,
        remote_rx_rows_by_rank=rx_rows_by_rank,
        remote_matrix_rows=remote_matrix_rows,
        groups_digest=digest(groups_map),
        ids_digest=digest(ids_map),
        conservation_verified=True,
    )


def _b8_tx_comparison(
    remote_lower_by_rank: dict[int, int],
    remote_actual_by_rank: dict[int, int],
    remote_rx_by_rank: dict[int, int],
    remote_matrix_rows: list[list[int]],
    k17_gather_B: int,
    k17_exchange_B: int,
) -> dict:
    """Three-column exact B8 & full-ABI TX comparison at 350 and 400 GB/s, cross-checked via network_cut_ns."""
    hottest_lower_rank = max(remote_lower_by_rank, key=remote_lower_by_rank.get)
    hottest_actual_tx_rank = max(remote_actual_by_rank, key=remote_actual_by_rank.get)
    hottest_actual_rx_rank = max(remote_rx_by_rank, key=remote_rx_by_rank.get)
    rows_pigeon = PIGEONHOLE_REMOTE_ROWS
    rows_lower = remote_lower_by_rank[hottest_lower_rank]
    rows_actual = remote_actual_by_rank[hottest_actual_tx_rank]
    rows_actual_rx = remote_rx_by_rank[hottest_actual_rx_rank]
    if not (rows_pigeon <= rows_lower <= rows_actual):
        raise ValueError(f"violated B8 remote monotonicity: {rows_pigeon} <= {rows_lower} <= {rows_actual}")

    k17_tx_B = k17_gather_B + k17_exchange_B
    if k17_tx_B % (RANKS - 1) != 0:
        raise ValueError("K17 fixed TX does not divide evenly across 7 peers")
    k17_peer_B = k17_tx_B // (RANKS - 1)

    # Exact 8x8 directed byte matrices for network_cut_ns cross-check.
    mat_b8 = [
        [0 if o == s else DISPATCH_PEER_BYTES + remote_matrix_rows[o][s] * RETURN_ROW_BYTES for s in range(RANKS)]
        for o in range(RANKS)
    ]
    mat_abi = [
        [0 if o == s else DISPATCH_PEER_BYTES + k17_peer_B + remote_matrix_rows[o][s] * RETURN_ROW_BYTES for s in range(RANKS)]
        for o in range(RANKS)
    ]

    methods = {
        "pigeonhole": dict(remote_rows=rows_pigeon, hottest_rank=None),
        "groups_max_n_minus_8": dict(remote_rows=rows_lower, hottest_rank=hottest_lower_rank),
        "ids_actual": dict(remote_rows=rows_actual, hottest_rank=hottest_actual_tx_rank),
    }
    by_link: dict[str, dict] = {}
    for gbs in (350, 400):
        rows_out = {}
        for name, meta in methods.items():
            ret_B = meta["remote_rows"] * RETURN_ROW_BYTES
            b8_B = DISPATCH_RANK_BYTES + ret_B
            abi_B = b8_B + k17_tx_B
            b8_us = tx_ns(b8_B, gbs) / 1000
            abi_us = tx_ns(abi_B, gbs) / 1000
            if name == "ids_actual":
                cut_b8_us = network_cut_ns(mat_b8, DT, gbs) / 1000
                cut_abi_us = network_cut_ns(mat_abi, DT, gbs) / 1000
                if cut_b8_us != b8_us or cut_abi_us != abi_us:
                    raise ValueError(f"network_cut_ns disagrees with direct TX bound at {gbs} GB/s")
            rows_out[name] = dict(
                remote_rows=meta["remote_rows"],
                hottest_rank=meta["hottest_rank"],
                return_bytes=ret_B,
                b8_only_tx_bytes=b8_B,
                b8_only_tx_us=b8_us,
                full_abi_tx_bytes=abi_B,
                full_abi_tx_us=abi_us,
            )
        by_link[str(gbs)] = dict(link=link(DT, gbs), methods=rows_out)

    return dict(
        dispatch_bytes=DISPATCH_RANK_BYTES,
        k17_fixed_tx_bytes=k17_tx_B,
        fixed_tx_bytes=DISPATCH_RANK_BYTES + k17_tx_B,
        return_row_bytes=RETURN_ROW_BYTES,
        pigeonhole_remote_rows=rows_pigeon,
        groups_lower_remote_rows=rows_lower,
        groups_lower_hottest_rank=hottest_lower_rank,
        ids_actual_remote_rows_tx=rows_actual,
        ids_actual_hottest_tx_rank=hottest_actual_tx_rank,
        ids_actual_remote_rows_rx=rows_actual_rx,
        ids_actual_hottest_rx_rank=hottest_actual_rx_rank,
        gain_actual_over_groups_lower_ratio=Fraction(rows_actual, rows_lower),
        gain_actual_over_pigeonhole_ratio=Fraction(rows_actual, rows_pigeon),
        by_link_gbs=by_link,
        network_cut_verified=True,
    )


def _summarize_cohort(windows: list[dict], bound_key: str) -> dict:
    """Summarize paired windows using solver.compare_windows with exact Fractions and ceil-2dp ceilings."""
    pairs = []
    for row in windows:
        comp = row[bound_key]["comparison"]
        pairs.append((comp["value_ms"], comp["lower_ms"], row["pairing_identity"], row["pairing_identity"]))
    agg = compare_windows(pairs)
    values = [row[bound_key]["comparison"]["value_ms"] for row in windows]
    lowers = [row[bound_key]["comparison"]["lower_ms"] for row in windows]
    ceilings = [row[bound_key]["comparison"]["speedup_ceiling"] for row in windows]
    rom = agg["ratio_of_medians"]
    mor = agg["median_of_ratios"]
    has_violation = agg["status"] == "BOUND_VIOLATION"
    return dict(
        status=agg["status"],
        pairing_status="PAIRED",
        window_count=len(windows),
        steps=[row["step"] for row in windows],
        median_U_ms=median(values),
        median_L_ms=median(lowers),
        min_U_ms=min(values),
        max_U_ms=max(values),
        min_L_ms=min(lowers),
        max_L_ms=max(lowers),
        ratio_of_medians=rom,
        ratio_of_medians_ceil_2dp=None if has_violation else _ceil_2dp(rom),
        median_of_ratios=mor,
        median_of_ratios_ceil_2dp=None if has_violation else _ceil_2dp(mor),
        min_window_speedup_ceiling=None if has_violation else min(ceilings),
        max_window_speedup_ceiling=None if has_violation else max(ceilings),
        any_bound_violation=has_violation,
    )


def build_p9b_paired_instance(v7_p9b: dict, capture_dir: Path = CAPTURE_118) -> dict:
    """Build the official v7.1 PAIRED P9-B same-window routing instance lower-bound certificate."""
    sums = _load_sha256sums(capture_dir)
    identity = v7_p9b["identity"]
    weights = v7_p9b["weights"]
    k17_geom = v7_p9b["k17"]["350"]["geometry"]

    base_id = verify_base_arm_identity(capture_dir, identity, sums)
    base_dumps_by_step, four_arm_parity = verify_four_arm_routing_parity(capture_dir, sums, ALL_STEPS)
    summary_host = json.loads((capture_dir / "p9b_4arm_summary.json").read_bytes())["host"]
    timing = parse_timing_records(capture_dir / "arms/arm1_base/timing_records.jsonl")

    # Conditional cold non-weight components (reusing frozen exact ledgers).
    kda_ledger = frozen.build_kda_resource_ledger(cold_seed=True)
    c8_ledger = frozen.build_c8_resource_ledger(prefix=PREFIX_TOKENS, distinct_kv_rows=2048)
    kda_seed_B = integer(kda_ledger["mandatory_seed_hbm_bytes"], 1)
    li_pool_B = integer(c8_ledger["li_pool_logical_unique_bytes"], 1)
    sfa_kv_B = integer(c8_ledger["sfa_kv_unique_logical_bytes"], 1)
    extra_cold_B = kda_seed_B + li_pool_B + sfa_kv_B

    if kda_ledger["mandatory_full_state_hbm_write_bytes"] != 0:
        raise ValueError("factors_only contract forbids mandatory KDA full-state HBM write")

    def evaluate_step(step: int, *, expected_profiled: bool) -> dict:
        rec_rel = f"arms/arm1_base/w8_routing_receipts/w8_routing_receipt_step{step}.json"
        rec_sha = _verify_file(capture_dir, rec_rel, sums)
        receipt = json.loads((capture_dir / rec_rel).read_bytes(), parse_float=Fraction)
        dumps = base_dumps_by_step[step]
        validated = validate_window_routing(dumps, receipt, expected_step=step, expected_profiled=expected_profiled)

        # Pair per-rank graph_device_ms directly against timing_records.jsonl AND receipt AND raw dumps.
        u_by_rank: dict[int, Fraction] = {}
        for rank in range(RANKS):
            req_id = validated["request_ids_by_rank"][rank]
            pos = validated["start_pos"]
            t_key = (rank, req_id, pos)
            if t_key not in timing["by_key"]:
                raise ValueError(f"step {step} rank {rank} missing in timing_records.jsonl for {t_key}")
            u_timing = timing["by_key"][t_key]
            u_dump = exact(dumps[rank]["graph_device_ms"])
            u_receipt = exact(receipt["per_rank_graph_device_ms"][str(rank)])
            if u_timing != u_dump or u_timing != u_receipt:
                raise ValueError(
                    f"step {step} rank {rank} timing mismatch: "
                    f"timing_records={u_timing}, dump={u_dump}, receipt={u_receipt}"
                )
            u_by_rank[rank] = u_timing

        slowest_rank = max(u_by_rank, key=u_by_rank.get)
        u_max_ms = u_by_rank[slowest_rank]
        if exact(receipt["same_window_observation"]["measured_ms"]) != u_max_ms:
            raise ValueError(f"step {step} receipt same_window_observation != max_rank timing")

        routes = validated["routes"]
        hot_w_rank = routes["hottest_weight_rank"]
        hot_active = routes["active"][hot_w_rank]
        hot_cube_rank = routes["hottest_cube_rank"]
        hot_cube_rows = routes["routed"][hot_cube_rank]

        # (a) Paired instance cold static weights
        expert_B = hot_active * weights["expert_weight_bytes"]
        cold_weight_B = weights["common_weight_bytes"] + expert_B + weights["shard_lmhead_bytes"]
        cold_weight_ms = hbm_ms(cold_weight_B)

        # (b) Paired instance full cold read (+ cold KDA seed / LI pool / min unique SFA KV)
        full_cold_B = cold_weight_B + extra_cold_B
        full_cold_ms = hbm_ms(full_cold_B)

        # (c) Exact B8 actual remote-return TX lower bound (3-column comparison)
        b8_tx = _b8_tx_comparison(
            routes["remote_lower"],
            routes["remote_actual"],
            validated["remote_rx_rows_by_rank"],
            validated["remote_matrix_rows"],
            k17_geom["gather_tx_bytes"],
            k17_geom["exchange_tx_bytes"],
        )

        # Hot-rank MoE Cube FLOPs (diagnostic sub-dominant resource under DT32 MXFP4)
        moe_hot_flops = hot_cube_rows * 6 * 6144 * 4096
        moe_hot_us = Fraction(moe_hot_flops * 10**6, DT.peak("CUBE_MXFP4"))

        # (d) Strict same-window pairing identity & comparison (zero clamping)
        pairing_identity = dict(
            host=summary_host,
            arm="Base",
            plan_sha256=identity["plan_sha256"],
            origin_rank0_sha256=identity["origin_rank0_sha256"],
            endpoint="target_graph_device",
            stat_type="single_window_max_rank",
            step=step,
            gate_sequence=validated["gate_sequence"],
            start_pos=validated["start_pos"],
            tile_profiled=expected_profiled,
            groups_digest=validated["groups_digest"],
            ids_digest=validated["ids_digest"],
        )
        comp_weights = compare(u_max_ms, cold_weight_ms, pairing_identity, pairing_identity)
        comp_full = compare(u_max_ms, full_cold_ms, pairing_identity, pairing_identity)

        return dict(
            step=step,
            gate_sequence=validated["gate_sequence"],
            start_pos=validated["start_pos"],
            tile_profiled=expected_profiled,
            pairing_status="PAIRED",
            pairing_identity=pairing_identity,
            receipt_source=_rel(capture_dir / rec_rel),
            receipt_sha256=rec_sha,
            dump_sha256_by_rank={r: dumps[r]["_sha256"] for r in range(RANKS)},
            conservation_verified=True,
            total_routed_rows=validated["total_routed_rows"],
            groups_digest=validated["groups_digest"],
            ids_digest=validated["ids_digest"],
            observed_graph_device_ms_by_rank=u_by_rank,
            slowest_rank=slowest_rank,
            observed_max_rank_ms=u_max_ms,
            routes=routes,
            local_rows_by_rank=validated["local_rows_by_rank"],
            remote_rx_rows_by_rank=validated["remote_rx_rows_by_rank"],
            hottest_weight_rank=hot_w_rank,
            hottest_weight_active_experts=hot_active,
            hottest_cube_rank=hot_cube_rank,
            hottest_cube_rows=hot_cube_rows,
            hottest_cube_moe_flops=moe_hot_flops,
            hottest_cube_moe_us=moe_hot_us,
            cold_weights=dict(
                hbm_ledger_B=dict(
                    common_weights=weights["common_weight_bytes"],
                    routed_expert_weights=expert_B,
                    shard_lmhead_weights=weights["shard_lmhead_bytes"],
                ),
                total_bytes=cold_weight_B,
                lower_ms=cold_weight_ms,
                comparison=comp_weights,
                conditions=(
                    "single-window cold static weights (no pre-window prefetch/residency)",
                    "fixed numerical encoding and fixed EP8/DP8 placement",
                    "DT32 HBM 4 TB/s SI upper ceiling",
                ),
            ),
            full_cold_read=dict(
                hbm_ledger_B=dict(
                    common_weights=weights["common_weight_bytes"],
                    routed_expert_weights=expert_B,
                    shard_lmhead_weights=weights["shard_lmhead_bytes"],
                    kda_seed_read=kda_seed_B,
                    kda_full_state_write=0,
                    li_unique_pool_read=li_pool_B,
                    sfa_unique_kv_read=sfa_kv_B,
                ),
                total_bytes=full_cold_B,
                lower_ms=full_cold_ms,
                comparison=comp_full,
                conditions=(
                    "single-window cold static weights (no pre-window prefetch/residency)",
                    "cold KDA seed read (59 layers x 64 heads x 128^2 x 4 B), factors_only main graph (0 full-state write)",
                    "cold LI unique pool read (19 layers x floor(8960/4) x 132 B; valid lower bound for start_pos >= 8960)",
                    "cold SFA minimum distinct KV rows (19 layers x 2048 x 528 B across 8 queries)",
                    "DT32 HBM 4 TB/s SI upper ceiling",
                ),
            ),
            b8_tx=b8_tx,
        )

    trial1_windows = [evaluate_step(s, expected_profiled=False) for s in TRIAL1_STEPS]
    profiled_windows = [evaluate_step(s, expected_profiled=True) for s in PROFILED_STEPS]

    summary_cold_weights = _summarize_cohort(trial1_windows, "cold_weights")
    summary_full_cold = _summarize_cohort(trial1_windows, "full_cold_read")
    profiled_cold_weights = _summarize_cohort(profiled_windows, "cold_weights")
    profiled_full_cold = _summarize_cohort(profiled_windows, "full_cold_read")

    # Full 32-window trial1 baseline on npu-118 Base compared against route-free A_ABI.
    route_free_key = (identity["plan_sha256"], "target_graph_device", "median_window_max_rank")
    trial1_32_route_free = compare(
        timing["trial1_critical_median_ms"],
        v7_p9b["tiers"]["A_ABI"]["lower_ms"],
        route_free_key,
        route_free_key,
    )

    return dict(
        status="PAIRED",
        comparison_status=summary_cold_weights["status"],
        host=summary_host,
        arm="Base",
        endpoint="target_graph_device",
        stat_type="single_window_max_rank",
        base_arm_identity=base_id,
        four_arm_routing_parity=four_arm_parity,
        trial1_unprofiled=dict(
            steps=list(TRIAL1_STEPS),
            tile_profiled=False,
            windows=trial1_windows,
            summary_cold_weights=summary_cold_weights,
            summary_full_cold_read=summary_full_cold,
        ),
        profiled_body_control=dict(
            steps=list(PROFILED_STEPS),
            tile_profiled=True,
            included_in_trial1_summary=False,
            note="Tile-profiled frames include profiling instrumentation overhead (190-471 ms). "
                 "Verified for routing conservation and isolated strictly from unprofiled trial1 summaries.",
            windows=profiled_windows,
            summary_cold_weights=profiled_cold_weights,
            summary_full_cold_read=profiled_full_cold,
        ),
        trial1_full_32_window_baseline=dict(
            host=summary_host,
            arm="Base",
            trial="trial1",
            window_count=timing["trial1_window_count"],
            positions=timing["trial1_positions"],
            record_count_total_file=timing["record_count"],
            critical_median_ms=timing["trial1_critical_median_ms"],
            pooled_median_ms=timing["trial1_pooled_median_ms"],
            min_window_max_rank_ms=timing["trial1_min_max_rank_ms"],
            max_window_max_rank_ms=timing["trial1_max_max_rank_ms"],
            route_free_a_abi_comparison=trial1_32_route_free,
        ),
        # Headline top-level compatibility fields upgraded from v7.0's unpaired placeholder:
        routing_digest=digest({str(w["step"]): {"groups": w["groups_digest"], "ids": w["ids_digest"]}
                               for w in trial1_windows}),
        speedup_ceiling=summary_cold_weights["ratio_of_medians_ceil_2dp"],
        speedup_ceiling_full_cold=summary_full_cold["ratio_of_medians_ceil_2dp"],
    )
