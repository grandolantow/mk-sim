"""G0 service library, independently measured anchors and analytic fallbacks."""

from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from math import ceil, hypot, sqrt
from statistics import median

from .evidence import PURE_BODY_FIELDS, canonical, digest, micro_anchors
from .ir import tensor_bytes
from .work import (matrix_tile, matrix_geometry, cube_time, li_class, li_lengths,
                   local_topk, sparse_stages, sparse_pipeline)

STOCK_GEMM_ANCHORS = frozenset({"k10_short_stock", "k8_qkv_stock", "k8_kda_o_stock", "k8_c8_o_stock"})
INDEXER = "glm53_10t_c8_indexer_quant_retain_w8"
BODY_KEYS = {operation.split(":", 1)[1]: key for key, (_, operation, _) in PURE_BODY_FIELDS.items()}

L2_BYTES = 128 * 1024**2
HCCS_BYTES_PER_US = 50_000
HCCS_RTT_US = 1.0

# Fixed boundary and hardware assumptions are part of the frozen payload.
BOUNDARY = {
    "minimum_body_us": 0.1,
    "cube_fp4_flops_per_core_us": 54_067_200,
    "cube_bf16_flops_per_core_us": 13_516_800,
    "w13_vector_ub_bytes_per_aiv_us": 422_400,
    "routed_fixture_rows": 128,
    "routed_fixture_experts": 7,
    "k10_split_k512_steps": 2,
    "k10_single_stock_short_waves": 2,
    "k12_chain_layers": 59,
    "k14_combine_vector_compute_us": 0.5,
    "k14_combine_vector_serial_us": 1.0,
    "cube_fp8_flops_per_core_us": 27_033_600,
    "grouped_effective_flops_per_core_us": 22_000_000,
    "vector_effective_flops_per_core_us": 12_000_000,
    "minimum_analytic_vector_us": 0.5,
    "l2_bytes": L2_BYTES,
    "hccs_bytes_per_us": HCCS_BYTES_PER_US,
    "hccs_rtt_us": HCCS_RTT_US,
    "tp_software_us": 1.5,
    "ep_software_us": 1.0,
    "unknown_transport_protocol_us": 3.0,
    "unmeasured_serial_us": {"sfa": 3.8, "indexer": 3.2, "kda_state": 2.7,
                             "mhc": 2.2, "router": 2.1, "vector": 1.0, "default": 1.2},
}


def prior_metadata(physical, provenance=None):
    """Record hardware, units and uncertainty alongside every fixed or fitted value."""
    fields = {
        "minimum_body_us": ("us", "numerical floor for residual bodies", "model convention"),
        "cube_bf16_flops_per_core_us": ("FLOP/core/us", "32 AIC 1650 MHz BF16", "peak upper rate"),
        "cube_fp4_flops_per_core_us": ("FLOP/core/us", "32 AIC 1650 MHz FP4", "peak upper rate"),
        "cube_fp8_flops_per_core_us": ("FLOP/core/us", "32 AIC 1650 MHz FP8", "peak upper rate"),
        "w13_vector_ub_bytes_per_aiv_us": ("B/AIV/us", "1650 MHz times assumed 256 B/cycle", "issue width unqualified"),
        "routed_fixture_rows": ("rows", "K1 balanced-128 independent fixture", "fixture geometry"),
        "routed_fixture_experts": ("experts", "K1 inclusive group list", "fixture geometry"),
        "k10_split_k512_steps": ("steps", "K10 1024-element split-K shard", "source geometry"),
        "k10_single_stock_short_waves": ("waves", "K10 single fixture contains two 32T stock FB/GB calls", "serialized Cube envelope"),
        "k12_chain_layers": ("layers", "K12 independent kernel-only paired fixture", "fixture geometry"),
        "k14_combine_vector_compute_us": ("us", "Wave 2 analytic Combine prior", "fallback only without phase measurement"),
        "k14_combine_vector_serial_us": ("us", "Wave 2 analytic Combine prior", "fallback only without phase measurement"),
        "grouped_effective_flops_per_core_us": ("FLOP/core/us", "Wave 2 analytic grouped GEMM prior", "effective rate unmeasured"),
        "vector_effective_flops_per_core_us": ("FLOP/core/us", "Wave 2 analytic vector prior", "effective rate unmeasured"),
        "minimum_analytic_vector_us": ("us", "Wave 2 vector prior", "unmeasured body floor"),
        "l2_bytes": ("B", "Wave 2 working-set capacity assumption", "effective capacity depends on placement"),
        "hccs_bytes_per_us": ("B/us", "Wave 2 per-peer HCCS prior", "no concurrent-link fixture"),
        "hccs_rtt_us": ("us", "Wave 2 HCCS latency prior", "no one-way phase timestamp"),
        "tp_software_us": ("us", "Wave 2 two-shot collective prior", "unmeasured software overhead"),
        "ep_software_us": ("us", "Wave 2 EP collective prior", "unmeasured software overhead"),
        "unknown_transport_protocol_us": ("us", "Wave 2 unmapped transport prior", "unmeasured software overhead"),
        "unmeasured_serial_us": ("us by family", "Wave 2 analytic fallback table", "unmeasured family service"),
    }
    out = {k: {"value": value, "hardware": "Ascend A5", "unit": fields[k][0],
               "source": fields[k][1], "scope": k, "uncertainty": fields[k][2]}
           for k,value in BOUNDARY.items()}
    measured = {"dispatch_us":"G0 dispatch markers", "notify_us":"G0 notify markers",
                "wake_us":"G0 single-counter cross-core handoff OLS intercept (wake_base_us)",
                "read_bytes_per_us":"K8 cold QKV bilayout independent ABBA"}
    for key,value in asdict(physical).items():
        unit = "B/us" if key.endswith("bytes_per_us") else "us" if key.endswith("_us") else "ratio"
        out[key] = {"value": value, "hardware": "Ascend A5", "unit": unit,
                    "source": measured.get(key,"Wave 2 tile_cost_model.py and final specification prior"),
                    "scope": key,
                    "uncertainty": "independent fixture transfer" if key in measured else "unvalidated fixed prior"}
    if provenance and "wake_per_lane_us" in provenance:
        out["wake_per_lane_us"] = {
            "value": provenance["wake_per_lane_us"], "hardware": "Ascend A5", "unit": "us/lane",
            "source": "G0 single-counter cross-core handoff OLS slope over deduplicated waiting lanes W_phys <= 96",
            "scope": "wake_per_lane_us", "uncertainty": "G0 8-rank stationary handoff OLS",
        }
    return out


@dataclass(frozen=True)
class PhysicalParams:
    dispatch_us: float = 0.36
    notify_us: float = 0.20
    wake_us: float = 0.50
    read_bytes_per_us: float = 3_180_000
    mixed_bytes_per_us: float = 2_250_000
    single_bytes_per_us: float = 140_000
    prolog_us: float = 1.85
    fp8_k512_us: float = 0.59
    bf16_k512_us: float = 0.96
    lmhead_k128_us: float = 0.30
    panel_nz_efficiency: float = 0.95
    nd_efficiency: float = 0.78


@dataclass(frozen=True)
class FrozenParams:
    physical: PhysicalParams
    samples: dict
    anchors: dict
    provenance: dict
    boundary: dict

    def payload(self):
        return {"physical": asdict(self.physical), "samples": self.samples,
                "anchors": self.anchors, "provenance": self.provenance, "boundary": self.boundary}

    @property
    def sha256(self):
        return digest(canonical(self.payload()))

    @classmethod
    def from_payload(cls, payload):
        return cls(PhysicalParams(**payload["physical"]), payload["samples"],
                   payload["anchors"], payload["provenance"], payload["boundary"])


def _key(op, role, *, source_compatible=False):
    identity = None if source_compatible else op.kernel_hash
    return digest(canonical((op.variant, op.kernel, identity, op.shape, op.dtype, op.layout, op.tiling, role)))


def _sample(op, role, params):
    exact = params.samples.get(_key(op, role))
    if exact is not None:
        return exact[0], "G0" if op.kernel_hash else "G0 source-compatible (unverified object)"
    # A hashed deployed kernel may transfer the unverified G0 stock body by
    # exact symbol/variant/geometry. This is an explicit prior, not an identity match.
    compatible = params.samples.get(_key(op, role, source_compatible=True))
    return (compatible[0], "G0 source-compatible (unverified object)") if compatible else (None, "analytic")


def _ols_fit(points):
    n = len(points)
    if n < 2:
        raise ValueError("OLS requires at least two wake handoff samples")
    mx = sum(x for x, _ in points) / n
    my = sum(y for _, y in points) / n
    sxx = sum((x - mx) ** 2 for x, _ in points)
    sxy = sum((x - mx) * (y - my) for x, y in points)
    syy = sum((y - my) ** 2 for _, y in points)
    if sxx <= 0:
        raise ValueError("degenerate W_phys variance in wake OLS fit")
    slope = sxy / sxx
    intercept = my - slope * mx
    r2 = (sxy * sxy) / (sxx * syy) if syy > 0 else 0.0
    return intercept, slope, r2


def fit(graph, receipts, guard, p4_ms):
    if graph.given_plan.source_sha256 is None or graph.impl.workload != "10t-e56-bs1-w8-8960":
        raise ValueError("fit requires the verified G0 graph")
    if graph.after_counters is None:
        raise ValueError("fit requires G0 applied static_sync after_counters")
    notify_after, wait_after = graph.after_counters
    owners = graph.given_plan.owners(len(wait_after))
    wait_lanes_after = defaultdict(set)
    for nid, wa in enumerate(wait_after):
        for c in wa:
            wait_lanes_after[c].update(owners[nid])
    records = defaultdict(list)
    runtime = [[], [], []]
    ranks = []
    indexer = {"query": [], "pool": []}
    indexer_keys = set()
    li = defaultdict(list)
    empty_waits = []
    nonempty_waits = []
    wake_points = []
    wake_med_by_w = defaultdict(list)
    wake_occ_by_w = defaultdict(list)
    for receipt in receipts:
        ranks.append(receipt.rank)
        c_nend = defaultdict(lambda: -1)
        c_nstart = defaultdict(lambda: -1)
        for lane, (queue, seq) in enumerate(zip(graph.given_plan.lanes, receipt.events, strict=True)):
            previous_end = None
            role = "AIC" if lane < 32 else "AIV"
            for nid, (op_id, tile, start, body, dispatch, wait, notify) in zip(queue, seq, strict=True):
                op = graph.ops[op_id]
                na = notify_after[nid]
                if na:
                    nend = start + body + notify
                    nstart = start + body
                    for c in na:
                        if nend > c_nend[c]:
                            c_nend[c] = nend
                            c_nstart[c] = nstart
                if op_id > 93:  # exclude the trace's cold startup window from stationary service
                    records[op_id, role].append(body)
                    if op.name == INDEXER and role == "AIV" and op.tiling == (9, "AIV"):
                        if not 0 <= tile <= 8 or tile != graph.tile_local[nid]:
                            raise ValueError("invalid G0 indexer tile")
                        indexer_keys.add(_key(op, role, source_compatible=True))
                        indexer["pool" if tile == 8 else "query"].append(body)
                    if op.name == "glm53_10t_li_m8_local_topk":
                        work = local_topk(op, tile, li_lengths(op, graph.impl.context_rows))
                        li[li_class(work)].append(body)
                    has_wait = bool(wait_after[nid])
                    if wait > 0:
                        (nonempty_waits if has_wait else empty_waits).append(wait)
                    if role == "AIV" and op.tiling[1] == "MIX":
                        records[op_id, f"AIV{lane % 2}"].append(body)
                    if dispatch:
                        runtime[0].append(dispatch)
                    if notify:
                        runtime[1].append(notify)
                    if previous_end is not None and not has_wait and start >= previous_end:
                        # Deduct the 10-14 ns empty WaitForTile marker when wait_after == [].
                        residual = start - previous_end - dispatch - wait
                        if 0 < residual <= 1000:
                            runtime[2].append(residual)
                previous_end = start + body + notify
        rank_counter_delays = defaultdict(list)
        for queue, seq in zip(graph.given_plan.lanes, receipt.events, strict=True):
            for nid, (op_id, tile, start, body, dispatch, wait, notify) in zip(queue, seq, strict=True):
                if op_id <= 93:
                    continue
                wa = wait_after[nid]
                if len(wa) != 1 or wait <= 0:
                    continue
                c = wa[0]
                if c not in c_nstart:
                    continue
                if start - wait < c_nstart[c]:
                    delay_us = (start - c_nend[c]) / 1000.0
                    if delay_us > 0:
                        rank_counter_delays[c].append(delay_us)
        for c, delays in rank_counter_delays.items():
            w_phys = min(96, len(wait_lanes_after[c]))
            med_us = median(delays)
            wake_points.append((w_phys, med_us))
            wake_med_by_w[w_phys].append(med_us)
            wake_occ_by_w[w_phys].extend(delays)
    if sorted(ranks) != list(range(8)):
        raise ValueError("fit requires eight distinct training ranks")
    wake_base_us, wake_per_lane_us, wake_r2 = _ols_fit(wake_points)
    bucket_pts = [(w, median(vals)) for w, vals in sorted(wake_med_by_w.items())]
    _, _, wake_bucket_ols_r2 = _ols_fit(bucket_pts)
    b_mean = sum(y for _, y in bucket_pts) / len(bucket_pts)
    b_sst = sum((y - b_mean) ** 2 for _, y in bucket_pts)
    b_sse = sum((y - (wake_base_us + wake_per_lane_us * x)) ** 2 for x, y in bucket_pts)
    wake_bucket_r2 = 1.0 - b_sse / b_sst if b_sst > 0 else 0.0
    by_identity = defaultdict(list)
    for (oid, role), values in records.items():
        by_identity[_key(graph.ops[oid], role)].append(median(values)/1000)
    library = {key: [median(values), len(values)] for key, values in by_identity.items()}
    # Fit dispatch, notify, and zero-backoff counter wake intercept directly from G0.
    hardware = PhysicalParams(
        dispatch_us=median(runtime[0])/1000,
        notify_us=median(runtime[1])/1000,
        wake_us=wake_base_us,
    )
    anchors = micro_anchors(guard)
    # Use the rotating K8 QKV cold dual-arm experiment to infer the sustained
    # read ceiling under both layouts. The write capacity remains a prior.
    qkv_bytes = 24576*6144*33/32
    read_rate = median((qkv_bytes / (anchors["k8_qkv_stock"]["value"]*hardware.nd_efficiency),
                        qkv_bytes / (anchors["k8_qkv"]["value"]*hardware.panel_nz_efficiency)))
    hardware = replace(hardware, read_bytes_per_us=read_rate)
    nonempty_waits.sort()
    provenance = {
        "G0_ranks": ranks, "G0_plan_sha256": graph.given_plan.source_sha256,
        "G0_marker_samples": list(map(len, runtime)), "G1_p4_full_graph_ms": p4_ms,
        "G1_role": "full-graph calibration check",
        "fixed_prior": "tile_cost_model.py and final specification",
        "fitted_global_parameters": [
            "dispatch_us", "notify_us", "read_bytes_per_us",
            "wake_base_us", "wake_per_lane_us",
        ],
        "read_capacity_source": "K8 QKV cold dual-arm ABBA, normalized by layout efficiency",
        "write_capacity_source": "fixed A5 prior; no matched independent sustained write probe",
        "wake_base_us": wake_base_us,
        "wake_per_lane_us": wake_per_lane_us,
        "wake_r2": wake_r2,
        "wake_bucket_r2": wake_bucket_r2,
        "wake_bucket_ols_r2": wake_bucket_ols_r2,
        "wake_samples": len(wake_points),
        "wake_occurrence_samples": sum(len(v) for v in wake_occ_by_w.values()),
        "wake_by_w_phys": {
            str(w): {
                "counters": len(wake_med_by_w[w]),
                "occurrences": len(wake_occ_by_w[w]),
                "counter_median_us": median(wake_med_by_w[w]),
                "occurrence_median_us": median(wake_occ_by_w[w]),
            }
            for w in sorted(wake_med_by_w)
        },
        "no_wait_residual_median_us": median(runtime[2]) / 1000 if runtime[2] else 0.0,
        "empty_wait_marker_samples": len(empty_waits),
        "empty_wait_marker_median_us": median(empty_waits) / 1000 if empty_waits else 0.0,
        "nonempty_wait_samples": len(nonempty_waits),
        "nonempty_wait_p01_us": nonempty_waits[len(nonempty_waits) // 100] / 1000 if nonempty_waits else 0.0,
    }
    # wake(W_phys) is calibrated end-to-end from max_u(notify_end) to body_start,
    # already absorbing spin-poll exit. Set poll_us=0.0 to avoid double-counting.
    provenance["poll_us"] = 0.0
    provenance["poll_us_note"] = "disabled (0.0); spin-poll exit latency is absorbed by G0 wake(W_phys)"
    if len(indexer_keys) != 1 or len(indexer["query"]) != 8*len(indexer["pool"]):
        raise ValueError("inconsistent G0 indexer calibration geometry")
    provenance["indexer_quant_body_us"] = {k: median(v)/1000 for k,v in indexer.items()}
    provenance["indexer_quant_samples"] = {k: len(v) for k,v in indexer.items()}
    provenance["indexer_quant_key"] = indexer_keys.pop()
    provenance["fitted_global_parameters"].append("indexer_quant_body_us")
    provenance["li_body_us"] = {k: median(v)/1000 for k,v in sorted(li.items())}
    provenance["li_samples"] = {k: len(v) for k,v in sorted(li.items())}
    provenance["li_reference_keys"] = graph.impl.context_rows//4
    provenance["fitted_global_parameters"] += ["li_body_us", "sfa_gather_us_per_byte"]
    params = FrozenParams(hardware, library, anchors, provenance, BOUNDARY)
    op = next(o for o in graph.ops if o.family == "sfa" and o.sfa_geometry)
    rates = [_sample(op, role, params)[0] for role in ("AIC","AIV")]
    rows, _, _, dim, keys, stride = op.sfa_geometry
    workers = op.tiling[0]
    # Invert only the matched G0 MIX service, removing read/write service.
    read = keys*stride/min(hardware.single_bytes_per_us,
                         hardware.read_bytes_per_us*hardware.nd_efficiency/workers)
    observed = max(rates) - tensor_bytes(op.output_shapes[0],op.dtype[-1]) / min(
        hardware.mixed_bytes_per_us, workers*hardware.single_bytes_per_us)
    lo, hi = 0., observed/(keys*stride)
    for _ in range(40):
        mid = (lo+hi)/2
        stages = sparse_stages(op.sfa_geometry, workers, BOUNDARY, mid)
        if sparse_pipeline(stages, read) < observed:
            lo = mid
        else:
            hi = mid
    provenance["sfa_gather_us_per_byte"] = hi
    provenance["sfa_g0"] = {"shape":op.sfa_geometry,"workers":workers,"role_us":rates,
                            "scope":"effective MIX residual, gather and unseparated vector work"}
    return params


@dataclass(frozen=True)
class TileCost:
    compute_us: float
    miss_bytes: float
    bandwidth: float
    serial_us: float
    source: str
    logical_bytes: float = 0
    write_bytes: float = 0
    conflict: str = ""
    side_envelope_us: tuple[float, float] | None = None
    dependent_vector_us: float = 0
    aiv_net_us: tuple[float, float] | None = None
    strip_services: tuple = ()
    write_bytes_by_tile: tuple[float, ...] = ()
    sfa_stages: tuple = ()
    workers: tuple = ()

    @property
    def service_us(self):
        service = hypot(self.compute_us, self.miss_bytes / self.bandwidth) + self.serial_us
        if self.sfa_stages:
            return sparse_pipeline(self.sfa_stages, self.miss_bytes/self.bandwidth) + self.serial_us
        return max(service + self.dependent_vector_us, max(self.aiv_net_us or self.side_envelope_us or (0,)))


def _micro_anchor(op, params):
    name = op.name
    count, role = op.tiling
    a, *weights = op.input_shapes or ((),)
    output = op.output_shapes[-1] if op.output_shapes else ()
    key = BODY_KEYS.get(name)
    if key in params.anchors:
        return params.anchors[key]["value"], key
    key = None
    includes_wrapper = False
    if op.variant == "K7-q_b-T32":
        key, includes_wrapper = "k7_qb", True
    elif op.variant == "K7-expand_pool":
        # Paired 255K microbench delta is only a comparison; do not use
        # absolute standalone graph launch as a W8 8960 tile body.
        return None
    elif "k1_panelnz" in name:
        key = "k1_w13" if "w13" in name else "k1_w2"
    elif name in ("matmulA5_fp8_transB", "glm53_10t_k8_panelnz_w8"):
        io = a[-1:], output[-1:]
        key = {((6144,), (24576,)): "k8_qkv", ((8192,), (6144,)): "k8_kda_o",
               ((16384,), (6144,)): "k8_c8_o", ((128,), (8192,)): "k10_short"}.get(io)
        if key and name == "matmulA5_fp8_transB":
            if key != "k8_qkv" or count == 96:
                key += "_stock"
            else:
                key = None
    elif "_k11_panelnz" in name:
        io = (a[-1:], output[-1:])
        key = {((2048,), (16384,)): "k11_qb", ((6144,), (2048,)): "k11_qa",
               ((6144,), (24576,)): "k11_dense_up", ((12288,), (6144,)): "k11_dense_down"}.get(io)
    elif name == "glm53_10t_kda_fbgb_panelnz_w8":
        key = "k10_short"
    elif name == "glm53_10t_k13_shared_panelnz_w8":
        key = "k13_up" if a[-1:] == (6144,) else "k13_down"
    elif name == "k16_proj_fp32_nz":
        key = "k16_proj"
    elif name == "k16_post_register_64t":
        key = "k16_post"
    elif name == "k17_bf16_nz":
        key, includes_wrapper = "k17_local", True
    if key is None:
        return None
    value = params.anchors[key]["value"]
    p = params.physical
    workers = 32 if role in ("MIX", "AIC") else 64
    waves = ceil(count / workers)
    return (max(params.boundary["minimum_body_us"], value / waves - p.dispatch_us - p.notify_us
                - (p.prolog_us if includes_wrapper else 0)), key)


def _transport(op, params, reference):
    a = params.anchors
    b = params.boundary
    rtt, rate = b["hccs_rtt_us"], b["hccs_bytes_per_us"]
    if op.name.startswith("k17_all_"):
        # DP8 times constrain the serialized chain. Use bytes to distribute
        # its communication residual, keeping the local GEMM anchor separate.
        delta = max(0, a["k17_dp8"]["value"] - a["k17_local"]["value"])
        gather = 8*6144*2
        scatter = 8*19360*2
        portion = (gather if op.name == "k17_all_gather" else scatter) / (gather+scatter)
        return delta * portion
    if op.variant == "K4-combine-T32" and reference is not None:
        return max(0.1, reference + a["k4_local"]["value"] - a["k4_local_stock"]["value"])
    if op.variant.startswith("K9-combine") and reference is not None:
        return max(0.1, reference + a["k9_local"]["value"] - a["k9_local_stock"]["value"])
    size = op.traffic_bytes
    if op.communication in ("two_shot_reduce_scatter", "two_shot_allreduce"):
        return rtt + (7/8)*size/rate + b["tp_software_us"]
    if op.communication.startswith("ep_local_"):
        return 0.0
    if op.communication.startswith("ep_"):
        return rtt + size/rate + b["ep_software_us"]
    if reference is not None:
        return reference
    return 2*rtt + b["unknown_transport_protocol_us"]


def cube_rate(op, boundary):
    weights = op.dtype[1:2]
    if op.expert_count or (weights and "float4" in weights[0] and "float4" in op.dtype[0]):
        return boundary["cube_fp4_flops_per_core_us"]
    if weights and ("bfloat16" in weights[0] or weights[0] in ("bf16","float32","torch.float32")):
        return boundary["cube_bf16_flops_per_core_us"]
    return boundary["cube_fp8_flops_per_core_us"]


def estimate(op, role, params, *, transport_stock=None, vector_stock=None):
    p = params.physical
    boundary = params.boundary
    count, _ = op.tiling
    stock_sample, stock_source = _sample(op, role, params)
    matched = _micro_anchor(op, params)
    if (op.name == "matmulA5_fp8_transB" and stock_sample is not None
            and matched is not None and matched[1] in STOCK_GEMM_ANCHORS):
        matched = None
    pure = matched[1] if matched and matched[1] in PURE_BODY_FIELDS else None
    anchor, source = (matched[0], f"ABBA geometry transfer [{matched[1]}]") if matched else (None, stock_source)
    if op.name == "moe_combine" and op.communication == "ep_combine":
        # Each peer owns a distinct return slice. Shared injection bandwidth
        # bounds the aggregate. Local reads precede transfer and GM stores.
        payload = op.traffic_bytes
        link = boundary["hccs_rtt_us"] + count*payload/boundary["hccs_bytes_per_us"]
        return TileCost(0,payload,p.single_bytes_per_us,link+boundary["ep_software_us"],
                        "EP aggregate injection + local read/write",payload,payload)
    if op.communication.startswith("ep_local_"):
        return TileCost(0,op.traffic_bytes,p.single_bytes_per_us,p.prolog_us,
                        "analytic local EP8 data motion", op.traffic_bytes,op.traffic_bytes)
    if op.communication:
        total = _transport(op, params, stock_sample if stock_sample is not None else transport_stock)
        return TileCost(0, 0, p.single_bytes_per_us, total, source)
    if op.variant == "K7-expand_pool" and transport_stock is not None:
        # Difference of identical wrappers; apply once to the local body.
        a = params.anchors
        anchor = max(0.1, transport_stock + a["k7_expand"]["value"] - a["k7_expand_stock"]["value"])
        source = "ABBA+G0"
    if (op.name == "dynamic_mx_quant" and op.input_shapes
            and op.input_shapes[0] == (8, 128)):
        arm = "candidate" if op.variant == "K7-tiny_quant-T1" else "stock"
        if f"k7_tiny_quant_{arm}" in params.anchors:
            anchor = params.anchors[f"k7_tiny_quant_{arm}"]["value"] - p.dispatch_us - p.notify_us
            source = "ABBA amortized"
    if "_kda_s0_factors_direct_pool" in op.name and transport_stock is not None:
        a = params.anchors
        # K6 compares complete stages. K12 already removes the copy from the
        # graph, so only carry across its kernel-only paired delta.
        layers = boundary["k12_chain_layers"]
        delta = (a["k6"]["value"]-a["k6_stock"]["value"])/layers
        anchor = max(0.1, transport_stock + delta)
        s0_anchor = "s0_59_layer_s0_mx_candidate"
        if "_v3_mxquant" in op.name and s0_anchor in a:
            anchor = a[s0_anchor]["value"] - p.notify_us - p.dispatch_us
        if "_conv_v3" in op.name:
            anchor = max(boundary["minimum_body_us"], anchor - a["k12_s0_delta"]["value"]/layers)
        source = "ABBA+G0"
    if op.name == "k16_proj_fp32_nz" and transport_stock is not None:
        anchor = max(0.1, transport_stock - params.anchors["k16_proj_saving"]["value"])
        source = "ABBA+G0"
    if "reduce_hin_norm" in op.name and transport_stock is not None:
        a = params.anchors
        # The fused stock site's hidden branch is the only calibrated
        # envelope; retain it with the measured local chain improvement.
        delta = a["k5_chain"]["value"] - a["k5_chain_stock"]["value"]
        anchor = max(0.1, transport_stock + delta)
        source = "ABBA+G0"
    elif "reduce_mix_sinkhorn" in op.name and transport_stock is not None:
        anchor, source = transport_stock, "G0 fused envelope"
    if op.name == "glm53_10t_router_splitk_w8":
        anchor = p.prolog_us + ceil(384/512)*p.bf16_k512_us
        source = "analytic split-K"
    elif op.name == "glm53_10t_router_reduce_topk_w8":
        split = p.prolog_us + p.bf16_k512_us
        # The standalone route pass scans all rows once. No production B8
        # Routes service is hidden in the reduce body.
        routes_io = 8*16*(4+4)+56*4
        routes = p.prolog_us + routes_io/p.single_bytes_per_us
        anchor = max(0.1, params.anchors["k2_router"]["value"]-split-routes-
                     3*(p.dispatch_us+p.notify_us))
        source = "ABBA fused router residual"
    if not pure and op.name == "glm53_10t_kda_fgb_splitk_w8":
        anchor = p.prolog_us + boundary["k10_split_k512_steps"]*p.fp8_k512_us
        source = "analytic split-K"
    elif not pure and op.name == "glm53_10t_kda_fgb_reduce_epilogue_w8":
        # check_kda_fgb_splitk_w8.py captures split/reduce followed by two
        # default-layout FB/GB projections in the single case. Deduct the
        # stock tails as a Cube wave envelope. Production's Panel-NZ tails
        # use the candidate short-call fixture separately.
        split = p.prolog_us + boundary["k10_split_k512_steps"]*p.fp8_k512_us
        stock_tail = boundary["k10_single_stock_short_waves"]*params.anchors["k10_short_stock"]["value"]
        anchor = max(boundary["minimum_body_us"], params.anchors["k10_fgb"]["value"]
                     - stock_tail - split - 2*(p.dispatch_us+p.notify_us))
        source = "ABBA FGB split/reduce residual"
    if op.family == "routed_gemm":
        weight = params.anchors["k1_w13_bytes" if "w13" in op.name else "k1_w2_bytes"]["value"]
    else:
        weight = op.traffic_bytes
    if op.name == "glm53_10t_kda_fgb_splitk_w8":
        weight = 6144*320*33//32
    count = max(1, count)
    traffic = weight/count
    logical_read_bytes = traffic
    if op.indexed_writeback is not None:
        logical_read_bytes = op.indexed_writeback.state_bytes_per_head_all_rows
        traffic = logical_read_bytes if op.indexed_writeback.shadow_read_policy == "bypass" else 0
    # Source APIs return existing cache storage for these indexed updates.
    # The full cache is never materialized as a new output allocation.
    new_output_bytes = sum(tensor_bytes(shape, dtype) for i, (shape, dtype) in enumerate(
        zip(op.output_shapes, op.dtype[op.input_count:], strict=True))
        if i not in op.inplace_outputs)
    local_write_bytes = sum(w.logical_bytes for w in op.storage_writes)
    out_bytes = (new_output_bytes+local_write_bytes)/count
    write_bytes_by_tile = ()
    if op.name == "glm53_c8_indexer_quant_batched" and op.storage_writes:
        if count != op.input_shapes[0][0]:
            raise ValueError("batched indexer requires one worker per row")
        output_bytes = [new_output_bytes/count]*count
        for write in op.storage_writes:
            for row in write.row_ids:
                output_bytes[row] += write.bytes_per_row
        if len(set(output_bytes)) > 1:
            write_bytes_by_tile = tuple(output_bytes)
    elif op.name == "glm53_10t_c8_indexer_quant_retain_w8" and op.storage_writes:
        rows = op.input_shapes[0][0]
        if count != rows+1:
            raise ValueError("W8 indexer requires one query worker per row and one pool worker")
        query,scale,lengths,*_,retained = (
            tensor_bytes(shape,dtype) for shape,dtype in zip(op.output_shapes,op.dtype[op.input_count:],strict=True))
        output_bytes = [(query+scale)/rows]*rows
        output_bytes[0] += lengths
        write_bytes_by_tile = (*output_bytes, retained+local_write_bytes)
    write_capacity = min(p.mixed_bytes_per_us, count*p.single_bytes_per_us)
    write_us = out_bytes*count/write_capacity
    effective = p.panel_nz_efficiency if op.layout == "PanelNZ" else p.nd_efficiency if op.layout == "ND" else 1
    parallelism = min(max(1, count), 32 if role in ("AIC", "MIX") else 64)
    bandwidth = min(p.single_bytes_per_us, p.read_bytes_per_us*effective/parallelism)
    if op.sfa_geometry and "k14" not in op.name:
        stages = sparse_stages(op.sfa_geometry, count, boundary,
                               params.provenance.get("sfa_gather_us_per_byte",0))
        return TileCost(0,traffic,bandwidth,0,"G0 sparse MIX pipeline",logical_read_bytes,
                        out_bytes,sfa_stages=stages)
    if op.name == "k16_post_register_64t" and count == 64:
        # The K16 candidate has a matched 64-worker chain. Reserve its issued
        # output write in the bus model and charge the measured boundary once.
        anchor = max(boundary["minimum_body_us"], params.anchors["k16_post"]["value"]
                     - p.dispatch_us - p.notify_us - write_us)
        source = "ABBA K16 64-worker chain"
    if pure:
        # Per-worker body already excludes wrappers. Undo reference memory
        # service once, leaving actual traffic and contention to the engine.
        source = f"M0 pure body [{pure}]"
        reference_read = traffic / bandwidth
        reference_bytes = out_bytes
        if pure == "k1_w2_body":
            reference_bytes = 192*2*boundary["routed_fixture_rows"]
        elif pure == "k14_combine4_body":
            # Four cache-identified partial slices, no anonymous HBM request.
            reference_read = 4*op.input_shapes[0][-1] / p.single_bytes_per_us
        reference_write = reference_bytes / min(p.single_bytes_per_us, p.mixed_bytes_per_us/parallelism)
    elif op.name.startswith("glm53_10t_sfa_k14_combine"):
        return TileCost(boundary["k14_combine_vector_compute_us"], 0, bandwidth,
                        boundary["k14_combine_vector_serial_us"], "analytic K14 combine",
                        write_bytes=out_bytes)
    elif op.name.startswith("glm53_10t_sfa_k14_split"):
        splits = int(op.name[-1])
        partial_bytes = tensor_bytes(op.output_shapes[0], op.dtype[op.input_count])/count
        combine = hypot(partial_bytes/p.single_bytes_per_us, boundary["k14_combine_vector_compute_us"])
        combine += boundary["k14_combine_vector_serial_us"]
        stages = ceil(count/parallelism) + 1
        final_bytes = tensor_bytes(op.input_shapes[0], op.dtype[0])
        total_write_us = write_us + final_bytes/min(p.mixed_bytes_per_us, count*p.single_bytes_per_us)
        anchor = max(boundary["minimum_body_us"], (params.anchors[f"k14_split{splits}"]["value"]
                     - combine - total_write_us - stages*(p.dispatch_us+p.notify_us))/ceil(count/parallelism))
        source = "ABBA K14 split+combine allocation"
    measured = anchor if anchor is not None else stock_sample
    if (not pure and measured is not None and not op.name.startswith("glm53_10t_sfa_k14_")
            and op.name != "k16_post_register_64t" and not source.startswith("analytic")
            and op.family != "routed_gemm"):
        measured = max(boundary["minimum_body_us"], measured-write_us)
    if measured is not None:
        cold_us = traffic/bandwidth
        if pure:
            measured -= reference_write
            cold_us = reference_read
        # A conflict is evidence about the model/fixture, not a licence to
        # change weight storage bytes. Retain a compute lower estimate.
        conflict = ("cold HBM estimate exceeds fixture body; fixture L2 residency or effective bandwidth differs"
                    if cold_us >= measured else "")
        compute = sqrt(max(0.0, measured**2 - cold_us**2))
        if pure:
            compute = max(boundary["minimum_body_us"], compute)
        compute = max(compute, op.flops/(count*cube_rate(op, boundary)))
        side = None
        if op.tiling[1] == "MIX":
            measured_sides = tuple(_sample(op, f"AIV{i}", params)[0] for i in range(2))
            if all(t is not None for t in measured_sides):
                side = measured_sides
            elif vector_stock is not None and all(t is not None for t in vector_stock):
                side = vector_stock
        vector_tail = 0
        net = None
        if op.family == "routed_gemm":
            from .routing import routed_floor, routed_lanes
            experts = boundary["routed_fixture_experts"]
            rows = boundary["routed_fixture_rows"]
            fixture = tuple(rows//experts + (i < rows % experts) for i in range(experts))
            floors = [routed_floor(op, lane, boundary) for lane in routed_lanes(op, fixture)]
            compute = max(compute, max(f[0] for f in floors))
            if "w13" in op.name:
                v = max(f[1] for f in floors)
                net = (v, v)
                vector_tail = max(routed_floor(op, lane[-1:], boundary)[1] for lane in routed_lanes(op, fixture))
        return TileCost(compute, traffic, bandwidth, 0, source, logical_read_bytes, out_bytes, conflict, side, vector_tail, net,
                        write_bytes_by_tile=write_bytes_by_tile)
    if op.family in ("gemm", "routed_gemm", "grouped_gemm"):
        mnk = matrix_geometry(op) if op.split_axis else op.gemm_mnk
        k = mnk[2] if mnk else op.shape[0][-1] if op.shape and op.shape[0] else 512
        if op.split_axis == "K":
            k = ceil(k/count)
        bf16 = any("bfloat16" in dt or dt in ("bf16","float32") for dt in op.dtype[1:2])
        compute = ceil(k / 512) * (p.bf16_k512_us if bf16 else p.fp8_k512_us)
        if op.name.endswith("lmhead") or "lmheadA5" in op.name:
            compute = ceil(k/128) * p.lmhead_k128_us
        if op.family == "grouped_gemm":
            compute = max(compute, op.flops / (parallelism * boundary["grouped_effective_flops_per_core_us"]))
        compute = max(compute,op.flops/(count*cube_rate(op,boundary)))
        return TileCost(compute, traffic, bandwidth, p.prolog_us, source, traffic, out_bytes)
    serials = boundary["unmeasured_serial_us"]
    serial = serials.get(op.family, serials["default"])
    compute = max(boundary["minimum_analytic_vector_us"],
                  op.flops / (parallelism * boundary["vector_effective_flops_per_core_us"]))
    if op.family in ("indexer", "router") and "topk" in op.name:
        compute += max(1, ceil(traffic/4096))
    return TileCost(compute, traffic, bandwidth, serial, source, logical_read_bytes, out_bytes,
                    write_bytes_by_tile=write_bytes_by_tile)


def with_workers(op, cost, params, context, lengths=None):
    """Specialize only when the execution geometry is known."""
    count, _ = op.tiling
    p = params.physical
    workers = []
    if op.name == "glm53_10t_li_m8_local_topk" and "li_body_us" in params.provenance:
        lengths = li_lengths(op, context, lengths)
        for i in range(count):
            work = local_topk(op,i,lengths)
            body = params.provenance["li_body_us"][li_class(work)]
            # G0 body includes the GM store. Skipped tiles never store pairs.
            write = 0 if work.early_return else cost.write_bytes
            net = max(0,body-write/p.single_bytes_per_us)
            if not work.early_return:
                reference = params.provenance["li_reference_keys"]
                # Histogram work is 256-aligned. Bound the fixed part by G0 skip.
                fixed = min(net, params.provenance["li_body_us"]["skip_first"])
                net = fixed+(net-fixed)*ceil(max(work.keys,512)/256)/ceil(reference/256)
            workers.append(replace(cost,compute_us=net,serial_us=0,write_bytes=write,
                                   miss_bytes=0,source="G0 LI "+li_class(work)))
    elif (op.name == INDEXER and count == 9 and len(cost.write_bytes_by_tile) == 9
          and _key(op, "AIV", source_compatible=True) == params.provenance.get("indexer_quant_key")):
        calibrated = params.provenance["indexer_quant_body_us"]
        for i, write in enumerate(cost.write_bytes_by_tile):
            kind = "pool" if i == 8 else "query"
            workers.append(replace(cost, compute_us=max(0., calibrated[kind]-write/p.single_bytes_per_us),
                                   serial_us=0., write_bytes=write, write_bytes_by_tile=(),
                                   source=f"G0 indexer quant {kind}"))
    elif op.family == "gemm" and (op.split_axis or op.gemm_mnk):
        axis = op.split_axis or "N"
        mnk = matrix_geometry(op)
        for i in range(count):
            work = matrix_tile(mnk,axis,count,i)
            rate = cube_rate(op,params.boundary)
            local = cube_time(work,rate)
            if cost.source == "analytic":
                unit = p.bf16_k512_us if rate == params.boundary["cube_bf16_flops_per_core_us"] else p.fp8_k512_us
                base = (ceil(work.k/128)*p.lmhead_k128_us if op.name.endswith("lmhead")
                        or "lmheadA5" in op.name else ceil(work.k/512)*unit)
            else:
                base = cost.compute_us
            workers.append(replace(cost,compute_us=max(local,base) if not work.early_return else 0))
    return replace(cost,workers=tuple(workers)) if workers else cost


def stock_reference(op, graph, role, params):
    """Look up the exact old geometry for the explicit silent replacements."""
    if graph is None:
        return None
    reverse = {
        "k16_proj_fp32_nz": ("glm53_mhc_batch_splitk_project",),
        "k16_post_register_64t": ("glm53_10t_mhc_post_w8",),
        "glm53_10t_mhc_batch_splitk_reduce_hin_norm_mxquant": ("glm53_10t_mhc_batch_splitk_reduce_norm_mxquant",),
        "glm53_10t_mhc_batch_splitk_reduce_mix_sinkhorn": ("glm53_10t_mhc_batch_splitk_reduce_norm_mxquant",),
        "K4-combine-T32": ("K4-combine-T8",),
        "K7-expand_pool": ("expand_pool_topk_and_append_tail",),
        "K7-tiny_quant-T1": ("dynamic_mx_quant",),
        "glm53_10t_kda_s0_factors_direct_pool": ("glm53_10t_kda_s0_factors_fast_body",),
        "glm53_10t_kda_s0_factors_direct_pool_v3_mxquant": ("glm53_10t_kda_s0_factors_fast_body",),
        "glm53_10t_kda_s0_factors_direct_pool_conv_v3_mxquant": ("glm53_10t_kda_s0_factors_fast_body",),
    }
    candidates = reverse.get(op.variant)
    if not candidates:
        return None
    values = []
    for old in graph.ops:
        if old.variant not in candidates:
            continue
        if old.shape != op.shape and op.family not in ("transport", "kda_state", "mhc"):
            continue
        sample = params.samples.get(_key(old, role))
        if sample is not None:
            values.append(sample[0])
    return median(values) if values else None
