"""Post-freeze label access and lower-bound compatibility checks."""

from fractions import Fraction
import json
from math import isfinite

from .evidence import ARCHIVE, HISTORICAL_CATALOG, VERSIONS, digest, one, simulator_sha256, unseal


def _track1_certificate(path):
    """Read only the certificate prefix of Track 1's pretty-printed export."""
    sections = {}
    current = None
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.startswith('  "'):
                if current is not None:
                    sections[current] = json.loads("".join(lines).strip().removesuffix(","))
                    if current == "theory":
                        break
                field, _, value = line.partition(":")
                field = field.strip().strip('"')
                current = field if field in {"hardware", "theory"} else None
                lines = [value]
            elif current is not None:
                lines.append(line)
    if set(sections) != {"hardware", "theory"}:
        raise ValueError("Track 1 certificate sections are missing")
    return sections


def check_bounds(predicted_ms, lower_ms, *, compatible):
    if not isfinite(predicted_ms) or predicted_ms <= 0:
        raise ValueError("expected positive finite graph duration")
    if lower_ms is None or not compatible:
        return {"status": "UNPAIRED", "raw_prediction_ms": predicted_ms, "lower_ms": lower_ms}
    if not isfinite(lower_ms) or lower_ms < 0:
        raise ValueError("expected finite nonnegative certificate")
    residual = predicted_ms-lower_ms
    return {"status": "PASS" if residual >= 0 else "BOUND_VIOLATION",
            "raw_prediction_ms": predicted_ms, "lower_ms": lower_ms, "residual_ms": residual}


def p9b_guard(origin_sha256, plan_sha256, endpoint, predicted_ms, *, certificate_path=None,
              baseline_plan_sha256=None, static_audit=None):
    """Use Track 1's compiled certificate without calling timing-reading helpers."""
    path = certificate_path or ARCHIVE / "track1_a5_theory_v6.json"
    try:
        from mk_sim.a5_resource_theory import (
            BoundCertificate, CRITICAL_STAT, ExecutionContract, compare_contract_compatible_observation,
        )
        theory = _track1_certificate(path)["theory"]
        contract_fields = dict(theory["contract"])
        contract_fields["active_dp_ranks"] = tuple(contract_fields["active_dp_ranks"])
        contract = ExecutionContract(**contract_fields)
        reorder = baseline_plan_sha256 is not None and baseline_plan_sha256 != plan_sha256
        tier = "A_partition" if reorder else "A_ABI"
        entry = dict(theory["tiers"][tier])
        rational = entry["lower_ns"]
        entry["lower_ns"] = Fraction(rational["numerator"], rational["denominator"])
        certificate = BoundCertificate(**entry)
    except (ImportError, AttributeError, KeyError, FileNotFoundError, TypeError) as error:
        return check_bounds(predicted_ms, None, compatible=False) | {"reason": str(error)}
    compatible = (
        endpoint == "op0_to_last_op_full_logits" and contract.graph_digest == origin_sha256
        and contract.plan_digest == (baseline_plan_sha256 if reorder else plan_sha256)
        and (not reorder or (static_audit is not None and len(static_audit) == 6
                             and set(static_audit.values()) == {"PASS"}))
        and contract.window_rows == 8
        and contract.prefix_tokens == 8960 and contract.topology == "TP1/DP8/EP8"
        and contract.routing_digest is None and len(contract.active_dp_ranks) == 8
        and certificate.tier == tier and certificate.endpoint == contract.endpoint
        and certificate.status in ("CONDITIONAL", "PROVEN")
    )
    lower_ms = float(certificate.lower_ns / 10**6)
    out = check_bounds(predicted_ms, lower_ms, compatible=compatible)
    if compatible:
        if not reorder:
            observation = {"endpoint": contract.endpoint, "stat_type": CRITICAL_STAT,
                           "ms": predicted_ms, "contract": contract, "source": "v6 prediction"}
            compared = compare_contract_compatible_observation(certificate, contract, observation)
            if compared.get("bound_violation") != (out["status"] == "BOUND_VIOLATION"):
                raise ValueError("Track 1 and v6 lower-bound comparison disagree")
    from .evidence import canonical
    return out | {"certificate_status": certificate.status, "certificate_sha256": digest(canonical(theory)),
                  "certificate_rule": certificate.rule_id, "conditions": certificate.assumptions,
                  "candidate_plan_sha256": plan_sha256, "tier": tier,
                  "compatible_tiers": ["A_semantic", "A_partition"] if reorder and compatible else [tier],
                  "comparison_scope": "same mandatory work and placement, validated reorder"
                  if reorder else "same P9-B graph and plan"}


def _legacy_cold_weight_guard(info, estimate):
    """Apply Track 1's HBM conservation rule to replicated full-head graphs."""
    from mk_sim.a5_resource_theory import (
        ResourceCapacity, build_lmhead_resource_ledger, build_moe_resource_ledger, capacity_bound_ns,
    )
    head = info.get("head_witness", {})
    witness = info.get("cold_weight_witness", {})
    if (info["endpoint"] != "op0_to_last_op_full_logits" or head.get("op") != "matmul_lmheadA5"
            or head.get("shape") != [[8,6144],[154880,6144],[8,154880]]
            or head.get("dtype") != ["torch.bfloat16"]*3
            or (witness.get("ranks"), witness.get("rows_per_rank"), witness.get("routed_slots")) != (8,8,75)
            or witness.get("common_weight_bytes", 0) <= 0):
        return check_bounds(estimate, None, compatible=False)
    hardware = _track1_certificate(ARCHIVE/"track1_a5_theory_v6.json")["hardware"]
    cap = ResourceCapacity(**hardware["rates"]["HBM"])
    expert = build_moe_resource_ledger([1,0,0,0,0,0,0])
    active_slots = witness["routed_slots"]*16
    rank_slots = -(-active_slots//witness["ranks"])
    expert_bytes = rank_slots*(expert["w13_weight_bytes"]+expert["w2_weight_bytes"])
    head_bytes = build_lmhead_resource_ledger()["full_weight_bytes"]
    rank_bytes = witness["common_weight_bytes"]+expert_bytes+head_bytes
    lower = float(capacity_bound_ns(rank_bytes, cap, "B", required=True, resource="HBM")/10**6)
    from .evidence import canonical
    return check_bounds(estimate, lower, compatible=True) | {
        "tier": "A_partition", "certificate_rule": "cold_weight_pigeonhole",
        "certificate_sha256": digest(canonical(hardware)), "comparison_scope":
        "full op0-to-logits graph; replicated backbone and full BF16 head; eight EP owner HBM domains",
        "conditions": [*cap.conditions, "cold single-window weights", "16 distinct experts per token",
                       "source-backed static matrix allocations are disjoint across layers"],
        "weight_bytes": rank_bytes, "witness": witness, "source": head["source"]}

def _signed(predicted, truth):
    if not isfinite(predicted) or predicted <= 0 or not isfinite(truth) or truth <= 0:
        raise ValueError("invalid timing for scoring")
    return (predicted/truth-1)*100


def evaluate(predictions, truth):
    rows, deltas = {}, []
    previous = None
    for version in VERSIONS:
        info = predictions[version]
        predicted, measured = info["given_plan"]["L1"]["U_pooled_ms"], truth[version]
        gap = _signed(predicted, measured)
        rows[version] = {"predicted_ms": predicted, "truth_ms": measured, "signed_gap_pct": gap,
                         "within_5pct": abs(gap) <= 5.0,
                         "stock_ms": info["stock_plan"]["L1"]["U_pooled_ms"]}
        if previous:
            last, a, b = previous
            pd, td = predicted-a, measured-b
            limit = max(0.25, 0.30*abs(td))
            deltas.append({"pair": [last, version], "predicted_delta_ms": pd, "truth_delta_ms": td,
                           "direction_ok": (pd > 0)-(pd < 0) == (td > 0)-(td < 0),
                           "delta_error_ms": abs(pd-td), "delta_limit_ms": limit,
                           "delta_ok": abs(pd-td) <= limit})
        previous = version, predicted, measured
    return {"versions": rows, "increments": deltas,
            "gap_gate": all(row["within_5pct"] for row in rows.values()),
            "direction_gate": all(row["direction_ok"] for row in deltas),
            "increment_gate": all(row["delta_ok"] for row in deltas)}


def _verified_prediction(frozen, receipt, *, zero_shot=False):
    _, params_sha256 = unseal(frozen)
    predictions, prediction_sha256 = unseal(receipt)
    if predictions["params_sha256"] != params_sha256 or predictions["holdout_timing_reads"] != 0:
        raise ValueError("prediction receipt provenance mismatch")
    if zero_shot:
        if set(predictions["workloads"]) != {"GLM-5.2", "GLM-5.3 Flash 45L 118",
                                             "Zhiyuan Verify", "Zhiyuan Draft",
                                             "Zhiyuan Draft steps=3", "Zhiyuan Draft steps=7"}:
            raise ValueError("missing zero-shot workloads")
    elif set(predictions["versions"]) != set(VERSIONS):
        raise ValueError("missing holdout versions")
    directory = receipt.parent
    stage = "zero-shot" if zero_shot else "predict"
    binding_name = "zero_shot_prediction_binding.json" if zero_shot else "prediction_binding.json"
    binding, _ = unseal(directory/binding_name)
    audit_bytes = (directory/f"{stage}_read_audit.json").read_bytes()
    audit = json.loads(audit_bytes)
    fit_audit_bytes = (directory/"fit_read_audit.json").read_bytes()
    fit_audit = json.loads(fit_audit_bytes)
    expected = {
        "params_sha256": params_sha256, "prediction_sha256": prediction_sha256,
        "v6_sha256": simulator_sha256(), "audit_sha256": digest(audit_bytes),
        "evidence_sha256": digest((directory/f"{stage}_evidence.json").read_bytes()),
        "fit_audit_sha256": digest(fit_audit_bytes),
        "predict_pid": audit["pid"],
    }
    if (binding != expected or audit["stage"] != stage or fit_audit["stage"] != "fit"
            or any(row["holdout_timing_reads"] or row["blocked_read_attempts"] for row in (audit,fit_audit))
            or any(path.lower().endswith("_score.json") for path in audit["read_open_counts"])):
        raise ValueError("prediction source or independent read audit provenance mismatch")
    return predictions, prediction_sha256


def score(frozen, receipt):
    predictions, receipt_hash = _verified_prediction(frozen, receipt)
    # Pre-registered graph-device p50 labels from Wave 1. The independent
    # Wave 2 score process need not open the four raw diagnosis summaries.
    labels = {"P6": 28.702646255493164, "P7-B": 27.21589946746826,
              "P8-B": 26.260870933532715, "P9-B": 25.20665740966797}
    scored = evaluate(predictions["versions"], labels)
    scored["two_percent_gate"] = all(abs(row["signed_gap_pct"])<=2 for row in scored["versions"].values())
    scored.update(params_sha256=predictions["params_sha256"], prediction_sha256=receipt_hash,
                  label_source="Wave 1 registered trial1 256-sample graph-device medians")
    binding, _ = unseal(receipt.parent/"prediction_binding.json")
    scored.update(audit_sha256=binding["audit_sha256"], v6_sha256=binding["v6_sha256"])
    physical = {}
    for version, info in predictions["versions"].items():
        estimate = info["given_plan"]["L1"]["U_critical_ms"]
        physical[version] = (p9b_guard(info["origin_sha256"], info["plan_sha256"], info["endpoint"], estimate)
                             if version == "P9-B" else _legacy_cold_weight_guard(info, estimate))
    scored["physical_guards"] = physical
    scored["physical_gate"] = all(row["status"] == "PASS" for row in physical.values())
    scored["passed"] = all(scored[k] for k in ("gap_gate", "direction_gate", "increment_gate", "physical_gate"))
    history = {}
    for version, (truth, endpoint) in {
        "R1": (37.718, "op0_to_last_op_full_logits"), "R2": (45.075, "op0_to_last_op_without_lmhead")
    }.items():
        row = predictions["historical_retrodiction_reference"][version]
        time = row.get("L1", {}).get("U_pooled_ms")
        compatible = time is not None and row["endpoint"] == endpoint
        history[version] = row | {"truth_ms": truth, "truth_endpoint": endpoint,
                                  "signed_gap_pct": _signed(time, truth) if compatible else None}
    from .evidence import ROOT
    from statistics import median
    path = ROOT/"outputs/dspark/116-wave9abcd-20261209/diag-opt-unpacked/result/service.log"
    records = [json.loads(line.split("DSpark W8 timing ",1)[1])
               for line in path.read_text(encoding="utf-8",errors="replace").splitlines()
               if "DSpark W8 timing " in line and "graph_device" in line]
    trial = [x for x in records if "-trial1-" in x["request"]]
    if len(records)!=96 or len(trial)!=72 or len({(x["rank"],x["position"]) for x in trial})!=72:
        raise ValueError("unexpected Wave9D sample population")
    old = history["R1"]
    old["legacy_all_96_ms"] = median(x["ms"]["graph_device"] for x in records)
    truth = median(x["ms"]["graph_device"] for x in trial)
    old["trial1"] = {"pooled_ms":truth, "count":len(trial), "source":path.relative_to(ROOT).as_posix(),
                     "signed_gap_pct":_signed(old["L1"]["U_pooled_ms"],truth)}
    scored["historical_retrodiction_reference"] = history
    return scored


def score_zero_shot(frozen, receipt, conditional_replay):
    predictions, receipt_hash = _verified_prediction(frozen, receipt, zero_shot=True)
    workloads = predictions["workloads"]
    scores = {}
    catalog = json.loads(HISTORICAL_CATALOG.read_bytes())
    flash = workloads["GLM-5.3 Flash 45L 118"]
    comparison = flash["comparison"]
    record = one(d for d in catalog["datasets"] if d["id"] == comparison["catalog_id"])
    label = one(m for m in record["measurements"] if m["endpoint"] == flash["implementation"]["endpoint"]
                and m["statistic"] == comparison["statistic"])
    if label["exclude_tile_markers"] != comparison["exclude_tile_markers"] or label["unit"] != "ms":
        raise ValueError("incompatible 45L event envelope")
    for name, reference in {
        "GLM-5.2": 24.054, "GLM-5.3 Flash 45L 118": label["value"],
        "Zhiyuan Verify": 12.482146,
    }.items():
        work = workloads[name]
        if work["implementation"]["endpoint"] == "MK_AICore_event_envelope":
            estimate = one(work["L1"]["routing_windows"])["compute_tiles_only_critical_ms"]
            metric = "max_rank_compute_body_envelope"
        else:
            estimate = work["L1"]["rank_ms"][0]
            metric = "rank0_body_proxy"
        scores[name] = work | {"truth_ms": reference, "predicted_ms":estimate, "metric":metric,
                               "signed_gap_pct": _signed(estimate, reference),
                               "family_error_attribution": {
                                   "status": "UNPAIRED", "reason": "no matched per-family duration labels",
                                   "predicted_critical_path_us": work["L1"]["critical_path_family_us"]}}
    sensitivity = {}
    for steps in (1,3,7):
        name = "Zhiyuan Draft" if steps==1 else f"Zhiyuan Draft steps={steps}"
        sensitivity[name] = workloads[name] | {"truth_ms": None, "signed_gap_pct": None,
                                          "label_status": "unpaired recursive depth"}
    p52 = scores["GLM-5.2"]
    p52["tail_zero_shot"] = {"truth_ms": 29.799, "signed_gap_pct": _signed(p52["L1"]["U_pooled_ms"], 29.799)}
    injection = 6123.0-19.428
    p52["conditional_tail_replay"] = conditional_replay(injection) | {
        "external_arrival_delay_us": injection,
        "measured_tail_ms": 29.799, "applies_to_zero_shot_score": False,
        "source": "outputs/52/glm52-mk-graph-reference.md",
    }
    result = {"params_sha256": predictions["params_sha256"], "prediction_sha256": receipt_hash,
              "workloads": scores, "draft_sensitivity":sensitivity,
              "draft_observed_mk_ms":2.101033,
              "trace_identity":{"duplicate_sha256":"6082977cbf44816a59d768b699cef6011a27c2cea6ce8baf89114e73284cd7d9",
                                "paths":["outputs/52/trace","outputs/glm/trace"],"valid_for_45l":False}}
    binding, _ = unseal(receipt.parent/"zero_shot_prediction_binding.json")
    result.update(audit_sha256=binding["audit_sha256"], v6_sha256=binding["v6_sha256"])
    structure = predictions.get("Z-Structure", {})
    if "L1" in structure:
        record = one(x for x in catalog["datasets"] if x["id"] == structure["catalog_id"])
        label = one(x for x in record["measurements"] if x["endpoint"] ==
                    "MK_backbone_AICore_envelope_compute_tiles_only" and x["graph_id"] == structure["graph_id"])
        estimate = structure["L1"]["routing_windows"][0]["compute_tiles_only_critical_ms"]
        result["Z-Structure"] = structure | {"label": label, "predicted_compute_tiles_ms": estimate,
                    "predicted_graph_body_ms": structure["L1"]["U_critical_ms"],
                    "signed_gap_pct": _signed(estimate,label["value"]),
                    "comparison_scope": "ordinal max-rank envelope of issued compute tile bodies"}
    return result
