"""Run Track 1 v5.1 Nested Theoretical Bounds (Pure Proof) + Track 2 Empirical Validation & Replay."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SIM_DIR = Path(__file__).resolve().parent
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

from mk_sim.dag_hbm_sim import (
    build_endpoint_strict_decomposition,
    run_wave7_counterfactual_suite,
)
from mk_sim.theoretical_bounds import (
    build_p15_routing_audit_and_spec,
    build_priority_operator_nested_bounds,
    validate_and_bound_w8_routing_receipt,
)
from mk_sim.tile_cost_model import (
    DS7_ROOT,
    audit_ascendc_operator_dir,
    diagnose_unoptimized_profile,
    run_tile_cost_validation_suite,
)

REPO_ROOT = SIM_DIR.parents[1]
OUT_JSON = REPO_ROOT / "outputs/mk-sim-track1-20261210/tile_dag_validation.json"
OUT_THEORY_JSON = REPO_ROOT / "outputs/mk-sim-track1-20261210/nested_theoretical_bounds.json"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--w8-routing-receipt",
        type=Path,
        default=None,
        help="Optional frozen P1.5 8-rank W8 routing receipt JSON (`schema_version=w8_routing_receipt_v1`)",
    )
    args = parser.parse_args()

    # Track 1: Pure Nested Theoretical Bounds (ZERO empirical constants!)
    op_nested = build_priority_operator_nested_bounds()
    dag_val = run_wave7_counterfactual_suite(include_8rank_check=True)
    full_graph_ledger = build_endpoint_strict_decomposition(dag_val)
    p15_audit = build_p15_routing_audit_and_spec(inspect_wave7_trace=True)
    p15_instance_bound = None
    if args.w8_routing_receipt is not None:
        raw_receipt = json.loads(args.w8_routing_receipt.read_text(encoding="utf-8"))
        p15_instance_bound = validate_and_bound_w8_routing_receipt(raw_receipt)

    theory_payload = {
        "version": "v5.2-p15-closed",
        "track": "Track 1 Pure Theoretical Lower Bounds (A_semantic ⊃ A_partition ⊃ A_ABI) + P1.5 116 Real Same-Window Proof",
        "operator_nested_bounds": [r.to_dict() for r in op_nested],
        "full_graph_endpoint_strict_ledger": full_graph_ledger,
        "p15_routing_audit_and_spec": p15_audit,
        "p15_instance_routing_bound": p15_instance_bound,
    }
    OUT_THEORY_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_THEORY_JSON.write_text(json.dumps(theory_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Track 2: Calibrated Empirical Predictor, Source Clue Scanner & Post-op93 Replay
    tile_val = run_tile_cost_validation_suite()
    ops_root = DS7_ROOT / "examples/operators"
    source_audits = [
        audit_ascendc_operator_dir(ops_root / d).to_dict()
        for d in (
            "matmulA5_fp8_2d",
            "dynamic_mx_quant",
            "glm53_10t_mhc_batch_splitk_reduce_norm_mxquant",
            "expand_pool_topk_and_append_tail",
            "kv_quant_sparse_flash_attention",
        )
    ]

    worked_diagnoses = [
        diagnose_unoptimized_profile(
            op_name="W13_unopt_ND_chunk32 (Wave 7 raw incl. wait_8888)",
            raw_measured_us=77.14 + 28.84,
            mandatory_bytes=187_170_816,
            t_tiles_cur=32,
            target_t_tiles=32,
            wait_8888_us=28.84,
            layout="nd",
            working_set_bytes=1_310_195_712,
            chunk_rescan_ratio=213.91 / 187.17,
        ).to_dict(),
        diagnose_unoptimized_profile(
            op_name="C8_q_b_T43_wave2_tail (Card 3 isolated, target T'=32)",
            raw_measured_us=25.511,
            mandatory_bytes=34_603_008,
            t_tiles_cur=43,
            target_t_tiles=32,
            layout="panel_nz",
            working_set_bytes=311_427_072,
        ).to_dict(),
        diagnose_unoptimized_profile(
            op_name="SFA_H8_255K_GQA_wave2 (Card 0 isolated, target T'=8 H64)",
            raw_measured_us=159.248,
            mandatory_bytes=2048 * 528,
            t_tiles_cur=64,
            target_t_tiles=8,
            layout="panel_nz",
            gqa_head_splits=8,
        ).to_dict(),
        diagnose_unoptimized_profile(
            op_name="expand_pool_scalar_255K (Wave 7 scalar loop, no retile target)",
            raw_measured_us=11.545 + 9.384,
            mandatory_bytes=4096,
            t_tiles_cur=8,
            target_t_tiles=None,
            core_cap=64,
            wait_8888_us=9.384,
            has_scalar_loop=True,
        ).to_dict(),
    ]

    payload = {
        "version": "v5.2-p15-closed",
        "track1_nested_theoretical_bounds_path": str(OUT_THEORY_JSON.relative_to(REPO_ROOT).as_posix()),
        "endpoint_strict_full_graph_ledger": full_graph_ledger,
        "p15_routing_audit_and_spec": p15_audit,
        "p15_instance_routing_bound": p15_instance_bound,
        "track2_empirical_tile_cost_validation": tile_val,
        "track2_wave7_post_op93_replay_and_sensitivities": dag_val,
        "ascendc_source_clue_audits": source_audits,
        "worked_unoptimized_diagnoses": worked_diagnoses,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("=== [Track 1] Nested Theoretical Bounds (Zero Empirical Constants, Contract-Strict) ===")
    for r in op_nested:
        obs_parts = []
        for o in r.measured_observations:
            chk_abi = o["checks"]["A_ABI"]
            if chk_abi["status"] == "VALID_SAME_CONTRACT":
                obs_parts.append(f"{o['label']}={o['measured_us']:.2f}us (<= {chk_abi['ratio_ceil_2dp']:.2f}x vs L_ABI)")
            else:
                obs_parts.append(f"{o['label']}={o['measured_us']:.2f}us [{chk_abi['status']}]")
        obs_s = ", ".join(obs_parts)
        print(
            f"  {r.op_id:44s} | L_sem={r.semantic.lower_bound_us:6.3f} <= L_part={r.partition.lower_bound_us:6.3f} "
            f"<= L_ABI={r.abi.lower_bound_us:6.3f} us | mono={r.monotonicity_ok} viol={r.any_bound_violation} | {obs_s}"
        )

    print("\n=== [Track 2] Calibrated Tile Predictor (Empirical — NOT Lower Bound) ===")
    g = tile_val["gemm_16shape_validation"]
    print(f"  16 GEMM Median |Err%| = {g['median_ape_pct']}% (train={g['train_group_median_ape_pct']}%, heldout C8/Dense={g['heldout_c8_dense_median_ape_pct']}%)")
    s = tile_val["sfa_8point_validation"]
    print(f"  8 SFA Median |Err%| = {s['median_ape_pct']}%, Max |Err%| = {s['max_ape_pct']}%")
    for e in tile_val["experiments_and_counterexamples"]:
        print(f"  {e['case']:42s}: pred {e['pred_delta_us']:+6.2f} us vs meas {e['meas_delta_us']:+6.2f} us | dir_ok={e['direction_match']}")

    print("\n=== [Track 2] Wave 7 post-op93 Replay, 8-Rank Check & Greedy Schedule Observation ===")
    go = dag_val["fixed_cost_greedy_schedule_observation"]
    w8r = dag_val["wake_sensitivity_and_8rank_check"]
    print(
        f"  Rank 0 real={dag_val['real_device0_steady_ms']:.3f} ms | FIFO(w=500)={dag_val['fifo_replay_ms']:.3f} ms ({dag_val['fifo_error_pct']:+.2f}%) "
        f"| id_err_8ranks={w8r['total_identity_mismatches_8ranks']}, role_err_8ranks={w8r['total_role_mismatches_8ranks']}, max_8rank_err={w8r['max_abs_err_8ranks_ms']} ms"
    )
    print(
        f"  Greedy heuristic observation (NOT a scheduling bound): FIFO {go['fifo_steady_ms']:.3f} - Greedy {go['greedy_list_schedule_ms']:.3f} "
        f"= {go['fifo_minus_greedy_span_delta_ms']:.3f} ms"
    )
    pr = dag_val["partial_analytical_body_replacement_replay"]
    print(
        f"  Partial Analytical Body Replacement ({pr['replaced_ops']}/{pr['total_ops']} ops, {pr['replaced_steady_node_share_pct']}% steady nodes): "
        f"70p={pr['replay_steady_ms']:.3f} ms ({pr['signed_error_pct']:+.2f}%), 2040p={dag_val['partial_replacement_sfa_2040p_sensitivity']['replay_steady_ms']:.3f} ms"
    )
    print(f"\nWrote Track 1 bounds -> {OUT_THEORY_JSON}")
    print(f"Wrote full validation -> {OUT_JSON}")
    cap116 = p15_audit.get("live_116_p15_proven_windows")
    if cap116:
        print("\n=== [Track 1 P1.5] 116 Same-Window 8-Rank Factors-Only v2 Certificates ===")
        for w in cap116["windows"]:
            if w['status'] != 'paired':
                print(f"  step={w['step']:2d} seq={w['gate_sequence']} | {w['status']}")
                continue
            print(
                f"  step={w['step']:2d} seq={w['gate_sequence']} | hottest=rank {w['hottest_hbm_rank']} ({w['hottest_hbm_active_experts']}/525) "
                f"| L_inst={w['L_inst_ms']:.6f} ms | U={w['same_window_U_max_rank_ms']:.4f} ms "
                f"-> <= {w['certified_instance_speedup']:.2f}x (viol={w['bound_violation']})"
            )


if __name__ == "__main__":
    main()
