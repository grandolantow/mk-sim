"""Bundle 8-rank P1.5 W8 routing dump JSONs into `w8_routing_receipt_v1` and verify via theoretical_bounds."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SIM_DIR = Path(__file__).resolve().parents[1]
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

from mk_sim.theoretical_bounds import validate_and_bound_w8_routing_receipt


def bundle_step_dumps(
    dump_dir: Path,
    *,
    step: int,
    workload_id: str = "glm53_10t_e56_w8_8960",
    prefix_tokens: int = 8960,
    includes_lm_head: bool = True,
    provenance_prefix: str = "116_p15_routing_capture",
) -> dict[str, Any]:
    """Assemble `rank-{0..7}-step-{step}.json` into a strict `w8_routing_receipt_v1` payload."""
    per_rank_groups: dict[str, list[list[int]]] = {}
    gate_seqs: set[int] = set()
    owners: set[Any] = set()
    rank_graph_ms: dict[str, float] = {}
    req_ids: dict[str, str | None] = {}
    start_positions: dict[str, int] = {}

    for r in range(8):
        p = dump_dir / f"rank-{r}-step-{step}.json"
        if not p.is_file():
            raise FileNotFoundError(f"Missing rank dump for step {step}: {p}")
        rec = json.loads(p.read_text(encoding="utf-8"))
        if int(rec["rank"]) != r or int(rec["p15_w8_step"]) != step:
            raise ValueError(f"Header mismatch in {p}: rank={rec.get('rank')}, step={rec.get('p15_w8_step')}")
        per_rank_groups[str(r)] = rec["groups"]
        gate_seqs.add(int(rec["gate_sequence"]))
        owners.add(rec.get("owner"))
        req_ids[str(r)] = rec.get("request_id")
        start_positions[str(r)] = int(rec.get("start_pos", -1))
        if rec.get("graph_device_ms") is not None:
            rank_graph_ms[str(r)] = float(rec["graph_device_ms"])

    if len(gate_seqs) != 1:
        raise ValueError(f"Cross-epoch mismatch at step {step}: gate_sequences={sorted(gate_seqs)}")

    dp_active = [r for r in range(8) if req_ids[str(r)] is not None]
    if not dp_active:
        dp_active = list(range(8))

    same_window_obs = None
    if len(rank_graph_ms) == 8:
        same_window_obs = {
            "label": f"116_P4_same_window_step_{step}_max_rank",
            "measured_ms": max(rank_graph_ms.values()),
            "workload_id": workload_id,
            "endpoint_id": f"E3_8card_graph_device_p50_{prefix_tokens}",
            "stat_type": "single_window_max_rank",
            "provenance": f"{provenance_prefix}/step-{step} (gate_seq={next(iter(gate_seqs))})",
        }

    return {
        "schema_version": "w8_routing_receipt_v1",
        "receipt_id": f"{provenance_prefix}_step_{step}_seq_{next(iter(gate_seqs))}",
        "workload_id": workload_id,
        "dp_active_ranks": dp_active,
        "window_tokens_per_rank": 8,
        "topk": 16,
        "experts_per_rank": 7,
        "num_moe_layers": 75,
        "prefix_tokens": prefix_tokens,
        "includes_lm_head": includes_lm_head,
        "gate_sequence": next(iter(gate_seqs)),
        "owners_observed": list(owners),
        "per_rank_graph_device_ms": rank_graph_ms,
        "per_rank_start_positions": start_positions,
        "per_rank_layer_groups": per_rank_groups,
        "same_window_observation": same_window_obs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump-dir", type=Path, required=True, help="Directory holding rank-{0..7}-step-*.json")
    parser.add_argument("--step", type=int, required=True, help="Target synchronized step number (e.g. 12)")
    parser.add_argument("--prefix-tokens", type=int, default=8960)
    parser.add_argument("--workload-id", type=str, default="glm53_10t_e56_w8_8960")
    parser.add_argument("--out-receipt", type=Path, required=True, help="Output path for w8_routing_receipt_v1 JSON")
    args = parser.parse_args()

    receipt = bundle_step_dumps(
        args.dump_dir,
        step=args.step,
        workload_id=args.workload_id,
        prefix_tokens=args.prefix_tokens,
    )
    proof = validate_and_bound_w8_routing_receipt(receipt)
    args.out_receipt.parent.mkdir(parents=True, exist_ok=True)
    args.out_receipt.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[P1.5 {proof['evidence_type']}] step={args.step} seq={receipt['gate_sequence']} | "
        f"hottest_rank={proof['hottest_hbm_rank']} ({proof['hottest_hbm_active_experts']}/525 experts) | "
        f"L_pigeon={proof['L_unconditional_pigeonhole_ms']:.6f} ms -> L_inst={proof['L_inst_ms']:.6f} ms "
        f"(+{proof['tightening_over_pigeonhole_ms']:.6f} ms)"
    )
    if proof["same_window_comparison"] is not None:
        c = proof["same_window_comparison"]
        print(
            f"  historical comparison U={c['upper_value_exact']:.3f} ms vs 1R1W={c['lower_value_exact']:.6f} ms"
        )


if __name__ == "__main__":
    main()
