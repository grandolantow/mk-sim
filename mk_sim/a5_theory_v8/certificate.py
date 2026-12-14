"""Conditional exact proofs and a separate observed residual ledger."""
from bisect import bisect_right
from fractions import Fraction as F
from hashlib import sha256
import json

from .contracts import contracts, GRADES, UBExecutionMode, ProofContract
from dataclasses import asdict
from .causal_epochs import ROOT, TRIAL1_STEPS, graph_proof, routing
from .prefetch_lp import solve, head_tail

SOURCE = ROOT/"outputs/mk-sim-v71-20261212/track1_a5_theory_v71.json"
OUT = ROOT/"outputs/overnight-20261213/t0_cpu"
HBM = 4000000000
TX = 350000000
CARRY = 158*2**20


def rational(d):
    return F(d["numerator"],d["denominator"])


def epochs(p, graph, routes, rank):
    cuts = graph["anchors"]
    weights = [0]*(len(cuts)+1)
    floor = [F(0)]*len(weights)
    seen = {}
    for op in p["resource_index"]["operations"]:
        i = op["op_id"]
        k = bisect_right(cuts,i)
        for d in op["demands"]:
            if d["rule"]==7:
                key = d["allocation"]
                if key in seen:
                    if seen[key]!=d["quantity"]:
                        raise ValueError("alias size")
                    continue
                if i in graph["unplaced"]:
                    raise ValueError("unproven weight cut")
                seen[key] = d["quantity"]
                weights[k] += d["quantity"]
            if d["rule"]==56:
                if i in graph["unplaced"]:
                    raise ValueError("unproven expert cut")
                weights[k] += d["quantity"]*routes["active"]["by_rank"][rank][op["layer"]-3]
        if op["op"]=="glm53_b8_send":
            if i in graph["unplaced"] or i+4 in graph["unplaced"]:
                raise ValueError("unproven TX interval")
            layer = op["layer"]-3
            # The same direct MXFP4 pool as v7.1, normalized to its 9600-row workload.
            cube = rational(p["compute"]["individual_us"]["MoE"])*routes["rows"]["by_rank"][rank][layer]/9600000
            floor[k] = max(cube,F(routes["tx_B"]["by_rank"][rank][layer],TX))
    if sum(seen.values())!=p["resource_index"]["static_union_B"]:
        raise ValueError("static coverage")
    for k,key in enumerate(("gather_us","cube_wave_us","exchange_us"),-3):
        floor[k] = rational(p["k17"]["350"][key])/1000
    return weights,floor


def build(*,observations=True):
    raw = SOURCE.read_bytes()
    data = json.loads(raw)
    p = data["p9b"]
    if data["evidence_grades"]!=GRADES:
        raise ValueError("grade drift")
    graph = graph_proof(p)
    windows = p["p9b_instance"]["trial1_unprofiled"]["windows"]
    if tuple(w["step"] for w in windows)!=TRIAL1_STEPS:
        raise ValueError("wrong cohort")
    proofs,diagnostics = [],[]
    for w in windows:
        routes = routing(w)
        old = rational(w["cold_weights"]["lower_ms"])
        ranks = []
        for r in range(8):
            weights,t = epochs(p,graph,routes,r)
            oracle = solve(weights,t,HBM,CARRY)
            disabled = solve(weights,t,HBM,0)
            # End of all-gather, immediately before K17 gemm. No other cut changes.
            capacities = [CARRY]*len(t)
            capacities[-3] = 0
            scoped = solve(weights,t,HBM,capacities)
            # All cold reads precede exchange. Earlier reads can start at zero.
            ht = head_tail({"HBM":[(0,F(sum(weights),HBM),t[-1])],
                            "TX":[(sum(t[:-3]),t[-3],t[-2]+t[-1])]})
            ranks.append(dict(rank=r,W_B=weights,T_ms=t,oracle=oracle,disable_if_proven=disabled,k17=scoped,
                              L_head_tail=ht))
        if max(sum(r["W_B"]) for r in ranks)!=w["cold_weights"]["total_bytes"]:
            raise ValueError("cold ledger mismatch")
        lp = max(r["oracle"]["lower_ms"] for r in ranks)
        no = max(r["disable_if_proven"]["lower_ms"] for r in ranks)
        scoped = max(r["k17"]["lower_ms"] for r in ranks)
        if not lp<=scoped<=no or scoped-lp>rational(p["k17"]["350"]["gather_us"])/1000:
            raise ValueError("K17 scope")
        ht = max(r["L_head_tail"] for r in ranks)
        lower = max(old,lp,ht)
        if not old<=lp<=no or lower>no:
            raise ValueError("monotonicity")
        full = rational(w["full_cold_read"]["lower_ms"])
        proofs.append(dict(v71_full_cold_ms=full,v8_full_cold_ms=max(full,lower),step=w["step"],v71_ms=old,lp_ms=lp,disable_ms=no,head_tail_ms=ht,
                           lp158_ms=lp,k17_scoped_zero_ms=scoped,all_zero_hypothetical_ms=no,
                           k17_increment_us=(scoped-lp)*1000,v8_ms=lower,ranks=ranks,receipt_sha256=w["receipt_sha256"],
                           dumps=w["dump_sha256_by_rank"],routing=routes))
        if not observations:
            continue
        obs = rational(w["observed_max_rank_ms"])
        diagnostics.append(dict(step=w["step"],grade="M",observed_ms=obs,
                                unattributed_ms=obs-lower,violation=obs<lower))
    return dict(source_sha256=sha256(raw).hexdigest(),grades=GRADES,contracts=contracts(p),
                W13_K1_headroom_B={mode.name:mode.headroom() for mode in UBExecutionMode},
                proof=dict(graph=graph,grade=["S","A","W","D"],windows=proofs,
                           scope="A_plan conditional cold weights, fixed routing. Eight identical native DAGs. "
                           "Assume compiled cut order, local TX completion, direct Cube, K17 wave clock and no pre-window residency. "
                           "158 MiB bounds all carried information. Zero only if effective CACHE_MODE_DISABLE and no other carry proven.",
                           HBM_B_ms=HBM,TX_B_ms=TX,carry_B=CARRY,disable_proven=False,
                           primal=["tau_ms","b_B","S_B"],dual=["flow","bus","floor","cap"]),
                diagnostic=diagnostics)


def write():
    cert = build()
    proof = cert["proof"]
    g = proof["graph"]
    lines = ["# P9-B v8 prototype", "", "## Proof-Tightening Ledger", "",proof["scope"],"",
             "All values in ms. Max over rank-local certificates. The zero-carry column is hypothetical.",
             "The comparator is the same-window v7.1 cold weight bound. Full cold state is inherited separately in JSON without assigning extra reads to epochs.","",
             f"Native rank 0 has {g['nodes']} nodes, {g['local_chains']} local and {g['cross_layer_chains']} cross-layer chains, "
             f"{len(g['mhc_hin'])} HIN cuts and a longest complete chain of {g['longest_ops']} operations.","",
             "|Step|v7.1|LP 158 MiB|Head-tail|v8|Zero carry|","|---|---|---|---|---|---|"]
    for w in proof["windows"]:
        lines.append("|"+"|".join(str(w[k]) for k in ("step","v71_ms","lp_ms","head_tail_ms","v8_ms","disable_ms"))+"|")
    lines += ["","## Diagnostic Residual Attribution Ledger","","Measured residuals are unassigned. Layer maxima are descriptive only.",
              "","|Step|Observed ms|Residual ms|Global TX B|Sum of layer max TX B|","|---|---|---|---|---|"]
    for w,d in zip(proof["windows"],cert["diagnostic"]):
        tx = w["routing"]["tx_B"]
        lines.append(f"|{w['step']}|{float(d['observed_ms']):.9f}|{float(d['unattributed_ms']):.9f}|{tx['global_max']}|{tx['layer_max_sum']}|")
    OUT.mkdir(exist_ok=True,parents=True)
    stem = OUT/"track1_a5_theory_v8_proto"
    stem.with_suffix(".json").write_text(json.dumps(cert,default=str,sort_keys=True,separators=(",",":"))+"\n",encoding="utf8")
    stem.with_suffix(".md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print("\n".join(lines))


def formal_v81(cert):
    """Canonical mathematical input projection. Receipt provenance containing
    timings stays in the measured ledger, outside both proof digests.
    """
    source = cert["proof"]
    graph = source["graph"]
    windows = []
    for w in source["windows"]:
        row = {k:w[k] for k in ("step","v71_ms","lp158_ms","k17_scoped_zero_ms",
                                 "all_zero_hypothetical_ms","k17_increment_us","head_tail_ms",
                                 "v71_full_cold_ms","v8_full_cold_ms","routing","ranks")}
        row["ranks"] = [dict(rank=r["rank"],W_B=r["W_B"],T_ms=r["T_ms"],
                             lp158=r["oracle"],k17_scoped_zero=r["k17"],
                             all_zero_hypothetical=r["disable_if_proven"]) for r in row["ranks"]]
        windows.append(row)
    def digest(x):
        return sha256(json.dumps(x,sort_keys=True,default=str,separators=(",",":")).encode()).hexdigest()
    inputs = [dict(step=w["step"],routing=w["routing"],v71_ms=w["v71_ms"],
                   demands=[(r["W_B"],r["T_ms"]) for r in w["ranks"]]) for w in windows]
    r0 = dict(graph=graph,contracts=cert["contracts"],evidence=asdict(ProofContract(
        0,"S","P9-B prepared-static-sync",graph["sha256"],("fixed queues",),("all-rank structural equality",))))
    r1 = dict(evidence=asdict(ProofContract(1,"A","P9-B conditional cold weights",digest(inputs),
               (source["scope"],),("compiled order","effective carry bound","fixed routing"))),
              windows=windows,HBM_B_ms=HBM,TX_B_ms=TX,carry_B=CARRY,zero_cut_index=-3,
              zero_cut="all-gather to K17 GEMM only",primal=source["primal"],dual=source["dual"],
              admitted="lp158_ms",all_zero_hypothetical=True)
    return dict(version="8.1",rung0=r0,rung1=r1,hashes=dict(rung0=digest(r0),rung1=digest(r1)))


def write_v81(calibrate):
    from .measured_envelope import load_envelope
    from .residual_waterfall import waterfall
    out = OUT.parent/"t0_v81"
    out.mkdir(parents=True,exist_ok=True)
    cert = build()
    proof = formal_v81(cert)
    envelope = load_envelope(calibrate)
    residual = waterfall(cert,envelope)
    for name,value in (("proof",proof),("measured_envelope",envelope),("residual_waterfall",residual)):
        (out/(name+".json")).write_text(json.dumps(value,sort_keys=True,default=str,indent=2)+"\n",encoding="utf8")
    lines = ["# P9-B v8.1","","## Conditional cold-weight proof","",
             "All times in ms unless marked. Only the 158 MiB oracle enters the conditional bound.",
             "The other two columns are hypothetical. The full cold-read comparator is unchanged.","",
             "|Step|v7.1|158 MiB|K17 zero|All zero|K17 gain µs|","|---|---|---|---|---|---|"]
    for w in proof["rung1"]["windows"]:
        lines.append("|"+"|".join(str(w[k]) for k in ("step","v71_ms","lp158_ms","k17_scoped_zero_ms",
                                                      "all_zero_hypothetical_ms","k17_increment_us"))+"|")
    score = envelope["counter"]["score"]
    bus = envelope["bus"]
    lines += ["","## Measured diagnostics","",
              "T1 reports 248 KiB. The 216 KiB DCache scenario is unconfirmed.",
              "Static RHS order was seen in audited objects. Identity and effective bypass remain open.",
              f"T2-A in-sample optimum hits {score['hits']}/16, mean regret {score['mean_regret_us']:.8f} µs.",
              f"T2-B steady mixed MAPE {bus['score']['mape_pct']:.4f}% over 40 points. "
              f"Full dirty eviction adds {bus['transition']['stall_us']:.4f} µs in this model.",
              "Residuals use paired 118 observations. No 124 microbenchmark is deducted as proven savings."]
    (out/"v81_summary.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print("\n".join(lines))


OUT82 = OUT.parent/"t0_v82"
EXPECTED_HASHES = dict(rung0="30d15001b86406d00fc6e4d8ad514c8a3fef6fb70791bcad849734849b13b9ae",
                       rung1="f40551aa069cbe53a20e2ebbcb26b2d22fc202fd9f87dcc6899db7faebfabead")


def formal_v82(cert):
    proof = formal_v81(cert)
    if proof["hashes"]!=EXPECTED_HASHES:
        raise ValueError("v8.1 proof drift")
    return dict(proof,version="8.2.1")


def write_artifacts(values, out=OUT82):
    from dataclasses import is_dataclass
    def encode(x):
        if is_dataclass(x):
            return asdict(x)
        if isinstance(x,F):
            return str(x)
        raise TypeError(type(x))
    out.mkdir(parents=True,exist_ok=True)
    for name,value in values.items():
        data = json.dumps(value,sort_keys=True,default=encode,indent=2,allow_nan=False)
        (out/(name+".json")).write_bytes((data+"\n").encode())
    lines = [f"{sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in sorted(out.iterdir())
             if p.is_file() and p.suffix in (".json",".txt") and p.name!="SHA256SUMS.txt"]
    (out/"SHA256SUMS.txt").write_bytes("".join(lines).encode())


def write_v82(calibrate):
    from .measured_envelope import load_envelope_v82
    from .residual_waterfall import waterfall_v82
    cert = build()
    proof = formal_v82(cert)
    envelope = load_envelope_v82(calibrate)
    write_artifacts(dict(proof=proof,measured_envelope=envelope,residual_waterfall=waterfall_v82(cert,envelope)))
    print(proof["hashes"])


OUT83 = OUT.parent/"t0_v83"


def formal_v83(cert):
    return dict(formal_v82(cert), version="8.3")


def write_v83(calibrate):
    from .measured_envelope import load_envelope_v83
    from .residual_waterfall import waterfall_v83
    cert = build()
    proof = formal_v83(cert)
    envelope = load_envelope_v83(calibrate)
    write_artifacts(dict(proof=proof, measured_envelope=envelope,
                         residual_waterfall=waterfall_v83(cert, envelope)), OUT83)
    print(proof["hashes"])
