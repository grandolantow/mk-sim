"""Separate measured comparisons from conditional lower bounds."""
from fractions import Fraction as F


def waterfall(cert,envelope):
    rows = []
    for w,d in zip(cert["proof"]["windows"],cert["diagnostic"],strict=True):
        if w["step"]!=d["step"]:
            raise ValueError("unpaired timing")
        size = max(sum(r["W_B"]) for r in w["ranks"])
        observed = d["observed_ms"]
        lp = w["lp158_ms"]
        read_scenario = F(size,3880000000)
        rows.append(dict(step=w["step"],receipt=w["receipt_sha256"],dumps=w["dumps"],
                         observed_118_ms=observed,conditional_ms=lp,
                         proof_increment_ms=lp-w["v71_ms"],unassigned_ms=observed-lp,
                         measured_rate_scenario_ms=read_scenario,
                         rate_delta_ms=read_scenario-w["v71_ms"],
                         residual_after_rate_scenario_ms=observed-lp-(read_scenario-w["v71_ms"])))
    return dict(grade="M",rung=2,source_sha256=envelope["source_sha256"],windows=rows,
                assumptions=["Counter and dirty cache event counts unknown. No additive attribution.",
                             "Transferring 124 read rate to 118 is illustrative. Signed residuals are unclamped."])


def waterfall_v82(cert,envelope):
    from .causal_epochs import straggler_profile
    base = waterfall(cert,envelope)
    t5 = envelope["t5"]
    base["t5_diagnostics"] = dict(
        additive=False,source_sha256=t5["pins"],scope="124 probe scenarios only, paired 118 residual unchanged",
        b8_75_layers_ms=75*t5["delay"]["3"]["response"].comm_us[0]/1000,
        straggler=[dict(step=w["step"],**straggler_profile(w["routing"])) for w in cert["proof"]["windows"]],
        k17_warning="Mixed default to disable penalty at 64 MiB only. No shard scaling or proven bypass.",
        penalty_us=t5["cache"]["warm_bypass_penalty_us"])
    return base


def waterfall_v83(cert, envelope):
    base = waterfall_v82(cert, envelope)
    t7 = envelope["t7"]
    base["t7_diagnostics"] = dict(
        rung=2,
        grade="M",
        additive=False,
        source_sha256=t7["pins"],
        cache_curve=t7["cache"],
        k17_shard_B=237895680,
        k17_warm_bypass_us=t7["cache"]["k17_delta_us"],
        disable_proven=False,
        ub_runtime=t7["ub"],
        counter_extension=t7["counter"],
        hccs_frontier=t7["hccs"]["best"],
        coupling=t7["hccs"]["coupling"],
        physical_link_ceiling="unknown",
    )
    return base
