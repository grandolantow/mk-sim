"""Pass 2 residual model. Costs are scenarios, never new measurements."""
import json
from statistics import mean
from dataclasses import replace
from . import OUT
from .silicon import A, PLAN, read
from .model import Model
from .capture import bind
from mk_sim.track4.problem import load


def ablate():
    ref = load()
    _,q,mapping,indices = bind(A/"w8-physical",ref)
    model = Model(ref,q,mapping,indices)
    old = read(OUT/"k2-c64/MANIFEST.json")
    model.extra = old["calibration"]["extra_us"]
    _,a,b = PLAN.read_text().splitlines()
    offsets,tiles = list(map(int,a.split())),list(map(int,b.split()))
    lanes = [tiles[i:j] for i,j in zip(offsets,offsets[1:])]
    q.validate(lanes)
    schedules = [model.compile(x) for x in (q.stock,lanes)]
    rows = {}
    def run(name, **kw):
        times = [mean(model.coupled(s,**kw))/1000 for s in schedules]
        rows[name] = dict(stock=times[0],full=times[1],gain=times[0]-times[1])
    run("original")
    assert abs(rows["original"]["full"]-old["plans"]["full"]["pk_ms"])<1e-6
    run("no_remote_increment",net=0)
    run("no_local_striping_gain",combine_fraction=0)
    run("consistent_C32_reference",net=.7,split=.4/.7)
    run("counter_cap8",cap=8)
    initial = model.base.copy()
    for label,choose in [
        ("shared_up",lambda i:q.ops[i].get("shared_gate_up")),
        ("shared_down",lambda i:q.ops[i].get("shared_down")),
        ("shared_swiglu",lambda i:"swiglu" in model.names[i] and len(q.by_op[i])==16),
        ("K17",lambda i:model.names[i].startswith("k17_")),
    ]:
        for factor in (0,.5):
            model.base = [v*factor if choose(i) else v for i,v in enumerate(initial)]
            run(f"{label}_{factor}")
    model.base = initial
    for label,match in [("combine",lambda n:n=="glm53_b8_combine_fast"),
                        ("finalize",lambda n:n=="glm53_10t_moe_finalize_w8"),
                        ("w13",lambda n:"w13_cube" in n)]:
        wake = [tuple((v,min(w,8) if v<len(model.ids) and model.ids[v]<len(model.names)
                       and match(model.names[model.ids[v]]) else w) for v,w in r)
                for r in schedules[1].wake_releases]
        t = mean(model.coupled(replace(schedules[1],wake_releases=wake)))/1000
        rows["cap_"+label] = dict(full=t,incremental=rows["original"]["full"]-t)
    return rows


def scenarios(data,router_us=13.0,owner_us=None,stock_router_us=19.1262,pass1_ms=None):
    base = data["baseline"]["profile_us"]["summary"]["main"]["avg"]/1000
    applied = data["pass2"]["profile_us"]["summary"]["main"]["avg"]/1000
    clean = data["pass2"]["reps"][1]["itl_enter_steady_2_plus_ms"]["mean"]
    smp = {key:mean(x["smp_ms"]["mean"] for x in data[key]["reps"][-n:])
           for key,n in [("baseline",1),("pass1",2),("pass2",2)]}
    proxy0 = base+smp["pass1"]-smp["baseline"]
    proxy2 = applied+smp["pass1"]-smp["pass2"]
    proxy = proxy0 if pass1_ms is None else pass1_ms
    owner = proxy-applied
    # Constrain the unseen full C32 queue between measured C64 and prior C32.
    prior = read(OUT/"MANIFEST.json")["plans"]["full"]["gain_us"]/1000
    q32 = mean([owner,prior]) if owner_us is None else owner_us/1000
    r = 75*(stock_router_us-router_us)/1000
    penalty = proxy-base+r
    full32 = base-r-q32
    # Extrapolate variable payload a/w plus per-worker flag pressure b*w.
    # C64 minus C32 = -a/4+2*b. The data do not determine a.
    def c16(payload):
        return full32+payload/2-(penalty+payload/4)/2
    return dict(smp=smp,baseline=base,proxy=proxy,proxy2=proxy2,pass2=applied,
                stock32=base-r,stock16=c16(.8)+q32,itl16=clean+c16(.8)-applied,
                stock_router_us=stock_router_us,
                q64=owner,q32=q32,r=r,penalty64=penalty,full32=full32,
                gain32=applied-full32,itl32=clean+full32-applied,
                full16=[c16(x) for x in (0,.8,1.6)],router_pair_us=router_us)


if __name__=="__main__":
    evidence = read(OUT/"pass2_evidence.json")
    fit = scenarios(evidence)
    # Alternative endpoints expose the proxy error and owner transfer dependence.
    result = dict(ablations=ablate(),fit=fit,
                  alternative_pass1=scenarios(evidence,pass1_ms=fit["proxy2"]),
                  joint_sensitivity=[scenarios(evidence,t,q) for t in (11,17) for q in (900,1450)],
                  sensitivity=[scenarios(evidence,t) for t in (9,11,15,17,19.1262,22)])
    (OUT/"pass2_fit.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(result["ablations"],result["fit"])


