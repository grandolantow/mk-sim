"""T12 receipts are diagnostics only. No proof solver imports this module."""
from dataclasses import asdict
from fractions import Fraction as F
from itertools import product
from statistics import median, mean
from hashlib import sha256
import json
from pathlib import Path
from .contracts import UBExecutionMode, K17Proof, K17SiteWitness, ShmemPoint, DelayResponse

ROOT = Path(__file__).resolve().parents[4]/"outputs/overnight-20261213/t12"
PINS = {
    "t1_ub_manifest.json":"655a7c3db6bbcb2471832f25ed3013adb7aa3b952fcff87415ad5eca677a95cd",
    "t2a_countercap.json":"2beaf8e3e9705b528aadf9f658771d81f475d84ce60353af2a5f1c45e96f2688",
    "t2b_hbm_l2_duplex.json":"c324a2f2ddf748d44044daaa5b25a4bab09d473dfb99189ef155ebabd9ee170b",
    "t2c_k17_bypass.json":"8ebf71b8c51c23e769be9bf1f7f0dd17e7c51c94cf780302aefcbb8324d8d745",
}


def receipts(root=ROOT):
    sums = {name:h for h,name in (line.split() for line in (root/"SHA256SUMS.txt").read_text().splitlines() if line)}
    for name,h in PINS.items():
        raw = (root/name).read_bytes()
        if sums.get(name)!=h or sha256(raw).hexdigest()!=h:
            raise ValueError("receipt mismatch "+name)
        yield json.loads(raw)


def load_envelope(calibrate):
    t1,a,b,c = receipts()
    if t1["reported_ub_bytes"]!=248*1024:
        raise ValueError("UB platform drift")
    modes = {m.name:dict(bytes=m.value*1024,grade=m.grade,headroom_B=m.headroom()) for m in UBExecutionMode}
    lookup = [{"P":x["P"],"W":x["W"],"cap":x["cap"],"median_us":x["stage_us"]["median"]}
              for x in a["matrix"]]
    controls = [{k:x[k] for k in ("estimate","step","ns_per_unit","paired_delta_us")} for x in a["control"]["rows"]]
    publication = [{k:x[k] for k in ("groups","extra_groups","paired_delta_us","T_notify_ns")}
                   for x in a["publication_only"]["rows"]]
    audit = c["audit"]
    flags = K17Proof(binary_order_verified=bool(audit) and all(x["wait_precedes_rhs"] is True for x in audit))
    peak, = [x for x in b["steady_duplex"] if (x["AIC"],x["AIV"],x["ratio"])==(32,64,"50:50")]
    def endpoint(table):
        return next(x["us"]["median"] for x in table if (x["AIC"],x["AIV"],x["ratio"])==(32,64,"100:0"))
    metrics = calibrate(a,b)
    return dict(grade="M",rung=2,scope="124 T12, in-sample calibration",source_sha256=PINS,
                ub=dict(modes=modes,confirmed_216=t1["boundary_216_KiB_confirmed"],platform=t1["platform_bytes_and_core_counts"]),
                counter=dict(lookup=lookup,controlled=controls,publication=publication,**metrics["counter"]),
                bus=dict(chi_RW=peak["chi_RW"]["median"],measured_transition_us=endpoint(b["duplex"])-endpoint(b["steady_duplex"]),
                         cluster="1 AIC and 2 AIV share a 165 GB/s read port",**metrics["bus"]),
                k17=dict(**{k:getattr(flags,k) for k in ('binary_order_verified','binary_identity_bound',
                               'effective_bypass_proven','no_other_carry_proven')},disable_proven=flags.disable_proven,
                         audited_objects=[x["sha256"] for x in audit],
                         ratios=[dict(aic=x["AIC"],mode=x["cache_mode"],warm_over_cold=x["warm_over_cold_BW"]["median"])
                                 for x in c["rows"]]))


T5_ROOT = ROOT.parent/"t5_8card"
T5_PINS = {
    "t5_summary.json":"fc4b90b5cc46ec6b16b09094aee0b340937b56ec758b9dae3157fd882f584865",
    "t5a_k17_binary_bypass.json":"ae2161d6c0c58fd5af6a9e85c20ffdb940d2752435be9677940d31c28a16d1d2",
    "t5b_shmem_rtt.json":"c6785fc251977a422d095d647b7258cabe89593c5e715c60d68d4e3f03d59503",
    "t5c_b8_delay_injection.json":"cb5654856127da1eb636ba717f0c0aeaad993f703466d9dac353be5c0a29bdde",
    "t5_evidence.tar.gz":"ea08adfaeeb920e30927c818251eae864d332ca0cdd900f709bf34426fb78e94",
}


def t5_receipts(root=T5_ROOT):
    lines = (root/"SHA256SUMS.txt").read_text().splitlines()
    if sorted(lines)!=sorted(f"{h}  {k}" for k,h in T5_PINS.items()):
        raise ValueError("T5 manifest mismatch")
    data = []
    for name,h in T5_PINS.items():
        raw = (root/name).read_bytes()
        if sha256(raw).hexdigest()!=h:
            raise ValueError("T5 receipt mismatch "+name)
        if name.endswith(".json"):
            data.append(json.loads(raw,parse_float=F))
    return tuple(data)


def _samples(row, center, mad, count):
    samples = tuple(map(F,row["samples_us"]))
    if (len(samples)!=count or min(samples)<=0 or median(samples)!=center or
            median(abs(x-center) for x in samples)!=mad):
        raise ValueError("sample statistics mismatch")
    return samples


def cache_transition_table(a):
    data = a["probe"]["results"]
    table = []
    for prev,cur in product(("cold","default","disable"),("default","disable")):
        row = data[prev+"_"+cur]
        samples = _samples(row,row["us"],row["MAD_us"],20)
        table.append(dict(previous_policy=prev,current_policy=cur,
                          residency={"cold":"cold","default":"default-warmed","disable":"unconfirmed"}[prev],
                          median_us=row["us"],mad_us=row["MAD_us"],samples_us=samples))
    t = {k:v["us"] for k,v in data.items()}
    return dict(table=table,bytes=64<<20,aic=32,linear_scaling_validated=False,
                warm_bypass_penalty_us=t["default_disable"]-t["cold_disable"],
                default_benefit_us=t["cold_default"]-t["default_default"],
                disable_first_benefit_us=t["cold_default"]-t["disable_default"],
                A_binary="OPEN",disable_proven=False)


def _points(rows,implementation):
    expected = set(product((0,1),(1,3,7),(1,4,8,16),(0,4096,26688,98304,184320,309760,4194304)))
    points = []
    for r in rows:
        key = r["mode"],r["peers"],r["AIV"],r["B"]
        if key not in expected or len(r["phase_us"])!=6:
            raise ValueError("SHMEM geometry")
        expected.remove(key)
        samples = _samples(r,r["RTT_us"],r["mad_us"],8)
        points.append(ShmemPoint(implementation,*key,r["RTT_us"],r["mad_us"],tuple(r["phase_us"]),samples))
    if expected:
        raise ValueError("incomplete sweep")
    return tuple(points)


def shmem_envelope(b):
    primary = _points(b["sweep"],"MTE_NBI")
    direct = _points(b["comparison_direct"],"direct")
    rows = b["paired_raw_ns"]
    if [r["mode"] for r in rows]!=[1,2,2,1]*6 or any(max(r["per_rank"])!=r["rtt"] for r in rows):
        raise ValueError("ABBA geometry")
    def rtt(block,mode):
        return median(F(x["rtt"],1000) for x in block if x["mode"]==mode)
    def ratio(block):
        return rtt(block,2)/rtt(block,1)
    ratios = [ratio(rows[i:i+4]) for i in range(0,24,4)]
    overlap = min(min(r["overlap"]) for r in rows if r["mode"]==2)
    return dict(primary=primary,direct=direct,comparison_contention=b["comparison_contention"],
                floors_us=[min(p.rtt_us for p in primary if p.mode==m and not p.bytes_per_peer) for m in (0,1)],
                peak_GBs=[max(F(p.bytes_per_peer*p.peers,1000)/p.rtt_us for p in primary if p.mode==m) for m in (0,1)],
                base_us=rtt(rows,1),concurrent_us=rtt(rows,2),hbm_ratio=ratio(rows),
                block_ratios=ratios,min_overlap=overlap,logical_read_GBs=b["contention"]["read_traffic_GBs_per_rank"],
                ceiling="inconclusive",phase_medians_additive=False)


def slope(x,y):
    return sum((a-mean(x))*b for a,b in zip(x,y,strict=True))/sum((a-mean(x))**2 for a in x)


def delay_envelope(c):
    delays = (0,5,10,20,40)
    fields = ("comm","joined","from0","non0","branch","arrival")
    result = {}
    if len(c["raw_ns"])!=192:
        raise ValueError("T5-C cohort")
    for mode in (3,4):
        groups = [[r for r in c["raw_ns"] if (r["mode"],r["delta"])==(mode,d)] for d in delays]
        counts = tuple(map(len,groups))
        if counts!=(48,12,12,12,12):
            raise ValueError("T5-C trials")
        def reduce_field(k):
            if any(len(r[k])!=(7 if k in ("from0","non0") else 8) for g in groups for r in g):
                raise ValueError("T5-C ranks")
            return tuple(median(F(max(r[k]),1000) for r in g) for g in groups)
        values = {k:reduce_field(k) for k in fields}
        response = DelayResponse(mode,delays,*values.values(),counts)
        slopes = {k:slope(delays,v) for k,v in values.items()}
        result[str(mode)] = dict(response=response,slopes=slopes,hidden_fraction=1-slopes["joined"],
                                 slack_us=response.joined_us[0]-response.comm_us[0])
    return result


K17_DEPLOY_PIN = "19a55e7c2e21b5f34b25e5fd5c5d795d4f361a8b84aef691d55219bc2d157ced"
K17_DEPLOY = ROOT.parent/"t0_v82/k17_deployment_static_audit.json"


def deployment_proof(path=K17_DEPLOY):
    """Static deployment evidence only. Do not infer loaded targets from CALLR."""
    raw = path.read_bytes()
    if sha256(raw).hexdigest()!=K17_DEPLOY_PIN:
        raise ValueError("K17 deployment audit mismatch")
    audit = json.loads(raw)
    objects = audit["objects"]
    rhs = audit["rhs"]
    digest = objects["k17_bf16_nz"]["sha256"]
    # Register definitions in the pinned deployed object (not the T5 rebuild).
    defs = {0x95c:(0x944,0x94c,0x958),
            0xbb4:(0x60,0x64,0x68,0x6c,0x74,0x78,0xa4,0xa8,0xac,0xb0,0xb4,
                   0x1cc,0x1d0,0x1d4,0x1ec,0xa04,0xa08,0xa0c,0xa3c,0xa40,0xa44,
                   0xa48,0xa4c,0xa54,0xa58,0xa70,0xa74,0xb60,0xb64,0xb68,0xb6c,
                   0xb70,0xb74,0xb84,0xb88,0xb8c,0xb90,0xb94,0xb98,0xb9c,0xba0,0xba4)}
    coverage = tuple(sorted((int(r["name"].split("rank")[1].split("-")[0]),
                             r["coverage"]["direct"],r["coverage"]["same_lane_after_wait"])
                            for r in audit["archived_P9B"]["capture"]))
    wait = audit["wait"]["dominates_both_rhs"] and coverage==tuple((i,32,23) for i in range(8))
    sites = tuple(K17SiteWitness(digest,rhs["symbol"],int(s["pc"],16),s["config"],
                                 defs[int(s["pc"],16)],s["policy_bits"],wait,s["unconditional_encoding"],
                                 int(s["cfg"],16) if "cfg" in s else None,
                                 s.get("condition",""),s.get("carry_case_policy_bits"))
                  for s in rhs["sites"])
    fences = audit["shmem"]["normal_remote_fences"]
    ops = ("MOV_UB_TO_OUT","SET_FLAG.MTE3.MTE2","WAIT_FLAG.MTE3.MTE2","BAR.ALL","DCCI","BAR.ALL")
    tx = all(all(ins.startswith(op) for ins,op in zip(fences[key].values(),ops,strict=True))
             for key in ("gather","exchange"))
    caller = audit["caller"]
    paths = caller["static_return_paths"]
    barrier = (caller["barrier_dominates_all_static_notify_sites"] and len(paths)==6
               and all(p["dominated"] for p in paths))
    lib, = set(caller["libraries"].values())
    return K17Proof(binary_order_verified=wait and tx and barrier,object_sha256=digest,
                    rhs_pcs=tuple(defs),sites=sites,complete_rhs_coverage=tuple(s.pc for s in sites)==tuple(defs),
                    tx_completion_fenced=tx,caller_notification_fenced=barrier,
                    wait_join_pc=0x864,rank_coverage=coverage,
                    tx_object_sha256=tuple(objects[k]["sha256"] for k in ("k17_all_gather","k17_all_to_all")),
                    tx_fence_pcs=tuple((k,tuple(int(pc,16) for pc in v)) for k,v in fences.items()),
                    caller_sha256=lib,static_elf_offset=int(caller["static_image"].split()[0],16),
                    caller_paths=tuple((p["domain"],tuple(p["callr"]),p["bar_all"],p["notify_red_add"])
                                       for p in paths))


def load_envelope_v82(calibrate):
    summary,a,b,c = t5_receipts()
    proof = deployment_proof()
    deployment = dict(grade="S",sha256=K17_DEPLOY_PIN,**asdict(proof),disable_proven=proof.disable_proven,
                      scope="Normal peer TX and static caller only. Alternate paths and ACK visibility open.",
                      open_obligations=["bit 60 address carry","runtime dispatch identity",
                                        "physical effective bypass","absence of other useful carry"])
    return dict(load_envelope(calibrate),k17_deployment=deployment,t5=dict(grade="M",rung=2,status=summary["status"],
                pins=T5_PINS,cache=cache_transition_table(a),shmem=shmem_envelope(b),delay=delay_envelope(c)))


T7_ROOT = ROOT.parent / "t7_118_physics"

T7_PINS = {
    "grid.json": "8464286cd2ec89223479027c169057976f451f0b787b4c21c345d5d4de0f1b35",
    "long.json": "795952c35d9a684cfa57c61fa6de2e0f49a342274276a8cf335b2ba146e2e41d",
    "mix.json": "2ee76eec0371279c3308e47097b58c7c88ff528576a7566af6366f49907e1fcb",
    "t7_env_check.json": "dace26a5bb61a6c23eaad513c54b3e55b148f128139986c0dd16e50207308917",
    "t7_summary.json": "f058f1247f4d845eb298738dcd735966c9ea8e2162da587554bf4684e8d594f0",
    "t7a_bypass_curve.json": "b04d1d6d2127bd1cbf9e7d19c639b1a1c4b60a5f2b16e8d54c59b743b53db15e",
    "t7b_countercap_ext.json": "926eb0be7bb72a978cac6e35dfdc294d7172df465ceadc66c708fff42bdf0889",
    "t7c_ub_runtime.json": "18519183a8216ee445077d5c1f098fdb063e2d8d6bc2059fd5555c586d2e45d2",
    "t7d_hccs_saturation.json": "68ab5f400cc324e58508dcb123a662f4ce9d51760cbc9d8fad8fed4226841edf",
}


def t7_receipts(root=T7_ROOT):
    lines = (root/"SHA256SUMS.txt").read_text().splitlines()
    if sorted(lines) != sorted(f"{h}  {k}" for k,h in T7_PINS.items()):
        raise ValueError("T7 manifest mismatch")
    data = {}
    for name,h in T7_PINS.items():
        raw = (root/name).read_bytes()
        if sha256(raw).hexdigest() != h:
            raise ValueError("T7 receipt mismatch "+name)
        data[name] = json.loads(raw, parse_float=F)
    d = data["t7d_hccs_saturation.json"]
    for key,file in zip(("grid","short","sustained"),("grid","mix","long")):
        if d[key] != data[file+".json"]:
            raise ValueError("inconsistent T7 "+key)
    return data


def cache_curve(a):
    from .contracts import CacheTransitionPoint
    arms = {"default_default","default_disable","cold_default","cold_disable",
            "disable_default","dirty_default","dirty_disable"}
    sizes = [n<<20 for n in (4,16,32,64,96,128)] + [237895680]
    if [r["bytes"] for r in a["rows"]] != sizes:
        raise ValueError("T7 cache sizes")
    points, deltas = [], []
    for row in a["rows"]:
        if set(row["samples_us"]) != arms or set(row["median_us"]) != arms:
            raise ValueError("T7 arms")
        m = {}
        for arm in sorted(arms):
            samples = tuple(map(F,row["samples_us"][arm]))
            value = m[arm] = median(samples)
            if len(samples)!=12 or min(samples)<=0 or abs(value-row["median_us"][arm])>F("1e-10"):
                raise ValueError("T7 median")
            points.append(CacheTransitionPoint(row["bytes"],*arm.split("_"),value,samples))
        warm = m["default_disable"]-m["cold_disable"]
        published = round(row["warm_minus_cold_bypass_us"],3)
        if abs(warm-published)>F(".0005"):
            raise ValueError("T7 published bypass")
        deltas.append(dict(bytes=row["bytes"],warm_us=warm,published_us=published,
                           dirty_us=m["dirty_default"]-m["dirty_disable"]))
    return dict(points=points,deltas=deltas,k17_delta_us=warm,k17_published_us=published,
                linear_scaling_validated=False,disable_proven=False,grade="M")


def cache_lookup(curve,B,previous,current):
    return next((p.median_us for p in curve["points"]
                 if (p.bytes,p.previous,p.current)==(B,previous,current)),None)


def counter_extension(b):
    rows = []
    for r in sorted(b["rows"],key=lambda r:(r["P"],r["W"])):
        times = r["median_us_per_stage"]
        if set(times)!={"0","2","4","8","12","16"}:
            raise ValueError("T7 caps")
        blocks = {}
        for cap in sorted(set(times)-{"0"},key=int):
            values = r["ABBA_us_per_stage"][cap]
            if len(values)!=24 or min(values)<=0:
                raise ValueError("T7 quartet")
            blocks[cap] = [(b+c-a-d)/2 for a,b,c,d in zip(*[iter(values)]*4)]
            if abs(median(blocks[cap])-r["paired_delta_vs_0"][cap])>F("1e-10"):
                raise ValueError("T7 paired contrast")
        rows.append(dict(P=r["P"],W=r["W"],times=times,blocks=blocks,
                         best=int(min(times,key=times.get)),paired_delta_vs_0=r["paired_delta_vs_0"]))
    if [(r["P"],r["W"]) for r in rows]!=[(8,16),(16,16),(16,64),(32,16),(32,40),(32,64)]:
        raise ValueError("T7 counter geometry")
    return dict(rows=rows,scope=b["method"])


def ub_runtime(c):
    from .contracts import UBRuntimeEvidence
    sizes = (192,208,216,224,232,240,244,248,252,256)
    variants = ("fixed","dynamic")
    expected = set(product(sizes,variants))
    for row in c["rows"]:
        key = row["KiB"],row["variant"]
        if (key not in expected or row["passed"] is not True or row["rc"] or
                row["check"]!=["CHECK",str(key[0]*1024),"0"]):
            raise ValueError("direct UB check")
        expected.remove(key)
    if expected or c["AIV"]!=1 or c["device"]!=2:
        raise ValueError("UB cohort")
    return dict(**asdict(UBRuntimeEvidence(262144,None,sizes,variants,20,0)),
                confirmed_216=False,scope=c["method"],mode="DIRECT_LOCALTENSOR_RUNTIME")


def _rtts(row):
    samples = tuple(s["us"] for s in row["samples"])
    if (len(samples)!=12 or min(samples)<=0 or abs(median(samples)-row["us"])>F("1e-9")
            or any(max(s["rank_us"])!=s["us"] for s in row["samples"])):
        raise ValueError("T7 RTT")
    return samples


def hccs_frontier(d):
    expected = set(product((0,1),range(7,57,7),(1<<20,4<<20,8<<20,16<<20)))
    points = []
    for r in d["grid"]["rows"]:
        key = r["mode"],r["A"],r["B"]
        if key not in expected or r["load"]:
            raise ValueError("T7 quiet geometry")
        expected.remove(key)
        samples = _rtts(r)
        rtt = median(samples)
        points.append(dict(mode=key[0],A=key[1],B=key[2],rtt_us=rtt,samples_us=samples,
                           quiet_us=median(s["quiet_us"] for s in r["samples"]),
                           GBs=F(7*r["B"],1000)/rtt))
    checks = sum(sum(d[k]["checks"]) for k in ("grid","short","sustained"))
    if expected or checks!=2394:
        raise ValueError("T7 incomplete frontier")
    best = [max((p for p in points if p["mode"]==m),key=lambda p:p["GBs"]) for m in (0,1)]
    return dict(points=points,best=best,checks=checks,ceiling="unknown")


def coupling_envelope(d):
    from .contracts import CouplingPoint
    result = []
    for regime,passes in (("short",1),("sustained",4)):
        rows = d[regime]["rows"]
        if (len(rows)!=6 or {(r["mode"],r["load"]) for r in rows}!=set(product((0,1),range(3)))
                or any((r["A"],r["B"])!=(21,16<<20) for r in rows)):
            raise ValueError("T7 coupling geometry")
        by_key = {(r["mode"],r["load"]):r for r in rows}
        for m,load in product((0,1),(1,2)):
            r = by_key[m,load]
            q,l = _rtts(by_key[m,0]),_rtts(r)
            ratios = tuple(sum(l[i:i+2])/sum(q[i:i+2]) for i in range(0,12,2))
            if abs(median(ratios)-r["slowdown"])>F("1e-9"):
                raise ValueError("T7 slowdown")
            result.append(CouplingPoint("npu-118",m,7,21,16<<20,32,43,("read","duplex")[load-1],
                          passes,r["hbm_TBs"],r["overlap"],median(q),median(l),ratios,median(ratios)))
    return result


def joint_time_us(points,geometry,quiet_us,hbm_us,compute_us,*,already_loaded=False):
    if already_loaded:
        raise ValueError("requires quiet service")
    for p in points:
        if geometry==(p.host,p.mode,p.peers,p.aiv,p.bytes_per_peer,p.background_aic,
                      p.background_aiv,p.load,p.passes):
            return max(quiet_us*p.slowdown,hbm_us,compute_us)
    return None


def load_envelope_v83(calibrate):
    base = load_envelope_v82(calibrate)
    data = t7_receipts()
    d = data["t7d_hccs_saturation.json"]
    t5 = base["t5"]["shmem"]
    hccs = dict(hccs_frontier(d),coupling=coupling_envelope(d),
                t5_read=dict(host="npu-124",mode=1,peers=7,aiv=16,bytes_per_peer=4<<20,
                             background_aiv=32,slowdown=t5["hbm_ratio"],TBs=t5["logical_read_GBs"]/1000))
    return dict(base,t7=dict(pins=T7_PINS,rung=2,grade="M",hccs=hccs,
                cache=cache_curve(data["t7a_bypass_curve.json"]),
                counter=counter_extension(data["t7b_countercap_ext.json"]),
                ub=ub_runtime(data["t7c_ub_runtime.json"])))
