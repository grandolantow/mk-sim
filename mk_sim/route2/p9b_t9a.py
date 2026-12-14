"""Offline EP8 P9-B synthesis. Run with python -B -m mk_sim.route2.p9b_t9a."""
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from fractions import Fraction
from hashlib import sha256
import gc
import json
from pathlib import Path
import re
from statistics import median
import tarfile

from mk_sim.track4 import certification, evidence, problem, robustness, search
from mk_sim.v6 import engine
from mk_sim.a5_theory_v8 import certificate
from . import counters

ROOT = evidence.ev.ROOT
OUT = ROOT / "outputs/overnight-20261214/t9a_p9b_offline"
PACK = OUT / "launch_pack"
SMALL = evidence.OUT / "candidate_track4_small.plan"
NEW = "small_mhc_k16"
POL = {"OFF": counters.Policy(0,0,0,0,0), "A": counters.POLICIES["Policy A"],
       "NoS-12": counters.Policy(12,17,40,8), "E": counters.POLICIES["Policy E"]}
ARMS = [("stock","OFF"),("small","OFF"),(NEW,"OFF"),("small","A"),("small","E"),
        (NEW,"A"),(NEW,"NoS-12"),(NEW,"E")]
MODEL = counters.CounterPhysicsV22()
N = 64743


def check(cond, why):
    if not cond:
        raise ValueError(why)


def digest(data):
    return sha256(data).hexdigest()


def encode(value):
    return json.dumps(value, separators=(",",":"), allow_nan=False).encode()


def save(name, obj):
    (OUT/name).write_bytes((json.dumps(obj, indent=2, allow_nan=False)+"\n").encode())


def read(name):
    return json.loads((OUT/name).read_bytes())


def queues(ctx):
    g = ctx.graph
    stock = g.given_plan
    raw = SMALL.read_bytes()
    check(digest(raw)==search.HASHES["small"], "T4 drift")
    _, offsets, tiles = raw.decode().splitlines()
    offsets = list(map(int,offsets.split()))
    tiles = tuple(map(int,tiles.split()))
    small = replace(stock, lanes=tuple(tiles[a:b] for a,b in zip(offsets,offsets[1:])),
                    source_sha256=digest(raw))
    check(ctx.render(small)==raw, "roundtrip")
    pairs = {(x,x+1) for x in (607,862,990,1118,1246,1374)} | {(973,972)}
    lanes = list(map(list,small.lanes))
    swaps = Counter()
    for lane,row in enumerate(small.lanes):
        for i,(u,v) in enumerate(zip(row,row[1:])):
            pair = g.tile_op[u],g.tile_op[v]
            if pair in pairs:
                swaps[pair] += 1
                lanes[lane][i:i+2] = v,u
    new = replace(small, lanes=tuple(map(tuple,lanes)),source_sha256=None)
    check(set(swaps)==pairs and swaps[973,972]==3 and sum(swaps.values())==31, swaps)
    check([len(search.differences(stock,p)) for p in (small,new)]==[60,122],"diff")
    return {"stock":stock,"small":small,NEW:new}


def certify():
    PACK.mkdir(parents=True, exist_ok=True)
    ctx = problem.load()
    plans = queues(ctx)
    timings = {k:dict(L1_ms=ctx.run(p).rank_ms[0]) for k,p in plans.items()}
    cert = certification.certify(ctx,plans,timings)
    for k,row in cert.items():
        guard = row["rank_contract"]
        check(len(row["ranks"])==8 and all(r["direct_stage_checks"]==293 for r in row["ranks"]),k)
        # certify() requires A_partition for reorders. The identity uses A_ABI.
        if k=="stock":
            check(guard["tier"]=="A_ABI" and guard["status"]=="PASS","stock ABI")
            row["identity_guard_override"] = row.pop("rejection",None)
            row["certify_status"] = row.pop("status")
            row["status"] = "BASELINE_VALID"
        else:
            check(row["status"]=="STATIC_VALID",row.get("rejection"))
    save("certification.json",cert)
    save("diff.json",search.differences(plans["stock"],plans[NEW]))
    for k,p in plans.items():
        (PACK/(k+".plan")).write_bytes(ctx.render(p))
    (OUT/(NEW+".plan")).write_bytes(ctx.render(plans[NEW]))
    print(timings,cert[NEW]["plan_sha256"],flush=True)
    ref = json.loads(certificate.SOURCE.read_bytes())["p9b"]
    check(ref["identity"]["origin_rank0_sha256"]==ctx.origin and
          ref["identity"]["plan_sha256"]==evidence.PLAN,"v83 identity")
    proof = certificate.formal_v83(certificate.build(observations=False))
    check(proof["hashes"]==certificate.EXPECTED_HASHES,"proof")
    save("contract.json",dict(version=proof["version"],hashes=proof["hashes"],
         origin=ctx.origin,params=evidence.PAYLOAD,v6=evidence.SOURCE,
         constraints=proof["rung0"]["contracts"]["A_partition"],
         scope="Reorders inherit A_partition only. Stock A_plan LP is a reference, not a new fixed-plan proof.",
         stock_lp_ms=[float(Fraction(w["lp158_ms"])) for w in proof["rung1"]["windows"]]))


def captures():
    with tarfile.open(evidence.UPSTREAM/"measure-evidence.tgz") as archive:
        for member in archive:
            match = re.search(r"rank(\d+)-.*/prepared-static-sync-.*json$",member.name)
            if match:
                raw = archive.extractfile(member).read()
                yield int(match[1]),digest(raw),json.loads(raw)


def expansion():
    ctx = problem.load()
    plans = queues(ctx)
    reference = None
    receipts = {}
    for rank,h,g in captures():
        check(rank not in receipts and len(g["nodes"])==N,rank)
        original = ctx.bundle.applied
        for field in ("nodes","queue_offsets","queue_tiles","counters_after","counters_before"):
            check(g[field]==original[field],field)
        result = {}
        for name,plan in plans.items():
            tiles = [t for row in plan.lanes for t in row]
            if name=="stock":
                check(tiles==g["queue_tiles"],"stock")
            for q,policy in ARMS:
                if name!=q:
                    continue
                w,d,i,stats = counters.expand_after(dict(g,queue_tiles=tiles),POL[policy],MODEL)
                if policy=="OFF":
                    check(i==g["counters_after"] and all(
                        (a,b)==(n["wait_after"],n["notify_after"])
                        for a,b,n in zip(w,d,g["nodes"],strict=True)),"identity")
                check(not stats["unsplit"] and stats["remaining_edges"]>=0,"budget")
                result[q+"/"+policy] = dict(stats,exact_nodes=len(i),
                    reset_bytes=64*stats["physical_counters"],
                    expanded_sha256=digest(encode([g["queue_offsets"],tiles,w,d,i])))
        if reference is None:
            reference = result
        check(result==reference,"different ranks")
        receipts[rank] = dict(source_sha256=h,arms=result)
        print(rank,flush=True)
    check(sorted(receipts)==list(range(8)),"ranks")
    save("expansion.json",receipts)


def geometry(g, policy):
    """Map each AFTER wait to the BEFORE join with the same publication set."""
    from math import ceil
    lanes = Counter(g["queue_tiles"])
    nodes = g["nodes"]
    before,after = defaultdict(set),defaultdict(set)
    for n in nodes:
        for col,table in (("notify_before",before),("notify_after",after)):
            for c in n[col]:
                table[c].add(n["id"])
    ids = sorted({c for n in nodes for c in n["wait_before"] if g["counters_before"][c]})
    joins = {c:N+j for j,c in enumerate(ids)}
    waits,deps,init,stats = counters.expand_after(g,POL[policy],MODEL)
    groups = defaultdict(set)
    width,contributions = Counter(),Counter()
    for u,n in enumerate(nodes):
        for c in deps[u]:
            contributions[c] += lanes[u]
        for c,d in zip(n["wait_after"],waits[u],strict=True):
            groups[c].add(d)
            width[d] += lanes[u]
    check(all(contributions[i]==x for i,x in enumerate(init)), "counter conservation")
    charges = {}
    for c,clones in groups.items():
        w = ceil(sum(width[x] for x in clones)/len(clones))
        terms = MODEL.ledger(len(after[c]),len(clones),w,line_bytes=64)
        charges[c] = sum(x for k,x in terms.items() if k.endswith("_ns"))/1000
    check(abs(sum(charges.values())-stats["ledger_us"])<1e-6,"ledger")
    edges = {}
    for u,n in enumerate(nodes):
        for c,d in zip(n["wait_after"],waits[u],strict=True):
            matches = [b for b in n["wait_before"] if before[b]==after[c]]
            if not matches:
                check(len(n["wait_before"])==len(waits[u])==1,"ambiguous wait")
                matches = n["wait_before"]
            for b in matches:
                edges[joins[b],u] = (width[d],charges[c],len(groups[c]))
    return edges


def bind(ctx, plan, policy, physics):
    s = engine.compile_schedule(ctx.graph,plan)
    if physics=="v6" and policy=="OFF":
        return s
    slope = ctx.params.provenance["wake_per_lane_us"]
    weights = list(s.edge_wake)
    mapping = ctx.geometry[policy]
    for u in range(N,s.count):
        for j in range(s.successors.offsets[u],s.successors.offsets[u+1]):
            v = s.successors.edges[j]
            if not weights[j] or (u,v) not in mapping:
                continue
            width,us,groups = mapping[u,v]
            if physics=="v22":
                # Keep visibility vs dispatch arbitration even for zero marginal wake.
                weights[j] = max(1e-20,us/slope)
            elif groups>1:
                weights[j] = width
    return replace(s,edge_wake=weights)


def coupled(ctx,plan,s):
    result = engine.simulate_windows(ctx.graph,plan,ctx.params,
        ctx.params.provenance["G1_route_windows"],schedule=s,costs=ctx.costs)
    return [dict(step=w["step"],rank_ms=w["rank_ms"],critical_ms=max(w["rank_ms"]))
            for w in result.windows]


def prepare():
    ctx = problem.load()
    ctx.plans = queues(ctx)
    ctx.comm = set(ctx.planner_problem.comm)
    ctx.geometry = {p:geometry(ctx.bundle.applied,p) for p in POL}
    ctx.bundle = ctx.planner_problem = None
    gc.collect()
    return ctx


def evaluate(ctx,index,physics):
    q,p = ARMS[index]
    plan = ctx.plans[q]
    s = bind(ctx,plan,p,physics)
    windows = coupled(ctx,plan,s)
    stress = []
    for tier,f in robustness.cases(42):
        costs = robustness.perturb(ctx,f)
        stress.append(ctx.run(plan,schedule=s,costs=costs).rank_ms[0])
    row = dict(windows=windows,stress_ms=stress,critical_ms=median(w["critical_ms"] for w in windows))
    save(f"{index}_{physics}.json",row)
    print(index,physics,row["critical_ms"],flush=True)


def batch(indices):
    ctx = prepare()
    gc.disable()
    for i in indices:
        for physics in ("v6","v22"):
            evaluate(ctx,i,physics)
            gc.collect()


def scan():
    from types import SimpleNamespace
    ctx = prepare()
    g = ctx.graph
    plan = ctx.plans[NEW]
    owners = plan.owners(len(g.tile_op))
    c8 = {}
    for i,op in enumerate(g.ops):
        if op.name=="indexer_decode_prepare_weights":
            owner, = owners[g.tile_op.index(i)]
            c8.update({k:owner for k in range(i-4,i+16)})
    trials = {}
    gc.disable()
    for policy in ("A","NoS-12","E"):
        s = bind(ctx,plan,policy,"v6")
        base = ctx.run(plan,schedule=s)
        crit = SimpleNamespace(path=base.critical_path,slack=[0]*s.count)
        for _,pair,moves in search.critical_exchanges(g,plan,crit,ctx.comm):
            a,b = pair
            if {g.ops[x].tiling[1] for x in pair}!={"AIV","MIX"}:
                continue
            row = trials.setdefault(pair,dict(pair=pair,lanes=len(moves),policies={}))
            if any(c8.get(x,l)!=l for l,_,_,_ in moves for x in pair):
                row["reject"]="C8 non-owner"
                continue
            candidate = plan
            for l,i,_,_ in moves:
                candidate = search.AdjacentExchange(l,i).apply(candidate)
            try:
                sched = bind(ctx,candidate,policy,"v6")
                delta = (ctx.run(candidate,schedule=sched).rank_ms[0]-base.rank_ms[0])*1000
                row["policies"][policy]=delta
            except ValueError as exc:
                row["reject"]=str(exc)
        print(policy,len(trials),flush=True)
        gc.collect()
    save("scan.json",list(trials.values()))


FLAGS = ROOT/"outputs/mk-sim-118-exp-20261212/p9b_4arm_compact/arms/arm1_base/flags.env"
COMMON = r"""#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
RUN=${MK_SHARE_ROOT:-/mnt/share/user}/t9a-p9b-route2-20261214
[[ $(pwd -P) == "$RUN" ]]
[[ $(findmnt -n -o FSTYPE -T "$RUN") =~ ^nfs4?$ ]]
BASE=${MK_SHARE_ROOT:-/mnt/share/user}/mk-sim-p9b-ab-20261212/dspark7-116
P9=$BASE/p9b-sub28-20261211
RT=$P9/runtime
D=$BASE/local-deps
LIB=$RT/mk-runtime/lib
CAP=$RUN/libep16_counter_cap_v2.so
MODEL_DIR=${MK_SHARE_ROOT:-/mnt/share/user}/runs/mtp7-118.HMdFYVp4/checkpoint
draft=${MK_DRAFT_SHARE_ROOT:-/mnt/share/shared}/10t/glm5.3-flash/configs/draft-glm53-dspark-swa-dummy-spec7
bench=$RT/artifacts/scripts/bench_fixed_timeout.py
PY=/usr/local/python3.12.16/bin/python
export PATH=/usr/local/python3.12.16/bin:$PATH
export PYTHONHOME=/usr/local/python3.12.16 PYTHONDONTWRITEBYTECODE=1
export CANN_DIR=/usr/local/Ascend/cann-9.2.1
export ASCEND_HOME_PATH=$CANN_DIR ASCEND_TOOLKIT_HOME=$CANN_DIR ASCEND_OPP_PATH=$CANN_DIR/opp
export LD_LIBRARY_PATH="$LIB:$PYTHONHOME/lib:$CANN_DIR/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH:-}"
unset LD_PRELOAD
"""

PREFLIGHT = r"""
export ASCEND_RT_VISIBLE_DEVICES=none TORCH_DEVICE_BACKEND_AUTOLOAD=0
if [[ ${1:-} != --bounded ]]; then exec timeout 10s bash "$0" --bounded; fi
sha256sum --check --status pack.sha256
[[ -x $PY && -r $bench && -d $MODEL_DIR && -d $draft && -r $CAP ]]
[[ $(findmnt -n -o FSTYPE -T "$P9") =~ ^nfs4?$ ]]
[[ $(findmnt -n -o FSTYPE -T "$CAP") =~ ^nfs4?$ ]]
symbol=_ZN2mk35coalesceStaticCompletedDependenciesERNS_9CbCtxBaseERKNS_14StaticScheduleE
for so in "$LIB/libbuildGraph.so" "$CAP"; do
    nm -D --defined-only "$so" | grep coalesceStaticCompletedDependencies | grep -F "$symbol"
done
nm -D --defined-only "$CAP" | grep ds7_ep16_counter_cap_pass_count
deps=$(ldd -r "$CAP" 2>&1) || { echo "$deps"; exit 1; }
echo "$deps"
if grep -Ei 'not found|undefined symbol|relocation error' <<<"$deps"; then exit 1; fi
sha256sum "$LIB"/{libmega,libbuildGraph,libmk_system_builder}.so "$CAP" "$bench"
echo ABI_PREFLIGHT_PASS
"""

RUN_ARM = r"""
[[ ${T9A_EP8_RELEASED:-} == YES && ${T9A_HOST:-} == npu-118 ]]
[[ ,$(findmnt -n -o OPTIONS -T /), == *,ro,* ]]
arm=${1:?arm}
ref=${2:-}
[[ $arm =~ ^[0-9]+-([0-7])$ ]]
id=${BASH_REMATCH[1]}
out=$RUN/arms/$arm
sock=/dev/shm/t9a-p9b-$arm
[[ $(findmnt -n -o FSTYPE -T /dev/shm) == tmpfs ]]
mkdir -p "$RUN/arms"
[[ $(realpath "$RUN/arms") == "$RUN/arms" && $(findmnt -n -o FSTYPE -T "$RUN/arms") =~ ^nfs4?$ ]]
mkdir "$out"
mkdir "$sock"
trap 'rm -rf -- "$sock"' EXIT
trap 'exit 130' INT TERM HUP
mkdir "$out"/{tmp,cache,graphs,clock,log,w8-physical,routing-dumps,work}
export HOME=$out/work TMPDIR=$out/tmp TMP=$out/tmp TEMP=$out/tmp
export XDG_CACHE_HOME=$out/cache XDG_CONFIG_HOME=$out/work XDG_RUNTIME_DIR=$sock
export ASCEND_PROCESS_LOG_PATH=$out/log ASCEND_WORK_PATH=$out/work ASCEND_CACHE_PATH=$out/cache/ascend
export ASCEND_SLOG_PRINT_TO_STDOUT=1 MK_LOG_PATH=$out/mk.log
export VLLM_RPC_BASE_PATH=$sock MK_BS4_RPC_ROOT=$sock TORCH_EXTENSIONS_DIR=$out/cache/extensions
export VLLM_CONFIG_ROOT=$out/cache/config VLLM_CACHE_ROOT=$out/cache/vllm TRITON_CACHE_DIR=$out/cache/triton
export HF_HOME=$out/cache/hf HF_HUB_OFFLINE=1 TORCH_HOME=$out/cache/torch TORCHINDUCTOR_CACHE_DIR=$out/cache/inductor
export BS4_WORK=$out/work BS4_BACKEND=mk BS4_VA_ROOT=$D
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 VLLM_VERSION=0.33.0.dev0+gc410543d
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ASCEND_GLM53_MK_EP=1 GLM53_MK_V2_DP_SIZE=8
export VLLM_ASCEND_GLM53_MK_DECODE=0 VLLM_ASCEND_GLM53_MK_MTP=0
export MODEL_DIR VLLM_ASCEND_GLM53_MK_CHECKPOINT=$MODEL_DIR VLLM_ASCEND_GLM53_MK_MAX_CONTEXT_TOKENS=262080
export VLLM_ASCEND_GLM53_MK_EP_ENDPOINT=tcp://127.0.0.1:46338
export MEGA_KERNEL_HOME=$RT/mk-runtime MK_COLLECTIVE_CLEAR_ON_GRAPH_SWITCH=0
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
unset EP6_PROFILE_SWITCH_FILE MEGA_PROFILE_OUTPUT_DIR
sha256sum --check --status pack.sha256
set -a
source "$RUN/clean.env"
set +a
export MK_GLM53_ROUND_CLOCK_DIR=$out/clock MK_GLM53_DSPARK_AUDIT_ROOT=$out/w8-physical
export MK_GLM53_10T_PROFILE_MAP_DIR=$out/graphs DS7_W8_DUMP_ROUTING_DIR=$out/routing-dumps
export ENABLE_PROFILE=OFF ENABLE_PROFILE_AICORE=OFF TASK_QUEUE_ENABLE=0
export DS7_REPETITIONS=3 DS7_MK_TILE_PROFILE_TOKENS=0 DS7_W8_TIMING_SAMPLES=0 DS7_DRAFT_EVENT_SAMPLES=0
export MK_GLM53_DSPARK_STAGE_TIMING=0 DS7_W8_RUNNER_TIMING=0 DS7_W8_SUBPHASE_TIMING=0
case "$id" in
@ARMS@
esac
read -r queue cap min hi tight prods <<<"$settings"
export MK_GLM53_10T_OWNER_QUEUE=$RUN/$queue.plan
export MK_GLM53_10T_OWNER_QUEUE_SHA256=$(sha256sum "$MK_GLM53_10T_OWNER_QUEUE" | cut -d' ' -f1)
export DS7_W8_STATIC_COUNTER_CAP=$cap DS7_W8_STATIC_COUNTER_MAX_PRODS=0 DS7_W8_STATIC_COUNTER_MIN_W=$min
export DS7_W8_STATIC_COUNTER_TIGHT_HI_W=$hi DS7_W8_STATIC_COUNTER_TIGHT_CAP=$tight DS7_W8_STATIC_COUNTER_TIGHT_MAX_PRODS=$prods
d=$DS7_SOURCE/examples/models/glm_5_3_flash/decode_255k
export PYTHONPATH="$RT/bs1_w8_bootstrap:$d/overlay:$d/dspark:$DS7_SOURCE/python:$D/mtp7-legacy/ep8-prepare/window-checked:$D/mtp7-legacy/ep8-prepare/gate-chain-v2:$D/va-deps/va-kda-smla-compat:$D/mtp7-deps/vllm:$D/py-deps:$D/cann-wrapper:$LIB:$CANN_DIR/python/site-packages:${PYTHONPATH:-}"
preload=$LIB/libmega.so:$LIB/libbuildGraph.so:$LIB/libmk_system_builder.so
if (( cap )); then preload=$CAP:$preload; fi
cd "$out"
env | grep -E '^(DS7_|GLM53_|MK_GLM53_|ENABLE_PROFILE|TASK_QUEUE_ENABLE|ASCEND_RT_VISIBLE_DEVICES)' | sort > flags.env
LD_PRELOAD="$preload" "$PY" -B "$bench" dspark7 --benchmark-dir "$d/acceptance" \
 --checkpoint "$MODEL_DIR" --draft "$draft" --out "$out/result" --input-tokens 8961 \
 --cached-tokens 8960 --max-model-len 9216 --prefill-chunk-size 1024 --output-tokens 64 \
 --request-timeout 900 --kv-cache-bytes 17179869184 --repetitions 3 > bench.log 2>&1
"$PY" -B - "$RUN" "$id" "$ref" <<'PY'
@VERIFY@
PY
"""

CAMPAIGN = r"""
[[ ${T9A_EP8_RELEASED:-} == YES && ${T9A_HOST:-} == npu-118 ]]
exec 9>"$RUN/campaign.lock"
flock -n 9
timeout 10s bash preflight_cap_abi.sh
case ${1:-all} in
    abba) ids=(1 @BEST@ @BEST@ 1) ;;
    causal) ids=(1 2 5 6 7 3 4 0) ;;
    all) ids=(1 @BEST@ @BEST@ 1 2 5 6 7 3 4 0) ;;
    *) exit 2 ;;
esac
ref=
for j in "${!ids[@]}"; do
    arm="${1:-all}"
    label="$(date -u +%Y%m%d%H%M%S)$j-${ids[j]}"
    bash run_arm.sh "$label" "$ref"
    if [[ -z $ref ]]; then ref=$RUN/arms/$label; fi
    echo "$arm $j $label PASS"
done
"""


def expanded_proof():
    """Reuse a proof across identical rank inputs only after checking all hashes."""
    from mk_sim.v6.frontends import planner
    ctx = problem.load()
    pp = ctx.planner_problem
    lib = planner()
    checks,_ = lib.direct_stage_checks(pp.ops,pp.by_op,pp.nodes,pp.lanes,fused=True)
    base = ctx.bundle.applied
    plans = queues(ctx)
    receipts = read("expansion.json")
    result = {}
    for q,p in ARMS:
        key = q+"/"+p
        plan = plans[q]
        tiles = [u for lane in plan.lanes for u in lane]
        w,d,i,stats = counters.expand_after(dict(base,queue_tiles=tiles),POL[p],MODEL)
        h = digest(encode([base["queue_offsets"],tiles,w,d,i]))
        check(all(receipts[str(r)]["arms"][key]["expanded_sha256"]==h for r in range(8)),key)
        active = sorted(set(x for row in w for x in row))
        check(len(active)==stats["physical_counters"],"physical count")
        slots = [-1]*N
        for j,c in enumerate(active):
            slots[c] = j
        layout = dict(layout="compact_cacheline",logical_to_physical_slot=slots,
                      counter_count=len(active),interval_bytes=64,reset_bytes=64*len(active),
                      dep_list_offset_bytes=64*len(active))
        nodes = [dict(n,wait_after=a,notify_after=b) for n,a,b in zip(base["nodes"],w,d,strict=True)]
        expanded = dict(base,nodes=nodes,counters_after=i,queue_tiles=tiles,physical_counter_layout=layout)
        edges = lib.counter_edges(expanded,pp.lanes,"after")
        missing = lib.physical_order(plan.lanes,edges,checks)
        check(not missing, (key,len(missing)))
        result[key] = dict(identical_ranks=8,physical_order=len(checks),expanded_sha256=h,
                           slot_map_sha256=digest(encode(slots)),reset_bytes=64*len(active))
    save("expanded_proof.json",result)


VERIFY = r'''
import json, re, sys
from pathlib import Path
from hashlib import sha256

def require(ok, msg):
    if not ok:
        raise SystemExit(msg)

def load(path):
    return json.loads(Path(path).read_bytes())

run, idx, ref = sys.argv[1:]
arm = load(Path(run)/"t9a_frozen_predictions.json")["arms"][int(idx)]
p = arm["settings"]
a = arm["counts"]
log = Path("result/service.log").read_text(errors="replace")
require(not re.search(r"DSpark W8 fallback|507015|Traceback \(most recent call last\)|\bERROR\b|non[- ]?finite|\bnan\b|stage graph captured .*request=cmpl-10t-round-",log,re.I),"service error")
def count(pattern):
    return sum(1+int(n or 0) for n in re.findall(pattern+r"[^\n]*(?:\n\[previous line repeated (\d+) more times\])?",log))
require(count("offline owner queue applied: 2452 ops, 64743 nodes")==8,"queue receipts")
cap = p["CAP"]
expected = 8 if cap else 0
require(count(r"\[EP16-Cap\]")==expected,"cap receipt count")
if cap:
    prefix = "[EP16-Cap] cap=%d max_prods=0 min_w=%d tight=%d(hi_w=%d,p<=%d)" % (
        cap,p["MIN_W"],p["TIGHT_CAP"],p["TIGHT_HI_W"],p["TIGHT_MAX_PRODS"])
    suffix = " added_counters=%d edges=%d/%d max_w=96->%d" % (
        a["physical_counters"]-15931,a["notify_edges"],a["edge_budget"],a["max_w"])
    require(count(re.escape(prefix)+r" split=[1-9]\d*"+re.escape(suffix))==8,"effective cap")
seen = set()
for path in Path("w8-physical").glob("dspark-w8-rank*/capture.json"):
    rank = load(path)["rank"]
    require(rank not in seen and not any(load(path.with_name("audit.json"))["finalize_reuse"].values()),"rank or reuse")
    seen.add(rank)
    sync, = path.parent.glob("native-prepare/prepared-static-sync-*.json")
    g = load(sync)
    nodes = g["nodes"]
    data = [g["queue_offsets"],g["queue_tiles"],[n["wait_after"] for n in nodes],
            [n["notify_after"] for n in nodes],g["counters_after"]]
    require(sha256(json.dumps(data,separators=(",",":")).encode()).hexdigest()==a["expanded_sha256"],"rank %s sync mismatch"%rank)
    layout = g["physical_counter_layout"]
    require(layout["counter_count"]==a["physical_counters"] and layout["reset_bytes"]==a["reset_bytes"],"layout")
require(seen==set(range(8)),"eight ranks")
samples = [load("result/warm-decode.json")]+[json.loads(l) for l in Path("result/samples.jsonl").read_text().splitlines()]
require(len(samples)==4 and samples[0]["total_uncached_tokens"]==8,"warm or repetition count")
samples.append(load("result/post-acceptance.json"))
tokens = []
for j,s in enumerate(samples):
    req = sorted(s["requests"],key=lambda r:r["dp_rank"])
    require([r["dp_rank"] for r in req]==list(range(8)),"DP coverage")
    row = [r["output_token_ids"] for r in req]
    require(all(len(ids)==(64 if j else 8) and all(type(t)==int and 0<=t<154880 for t in ids) for ids in row),"tokens")
    tokens.append(row)
routes = {}
for rank in range(8):
    for step in (8,12,16,20,24):
        name = f"rank-{rank}-step-{step}.json"
        ids = load(Path("routing-dumps")/name)["ids"]
        require(len(ids)==75 and all(len(layer)==8 and all(len(set(t))==len(t)==16 for t in layer) for layer in ids),"route shape")
        routes[name] = ids
parity = dict(tokens=tokens,routes=routes)
if ref:
    require(parity==load(Path(ref)/"parity.json"),"token or routing mismatch")
else:
    require(int(idx)==1,"first arm must be T4-Small")
Path("parity.json").write_text(json.dumps(parity))
print("8/8 PASS",arm["key"])
'''


def manifest(folder, name):
    files = sorted(f for f in folder.rglob("*") if f.is_file() and f!=folder/name)
    (folder/name).write_bytes("".join(
        f"{digest(f.read_bytes())}  {f.relative_to(folder).as_posix()}\n" for f in files).encode())


def launch(best):
    import shlex
    flags = dict(line.split("=",1) for line in FLAGS.read_text().splitlines() if line)
    clean = {k:v for k,v in flags.items() if "p9b_4arm_capture" not in v and not
             k.startswith(("MK_GLM53_10T_OWNER_QUEUE","VLLM_","TMPDIR","EP6_PROFILE_"))}
    for k in ("DS7_W8_TIMING_SAMPLES","DS7_W8_RUNNER_TIMING","DS7_DRAFT_EVENT_SAMPLES",
              "DS7_W8_SUBPHASE_TIMING","MK_GLM53_DSPARK_STAGE_TIMING","DS7_MK_TILE_PROFILE_TOKENS",
              "DS7_W8_TILE_PROFILE_FRAMES","TASK_QUEUE_ENABLE"):
        clean[k] = "0"
    clean.update(ENABLE_PROFILE="OFF",ENABLE_PROFILE_AICORE="OFF",DS7_REPETITIONS="3")
    settings = "\n".join(f"    {i}) settings='{q} {' '.join(map(str,asdict(POL[p]).values()))}' ;;"
                         for i,(q,p) in enumerate(ARMS))
    scripts = {"clean.env":"".join(f"{k}={shlex.quote(v)}\n" for k,v in clean.items()),
               "preflight_cap_abi.sh":COMMON+PREFLIGHT,
               "run_arm.sh":COMMON+RUN_ARM.replace("@ARMS@",settings).replace("@VERIFY@",VERIFY),
               "t9a_campaign.sh":COMMON+CAMPAIGN.replace("@BEST@",str(best))}
    for name,src in scripts.items():
        check(not any(x in src for x in ("/tmp/infer","/root","/home","p9b_4arm_capture")),name)
        (PACK/name).write_bytes(src.encode())
    (PACK/FREEZE).write_bytes((OUT/FREEZE).read_bytes())
    manifest(PACK,"pack.sha256")


FREEZE = "t9a_frozen_predictions.json"


def freeze():
    cert = read("certification.json")
    exp = read("expansion.json")
    contract = read("contract.json")
    proofs = read("expanded_proof.json")
    scan_rows = read("scan.json")
    check(all(row.get("reject") for row in scan_rows),"review additional candidate")
    arms = []
    for idx,(q,p) in enumerate(ARMS):
        key = q+"/"+p
        counts = exp["0"]["arms"][key]
        row = dict(key=key,plan_sha256=cert[q]["plan_sha256"],status=cert[q]["status"],
                   diff_tiles={"stock":0,"small":60,NEW:122}[q],settings=asdict(POL[p]),
                   max_prods=0,counts=counts,ledger_delta_us=counts["ledger_us"]-exp["0"]["arms"]["stock/OFF"]["ledger_us"],
                   physical_proof=proofs[key])
        for physics in ("v6","v22"):
            data = read(f"{idx}_{physics}.json")
            check([w["step"] for w in data["windows"]]==[8,12,16,20],"windows")
            for w in data["windows"]:
                check(len(w["rank_ms"])==8 and min(w["rank_ms"])>cert[q]["rank_contract"]["lower_ms"],"bound")
            for label,j in (("stock",0),("small",1)):
                base = read(f"{j}_{physics}.json")
                deltas = [(x-y)*1000 for x,y in zip(data["stress_ms"],base["stress_ms"],strict=True)]
                check(len(deltas)==54,"stress")
                for a,b in zip(data["windows"],base["windows"],strict=True):
                    a[label+"_delta_us"] = (a["critical_ms"]-b["critical_ms"])*1000
                data[label] = dict(delta_us=(data["critical_ms"]-base["critical_ms"])*1000,
                     stress_delta_us=deltas,wins=sum(x<0 for x in deltas),worst_us=max(deltas))
            if idx:
                check(data["stock"]["wins"]==54,"robustness")
            row[physics] = data
        arms.append(row)
    order = {m:sorted([5,6,7],key=lambda j:arms[j][m]["critical_ms"]) for m in ("v6","v22")}
    out = dict(endpoint="op0_to_last_op_full_logits, median of 4 window rank maxima; negative delta faster",
        model="Track4 frozen v6 L1. Split AFTER waiter widths on matching BEFORE wake edges. v22 replaces matched lane slope by 64-byte CounterPhysicsV22 group ledger at visibility. Same base dispatch/notify. No ledger subtraction.",
        scope="Offline only. Imported measure AFTER lists with fixed owner multiplicity. Runtime re-coalescing, ABI, allocation and timing unverified. Stress is Track4 single-rank R0/R1, not a confidence interval.",
        history_118=dict(stock_ms_approx=25.18,small_delta_us=-99.1),
        model_coefficients=asdict(MODEL),seed=42,cases=list(robustness.cases(42)),contract=contract,
        flags_sha256=digest(FLAGS.read_bytes()),cert_sha256=digest((OUT/"certification.json").read_bytes()),
        scan_sha256=digest((OUT/"scan.json").read_bytes()),rank_expansions=exp,arms=arms,
        policy_order_zero_based=order,guaranteed_saving_us=0)
    save(FREEZE,out)
    launch(order["v22"][0])
    print(digest((OUT/FREEZE).read_bytes()))
    for a in arms:
        print(a["key"],*[round(a[m]["stock"]["delta_us"],3) for m in ("v6","v22")])


if __name__=="__main__":
    certify()
    expansion()
    expanded_proof()
    scan()
    batch(range(8))
    freeze()
    manifest(OUT,"SHA256SUMS.txt")
