"""Offline Pass 2 feedback. Run with python -B -m mk_sim.ep16.silicon from mk-sim."""
import csv
from collections import Counter, defaultdict
from hashlib import sha256
import json
from statistics import mean, median, pstdev

from . import PROFILE, OUT

A = PROFILE.parent/"124-118-ep16-opt-pass1"
B = PROFILE.parent/"124-118-ep16-opt-pass2"
EP8 = PROFILE.parent/"118-p9b-8card-profile-20261211"
PLAN = OUT/"k2-c64/candidate_ep16_baseline_full.plan"


def read(path):
    return json.loads(path.read_bytes())


def stats(values):
    v = sorted(values)
    return dict(n=len(v), avg=mean(v), median=median(v), low=v[0], high=v[-1],
                p95=v[(95*len(v)-1)//100], sd=pstdev(v))


def union(spans):
    end = total = 0
    for a,b in sorted(spans):
        total += max(0,b-max(a,end))
        end = max(end,b)
    return total


def profile(root):
    samples, kernels, moe = [], defaultdict(list), []
    for f in sorted(root.glob("profile/node*/dp*/ASCEND_PROFILER_OUTPUT/kernel_details.csv")):
        rank = int(f.parents[1].name.split("_")[0][2:])
        assert f.parents[2].name==f"node{rank//8}"
        with f.open(encoding="utf-8-sig") as stream:
            rows = sorted((float(r["Start Time(us)"]),float(r["Duration(us)"]),r["Name"],i)
                          for i,r in enumerate(csv.DictReader(stream),2))
        main = [x for x in rows if x[2]=="pk_static_main_0" and x[1]>10000]
        assert len(main)==31
        calls = [(t,d,k) for t,d,k,_ in rows if "MoeDistribute" in k]
        moe.append(dict(rank=rank,events=Counter(k for t,d,k in calls),
                        before_first=sum(t+d<=main[0][0] for t,d,k in calls),
                        after_last=sum(t>=main[-1][0]+main[-1][1] for t,d,k in calls)))
        for j in range(2,29):
            t,d,_,line = main[j]
            stop = main[j+1][0]
            tasks = [(x,y,k) for x,y,k,_ in rows if t<=x<stop and (k!="pk_static_main_0" or y<10000)]
            short = sum(y for x,y,k in tasks if k=="pk_static_main_0")
            for x,y,k in tasks:
                kernels[k].append(y)
            busy = union((max(t+d,x),min(x+y,stop)) for x,y,k in tasks)
            samples.append(dict(rank=rank,window=j,csv_row=line,main=d,period=stop-t,
                                elapsed_from_w2=t-main[2][0],
                                gap=stop-t-d,busy=busy,idle=stop-t-d-busy,short=short,
                                overlap_main=sum(x<t+d-1 for x,y,k in tasks)))
    assert len(samples)==432 and len({s["rank"] for s in samples})==16
    return dict(samples=samples,moe=moe,kernels={k:stats(v) for k,v in kernels.items()},
                summary={k:stats(x[k] for x in samples) for k in samples[0] if k not in ("rank","window","csv_row")},
                by_rank=[stats(x["main"] for x in samples if x["rank"]==r) for r in range(16)],
                by_window=[stats(x["main"] for x in samples if x["window"]==j) for j in range(2,29)])


def trace(root,rank):
    path, = (root/"profile").rglob(f"dp{rank}_*/ASCEND_PROFILER_OUTPUT/trace_view.json")
    data = read(path)
    hw, = [r["pid"] for r in data if r["name"]=="process_name" and r["args"]["name"]=="Ascend Hardware"]
    spans = sorted((float(r["ts"]),r["dur"],r["name"],r["pid"],r.get("tid")) for r in data if r["ph"]=="X")
    main = [(t,d) for t,d,k,p,_ in spans if p==hw and k=="pk_static_main_0" and d>10000]
    values = []
    for j in range(2,len(main)-2):
        start,body = main[j]
        end = start+body
        stop = main[j+1][0]
        subset = [x for x in spans if start<=x[0]<stop]
        def find(prefix):
            return [(x,d) for x,d,k,_,_ in subset if k.startswith(prefix)]
        (launch,dur), = find("DSpark7/VA_draft_propose")
        (replay,host), = find("DSpark7/VA_draft_full_replay")
        (stage,stage_us), = find("DSpark7/VA_draft_stage:")
        (short,s0), = [(x,d) for x,d,k,p,_ in subset if k=="pk_static_main_0" and d<10000 and p==hw]
        other = [(max(x,end),min(x+d,stop)) for x,d,k,p,_ in subset if p==hw and x+d>end
                 and k not in ("EVENT WAIT","MODEL_WAIT_COMPLETE","pk_static_main_0","EVENT RECORD")]
        model = [(x,d) for x,d,k,p,_ in subset if p==hw and k=="MODEL_WAIT_COMPLETE"]
        waits = find("Event::synchronize")
        item = dict(window=j,gap=stop-end,host_propose=dur,before_replay=replay-launch,replay=host,
                    stage=stage_us,tail=launch+dur-replay-host,host_slack=end-launch-dur,
                    s0=s0,s0_exclusive=union(other+[(short,short+s0)])-union(other),
                    s0_start=short-end, s0_end=short+s0-end,
                    hw_nonwait=union(other+[(short,short+s0)]))
        if model:
            finish = max(x+d for x,d in model)
            item.update(model_end=finish-end,after_model=stop-finish)
        if waits:
            x,d = max(waits,key=lambda z:z[1])
            item.update(sync_wait=d,sync_start=x-start,sync_end_rel=x+d-end)
        if find("GLM53_NEXTN_DEVICE_sample"):
            x,d = find("GLM53_NEXTN_DEVICE_sample")[0]
            item.update(sample_start=x-start,sample_end_rel=x+d-end)
        values.append(item)
    return dict(windows=values,summary={k:stats(x[k] for x in values if k in x)
                for k in set().union(*values) if k!="window"})


def physical(root):
    raw = PLAN.read_bytes()
    _,a,b = raw.decode("ascii").splitlines()
    plan = list(map(int,a.split())),list(map(int,b.split()))
    records = []
    for r in range(16):
        directory, = (root/"w8-physical").glob(f"dspark-w8-rank{r}-*")
        doc = read(directory/"capture.json")
        native, = (directory/"native-prepare").glob("*.json")
        data = native.read_bytes()
        assert doc["rank"]==r and sha256(data).hexdigest()==doc["native_prepare"]["sha256"]
        g = json.loads(data)
        exact = (g["queue_offsets"],g["queue_tiles"])==plan
        assert exact==(root==B)
        nodes = defaultdict(list)
        for n in g["nodes"]:
            nodes[n["op_id"]].append(n)
        ops, = doc["ops"]
        final = {op["slot"]:nodes[op["op_id"]] for op in ops if op["op"]=="glm53_10t_moe_finalize_w8"}
        signature = Counter()
        for op in ops:
            if op["op"]!="glm53_b8_combine_fast":
                continue
            src,dst = nodes[op["op_id"]],final[op["slot"]]
            publishes = Counter(k for n in src for k in n["notify_after"])
            waits = Counter(k for n in dst for k in n["wait_after"])
            key, = publishes.keys() & waits.keys()
            signature[(len(src),len(publishes),publishes[key],waits[key],g["counters_after"][key])] += 1
        assert sum(signature.values())==73
        records.append(dict(rank=r,exact_plan=exact,policy=g["policy"],
                            matched_after={str(k):v for k,v in signature.items()},
                            audit_pairs=read(directory/"audit.json")["interior_combine_to_finalize"],
                            active=read(directory/"audit.json")["active_counters"]))
    return records


def clock(root):
    rows = []
    for path in (root/"clock").glob("dp-*-pid*.jsonl"):
        rounds = [json.loads(line) for line in path.read_bytes().splitlines()]
        label = "-trial1-" if root==EP8 else "-rep2-"
        rounds = [r for r in rounds if label in r["request"]]
        for r,n in zip(rounds[1:],rounds[2:]):
            if r["request"]!=n["request"]:
                continue
            t,f,s,e = [r[k] for k in ("enter_ns","forward_return_ns","sample_enter_ns","sample_return_ns")]
            rows.append(dict(itl=n["enter_ns"]-t,fwd=f-t,bridge=s-f,smp=e-s,gap=n["enter_ns"]-e,
                       **{k:r[k] for k in ("draft_propose_host_ns","target_sample_host_ns",
                            "postprocess_sampled_host_ns","w8_draft_prebind_host_ns") if k in r}))
    return {k:stats(r[k]/1e6 for r in rows if k in r) for k in set().union(*rows)}


def collect():
    result = dict(plan_sha256=sha256(PLAN.read_bytes()).hexdigest())
    for label,root in [("ep8",EP8),("baseline",PROFILE),("pass1",A),("pass2",B)]:
        r = result[label] = {}
        if root!=A:
            r["device_trace_rounds"] = {f.name:sum(b"-device-tr" in x for x in f.read_bytes().splitlines())
                                        for f in (root/"clock").glob("dp-*.jsonl")}
        if root!=EP8:
            r["physical"] = physical(root)
            s = read(root/"summary.json")
            r["reps"] = [s["clock_summary"][k]["all_ranks"] for k in ("rep1","rep2")]
            r["profile_count"] = s["profile_summary"]["ascend_pt_count"]
        if root!=A:
            r["aligned_ms"] = clock(root)
            r["trace_us"] = [trace(root,i) for i in ([0,4] if root==EP8 else [0,8])]
        if root in (PROFILE,B):
            r["profile_us"] = profile(root)
            assert abs(r["aligned_ms"]["itl"]["avg"]-r["reps"][1]["itl_enter_steady_2_plus_ms"]["mean"])<.0001
    return result


if __name__=="__main__":
    result = collect()
    (OUT/"pass2_evidence.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    for key in ("baseline","pass1","pass2","ep8"):
        row = result[key]
        print(key,row.get("physical",[{}])[0])
        print({k:round(v["avg"],4) for k,v in row.get("aligned_ms",{}).items()})
        print({k:round(v["avg"],3) for k,v in row.get("profile_us",{}).get("summary",{}).items()})
        for t in row.get("trace_us",[]):
            print({k:round(v["avg"],1) for k,v in t["summary"].items()})


