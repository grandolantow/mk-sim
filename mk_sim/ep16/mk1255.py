"""CPU-only decoder for mk1255 raw CANN 9.2 STARS task pairs."""
from hashlib import sha256
import json
from statistics import mean, median
import struct
import tarfile


def events(path, rank):
    with tarfile.open(path) as archive:
        data = {item.name.split("/")[-1]: archive.extractfile(item).read()
                for item in archive if f"_dp{rank}_" in item.name and item.size
                and item.name.split("/")[-1].startswith(("info.json.", "stars_soc.data.",
                    "unaging.additional.hash_dic.", "aging.compact.task_track.",
                    "unaging.compact.task_track.")) and not item.name.endswith("done")}
    info, = (json.loads(b) for key,b in data.items() if key.startswith("info.json."))
    ticks_ms = 1000 * float(info["DeviceInfo"][0]["hwts_frequency"])
    hashes = {int(key): value for name,b in data.items() if "hash_dic" in name
              for key,value in (line.split(":",1) for line in b.decode().splitlines() if ":" in line)
              if key.isdigit()}
    tasks = {}
    for name,b in data.items():
        if ".compact.task_track." in name:
            for key,kind,code in struct.iter_unpack("<28xII4xQ16x", b):
                tasks[key] = hashes.get(code,str(kind))
    raw, = (b for name,b in data.items() if name.startswith("stars_soc.data."))
    starts, spans = {}, []
    # Low six bits distinguish start/end. The 32-bit task key includes the stream.
    for tag,key,t in struct.iter_unpack("<B3xIQ16x",raw):
        if tag & 63 == 0:
            if key in starts:
                raise ValueError("duplicate STARS start")
            starts[key] = t
        elif tag & 63 == 1:
            begin = starts.pop(key)
            if t < begin:
                raise ValueError("invalid task time")
            spans.append((begin, t, key >> 16, tasks[key]))
    if starts:
        raise ValueError("incomplete STARS pairs")
    return sorted(spans), ticks_ms


def windows(path, rank):
    spans, hz = events(path,rank)
    indices = [i for i,(x,y,_,name) in enumerate(spans)
               if name == "pk_static_main_0" and y-x > 10*hz]
    rows = []
    for left,right in zip(indices,indices[1:]):
        x,end = spans[left][:2]
        stop = spans[right][0]
        gap = spans[left+1:right]
        draft = [(a,b) for a,b,s,k in gap if s == 0]
        fia = [(a,b) for a,b,s,k in gap if s == 0 and k.startswith("FusedInferAttentionScore")]
        (u,v), = [(a,b) for a,b,s,k in gap if k == "pk_static_main_0"]
        first,last = draft[0][0],max(b for a,b in draft)
        if len(draft)!=152 or len(fia)!=3 or not end <= first <= last <= stop or not end <= u <= v <= stop:
            raise ValueError("unexpected mk1255 draft/commit signature")
        overlap = max(0,min(v,last)-max(u,first))
        rows.append(dict(target=end-x, pre_draft=first-end, draft=last-first, fia=sum(b-a for a,b in fia),
                         s0=v-u, s0_overlap=overlap, post_draft=stop-last, period=stop-x))
    if len(rows) != 148:
        raise ValueError("unexpected profile window count")
    return [{k:v/hz for k,v in r.items()} for r in rows]


def profile(root):
    verified = json.loads((root/"verified.json").read_bytes())
    summary = json.loads((root/"summary.json").read_bytes())
    for key in ("clean_bs1_2","profile_bs1"):
        if summary[key]["step_itl_ms"] != verified[key]["metrics"]["step_itl_ms"] or verified[key]["after_first"]:
            raise ValueError("metric mismatch or steady fallback")
    def stats(rows):
        return {k:mean(row[k] for row in rows) for k in rows[0]}
    ranks, central = {}, []
    for node in (0,1):
        path = root/f"profile_node{node}.tar.gz"
        if sha256(path.read_bytes()).hexdigest() != verified[f"traces_node{node}"]["sha256"]:
            raise ValueError("archive SHA mismatch")
        rows = windows(path,node*8)
        sample = rows[30:118]
        central.extend(sample)
        ranks[str(node*8)] = dict(all_ms=stats(rows), central_ms=stats(sample),
                                  period_p50_ms=median(r["period"] for r in sample), windows_ms=rows)
    average = stats(central)
    clean = summary["clean_bs1_2"]
    # Transfer measured device intervals intact. Residual includes gaps and all boundary mismatch.
    split = {k:average[k] for k in ("target","pre_draft","draft")}
    split["residual"] = clean["step_itl_ms"]-sum(split.values())
    if split["residual"] < 0:
        raise ValueError("clean ITL cannot accommodate device intervals")
    return dict(clean_ms=clean["step_itl_ms"], profile_ms=summary["profile_bs1"]["step_itl_ms"],
                accept_len=clean["accept_len"], central_ms=average, clean_estimate_ms=split, ranks=ranks)
