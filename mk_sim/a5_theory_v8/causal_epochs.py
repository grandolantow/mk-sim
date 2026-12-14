"""Native dependency witnesses, without inferring global barriers from rank pairs."""
from collections import defaultdict, deque
from hashlib import sha256
from fractions import Fraction
import json
import tarfile

from mk_sim import a5_resource_theory as frozen
from mk_sim.a5_theory_v7.evidence import ROOT
from mk_sim.a5_theory_v7.v71.paired_118 import DISPATCH_RANK_BYTES, RETURN_ROW_BYTES, TRIAL1_STEPS


def graph_proof(p):
    receipt = p["applied_queues"]["0"]
    with tarfile.open(frozen.P9B/"diag-evidence.tgz") as archive:
        if set(p["applied_queues"])!={str(i) for i in range(8)}:
            raise ValueError("missing ranks")
        for rank,row in sorted(p["applied_queues"].items()):
            raw = archive.extractfile(row["member"]).read()
            if sha256(raw).hexdigest()!=row["sha256"]:
                raise ValueError("native graph drift")
            graph = json.loads(raw)
            graph.pop("prepare_pid",None)
            if rank=="0":
                canonical = graph
            elif graph!=canonical:
                raise ValueError("asymmetric native queues")
    nodes = canonical["nodes"]
    ops = p["resource_index"]["operations"]
    masks = defaultdict(int)
    degree = [0]*len(nodes)
    for i,n in enumerate(nodes):
        if i!=n["id"]:
            raise ValueError("tile index")
        masks[n["op_id"]] |= 1<<i
        for j in n["successors"]:
            degree[j] += 1
    # Intersect ancestors over every consumer tile. Drop processed tile
    # bitsets immediately so memory follows frontier width.
    common = {}
    ancestors = [0]*len(nodes)
    queue = deque(i for i,d in enumerate(degree) if not d)
    count = 0
    while queue:
        i = queue.popleft()
        n = nodes[i]
        a = ancestors[i]
        oid = n["op_id"]
        common[oid] = common.get(oid,a) & a
        a |= 1<<i
        ancestors[i] = 0
        count += 1
        for j in n["successors"]:
            ancestors[j] |= a
            degree[j] -= 1
            if degree[j]==0:
                queue.append(j)
    if count!=len(nodes) or count!=64743:
        raise ValueError("incomplete DAG")

    def before(i,j):
        return bool(masks[i]) and common[j]&masks[i]==masks[i]

    sends = [o["op_id"] for o in ops if o["op"]=="glm53_b8_send"]
    hin = [o["op_id"] for o in ops if "reduce_hin" in o["op"]]
    local = sum(all(before(i+k,i+k+1) for k in range(3)) for i in sends)
    cross = sum(before(i+4,j) for i,j in zip(sends,sends[1:]))
    if (local,cross,len(hin))!=(75,74,156) or not all(before(i,j) for i,j in zip(hin,hin[1:])):
        raise ValueError((local,cross,len(hin),"check hin ordering"))
    # A complete predecessor has fewer common ancestors. DP in that
    # order also admits dependencies running counter to op numbering.
    anchors = hin + list(range(len(ops)-3,len(ops)))
    if not all(before(i,j) for i,j in zip(anchors,anchors[1:])):
        raise ValueError("cut ordering")
    from bisect import bisect_right
    unplaced = []
    for i,op in enumerate(ops):
        k = bisect_right(anchors,i)
        if not any(d["rule"] in (7,56) for d in op["demands"]) and op["op"] not in ("glm53_b8_send","glm53_b8_combine"):
            continue
        if (k and i!=anchors[k-1] and not before(anchors[k-1],i)) or (k<len(anchors) and not before(i,anchors[k])):
            unplaced.append(i)
    chain = {}
    for j in sorted(range(len(ops)),key=lambda i:common[i].bit_count()):
        chain[j] = max((path for i,path in chain.items() if before(i,j)),key=len,default=())+(j,)
    longest = max(chain.values(),key=len)
    return dict(anchors=anchors,unplaced=unplaced,nodes=count,identical_ranks=8,rank=0,member=receipt["member"],sha256=receipt["sha256"],
                local_chains=local,cross_layer_chains=cross,mhc_hin=hin,
                longest_ops=len(longest),longest_edges=len(longest)-1,op_path=longest)


def routing(w):
    raw = (ROOT/w["receipt_source"]).read_bytes()
    if sha256(raw).hexdigest()!=w["receipt_sha256"]:
        raise ValueError("receipt changed")
    receipt = json.loads(raw)
    if receipt["tile_profiled"] or w["step"] not in TRIAL1_STEPS:
        raise ValueError("requires clean trial1")
    groups = receipt["per_rank_layer_groups"]
    rows,active,remote = [],[],[]
    counts = [[[0]*7 for _ in range(75)] for _ in range(8)]
    outgoing = [[0]*75 for _ in range(8)]
    for src in range(8):
        path = ROOT/w["receipt_source"]
        data = (path.parents[1]/"routing-dumps"/f"rank-{src}-step-{w['step']}.json").read_bytes()
        if sha256(data).hexdigest()!=w["dump_sha256_by_rank"][str(src)]:
            raise ValueError("routing dump drift")
        for layer,tokens in enumerate(json.loads(data)["ids"]):
            for token in tokens:
                if len(set(token))!=16 or len(token)!=16:
                    raise ValueError("expert selection")
                for e in token:
                    owner,slot = divmod(e,7)
                    counts[owner][layer][slot] += 1
                    outgoing[owner][layer] += owner!=src
    for r in map(str,range(8)):
        layers = groups[r]
        rows.append([a[-1] for a in layers])
        active.append([sum(y>x for x,y in zip([0]+a,a)) for a in layers])
        if [[y-x for x,y in zip([0]+a,a)] for a in layers]!=counts[int(r)]:
            raise ValueError("groups vs ids")
        remote.append(outgoing[int(r)])
        for matrix,key in ((rows,"routed"),(active,"active"),(remote,"remote_actual")):
            if len(matrix[-1])!=75 or sum(matrix[-1])!=w["routes"][key][r]:
                raise ValueError(key)
    if any(sum(col)!=1024 for col in zip(*rows)):
        raise ValueError("routing conservation")
    tx = [[DISPATCH_RANK_BYTES//75+x*RETURN_ROW_BYTES for x in rank] for rank in remote]

    def stats(matrix):
        return dict(by_rank=matrix,global_max=max(map(sum,matrix)),
                    layer_max_sum=sum(map(max,zip(*matrix))))
    result = dict(rows=stats(rows),active=stats(active),remote=stats(remote),tx_B=stats(tx))
    result["tx_ms_350"] = {k:Fraction(result["tx_B"][k],350000000)
                           for k in ("global_max","layer_max_sum")}
    return result


def peer_events(peers, generation=0):
    """Directed (source, destination, lane) exchanges, including zero payloads."""
    from .contracts import CrossRankBarrierContract as Event
    events = []
    for src,dst,lane in peers:
        events.extend((Event(src,dst,generation,"ready",lane),Event(dst,src,generation,"ack",lane)))
    if len(events)!=len(set(events)):
        raise ValueError("duplicate publication")
    return tuple(events)


def delay_response(unaffected, affected, delta):
    """None denotes an unreachable branch."""
    from .prefetch_lp import exact
    d = exact(delta)
    if d < 0:
        raise ValueError("negative injection")
    if affected is None:
        return exact(0)
    slack = max(0,exact(unaffected)-exact(affected)) if unaffected is not None else 0
    return max(exact(0),d-slack)


def straggler_profile(routes):
    """Descriptive sum of layer maxima vs maximum rank total, no global cut."""
    from fractions import Fraction
    def delta(key):
        row = routes[key]
        return row["layer_max_sum"]-row["global_max"]
    return dict(active_delta=delta("active"),rows_delta_pct=Fraction(100*delta("rows"),routes["rows"]["global_max"]),
                tx_delta_B=delta("tx_B"))
