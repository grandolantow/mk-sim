"""Bind a symmetric rank quotient only after proving native identity."""
import ast
import json
import re
import sys
from collections import Counter, defaultdict, deque
from copy import deepcopy
from hashlib import sha256
from types import ModuleType

from . import ROOT, SOURCE

PLANNER = SOURCE / "dspark/optimize_w8_plan.py"
TRANSPORT = SOURCE / "overlay/glm53_w8_transport.py"
INBOX = SOURCE / "overlay/glm53_w8_b8_inbox.py"
FIXTURE = ROOT / "outputs/dspark/124-20261206/ep8_w8/ep8_w8.py"
HEADER = SOURCE / "acceptance/static_owner_queue_10t.h"


def digest(data):
    return sha256(data).hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def functions(path, names, namespace):
    # Only import pure audit routines. The overlay's module imports need torch/NPU.
    tree = ast.parse(path.read_bytes())
    tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name in names]
    for f in tree.body:
        f.body = [x for x in f.body if not isinstance(x, ast.ImportFrom)]
    exec(compile(tree, str(path), "exec"), namespace)


def planner():
    # Private instance, independent of the v6 cached EP8 planner.

    module = ModuleType("ep16_planner")
    module.__file__ = str(PLANNER)
    source = PLANNER.read_text(encoding="utf8")

    old = sys.path[:]
    try:
        exec(compile(source,
                     str(PLANNER), "exec"), vars(module))
    finally:
        sys.path[:] = old
    layout = dict(COMBINE_BASE=32 << 20, INBOX_BASE=34 << 20, SLOTS=75)
    functions(INBOX, {"b8_workspace_layout"}, layout)
    geometry = layout["b8_workspace_layout"](16)
    geometry["end"] = geometry.pop("stage_bytes")
    module.ep16_layout = geometry

    require(all(geometry[k]==v for k,v in module.b8_layout(16).items()), "layout mismatch")
    return module


def runtime_checks(p, problem, capture, audit):
    # Execute the actual fused branch of audit_export, retaining the exact
    # source/target sets to recheck on BEFORE counters for each candidate.
    fixture = dict(__name__="ep16_fixture", __file__=str(FIXTURE))
    exec(compile(FIXTURE.read_bytes(), str(FIXTURE), "exec"), fixture)
    stage_checks = []

    def record(queues, counters, checks):
        stage_checks.extend(checks)
        return p.physical_order(queues, counters, checks)

    env = dict(vars(p), physical_order=record, verify_execution=fixture["verify_execution"],
               synchronization_graph=fixture["synchronization_graph"],
               NAMES=tuple("glm53_b8_"+x for x in ("routes","send","receive","receive_copy","combine")),
               FAST_COMBINE="glm53_b8_combine_fast", FUSED_RECEIVE="glm53_b8_receive_fused")
    functions(TRANSPORT, {"_audit_b8_candidate", "_fast_combine_tiles", "expected_b8_transport"}, env)
    direct = any(x.get("direct_stage") for x in problem.ops)
    proof = env["_audit_b8_candidate"](problem.graph, capture, 75, True, direct, ranks=16)
    require(stage_checks and all(audit[k] == v for k, v in proof.items()), "runtime audit differs")
    return stage_checks


def read_ranks(directory):
    ranks = {}
    for path in directory.glob("dspark-w8-rank*-*/capture.json"):
        c = json.loads(path.read_bytes())
        r = c["rank"]
        require(type(r) is int and r not in ranks and path.parent.name.startswith(f"dspark-w8-rank{r}-"),
                "duplicate or inconsistent rank")
        ranks[r] = path, c
    require(set(ranks) == set(range(16)), "need ranks 0..15")
    receipts = []
    pids = set()
    for rank in range(16):
        path, c = ranks[rank]
        receipt = c["native_prepare"]
        native, = (path.parent / "native-prepare").glob("prepared-static-sync-*.json")
        data = native.read_bytes()
        require(c["owner"] is None and digest(data) == receipt["sha256"]
                and native.name == receipt["path"].split("/")[-1], f"rank {rank} prepare SHA or owner")
        audit = json.loads((path.parent/"audit.json").read_bytes())
        # All fields except PID and revision must match, including counters and execution tasks.
        pid = c["pid"]
        require(type(pid) is int and pid>0 and (rank//8,pid) not in pids, "prepare PID")
        pids.add((rank//8,pid))
        require(native.name == f"prepared-static-sync-{pid}-{receipt['graph_id']}-{receipt['revision']}.json", "prepare name")
        normalized = data
        for field,value in (("prepare_pid",pid),("prepare_revision",receipt["revision"])):
            pattern = rb'"'+field.encode()+rb'"\s*:\s*'+str(value).encode()+rb'(?=\s*[,}])'
            normalized,count = re.subn(pattern,field.encode(),normalized)
            require(count==1,field)
        canonical = digest(normalized)
        if not rank:
            identity = canonical
            graph = json.loads(data)
            original = c
            proof = audit
        require(canonical == identity and receipt["graph_id"] == graph["graph_id"]
                and receipt["revision"] > 0
                and c["ops"] == original["ops"] and audit == proof, f"rank {rank} graph differs")
        require(all(c["workspace_proof"]["workspace"].get(k)==v for k,v in (("ranks",16),("experts",112))), "workspace")
        for field in ("builder_sha256", "artifacts"):
            require(c["workspace_proof"][field] == original["workspace_proof"][field], field)
        receipts.append(dict(rank=rank, host=("npu-124","npu-118")[rank//8],
                             native_sha256=digest(data), capture_sha256=digest(path.read_bytes()),
                             quotient_sha256=canonical, epoch=c["bindings"][0]["epoch_address"]))
    return graph, [ranks[r][1] for r in range(16)], proof, receipts


def metadata(p, ops, reference, counts):
    """Align by registered name and occurrence, not numeric EP8 op IDs."""

    buckets = defaultdict(deque)
    for i, row in enumerate(reference):
        buckets[row["op"]].append(i)
    mapped, indices = [], []
    aliases = {"matmulA5_f32_bf16": p.K2_SPLIT, "moe_gating_topk": p.K2_REDUCE}
    shards = {counts[x["op_id"]] for x in ops if x["op"] == p.K2_SPLIT}
    require(not shards or shards in ({16}, {32}), "unknown split-K geometry")
    require(sum(op["op"]==p.K2_SPLIT for op in ops) in (0,75), "mixed router")
    for op in ops:
        name, i = op["op"], op["op_id"]
        key = aliases.get(name, name)
        require(buckets[key], f"no audited kernel mapping for {name} at {i}")
        idx = buckets[key].popleft()
        row = deepcopy(reference[idx])
        row.update(op_id=i, op=name, layer=row["layer"].replace("e56_moe_slot","e112_moe_slot"))
        if name in aliases:
            row["kernel"] = "tiled_matmulA5_f32_bf16" if key==p.K2_SPLIT else name
        if key == p.K2_SPLIT:
            row["inputs"][1][0] = [112,6144]
            row["outputs"][0] = [[counts[i],8,128] if shards else [8,112], "torch.float32"]
        if key == p.K2_REDUCE:
            row["inputs"][0][0] = [next(iter(shards)),8,128] if shards else [8,112]
            row["inputs"][1][0] = [112]
            if not shards:
                row["inputs"].append([[8,112],"torch.float32"])
                row["outputs"].append([[8,112],"torch.float32"])
        if name.startswith("glm53_b8_"):
            for item in row["inputs"] + row["outputs"]:
                item[0] = {(56,):[112], (56,8):[112,16], (8,8):[16,8]}.get(tuple(item[0]),item[0])
        mapped.append(row)
        indices.append(idx)
    return mapped, indices


def bind(directory, ref):

    graph, captures, audit, receipts = read_ranks(directory)
    p = planner()
    counts = Counter(n["op_id"] for n in graph["nodes"])
    ops, = captures[0]["ops"]
    mapping, indices = metadata(p, ops, ref.bundle.origin, counts)
    bound = p.bind_op_map(ops,mapping,True,True)
    for op,physical in zip(bound,p.physical_roles(ops),strict=True):
        for key in ("shared_gate_up","shared_down","kda_role"):
            if key in physical:
                require(op.get(key)==physical[key], f"physical role mismatch {key}")
    q = p.Problem(graph, bound, captures[0], ranks=16)
    p.check_execution_tasks(q)
    for cap, receipt in zip(captures, receipts):
        _, _, binding = p.transport_contract(q.ops,q.by_op,q.nodes,q.lanes,cap,ranks=16)
        require(binding == q.bindings, "rank transport mismatch")
        receipt["transfer"] = "PASS"
    checks = runtime_checks(p,q,captures[0],audit)
    direct, stages = p.direct_stage_checks(q.ops,q.by_op,q.nodes,q.lanes,fused=True,ranks=16)
    q.ep_checks = checks + direct
    q.evidence = dict(ranks=receipts, audit=audit, direct=stages, layout=p.ep16_layout,
                      source_sha256={f.name:digest(f.read_bytes()) for f in
                                     (PLANNER,TRANSPORT,INBOX,HEADER,FIXTURE,SOURCE/"overlay/glm53_mk_ep.py")})
    return p,q,mapping,indices


def certify(p,q,lanes):
    raw = p.render_plan(q,lanes).encode("ascii")
    header, offsets, tiles = raw.decode("ascii").splitlines()
    fp = p.queue_fingerprint(q.graph,len(q.ops))
    require(header == f"GLM53_10T_OWNER_QUEUES_V1 {len(q.ops)} {len(q.nodes)} {q.cube} {fp}", "header")
    a,b = list(map(int,offsets.split())), list(map(int,tiles.split()))
    require(len(a)==97 and a[0]==0 and a[-1]==len(b)==len(q.graph["queue_tiles"])
            and a==sorted(a), "delimiters")
    parsed = [b[x:y] for x,y in zip(a,a[1:])]
    require(parsed == list(map(list,lanes)) and p.lanes_of(parsed,len(q.nodes))==q.lanes, "owners")
    audit = q.validate(parsed)
    require(len(audit)==6 and set(audit.values())=={"PASS"}, "incomplete validation")
    priority = p.wave7_lane_priority(q,parsed)
    require(not p.physical_order(parsed,q.before,q.ep_checks), "missing physical path")
    return raw,dict(sha256=digest(raw), fingerprint=fp, validation=audit, wave7=priority,
                    physical_checks=len(q.ep_checks), symmetric_ranks=len(q.evidence["ranks"]),
                    communication_groups=len(q.wait_graph.comm_groups), status="STATIC_VALID")



