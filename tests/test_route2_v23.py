"""T9A is an in-sample diagnostic. Only the blind campaign can promote a model."""
import hashlib
import json
import os
from pathlib import Path
import unittest

from mk_sim.a5_theory_v8 import measured_envelope as evidence
from mk_sim.route2 import counters as c, native_l1_bridge as abi, p9b_t9a as t
from mk_sim.track4 import robustness

PACK = t.OUT.parent / "p0p1_v23_blind_ready"
POL = dict(t.POL, G10=c.Policy(12,17,65,8), G1=c.Policy(16,16,65,8), G2=c.Policy(16,16,40,12))
CASES = t.ARMS + [(t.NEW, p) for p in ("G10","G1","G2")]


def endpoint(graph, starts, ends):
    # Compare before the lossy us -> ms -> us round trip.
    return max(ends[u] for u,i in enumerate(graph.tile_op) if i == len(graph.ops)-1) - min(
        starts[u] for u,i in enumerate(graph.tile_op) if i == 0)


def replay(args):
    index, model, window = args
    q, policy = CASES[index]
    ctx, plans = _fixture
    plan = plans[q]
    graph = ctx.graph
    applied = dict(ctx.bundle.applied, queue_tiles=[u for row in plan.lanes for u in row])
    sched = t.engine.compile_schedule(graph, plan)
    if model == "v23":
        lowered = c.lower_graph_deltas(applied, POL[policy], line_bytes=64)
        sched, costs, edges = c.apply_to_schedule_and_costs(graph,sched,ctx.costs,ctx.params,lowered)
    else:
        from unittest.mock import patch
        with patch.dict(t.POL,POL):
            ctx.geometry = {policy:t.geometry(applied,policy)}
        sched, costs, edges = t.bind(ctx,plan,policy,"v6"), ctx.costs, None
    w = ctx.params.provenance["G1_route_windows"][window] if window >= 0 else None
    packed = abi.pack(graph,plan,ctx.params,costs,w,schedule=sched,edge_wake_us=edges)
    handle = abi.PreparedNative(packed,graph,sched,physics=model)
    errors = {}
    def check(name, actual, expected):
        errors[name] = max(abs(x-y) for x,y in zip(actual,expected,strict=True))
    try:
        if w is not None:
            timelines,_ = t.engine._coupled_timelines(graph,sched,costs,ctx.params,w)
            ref = [endpoint(graph,*row[0][:2]) for row in timelines]
            check("coupled",handle.eval_coupled_batch([handle]),ref)
        else:
            def single(cost):
                result = ctx.run(plan,schedule=sched,costs=cost)
                return endpoint(graph,result.body_start_us,result.body_end_us)
            ref = [single(costs)]
            check("uncoupled",packed.run_v23() if edges is not None else packed.run(),ref)
            if edges is not None:
                handle.update_edges_v23(packed,[-1.]*len(edges))
                if handle.eval_coupled_batch([handle]) == ref:
                    raise AssertionError("edge update ineffective")
                handle.update_edges_v23(packed)
                check("update_edges_v23",handle.eval_coupled_batch([handle]),ref)
            cases = list(robustness.cases(42))

            stress = []
            for _,factors in cases:
                perturbed = robustness.perturb(ctx,factors)
                if edges is not None:
                    _,perturbed,_ = c.apply_to_schedule_and_costs(graph,sched,perturbed,ctx.params,lowered)
                stress.append(single(perturbed))
            check("stress",handle.eval_stress_batch(cases),stress)
        return dict(index=index,model=model,window=window,python_us=ref,errors_us=errors)
    finally:
        handle.close()


class Route23(unittest.TestCase):
    def test_frozen(self):
        root = t.ROOT
        manifest = root/"dev_docs/megakernel-performance-model/self-evolving-harness-staging/frozen_simulator.sha256"
        rows = manifest.read_text().splitlines()
        self.assertEqual(len(set(rows)),90)
        for line in rows:
            h,path = line.split("  ")
            self.assertEqual(hashlib.sha256((root/path).read_bytes()).hexdigest(),h,path)

    def test_layout(self):
        model = c.CounterPhysicsV23()
        with self.assertRaises(TypeError):
            model.bucket_for()
        for size,name in [(8,None),(64,"packed"),(4,"compact_cacheline")]:
            with self.assertRaises(ValueError):
                model.wake_us(32,line_bytes=size,layout=name)
        rows = c.cohorts(tuple(evidence.receipts())[1],
                         evidence.counter_extension(evidence.t7_receipts()["t7b_countercap_ext.json"]))
        for p,w,values in rows:
            for cap in values:
                self.assertLess(abs(model.predict(p,w,cap,line_bytes=4) -
                                    c.CounterPhysicsV22().predict(p,w,cap)),1e-12)
        self.assertEqual(model.channel_terms_us(64,32,1,32,line_bytes=64)[1:],(0,0))
        wake,pub,wave = model.channel_terms_us(32,32,4,8,line_bytes=64)
        self.assertAlmostEqual(wake,.272)
        self.assertAlmostEqual(pub,.566)
        self.assertAlmostEqual(wave,.036)

    def test_anchor_guard(self):
        ctx = t.problem.load()
        plan = ctx.graph.given_plan
        sched = t.engine.compile_schedule(ctx.graph,plan)
        anchor = c.CounterPhysicsV23(c.COMPACT_64B_V23_G0_ANCHOR)
        low = anchor.lower_graph_deltas(ctx.bundle.applied,POL["OFF"],line_bytes=64)
        s,costs,_ = c.apply_to_schedule_and_costs(ctx.graph,sched,ctx.costs,ctx.params,low)
        self.assertLess(abs(ctx.run(plan,schedule=sched).rank_ms[0] -
                            ctx.run(plan,schedule=s,costs=costs).rank_ms[0])*1000,1e-12)
        guard = c.GuardedPolicy(POL["NoS-12"])
        low = c.lower_graph_deltas(ctx.bundle.applied,guard,line_bytes=64)
        self.assertFalse(any(p>=32 and w<=32 and g>2 for p,w,g in low.groups.values()))

    def test_diagnostic(self):
        from statistics import median, mean
        measured = json.loads((t.OUT.parent/"t9a_p9b_live/t9a_live_summary.json").read_bytes())["arms"]
        report = json.loads(Path(getattr(self,"fresh",PACK/"linux_v23_parity.json")).read_bytes())
        self.assertLess(report["max_error_us"],1e-12)
        y = [measured[str(i)]["us"]["median"] for i in range(8)]
        x = []
        for i in range(8):
            self.assertEqual(tuple(report["cases"][i]),t.ARMS[i])
            def times(model):
                rows = sorted((r["window"],max(r["python_us"])) for r in report["rows"]
                              if r["index"] == i and r["model"] == model)
                self.assertEqual([k for k,v in rows],[-1,0,1,2,3])
                return [v for k,v in rows]
            base,diag = times("frozen_v6"),times("v23")
            coupled = median(base[1:])
            self.assertAlmostEqual(coupled,1000*t.read(f"{i}_v6.json")["critical_ms"],places=8)
            # Isolate the counter change with the frozen v6 coupling correction.
            x.append(diag[0] + coupled - base[0])
        errors = [a-b for a,b in zip(x,y)]
        self.assertAlmostEqual(mean(map(abs,errors)),30.13,delta=.01)
        self.assertAlmostEqual(mean(abs(e-errors[0]) for e in errors[1:]),35.28,delta=.01)
        self.assertAlmostEqual(mean(abs(errors[i]-errors[1 if i<5 else 2])
                                    for i in range(3,8)),11.27,delta=.01)
        self.assertLess(x[5],x[7])
        self.assertLess(x[7],x[6])
        from itertools import combinations
        from math import sqrt
        pairs = [(x[i]-x[j],y[i]-y[j]) for i,j in combinations(range(8),2)]
        tau = sum((a*b>0)-(a*b<0) for a,b in pairs)/sqrt(
            sum(a!=0 for a,b in pairs)*sum(b!=0 for a,b in pairs))
        self.assertGreaterEqual(tau,.90)

    @unittest.skipUnless(abi.LIBRARY.exists(),"Linux native sign-off")
    def test_native(self):
        import multiprocessing
        global _fixture
        ctx = t.problem.load()
        _fixture = ctx,t.queues(ctx)
        jobs = [(i,m,w) for i in range(len(CASES)) for m in ("frozen_v6","v23")
                for w in range(-1,4)]
        with multiprocessing.get_context("fork").Pool(int(os.environ.get("ROUTE2_JOBS","2"))) as pool:
            rows = pool.map(replay,jobs,chunksize=1)
        worst = max(v for row in rows for v in row["errors_us"].values())
        if "ROUTE2_REPORT" in os.environ:
            Path(os.environ["ROUTE2_REPORT"]).write_text(json.dumps(dict(
                library_sha256=hashlib.sha256(abi.LIBRARY.read_bytes()).hexdigest(),
                architecture=__import__("platform").machine(),
                compiler=__import__("subprocess").check_output(["g++","-dumpfullversion"],text=True).strip(),
                stress_count=len(list(robustness.cases(42))),stress_seed=42,
                cases=CASES,max_error_us=worst,rows=rows),indent=2)+"\n")
            self.fresh = os.environ["ROUTE2_REPORT"]
            self.test_diagnostic()
        self.assertLess(worst,1e-12,[(r["index"],r["model"],r["window"],r["errors_us"])
                                   for r in rows if max(r["errors_us"].values())>=1e-12][:8])
