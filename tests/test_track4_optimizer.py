"""Track 4 graph invariants and audited integration receipts."""
import json
from pathlib import Path
import sys
import unittest
from dataclasses import replace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mk_sim.track4 import certification, critical, evidence, moves, problem, regions, robustness, search
from mk_sim.v6 import evidence as ev, engine, frontends
from mk_sim.v6.cost_model import BOUNDARY, FrozenParams, PhysicalParams, TileCost
from mk_sim.v6.ir import CSR, GraphIR, ImplementationSpec, OpSpec, SchedulePlan, MemoryAccess


def receipt(name):
    return json.loads((evidence.OUT / (name+".json")).read_bytes())


def fork():
    impl = ImplementationSpec("fork",1,1,1,1,1,"test",1,(0,0),(),"body",1)
    ops = tuple(OpSpec("vector",str(i),None,(),(),"ND",(1,"AIV"),str(i),"test","",0) for i in range(5))
    plan = SchedulePlan("fork",((),(0,1,2,4),(3,)),1,"given")
    g = GraphIR(impl,"fork",ops,(0,1,2,3,4,-1),(0,0,0,0,0,-1),
                CSR.from_rows([(1,2),(4,),(5,),(4,),(),(3,)]),frozenset({(5,3)}),plan,plan,
                memory_accesses={2:(MemoryAccess(("x",),0,1,"read"),)})
    p = FrozenParams(PhysicalParams(),{}, {}, {"wake_per_lane_us":.03},BOUNDARY)
    costs = tuple(TileCost(t,0,1e6,0,"test") for t in (1,7,1,10,1))
    return g,p,costs


class Track4Unit(unittest.TestCase):
    def test_v6_binding_unchanged(self):
        self.assertEqual(ev.simulator_sha256(),evidence.SOURCE)
        self.assertEqual(ev.unseal(evidence.PARAMS)[1],evidence.PAYLOAD)

    def test_frozen_archives_read_only(self):
        for path in (ev.ARCHIVE,ev.RESULTS,ev.EXP118,ev.DS7,ev.ROOT/"simulator/llm-sim"):
            with self.assertRaises(PermissionError):
                evidence.destination(path,"test.json")
        with self.assertRaises(PermissionError):
            evidence.destination(evidence.OUT,"../bad.json")

    def test_discovery_input_isolation(self):
        for stage in ("discover","certify","robustness","what-if"):
            audit = evidence.ProcessReadAudit(stage)
            try:
                for p in (ev.RESULTS/"optimization.json",ev.RESULTS/"holdout_score.json",
                          ev.LIVE_ABBA/"abba_summary.json", ev.EXP118/"p9b_4arm_compact.tgz",
                          ev.EXP118/"p9b_4arm_compact/a",ev.EXP118/"pulled-45l/foo.csv",
                          ev.M0_BODY_SUMMARY, ev.G0/"raw_profile.data"):
                    with self.assertRaises(PermissionError):
                        audit._event("open",(str(p),"rb",0))
                with self.assertRaises(PermissionError):
                    audit._event("mk_sim.v6.archive_member",(str(next(iter(evidence.TARS))),"timing.csv"))
                if stage!="certify":
                    with self.assertRaises(PermissionError):
                        audit._event("open",(str(ev.TRACK1_FILES[-1]),"r",0))
                audit._event("open",(str(evidence.PARAMS),"rb",0))
            finally:
                self.assertTrue(audit.finish()["blocked_read_attempts"])

    def test_owner_and_mix_invariance(self):
        g = frontends.k14_isolated_chain()
        q = g.given_plan
        bad = replace(q,lanes=(q.lanes[1],q.lanes[0])+q.lanes[2:])
        with self.assertRaises(ValueError):
            certification.invariants(g,bad,set())
        self.assertEqual(moves.PushBack(1,1,2).apply(fork()[0].given_plan).lanes[1],(0,2,1,4))

    def test_comm_order_invariance(self):
        g,_,_ = fork()
        with self.assertRaisesRegex(ValueError,"communication"):
            certification.invariants(g,moves.AdjacentExchange(1,1).apply(g.given_plan),{1,2})

    def test_alternate_path_rejection(self):
        g,_,_ = fork()
        g = replace(g,successors=CSR.from_rows([(1,),(5,),(3,),(4,),(),(2,)]),counter_wakes=frozenset())
        with self.assertRaisesRegex(ValueError,"cycle"):
            engine.compile_schedule(g,moves.AdjacentExchange(1,1).apply(g.given_plan))

    def test_contracted_waitgraph_cycle(self):
        planner = frontends.planner()
        edges = [set(),set()]
        planner.add_lane_order(edges,((0,1),(2,3)),[0,1,1,0])
        with self.assertRaises(ValueError):
            planner.wait_order(edges)

    def test_critical_slack(self):
        g,p,c = fork()
        for level in ("L0","L1"):
            r = critical.analyze(g,g.given_plan,p,c,level)
            self.assertAlmostEqual(r.earliest[3]-r.earliest[2],1+p.physical.notify_us+.53,places=4)
            self.assertEqual(r.slack[4],0)
            self.assertAlmostEqual(r.slack[2],0,places=6)
            self.assertGreater(r.slack[3]+r.edge_counts["counter"],0)

    def test_regional_projection(self):
        g,p,c = fork()
        r = regions.extract(g,g.given_plan,c,1,3)
        self.assertEqual(r.graph.tile_op,(0,1,2,-1))
        self.assertEqual(r.graph.counter_wakes,{(3,2)})
        self.assertEqual(r.graph.memory_accesses[1],g.memory_accesses[2])
        trial = moves.AdjacentExchange(1,0).apply(r.graph.given_plan)
        self.assertEqual(r.project(g.given_plan,trial).lanes[1],(0,2,1,4))
        self.assertGreater(r.score(trial,p),0)

    def test_automatic_branch_discovery(self):
        g,p,c = fork()
        plan,rows = search.generic_search(g,p,c)
        self.assertEqual(plan.lanes[1],(0,2,1,4))
        self.assertLess(rows[0]["delta_us"],-6)
        self.assertEqual(g.given_plan.lanes[1],(0,1,2,4))

    def test_paired_perturbations(self):
        rows = list(robustness.cases(42))
        self.assertEqual(rows,list(robustness.cases(42)))
        self.assertEqual(len(rows),54)
        for key in robustness.FACTORS:
            self.assertEqual({round((f[key]-.8)*80-.5) for t,f in rows if t=="R1"},set(range(32)))
        cost = TileCost(2,10,1,1,"test",write_bytes=6)
        new = robustness.scale(cost,1.2)
        self.assertEqual((new.compute_us,new.miss_bytes,new.write_bytes),(2.4,10,6))

    def test_deterministic_search(self):
        self.assertEqual(search.generic_search(*fork()),search.generic_search(*fork()))

    def test_counterfactual_never_exports(self):
        with self.assertRaises(PermissionError):
            evidence.Writer(stage="what-if").write("forbidden.plan",b"x")
        self.assertFalse(list((evidence.OUT/"what_if").rglob("*.plan")))


class Track4Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        audit = evidence.ProcessReadAudit("discover")
        try:
            cls.ctx = problem.load()
        finally:
            audit.finish()
        cls.results = receipt("candidates")
        cls.coverage = receipt("search_coverage")

    def test_original_plan_roundtrip(self):
        ctx = self.ctx
        raw = ctx.render(ctx.graph.given_plan)
        self.assertEqual(raw,ctx.bundle.plan)
        self.assertEqual(ev.digest(raw),evidence.PLAN)

    def test_baseline_simulation(self):
        r = receipt("baseline")
        self.assertAlmostEqual(r["L0_ms"],24.519252,places=6)
        self.assertAlmostEqual(r["L1_ms"],24.910181,places=6)
        self.assertAlmostEqual(r["coupled_ms"],24.9571595,places=7)
        self.assertAlmostEqual(self.ctx.run(self.ctx.graph.given_plan).rank_ms[0],r["L1_ms"],places=10)

    def test_c8_initial_swap(self):
        r = self.results["initial"]
        self.assertEqual(r["changed_positions"],38)
        self.assertAlmostEqual(r["L1_delta_us"],-67.180,places=3)

    def test_c8_small_candidate(self):
        r = self.results["small"]
        self.assertEqual(r["changed_positions"],60)
        self.assertAlmostEqual(r["L1_delta_us"],-92.413,places=3)
        self.assertEqual(ev.digest((evidence.OUT/"candidate_track4_small.plan").read_bytes()),search.HASHES["small"])

    def test_c8_reference_search(self):
        self.assertEqual(self.coverage["regional_trials"],5415)
        rr = self.coverage["reference_regions"]
        self.assertEqual(len(rr),19)
        self.assertAlmostEqual(sum(x["delta_us"] for x in rr),self.results["c8"]["L1_delta_us"],places=7)
        self.assertEqual(self.results["c8"]["changed_positions"],746)
        self.assertEqual(self.results["c8"]["plan_sha256"],search.HASHES["c8"])
        self.assertEqual(self.coverage["generic_before_cross_sha256"],search.HASHES["c8"])

    def test_k16_cross_region_discovery(self):
        for key in ("cross_region","generic_cross_region"):
            x, = self.coverage[key]
            self.assertEqual(x["ops"],[973,972])
            self.assertEqual(x["exchanges"],[[34,1,50],[50,9,2],[82,25,34]])
            self.assertAlmostEqual(x["delta_us"],-5.387502,places=6)

    def test_combined_candidate(self):
        plan = self.ctx.graph.given_plan
        lanes = list(map(list,plan.lanes))
        diff = receipt("candidate_track4_best.diff")
        self.assertEqual(len(diff),752)
        for d in diff:
            row = lanes[d["lane"]]
            self.assertEqual(row[d["position"]],d["before"])
            row[d["position"]] = d["after"]
        trial = replace(plan,lanes=tuple(map(tuple,lanes)))
        certification.invariants(self.ctx.graph,trial,self.ctx.planner_problem.comm)
        raw = (evidence.OUT/"candidate_track4_best.plan").read_bytes()
        self.assertEqual(raw,self.ctx.render(trial))
        self.assertEqual(len(raw),461490)
        self.assertEqual(ev.digest(raw),search.HASHES["best"])
        self.assertAlmostEqual(self.ctx.run(trial).rank_ms[0],24.784569250599606,places=9)
        self.assertEqual(self.results["generic"]["plan_sha256"],ev.digest(raw))

    def test_rank_certification(self):
        for k in ("small","best"):
            row = receipt("certification")[k]
            self.assertEqual(row["status"],"STATIC_VALID")
            self.assertEqual([r["rank"] for r in row["ranks"]],list(range(8)))
            for r in row["ranks"]:
                self.assertEqual(len(r["audit"]),6)
                self.assertEqual(set(r["audit"].values()),{"PASS"})
                self.assertEqual((r["physical_order"],r["transport"]),("PASS","PASS"))
                self.assertEqual(r["direct_stage_checks"],293)
                self.assertTrue(r["wave7_lane_priority"])
            self.assertEqual(row["env"]["MK_GLM53_10T_OWNER_QUEUE_SHA256"],search.HASHES[k])

    def test_track1_reorder_guard(self):
        for k in ("small","best"):
            guard = receipt("certification")[k]["rank_contract"]
            self.assertEqual((guard["tier"],guard["status"]),("A_partition","PASS"))
            self.assertEqual(guard["candidate_plan_sha256"],search.HASHES[k])
            self.assertGreater(guard["residual_ms"],0)

    def test_k17_identity_retile(self):
        cases = receipt("what_if/k17_retile")["cases"]
        self.assertEqual(cases["55"]["delta_us"],0)
        for n in ("55","32","64"):
            self.assertEqual(len(cases[n]["widths"]),int(n))
            self.assertEqual(sum(cases[n]["widths"]),19360)
            self.assertTrue(all(w%16==0 for w in cases[n]["widths"]))

    def test_fusion_byte_conservation(self):
        rows = receipt("what_if/kda_fbgb_fusion")["cases"]
        self.assertEqual([r["factor"] for r in rows],[1,1.5,2])
        for row in rows:
            self.assertEqual((row["pairs"],row["read_delta_bytes"],row["write_delta_bytes"]),(59,0,0))
            self.assertLess(row["delta_us"],0)

    def test_coupled_windows(self):
        for name,row in receipt("coupled_predictions").items():
            self.assertEqual([w["step"] for w in row["windows"]],[8,12,16,20])
            for w in row["windows"]:
                self.assertEqual(len(w["candidate_rank_ms"]),8)
                self.assertEqual(len(w["baseline_rank_ms"]),8)
                self.assertAlmostEqual(w["delta_us"],1000*(max(w["candidate_rank_ms"])-max(w["baseline_rank_ms"])))
                self.assertAlmostEqual(w["delta_us"],self.results[name]["L1_delta_us"],places=5)
        r = receipt("robustness")
        self.assertEqual(r["R0"]["count"],22)
        self.assertEqual(r["R1"]["count"],32)
        self.assertEqual(len(r["R2"]),2)
        self.assertGreaterEqual(r["R0"]["worst_retention"],.72)
        self.assertFalse(receipt("MANIFEST")["SILICON_VERIFIED"])


if __name__=="__main__":
    unittest.main()
