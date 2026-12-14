import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mk_sim.route2 import capabilities as hw, comm, counters, fast_eval
from mk_sim.track4 import problem, evidence, robustness
from mk_sim.v6 import engine


class Physics(unittest.TestCase):
    def test_manifest(self):
        m = hw.HardwareCapabilityManifest()
        self.assertEqual((m.aic,m.aiv,m.usable_ub_bytes),(32,64,221184))
        self.assertEqual(m.validate_storage_plan(204288)["headroom_B"]["UB"],16896)
        self.assertTrue(hw.validate_storage_plan(221184,524288,128<<20)["valid"])
        self.assertFalse(hw.validate_storage_plan(221185)["valid"])
        self.assertTrue(hw.validate_storage_plan(248<<10,dcache_kib=0)["valid"])
        self.assertFalse(hw.validate_storage_plan(256<<10,dcache_kib=0)["valid"])
        self.assertFalse(hw.validate_storage_plan(l1_bytes=524289)["valid"])
        self.assertEqual(hw.numerical_contract.__required_keys__,{"acc_dtype","rounding_boundaries","residual_order"})

    def test_invalid_storage(self):
        with self.assertRaises(ValueError):
            hw.validate_storage_plan(-1)
        with self.assertRaises(ValueError):
            hw.validate_storage_plan(dcache_kib=-1)

    def test_cap11(self):
        delta = counters.cap11()
        self.assertEqual(delta["extra"],9920+7456)
        self.assertLess(delta["without_publication_us"],0)
        self.assertAlmostEqual(float(delta["delta_us"]),256.174)

    def test_qwen_cap4_crossover(self):
        def evaluate(cap, cost):
            return counters.charge(counters.CounterCap(cap).split(9,[0],range(32)),cost,1)
        a,b = evaluate(32,1),evaluate(4,1)
        self.assertEqual((a["max_w"],b["max_w"],b["notifications"]),(32,4,8))
        self.assertGreater(a["total_us"],b["total_us"])
        self.assertLess(evaluate(32,5)["total_us"],evaluate(4,5)["total_us"])

    def test_identical_producers_stay_split(self):
        graph = SimpleNamespace(tile_op=range(6),counter_wakes=[(2,4),(3,5)],
                                successors=[[2,3],[2,3],[4],[5],[],[]])
        plan = SimpleNamespace(lanes=[[0,1],[4],[5]],owners=lambda n:[[0],[0],[],[],[1],[2]])
        groups = list(counters.physical_groups(graph,plan,counters.CounterCap(4)))
        self.assertEqual([g.physical_id for g in groups],[(2,0),(3,0)])
        self.assertEqual(counters.charge(groups,1,2,3)["contention_us"],6)
        with self.assertRaises(ValueError):
            counters.charge(groups*2,1,2)

    def test_asymmetric_geometry(self):
        for src in (0,12):
            tasks = comm.graph(src,list(range(16)),24)
            self.assertEqual(sum(t.is_remote for t in tasks),16)
            for dst in range(16):
                peer = [t for t in tasks if t.dst==dst]
                self.assertEqual(sum(t.payload_bytes for t in peer),dst)
                self.assertEqual(len(peer),1+(src//8!=dst//8))
                self.assertEqual(peer[0].handshake_cost,.15*len(peer))

    def test_c32_c64_historical_order(self):
        fit = json.loads((evidence.ev.ROOT/"outputs/mk-sim-ep16-20261212/pass2_fit.json").read_bytes())["fit"]
        self.assertLess(fit["full32"],fit["pass2"])  # historical fitted proxy
        durations = [comm.evaluate(comm.graph(0,[12288]*16,n))["drain_us"] for n in (32,64)]
        self.assertLess(*durations)

    def test_live_tickets(self):
        rates = comm.Calibration().updated(quiet_us=2)
        rows = {k:comm.ticket(k,3,[0]*16,rates) for k in comm.TICKETS}
        self.assertEqual([x["aiv"] for x in rows.values()],[32,32,24,24])
        self.assertEqual(rows["C24 ubcoalesce"]["drain_us"],rows["C24 coalesce-fastquiet"]["drain_us"])
        with self.assertRaises(ValueError):
            comm.graph(0,[0]*16,31)


class P9B(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = problem.load()
        cls.plan = fast_eval.candidate(cls.ctx,evidence.OUT/"candidate_track4_best.plan")
        cls.pair = [fast_eval.Prepared(cls.ctx,p) for p in (cls.ctx.graph.given_plan,cls.plan)]

    def test_quotient(self):
        proof = fast_eval.quotient(self.ctx,self.plan)
        self.assertEqual(proof["hashes"],[self.pair[1].digest]*8)
        self.assertEqual(self.pair[0].digest,evidence.PLAN)
        self.assertEqual(len(proof["audit"]),6)

    def test_single_and_parallel(self):
        for s in self.pair:
            self.assertLess(abs(s.single()-self.ctx.run(s.plan).rank_ms[0])*1000,1e-6)
        cases = list(robustness.cases(91,1))
        rows = fast_eval.parallel_stress(self.pair,[cases[0],cases[-1]],2)
        self.assertEqual([r["tier"] for r in rows],["R0","R1"])
        for row in rows:
            costs = robustness.perturb(self.ctx,row["factors"])
            for s,k in zip(self.pair,("baseline_ms","candidate_ms")):
                self.assertEqual(row[k],self.ctx.run(s.plan,costs=costs,schedule=s.schedule).rank_ms[0])

    def test_rw_phase(self):
        c = self.ctx
        self.assertTrue(joint.rw_phase_gate(c.graph,c.costs,HW.l2_bytes)["enabled"])
        state = inc.IncrementalL0(c.graph,c.graph.given_plan,c.params,c.costs)
        self.assertGreater(joint.rw_phase_move(state,c.costs,HW.l2_bytes)["exposure_reduction_B"],0)
        ref = c.run(state.plan(),"L0")
        self.assertEqual(state.finish,ref.finish_us)
        self.assertIsNone(joint.rw_phase_move(state,c.costs,HW.l2_bytes,bypass=range(len(c.graph.tile_op))))

    def test_native_applied(self):
        ctx = self.ctx
        obj = ir.PhysicalIR.native(ctx.bundle.applied,ctx.params,declarations(ctx.graph),HW,
                                  costs=ctx.costs,origin=ctx.bundle.origin,implementation=ctx.graph.impl)
        self.assertEqual(obj.graph.given_plan.lanes,ctx.graph.given_plan.lanes)
        self.assertEqual(obj.graph.tile_op,ctx.graph.tile_op)

    def test_incremental_native(self):
        ctx = self.ctx
        result = inc.differential(ctx.graph,ctx.graph.given_plan,ctx.params,ctx.costs,{
            "KDA":lambda a,b:"kda" in a.name and "kda" in b.name,
            "C8":lambda a,b:"_li_" in a.name and a.layer==b.layer,
            "P9-B":lambda a,b:a!=b},limit=1)
        for case in result["cases"].values():
            self.assertLess(case["max_abs_us"],1e-6)

    def test_full_timeline(self):
        state = self.pair[1]
        windows = state.params.provenance["G1_route_windows"][:1]
        ref = engine.simulate_windows(state.graph,self.plan,state.params,windows,
                                      schedule=state.schedule,costs=state.costs)
        fast = state.coupled(windows,latency_only=False)
        for attr in ("windows","rank_ms","body_start_us","body_end_us","finish_us","representative"):
            self.assertEqual(getattr(ref,attr),getattr(fast,attr),attr)
        fallback = abi.latency_us(state.graph,state.plan,state.params,state.costs,windows[0],
                                  schedule=state.schedule,path="absent.so")
        self.assertEqual(tuple(x*1000 for x in ref.rank_ms),fallback)
        packed = abi.pack(state.graph,state.plan,state.params,state.costs,windows[0],schedule=state.schedule)
        nr,n,p,t,offsets,edges,io,stages,strips = packed.arguments()
        self.assertEqual((nr,n,len(t)),(8,89675,8*89675*20))
        self.assertGreater(len(strips),0)
        for rank in range(nr):
            start = rank*n*20
            for u in state.graph.peer_barriers:
                self.assertEqual(t[start+u*20+16],1)
            for u,(peer,copies) in state.graph.b8_return_tiles.items():
                if peer!=rank:
                    self.assertEqual(t[start+u*20+17:start+u*20+19],[peer,copies[rank]])
        if abi.LIBRARY.exists():
            self.assertLess(max(abs(a-b) for a,b in zip(packed.run(),fallback,strict=True)),.01)

from dataclasses import replace
from mk_sim.route2 import incremental_l0 as inc, unified_ir as ir, joint_search as joint
from mk_sim.route2 import native_l1_bridge as abi
from mk_sim.v6.frontends import k14_isolated_chain
from mk_sim.v6.cost_model import FrozenParams

CONTRACT = ir.NumericalContract("float32",("BF16 output",),("attention","MLP"))
HW = hw.HardwareCapabilityManifest()


def declarations(g):
    # Declared scenario reservations for the import test, not kernel measurements.
    return tuple(ir.KernelDescriptor.from_op(o,CONTRACT,ub_bytes=HW.usable_ub_bytes,
                                            l1_bytes=HW.l1_bytes) for o in g.ops)


class Unified(unittest.TestCase):
    def setUp(self):
        self.d = ir.Dimensions(512,1024,8,2,64,4096,1,128,8,2)
        self.catalog = ir.Catalog(HW,CONTRACT)

    def test_contract_rejection(self):
        with self.assertRaises(ValueError):
            ir.NumericalContract("float32",(),("add",))
        with self.assertRaises(ValueError):
            ir.Catalog(HW,None)
        obj = self.catalog.semantic(self.d,ir.Choice())
        for key,value in (("ub_bytes",221185),("l1_bytes",524289),("numerical",None),("role","AIC")):
            bad = replace(obj.descriptors[0],**{key:value})
            with self.assertRaises(ValueError):
                replace(obj,descriptors=(bad,)+obj.descriptors[1:])
        with self.assertRaises(ValueError):
            replace(obj,hw=replace(HW,aic=16))

    def test_semantic_levels(self):
        for family in ("dense","MoE","KDA","C8"):
            cfg = ir.Choice(cap=4,split_k=2,split_s=2,fusion=False)
            obj = self.catalog.semantic(self.d,cfg,family)
            for x,y in zip(obj.features(),self.catalog.screen_inputs(self.d,cfg,family)):
                self.assertAlmostEqual(x,y)
            state = obj.l0()
            ref = engine.simulate(obj.graph,obj.graph.given_plan,obj.params,"L0",costs=obj.costs)
            self.assertAlmostEqual(state.latency_us,ref.rank_ms[0]*1000)
            self.assertGreater(obj.l1().rank_ms[0],0)
            self.assertLessEqual(max(w for row in state.succ for w in row.values()),4)

    def test_native_k14(self):
        g = k14_isolated_chain()
        obj = ir.PhysicalIR.native(g,FrozenParams.from_payload(evidence.frozen()),declarations(g),HW)
        self.assertEqual(obj.l1().read_bytes,8650752)
        self.assertEqual(obj.l0().graph,g)

    def test_cycle_rollback(self):
        g = k14_isolated_chain()
        obj = ir.PhysicalIR.native(g,FrozenParams.from_payload(evidence.frozen()),declarations(g),HW)
        state = obj.l0()
        before = state.plan()
        with self.assertRaises(ValueError):
            state.swap(32,0)
        self.assertEqual(state.plan(),before)
        self.assertEqual(state.finish,obj.l0().finish)

    def test_repeated_swap_changes_earliest_waiter(self):
        g = k14_isolated_chain()
        lanes = list(g.given_plan.lanes)
        lanes[32] += (33,)
        lanes[33] = lanes[33][:1]
        plan = replace(g.given_plan,lanes=tuple(lanes))
        p = FrozenParams.from_payload(evidence.frozen())
        p = replace(p,provenance=dict(p.provenance,wake_per_lane_us=.13))
        costs = engine.tile_costs(g,p)
        state = inc.IncrementalL0(g,plan,p,costs)
        for _ in range(4):
            state.swap(32,1)
            expected = inc.IncrementalL0(g,state.plan(),p,costs)
            self.assertEqual(state.succ,expected.succ)
            self.assertEqual(state.finish,expected.finish)
            self.assertEqual(state.tail,expected.tail)
            self.assertEqual(state.succ[64][state.queues[32][1]],3)
            for u in range(len(g.tile_op)):
                self.assertGreaterEqual(state.slack(u),-1e-9)
                self.assertAlmostEqual(state.latest_start(u),expected.latest_start(u))

    def test_reoptimized_roi(self):
        values = {"a":12,"b":14,"ka":13,"kb":9}
        r = joint.compute_reoptimized_roi(["a","b"],["ka","kb"],values.get)
        self.assertEqual((r["baseline_schedule"],r["optimized_schedule"],r["graph_roi_reopt_us"]),
                         ("a","kb",3))

    def test_risk_and_ridge(self):
        self.assertFalse(joint.paired_risk([4]*5,[1,1,1,1,5])["promote"])
        self.assertTrue(joint.paired_risk([4]*5,[3,3,2,1,3])["promote"])
        r = joint.Ridge(2)
        for _ in range(10):
            r.add([1,0],3)
        self.assertAlmostEqual(r.predict([1,0]),30/11)

    def test_qwen(self):
        data = joint.qwen()["results"]
        self.assertLessEqual(sum(r["evaluations"] for r in data),128)
        for r in data:
            self.assertTrue(all(r["stages"].values()))
            self.assertEqual(r["illegal_ub"],0)
            self.assertFalse(r["rw_phase"]["enabled"])
            self.assertEqual(r["tilings"]["QKV"],[32,144,1])
            self.assertEqual(r["tilings"]["O"],[32,112,1])
            self.assertEqual(r["tilings"]["GateUp"],[32,1184,1])
            self.assertEqual(r["winner"]["choice"]["cap"],4)
            self.assertTrue(any(row["choice"]["split_k"]==2 for row in r["portfolio"]))
            for item in r["roi"].values():
                for domain in ("baseline_domain","optimized_domain"):
                    self.assertEqual(len(set(item[domain])),3)
                self.assertAlmostEqual(item["graph_roi_reopt_us"],item["baseline_us"]-item["optimized_us"])
        self.assertIn("VF",data[0]["tilings"])
        self.assertIn("Split-S",data[1]["tilings"])


class NativePacking(unittest.TestCase):
    def test_k14_abi(self):
        g = k14_isolated_chain()
        params = FrozenParams.from_payload(evidence.frozen())
        costs = engine.tile_costs(g,params)
        plan = g.given_plan
        packed = abi.pack(g,plan,params,costs)
        nr,n,p,t,offsets,edges,io,stages,strips = packed.arguments()
        self.assertEqual((nr,n,len(p),len(t)),(1,72,10,72*20))
        s = engine.compile_schedule(g,plan)
        self.assertEqual(list(offsets),list(s.successors.offsets))
        self.assertEqual(edges[::3],list(s.successors.edges))
        self.assertEqual(edges[1::3],list(s.edge_wake))
        self.assertEqual(sum(io[1::3]),sum(a.nbytes for row in g.memory_accesses.values() for a in row)
                         +sum(max(0,engine.worker_cost(costs,g,u).miss_bytes-
                                  sum(a.nbytes for a in g.memory_accesses.get(u,()) if a.direction=="read"))
                              for u in range(64)))
        self.assertTrue(any(io[i] for i in range(0,len(io),3)))
        self.assertEqual(t[2],engine.worker_cost(costs,g,0).compute_us)
        ref = engine.simulate(g,plan,params,costs=costs).rank_ms[0]*1000
        self.assertAlmostEqual(abi.latency_us(g,plan,params,costs,path="absent.so")[0],ref)
        if abi.LIBRARY.exists():
            self.assertLess(abs(packed.run()[0]-ref),.01)
        packed.tiles = packed.tiles[:-1]
        with self.assertRaises(ValueError):
            packed.arguments()

    def test_optional_paths(self):
        g = k14_isolated_chain()
        params = FrozenParams.from_payload(evidence.frozen())
        costs = list(engine.tile_costs(g,params))
        first = costs[0]
        costs[0] = replace(first,workers=(),sfa_stages=((1,2,3,4),),aiv_net_us=(.1,.2),
                           strip_services=((None,1,2,3),),write_bytes_by_tile=tuple(range(32)))
        payload = abi.pack(g,g.given_plan,params,costs,delays={0:7})
        self.assertEqual(payload.tiles[6:9].tolist(),[2,.1,.2])
        self.assertEqual(payload.tiles[19],7)
        self.assertEqual(payload.tiles[24],1)
        self.assertEqual(payload.stages[:4].tolist(),[1,2,3,4])
        self.assertEqual(payload.strips[:4].tolist(),[0,1,2,3])



class Calibrated(unittest.TestCase):
    def test_counter_grid(self):
        import run_a5_theory_v8 as runner
        from mk_sim.a5_theory_v8.measured_envelope import load_envelope
        e = load_envelope(runner.calibrate)
        score = e["counter"]["score"]
        self.assertGreaterEqual(score["hits"],14)
        self.assertLess(score["mean_regret_us"],.01)
        self.assertEqual(len(e["bus"]["score"]["points"]),40)
        self.assertLessEqual(e["bus"]["score"]["mape_pct"],4)

    def test_publisher(self):
        p = counters.CounterPhysicsV2()
        self.assertGreater(p.ledger(32,4,8)["contention_ns"],p.ledger(32,4,8,line_bytes=64)["contention_ns"])
        self.assertEqual(p.ledger(32,4,8)["publications"],128)
        self.assertGreater(p.publisher_port(17376),-counters.cap11()["without_publication_us"])
        policy = counters.POLICIES["Policy A+"]
        self.assertEqual([policy.cap(8,w) for w in (12,16,40)],[0,8,8])
        for k in counters.POLICIES:
            self.assertEqual(comm.ticket(k,0,[1]*16)["aiv"],32)
        c = ir.Choice(cap=4)
        catalog = ir.Catalog(HW,CONTRACT)
        a = catalog.gemm("X",512,512,c)
        b = replace(a,tiles=64)
        self.assertAlmostEqual(ir.service(b,b,c,HW,ir.scenario(HW).physical).serial_us,
                               2*ir.service(a,b,c,HW,ir.scenario(HW).physical).serial_us)

    def test_dirty_eviction(self):
        from mk_sim.route2.bus_physics import BusPhysicsV2,DirtyL2,transition,L2
        self.assertEqual(BusPhysicsV2().read_rate([0],[0,1]),165)
        self.assertEqual(BusPhysicsV2().read_rate([0],[2,3]),330)
        x = transition(L2,4*L2)
        self.assertTrue(51<=x["stall_us"]<=55)
        self.assertEqual(x,transition(4*L2,8*L2))
        self.assertEqual(transition(L2,4*L2,True)["evicted_B"],0)
        self.assertEqual(transition(4096,L2)["evicted_B"],4096)
        c = DirtyL2(32)
        c.access(1,32,True)
        self.assertTrue(c.access(1,32))
        c.access(2,32)
        self.assertEqual(c.drain_stall_us(),x["stall_us"]*32/L2)
        self.assertEqual(c.drain_stall_us(),0)


class Wave21(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from mk_sim.route2.run_route2 import reports
        data = reports()
        cls.cal = data["route2_v21_t5_calibration"]
        cls.audit = data["route2_v21_pre_t6_audit"]

    def test_fit(self):
        x = self.cal["intra_node"]["fit"]
        self.assertEqual(x["points"],168)
        self.assertLessEqual(x["mape_pct"],3.5)
        self.assertLessEqual(x["mae_us"],1.5)
        m = comm.CalibrationV21()
        self.assertGreater(m.phases(4194304,7,16,1)["put_us"],100)
        self.assertAlmostEqual(m.phases(184320,7,16,1)["put_us"],.265)
        self.assertAlmostEqual(sum(m.phases(184320,7,16,1).values()),m.shmem_rtt_us(184320,7,16,1))
        self.assertEqual(comm.collision(16,7)["k_col"],21/16)

    def test_selectivity(self):
        m = self.cal["delay"]["3"]
        self.assertGreaterEqual(m["from0"]["slope"],.97)
        self.assertLessEqual(abs(m["non0"]["slope"]),.02)
        self.assertAlmostEqual(m["comm"]["slope"],.9738625)
        a = comm.Exchange(0,1,2,3,4,1,2,3)
        b = replace(a,generation=4,tile=5)
        result = comm.replay([a,b],{(0,4,"dispatch"):10})
        self.assertEqual([result[a.key("ready")],result[b.key("ack")]], [13,6])
        with self.assertRaises(ValueError):
            comm.replay([a,a])
        with self.assertRaises(ValueError):
            comm.replay([a],{(1,4,"dispatch"):2})

    def test_hinge(self):
        m = self.cal["delay"]["4"]
        self.assertTrue(15<=m["knee_us"]<=19)
        self.assertLessEqual(m["joined"]["mae_us"],.5)
        self.assertAlmostEqual(m["joined"]["slope"],.592265)
        self.assertAlmostEqual(comm.delay_trial(4,100)["joined"],126.174)

    def test_disable(self):
        from mk_sim.route2.bus_physics import DirtyL2,is_disable_eligible,physical_region
        from mk_sim.v6.ir import MemoryAccess
        size = 64<<20
        key = (("x",),0,size,0)
        cache = DirtyL2()
        cache.access(key,size,True)
        cache.access(key,size,bypass=True)
        self.assertEqual(cache.penalty_us,9.3505)
        cache.access((("x",),1,8,0),8,bypass=True)
        cache.access((("x",),0,size,1),size,bypass=True)
        self.assertEqual((len(cache.warm_bypasses),cache.used),(2,size))
        proof = dict(physical_region_known=True,proven_cold_at_issue=True,resident_or_dirty=False,
                     overlapping_inflight_access=False,remaining_reads=1,future_reuse_before_eviction=False,
                     bypass_supported=True)
        self.assertTrue(is_disable_eligible("read",**proof))
        for k in proof:
            self.assertFalse(is_disable_eligible("read",**dict(proof,**{k:None})))
        g = k14_isolated_chain()
        a = MemoryAccess(("x",),0,size,"read")
        g = replace(g,memory_accesses={0:(a,)})
        obj = ir.PhysicalIR.native(g,FrozenParams.from_payload(evidence.frozen()),declarations(g),HW)
        req = {(0,0):dict(proof,region=physical_region(a),plan=g.given_plan)}
        valid = obj.with_disable(req)
        packed = abi.pack(valid.graph,g.given_plan,obj.params,obj.costs,delays={(0,0,"dispatch"):4})
        self.assertEqual(packed.tiles[19],4)
        self.assertEqual(packed.accesses[2],3)
        self.assertGreater(packed.accesses[0],0)
        reused = replace(obj,graph=replace(g,memory_accesses={0:(a,),1:(replace(a,offset=1),)}))
        self.assertEqual(reused.with_disable(req),"INFEASIBLE")
        for k,v in (("resident_or_dirty",True),("remaining_reads",2),("physical_region_known",False)):
            self.assertEqual(obj.with_disable({(0,0):dict(req[0,0],**{k:v})}),"INFEASIBLE")

    def test_policy(self):
        p = counters.POLICIES["Policy A"]
        self.assertEqual([p.cap(8,16),p.cap(32,40),p.cap(32,16)],[8,8,16])
        self.assertEqual(replace(p,TIGHT_HI_W=0,TIGHT_MAX_PRODS=0).cap(1,64),16)
        rows = self.audit["policies"]
        self.assertEqual(rows["Policy A"]["exact_nodes"],65959)
        self.assertEqual(rows["Policy A+"]["remaining_edges"],3)
        for name,n,e,w in (("Policy A",21107,205330,16),("Policy A+",21283,214626,16),("Policy E",21082,206466,12)):
            r = rows[name]
            self.assertEqual((r["physical_counters"],r["notify_edges"],r["max_w"]),(n,e,w))

    def test_domains(self):
        self.assertEqual(self.cal["intra_node"]["grade"],"M")
        self.assertTrue(self.cal["inter_node"]["scenario_only"])
        self.assertIsNone(self.audit["actual_t6"])
        self.assertEqual(comm.TICKETS["C24 coalesce-fastquiet"],(24,False,True))
        self.assertEqual(comm.TICKETS["C24 ubcoalesce"],(24,True,True))
        with self.assertRaises(ValueError):
            comm.ticket("C24 ubcoalesce",0,[0]*16,comm.CalibrationV21())
        rates = comm.CalibrationV21(inter_node=comm.Calibration())
        rows = ir.PhysicalIR.lower_comm({0:[0]*16,1:list(range(16))},"C24 ubcoalesce",rates)
        self.assertEqual(len(comm.replay(rows)),96)
        self.assertEqual(joint.critical_us(SimpleNamespace(rank_ms=[1,3,2])),3000)

    def test_bridge_chain_buffers(self):
        from unittest.mock import patch
        class Chain:
            def __call__(self,n,ids,times,branch,result):
                self.assertions(n,ids,times,branch)
                result[:] = [11.,12.,13.,14.]
                return 0
        chain = Chain()
        def assertions(n,ids,times,branch):
            self.assertEqual((n,len(ids),len(times)),(56,224,336))
            self.assertEqual(list(ids[:4]),[0,1,1,0])
            self.assertEqual(list(times[1::6]),[20]*56)
            self.assertEqual(branch,43.0985)
        chain.assertions = assertions
        with patch.object(abi.ct,"CDLL",return_value=SimpleNamespace(route2_chain_v21=chain)):
            self.assertEqual(comm.delay_trial(4,20,path=__file__)["joined"],14.)
        for mode in (3,4):
            for delay in (0,5,10,20,40):
                self.assertEqual(comm.delay_trial(mode,delay),comm.delay_trial(mode,delay,"absent.so"))

    def test_wave2_geometry(self):
        catalog = ir.Catalog(HW,CONTRACT)
        d = ir.Dimensions(3584,18944,28,4,128,152064,28,704,weight_bytes=2)
        c = ir.Choice(split_k=2,split_s=16,cap=4)
        k = {x.family:x for x in catalog.block(d,c)}
        self.assertEqual([k[n].tiles for n in ("Norm","AddNorm","Residual","Split-S","Merge")],[1,1,1,64,28])
        self.assertEqual(k["Split-S"].write_bytes,28*16*136*4)
        self.assertEqual(k["Merge"].read_bytes,k["Split-S"].write_bytes)
        self.assertEqual(k["QKV"].read_bytes-catalog.block(replace(d,weight_bytes=1),c)[1].read_bytes,3584*4608)
        obj = catalog.qwen_wave2(d,c)
        self.assertEqual((len(obj.descriptors),sum(x.tiles for x in obj.descriptors)),(254,12841))
        for a,b,n in (("QKV","Split-S",688),("Split-S","Merge",448)):
            self.assertEqual(sum(len(p)*len(w) for p,w in ir.wave2_edges(d,c,k[a],k[b])),n)
        vf = replace(c,split_s=1)
        self.assertEqual([catalog.block(replace(d,seq=s),vf)[2].chunk_steps for s in (704,705,706)],[11,11,12])
        self.assertAlmostEqual(ir.VF_CHUNK_US*28,17.08)
