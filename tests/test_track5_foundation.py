import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from mk_sim.track5 import backend, blind_guard, catalog, compiler
from mk_sim.track5.ir import Slice, EffectSpec
from mk_sim.track5.memory import prove_reuse


class Foundation(unittest.TestCase):
    def setUp(self):
        self.c = catalog.k14()

    def test_purity(self):
        subprocess.run([sys.executable,"-B","-S","-c",
                        "from mk_sim.track5 import benchmark, fitter, risk, backend, catalog; "
                        "assert backend.evaluate(catalog.k14()).result.l2_hits==128"],
                       cwd=Path(__file__).resolve().parents[1],check=True)

    def test_rows(self):
        p = backend.prepare(self.c)
        self.assertEqual(len(p.physical.counters),8)
        self.assertEqual(len(p.graph.tile_op),72)
        self.assertEqual(sum(map(len,p.schedule.owners)),128)
        self.assertEqual(set(p.schedule.edge_wake),{0,4})
        self.assertEqual(len(p.graph.counter_wakes),32)
        self.assertEqual(len(p.graph.successors.edges),64)
        for i,j in enumerate(p.physical.counters):
            self.assertEqual(j.producers,tuple(range(4*i,4*i+4)))
            self.assertEqual(j.consumers,tuple(range(32+4*i,36+4*i)))
            self.assertEqual(j.threshold,4)
            self.assertEqual((p.graph.tile_op[j.id],p.graph.tile_local[j.id]),(-1,-1))

    def test_timing(self):
        p = backend.prepare(self.c)
        self.assertAlmostEqual(backend.evaluate(p,"L0").us,37.6309037,places=5)
        e = backend.evaluate(p)
        self.assertAlmostEqual(e.us,39.7943085,places=5)
        self.assertEqual(e.us,e.endpoint_us)
        self.assertEqual(e.result.l2_hits,128)
        self.assertEqual((e.result.read_bytes,e.result.write_bytes),(8650752,4734976))
        self.assertEqual(backend.evaluate(self.c).us,e.us)

    def test_ledger(self):
        p = backend.prepare(self.c)
        self.assertEqual(tuple(map(sum,zip(*p.ledger))),(12861440,4210688,8650752,4734976,4210688))
        self.assertEqual([len(x.workers) for x in p.costs],[32,32])
        with self.assertRaises(ValueError):
            backend.evaluate(p,costs=p.costs[:1])

    def test_metamorphic(self):
        for r,s,g in ((1,2,2),(3,3,8),(2,4,1)):
            pg = compiler.validate(catalog.k14(name="renamed",rows=r,splits=s,groups=g))
            self.assertEqual(len(pg.counters),r)
            for c in pg.counters:
                self.assertEqual((c.threshold,len(c.consumers)),(s,g))
            writes = {a.region for row in pg.accesses.values() for a in row if a.direction=="write"}
            reads = {a.region for row in pg.accesses.values() for a in row if a.direction=="read"}
            self.assertEqual(writes,reads)
            self.assertEqual(len(writes),r*s*g)

    def test_coverage(self):
        t = self.c.tiles[0]
        for bad in (Slice("partial",0,1),Slice("partial",0,131584,1),Slice("partial",0,131585)):
            with self.assertRaises(ValueError):
                backend.prepare(replace(self.c,tiles=(replace(t,writes=(bad,)),)+self.c.tiles[1:]))

    def test_roles(self):
        for i in (0,32,33):
            q = list(self.c.lane_queues)
            q[i] = q[i][1:]
            with self.assertRaises(ValueError):
                backend.prepare(replace(self.c,lane_queues=tuple(q)))
        b = catalog.Builder()
        b.task("bad",[32],1)
        with self.assertRaises(ValueError):
            backend.prepare(b.finish())

    def test_cycle(self):
        q = list(self.c.lane_queues)
        q[32] = q[32][::-1]
        with self.assertRaisesRegex(ValueError,"cycle"):
            backend.prepare(replace(self.c,lane_queues=tuple(q)))

    def test_workspace(self):
        self.assertFalse(prove_reuse([0,1],[2],[0,0,1]))
        self.assertTrue(prove_reuse([0,1],[2],[0,0,3]))
        with self.assertRaisesRegex(ValueError,"overflow"):
            backend.prepare(replace(self.c,workspace_limit=4210687))

    def test_effect(self):
        a,b = self.c.macro.ops
        e = EffectSpec("state",0,2,"INPLACE","state")
        with self.assertRaisesRegex(ValueError,"transition"):
            backend.prepare(replace(self.c,macro=replace(self.c.macro,ops=(replace(a,effects=(e,)),b))))

    def test_span(self):
        b = catalog.Builder()
        b.task("one",[0],1)
        b.task("long",[1],10)
        b.task("end",[0],1)
        r = backend.evaluate(b.finish())
        self.assertGreater(r.us,r.endpoint_us)

    def test_manifest(self):
        with self.assertRaises(PermissionError):
            blind_guard.approved("reference.plan",{"allowed_files":[]},[])
        self.assertFalse(backend.params().samples)
        self.assertTrue(all("k14" in k for k in backend.params().anchors))

    def test_staging(self):
        day0 = blind_guard.staged_payload("DAY0_TRANSFER")
        self.assertEqual(day0["payload"]["anchors"],{})
        reconstruction = blind_guard.staged_payload("RECONSTRUCTION")
        anchors = reconstruction["payload"]["anchors"]
        self.assertEqual(len(anchors),2)
        self.assertNotIn("whole_chain",repr(anchors))
        self.assertEqual(blind_guard.seal(reconstruction["payload"]),reconstruction["payload_sha256"])

    def test_cache_boundaries(self):
        p = backend.prepare(self.c)
        q = backend.prepare(catalog.k14(shift=1))
        self.assertEqual(p.keys()[0],q.keys()[0])
        self.assertNotEqual(p.keys()[1],q.keys()[1])
        self.assertEqual(p.keys()[:2],p.keys(scenario="stress")[:2])
        self.assertNotEqual(p.keys()[2],p.keys(scenario="stress")[2])
        self.assertNotEqual(p.keys()[3],p.keys("L0")[3])

    def test_traffic_preservation(self):
        p = backend.prepare(self.c)
        c = p.costs[0]
        wrong = replace(c,workers=(replace(c.workers[0],miss_bytes=0),)+c.workers[1:])
        with self.assertRaisesRegex(ValueError,"traffic"):
            backend.evaluate(p,costs=(wrong,p.costs[1]))

    def test_illegal_catalog(self):
        for kwargs in (dict(layout="bad"),dict(active_workers=33),dict(sram_bytes=10**8),
                       dict(availability="UNSUPPORTED")):
            with self.assertRaises(ValueError):
                catalog.check_contract(replace(self.c.choices[0],**kwargs))

    def test_memory_generations(self):
        b = catalog.Builder()
        first = catalog.add_attention(b,"a")
        catalog.add_attention(b,"b",after=(first,))
        p = backend.prepare(b.finish(reuse=True))
        self.assertEqual(p.physical.allocations,{("a",0):(0,0),("b",0):(0,1)})
        self.assertEqual(backend.evaluate(p).result.l2_hits,256)
        b = catalog.Builder()
        catalog.add_attention(b,"a")
        catalog.add_attention(b,"b")
        self.assertEqual(backend.prepare(b.finish(reuse=True)).physical.peak,2*4210688)
