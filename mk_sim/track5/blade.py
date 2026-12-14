"""Host-only Blade recipes. A structural round trip does not establish native support."""
from dataclasses import asdict
from .blind_guard import SEAL,seal
from .bottleneck import geometry


def recipe(p):
    pg = p.physical
    c = pg.candidate
    symbols,attributes,geometry_rows,missing = [],[],[],[]
    for i,(op,k) in enumerate(zip(c.macro.ops,c.choices,strict=True)):
        tiles = [t for t in c.tiles if t.op_id==i]
        native = k.implementation if k.availability!="HYPOTHETICAL" else None
        symbols.append(dict(id=op.id,symbol=native,template=k.implementation,
                            availability=k.availability,contract=op.numerical_contract))
        shape = geometry(op)
        attributes.append(dict(id=op.id,matrix_shape=shape,layout=k.layout,tn=k.tn,tk=k.tk,
                               split_k=k.split_k,role=k.role,workers=k.active_workers,
                               dtype=("BF16" if len(shape)==4 else "MXFP8") if shape else p.graph.ops[i].dtype,
                               physical_shapes=p.graph.ops[i].shape))
        geometry_rows.append(dict(id=op.id,count=len(tiles),locals=[t.local_id for t in tiles],
                                  tile_ids=[t.id for t in tiles],owners=[p.schedule.owners[t.id] for t in tiles]))
        if native is None:
            missing.append(op.id+" requires native symbol, ABI and numerical parity")
    return dict(schema="track5_blade_recipe_v1",status="RECIPE_READY",params_sha256=SEAL,
        execution_contract=dict(w8=c.macro.execution_contract,sku="DT32",endpoint="physical_body_span"),
        tensor_bindings=list(map(asdict,c.macro.tensors)),op_nodes=list(map(asdict,c.macro.ops)),
        kernel_bundles=symbols,tiling_attributes=attributes,expected_tile_geometry=geometry_rows,
        expected_slice_dependencies=pg.dependencies,counters=list(map(asdict,pg.counters)),
        storage_accesses=[dict(id=t.id,reads=list(map(asdict,t.reads)),writes=list(map(asdict,t.writes)))
                          for t in c.tiles if t.reads or t.writes],
        workspace_constraints=dict(peak=pg.peak,limit=c.workspace_limit,slots=list(pg.allocations.items())),
        queue_preferences=c.lane_queues,unsupported_requirements=missing,graph_sha256=p.keys()[0],
        plan_sha256=p.keys()[1],native_graph_sha256=None,
        lowering=["emitNodesForOp","buildTileGraphEdges","optimizeTileGraph","planMemory",
                  "extract native graph and reconcile before plan export"])


def reconcile(p,document):
    expected = recipe(p)
    mismatches = [key for key in expected if key not in document or seal(document[key])!=seal(expected[key])]
    # Compare the serialized owners against queue occurrences independently.
    lanes = document.get("queue_preferences",[])
    owners = [[] for _ in p.physical.candidate.tiles]
    for i,q in enumerate(lanes):
        for u in q:
            if type(u)!=int or not 0<=u<len(owners):
                mismatches.append("invalid tile")
            else:
                owners[u].append(i)
    if owners!=[list(x) for x in p.schedule.owners[:len(owners)]]:
        mismatches.append("physical ownership")
    return dict(structural_match=not mismatches,mismatches=mismatches,
                scope="Track 5 physical IR round trip",native_reconciled=False,deployment_ready=False)
