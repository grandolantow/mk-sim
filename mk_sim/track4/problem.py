"""Immutable frozen costs and streamed per-rank planner bindings."""
from dataclasses import dataclass
from mk_sim.v6 import evidence as ev, engine, frontends
from mk_sim.v6.cost_model import FrozenParams
from .evidence import PLAN, PAYLOAD, SOURCE, frozen


@dataclass
class Context:
    graph: object
    params: FrozenParams
    costs: tuple
    bundle: object
    receipts: dict
    origin: str

    def rank(self, rank):
        planner = frontends.planner()
        capture = self.bundle.stock_captures[rank]
        ops = planner.bind_op_map(capture["ops"][0], self.bundle.origin, True, True)
        return planner.Problem(self.bundle.native, ops, capture)

    def run(self, plan, level="L1", costs=None, schedule=None):
        return engine.simulate(self.graph, plan, self.params, level,
                               costs=costs or self.costs, schedule=schedule)

    def coupled(self, plan, costs=None):
        windows = self.params.provenance["G1_route_windows"]
        result = engine.simulate_windows(self.graph, plan, self.params, windows, costs=costs or self.costs)
        return [{k: w[k] for k in ("step","rank_ms","U_critical_ms","U_pooled_ms")} for w in result.windows]

    def render(self, plan):
        return frontends.planner().render_plan(self.planner_problem, plan.lanes).encode("ascii")


def load():
    params = FrozenParams.from_payload(frozen())
    guard = ev.SplitGuard()
    g0 = frontends.lower(ev.load_bundle("G0", guard))
    bundle = ev.load_bundle("P9-B", guard)
    graph = frontends.lower(bundle)
    origin, = [v["sha256"] for k,v in guard.reads.items() if "p9b-sub28-20261211/capture/mk-tile-maps/origin-" in k]
    ctx = Context(graph, params, tuple(engine.tile_costs(graph, params, g0)), bundle,
                  dict(v6_sha256=SOURCE, params_sha256=PAYLOAD, plan_sha256=PLAN, evidence=guard.reads), origin)
    ctx.planner_problem = ctx.rank(0)
    if ctx.render(graph.given_plan) != bundle.plan or ev.digest(bundle.plan) != PLAN:
        raise ValueError("original plan roundtrip mismatch")
    return ctx
