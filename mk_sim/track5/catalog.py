"""Finite template expansion. Custom services never use symbol-based anchor lookup."""
from mk_sim.v6.cost_model import TileCost
from .ir import Candidate, KernelChoice, MacroGraph, MacroOp, TensorSpec, Tile, Slice


def check_contract(choice, research=True):
    limit = {"AIC": 32, "AIV": 64, "MIX": 32}.get(choice.role, 0)
    if not (0 < choice.active_workers <= min(choice.tile_count, limit)
            and choice.layout in ("ND", "NZ", "PanelNZ")
            and 0 <= choice.sram_bytes <= 512*1024 and choice.split_k >= 1
            and choice.availability in (("NATIVE_VERIFIED", "SOURCE_SUPPORTED", "HYPOTHETICAL")
                                        if research else ("NATIVE_VERIFIED",))):
        raise ValueError("unsupported geometry or availability")


def enumerate_choices(domain, research=True):
    for choice in domain:
        try:
            check_contract(choice, research)
        except ValueError:
            continue
        yield choice


def service(us, read=0, write=0, source="synthetic"):
    return TileCost(us, read, 140000, 0, source, read, write)


class Builder:
    def __init__(self):
        self.ops, self.choices, self.tiles, self.tensors = [], [], [], []
        self.lanes = [[] for _ in range(96)]
        self.ids = {}

    def add(self, op, choice, lanes, costs, reads=None, writes=None):
        check_contract(choice)
        start = len(self.tiles)
        self.ids[op.id] = tuple(range(start, start+choice.tile_count))
        for j, (lane, cost) in enumerate(zip(lanes, costs, strict=True)):
            u = len(self.tiles)
            self.tiles.append(Tile(u, len(self.ops), j, choice.role,
                                   tuple(reads(j)) if reads else (),
                                   tuple(writes(j)) if writes else (), cost))
            self.lanes[lane].append(u)
            if choice.role == "MIX":
                for side in (32+2*lane, 33+2*lane):
                    self.lanes[side].append(u)
        self.ops.append(op)
        self.choices.append(choice)

    def task(self, name, lanes, us, after=(), role="AIC", read=0, write=0, layout="ND"):
        self.add(MacroOp(name, name, after=tuple(after)),
                 KernelChoice(name, role, len(lanes), len(set(lanes)), layout),
                 lanes, [service(us, read, write)]*len(lanes))

    def finish(self, policy="EXACT_SET", **kwargs):
        return Candidate(MacroGraph(tuple(self.tensors), tuple(self.ops)), tuple(self.choices),
                         tuple(self.tiles), tuple(map(tuple, self.lanes)), policy, **kwargs)


def add_attention(b, name, rows=8, splits=4, groups=4, after=(), shift=0):
    n, m = rows*splits, rows*groups
    width = 32896*4
    if width % groups:
        raise ValueError("head group partition")
    b.tensors.append(TensorSpec(name, (rows, splits, 32896), "fp32"))
    fixed = (rows, splits, groups) == (8, 4, 4)
    for split, count in ((True, n), (False, m)):
        kind = "split" if split else "combine"
        impl = "glm53_10t_sfa_k14_"+kind+"4" if fixed else kind
        op = MacroOp(name+"."+kind, kind, () if split else (name,),
                     (name,) if split else (), tuple(after) if split else ())
        lanes = [j % 32 if split else 32+(2*j+shift) % 64 for j in range(count)]
        choice = KernelChoice(impl, "MIX" if split else "AIV", count, len(set(lanes)),
                              availability="SOURCE_SUPPORTED" if fixed else "HYPOTHETICAL")
        def read(j):
            row, group = divmod(j, groups)
            for s in range(splits):
                start = (row*splits+s)*width + group*width//groups
                yield Slice(name, start, start+width//groups)
        cost = None if fixed else service(1, 0 if split else splits*width//groups, width if split else 0)
        b.add(op, choice, lanes, [cost]*count, None if split else read,
              (lambda j: (Slice(name, j*width, (j+1)*width),)) if split else None)
    return name+".combine"


def k14(**kwargs):
    b = Builder()
    add_attention(b, **{"name": "partial", **kwargs})
    return b.finish()


def expand(candidate):
    from .compiler import validate
    return validate(candidate)
