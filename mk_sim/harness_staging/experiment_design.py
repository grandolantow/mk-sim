"""Exact rank of small planned contrast matrices, never inferred from row count."""
import math
from .validation import evaluate, verified_probe_rows
from .contracts import policy
from fractions import Fraction
from .contracts import require


def rank(rows, width):
    basis = {}
    for row in rows:
        require(len(row) == width, "wrong contrast width")
        v = list(map(Fraction, row))
        for j in range(width):
            if v[j] == 0:
                continue
            if j not in basis:
                basis[j] = [x / v[j] for x in v]
                break
            v = [x - v[j] * b for x, b in zip(v, basis[j])]
    return len(basis)


def sensitivity(card):
    """Central differences at the declared anchor, using rational design points."""
    spec = card["identifiability"]
    design = spec["probe_design"]
    params = spec["free_params"]
    anchor = design["anchor"]
    variables = set(card["model"]["variables"])
    require(set(anchor) == set(params) and set(params) <= variables, "parameter anchor")
    expr = card["model"]["terms"][0]["expression"]
    rows = []
    for level in design["levels"]:
        require(level.keys() == variables - set(params), "incomplete or confounded levels")
        point = {k: Fraction(str(v)) for k, v in {**anchor, **level}.items()}
        row = []
        for key in params:
            x = point[key]
            h = max(abs(x), 1) / Fraction(10**6)
            plus = evaluate(expr, dict(point, **{key: x+h}))
            minus = evaluate(expr, dict(point, **{key: x-h}))
            row.append((plus-minus)/(2*h))
        rows.append(row)
    return rows


def condition(rows):
    """One-sided Jacobi SVD for small full-column-rank designs, in declared units."""
    cols = [list(map(float, c)) for c in zip(*rows)]
    dot = lambda x, y: math.fsum(a*b for a, b in zip(x, y))
    for _ in range(64):
        changed = False
        for i in range(len(cols)):
            for j in range(i):
                x, y = cols[i], cols[j]
                a, b, cross = dot(x, x), dot(y, y), dot(x, y)
                if abs(cross) <= 1e-14 * math.sqrt(a*b):
                    continue
                angle = math.atan2(2*cross, a-b)/2
                c, s = math.cos(angle), math.sin(angle)
                cols[i] = [c*u+s*v for u, v in zip(x, y)]
                cols[j] = [c*v-s*u for u, v in zip(x, y)]
                changed = True
        if not changed:
            singular = [math.hypot(*col) for col in cols]
            return max(singular)/min(singular) if min(singular) else None
    return None


def assess(card, rows=None, *, observed_evidence=None):
    spec = card["identifiability"]
    params = spec["free_params"]
    p = len(params)
    require(len(set(params)) == p and spec["min_independent_contrasts"] >= p,
            "invalid parameter contract")
    if not p:
        return dict(status="NO_FITTED_PARAMETERS", rank=0, p=0, condition_number=None)
    verified = verified_probe_rows(card, observed_evidence)
    if verified is not None:
        rows = verified
    if rows is None and not spec.get("probe_design"):
        return dict(status="UNIDENTIFIED", rank=0, p=p, condition_number=None,
                    action="REQUEST_PROBE")
    matrix = rows if rows is not None else sensitivity(card)
    r = rank(matrix, p)
    kappa = condition(matrix) if r == p else None
    if r < p or len(matrix) < spec["min_independent_contrasts"]:
        status = "UNIDENTIFIED"
    elif kappa is None or kappa > policy()["condition_limit"]:
        status = "ILL_CONDITIONED"
    elif rows is not None and verified is None:
        status = "UNIDENTIFIED"
    else:
        status = "OBSERVED_IDENTIFIABLE" if verified is not None else "PLANNED_IDENTIFIABLE"
    return dict(status=status, rank=r, p=p, condition_number=kappa,
                jacobian=[list(map(float, row)) for row in matrix],
                action="IDENTIFIED" if status == "OBSERVED_IDENTIFIABLE" else "REQUEST_PROBE")
