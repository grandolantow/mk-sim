"""Paired losses in microseconds. Never divide epistemic uncertainty by scenario count."""
from math import floor, log2, fsum
from statistics import mean
from random import Random


def cvar(losses,alpha=.9):
    x = sorted(losses,reverse=True)
    if not x or not 0 <= alpha < 1:
        raise ValueError("tail")
    mass = len(x)*(1-alpha)
    n = floor(mass)
    return (fsum(x[:n])+(mass-n)*(x[n] if n<len(x) else 0))/mass


def generate_scenarios(seed,levels,n=64):
    rng = Random(seed)
    return [rng.choice(levels) for _ in range(n)]


def incremental_gate(base, trial, paired, stresses, edits=1, sigma=0):
    penalty = .0002*base*log2(1+edits)
    threshold = max(.002*base,2*sigma,penalty)
    tail = cvar(paired)
    win = mean(d<0 for d in paired)
    worst = max(stresses)
    return dict(gain_us=base-trial,threshold_us=threshold,cvar90_us=tail,p_win=win,
                worst_stress_us=worst,objective_us=.7*mean(paired)+.3*tail+penalty,
                promote=base-trial>=threshold and tail<=0 and win>=.9 and worst<=.002*base)


def select_incumbent(ordered,compare):
    incumbent = ordered[0]
    audit = []
    for x in ordered[1:]:
        gate = compare(incumbent,x)
        audit.append((incumbent,x,gate))
        if gate["promote"]:
            incumbent = x
    return incumbent,audit


def historical():
    deltas = {"Base":0,"Small":-99.10,"Best":-41.94}
    def compare(b,x):
        diff = round(deltas[x]-deltas[b],2)
        # A common positive offset makes percentage gates defined on the delta table.
        return incremental_gate(1000+deltas[b],1000+deltas[x],[diff],[diff])
    chosen,audit = select_incumbent(list(deltas),compare)
    return dict(selected=chosen,audit=audit,deltas_us=deltas,offset_us=1000)
