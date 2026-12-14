"""Offline admission evidence. Verdicts never install or promote a card."""
from copy import deepcopy
import math

from .contracts import digest, policy, require, schema, validate
from .deltas import merge
from .lineage import inverse
from .retrieval import canary_review, encounters


class Registry:
    def __init__(self, state):
        self._rows = {}
        validate(state, schema("prospective_ticket")["$defs"]["registry"])
        for row in state["tickets"]:
            ticket = row["ticket"]
            require(self.freeze(ticket) == row["freeze_sha256"], "ticket mutated")
            if row["outcome"] != "PENDING":
                self.record(ticket["ticket_id"], row["outcome"], **row["result"])
            else:
                require(not row["result"], "pending result")

    def freeze(self, ticket):
        validate(ticket, schema("prospective_ticket"))
        economics = ticket["economic_model"]
        require(economics["gain"] > 0 and economics["loss"] > 0, "nonpositive gain or loss")
        key = ticket["ticket_id"]
        candidate = ticket["playbook_candidate"]
        family = ticket["preregistered_family"]
        require(key not in self._rows and candidate != ticket["playbook_baseline"]
                and candidate in family and
                len(set(family)) == len(family), "duplicate or unregistered hypothesis")
        require(ticket["incumbent_baseline"] in ticket["candidate_set"] and
                len(set(ticket["candidate_set"])) >= 2 and
                len(set(ticket["competing_predictions"])) >= 2, "missing competitors")
        require(0 < ticket["null_success"] < ticket["alternative_success"] < 1,
                "invalid preregistered bet")
        if ticket["evidence_source_mode"] == "VALUE_POSITIVE_LOCAL_PROBE":
            require(ticket["verification_scope"] == "LOCAL_PROBE" and
                    ticket["net_probe_value"] > 0, "no dedicated validation budget")
        for previous in self._rows.values():
            t = previous["ticket"]
            if t["playbook_candidate"] == candidate:
                require(t["unit_id"] != ticket["unit_id"], "reused unit")
                require(set(t["preregistered_family"]) == set(family), "family changed")
                if t["verification_scope"] == ticket["verification_scope"]:
                    for field in ("incumbent_baseline", "playbook_baseline", "endpoint",
                                  "margin", "null_success", "alternative_success", "economic_model"):
                        require(t[field] == ticket[field], "changed test contract")
        seal = digest(ticket)
        self._rows[key] = dict(ticket=deepcopy(ticket), freeze_sha256=seal,
                               outcome="PENDING", result={})
        return seal

    def record(self, key, outcome, *, paired_gain=None, invalid_reason=None):
        require(key in self._rows and self._rows[key]["outcome"] == "PENDING", "not pending")
        row = self._rows[key]
        t = row["ticket"]
        if outcome == "TECHNICAL_INVALID":
            require(invalid_reason in t["invalid_reasons"] and paired_gain is None,
                    "only preregistered independent infrastructure exclusions")
            result = dict(invalid_reason=invalid_reason)
        else:
            require(type(paired_gain) in (int, float) and math.isfinite(paired_gain)
                    and invalid_reason is None, "missing paired incumbent gain")
            margin = t["margin"]
            label = ("SUCCESS" if paired_gain > margin else
                     "FAILURE" if paired_gain < -margin else "NEAR_TIE")
            require(outcome == label, "outcome contradicts frozen margin")
            result = dict(paired_gain=paired_gain)
        row.update(outcome=outcome, result=result)

    def snapshot(self):
        return {"tickets": deepcopy(list(self._rows.values()))}


def _lower_bound(wins, losses, alternative, threshold):
    """Invert a fixed-alternative Bernoulli e-process for a common scoped win rate."""
    if not wins:
        return 0.0
    lo, hi = 0.0, alternative
    for _ in range(60):
        q = (lo + hi) / 2
        log_e = (wins * math.log(alternative/q) +
                 losses * math.log((1-alternative)/(1-q)))
        if log_e >= math.log(threshold):
            lo = q
        else:
            hi = q
    return lo


def c1_review(registry, candidate, *, target="RECOMMEND", scope="LOCAL_PROBE",
              gain=None, loss=None, cost=None, canaries=1, human_approval=False, provenance=None,
              limitations=None, counterexample=False, scoped_guard=False, gates_passed=False,
              protected_zero_regression=False, eg5_passed=False, p=None):
    """Return a review verdict only. EG5 cannot be supplied by retrospective replay."""
    cfg = policy()
    require(p is None, "caller p forbidden: derive p_bound from frozen paired trials")
    require(target in cfg["c1"]["tiers"] and scope in cfg["verification_scopes"], "review scope")
    require(type(canaries) is int and canaries >= 1, "family size")
    rows = registry.snapshot()["tickets"]
    scoped = [r for r in rows if r["ticket"]["playbook_candidate"] == candidate
              and r["ticket"]["verification_scope"] == scope]
    economics = scoped[0]["ticket"]["economic_model"] if scoped else None
    for row in scoped:
        require(digest(row["ticket"]) == row["freeze_sha256"] and
                row["ticket"]["economic_model"] == economics, "economic seal mismatch")
    for key, value in (("gain", gain), ("loss", loss), ("cost", cost)):
        if value is not None:
            require(economics and type(value) in (int, float) and value == economics[key],
                    "retrospective economic change: " + key)
    family = {h for r in rows if candidate in r["ticket"]["preregistered_family"]
              for h in r["ticket"]["preregistered_family"]}
    m = max(canaries, len(family))
    complete = not any(r["outcome"] == "PENDING" for r in rows)
    valid = [r for r in scoped if r["outcome"] in ("SUCCESS", "FAILURE", "NEAR_TIE")]
    wins = sum(r["outcome"] == "SUCCESS" for r in valid)
    losses = len(valid)-wins
    wealth = 1.0
    bound = 0.0
    cutoff = 1 / cfg["c1"]["alpha"]
    if valid:
        t = valid[0]["ticket"]
        null, alt = t["null_success"], t["alternative_success"]
        for row in valid:
            wealth *= alt/null if row["outcome"] == "SUCCESS" else (1-alt)/(1-null)
        bound = _lower_bound(wins, losses, alt, m*cutoff)
    net = (bound*economics["gain"] - (1-bound)*economics["loss"] - economics["cost"]
           if economics else None)
    positive_ev = net is not None and net > 0
    review = human_approval is True and complete
    if target == "INFORM":
        ready = bool(provenance and limitations)
    elif target == "REQUEST_CHECK":
        ready = review and counterexample is True and scoped_guard is True and gates_passed is True
    elif target == "RECOMMEND":
        ready = review and wins >= 1 and positive_ev
    else:
        families = {r["ticket"]["model_family"] for r in valid if r["outcome"] == "SUCCESS"}
        ready = (review and positive_ev and scope == "END_TO_END" and len(families) >= 2
                 and wealth/m >= cutoff and protected_zero_regression is True
                 and eg5_passed is True and gates_passed is True)
    return dict(target=target, verified_scope=scope if ready and wins else None,
                verdict=cfg["c1"]["tiers"][target] if ready else "INSUFFICIENT_EVIDENCE",
                eligible=bool(ready), complete=complete, wins=wins, evidence_units=len(valid),
                e_value=wealth, discounted_e=wealth/m, family_size=m, cutoff=cutoff,
                p_bound=bound, derivation="Fixed-alternative Bernoulli LR inversion at m/alpha",
                loss_model=economics, conservative_ev=net,
                reversible=True, promotion="FORBIDDEN",
                caveat="仅限局部，整图耦合与 ITL 收益需单独验证。" if scope == "LOCAL_PROBE" else "")


def whole_system_feedback_adjustment(cards, card_id, event, history=()):
    """Protect immediately. Counterexamples survive rollback of the deployment change."""
    card = next(c for c in cards if c["id"] == card_id)
    require(event["card_id"] == card_id and event["feedback"] and event["eligible"], "feedback")
    events = [e for e in encounters([*history, event]) if e["card_id"] == card_id]
    outcomes = [e["feedback"] for e in events]
    local = card.get("verified_scope") == "LOCAL_PROBE" and card["decision_authority"] == "RECOMMEND"
    contradiction = (local and event["scope"] == "END_TO_END" and
                     event["feedback"] in ("CONTRADICTION", "HARMFUL"))
    severe = event.get("severe_l0") or event["feedback"] == "SEVERE_L0"
    quarantine = canary_review(0, outcomes, severe) == "QUARANTINE"
    if not quarantine and not contradiction:
        return None
    op = dict(op="QUARANTINE" if quarantine else "DEMOTE", target=card_id,
              value=dict(reason=event["feedback"], feedback_id=event["episode_id"]))
    branch = dict(base=digest(cards), operations=[op])
    child = merge(cards, branch)
    return dict(delta=branch, candidate=child, inverse=inverse(cards, child),
                counterexample=dict(type="COUNTEREXAMPLE", stance="REFUTES",
                                    event=deepcopy(event), prior_digest=digest(card)))
