"""Local, append-only ticket history. Only explicit requests open a database."""
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

from .cards import DOMAINS, number


def external_dir(path):
    root = Path(path).resolve()
    if root.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("state must be outside mk_sim")
    root.mkdir(parents=True, exist_ok=True)
    return root


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def digest(value):
    return sha256(encode(value).encode()).hexdigest()


@dataclass(frozen=True)
class Scope:
    revision: str
    domain: str
    conditions: str
    endpoint: str
    validation_scope: str

    def __post_init__(self):
        if (self.domain not in DOMAINS or not all(asdict(self).values()) or
                self.endpoint not in ("main_graph_ms", "step_itl_ms", "outside_ms", "delta_main_graph_ms")):
            raise ValueError("invalid candidate scope")


class Ledger:
    def __init__(self, state_dir):
        self.path = external_dir(state_dir) / "ledger.sqlite"
        if self.path.is_symlink():
            raise ValueError("unsafe ledger path")
        with self.transaction() as db:
            db.execute("CREATE TABLE IF NOT EXISTS sealed (id TEXT PRIMARY KEY, scope TEXT, body TEXT, hash TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS results (id TEXT PRIMARY KEY, status TEXT, receipt TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS history (scope TEXT, domain TEXT, card TEXT, state TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS votes (domain TEXT, card TEXT, receipt TEXT, harmful INTEGER, "
                       "UNIQUE(domain,card,receipt))")

    @contextmanager
    def transaction(self):
        db = sqlite3.connect(self.path)
        try:
            with db:
                db.execute("BEGIN IMMEDIATE")
                yield db
        finally:
            db.close()

    def seal(self, scope, raw, baseline_ms, env_fingerprint, margin_ms, budget, cards=()):
        if (not env_fingerprint or not number(raw.get(scope.endpoint)) or not number(baseline_ms)
                or not number(margin_ms) or margin_ms < 0 or type(budget) is not int or budget <= 0):
            raise ValueError("invalid freeze")
        key = asdict(scope)
        ticket = dict(ticket_id=uuid4().hex, scope=key, raw_prediction=raw, baseline_ms=baseline_ms,
                      env_fingerprint=env_fingerprint, margin_ms=margin_ms, budget=budget,
                      matched_card_ids=sorted(set(cards)), created_at=datetime.now(timezone.utc).isoformat(),
                      state="SEALED")
        with self.transaction() as db:
            db.execute("INSERT INTO sealed VALUES (?,?,?,?)",
                       (ticket["ticket_id"], encode(key), encode(ticket), digest(ticket)))
        return dict(ticket, freeze_sha256=digest(ticket))

    def pending(self, scope):
        with self.transaction() as db:
            return self._pending(db, encode(asdict(scope)))

    @staticmethod
    def _pending(db, key):
        return bool(db.execute("SELECT 1 FROM sealed LEFT JOIN results USING(id) "
                               "WHERE scope=? AND status IS NULL", (key,)).fetchone())

    def promote(self, scope, card):
        """Explicit review action. Quarantine cannot be undone by promotion."""
        key = encode(asdict(scope))
        with self.transaction() as db:
            if self._pending(db, key) or card in self._quarantined(db, scope.domain):
                raise ValueError("pending or quarantined")
            row = db.execute("SELECT state FROM history WHERE scope=? AND card=? ORDER BY rowid DESC LIMIT 1",
                             (key, card)).fetchone()
            state = {"PROPOSED": "SHADOW", "SHADOW": "ADVISORY"}.get(row[0] if row else "PROPOSED")
            if not state:
                raise ValueError("no further promotion")
            db.execute("INSERT INTO history VALUES (?,?,?,?)", (key, scope.domain, card, state))
            return state

    @staticmethod
    def _quarantined(db, domain):
        return {r[0] for r in db.execute("SELECT card FROM history WHERE domain=? AND state='QUARANTINED'",
                                         (domain,))}

    def quarantined(self, domain):
        with self.transaction() as db:
            return self._quarantined(db, domain)

    def record(self, ticket_id, receipt):
        from .feedback import record_silicon_observation
        with self.transaction() as db:
            row = db.execute("SELECT scope,body,hash FROM sealed WHERE id=?", (ticket_id,)).fetchone()
            if not row or db.execute("SELECT 1 FROM results WHERE id=?", (ticket_id,)).fetchone():
                raise ValueError("unknown or settled ticket")
            key, body, checksum = row
            t = json.loads(body)
            if digest(t) != checksum or encode(t["scope"]) != key:
                raise ValueError("damaged freeze")
            scope = Scope(**t["scope"])
            metric = scope.endpoint
            obs = receipt.get(metric)
            margin = t["margin_ms"]
            status = "TECHNICAL_INVALID"
            feedback = None
            if (number(obs) and receipt.get("endpoint") == metric and receipt.get("endpoint_match", True) is True
                    and receipt.get("revision", scope.revision) == scope.revision
                    and receipt.get("validation_scope", scope.validation_scope) == scope.validation_scope
                    and receipt.get("domain", scope.domain) == scope.domain
                    and receipt.get("env_fingerprint") == t["env_fingerprint"]
                    and receipt.get("changed_knobs") == 1 and receipt.get("parity_passed") is True):
                context = dict(receipt, metric=metric, noise_ms=margin, ticket_id=ticket_id,
                               family=scope.domain, endpoint_match=True)
                feedback = record_silicon_observation(t["raw_prediction"], receipt, context, emit=False)
                if not set(feedback["gates"]) - {"within_margin"}:
                    gain = t["baseline_ms"] - obs
                    status = "NEAR_TIE" if abs(gain) <= margin else "SUCCESS" if gain > 0 else "FAILURE"
                    votes = receipt.get("card_feedback", {})
                    for card, vote in votes.items():
                        if card not in t["matched_card_ids"] or vote not in ("helpful", "harmful", "severe_l0"):
                            raise ValueError("invalid attribution")
                        db.execute("INSERT INTO votes VALUES (?,?,?,?)",
                                   (scope.domain, card, receipt["receipt_sha256"], vote != "helpful"))
                        recent = db.execute("SELECT harmful FROM votes WHERE domain=? AND card=? "
                                            "ORDER BY rowid DESC LIMIT 5", (scope.domain, card))
                        if vote == "severe_l0" or sum(x[0] for x in recent) >= 2:
                            db.execute("INSERT INTO history VALUES (?,?,?,?)",
                                       (key, scope.domain, card, "QUARANTINED"))
                    if not feedback["gates"]:
                        feedback = record_silicon_observation(t["raw_prediction"], receipt, context,
                                                              state_dir=self.path.parent)
            db.execute("INSERT INTO results VALUES (?,?,?)", (ticket_id, status, encode(receipt)))
            return dict(ticket_id=ticket_id, state=status, feedback=feedback)
