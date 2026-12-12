"""Per-session and per-tenant accounting for the MemT runtime.

The account is kept in the scheduler process, because that is the process that
ranks sessions for eviction: a counter written in the tokenizer is invisible to
the policy that is supposed to read it. The tokenizer aggregates the per-rank
answers for ``/memt/stats`` and never keeps an account of its own.

Two rules matter for reconciliation:

* accounting never decides a request's result. A ledger write that fails is
  counted in ``ledger_failures`` and the event is dropped, not raised;
* events belong to a session *instance*. A reused identifier is a new
  lifecycle, so it gets a fresh partition in the ledger and fresh counters.

Tier and action names come from ``memt_ledger``. Nothing here invents new ones.
"""

from __future__ import annotations

import math
import os
from collections import OrderedDict
from dataclasses import dataclass, fields

try:
    # Installed distribution (packages/memt-ledger). A relative sys.path guess
    # silently disabled accounting whenever the tree depth changed, which is
    # worse than refusing to start, so there is no fallback path here.
    from memt_ledger.ledger import Ledger
    from memt_ledger.stores import JsonlStore
except ImportError:  # pragma: no cover - depends on the deployment
    Ledger = None
    JsonlStore = None

# MemT's own memory is the "matrix" tier. State parked in host memory is
# accounted against the retrieval baseline: it has to be re-materialised before
# it can be read again.
MIGRATION_TIERS = {"d2h": ("matrix", "retrieval"), "h2d": ("retrieval", "matrix")}
MIB = 1024 * 1024
# A retried migration replays its identifier; this bounds the receipt journal.
MIGRATION_JOURNAL = 4096

COUNTERS = (
    "queries",
    "queries_aborted",
    "commits",
    "commits_aborted",
    "tokens_read",
    "tokens_written",
    "kv_hits",
    "kv_misses",
    "transactions_begun",
    "transactions_published",
    "transactions_aborted",
    "migrations",
    "migration_bytes",
    "migration_seconds",
    "migration_failures",
    "ledger_failures",
    "cost",
    "saving",
)


def migration_direction(action):
    """A transfer leaving the GPU is D2H; everything else brings it back."""
    return "d2h" if action == "evict" else "h2d"


@dataclass
class MemoryStats:
    queries: int = 0
    queries_aborted: int = 0
    commits: int = 0
    commits_aborted: int = 0
    tokens_read: int = 0
    tokens_written: int = 0
    kv_hits: int = 0
    kv_misses: int = 0
    transactions_begun: int = 0
    transactions_published: int = 0
    transactions_aborted: int = 0
    migrations: int = 0
    migration_bytes: int = 0
    migration_seconds: float = 0.0
    migration_failures: int = 0
    ledger_failures: int = 0
    cost: float = 0.0
    saving: float = 0.0

    def to_dict(self):
        return {item.name: getattr(self, item.name) for item in fields(self)}


class MemoryStatsRegistry:
    """Session, tenant and migration counters plus the optional cost ledger."""

    def __init__(self, ledger=None):
        self.session_stats: dict[str, MemoryStats] = {}
        self.tenant_of: dict[str, str] = {}
        self.instance_of: dict[str, str] = {}
        self.ledger = self._open_ledger() if ledger is None else ledger
        self._migrations = OrderedDict()

    def _open_ledger(self):
        log_path = os.environ.get("MEMT_LEDGER_PATH")
        if Ledger is None:
            if log_path:
                # Accounting asked for but impossible: failing here beats a
                # deployment that silently serves without a cost ledger.
                raise RuntimeError(
                    "MEMT_LEDGER_PATH is set but memt_ledger is not importable; "
                    "install packages/memt-ledger into this environment"
                )
            return None
        store = JsonlStore(log_path) if log_path else None
        return Ledger(store=store)

    # ---- bookkeeping ------------------------------------------------------

    def bind(self, session_id, tenant_id=None, instance=None):
        """Bind an identifier to the tenant and instance that own it.

        Identifiers are reusable. A create with the same identifier but a new
        instance is a different lifecycle: its counters start from zero and its
        ledger events go to a partition the previous owner cannot collide with,
        so a second tenant never inherits the first tenant's history.
        """
        if instance is not None and self.instance_of.get(session_id) != instance:
            self.instance_of[session_id] = instance
            self.session_stats[session_id] = MemoryStats()
        if tenant_id is not None:
            self.tenant_of[session_id] = tenant_id
        return self.session_stats.setdefault(session_id, MemoryStats())

    def observe(self, session_id, tenant_id=None):
        """Return a session's counters, learning its tenant if it is new."""
        if tenant_id is not None and session_id not in self.tenant_of:
            self.tenant_of[session_id] = tenant_id
        return self.session_stats.setdefault(session_id, MemoryStats())

    def tenant(self, session_id):
        return self.tenant_of.get(session_id, "default")

    def partition(self, session_id):
        """The ledger partition of this lifecycle, not just of the identifier."""
        instance = self.instance_of.get(session_id)
        return session_id if instance is None else f"{session_id}@{instance}"

    def _emit(self, counters, call):
        """Append one ledger event; a failed append is counted, never raised.

        Accounting must not decide whether a request or a migration succeeded,
        and a ledger that is down must not hide the raw counters either - the
        discrepancy stays visible in ``ledger_failures``.
        """
        try:
            event = call()
        except Exception:  # noqa: BLE001 - the ledger is a sink, not a gate
            counters.ledger_failures += 1
            return None
        if event is not None:
            counters.cost += event.cost
            counters.saving += event.saving
        return event

    def record_query(self, session_id, tokens_read: int = 0, tenant_id=None):
        """A query that actually ran: one read of ``tokens_read`` tokens."""
        counters = self.observe(session_id, tenant_id)
        units = float(max(int(tokens_read or 0), 1))
        if self.ledger is not None:
            self._emit(
                counters,
                lambda: self.ledger.read(
                    self.tenant(session_id), self.partition(session_id), "kv", units=units
                ),
            )
        counters.queries += 1
        counters.tokens_read += max(int(tokens_read or 0), 0)

    def record_commit(self, session_id, tokens_written: int = 0, tenant_id=None):
        """A commit that completed: one write of ``tokens_written`` tokens."""
        counters = self.observe(session_id, tenant_id)
        units = float(max(int(tokens_written or 0), 1))
        if self.ledger is not None:
            self._emit(
                counters,
                lambda: self.ledger.write(
                    self.tenant(session_id), self.partition(session_id), "kv", units=units
                ),
            )
        counters.commits += 1
        counters.tokens_written += max(int(tokens_written or 0), 0)

    def record_abort(self, session_id, operation: str, tenant_id=None):
        """A query or commit that never produced a result: counted, not priced."""
        counters = self.observe(session_id, tenant_id)
        if operation == "commit":
            counters.commits_aborted += 1
        else:
            counters.queries_aborted += 1

    def record_transaction(self, session_id, action: str, tenant_id=None):
        counters = self.observe(session_id, tenant_id)
        if action == "begin":
            counters.transactions_begun += 1
        elif action == "publish":
            counters.transactions_published += 1
            if self.ledger is not None:
                # The one-off write that makes committed context resident.
                self._emit(
                    counters,
                    lambda: self.ledger.record(
                        "promote",
                        self.tenant(session_id),
                        self.partition(session_id),
                        "matrix",
                        units=1.0,
                    ),
                )
        elif action == "abort":
            counters.transactions_aborted += 1

    def record_kv_event(self, session_id, hit: bool, tenant_id=None):
        counters = self.observe(session_id, tenant_id)
        if hit:
            counters.kv_hits += 1
        else:
            counters.kv_misses += 1

    def record_migration(
        self, session_id, migration_id, action, stats=None, tenant_id=None, tp_size=1
    ):
        """Account one completed transfer, once per migration identifier.

        The ledger append comes first: the receipt is only remembered once the
        event is durable, so a retry of the same identifier can still record it
        after a failed append instead of being swallowed as a duplicate.

        ``bytes`` is this rank's shard. ``tp_size`` says how many ranks moved
        their own shard, which is what a group total has to be built from.
        """
        key = (session_id, migration_id)
        if key in self._migrations:
            return False

        payload = stats or {}
        nbytes = max(int(payload.get("bytes") or 0), 0)
        seconds = max(float(payload.get("duration") or 0.0), 0.0)
        counters = self.observe(session_id, tenant_id)
        if self.ledger is not None and nbytes > 0:
            source, target = MIGRATION_TIERS[migration_direction(action)]
            event = self._emit(
                counters,
                lambda: self.ledger.migrate(
                    self.tenant(session_id),
                    self.partition(session_id),
                    source,
                    target,
                    units=nbytes / MIB,
                    policy_params={
                        "bytes": nbytes,
                        "duration": seconds,
                        "migration_id": migration_id,
                        "action": action,
                        "tp_size": int(tp_size or 1),
                    },
                ),
            )
            if event is None:
                # Nothing durable was written: leave the receipt unclaimed so a
                # retry can still account this transfer.
                return False

        self._migrations[key] = None
        if len(self._migrations) > MIGRATION_JOURNAL:
            self._migrations.popitem(last=False)
        counters.migrations += 1
        counters.migration_bytes += nbytes
        counters.migration_seconds += seconds
        return True

    def record_migration_failure(self, session_id, action, error, tenant_id=None):
        """A transfer that did not finish is a failure, never a cost.

        Failed attempts are not deduplicated: a replay of the same identifier
        is another attempt, and the retry that finally succeeds still has to be
        accounted with its own identifier.
        """
        counters = self.observe(session_id, tenant_id)
        counters.migration_failures += 1
        return migration_direction(action), type(error).__name__

    # ---- derived views ----------------------------------------------------

    def _economics(self, session_id):
        if self.ledger is None:
            return None
        metrics = self.ledger.tax_load(
            self.tenant(session_id), self.partition(session_id), "matrix"
        )
        if metrics["lambda"] <= 0 and metrics["phi"] <= 0:
            # No read and no write history: there is no break-even to report.
            return None
        return {
            "rho": metrics["rho"],
            "n_eff": metrics["n_eff"],
            "n_eff_star": metrics["n_eff_star"],
            "delta_read_cost": metrics["delta_read_cost"],
            "is_profitable": metrics["rho"] < 1.0,
        }

    def economics(self):
        """Tax load per session, for the placement policy.

        Higher rho means a write-heavy session whose resident copy has not paid
        for itself: that is the one to evict first.
        """
        values = {}
        for session_id in self.session_stats:
            entry = self._economics(session_id)
            if entry is not None:
                values[session_id] = entry["rho"]
        return values

    def get_stats(self, tp_size=None):
        sessions = {}
        tenants: dict[str, dict] = {}
        for session_id, counters in self.session_stats.items():
            entry = counters.to_dict()
            entry["tenant_id"] = self.tenant(session_id)
            entry["partition_id"] = self.partition(session_id)
            if session_id in self.instance_of:
                entry["instance"] = self.instance_of[session_id]
            economic = self._economics(session_id)
            if economic is not None:
                entry["economic"] = _json_safe(economic)
            # Migration bytes are this rank's shard; the group moved tp_size
            # shards. Kept as a separate field so nobody reads the shard as the
            # whole transfer.
            entry["migration_group_bytes"] = entry["migration_bytes"] * (tp_size or 1)
            sessions[session_id] = entry
            bucket = tenants.setdefault(
                entry["tenant_id"], dict.fromkeys(COUNTERS, 0)
            )
            for name in COUNTERS:
                bucket[name] += entry[name]
            bucket["migration_group_bytes"] = (
                bucket.get("migration_group_bytes", 0)
                + entry["migration_group_bytes"]
            )

        for tenant_id, bucket in tenants.items():
            summary = self._tenant_summary(tenant_id)
            if summary is not None:
                # Cost, saving and the per-action/per-tier breakdown come from
                # the ledger, the only place that keeps the priced events.
                bucket["ledger"] = summary
        return {
            "sessions": sessions,
            "tenants": tenants,
            "ledger": self.ledger is not None,
            # Migration bytes are per rank; this is how many ranks moved one.
            "tp_size": tp_size,
        }

    def _tenant_summary(self, tenant_id):
        if self.ledger is None:
            return None
        try:
            summary = self.ledger.tenant_summary(tenant_id)
        except Exception:  # noqa: BLE001 - a read failure must not break the view
            return None
        return {
            "events": summary["events"],
            "cost": summary["cost"],
            "saving": summary["saving"],
            "by_action": summary["by_action"],
            "by_tier": summary["by_tier"],
            "risk_violations": summary["risk_violations"],
        }

    def summary(self):
        """Totals only, for the audit endpoint."""
        totals = dict.fromkeys(COUNTERS, 0)
        for counters in self.session_stats.values():
            for name in COUNTERS:
                totals[name] += getattr(counters, name)
        return {
            "sessions": len(self.session_stats),
            **totals,
            "ledger": self.ledger is not None,
        }


def _json_safe(values):
    # A JSON response cannot carry inf/nan; an infinite rho is still reported
    # as "not profitable" through is_profitable.
    return {
        key: value
        if not isinstance(value, float) or math.isfinite(value)
        else None
        for key, value in values.items()
    }


def _sum_into(target, source):
    """Add counters or nested dicts of counters; identities are not summed."""
    for key, value in source.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            if isinstance(value, dict):
                _sum_into(target.setdefault(key, {}), value)
            else:
                target.setdefault(key, value)
            continue
        target[key] = target.get(key, 0) + value


def merge_stats(payloads):
    """Combine per-rank accounts: counters add up, derived ratios do not."""
    sessions: dict[str, dict] = {}
    tenants: dict[str, dict] = {}
    ledger = False
    tp_size = None
    for payload in payloads:
        if not isinstance(payload, dict):
            continue
        ledger = ledger or bool(payload.get("ledger"))
        tp_size = tp_size or payload.get("tp_size")
        for session_id, entry in (payload.get("sessions") or {}).items():
            key = session_id
            existing = sessions.get(key)
            if existing is not None and existing.get("instance") != entry.get("instance"):
                # The identifier was reused; keep the two lifecycles apart.
                key = f"{session_id}@{entry.get('instance')}"
            target = sessions.setdefault(key, dict.fromkeys(COUNTERS, 0))
            for name in COUNTERS:
                target[name] += entry.get(name) or 0
            for name in ("tenant_id", "partition_id", "instance"):
                if name in entry:
                    target[name] = entry[name]
            target["migration_group_bytes"] = (
                target.get("migration_group_bytes", 0)
                + (entry.get("migration_group_bytes") or 0)
            )
            if "economic" in entry and "economic" not in target:
                target["economic"] = entry["economic"]
        for tenant_id, entry in (payload.get("tenants") or {}).items():
            _sum_into(tenants.setdefault(tenant_id, {}), entry)
    return {
        "sessions": sessions,
        "tenants": tenants,
        "ledger": ledger,
        "tp_size": tp_size,
    }


def accounting(scheduler):
    """The registry of the rank that keeps the account, else ``None``.

    Every TP rank executes the same control action, so only the first one
    writes the session-level counters: one account per DP rank, not one per TP
    rank. Migration bytes are the exception - they are per rank by definition,
    so every rank records its own shard and the reader needs ``tp_size``.
    """
    ps = getattr(scheduler, "ps", None)
    if getattr(ps, "attn_tp_rank", 0) not in (0, None):
        return None
    return registry


def account_migration(scheduler, session_id, migration_id, action, stats):
    """One finished transfer: counters, ledger cost, and native metrics."""
    try:
        store = accounting(scheduler)
        if store is None:
            return False
        tp_size = getattr(getattr(scheduler, "ps", None), "attn_tp_size", 1)
        recorded = store.record_migration(
            session_id, migration_id, action, stats, tp_size=tp_size
        )
        if recorded:
            from sglang.srt.memory.runtime.metrics import observe_migration

            payload = stats or {}
            observe_migration(
                migration_direction(action),
                int(payload.get("bytes") or 0),
                float(payload.get("duration") or 0.0),
            )
        return recorded
    except Exception:  # noqa: BLE001 - a transfer already happened
        return False


def account_migration_failure(scheduler, session_id, action, error):
    """A transfer that raised is a failure, never a cost."""
    store = accounting(scheduler)
    if store is None:
        return
    direction, _ = store.record_migration_failure(session_id, action, error)
    from sglang.srt.memory.runtime.metrics import observe_migration_failure

    observe_migration_failure(direction)


# Process-wide account for this scheduler rank.
registry = MemoryStatsRegistry()
