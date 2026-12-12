"""Per-session and per-tenant accounting for the MemT runtime.

The account is kept in the scheduler process, because that is the process that
ranks sessions for eviction: a counter written in the tokenizer is invisible to
the policy that is supposed to read it. The tokenizer aggregates the per-rank
answers for ``/memt/stats`` and never keeps an account of its own.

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
    "commits",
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
)


def migration_direction(action):
    """A transfer leaving the GPU is D2H; everything else brings it back."""
    return "d2h" if action == "evict" else "h2d"


@dataclass
class MemoryStats:
    queries: int = 0
    commits: int = 0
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

    def to_dict(self):
        return {item.name: getattr(self, item.name) for item in fields(self)}


class MemoryStatsRegistry:
    """Session, tenant and migration counters plus the optional cost ledger."""

    def __init__(self, ledger=None):
        self.session_stats: dict[str, MemoryStats] = {}
        self.tenant_of: dict[str, str] = {}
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

    def observe(self, session_id, tenant_id=None):
        """Remember which tenant a session belongs to; returns its counters."""
        if tenant_id is not None and session_id not in self.tenant_of:
            self.tenant_of[session_id] = tenant_id
        return self.session_stats.setdefault(session_id, MemoryStats())

    def tenant(self, session_id):
        return self.tenant_of.get(session_id, "default")

    def record_query(self, session_id, tokens_read: int = 0, tenant_id=None):
        stats = self.observe(session_id, tenant_id)
        stats.queries += 1
        stats.tokens_read += max(int(tokens_read or 0), 0)
        if self.ledger is not None:
            self.ledger.read(
                self.tenant(session_id), session_id, "kv", units=1.0
            )

    def record_commit(self, session_id, tokens_written: int = 0, tenant_id=None):
        stats = self.observe(session_id, tenant_id)
        stats.commits += 1
        stats.tokens_written += max(int(tokens_written or 0), 0)
        if self.ledger is not None:
            self.ledger.write(
                self.tenant(session_id), session_id, "kv", units=1.0
            )

    def record_transaction(self, session_id, action: str, tenant_id=None):
        stats = self.observe(session_id, tenant_id)
        if action == "begin":
            stats.transactions_begun += 1
        elif action == "publish":
            stats.transactions_published += 1
            if self.ledger is not None:
                # The one-off write that makes committed context resident.
                self.ledger.record(
                    "promote", self.tenant(session_id), session_id, "matrix", units=1.0
                )
        elif action == "abort":
            stats.transactions_aborted += 1

    def record_kv_event(self, session_id, hit: bool, tenant_id=None):
        stats = self.observe(session_id, tenant_id)
        if hit:
            stats.kv_hits += 1
        else:
            stats.kv_misses += 1

    def record_migration(
        self, session_id, migration_id, action, stats=None, tenant_id=None
    ):
        """Account one completed transfer, once per migration identifier.

        A retry replays the identifier, and counting it twice would inflate the
        bytes and the migration cost the policy sees.
        """
        key = (session_id, migration_id)
        if key in self._migrations:
            return False
        self._migrations[key] = None
        if len(self._migrations) > MIGRATION_JOURNAL:
            self._migrations.popitem(last=False)

        payload = stats or {}
        nbytes = max(int(payload.get("bytes") or 0), 0)
        seconds = max(float(payload.get("duration") or 0.0), 0.0)
        counters = self.observe(session_id, tenant_id)
        counters.migrations += 1
        counters.migration_bytes += nbytes
        counters.migration_seconds += seconds
        if self.ledger is not None and nbytes > 0:
            source, target = MIGRATION_TIERS[migration_direction(action)]
            self.ledger.migrate(
                self.tenant(session_id),
                session_id,
                source,
                target,
                units=nbytes / MIB,
                policy_params={
                    "bytes": nbytes,
                    "duration": seconds,
                    "migration_id": migration_id,
                    "action": action,
                },
            )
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
        metrics = self.ledger.tax_load(self.tenant(session_id), session_id, "matrix")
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

    def get_stats(self):
        sessions = {}
        tenants: dict[str, dict] = {}
        for session_id, counters in self.session_stats.items():
            entry = counters.to_dict()
            entry["tenant_id"] = self.tenant(session_id)
            economic = self._economics(session_id)
            if economic is not None:
                entry["economic"] = _json_safe(economic)
            sessions[session_id] = entry
            bucket = tenants.setdefault(
                entry["tenant_id"], dict.fromkeys(COUNTERS, 0)
            )
            for name in COUNTERS:
                bucket[name] += entry[name]
        return {
            "sessions": sessions,
            "tenants": tenants,
            "ledger": self.ledger is not None,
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


def merge_stats(payloads):
    """Combine per-rank accounts: counters add up, derived ratios do not."""
    sessions: dict[str, dict] = {}
    tenants: dict[str, dict] = {}
    ledger = False
    for payload in payloads:
        if not isinstance(payload, dict):
            continue
        ledger = ledger or bool(payload.get("ledger"))
        for session_id, entry in (payload.get("sessions") or {}).items():
            target = sessions.setdefault(session_id, dict.fromkeys(COUNTERS, 0))
            target["tenant_id"] = entry.get("tenant_id", "default")
            for name in COUNTERS:
                target[name] += entry.get(name) or 0
            if "economic" in entry and "economic" not in target:
                target["economic"] = entry["economic"]
        for tenant_id, entry in (payload.get("tenants") or {}).items():
            target = tenants.setdefault(tenant_id, dict.fromkeys(COUNTERS, 0))
            for name in COUNTERS:
                target[name] += entry.get(name) or 0
    return {"sessions": sessions, "tenants": tenants, "ledger": ledger}


def accounting(scheduler):
    """The registry of the rank that keeps the account, else ``None``.

    Every TP rank executes the same control action, so only the first one
    writes: one account per DP rank, not one per TP rank.
    """
    ps = getattr(scheduler, "ps", None)
    if getattr(ps, "attn_tp_rank", 0) not in (0, None):
        return None
    return registry


def account_migration(scheduler, session_id, migration_id, action, stats):
    """One finished transfer: counters, ledger cost, and native metrics."""
    store = accounting(scheduler)
    if store is None:
        return False
    recorded = store.record_migration(session_id, migration_id, action, stats)
    if recorded:
        from sglang.srt.memory.runtime.metrics import observe_migration

        payload = stats or {}
        observe_migration(
            migration_direction(action),
            int(payload.get("bytes") or 0),
            float(payload.get("duration") or 0.0),
        )
    return recorded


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
