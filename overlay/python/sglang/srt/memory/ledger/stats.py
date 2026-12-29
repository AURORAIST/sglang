"""Per-session and per-tenant accounting for the MemT runtime.

The account is kept in the scheduler process, because that is the process that
ranks sessions for eviction: a counter written in the tokenizer is invisible to
the policy that is supposed to read it. The tokenizer aggregates the per-rank
answers for ``/memt/stats`` and never keeps an account of its own.

Two layers sit here on purpose:

* the flat counters (``MemoryStats``) the eviction policy and existing reports
  read;
* the scoped ledger (``ledger.scoped``), which records the same calls with full
  identity - request nonce, transaction, conversation instance - and folds them
  into request / commit / turn / conversation / tenant views. It is the only
  place that answers "what did this turn cost" or "how much of this
  conversation's prompt was reused", and it can be replayed from its journal.

Two rules matter for reconciliation:

* accounting never decides a request's result. A ledger write that fails is
  counted in ``ledger_failures`` and the event is dropped, not raised;
* events belong to a session *instance*. A reused identifier is a new
  lifecycle, so it gets a fresh partition in the ledger and fresh counters.

Tier and action names come from ``sglang.srt.ledger.accounting``. Nothing here invents new ones.
"""

from __future__ import annotations

import copy
import math
import os
from collections import OrderedDict
from dataclasses import dataclass, fields

from sglang.srt.ledger.accounting.ledger import Ledger
from sglang.srt.ledger.accounting.stores import JsonlStore
from sglang.srt.ledger.scoped import JsonlJournal, ScopedLedger
from sglang.srt.memory.ledger.cost import RESTORE
from sglang.srt.memory.ledger.interference import OnlineInterference
from sglang.srt.memory.ledger.pricing import default_migration_cost
from sglang.srt.memory.ledger.transfers import TransferRecorder
from sglang.srt.memory.lifecycle.states import (
    CommitPhase,
    IllegalTransition,
    LifecycleGuard,
    RequestPhase,
)
from sglang.srt.memory.resource import (
    Footprint,
    MoveEstimator,
    MoveMode,
    PoolKind,
)
from sglang.srt.memory.params import Params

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
    "kv_resets",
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



class Stats:
    @staticmethod
    def migration_direction(action):
        """A transfer leaving the GPU is D2H; everything else brings it back."""
        return "d2h" if action == "evict" else "h2d"

    @staticmethod
    def _observe_scoped(record, failed):
        """Expose ledger traffic on the process's existing /metrics endpoint."""
        from sglang.srt.memory.metrics import observe_ledger

        observe_ledger(record["kind"], failed=failed)

    @staticmethod
    def _json_safe(values):
        # A JSON response cannot carry inf/nan; an infinite rho is still reported
        # as "not profitable" through is_profitable.
        return {
            key: value
            if not isinstance(value, float) or math.isfinite(value)
            else None
            for key, value in values.items()
        }

    @staticmethod
    def _sum_into(target, source):
        """Add counters or nested dicts of counters; identities are not summed."""
        for key, value in source.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                if isinstance(value, dict):
                    _sum_into(target.setdefault(key, {}), value)
                else:
                    target.setdefault(key, value)
                continue
            # A field that one rank could not measure is None; adding to it would
            # raise, and treating it as zero is what a sum over ranks means here.
            target[key] = (target.get(key) or 0) + value

    @staticmethod
    def _merge_cost_model(target, source):
        """Sum additive cost fields; prices and identities come from the first rank."""
        for name in (
            "vector",
            "priced",
            "saving",
            "by_session",
            "by_tenant",
            "avoidable",
            "attribution",
        ):
            _sum_into(target.setdefault(name, {}), source.get(name) or {})
        for name in ("total_cost", "total_saving"):
            target[name] = target.get(name, 0.0) + (source.get(name) or 0.0)
        if not target.get("unit_prices"):
            target["unit_prices"] = dict(source.get("unit_prices") or {})
        if not target.get("bottleneck"):
            target["bottleneck"] = source.get("bottleneck")
        if not target.get("saving_status"):
            target["saving_status"] = source.get("saving_status")

        # Ratios and per-token rates are derived quantities: summing them across
        # ranks would multiply (not average) them, so they are rebuilt from the
        # summed primitives.
        vector = target.get("vector") or {}
        total_tokens = (vector.get("prefill_tokens") or 0) + (
            vector.get("decode_tokens") or 0
        )
        forward_ms = vector.get("compute_ms") or 0
        vector["ms_per_1k_tokens"] = (
            forward_ms / (total_tokens / 1000.0) if total_tokens > 0 else 0.0
        )
        prefill_tokens = vector.get("prefill_tokens") or 0
        vector["ms_per_1k_prefill_tokens"] = (
            (vector.get("prefill_ms") or 0) / (prefill_tokens / 1000.0)
            if prefill_tokens > 0
            else None
        )
        recomputed = vector.get("recompute_tokens") or 0
        classified = recomputed - (vector.get("unknown_recompute_tokens") or 0)
        vector["avoidable_ratio"] = (
            (vector.get("avoidable_recompute_tokens") or 0) / classified
            if classified > 0
            else None
        )
        avoidable = target.get("avoidable") or {}
        avoidable["ratio"] = vector["avoidable_ratio"]

    @staticmethod
    def merge_stats(payloads):
        """Combine per-rank accounts: counters add up, derived ratios do not."""
        sessions: dict[str, dict] = {}
        retired: dict[str, dict] = {}
        tenants: dict[str, dict] = {}
        priced_ledger = False
        tp_size = None
        cost_model = None
        ledger = None
        transfer_enabled = False
        transfer_pairs = []
        slot_observation = None
        eviction_policy = None
        tenant_resources = None
        resource_payloads = 0

        def merge_session_map(target_map, payload_map):
            for session_id, entry in (payload_map or {}).items():
                key = session_id
                existing = target_map.get(key)
                if existing is not None and existing.get("instance") != entry.get("instance"):
                    # The identifier was reused; keep the two lifecycles apart.
                    key = f"{session_id}@{entry.get('instance')}"
                target = target_map.setdefault(key, dict.fromkeys(COUNTERS, 0))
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

        for payload in payloads:
            if not isinstance(payload, dict):
                continue
            priced_ledger = priced_ledger or bool(payload.get("priced_ledger"))
            tp_size = tp_size or payload.get("tp_size")
            transfer = payload.get("transfer")
            if isinstance(transfer, dict):
                transfer_enabled = transfer_enabled or bool(transfer.get("enabled"))
                transfer_pairs.extend(transfer.get("pairs") or [])
            observation = payload.get("slot_observation")
            if isinstance(observation, dict):
                if slot_observation is None:
                    slot_observation = dict(observation)
                else:
                    for key, value in observation.items():
                        if isinstance(value, (int, float)):
                            current = slot_observation.get(key)
                            if not isinstance(current, (int, float)) or value > current:
                                slot_observation[key] = value
            policy_view = payload.get("eviction_policy")
            if isinstance(policy_view, dict):
                if eviction_policy is None:
                    eviction_policy = dict(policy_view)
                else:
                    for key, value in policy_view.items():
                        if isinstance(value, (int, float)):
                            current = eviction_policy.get(key)
                            if not isinstance(current, (int, float)) or value > current:
                                eviction_policy[key] = value
            if isinstance(payload.get("ledger"), dict):
                if ledger is None:
                    ledger = {
                        "enabled": False,
                        "run_id": None,
                        "events": 0,
                        "failures": 0,
                        "conversations": {},
                        "turns": {},
                        "requests": {},
                        "tenants": {},
                    }
                _merge_ledger(ledger, payload["ledger"])
            if isinstance(payload.get("cost_model"), dict):
                if cost_model is None:
                    cost_model = {
                        "vector": {},
                        "priced": {},
                        "saving": {},
                        "total_cost": 0.0,
                        "total_saving": 0.0,
                        "by_session": {},
                        "by_tenant": {},
                        "avoidable": {},
                        "attribution": {},
                        "unit_prices": {},
                    }
                _merge_cost_model(cost_model, payload["cost_model"])
            # Closed lifecycles are consequences of a rank, not of a session that
            # exists, so they travel in their own view instead of ``sessions``.
            merge_session_map(sessions, payload.get("sessions"))
            merge_session_map(retired, payload.get("retired"))
            for tenant_id, entry in (payload.get("tenants") or {}).items():
                _sum_into(tenants.setdefault(tenant_id, {}), entry)
            source_resources = payload.get("tenant_resources")
            if isinstance(source_resources, dict):
                resource_payloads += 1
                if tenant_resources is None:
                    tenant_resources = {
                        "schema": source_resources.get("schema", 1),
                        "read_only": True,
                        "capacity": {},
                        "tenants": {},
                        "totals": {},
                        "overflow_tenants": 0,
                        "semantics": dict(source_resources.get("semantics") or {}),
                        "fairness": copy.deepcopy(
                            source_resources.get("fairness") or {}
                        ),
                    }
                _sum_into(
                    tenant_resources["capacity"],
                    source_resources.get("capacity") or {},
                )
                _sum_into(
                    tenant_resources["tenants"],
                    source_resources.get("tenants") or {},
                )
                _sum_into(
                    tenant_resources["totals"],
                    source_resources.get("totals") or {},
                )
                tenant_resources["overflow_tenants"] += int(
                    source_resources.get("overflow_tenants") or 0
                )
                for key, value in (source_resources.get("semantics") or {}).items():
                    tenant_resources["semantics"].setdefault(key, value)
        result = {
            "sessions": sessions,
            "retired": retired,
            "tenants": tenants,
            "ledger": ledger if ledger is not None else {"enabled": False},
            "priced_ledger": priced_ledger,
            "tp_size": tp_size,
            "transfer": {
                "enabled": transfer_enabled,
                "transfers": len(transfer_pairs),
                "pairs": transfer_pairs,
            },
        }
        if cost_model is not None:
            result["cost_model"] = cost_model
        if tenant_resources is not None:
            if resource_payloads > 1:
                try:
                    from sglang.srt.memory.ledger.tenant_resources import (
                        compute_fairness,
                    )

                    tenant_resources["fairness"] = compute_fairness(tenant_resources)
                except Exception:  # noqa: BLE001 - keep the raw ledger available
                    tenant_resources.pop("fairness", None)
            result["tenant_resources"] = tenant_resources
        if slot_observation is not None:
            result["slot_observation"] = slot_observation
        if eviction_policy is not None:
            result["eviction_policy"] = eviction_policy
        return result

    @staticmethod
    def _merge_ledger(target, source):
        """Fold one rank's scoped views into another, then rebuild derived ratios.

        Counters, byte-seconds and priced costs add up; hit rates and reset rates
        are ratios, so summing them would inflate the value. They are rebuilt from
        the summed primitives instead.
        """
        target["enabled"] = bool(target.get("enabled")) or bool(source.get("enabled"))
        target["run_id"] = target.get("run_id") or source.get("run_id")
        target["events"] = target.get("events", 0) + (source.get("events") or 0)
        target["failures"] = target.get("failures", 0) + (source.get("failures") or 0)
        for section in ("conversations", "tenants"):
            for key, entry in (source.get(section) or {}).items():
                if not isinstance(entry, dict):
                    continue
                _sum_into(target[section].setdefault(key, {}), entry)
        for section in ("turns", "requests"):
            for key, entries in (source.get(section) or {}).items():
                target[section].setdefault(key, []).extend(entries or [])
        for entries in target["requests"].values():
            entries.sort(key=lambda entry: entry.get("ts_ns", 0))
            del entries[:-64]
        for entry in target["conversations"].values():
            reads = entry.get("tokens_read") or 0
            reused = entry.get("tokens_reused") or 0
            entry["token_hit_rate"] = (reused / reads) if reads else None
            commits = entry.get("commits") or 0
            resets = entry.get("kv_resets") or 0
            entry["reset_per_commit"] = (resets / commits) if commits else None
            cost = entry.get("cost") or {}
            actual = cost.get("actual") or {}
            if actual:
                cost["total_actual"] = sum(actual.values())
                cost["bottleneck"] = max(actual, key=actual.get)
        for entry in target["tenants"].values():
            if entry.get("cost"):
                entry["total_cost"] = sum(entry["cost"].values())
            reads = entry.get("tokens_read") or 0
            entry["token_hit_rate"] = (
                (entry.get("tokens_reused") or 0) / reads if reads else None
            )

    @staticmethod
    def accounting(scheduler):
        """The registry of the rank that keeps the account, else ``None``.

        Every TP rank executes the same control action, so only the first one
        writes the session-level counters: one account per DP rank, not one per TP
        rank. Migration bytes are the exception - they are per rank by definition,
        so every rank records its own shard and the reader needs ``tp_size``.
        """
        ps = getattr(scheduler, "ps", None)
        rank = getattr(ps, "attn_tp_rank", 0)
        if rank not in (0, None):
            return None
        return registry

    @staticmethod
    def account_migration(
        scheduler, session_id, migration_id, action, stats, *, request_id=None
    ):
        """One finished transfer: counters, ledger cost, and native metrics."""
        payload = stats or {}
        # The ledger's transfer price owns the cost; feed it here, in the one place
        # that already sees every finished transfer. This must happen before the
        # ledger check: a duration is a fact even when no ledger store is
        # configured.
        default_migration_cost().observe(action, float(payload.get("duration") or 0.0))
        try:
            store = accounting(scheduler)
            if store is None:
                return False
            from sglang.srt.ledger.events.schema import MigrationReason

            # The action is the reason: this tree has no idle-timeout eviction, so
            # every eviction frees capacity for a requester and every restore /
            # ensure_gpu brings rows back for a query. The evicted session's tenant
            # is the one that lost residency; the tenant that caused the pressure
            # is not in the migration envelope, so it stays unattributed.
            evicting = action in ("evict", "make_gpu_room")
            reason = (
                MigrationReason.EVICT_CAPACITY
                if evicting
                else MigrationReason.RESTORE_DEMAND
            )
            tp_size = getattr(getattr(scheduler, "ps", None), "attn_tp_size", 1)
            recorded = store.record_migration(
                session_id,
                migration_id,
                action,
                stats,
                tp_size=tp_size,
                scheduler=scheduler,
                reason=reason,
                victim_tenant_id=store.tenant(session_id) if evicting else None,
                request_id=request_id,
            )
            payload = stats or {}
            if recorded:
                from sglang.srt.memory.metrics import observe_migration

                observe_migration(
                    migration_direction(action),
                    int(payload.get("bytes") or 0),
                    float(payload.get("duration") or 0.0),
                )
            return recorded
        except Exception:  # noqa: BLE001 - a transfer already happened
            return False

    @staticmethod
    def account_migration_failure(scheduler, session_id, action, error):
        """A transfer that raised is a failure, never a cost."""
        store = accounting(scheduler)
        if store is None:
            return
        direction, _ = store.record_migration_failure(session_id, action, error)
        from sglang.srt.memory.metrics import observe_migration_failure

        observe_migration_failure(direction)

_json_safe = Stats._json_safe
_merge_cost_model = Stats._merge_cost_model
_merge_ledger = Stats._merge_ledger
_observe_scoped = Stats._observe_scoped
_sum_into = Stats._sum_into
account_migration = Stats.account_migration
account_migration_failure = Stats.account_migration_failure
accounting = Stats.accounting
merge_stats = Stats.merge_stats
migration_direction = Stats.migration_direction





import logging
logger = logging.getLogger(__name__)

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
    # Rows dropped because a published version superseded them. A hit rate hides
    # this: the same reuse can ride on very different amounts of invalidation.
    kv_resets: int = 0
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

    def __init__(self, ledger=None, scoped=None):
        self.session_stats: dict[str, MemoryStats] = {}
        # Lifecycles that ended with a close. Their final counters stay (a run's
        # post-close snapshot is where the report reads what a session did), but
        # they are no longer sessions: the live view must not list them.
        self.retired: set[str] = set()
        self.tenant_of: dict[str, str] = {}
        # Closed sessions keep their tenant here until flush_retired so the
        # post-close snapshot still attributes counters to the right tenant.
        self.retired_tenant: dict[str, str] = {}
        self.instance_of: dict[str, str] = {}
        self.ledger = (
            self._open_ledger() if ledger is None else (None if ledger is False else ledger)
        )
        self.scoped = self._open_scoped() if scoped is None else scoped
        self.interference = OnlineInterference()
        # L2: 让位决策的受益/受损转移账本，挂在真实迁移与 publish 事件上。
        self.transfers = TransferRecorder.from_environment()
        # L1: 每池观测到的换出代价，只供同池候选排序，不充当跨池价格。
        self.moves = MoveEstimator()
        # L1: 会话级 footprint（S(u)），只在放置变化时更新，不在前向路径上遍历。
        self.footprints: dict[str, Footprint] = {}
        # L2: 顺序机先跑影子模式，只记违规不改变任何结果。
        self.lifecycle = LifecycleGuard()
        self.lifecycle_mode = os.getenv("MEMT_LIFECYCLE_GUARD", "shadow")
        if self.lifecycle_mode not in {"off", "shadow", "enforce"}:
            raise ValueError("MEMT_LIFECYCLE_GUARD must be off|shadow|enforce")
        self.lifecycle_violations = 0
        self._migrations = OrderedDict()

    def _open_ledger(self):
        log_path = os.environ.get("MEMT_LEDGER_PATH")
        store = JsonlStore(log_path) if log_path else None
        return Ledger(store=store)

    def _open_scoped(self):
        """The scoped journal is opt-in: no path means memory-only views."""
        path = os.environ.get("MEMT_SCOPED_LEDGER_PATH")
        journal = None
        if path:
            max_bytes = int(
                os.environ.get("MEMT_SCOPED_LEDGER_MAX_BYTES", 64 * 1024 * 1024)
            )
            backups = int(os.environ.get("MEMT_SCOPED_LEDGER_BACKUPS", 4))
            journal = JsonlJournal(path, max_bytes=max_bytes, backups=backups)
        return ScopedLedger(journal, observer=_observe_scoped)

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
            self.retired_tenant.pop(session_id, None)
        counters = self.session_stats.setdefault(session_id, MemoryStats())
        # A create is a new lifecycle, so an identifier that a previous close
        # retired is live again.
        self.retired.discard(session_id)
        self.scoped.record("create", self.tenant(session_id), session_id, instance=instance)
        return counters

    def observe(self, session_id, tenant_id=None):
        """Return a session's counters, learning its tenant if it is new."""
        if tenant_id is not None and session_id not in self.tenant_of:
            self.tenant_of[session_id] = tenant_id
            self.retired_tenant.pop(session_id, None)
        return self.session_stats.setdefault(session_id, MemoryStats())

    def place_session(
        self,
        session_id,
        *,
        mem_bytes=0,
        kv_bytes=0,
        mamba_bytes=0,
    ):
        """登记/覆盖一个会话的三池占用；缺的维度就报 0，不猜。"""
        self.footprints[session_id] = Footprint(
            mem_bytes=max(int(mem_bytes), 0),
            mamba_bytes=max(int(mamba_bytes), 0),
            kv_bytes=max(int(kv_bytes), 0),
        )

    def drop_session(self, session_id):
        self.footprints.pop(session_id, None)

    def footprint_totals(self) -> dict:
        totals = {"sessions": len(self.footprints), "mem_bytes": 0, "kv_bytes": 0, "mamba_bytes": 0}
        for footprint in self.footprints.values():
            totals["mem_bytes"] += footprint.mem_bytes
            totals["kv_bytes"] += footprint.kv_bytes
            totals["mamba_bytes"] += footprint.mamba_bytes
        totals["total_bytes"] = totals["mem_bytes"] + totals["kv_bytes"] + totals["mamba_bytes"]
        return totals

    def track_lifecycle(self, kind, key, phase):
        """顺序检查的唯一入口：影子模式记违规，enforce 模式让错误直接失败。"""
        if self.lifecycle_mode == "off" or not key:
            return
        try:
            if kind == "request":
                current = self.lifecycle.request_phase(key)
                if current is None:
                    self.lifecycle.admit(key)
                self.lifecycle.advance_request(key, phase)
            else:
                current = self.lifecycle.commit_phase(key)
                if current is None:
                    self.lifecycle.open_commit(key)
                self.lifecycle.advance_commit(key, phase)
        except IllegalTransition:
            if self.lifecycle_mode == "enforce":
                raise
            self.lifecycle_violations += 1

    def release(self, session_id, *, tenant_id=None, instance=None):
        """Retire a session's account when its lifecycle closes.

        ``close`` is the end of the lifecycle, so the identifier must stop being
        reported as a session. The counters are kept as a retired account: the
        end-of-run snapshot every experiment writes is taken after all sessions
        closed, and the report reads migrations and KV hits from it.
        """
        if session_id not in self.session_stats or session_id in self.retired:
            return
        # The scoped ledger closes the conversation and integrates the final
        # residency interval on ``close``; without this record a session could
        # retire with closed=False and its last slot interval unbilled.
        self.scoped.record(
            "close",
            tenant_id or self.tenant(session_id),
            session_id,
            instance=instance if instance is not None else self.instance_of.get(session_id),
        )
        self.retired.add(session_id)

    def flush_retired(self):
        """Forget the counters of closed lifecycles; live sessions are kept.

        Retiring is implicit on close, so nothing clears the account by itself:
        a long-lived server would keep every session it ever served. An
        experiment that wants ``/memt/stats`` to describe only its own round
        calls this before starting one.
        """
        flushed = 0
        for session_id in self.retired:
            if self.session_stats.pop(session_id, None) is not None:
                flushed += 1
            self.tenant_of.pop(session_id, None)
            self.retired_tenant.pop(session_id, None)
            self.instance_of.pop(session_id, None)
        self.retired.clear()
        # Counterfactual history is round-scoped too; otherwise the next run
        # would inherit accesses and recoveries from the previous workload.
        self.interference.reset()
        return flushed

    def tenant(self, session_id):
        return self.tenant_of.get(
            session_id, self.retired_tenant.get(session_id, "default")
        )

    def learn_tenant(self, session_id, tenant_id):
        """Replicate a session's tenant on every attention-TP rank.

        ``tenant_of`` is also the scheduling identity: the fairness guard and
        the victim ranking group requests by it, and the ranks then run one
        batch. Counters stay owned by the rank that keeps the account, but a
        rank that cannot name a session's tenant groups it under ``default``,
        admits a different batch than its peers and blocks them in the TP
        collectives. So the binding, unlike the counters, is written everywhere.
        """
        if tenant_id:
            self.tenant_of[session_id] = tenant_id
            self.retired_tenant.pop(session_id, None)

    def forget_tenant(self, session_id):
        """Drop the replicated binding when the lifecycle ends, on every rank."""
        tenant = self.tenant_of.pop(session_id, None)
        if tenant and session_id in self.session_stats:
            # The counters stay as a retired account after close; keeping the
            # tenant here is what lets the post-close view group them correctly.
            self.retired_tenant[session_id] = tenant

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

    def record_query(
        self,
        session_id,
        tokens_read: int = 0,
        tenant_id=None,
        scheduler=None,
        *,
        prompt_tokens=None,
        reused_tokens=0,
        recomputed_tokens=0,
        nonce=None,
        turn_id=None,
        transaction_id=None,
        instance=None,
        queue_ms=0.0,
        duration_ms=0.0,
        at_ns=None,
    ):
        """A query that actually ran: one read of ``tokens_read`` tokens.

        ``prompt_tokens`` is what the model actually forwarded and
        ``reused_tokens`` is the prefix served from retained state. The scoped
        ledger needs both: a single "cache hit" count cannot tell a 4K reuse
        from a 64-token one, and only the reused share is a cached saving.
        """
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

        prompt = int(prompt_tokens if prompt_tokens is not None else tokens_read or 0)
        reused = int(reused_tokens or 0)
        self.scoped.record(
            "query",
            self.tenant(session_id),
            session_id,
            instance=instance,
            turn_id=turn_id,
            transaction_id=transaction_id,
            nonce=nonce,
            outcome="ok",
            quantities={
                "tokens": prompt,
                "reused_tokens": reused,
                "recomputed_tokens": int(recomputed_tokens or 0),
                "queue_ms": float(queue_ms or 0.0),
                "duration_ms": float(duration_ms or 0.0),
            },
        )
        if nonce:
            lifecycle = instance if instance is not None else self.instance_of.get(session_id)
            self.interference.record_access(
                f"memt|{session_id}|query|{nonce}",
                session_id,
                self.tenant(session_id),
                "query",
                lifecycle,
                at_ns,
                default_migration_cost().predict(RESTORE) * 1000.0,
            )
        from sglang.srt.memory.metrics import observe_request, observe_tokens

        observe_request("query", "ok")
        observe_tokens("read", prompt)
        observe_tokens("reused", reused)
        observe_tokens("recomputed", int(recomputed_tokens or 0))

    def record_commit(
        self,
        session_id,
        tokens_written: int = 0,
        tenant_id=None,
        *,
        reused_tokens=0,
        nonce=None,
        transaction_id=None,
        instance=None,
        duration_ms=0.0,
        kv_reset=False,
        at_ns=None,
    ):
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

        self.scoped.record(
            "commit",
            self.tenant(session_id),
            session_id,
            instance=instance,
            transaction_id=transaction_id,
            nonce=nonce,
            outcome="ok",
            quantities={
                "tokens": int(tokens_written or 0),
                "reused_tokens": int(reused_tokens or 0),
                "duration_ms": float(duration_ms or 0.0),
            },
            detail={"kv_reset": bool(kv_reset)},
        )
        if nonce:
            lifecycle = instance if instance is not None else self.instance_of.get(session_id)
            self.interference.record_access(
                f"memt|{session_id}|commit:{int(tokens_written or 0)}|{nonce}",
                session_id,
                self.tenant(session_id),
                "commit",
                lifecycle,
                at_ns,
                default_migration_cost().predict(RESTORE) * 1000.0,
            )
        from sglang.srt.memory.metrics import observe_request, observe_tokens

        observe_request("commit", "ok")
        observe_tokens("written", int(tokens_written or 0))

    def record_abort(self, session_id, operation: str, tenant_id=None, *, nonce=None, instance=None):
        """A query or commit that never produced a result: counted, not priced."""
        counters = self.observe(session_id, tenant_id)
        if operation == "commit":
            counters.commits_aborted += 1
            kind = "commit"
        else:
            counters.queries_aborted += 1
            kind = "query"
        self.scoped.record(
            kind,
            self.tenant(session_id),
            session_id,
            instance=instance,
            nonce=nonce,
            outcome="aborted",
        )
        from sglang.srt.memory.metrics import observe_request

        observe_request(kind, "aborted")

    def record_transaction(
        self,
        session_id,
        action: str,
        tenant_id=None,
        scheduler=None,
        duration_ns=0,
        *,
        transaction_id=None,
        instance=None,
        stages=None,
        kv_reset=False,
    ):
        counters = self.observe(session_id, tenant_id)

        # CL4: Record update cost if duration is provided
        if scheduler is not None and hasattr(scheduler, "cost_tracker") and duration_ns > 0:
            from sglang.srt.ledger.integration import record_update

            record_update(scheduler.cost_tracker, action, duration_ns, session_id)

        if action == "begin":
            counters.transactions_begun += 1
            self.scoped.record(
                "begin",
                self.tenant(session_id),
                session_id,
                instance=instance,
                transaction_id=transaction_id,
            )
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
            self.scoped.record(
                "publish",
                self.tenant(session_id),
                session_id,
                instance=instance,
                transaction_id=transaction_id,
                detail={"stages": stages or {}, "kv_reset": bool(kv_reset)},
                quantities={"update_ms": float(duration_ns or 0) / 1e6},
            )
            from sglang.srt.memory.metrics import observe_publish_stages

            observe_publish_stages(stages)
        elif action == "abort":
            counters.transactions_aborted += 1
            self.scoped.record(
                "abort",
                self.tenant(session_id),
                session_id,
                instance=instance,
                transaction_id=transaction_id,
                outcome="aborted",
                quantities={"update_ms": float(duration_ns or 0) / 1e6},
            )
        elif action in ("kv_reset", "reset", "kv_reclaim"):
            # Counted apart from commits: a reset is a publish that threw the
            # session's KV away instead of reusing it. A reclaim keeps the
            # logical history but still returns every physical row.
            counters.kv_resets += 1
            self.scoped.record(
                "reset",
                self.tenant(session_id),
                session_id,
                instance=instance,
                transaction_id=transaction_id,
                quantities={"update_ms": float(duration_ns or 0) / 1e6},
            )
            from sglang.srt.memory.metrics import observe_kv_reset

            observe_kv_reset()

    def record_recompute(self, session_id, tokens: int, tenant_id=None, scheduler=None, reason=None, *, instance=None):
        """Account recomputed tokens (CL3) with the reason the call site knows.

        重放也让 KV 义务结算：只有真的重算，回收才构成损害。
        """
        self.observe(session_id, tenant_id)
        self.transfers.settle(session=session_id, tokens=int(tokens or 0))
        if scheduler is not None and hasattr(scheduler, "cost_tracker"):
            from sglang.srt.ledger.integration import record_recompute

            record_recompute(
                scheduler.cost_tracker, session_id, tokens, reason=reason
            )
        self.scoped.record(
            "recompute",
            self.tenant(session_id),
            session_id,
            instance=instance,
            reason=str(getattr(reason, "value", reason)) if reason is not None else None,
            quantities={"tokens": int(tokens or 0)},
        )

    def record_kv_event(self, session_id, hit: bool, tenant_id=None, tokens: int = 0, scheduler=None, *, instance=None):
        counters = self.observe(session_id, tenant_id)
        if hit:
            counters.kv_hits += 1
        else:
            counters.kv_misses += 1
        # CL7: The same lookup is a cache-domain event; a hit saved the recompute
        # of ``tokens`` and a miss paid for it through the compute domain.
        if scheduler is not None and hasattr(scheduler, "cost_tracker"):
            from sglang.srt.ledger.integration import record_cache_lookup

            record_cache_lookup(
                scheduler.cost_tracker, session_id, hit, tokens
            )
        self.scoped.record(
            "cache",
            self.tenant(session_id),
            session_id,
            instance=instance,
            detail={"hit": bool(hit)},
            quantities={"tokens": int(tokens or 0)},
        )
        from sglang.srt.memory.metrics import observe_cache

        observe_cache(hit)

    def record_residency(self, session_id, tier, nbytes, tenant_id=None, instance=None):
        """Close the residency interval for one tier at a placement change.

        Bytes a conversation holds only change on create/publish/evict/restore/
        close, so integrating there is exact; sampling per batch would bill the
        last interval late and miss the final one entirely.
        """
        self.observe(session_id, tenant_id)
        self.scoped.record(
            "residency",
            self.tenant(session_id),
            session_id,
            instance=instance,
            tier=tier,
            quantities={"bytes": int(nbytes or 0)},
        )

    def record_migration(
        self, session_id, migration_id, action, stats=None, tenant_id=None, tp_size=1, scheduler=None,
        reason=None, trigger_tenant_id=None, victim_tenant_id=None, request_id=None,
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
        if migration_direction(action) == "h2d":
            self.interference.record_recovery(
                request_id,
                self.instance_of.get(session_id),
                migration_id,
                seconds,
            )
        
        # CL2: Record in our own cost tracker
        if scheduler is not None and hasattr(scheduler, "cost_tracker"):
            from sglang.srt.ledger.integration import record_migration

            record_migration(
                scheduler.cost_tracker,
                session_id,
                action,
                nbytes,
                int(seconds * 1e9),
                reason=reason,
                trigger_tenant_id=trigger_tenant_id,
                victim_tenant_id=victim_tenant_id,
            )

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

        self.moves.observe(PoolKind.MEM, MoveMode.SWAP, nbytes, int(seconds * 1e9))
        self._migrations[key] = None
        if len(self._migrations) > MIGRATION_JOURNAL:
            self._migrations.popitem(last=False)
        counters.migrations += 1
        counters.migration_bytes += nbytes
        counters.migration_seconds += seconds
        self.scoped.record(
            "evict" if action in ("evict", "make_gpu_room") else "restore",
            self.tenant(session_id),
            session_id,
            reason=str(getattr(reason, "value", reason)) if reason is not None else None,
            quantities={"bytes": nbytes, "seconds": seconds},
            detail={
                "direction": migration_direction(action),
                "migration_id": migration_id,
                "tp_size": int(tp_size or 1),
            },
        )
        # L2: 真实决策点。一次成功的 D2H 换出就是一笔“受损”；占用方由
        # publish/restore 侧的 take 配对，窗口内配不上就落成 unclaimed。
        if migration_direction(action) == "d2h":
            self.transfers.release(
                session=session_id,
                tenant=victim_tenant_id
                or tenant_id
                or self.tenant_of.get(
                    session_id, self.retired_tenant.get(session_id, "")
                ),
                bytes=nbytes * max(int(tp_size or 1), 1),
                cost_ns=int(seconds * 1e9),
            )
        else:
            self.transfers.take(
                session=session_id,
                tenant=tenant_id
                or self.tenant_of.get(
                    session_id, self.retired_tenant.get(session_id, "")
                ),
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
        direction = migration_direction(action)
        self.scoped.record(
            "evict" if direction == "d2h" else "restore",
            self.tenant(session_id),
            session_id,
            outcome="failed",
            reason=type(error).__name__,
            detail={"direction": direction},
        )
        return direction, type(error).__name__

    # ---- derived views ----------------------------------------------------

    def _economics(self, session_id):
        if not self.ledger:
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
            if session_id in self.retired:
                # A closed session holds no residency: ranking it as a victim
                # would spend a migration on state that no longer exists.
                continue
            entry = self._economics(session_id)
            if entry is not None:
                values[session_id] = entry["rho"]
        return values

    def get_stats(self, tp_size=None, scheduler=None):
        sessions = {}
        retired = {}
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
            (retired if session_id in self.retired else sessions)[session_id] = entry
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

        # CL5-CL8: price the unified vector and attach it per tenant. This is
        # added next to the counters; nothing above it changes meaning.
        cost_model = None
        tracker = getattr(scheduler, "cost_tracker", None) if scheduler else None
        if tracker is not None:
            from sglang.srt.ledger.integration import cost_snapshot

            cost_model = cost_snapshot(tracker, self.tenant)["cost_model"]
            for tenant_id, bucket in tenants.items():
                if tenant_id in cost_model["by_tenant"]:
                    bucket["cost"] = cost_model["by_tenant"][tenant_id]

        runtime = getattr(getattr(scheduler, "memory", None), "runtime", None)
        residency = getattr(
            getattr(runtime, "worker_sessions", None), "residency", None
        )
        gpu = getattr(residency, "gpu", None)
        gpu_slots = getattr(gpu, "published_budget", None) or getattr(
            gpu, "max_published", None
        )
        params = getattr(getattr(scheduler, "vdq", None), "params", None)
        weights = (
            params.tenant_weights if params is not None else Params.from_env().tenant_weights
        )
        scoped_snapshot = self.scoped.snapshot()
        tenant_resources = None
        if scheduler is None or accounting(scheduler) is not None:
            try:
                from sglang.srt.memory.ledger.tenant_resources import (
                    build_tenant_resources,
                )

                vdq = getattr(scheduler, "vdq", None)
                planner = getattr(vdq, "planner", None)
                residency_view = (
                    residency.tenant_resources(self.tenant)
                    if residency is not None
                    else None
                )
                tenant_resources = build_tenant_resources(
                    tenants=tenants,
                    scoped_tenants=scoped_snapshot.get("tenants"),
                    planner_resources=getattr(planner, "usage", None),
                    resource_seconds=getattr(vdq, "resource_time", None),
                    service_tenants=getattr(planner, "service", None),
                    residency=residency_view,
                    weights=weights,
                )
            except Exception:  # noqa: BLE001 - a read-only view must not break stats
                tenant_resources = None
        result = {
            "sessions": sessions,
            # Closed lifecycles keep their final counters, not their existence.
            "retired": retired,
            "tenants": tenants,
            # The scoped ledger is the request/commit/conversation view; the
            # session counters above stay as the flat compatibility shape the
            # eviction policy and existing reports read.
            "ledger": scoped_snapshot,
            "priced_ledger": self.ledger is not None,
            "interference": self.interference.snapshot(gpu_slots, weights),
            # L2: 谁被换出、谁占了腾出的槽；替代反事实的公平证据。
            "transfer": self.transfers.snapshot(),
            "transfer_semantics": {
                "benefit_ns": "legacy_allocated_victim_cost_ns",
                "counterfactual_gain_ns": None,
                "relation_weight_enabled": False,
            },
            "move_cost": self.moves.snapshot(),
            "footprint": self.footprint_totals(),
            "lifecycle": {
                "mode": self.lifecycle_mode,
                "violations": self.lifecycle_violations,
            },
            # Migration bytes are per rank; this is how many ranks moved one.
            "tp_size": tp_size,
        }
        if cost_model is not None:
            result["cost_model"] = cost_model
        if tenant_resources is not None:
            result["tenant_resources"] = tenant_resources
        # L1: 三个池的容量与占用（只读视图）。取不到就少报，不影响其余字段。
        try:
            from sglang.srt.memory.resource.adapters import pool_view

            pools = pool_view(residency, scheduler=scheduler)
            if pools:
                result["pools"] = pools
        except Exception:  # noqa: BLE001 - a read failure must not break the view
            pass
        try:
            worker = getattr(runtime, "worker_sessions", None)
            pool = getattr(worker, "pool", None)
            observe = getattr(pool, "observation_snapshot", None)
            if callable(observe):
                result["slot_observation"] = observe()
            eviction = getattr(getattr(worker, "residency", None), "eviction", None)
            policy = getattr(eviction, "policy", None)
            adaptive = getattr(policy, "adaptive_snapshot", None)
            if callable(adaptive):
                result["eviction_policy"] = adaptive()
        except Exception:  # noqa: BLE001 - observation must not break the view
            pass
        return result

    def _tenant_summary(self, tenant_id):
        if not self.ledger:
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
            "sessions": len(self.session_stats) - len(self.retired),
            "retired": len(self.retired),
            **totals,
            "ledger": self.ledger is not None,
            "scoped_events": self.scoped.events,
            "scoped_failures": self.scoped.failures,
        }


















# Process-wide account for this scheduler rank.
registry = MemoryStatsRegistry()
