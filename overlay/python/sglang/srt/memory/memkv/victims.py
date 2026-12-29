"""Victim selection: which resident session gives up its GPU state.

This is the joint mem+KV side of VDQ.  It only ranks candidates; the
eviction/release itself remains in the residency runtime, and the price of a
transfer comes from the migration module.  Keeping the ranking here means a new
policy is one class, not a branch inside the tier manager.
"""

from __future__ import annotations

import time

from sglang.srt.memory.ledger.cost import RESTORE, WRITEBACK
from sglang.srt.memory.ledger.pricing import MigrationCost, default_migration_cost
from sglang.srt.memory.memkv.ordering import RecencyOrder



class Victims:
    @staticmethod
    def reuse_weight(hits: int, age_s: float) -> float:
        """Bounded reuse heuristic from the executor, not a calibrated probability.

        An active session is certain to need its state again; an idle one decays
        with the time since it was last used.  The curve is the executor's, so a
        victim scored here is comparable to the one its scheduler would pick.
        """
        return hits / (hits + 1.0) * 0.120 / (0.120 + max(age_s, 0.0))

reuse_weight = Victims.reuse_weight



class VdqVictimPolicy(RecencyOrder):
    """Pick the victim with the cheapest joint cost, not the oldest session.

    The cost of reclaiming session ``b`` is what the system must pay to make
    progress afterwards: writing the current version back to the host when no
    same-version copy exists, plus the expected cost of restoring ``b`` the
    next time it runs, weighted by how likely that is.
    """

    def __init__(self, residency=None, migrations: MigrationCost | None = None, *, tenant_of=None):
        import os
        self.owner = tenant_of
        self.raw = os.getenv("MEMT_VDQ_RAW", "0") == "1" and tenant_of is not None
        self.claims = {}
        self.balance = {}
        self.settled = 0
        self._init_state(residency, migrations)

    def displaced(self, session, version, requester):
        if self.raw:
            h, a = self.owner(session), self.owner(requester)
            if h != a:
                self.claims[session] = (version, h, a)

    def restored(self, session, version, seconds):
        claim = self.claims.pop(session, None)
        if claim is None or claim[0] != version or seconds <= 0:
            return
        _, h, a = claim
        self.balance[h] = self.balance.get(h, 0.) + seconds
        self.balance[a] = self.balance.get(a, 0.) - seconds
        self.settled += 1

    def damage_snapshot(self):
        return {"enabled": self.raw, "net_harm_s": dict(self.balance),
                "pending": len(self.claims), "settled": self.settled}

    def _init_state(self, residency, migrations):
        super().__init__()
        self.residency = residency
        self.migrations = migrations or default_migration_cost()
        self.hits: dict[str, int] = {}
        self.seen: dict[str, float] = {}

    def on_access(self, session: str) -> None:
        super().on_access(session)
        self.hits[session] = self.hits.get(session, 0) + 1
        self.seen[session] = time.monotonic()

    def on_close(self, session: str) -> None:
        super().on_close(session)
        self.claims.pop(session, None)
        self.hits.pop(session, None)
        self.seen.pop(session, None)

    def _weight(self, session: str) -> float:
        sessions = getattr(self.residency, "sessions", None)
        if sessions is not None and sessions.has_active_request(session):
            return 1.0
        age = time.monotonic() - self.seen.get(session, 0.0)
        return reuse_weight(self.hits.get(session, 0), age)

    def _victim_cost(self, session, *, writeback, restore, replicas, cold):
        # A same-version host replica makes the write-back free; a cold
        # session has no GPU copy left to write back at all.
        copied = 0.0 if (session in replicas or session in cold) else writeback
        debt = self.balance.get(self.owner(session), 0.) if self.raw else 0.
        protection = min(restore, max(0., debt) / 5)
        return copied + self._weight(session) * restore + protection

    def order_candidates(self, eligible):
        writeback = self.migrations.predict(WRITEBACK)
        restore = self.migrations.predict(RESTORE)
        position = {
            session: index
            for index, session in enumerate(super().order_candidates(eligible))
        }
        replicas = getattr(self.residency, "replicas", {})
        cold = getattr(self.residency, "cold", {})

        def cost(session):
            return self._victim_cost(
                session,
                writeback=writeback,
                restore=restore,
                replicas=replicas,
                cold=cold,
            )

        return sorted(eligible, key=lambda session: (cost(session), position[session]))


class AdaptiveVdqVictimPolicy(VdqVictimPolicy):
    """VDQ victim ranking tuned by observed churn, copies and tenant debt.

    Observations stay local to the worker event hooks (access/restore/evict)
    and the hints broadcast by the service controller. The policy remains a
    pure ranking function of those observations, so TP ranks still pick the
    same victim.
    """

    HINT_BOUNDS = {
        "writeback_scale": (1.0, 3.0),
        "reuse_scale": (1.0, 1.5),
        "pingpong_scale": (0.0, 2.0),
        "fairness_scale": (1.0, 2.5),
    }
    BASELINE_HINTS = {
        "writeback_scale": 1.0,
        "reuse_scale": 1.0,
        "pingpong_scale": 0.0,
        "fairness_scale": 1.0,
    }

    def __init__(self, residency=None, migrations=None, *, tenant_of=None):
        super().__init__(residency, migrations, tenant_of=tenant_of)
        from sglang.srt.memory.runtime.config import (
            adaptive_eviction_pingpong_window_s,
        )

        self.hints = dict(self.BASELINE_HINTS)
        self.pingpong_window_s = adaptive_eviction_pingpong_window_s()
        self.restore_counts = {}
        self.eviction_counts = {}
        self.pingpong_counts = {}
        self.last_pingpong_at = {}
        self.last_restore_at = {}
        self.last_evict_at = {}
        self.restore_events = 0
        self.eviction_events = 0
        self.copy_evictions = 0
        self.replica_evictions = 0
        self.pingpong_events = 0
        self.hint_updates = 0
        self.hint_changes = {name: 0 for name in self.HINT_BOUNDS}

    def set_hints(self, hints):
        import math

        if not isinstance(hints, dict):
            raise ValueError("adaptive eviction hints must be a mapping")
        updated = dict(self.hints)
        for name, (low, high) in self.HINT_BOUNDS.items():
            if name not in hints:
                continue
            value = hints[name]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise ValueError(f"adaptive eviction hint {name} must be finite")
            updated[name] = max(low, min(high, float(value)))
        changed = [
            name for name in self.HINT_BOUNDS if updated[name] != self.hints[name]
        ]
        if changed:
            self.hint_updates += 1
            for name in changed:
                self.hint_changes[name] += 1
        self.hints = updated
        return dict(self.hints)

    def _weight(self, session):
        return super()._weight(session) * self.hints["reuse_scale"]

    def adaptive_writeback_scale(self):
        return self.hints["writeback_scale"]

    def adaptive_fairness_scale(self):
        return self.hints["fairness_scale"]

    def adaptive_protection(self, session, restore):
        if not self.raw:
            return 0.0
        debt = self.balance.get(self.owner(session), 0.0)
        if debt <= 0.0:
            return 0.0
        base = min(restore, debt / 5)
        scale = self.hints["fairness_scale"]
        if scale <= 1.0:
            return base
        max_debt = max(self.balance.values(), default=0.0)
        if debt < max_debt * 0.75:
            return base
        # Concentrate the fairness boost on the currently most-damaged
        # tenants and never value a victim above the cost of restoring it.
        # Exceeding the restore cap shifts eviction onto other tenants and
        # raises median latency without reliably helping the worst tenant.
        return max(base, min(restore, debt / 5 * scale))

    def adaptive_pingpong_penalty(self, session, restore):
        """Protect only sessions with observed restore->evict thrash.

        A single restore followed by eviction under scarcity is normal and is
        already ranked by VDQ reuse weight; charging a blanket recency penalty
        made every recently restored session expensive and hurt p50. Repeated
        ping-pong cycles within the observation window are the mistake signal.
        """
        scale = self.hints.get("pingpong_scale", 0.0)
        if scale <= 0 or restore <= 0:
            return 0.0
        churn = self.pingpong_counts.get(session, 0)
        last = self.last_pingpong_at.get(session)
        if last is not None and time.monotonic() - last > 2.0 * self.pingpong_window_s:
            churn = 0
        factor = min(1.0, 0.5 * churn) if churn > 0 else 0.0
        # A bounded recency term gives a just-restored session a short grace
        # period (improves median hit latency) without the extreme blanket
        # penalty that dominated VDQ ranking in v1.
        restored_at = self.last_restore_at.get(session)
        if restored_at is not None:
            age = time.monotonic() - restored_at
            if 0 <= age < self.pingpong_window_s:
                factor = min(
                    1.0,
                    factor + 0.5 * (1.0 - age / self.pingpong_window_s),
                )
        if factor <= 0:
            return 0.0
        return min(restore, restore * scale * factor)

    def _victim_cost(self, session, *, writeback, restore, replicas, cold):
        copied = (
            0.0
            if (session in replicas or session in cold)
            else writeback * self.hints["writeback_scale"]
        )
        protection = self.adaptive_protection(session, restore)
        return (
            copied
            + self._weight(session) * restore
            + protection
            + self.adaptive_pingpong_penalty(session, restore)
        )

    def restored(self, session, version, seconds):
        super().restored(session, version, seconds)
        self.restore_events += 1
        self.restore_counts[session] = self.restore_counts.get(session, 0) + 1
        self.last_restore_at[session] = time.monotonic()

    def evicted(self, session, version, *, copied=False):
        now = time.monotonic()
        self.eviction_events += 1
        self.eviction_counts[session] = self.eviction_counts.get(session, 0) + 1
        if copied:
            self.copy_evictions += 1
        else:
            self.replica_evictions += 1
        last = self.last_restore_at.get(session)
        if last is not None and now - last <= self.pingpong_window_s:
            self.pingpong_events += 1
            self.pingpong_counts[session] = (
                self.pingpong_counts.get(session, 0) + 1
            )
            self.last_pingpong_at[session] = now
        self.last_evict_at[session] = now

    def on_close(self, session):
        super().on_close(session)
        self.restore_counts.pop(session, None)
        self.eviction_counts.pop(session, None)
        self.pingpong_counts.pop(session, None)
        self.last_pingpong_at.pop(session, None)
        self.last_restore_at.pop(session, None)
        self.last_evict_at.pop(session, None)

    def adaptive_snapshot(self):
        return {
            "enabled": True,
            "hints": dict(self.hints),
            "hint_updates": self.hint_updates,
            "hint_changes": dict(self.hint_changes),
            "restores": self.restore_events,
            "evictions": self.eviction_events,
            "copy_evictions": self.copy_evictions,
            "replica_evictions": self.replica_evictions,
            "pingpong_events": self.pingpong_events,
            "max_balance": max(
                (max(0.0, value) for value in self.balance.values()),
                default=0.0,
            ),
            "tracked_sessions": len(self.restore_counts),
        }


class FairVictimPolicy(RecencyOrder):
    """Shared resource view for policies that divide published GPU slots."""

    def __init__(self, residency=None, *, weights=None, tenant_of=None):
        super().__init__()
        self.residency = residency
        self.weights = dict(weights or {})
        if tenant_of is None:
            from sglang.srt.memory.adapters import tenant_of as resolve_tenant

            tenant_of = resolve_tenant
        self.tenant_of = tenant_of

    def _context(self, eligible):
        baseline = super().order_candidates(eligible)
        grouped = {}
        for session in eligible:
            grouped.setdefault(self.tenant_of(session), []).append(session)
        resources = (
            self.residency.tenant_resources(self.tenant_of)
            if self.residency is not None
            else None
        )
        if resources is None:
            usage = {tenant: len(sessions) for tenant, sessions in grouped.items()}
            capacity = len(eligible)
        else:
            usage = resources["gpu"]["used_slots"]
            capacity = resources["gpu"]["capacity_slots"]
        weights = dict(self.weights)
        for tenant in (*usage, *grouped):
            weights.setdefault(tenant, 1.0)
        total = sum(weights.values()) or 1.0
        shares = {
            tenant: capacity * weight / total for tenant, weight in weights.items()
        }
        return baseline, grouped, usage, shares

    @staticmethod
    def _first_from(tenant, grouped, baseline):
        chosen = set(grouped[tenant])
        return next(session for session in baseline if session in chosen)

    @staticmethod
    def _put_first(first, baseline):
        return [first, *(session for session in baseline if session != first)]


class DRFVictimPolicy(FairVictimPolicy):
    """Evict from the tenant with the highest GPU-slot usage per unit weight."""

    def order_candidates(self, eligible):
        if not eligible:
            return []
        baseline, grouped, usage, _ = self._context(eligible)
        tenant = max(
            grouped,
            key=lambda name: (
                usage.get(name, 0) / self.weights.get(name, 1.0),
                name,
            ),
        )
        return self._put_first(self._first_from(tenant, grouped, baseline), baseline)


class SpaceFairVictimPolicy(FairVictimPolicy):
    """Protect tenants at or below their weighted GPU-slot share when possible."""

    def order_candidates(self, eligible):
        if not eligible:
            return []
        baseline, grouped, usage, shares = self._context(eligible)
        over = {
            tenant: usage.get(tenant, 0) - shares.get(tenant, 0.0)
            for tenant in grouped
        }
        over = {tenant: value for tenant, value in over.items() if value > 0}
        if not over:
            return baseline
        tenant = max(over, key=lambda name: (over[name], name))
        return self._put_first(self._first_from(tenant, grouped, baseline), baseline)