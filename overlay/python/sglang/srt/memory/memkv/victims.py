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


def reuse_weight(hits: int, age_s: float) -> float:
    """Bounded reuse heuristic from the executor, not a calibrated probability.

    An active session is certain to need its state again; an idle one decays
    with the time since it was last used.  The curve is the executor's, so a
    victim scored here is comparable to the one its scheduler would pick.
    """
    return hits / (hits + 1.0) * 0.120 / (0.120 + max(age_s, 0.0))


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
            # A same-version host replica makes the write-back free; a cold
            # session has no GPU copy left to write back at all.
            copied = 0.0 if (session in replicas or session in cold) else writeback
            debt = self.balance.get(self.owner(session), 0.) if self.raw else 0.
            protection = min(restore, max(0., debt) / 5)
            return copied + self._weight(session) * restore + protection

        return sorted(eligible, key=lambda session: (cost(session), position[session]))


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
