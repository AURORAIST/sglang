"""Per-tenant service ledger used by the admission decision.

The ledger answers one question: how much of the shared resource clock has this
tenant consumed recently, per session it is offering?  It is a scheduling
signal, never billing: no price is applied here and nothing is persisted.  It
knows nothing about requests, batches or memory; callers hand it seconds and a
tenant name.
"""

from __future__ import annotations


class TenantLedger:
    def __init__(self, halflife_s: float):
        self.halflife_s = halflife_s
        # Ledger seconds accumulated within the half-life window.
        self.value: dict[str, float] = {}
        # Wall time of the last decay for a tenant.
        self.stamp: dict[str, float] = {}

    def decay(self, tenant: str, now: float) -> float:
        """Age one tenant's ledger towards zero at the configured half-life."""
        current = self.value.get(tenant, 0.0)
        stamp = self.stamp.get(tenant)
        if stamp is not None and self.halflife_s > 0 and now > stamp:
            current *= 0.5 ** ((now - stamp) / self.halflife_s)
        self.value[tenant] = current
        self.stamp[tenant] = now
        return current

    def charge(self, tenant: str, seconds: float, now: float) -> float:
        self.value[tenant] = self.decay(tenant, now) + seconds
        self.stamp[tenant] = now
        return self.value[tenant]

    def normalized(self, tenant: str, counts: dict[str, int], now: float) -> float:
        """Divide by active tenant weights (legacy probes may pass concurrency)."""
        return self.decay(tenant, now) / max(1e-12, counts.get(tenant, 1) or 1)

    def floor(self, counts: dict[str, int], now: float) -> float:
        """Cheapest normalised ledger among the tenants that compete for time."""
        if not counts:
            return 0.0
        return min(self.normalized(tenant, counts, now) for tenant in counts)

    def reenter(self, tenant: str, floor: float, concurrency: int, now: float) -> None:
        """No credit for idle time: a returning tenant starts at the floor."""
        self.value[tenant] = max(
            self.decay(tenant, now), floor * max(1e-12, concurrency or 1)
        )

    def snapshot(self) -> dict:
        return {tenant: round(value, 4) for tenant, value in self.value.items()}
