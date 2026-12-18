"""Per-tenant ledger: records ops, computes costs, and derives accounting views.

Scope note: this module only accounts. It does not decide placement and does not
run experiments. Thresholds such as ``rho`` and ``n_eff_star`` are reported as
derived measurements so a later study can locate the break-even point from real
data.

Shared-tenancy note: the sharing factor ``S`` is the number of distinct tenants
that touched a partition. It is meaningful when one ledger holds all tenants
(the multi-tenant deployment). A strictly per-tenant ledger file would always
report ``S == 1``.
"""

from __future__ import annotations

import math
from collections import Counter

from .config import ledger_config
from .cost import baseline_saving, migration_cost, operation_cost
from .events import Action, LedgerEvent, action_name, now, tier_name
from .stores import EventStore, MemoryStore


class Ledger:
    def __init__(self, config=None, store: EventStore | None = None, clock=None):
        self.config = ledger_config(config)
        self.store = store if store is not None else MemoryStore()
        self._clock = clock or now

    # ---- writes -----------------------------------------------------------

    def record(
        self,
        action,
        tenant_id,
        partition_id,
        tier,
        *,
        units=1,
        from_tier=None,
        memory_id=None,
        policy_id=None,
        policy_params=None,
        ts=None,
    ):
        """Append one accounting event, computing its cost from the cost model.

        Returns the stored event, or ``None`` when the ledger is disabled.
        Risk-budget violations are recorded, never rejected: the ledger observes,
        it does not police.
        """
        if not self.config.enabled:
            return None

        verb = action_name(action)
        name = tier_name(tier)
        if not isinstance(units, (int, float)) or units <= 0:
            raise ValueError("units must be a positive number")
        units = float(units)

        if verb == Action.MIGRATE.value:
            if from_tier is None:
                raise ValueError("migrate requires from_tier")
            source = tier_name(from_tier)
            cost = migration_cost(self.config.cost, source, name, units)
            saving = 0.0
        else:
            source = None
            cost = operation_cost(self.config.cost, name, verb, units)
            saving = 0.0
            if self.config.derive_savings:
                saving = baseline_saving(
                    self.config.cost, name, verb, units, self.config.baseline_tier
                )

        risk = float(self.config.blast_radius.get(name, 0.0))
        event = LedgerEvent(
            ts=float(ts if ts is not None else self._clock()),
            tenant_id=tenant_id,
            partition_id=partition_id,
            action=verb,
            tier=name,
            cost=float(cost),
            saving=float(saving),
            units=units,
            memory_id=memory_id,
            from_tier=source,
            policy_id=policy_id,
            policy_params=dict(policy_params or {}),
            risk_level=risk,
            violates_risk_budget=risk > self.config.risk_budget,
        )
        self.store.append(event)
        return event

    def read(self, tenant_id, partition_id, tier, **kwargs):
        return self.record(Action.READ, tenant_id, partition_id, tier, **kwargs)

    def write(self, tenant_id, partition_id, tier, **kwargs):
        return self.record(Action.WRITE, tenant_id, partition_id, tier, **kwargs)

    def migrate(self, tenant_id, partition_id, from_tier, to_tier, **kwargs):
        return self.record(
            Action.MIGRATE,
            tenant_id,
            partition_id,
            to_tier,
            from_tier=from_tier,
            **kwargs,
        )

    def evict(self, tenant_id, partition_id, tier, **kwargs):
        return self.record(Action.EVICT, tenant_id, partition_id, tier, **kwargs)

    # ---- reads ------------------------------------------------------------

    def events(self, tenant_id=None):
        return self.store.events(tenant_id)

    def partitions(self, tenant_id=None):
        return sorted({event.partition_id for event in self.store.iter_events(tenant_id)})

    def tenants(self):
        return sorted({event.tenant_id for event in self.store.iter_events()})

    def tenancy_factor(self, partition_id):
        """S: how many distinct tenants share this partition."""
        tenants = {
            event.tenant_id
            for event in self.store.iter_events()
            if event.partition_id == partition_id
        }
        return len(tenants)

    def tenant_summary(self, tenant_id):
        events = self.events(tenant_id)
        by_action = Counter()
        by_tier = Counter()
        for event in events:
            by_action[event.action] += 1
            by_tier[event.tier] += 1
        duration, lam, phi = _rates(events)
        return {
            "tenant_id": tenant_id,
            "events": len(events),
            "reads": by_action[Action.READ.value],
            "writes": by_action[Action.WRITE.value],
            "migrations": by_action[Action.MIGRATE.value],
            "evictions": by_action[Action.EVICT.value],
            "cost": sum(event.cost for event in events),
            "saving": sum(event.saving for event in events),
            "by_action": dict(by_action),
            "by_tier": dict(by_tier),
            "partitions": len({event.partition_id for event in events}),
            "risk_violations": sum(1 for event in events if event.violates_risk_budget),
            "duration": duration,
            "lambda": lam,
            "phi": phi,
        }

    def partition_metrics(self, tenant_id, partition_id):
        events = [
            event
            for event in self.store.iter_events(tenant_id)
            if event.partition_id == partition_id
        ]
        duration, lam, phi = _rates(events)
        return {
            "tenant_id": tenant_id,
            "partition_id": partition_id,
            "events": len(events),
            "cost": sum(event.cost for event in events),
            "saving": sum(event.saving for event in events),
            "duration": duration,
            "lambda": lam,
            "phi": phi,
            "tenants": self.tenancy_factor(partition_id),
        }

    def tax_load(
        self,
        tenant_id,
        partition_id,
        target_tier,
        *,
        source_tier=None,
        divergence=None,
    ):
        """Derived break-even metrics for promoting a partition to ``target_tier``.

        ``rho < 1`` means promotion is, on the observed rates, cheaper than
        staying; ``n_eff_star`` is the corresponding buy-out threshold in
        effective reuse count. These are measurements, not decisions.
        """
        target = tier_name(target_tier)
        source = tier_name(source_tier or self.config.baseline_tier)
        metrics = self.partition_metrics(tenant_id, partition_id)

        d = float(divergence if divergence is not None else self.config.default_divergence)
        write_target = self.config.cost.write_cost[target]
        delta_r = self.config.cost.read_cost[source] - self.config.cost.read_cost[target]

        lam = metrics["lambda"]
        phi = metrics["phi"]
        shared = metrics["tenants"]

        n_eff = math.inf if phi <= 0 else shared * lam / phi
        n_eff_star = math.inf if delta_r <= 0 else d * write_target / delta_r
        if phi <= 0:
            rho = 0.0
        elif shared * lam <= 0 or delta_r <= 0:
            rho = math.inf
        else:
            rho = d * phi * write_target / (shared * lam * delta_r)

        return {
            "tenant_id": tenant_id,
            "partition_id": partition_id,
            "source_tier": source,
            "target_tier": target,
            "divergence": d,
            "delta_read_cost": delta_r,
            "lambda": lam,
            "phi": phi,
            "tenants": shared,
            "n_eff": n_eff,
            "n_eff_star": n_eff_star,
            "rho": rho,
        }


def _rates(events):
    """Return (duration, read rate, write rate) for a set of events."""
    if not events:
        return 0.0, 0.0, 0.0
    stamps = [event.ts for event in events]
    duration = max(stamps) - min(stamps)
    if duration <= 0:
        # A single instant still needs a unit window to produce finite rates.
        duration = 1.0
    reads = sum(1 for event in events if event.action == Action.READ.value)
    writes = sum(1 for event in events if event.action == Action.WRITE.value)
    return duration, reads / duration, writes / duration
