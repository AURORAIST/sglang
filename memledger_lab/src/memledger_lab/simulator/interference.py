"""One-sided interference: what a tenant paid because others shared the GPU.

The definition is the report's:

    phi_i = max(0, C_i^actual - C_i^isolated) / N_i

``C`` is *recovery cost only* -- the milliseconds a request spends paying for a
miss, not its own prefill or decode. Charging total latency instead would count
a tenant's own long histories as interference and make the metric meaningless.

``C_i^isolated`` is the counterfactual: this tenant alone, with the slots its
weight entitles it to, replaying the same arrivals in the same order. That is
what the per-tenant :class:`AccessStack` computes: on every access, is the
session still inside an LRU cut at the tenant's own quota? If not, the tenant
would have paid a migration anyway and the miss is not interference.

Assumption, stated where it can be checked: a session evicted from the GPU is
assumed resident on the host in the counterfactual, because a tenant's host
quota scales with the same weight as its slot quota. Ignoring it would let the
counterfactual evict a session into nothing, overstate ``C_i^isolated``, and
flatter every policy.
"""

from __future__ import annotations

from dataclasses import dataclass

from memledger_lab.simulator.access_stack import AccessStack


@dataclass(frozen=True)
class Interference:
    tenant: str
    requests: int
    actual_recovery_ms: float
    isolated_recovery_ms: float
    phi_ms: float

    def to_dict(self):
        return {
            "tenant": self.tenant,
            "requests": self.requests,
            "actual_recovery_ms": self.actual_recovery_ms,
            "isolated_recovery_ms": self.isolated_recovery_ms,
            "phi_ms": self.phi_ms,
        }


def quotas(gpu_slots, weights, *, tenants=None):
    """Slots per tenant by weight, floored at one and never over-subscribed."""
    names = sorted(tenants if tenants is not None else weights)
    if not names:
        raise ValueError("no tenants")
    if gpu_slots < 1:
        raise ValueError("gpu_slots must be positive")
    total = sum(weights.get(name, 1.0) for name in names)
    shares = {name: gpu_slots * weights.get(name, 1.0) / total for name in names}
    result = {name: max(1, int(share)) for name, share in shares.items()}
    while sum(result.values()) > gpu_slots:
        # Take from the largest share so small tenants keep their floor.
        name = max(result, key=lambda key: (result[key] - shares[key], key))
        if result[name] <= 1:
            break
        result[name] -= 1
    return result


def isolated_recovery(arrivals, quota, *, migration_ms):
    """Recovery milliseconds each tenant would pay with ``quota`` slots alone."""
    stacks = {}
    totals = {}
    requests = {}
    for arrival in sorted(arrivals, key=lambda item: (item.at_ms, item.session, item.op)):
        tenant = arrival.tenant
        stack = stacks.setdefault(tenant, AccessStack())
        tenant_quota = quota.get(tenant, 1)
        if (
            arrival.session in stack
            and not stack.within(arrival.session, tenant_quota)
        ):
            totals[tenant] = totals.get(tenant, 0.0) + migration_ms
        stack.touch(arrival.session)
        if arrival.op == "query":
            requests[tenant] = requests.get(tenant, 0) + 1
    return totals, requests


def measure(result, arrivals, *, quota, migration_ms):
    """Per-tenant phi for one simulated run."""
    tenants = {event.tenant for event in result.events}
    missing = sorted(tenants - set(quota))
    if missing:
        raise ValueError(
            f"quota is missing tenants {missing}; every tenant needs a quota or "
            "the counterfactual silently defaults to one slot"
        )
    isolated, isolated_requests = isolated_recovery(
        arrivals, quota, migration_ms=migration_ms
    )
    actual = {}
    requests = {}
    for event in result.events:
        if event.op != "query":
            continue
        actual[event.tenant] = actual.get(event.tenant, 0.0) + event.recovery_ms
        requests[event.tenant] = requests.get(event.tenant, 0) + 1
    rows = []
    for tenant in sorted(requests):
        count = requests[tenant]
        if isolated_requests.get(tenant, 0) != count:
            raise AssertionError(
                f"counterfactual lost requests for {tenant}: "
                f"{isolated_requests.get(tenant, 0)} != {count}"
            )
        isolated_ms = isolated.get(tenant, 0.0)
        phi = max(0.0, actual[tenant] - isolated_ms) / count if count else 0.0
        rows.append(
            Interference(
                tenant=tenant,
                requests=count,
                actual_recovery_ms=actual[tenant],
                isolated_recovery_ms=isolated_ms,
                phi_ms=phi,
            )
        )
    return rows


def summary(rows):
    if not rows:
        return {"phi_mean_ms": 0.0, "phi_max_ms": 0.0, "phi_worst": None}
    worst = max(rows, key=lambda item: item.phi_ms)
    return {
        "phi_mean_ms": sum(item.phi_ms for item in rows) / len(rows),
        "phi_max_ms": worst.phi_ms,
        "phi_worst": worst.tenant,
    }
