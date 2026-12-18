"""Weighted fair share with a protection floor.

The difference from DRF is the *floor*, not the ordering: a tenant at or below
its share is excluded from the candidate set while any other tenant is above its
own. DRF can still take the last slot from an under-served tenant if that tenant
happens to have the highest ratio; Space-Fair cannot, which is the property a
quiet tenant's p99 depends on.
"""

from memledger_lab.policies.base import Policy, newest_per_tenant, oldest


class SpaceFairPolicy(Policy):
    name = "space-fair"

    def select(self, candidates, context):
        if not candidates:
            raise ValueError("no candidates to evict")
        grouped = newest_per_tenant(candidates)
        overshoot = {
            tenant: context.usage.get(tenant, len(items)) - context.share(tenant)
            for tenant, items in grouped.items()
        }
        over = {tenant: value for tenant, value in overshoot.items() if value > 0}
        if not over:
            return oldest(candidates).session
        tenant = max(over, key=lambda name: (over[name], name))
        return oldest(grouped[tenant]).session
