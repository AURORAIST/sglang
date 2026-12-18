"""Dominant-resource fairness over slots.

DRF asks which tenant is furthest above its share *relative to its weight*, and
takes a slot from that tenant. A heavy tenant with three sessions therefore
cannot crowd out a quiet tenant with one: the quiet tenant's usage-to-weight
ratio stays lower, so it is never the one chosen.

Fairness here is about who is asked to leave, not about who gets the next free
slot: admission is demand-driven, so protecting a tenant only matters if
evictions avoid it.
"""

from memledger_lab.policies.base import Policy, newest_per_tenant, oldest


class DRFPolicy(Policy):
    name = "drf"

    def select(self, candidates, context):
        if not candidates:
            raise ValueError("no candidates to evict")
        grouped = newest_per_tenant(candidates)
        tenant = max(
            grouped,
            key=lambda name: (
                context.usage.get(name, len(grouped[name]))
                / context.weights.get(name, 1.0),
                name,
            ),
        )
        return oldest(grouped[tenant]).session
