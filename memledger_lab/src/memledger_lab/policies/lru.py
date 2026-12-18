"""Least recently used, the baseline every other policy must beat."""

from memledger_lab.policies.base import Policy, oldest


class LRUPolicy(Policy):
    name = "lru"

    def select(self, candidates, context):
        if not candidates:
            raise ValueError("no candidates to evict")
        return oldest(candidates).session
