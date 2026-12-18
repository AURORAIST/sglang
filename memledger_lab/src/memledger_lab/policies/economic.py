"""Evict the session that has cost the most writes per token read.

This is the engine's ``EconomicPolicy`` in simulation form: ``rho`` is writes over
reads, higher rho is evicted first, and LRU order breaks ties so a session with no
history still follows recency instead of scoring as infinitely expensive.
"""

from memledger_lab.policies.base import Policy, oldest


class EconomicPolicy(Policy):
    name = "economic"

    def select(self, candidates, context):
        if not candidates:
            raise ValueError("no candidates to evict")
        best = max(candidates, key=lambda item: (item.rho, -item.last_access))
        tied = [item for item in candidates if item.rho == best.rho]
        return (best if len(tied) == 1 else oldest(tied)).session
