"""Economic victim ranking: evict the session with the highest tax load first.

``rho`` is the ledger's break-even ratio: a session whose resident copy has cost
more writes than its reads saved has ``rho > 1`` and is the first to go; a
session that pays for itself has ``rho < 1`` and stays.  Sessions with no
history keep their LRU position, which is why the recency order is the tie-break
rather than the whole answer.
"""

from __future__ import annotations

from collections.abc import Sequence

from sglang.srt.memory.memkv.ordering import RecencyOrder


class EconomicPolicy(RecencyOrder):
    def order_candidates(self, eligible: Sequence[str]) -> list[str]:
        from sglang.srt.memory.ledger.stats import registry

        if registry.ledger is None:
            return super().order_candidates(eligible)

        position = {
            session: index
            for index, session in enumerate(super().order_candidates(eligible))
        }
        rho = registry.economics()
        # Higher rho first; unknown loads stay neutral and follow LRU.
        return sorted(
            eligible,
            key=lambda session: (-rho.get(session, 1.0), position[session]),
        )
