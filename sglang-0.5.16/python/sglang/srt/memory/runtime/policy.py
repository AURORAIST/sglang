"""Order eligible MemT sessions by their logical access history or economic value."""

from collections import OrderedDict
from collections.abc import Sequence
from typing import Optional


class LRUPolicy:
    def __init__(self):
        self.unused = OrderedDict()
        self.recent = OrderedDict()

    def on_create(self, session: str) -> None:
        self.unused[session] = None

    def on_access(self, session: str) -> None:
        self.unused.pop(session, None)
        self.recent[session] = None
        self.recent.move_to_end(session)

    def on_close(self, session: str) -> None:
        self.unused.pop(session, None)
        self.recent.pop(session, None)

    def order_candidates(self, eligible: Sequence[str]) -> list[str]:
        remaining = dict.fromkeys(eligible)
        ordered = []
        for history in (self.unused, self.recent):
            for session in history:
                if session in remaining:
                    del remaining[session]
                    ordered.append(session)
        # Also support sessions registered before policy initialization.
        return [*remaining, *ordered]


class EconomicPolicy(LRUPolicy):
    """Rank candidates by their tax load (rho) and net benefit.
    
    Sessions with high rho (expensive context tax) are kept; sessions with
    low benefit or high relative write cost are evicted first.
    """
    
    def __init__(self):
        super().__init__()
        from sglang.srt.memory.runtime.stats import registry
        self.registry = registry

    def order_candidates(self, eligible: Sequence[str]) -> list[str]:
        if not self.registry.ledger:
            return super().order_candidates(eligible)
            
        # Get economic insights for all eligible sessions
        stats = self.registry.get_stats()
        
        def rank_key(session_id: str):
            session_stats = stats.get(session_id, {})
            economic = session_stats.get("economic", {})
            # rho < 1.0 means profitable (keep it), rho > 1.0 means expensive (evict it)
            # We want to evict HIGHER rho first if they are > 1.0, 
            # but if they are profitable, we prioritize keeping them.
            # Default rho is 1.0 (neutral)
            rho = economic.get("rho", 1.0)
            
            # Simple ranking:
            # 1. Non-profitable sessions (rho > 1.0) ranked by rho (higher is worse)
            # 2. Profitable sessions (rho <= 1.0) ranked by rho (lower is better, so higher rank)
            # To evict first, we want the "worst" sessions at the front of the list.
            return -rho 

        # Sort by economic value (worst first)
        ordered = sorted(eligible, key=rank_key, reverse=True)
        return ordered
