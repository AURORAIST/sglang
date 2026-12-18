"""Order eligible MemT sessions by their logical access history or economic value."""

from collections import OrderedDict
from collections.abc import Sequence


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
    """Evict the session with the highest tax load first.

    ``rho`` is the ledger's break-even ratio: a session whose resident copy has
    cost more writes than its reads saved has ``rho > 1`` and is the first to
    go; a session that pays for itself has ``rho < 1`` and stays. Sessions with
    no history keep their LRU position, which is why the LRU order is the
    tie-break rather than the whole answer.
    """

    def order_candidates(self, eligible: Sequence[str]) -> list[str]:
        from sglang.srt.memory.runtime.stats import registry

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
