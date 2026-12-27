"""Recency bookkeeping shared by every victim-ranking algorithm.

The base knows session names only: create, access, close, and an order for the
eligible ones.  It holds no reference to the residency runtime, so the
algorithms in ``scheduler`` and the joint mem/KV victim policy can extend it
without importing one another.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence


class RecencyOrder:
    def __init__(self):
        # Never used since creation, then a least-recently-used tail.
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
