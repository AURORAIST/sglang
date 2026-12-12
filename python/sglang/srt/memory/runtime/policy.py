"""Order eligible MemT sessions by their logical access history."""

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
