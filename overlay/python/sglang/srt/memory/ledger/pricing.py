"""Cost of moving one session's memory between GPU and host.

Only the price lives here; the transfer itself stays in the residency runtime,
which already records every finished migration through ``account_migration``.
That funnel calls ``observe`` so the prior is corrected by what the device
actually did, and the victim policy reads ``predict`` instead of hard-coding a
number in two places.
"""

from __future__ import annotations

from sglang.srt.memory.ledger.cost import ActionCost, ActionKey, RESTORE, WRITEBACK

# Runtime action -> the direction whose price it corrects.
DIRECTIONS = {
    "evict": WRITEBACK,
    "make_gpu_room": WRITEBACK,
    "writeback": WRITEBACK,
    "restore": RESTORE,
    "ensure_gpu": RESTORE,
    "make_gpu": RESTORE,
}


class MigrationCost:
    def __init__(self, writeback_ms: float, restore_ms: float, alpha=0.2, clip=0.25):
        self.cost = ActionCost(
            {
                ActionKey(WRITEBACK): writeback_ms / 1000.0,
                ActionKey(RESTORE): restore_ms / 1000.0,
            },
            alpha=alpha,
            clip=clip,
        )

    def predict(self, direction: str) -> float:
        key = ActionKey(WRITEBACK if direction == WRITEBACK else RESTORE)
        return self.cost.predict(key)

    def observe(self, action: str, seconds: float) -> None:
        """Fold one finished transfer into the matching direction."""
        direction = DIRECTIONS.get(action)
        if direction is None or seconds <= 0:
            return
        key = ActionKey(WRITEBACK if direction == WRITEBACK else RESTORE)
        self.cost.observe(key, seconds)

    def snapshot(self) -> dict:
        return self.cost.snapshot()


# One price table per process: the victim policy prices a transfer with the
# same numbers the transfer funnel records, so the two cannot drift apart.
_DEFAULT: MigrationCost | None = None



class Pricing:
    @staticmethod
    def default_migration_cost() -> MigrationCost:
        global _DEFAULT
        if _DEFAULT is None:
            from sglang.srt.memory.params import Params

            config = Params.from_env()
            _DEFAULT = MigrationCost(
                config.writeback_ms,
                config.restore_ms,
                alpha=config.alpha,
                clip=config.clip,
            )
        return _DEFAULT

default_migration_cost = Pricing.default_migration_cost

