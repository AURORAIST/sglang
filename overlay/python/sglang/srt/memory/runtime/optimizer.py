"""Periodic background optimization of MemT memory placement."""

import asyncio
import logging
from typing import TYPE_CHECKING

from sglang.srt.memory.runtime.config import prefetch_enabled

if TYPE_CHECKING:
    from sglang.srt.memory.runtime.service import SessionService

logger = logging.getLogger(__name__)


class PlacementOptimizer:
    """Move cheap-to-read sessions back to the GPU while nobody is using them.

    The optimizer reads the account the schedulers keep and acts only through
    the session protocol: it takes the lease of an idle session, restores it,
    and gives the lease back. It never publishes, because a publish closes a
    transaction the client still owns.
    """

    def __init__(self, service: "SessionService", interval: float = 60.0):
        self.service = service
        self.interval = interval
        self._task: asyncio.Task | None = None

    def start(self):
        if self._task is not None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # Construction happens before the HTTP server's event loop runs; the
            # HTTP layer calls start() again from its startup hook.
            return
        self._task = loop.create_task(self._loop())
        logger.info("MemT Placement Optimizer started with interval %.1fs", self.interval)

    async def stop(self):
        if self._task is None:
            return
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass
        self._task = None
        logger.info("MemT Placement Optimizer stopped")

    async def _loop(self):
        while True:
            try:
                await asyncio.sleep(self.interval)
                await self.optimize()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Error in MemT Placement Optimizer loop: %s", e, exc_info=True)

    async def optimize(self):
        stats = await self.service.rank_stats()
        if not stats.get("priced_ledger"):
            return

        for session_id, session_stats in stats["sessions"].items():
            economic = session_stats.get("economic") or {}
            rho = economic.get("rho")
            if not isinstance(rho, (int, float)):
                continue

            # rho < 1.0 means the resident copy has already paid for itself, so
            # keeping it on the GPU is the cheaper placement.
            if not 0 < rho < 1.0:
                continue
            logger.info(
                "Session %s is a candidate for promotion (rho=%.2f, n_eff=%s, n_eff_star=%s)",
                session_id,
                rho,
                economic.get("n_eff"),
                economic.get("n_eff_star"),
            )
            if prefetch_enabled():
                await self.service.prefetch(session_id)
