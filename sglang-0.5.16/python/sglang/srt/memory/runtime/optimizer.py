"""Periodic background optimization of MemT memory placement."""

import asyncio
import logging
import os
import sys
from typing import TYPE_CHECKING

# Ensure packages directory is in path for memt_ledger
_packages_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../../../../packages/memt-ledger/src"))
if os.path.exists(_packages_path) and _packages_path not in sys.path:
    sys.path.append(_packages_path)

if TYPE_CHECKING:
    from sglang.srt.memory.runtime.service import SessionService

logger = logging.getLogger(__name__)


class PlacementOptimizer:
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
        from sglang.srt.memory.runtime.stats import registry
        if not registry.ledger:
            return

        stats = registry.get_stats()
        for session_id, session_stats in stats.items():
            economic = session_stats.get("economic", {})
            rho = economic.get("rho", 1.0)
            
            # rho < 1.0 means promotion is economically profitable
            if 0 < rho < 1.0:
                logger.info(
                    "Session %s is a candidate for promotion (rho=%.2f, n_eff=%d, n_eff_star=%d)",
                    session_id, rho, economic.get("n_eff", 0), economic.get("n_eff_star", 0)
                )
                
                # In a real "black box", we would trigger a background publish here
                # if the session is idle and we have sufficient capacity.
                # For now, we log the recommendation. 
                # To fully enable "black box" promotion, we would call:
                # await self.service.control({"action": "publish", "session": session_id, ...})
                # but that requires a lease and a valid transaction.
