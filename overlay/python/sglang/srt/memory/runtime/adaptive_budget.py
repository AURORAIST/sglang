"""Observation-driven adaptor for the published GPU working-set budget.

The physical StatePool stays fixed for the lifetime of the worker. The
predictable knob is the published working-set budget inside that provisioned
pool: grow it when admission observations show pressure, and shrink it only
after sustained low occupancy with no refusals, retries or timeouts. All
changes are applied to every TP/DP rank through the memory control channel.
"""

from __future__ import annotations

import asyncio
import logging
from collections import deque

from sglang.srt.memory.runtime.config import (
    adaptive_budget_cooldown_ticks,
    adaptive_budget_enabled,
    adaptive_budget_high_occupancy,
    adaptive_budget_high_wait_ms,
    adaptive_budget_initial_slots,
    adaptive_budget_interval_ms,
    adaptive_budget_low_occupancy,
    adaptive_budget_low_ticks,
    adaptive_budget_min_slots,
    adaptive_budget_step_slots,
)

logger = logging.getLogger(__name__)



class AdaptiveBudget:
    @staticmethod
    def _observation_totals(observation):
        admission = observation.get("admission_wait") or {}
        admission_count = 0
        admission_ms = 0.0
        for histogram in admission.values():
            if isinstance(histogram, dict):
                admission_count += int(histogram.get("count", 0) or 0)
                admission_ms += float(histogram.get("total_ms", 0.0) or 0.0)
        refusals = sum(
            int(value or 0)
            for value in (observation.get("capacity_refusals") or {}).values()
        )
        retry_wait = observation.get("capacity_retry_wait") or {}
        return {
            "refusals": refusals,
            "timeouts": int(observation.get("capacity_timeouts", 0) or 0),
            "retries": int(observation.get("capacity_retries", 0) or 0),
            "admission_count": admission_count,
            "admission_ms": admission_ms,
            "retry_wait_count": int(retry_wait.get("count", 0) or 0),
            "retry_wait_ms": float(retry_wait.get("total_ms", 0.0) or 0.0),
        }

    @staticmethod
    def _delta(current, previous, key):
        if previous is None:
            return current.get(key, 0)
        value = current.get(key, 0) - previous.get(key, 0)
        # A retired/flush resets observations; treat the new value as the delta.
        if value < 0:
            return current.get(key, 0)
        return value

_delta = AdaptiveBudget._delta
_observation_totals = AdaptiveBudget._observation_totals





class AdaptiveBudgetController:
    def __init__(self, service):
        self.service = service
        self._task = None
        self.provisioned_slots = None
        self.min_slots = None
        self.current_slots = None
        self.last_totals = None
        self.low_ticks = 0
        self.cooldown = 0
        self.ticks = 0
        self.actions = 0
        self.increases = 0
        self.decreases = 0
        self.failures = 0
        self.last_action = None
        self.last_reason = None
        self.last_error = None
        self.last_metrics = {}
        self.history = deque(maxlen=32)

    def _enabled(self):
        try:
            return adaptive_budget_enabled()
        except ValueError as error:
            self.last_error = str(error)
            return False

    def start(self):
        if not self._enabled():
            return
        if self._task is not None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._task = loop.create_task(self._loop())

    async def stop(self):
        task = self._task
        self._task = None
        if task is None or task.done():
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    async def _loop(self):
        interval = adaptive_budget_interval_ms() / 1000.0
        while True:
            await asyncio.sleep(interval)
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception as error:  # noqa: BLE001 - controller must stay alive
                self.last_error = f"{type(error).__name__}: {error}"
                logger.warning("MemT adaptive budget tick failed: %s", self.last_error)

    async def _apply(self, slots, reason, *, count_action=True):
        try:
            result = await self.service.set_published_budget(int(slots))
        except Exception as error:  # noqa: BLE001 - failed change leaves budget alone
            self.failures += 1
            self.last_error = f"{type(error).__name__}: {error}"
            return False
        errors = result.get("errors") if isinstance(result, dict) else None
        if errors:
            self.failures += 1
            self.last_error = str(errors)
            return False
        old = self.current_slots
        self.current_slots = int(slots)
        if count_action:
            self.actions += 1
            if old is not None and self.current_slots > old:
                self.increases += 1
            elif old is not None and self.current_slots < old:
                self.decreases += 1
        self.last_action = (
            "increase"
            if old is not None and self.current_slots > old
            else "decrease"
            if old is not None and self.current_slots < old
            else "initialize"
        )
        self.last_reason = reason
        self.history.append(
            {
                "action": self.last_action,
                "old_slots": old,
                "new_slots": self.current_slots,
                "reason": reason,
            }
        )
        return True

    async def tick(self):
        """Run one observation/decision cycle; returns the applied action or None."""
        if not self._enabled():
            return None
        probe = getattr(self.service, "slot_observation", None)
        if callable(probe):
            slot = await probe()
            observe = getattr(self.service, "observations", None)
            observation = {}
            if observe is not None and hasattr(observe, "snapshot"):
                try:
                    observation = observe.snapshot(include_tenants=False)
                except TypeError:
                    observation = observe.snapshot()
            if not slot:
                stats = await self.service.rank_stats()
                observation = stats.get("capacity_observation") or observation
                slot = stats.get("slot_observation") or {}
        else:
            stats = await self.service.rank_stats()
            observation = stats.get("capacity_observation") or {}
            slot = stats.get("slot_observation") or {}

        ceiling = int(slot.get("published_capacity_slots") or 0)
        if ceiling <= 0:
            capacity = await self.service._effective_capacity()
            ceiling = int((capacity or {}).get("resident_slots") or 0)
        if ceiling <= 0:
            self.last_error = "effective resident capacity unavailable"
            return None
        floor = max(1, min(adaptive_budget_min_slots(), ceiling))
        if self.provisioned_slots != ceiling or self.min_slots != floor:
            self.provisioned_slots = ceiling
            self.min_slots = floor
            if self.current_slots is not None:
                self.current_slots = max(floor, min(ceiling, self.current_slots))

        if self.current_slots is None:
            reported = slot.get("published_budget_slots")
            if reported is not None:
                self.current_slots = max(floor, min(ceiling, int(reported)))
            else:
                initial = adaptive_budget_initial_slots()
                desired = (
                    ceiling
                    if initial <= 0
                    else max(floor, min(ceiling, initial))
                )
                if not await self._apply(desired, "initialize", count_action=False):
                    return None

        totals = _observation_totals(observation)
        occupancy = float(slot.get("published_budget_occupancy", 0.0) or 0.0)
        if not occupancy and slot.get("published_slots") is not None:
            occupancy = float(slot.get("published_slots", 0) or 0) / max(
                1, self.current_slots or 1
            )

        delta = {
            key: _delta(totals, self.last_totals, key)
            for key in totals
        }
        self.last_totals = totals
        self.ticks += 1
        admission_count = delta["admission_count"]
        avg_wait_ms = (
            delta["admission_ms"] / admission_count if admission_count else 0.0
        )
        self.last_metrics = {
            "occupancy": round(occupancy, 4),
            "current_slots": self.current_slots,
            "provisioned_slots": ceiling,
            "admission_count": admission_count,
            "avg_admission_wait_ms": round(avg_wait_ms, 3),
            "refusals": delta["refusals"],
            "retries": delta["retries"],
            "timeouts": delta["timeouts"],
        }

        high_wait = adaptive_budget_high_wait_ms()
        high_occupancy = adaptive_budget_high_occupancy()
        pressure = []
        if delta["timeouts"] > 0:
            pressure.append("timeouts")
        if delta["refusals"] > 0:
            pressure.append("refusals")
        if delta["retries"] > 0:
            pressure.append("retries")
        if admission_count and avg_wait_ms >= high_wait:
            pressure.append("admission_wait")
        if admission_count and occupancy >= high_occupancy:
            pressure.append("occupancy")

        if self.cooldown > 0:
            self.cooldown -= 1
            return None

        if pressure:
            self.low_ticks = 0
            if self.current_slots < ceiling:
                # The physical pool is already provisioned to the ceiling, so
                # once observations show admission pressure there is no reason
                # to ramp one slot at a time; raise the working-set budget to
                # the ceiling immediately and reclaim it slowly on idle load.
                target = ceiling
                if await self._apply(target, "increase:" + ",".join(pressure)):
                    self.cooldown = adaptive_budget_cooldown_ticks()
                    return {"action": "increase", "slots": target, "reason": self.last_reason}
            return None

        low_occupancy = adaptive_budget_low_occupancy()
        active_sessions = int(slot.get("active_sessions", 0) or 0)
        if (
            occupancy <= low_occupancy
            and admission_count == 0
            and active_sessions == 0
            and self.current_slots > floor
        ):
            self.low_ticks += 1
            required = adaptive_budget_low_ticks()
            if self.low_ticks >= required:
                step = adaptive_budget_step_slots()
                target = max(floor, self.current_slots - step)
                if await self._apply(target, "decrease:low_occupancy"):
                    self.cooldown = adaptive_budget_cooldown_ticks()
                    self.low_ticks = 0
                    return {
                        "action": "decrease",
                        "slots": target,
                        "reason": self.last_reason,
                    }
        else:
            self.low_ticks = 0
        return None

    def snapshot(self):
        try:
            enabled = adaptive_budget_enabled()
        except ValueError:
            enabled = False
        return {
            "enabled": enabled,
            "interval_ms": adaptive_budget_interval_ms(),
            "min_slots": self.min_slots,
            "max_slots": self.provisioned_slots,
            "current_slots": self.current_slots,
            "last_action": self.last_action,
            "last_reason": self.last_reason,
            "last_metrics": dict(self.last_metrics),
            "ticks": self.ticks,
            "actions": self.actions,
            "increases": self.increases,
            "decreases": self.decreases,
            "failures": self.failures,
            "last_error": self.last_error,
            "low_pressure_ticks": self.low_ticks,
            "cooldown_ticks": self.cooldown,
            "history": list(self.history),
        }