"""Observation-driven tuning of VDQ victim ranking.

The service samples the same capacity observations used by the adaptive
working-set budget and a lightweight worker policy snapshot.  Pressure, copy
write-backs and eviction/restore ping-pong raise the cost of repeating those
mistakes; calm periods decay the hints back to the neutral VDQ baseline.
Hints are broadcast to every TP rank so victim votes stay identical.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque

from sglang.srt.memory.runtime.adaptive_budget import _delta, _observation_totals
from sglang.srt.memory.runtime.config import (
    adaptive_eviction_balance_threshold_s,
    adaptive_eviction_calm_ticks,
    adaptive_eviction_enabled,
    adaptive_eviction_high_occupancy,
    adaptive_eviction_high_wait_ms,
    adaptive_eviction_interval_ms,
)

logger = logging.getLogger(__name__)



class AdaptiveEviction:
    @staticmethod
    def _policy_totals(snapshot):
        if not isinstance(snapshot, dict):
            return {
                "restores": 0,
                "evictions": 0,
                "copy_evictions": 0,
                "pingpong_events": 0,
            }
        return {
            "restores": int(snapshot.get("restores", 0) or 0),
            "evictions": int(snapshot.get("evictions", 0) or 0),
            "copy_evictions": int(snapshot.get("copy_evictions", 0) or 0),
            "pingpong_events": int(snapshot.get("pingpong_events", 0) or 0),
        }

_policy_totals = AdaptiveEviction._policy_totals



class AdaptiveEvictionController:
    BASELINE = {
        "writeback_scale": 1.0,
        "reuse_scale": 1.0,
        "pingpong_scale": 0.0,
        "fairness_scale": 1.0,
    }
    BOUNDS = {
        "writeback_scale": (1.0, 3.0),
        "reuse_scale": (1.0, 1.5),
        "pingpong_scale": (0.0, 2.0),
        "fairness_scale": (1.0, 2.5),
    }
    UP_STEP = {
        "writeback_scale": 0.5,
        "reuse_scale": 0.25,
        "pingpong_scale": 0.5,
        "fairness_scale": 0.25,
    }
    DOWN_STEP = {
        "writeback_scale": 0.25,
        "reuse_scale": 0.25,
        "pingpong_scale": 0.5,
        "fairness_scale": 0.25,
    }
    TARGET_DEADBAND = {
        "writeback_scale": 0.5,
        "reuse_scale": 0.25,
        "pingpong_scale": 0.5,
        "fairness_scale": 0.25,
    }

    def __init__(self, service):
        self.service = service
        self._task = None
        self.hints = dict(self.BASELINE)
        self.target = dict(self.BASELINE)
        self.copy_ratio = 0.0
        self.pingpong_ratio = 0.0
        self.copy_latched = False
        self.pingpong_latched = False
        self.fairness_latched = False
        self.smoothed_balance = None
        self.total_evictions = 0
        self.last_service_totals = None
        self.last_policy_totals = None
        self.calm_ticks = 0
        self.ticks = 0
        self.actions = 0
        self.failures = 0
        self.last_action = None
        self.last_reason = None
        self.last_error = None
        self.last_metrics = {}
        self.hint_changes = {name: 0 for name in self.BOUNDS}
        self.broadcast_attempts = 0
        self.broadcast_ms_total = 0.0
        self.broadcast_ms_max = 0.0
        self.last_broadcast_ms = None
        self.last_change_at = None
        self.history = deque(maxlen=32)

    def _enabled(self):
        try:
            return adaptive_eviction_enabled()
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
        interval = adaptive_eviction_interval_ms() / 1000.0
        while True:
            await asyncio.sleep(interval)
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception as error:  # noqa: BLE001 - controller must stay alive
                self.last_error = f"{type(error).__name__}: {error}"
                logger.warning("MemT adaptive eviction tick failed: %s", self.last_error)

    @classmethod
    def _clamp(cls, hints):
        bounded = {}
        for name, (low, high) in cls.BOUNDS.items():
            value = float(hints.get(name, cls.BASELINE[name]))
            bounded[name] = max(low, min(high, value))
        return bounded

    def _record_broadcast(self, elapsed_ms):
        self.broadcast_attempts += 1
        self.last_broadcast_ms = round(elapsed_ms, 3)
        self.broadcast_ms_total += elapsed_ms
        if elapsed_ms > self.broadcast_ms_max:
            self.broadcast_ms_max = elapsed_ms

    async def _apply(self, desired, reason):
        target = self._clamp(desired)
        started = time.monotonic()
        try:
            result = await self.service.set_eviction_hints(target)
        except Exception as error:  # noqa: BLE001 - failed change keeps old hints
            self._record_broadcast((time.monotonic() - started) * 1000.0)
            self.failures += 1
            self.last_error = f"{type(error).__name__}: {error}"
            return False
        elapsed_ms = (time.monotonic() - started) * 1000.0
        self._record_broadcast(elapsed_ms)
        errors = result.get("errors") if isinstance(result, dict) else None
        if errors:
            self.failures += 1
            self.last_error = str(errors)
            return False
        old = dict(self.hints)
        self.hints = target
        self.actions += 1
        changed = [name for name in target if target[name] != old[name]]
        for name in changed:
            if name in self.hint_changes:
                self.hint_changes[name] += 1
        self.last_action = "tune"
        self.last_reason = reason
        self.last_change_at = time.time()
        self.history.append(
            {
                "old": old,
                "new": dict(target),
                "changed": changed,
                "reason": reason,
                "duration_ms": round(elapsed_ms, 3),
                "at": round(self.last_change_at, 3),
            }
        )
        return True

    async def tick(self):
        """Run one observation/decision cycle; returns an applied action or None."""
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

        wait_overview = {}
        wait_getter = getattr(observe, "tenant_wait_overview", None)
        if callable(wait_getter):
            try:
                wait_overview = wait_getter() or {}
            except Exception:  # noqa: BLE001 - diagnostics must not stop tuning
                wait_overview = {}
        totals = _observation_totals(observation)
        service_delta = {
            key: _delta(totals, self.last_service_totals, key) for key in totals
        }
        self.last_service_totals = totals
        policy_snapshot = slot.get("eviction_policy") or {}
        policy_totals = _policy_totals(policy_snapshot)
        policy_delta = {
            key: _delta(policy_totals, self.last_policy_totals, key)
            for key in policy_totals
        }
        self.last_policy_totals = policy_totals
        self.total_evictions = policy_totals["evictions"]
        self.ticks += 1

        occupancy = float(slot.get("published_budget_occupancy", 0.0) or 0.0)
        if not occupancy and slot.get("published_slots") is not None:
            budget = int(
                slot.get("published_budget_slots")
                or slot.get("published_capacity_slots")
                or 1
            )
            occupancy = float(slot.get("published_slots", 0) or 0) / max(1, budget)
        candidate_occupancy = float(slot.get("candidate_occupancy", 0.0) or 0.0)
        admission_count = service_delta["admission_count"]
        avg_wait_ms = (
            service_delta["admission_ms"] / admission_count
            if admission_count
            else 0.0
        )
        evictions = policy_delta["evictions"]
        if evictions > 0:
            tick_copy = policy_delta["copy_evictions"] / evictions
            tick_pingpong = policy_delta["pingpong_events"] / evictions
            self.copy_ratio = 0.9 * self.copy_ratio + 0.1 * tick_copy
            self.pingpong_ratio = (
                0.9 * self.pingpong_ratio + 0.1 * tick_pingpong
            )
        else:
            self.copy_ratio *= 0.98
            self.pingpong_ratio *= 0.98
        if self.copy_ratio < 0.02:
            self.copy_ratio = 0.0
        if self.pingpong_ratio < 0.02:
            self.pingpong_ratio = 0.0
        max_balance = float(policy_snapshot.get("max_balance", 0.0) or 0.0)
        if self.smoothed_balance is None:
            self.smoothed_balance = max_balance
        else:
            self.smoothed_balance = (
                0.85 * self.smoothed_balance + 0.15 * max_balance
            )
        activity = (
            evictions > 0
            or bool(slot.get("active_sessions"))
            or bool(slot.get("active_lease_refs"))
            or bool(slot.get("published_slots"))
        )
        wait_imbalance = (
            wait_overview.get("imbalance")
            if isinstance(wait_overview, dict)
            else None
        )
        self.last_metrics = {
            "occupancy": round(occupancy, 4),
            "candidate_occupancy": round(candidate_occupancy, 4),
            "refusals": service_delta["refusals"],
            "retries": service_delta["retries"],
            "timeouts": service_delta["timeouts"],
            "avg_admission_wait_ms": round(avg_wait_ms, 3),
            "evictions": evictions,
            "copy_ratio": round(self.copy_ratio, 4),
            "pingpong_ratio": round(self.pingpong_ratio, 4),
            "pingpong_events": policy_delta["pingpong_events"],
            "max_tenant_balance_s": round(max_balance, 4),
            "smoothed_balance_s": round(self.smoothed_balance, 4),
            "tenant_wait_tenants": wait_overview.get("tenants", 0),
            "tenant_wait_samples": wait_overview.get("samples", 0),
            "tenant_wait_imbalance": wait_imbalance,
            "worst_tenant_wait_avg_ms": wait_overview.get("max_avg_ms"),
            "median_tenant_wait_avg_ms": wait_overview.get("median_avg_ms"),
        }

        high_wait = adaptive_eviction_high_wait_ms()
        high_occupancy = adaptive_eviction_high_occupancy()
        busy = (
            occupancy >= high_occupancy
            or candidate_occupancy >= high_occupancy
            or (admission_count and avg_wait_ms >= high_wait)
        )

        # The 3-round 8-slot baseline showed copy ratio ~0.68, ping-pong ratio
        # ~0.80, max tenant balance ~0.009s and worst/median tenant wait
        # imbalance ~1.9x. Thresholds are calibrated to intervene on that
        # measured contention instead of waiting for pathological ratios or
        # the old 0.02s balance threshold that never fired. Interventions stay
        # bounded and latched so hints converge once rather than oscillate.
        target = dict(self.BASELINE)
        reasons = []
        if service_delta["timeouts"] > 0:
            target["writeback_scale"] = max(target["writeback_scale"], 1.5)
            target["reuse_scale"] = max(target["reuse_scale"], 1.25)
            target["pingpong_scale"] = max(target["pingpong_scale"], 0.5)
            reasons.append("timeouts")
        copy_enter = 0.65 if busy else 0.80
        copy_exit = copy_enter - 0.25
        ping_enter = 0.70 if busy else 0.85
        ping_exit = ping_enter - 0.20
        # Delay ratio-based intervention until enough evictions have been
        # observed, and use lifetime ratios. Early bursts under 8-slot
        # contention are mostly copy/ping-pong events and made v1-v8 react to
        # normal scarcity rather than a genuine policy error.
        if self.total_evictions >= 50:
            copy_ratio_total = (
                policy_totals["copy_evictions"] / self.total_evictions
            )
            pingpong_ratio_total = (
                policy_totals["pingpong_events"] / self.total_evictions
            )
            if copy_ratio_total >= copy_enter:
                self.copy_latched = True
            elif copy_ratio_total <= copy_exit:
                self.copy_latched = False
            if pingpong_ratio_total >= ping_enter:
                self.pingpong_latched = True
            elif pingpong_ratio_total <= ping_exit:
                self.pingpong_latched = False
        if self.copy_latched and self.total_evictions >= 50 and activity:
            target["writeback_scale"] = max(target["writeback_scale"], 1.5)
            reasons.append("writeback_copy")
        if self.pingpong_latched and self.total_evictions >= 50 and activity:
            target["pingpong_scale"] = max(target["pingpong_scale"], 0.5)
            target["reuse_scale"] = max(target["reuse_scale"], 1.25)
            reasons.append("pingpong")
        balance_threshold = adaptive_eviction_balance_threshold_s()
        fairness_reasons = []
        if activity:
            if self.smoothed_balance > balance_threshold:
                self.fairness_latched = True
                fairness_reasons.append("tenant_balance")
            if (
                isinstance(wait_overview, dict)
                and wait_imbalance is not None
                and float(wait_imbalance) >= 1.5
            ):
                self.fairness_latched = True
                fairness_reasons.append("tenant_wait")
            elif (
                self.fairness_latched
                and wait_imbalance is not None
                and float(wait_imbalance) <= 1.2
                and self.smoothed_balance <= balance_threshold * 0.5
            ):
                self.fairness_latched = False
        if activity and self.fairness_latched:
            # Fixed 1.5 target avoids escalations driven by feedback between
            # raw balance and fairness hints; v9's best worst-tenant ratio was
            # observed near 1.5 while higher values shifted tails elsewhere.
            target["fairness_scale"] = max(target["fairness_scale"], 1.5)
            reasons.extend(fairness_reasons or ["tenant_fairness"])
        target = self._clamp(target)
        # Deadband the committed target so noisy 2s samples do not trigger a
        # broadcast every tick; only meaningful target shifts update hints.
        for name in self.BOUNDS:
            if (
                abs(target[name] - self.target[name]) + 1e-9
                >= self.TARGET_DEADBAND[name]
            ):
                self.target[name] = target[name]

        desired = dict(self.hints)
        moved = False
        for name in self.BOUNDS:
            if self.target[name] > desired[name] + 1e-9:
                desired[name] = min(
                    self.target[name], desired[name] + self.UP_STEP[name]
                )
                moved = True
            elif self.target[name] < desired[name] - 1e-9 and reasons:
                desired[name] = max(
                    self.target[name], desired[name] - self.DOWN_STEP[name]
                )
                moved = True
        desired = self._clamp(desired)
        if moved:
            self.calm_ticks = 0
            reason = ",".join(dict.fromkeys(reasons)) or "relax"
            if await self._apply(desired, reason):
                return {
                    "action": "tune",
                    "hints": dict(self.hints),
                    "reason": reason,
                }
            return None

        if not reasons:
            self.calm_ticks += 1
            if self.calm_ticks >= adaptive_eviction_calm_ticks():
                decayed = dict(self.hints)
                for name in self.BOUNDS:
                    baseline = self.BASELINE[name]
                    if decayed[name] > baseline:
                        decayed[name] = max(
                            baseline, decayed[name] - self.DOWN_STEP[name]
                        )
                    elif decayed[name] < baseline:
                        decayed[name] = min(
                            baseline, decayed[name] + self.UP_STEP[name]
                        )
                decayed = self._clamp(decayed)
                if any(
                    abs(decayed[name] - self.hints[name]) > 1e-9
                    for name in decayed
                ):
                    self.calm_ticks = 0
                    if await self._apply(decayed, "decay"):
                        return {
                            "action": "tune",
                            "hints": dict(self.hints),
                            "reason": "decay",
                        }
                else:
                    self.calm_ticks = 0
        else:
            self.calm_ticks = 0
        return None

    def snapshot(self):
        return {
            "enabled": self._enabled(),
            "interval_ms": adaptive_eviction_interval_ms(),
            "hints": dict(self.hints),
            "target": dict(self.target),
            "ticks": self.ticks,
            "actions": self.actions,
            "failures": self.failures,
            "calm_ticks": self.calm_ticks,
            "last_action": self.last_action,
            "last_reason": self.last_reason,
            "last_error": self.last_error,
            "hint_changes": dict(self.hint_changes),
            "broadcast_attempts": self.broadcast_attempts,
            "broadcast_ms_total": round(self.broadcast_ms_total, 3),
            "broadcast_ms_max": round(self.broadcast_ms_max, 3),
            "last_broadcast_ms": self.last_broadcast_ms,
            "last_change_at": self.last_change_at,
            "last_metrics": dict(self.last_metrics),
            "history": list(self.history),
        }