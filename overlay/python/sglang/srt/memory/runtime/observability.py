"""Focused capacity, admission-wait and slot-hold instrumentation.

The existing session accounting answers *what* a session did (queries, commits,
migration bytes). This module records the few-slot diagnosis signals that span
the tokenizer service and worker pools: how long a request waited to be
admitted, why it was refused, and how long its GPU state lease was held.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter
from dataclasses import dataclass, field
from time import monotonic

DEFAULT_BUCKETS_MS = (
    0.0,
    1.0,
    5.0,
    10.0,
    25.0,
    50.0,
    100.0,
    250.0,
    500.0,
    1000.0,
    2500.0,
    5000.0,
    10000.0,
    30000.0,
)


class DurationHistogram:
    """Count/sum/max plus fixed upper-bound buckets, no unbounded sample list."""

    def __init__(self, buckets_ms=DEFAULT_BUCKETS_MS):
        self.buckets_ms = tuple(float(bucket) for bucket in buckets_ms)
        self.count = 0
        self.total_ms = 0.0
        self.max_ms = 0.0
        self._buckets = [0] * (len(self.buckets_ms) + 1)

    def observe(self, seconds):
        ms = max(float(seconds or 0.0), 0.0) * 1000.0
        self.count += 1
        self.total_ms += ms
        if ms > self.max_ms:
            self.max_ms = ms
        for index, upper in enumerate(self.buckets_ms):
            if ms <= upper:
                self._buckets[index] += 1
                break
        else:
            self._buckets[-1] += 1

    def reset(self):
        self.count = 0
        self.total_ms = 0.0
        self.max_ms = 0.0
        self._buckets = [0] * (len(self.buckets_ms) + 1)

    def percentile_ms(self, fraction):
        """Approximate upper-bound percentile from the fixed buckets."""
        if self.count <= 0:
            return None
        target = math.ceil(float(fraction) * self.count)
        cumulative = 0
        for upper, count in zip(self.buckets_ms, self._buckets):
            cumulative += count
            if cumulative >= target:
                return round(upper, 3)
        return round(self.max_ms, 3)

    def snapshot(self):
        buckets = {}
        cumulative = 0
        for upper, count in zip(self.buckets_ms, self._buckets):
            cumulative += count
            buckets[f"le_{upper:g}ms"] = cumulative
        buckets["gt_last_ms"] = self._buckets[-1]
        return {
            "count": self.count,
            "total_ms": round(self.total_ms, 3),
            "max_ms": round(self.max_ms, 3),
            "buckets": buckets,
        }

    def summary(self):
        """Compact per-tenant snapshot without the bucket map."""
        return {
            "count": self.count,
            "total_ms": round(self.total_ms, 3),
            "max_ms": round(self.max_ms, 3),
            "avg_ms": round(self.total_ms / self.count, 3) if self.count else 0.0,
            "p50_ms": self.percentile_ms(0.50),
            "p95_ms": self.percentile_ms(0.95),
        }



class Observability:
    @staticmethod
    def capacity_refusal_reason(error):
        """Normalize the worker's capacity refusals into stable reason labels."""
        message = str(error)
        if "No idle MemT GPU session can be evicted" in message:
            return "no_idle_victim"
        if "MemT placement deferred for a running Decode step" in message:
            return "placement_deferred"
        if "Transaction capacity exhausted" in message:
            return "transaction_capacity"
        if "No free MemT Published GPU slot" in message:
            return "published_slots"
        if "No free MemT state slot" in message:
            return "state_slots"
        if "Host state slot" in message or "host state" in message or "Host state pool" in message:
            return "host_slots"
        return "other"

capacity_refusal_reason = Observability.capacity_refusal_reason



@dataclass
class AdmissionWaiter:
    """One request waiting for capacity, held as first-class service state.

    The waiter is opened on the first transient capacity refusal and closed
    when the request is admitted, times out or is cancelled. It carries the
    demand the scheduler cannot see yet (tenant, session, action, reason and
    the resource being waited for), so a queue is observable while it exists
    instead of only as a counter after a client retry.
    """

    waiter: int
    tenant: str
    session: str
    action: str
    kind: str
    reason: str
    rank: int
    resource: str
    request_id: str | None = None
    instance: str | None = None
    attempts: int = 0
    opened_at: float = field(default_factory=monotonic)


@dataclass
class CapacityObservation:
    """Per-service admission and slot-hold observations for capacity tuning.

    Tenant-level waits are kept in fixed-bucket histograms rather than sample
    lists. The number of distinct tenant keys is capped so malformed or
    high-cardinality tenant IDs cannot grow the service state without bound.
    """

    admission_wait: dict = field(default_factory=dict)
    slot_hold: dict = field(default_factory=dict)
    retry_wait: DurationHistogram = field(default_factory=DurationHistogram)
    tenant_admission_wait: dict = field(default_factory=dict)
    tenant_slot_hold: dict = field(default_factory=dict)
    tenant_retry_wait: dict = field(default_factory=dict)
    tenant_overflow: int = 0
    capacity_refusals: Counter = field(default_factory=Counter)
    capacity_retries: int = 0
    capacity_retry_successes: int = 0
    capacity_timeouts: int = 0
    MAX_TENANTS: int = 512
    waiting: dict = field(default_factory=dict)
    next_waiter: int = 1
    queue_enqueued: int = 0
    queue_admitted: int = 0
    queue_timed_out: int = 0
    queue_cancelled: int = 0
    queue_errors: int = 0
    queue_overflow: int = 0
    queue_peak_depth: int = 0
    queue_wait: DurationHistogram = field(default_factory=DurationHistogram)
    tenant_queue_wait: dict = field(default_factory=dict)
    queue_config: dict = field(default_factory=dict)
    MAX_WAITERS: int = 256

    def _tenant_key(self, store, tenant):
        if tenant is None:
            return None
        key = str(tenant)
        if key not in store and len(store) >= self.MAX_TENANTS:
            self.tenant_overflow += 1
            key = "__other__"
        return key

    def _observe_tenant_operation(self, store, tenant, operation, seconds):
        key = self._tenant_key(store, tenant)
        if key is None:
            return
        histogram = store.setdefault(key, {}).setdefault(
            str(operation), DurationHistogram()
        )
        histogram.observe(seconds)

    def _observe_tenant_single(self, store, tenant, seconds):
        key = self._tenant_key(store, tenant)
        if key is None:
            return
        store.setdefault(key, DurationHistogram()).observe(seconds)

    def observe_admission_wait(self, operation, seconds, tenant=None):
        histogram = self.admission_wait.setdefault(
            str(operation), DurationHistogram()
        )
        histogram.observe(seconds)
        self._observe_tenant_operation(
            self.tenant_admission_wait, tenant, operation, seconds
        )

    def observe_slot_hold(self, operation, seconds, tenant=None):
        histogram = self.slot_hold.setdefault(str(operation), DurationHistogram())
        histogram.observe(seconds)
        self._observe_tenant_operation(
            self.tenant_slot_hold, tenant, operation, seconds
        )

    def tenant_wait_overview(self, operation="query", *, min_tenants=8, min_samples=20):
        """Compact wait-imbalance summary for the adaptive controller.

        Uses cumulative per-tenant admission-wait averages; returns ``None``
        for ``imbalance`` until enough tenants/samples exist so a cold start
        cannot trigger fairness tuning from one or two noisy requests.
        """
        averages = []
        worst = None
        samples = 0
        for tenant, operations in self.tenant_admission_wait.items():
            histogram = operations.get(str(operation))
            if histogram is None or histogram.count <= 0:
                continue
            avg_ms = histogram.total_ms / histogram.count
            averages.append(avg_ms)
            samples += histogram.count
            if worst is None or avg_ms > worst[0]:
                worst = (avg_ms, tenant, histogram.count)
        if not averages:
            return {
                "tenants": 0,
                "samples": 0,
                "median_avg_ms": None,
                "max_avg_ms": None,
                "worst_tenant": None,
                "worst_count": 0,
                "imbalance": None,
            }
        median_ms = statistics.median(averages)
        imbalance = None
        if (
            len(averages) >= min_tenants
            and samples >= min_samples
            and median_ms > 0
        ):
            imbalance = round(worst[0] / median_ms, 3)
        return {
            "tenants": len(averages),
            "samples": samples,
            "median_avg_ms": round(median_ms, 3),
            "max_avg_ms": round(worst[0], 3),
            "worst_tenant": worst[1],
            "worst_count": worst[2],
            "imbalance": imbalance,
        }

    def observe_refusal(self, error):
        return capacity_refusal_reason(error)

    def record_refusal(self, error):
        reason = self.observe_refusal(error)
        self.capacity_refusals[reason] += 1
        return reason

    def record_retry(self):
        self.capacity_retries += 1

    def record_retry_wait(self, seconds, *, success, tenant=None):
        self.retry_wait.observe(seconds)
        self._observe_tenant_single(self.tenant_retry_wait, tenant, seconds)
        if success:
            self.capacity_retry_successes += 1

    def record_timeout(self, error):
        self.capacity_refusals[capacity_refusal_reason(error)] += 1
        self.capacity_timeouts += 1

    def configure_queue(self, *, limit, fair, timeout_ms, max_waiting):
        """Expose the active admission-queue policy next to its live state."""
        self.queue_config = {
            "limit": int(limit),
            "fair": bool(fair),
            "timeout_ms": int(timeout_ms),
            "max_waiting": int(max_waiting),
        }

    def open_waiter(
        self,
        *,
        tenant,
        session,
        action,
        kind,
        reason,
        rank,
        resource,
        request_id=None,
        instance=None,
    ):
        """Register a waiting request; None means the bounded queue is full."""
        bound = int(self.queue_config.get("max_waiting", self.MAX_WAITERS))
        if len(self.waiting) >= bound:
            self.queue_overflow += 1
            return None
        key = self.next_waiter
        self.next_waiter += 1
        waiter = AdmissionWaiter(
            waiter=key,
            tenant="default" if tenant is None else str(tenant),
            session="" if session is None else str(session),
            action="" if action is None else str(action),
            kind="" if kind is None else str(kind),
            reason="" if reason is None else str(reason),
            rank=int(rank or 0),
            resource="" if resource is None else str(resource),
            request_id=None if request_id is None else str(request_id),
            instance=None if instance is None else str(instance),
        )
        self.waiting[key] = waiter
        self.queue_enqueued += 1
        self.queue_peak_depth = max(self.queue_peak_depth, len(self.waiting))
        return waiter

    def update_waiter(self, waiter_id, *, reason=None, attempts=None, kind=None, resource=None):
        waiter = self.waiting.get(waiter_id)
        if waiter is None:
            return False
        if reason is not None:
            waiter.reason = str(reason)
        if attempts is not None:
            waiter.attempts = int(attempts)
        if kind is not None:
            waiter.kind = str(kind)
        if resource is not None:
            waiter.resource = str(resource)
        return True

    def close_waiter(self, waiter_id, outcome, *, waited_seconds=0.0):
        """Record how a waiting request left the queue; returns the waiter."""
        waiter = self.waiting.pop(waiter_id, None)
        if waiter is None:
            return None
        if outcome == "admitted":
            self.queue_admitted += 1
        elif outcome == "timed_out":
            self.queue_timed_out += 1
        elif outcome == "cancelled":
            self.queue_cancelled += 1
        else:
            self.queue_errors += 1
        self.queue_wait.observe(waited_seconds)
        self._observe_tenant_single(
            self.tenant_queue_wait, waiter.tenant, waited_seconds
        )
        return waiter

    def waiting_by_tenant(self):
        counts = Counter(waiter.tenant for waiter in self.waiting.values())
        return dict(sorted(counts.items()))

    def queue_snapshot(self, *, include_tenants=True):
        now = monotonic()
        entries = sorted(self.waiting.values(), key=lambda waiter: waiter.waiter)
        waiting = [
            {
                "position": index,
                "waiter": waiter.waiter,
                "tenant": waiter.tenant,
                "session": waiter.session,
                "action": waiter.action,
                "kind": waiter.kind,
                "reason": waiter.reason,
                "rank": waiter.rank,
                "resource": waiter.resource,
                "request_id": waiter.request_id,
                "instance": waiter.instance,
                "attempts": waiter.attempts,
                "waited_ms": round(max(0.0, now - waiter.opened_at) * 1000.0, 3),
            }
            for index, waiter in enumerate(entries, start=1)
        ]
        payload = {
            "enabled": int(self.queue_config.get("limit", 0)) > 0,
            "config": dict(self.queue_config),
            "depth": len(waiting),
            "peak_depth": self.queue_peak_depth,
            "enqueued": self.queue_enqueued,
            "admitted": self.queue_admitted,
            "timed_out": self.queue_timed_out,
            "cancelled": self.queue_cancelled,
            "errors": self.queue_errors,
            "overflow": self.queue_overflow,
            "wait": self.queue_wait.snapshot(),
            "waiting": waiting,
            "by_tenant": dict(
                sorted(Counter(item["tenant"] for item in waiting).items())
            ),
            "by_reason": dict(
                sorted(Counter(item["reason"] for item in waiting).items())
            ),
            "by_kind": dict(
                sorted(Counter(item["kind"] for item in waiting).items())
            ),
            "by_action": dict(
                sorted(Counter(item["action"] for item in waiting).items())
            ),
        }
        if include_tenants:
            payload["tenant_queue_wait"] = {
                tenant: histogram.summary()
                for tenant, histogram in sorted(self.tenant_queue_wait.items())
            }
        return payload

    def reset(self):
        for histogram in self.admission_wait.values():
            histogram.reset()
        for histogram in self.slot_hold.values():
            histogram.reset()
        for tenant_operations in self.tenant_admission_wait.values():
            for histogram in tenant_operations.values():
                histogram.reset()
        for tenant_operations in self.tenant_slot_hold.values():
            for histogram in tenant_operations.values():
                histogram.reset()
        for histogram in self.tenant_retry_wait.values():
            histogram.reset()
        self.retry_wait.reset()
        self.capacity_refusals.clear()
        self.capacity_retries = 0
        self.capacity_retry_successes = 0
        self.capacity_timeouts = 0
        self.tenant_overflow = 0
        self.waiting.clear()
        self.queue_enqueued = 0
        self.queue_admitted = 0
        self.queue_timed_out = 0
        self.queue_cancelled = 0
        self.queue_errors = 0
        self.queue_overflow = 0
        self.queue_peak_depth = 0
        self.queue_wait.reset()
        for histogram in self.tenant_queue_wait.values():
            histogram.reset()

    def snapshot(self, include_tenants=True):
        payload = {
            "admission_wait": {
                operation: histogram.snapshot()
                for operation, histogram in sorted(self.admission_wait.items())
            },
            "slot_hold": {
                operation: histogram.snapshot()
                for operation, histogram in sorted(self.slot_hold.items())
            },
            "capacity_retry_wait": self.retry_wait.snapshot(),
            "capacity_refusals": dict(sorted(self.capacity_refusals.items())),
            "capacity_retries": self.capacity_retries,
            "capacity_retry_successes": self.capacity_retry_successes,
            "capacity_timeouts": self.capacity_timeouts,
            "admission_queue": self.queue_snapshot(include_tenants=include_tenants),
        }
        if include_tenants:
            payload.update(
                tenant_admission_wait={
                    tenant: {
                        operation: histogram.summary()
                        for operation, histogram in sorted(operations.items())
                    }
                    for tenant, operations in sorted(
                        self.tenant_admission_wait.items()
                    )
                },
                tenant_slot_hold={
                    tenant: {
                        operation: histogram.summary()
                        for operation, histogram in sorted(operations.items())
                    }
                    for tenant, operations in sorted(self.tenant_slot_hold.items())
                },
                tenant_retry_wait={
                    tenant: histogram.summary()
                    for tenant, histogram in sorted(self.tenant_retry_wait.items())
                },
                tenant_overflow=self.tenant_overflow,
            )
        return payload