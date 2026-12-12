"""Bounded-label Prometheus instruments for MemT placement.

SGLang already exports prometheus_client in multiprocess mode, so these
instruments show up on the server's existing ``/metrics`` endpoint instead of a
second one. Labels stay bounded by construction: session and tenant identities
are never label values, only the direction and the outcome are.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_METRICS = None


class MemTMetrics:
    def __init__(self):
        from prometheus_client import Counter, Gauge, Histogram

        self.published = Gauge(
            "memt_published_sessions",
            "MemT sessions holding a Published slot on this GPU",
        )
        self.host_slots = Gauge(
            "memt_host_state_slots",
            "MemT state slots parked in host memory",
        )
        self.publishes = Counter(
            "memt_publishes_total",
            "MemT transactions published into matrix memory",
        )
        self.evictions = Counter(
            "memt_evictions_total",
            "Automatic MemT eviction outcomes",
            ["result"],
        )
        self.migration_bytes = Counter(
            "memt_migration_bytes_total",
            "Bytes moved by MemT migrations",
            ["direction"],
        )
        self.migration_seconds = Histogram(
            "memt_migration_seconds",
            "Wall time of one MemT migration",
            ["direction"],
            buckets=(0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0),
        )
        self.migration_failures = Counter(
            "memt_migration_failures_total",
            "MemT migrations that did not complete",
            ["direction"],
        )


def metrics():
    """The instruments of this process, or ``None`` when they are unavailable.

    A missing prometheus_client must not change placement behaviour, so every
    caller treats ``None`` as "nothing to report".
    """
    global _METRICS
    if _METRICS is None:
        try:
            _METRICS = MemTMetrics()
        except ImportError:  # pragma: no cover - depends on the deployment
            logger.warning("prometheus_client is unavailable; MemT metrics disabled")
            _METRICS = False
    return _METRICS or None


def observe_placement(published, host_slots):
    handler = metrics()
    if handler is None:
        return
    handler.published.set(published)
    handler.host_slots.set(host_slots)


def observe_publish():
    handler = metrics()
    if handler is not None:
        handler.publishes.inc()


def observe_eviction(result):
    handler = metrics()
    if handler is not None:
        handler.evictions.labels(result=result).inc()


def observe_migration(direction, nbytes, seconds):
    handler = metrics()
    if handler is None:
        return
    handler.migration_bytes.labels(direction=direction).inc(max(nbytes, 0))
    handler.migration_seconds.labels(direction=direction).observe(max(seconds, 0.0))


def observe_migration_failure(direction):
    handler = metrics()
    if handler is not None:
        handler.migration_failures.labels(direction=direction).inc()
