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
        # Request/commit accounting. Labels stay bounded: operation, outcome,
        # token kind and hit/miss. A session or tenant identity is never a
        # label value, so cardinality cannot grow with the workload.
        self.requests = Counter(
            "memt_requests_total",
            "MemT query/commit requests by operation and outcome",
            ["operation", "outcome"],
        )
        self.tokens = Counter(
            "memt_tokens_total",
            "Tokens read, written, reused or recomputed",
            ["kind"],
        )
        self.cache_lookups = Counter(
            "memt_cache_lookups_total",
            "KV lookups by result",
            ["result"],
        )
        self.kv_resets = Counter(
            "memt_kv_resets_total",
            "Retained KV dropped by a publish or reset",
        )
        self.ledger_events = Counter(
            "memt_ledger_events_total",
            "Scoped ledger records written",
            ["kind"],
        )
        self.ledger_failures = Counter(
            "memt_ledger_failures_total",
            "Scoped ledger records that could not be journalled",
        )
        self.publish_stage_seconds = Histogram(
            "memt_publish_stage_seconds",
            "Wall time of one publish stage",
            ["stage"],
            buckets=(0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0),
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



class Metrics:
    @staticmethod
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

    @staticmethod
    def observe_placement(published, host_slots):
        handler = metrics()
        if handler is None:
            return
        handler.published.set(published)
        handler.host_slots.set(host_slots)

    @staticmethod
    def observe_publish():
        handler = metrics()
        if handler is not None:
            handler.publishes.inc()

    @staticmethod
    def observe_eviction(result):
        handler = metrics()
        if handler is not None:
            handler.evictions.labels(result=result).inc()

    @staticmethod
    def observe_migration(direction, nbytes, seconds):
        handler = metrics()
        if handler is None:
            return
        handler.migration_bytes.labels(direction=direction).inc(max(nbytes, 0))
        handler.migration_seconds.labels(direction=direction).observe(max(seconds, 0.0))

    @staticmethod
    def observe_migration_failure(direction):
        handler = metrics()
        if handler is not None:
            handler.migration_failures.labels(direction=direction).inc()

    @staticmethod
    def observe_request(operation, outcome):
        handler = metrics()
        if handler is not None:
            handler.requests.labels(operation=operation, outcome=outcome).inc()

    @staticmethod
    def observe_tokens(kind, count):
        handler = metrics()
        if handler is not None and count:
            handler.tokens.labels(kind=kind).inc(max(int(count), 0))

    @staticmethod
    def observe_cache(hit):
        handler = metrics()
        if handler is not None:
            handler.cache_lookups.labels(result="hit" if hit else "miss").inc()

    @staticmethod
    def observe_kv_reset():
        handler = metrics()
        if handler is not None:
            handler.kv_resets.inc()

    @staticmethod
    def observe_ledger(kind, failed=False):
        handler = metrics()
        if handler is None:
            return
        handler.ledger_events.labels(kind=kind).inc()
        if failed:
            handler.ledger_failures.inc()

    @staticmethod
    def observe_publish_stages(stages):
        handler = metrics()
        if handler is None:
            return
        for stage, milliseconds in (stages or {}).items():
            if not isinstance(milliseconds, (int, float)):
                continue
            handler.publish_stage_seconds.labels(stage=stage).observe(
                max(float(milliseconds), 0.0) / 1000.0
            )

metrics = Metrics.metrics
observe_cache = Metrics.observe_cache
observe_eviction = Metrics.observe_eviction
observe_kv_reset = Metrics.observe_kv_reset
observe_ledger = Metrics.observe_ledger
observe_migration = Metrics.observe_migration
observe_migration_failure = Metrics.observe_migration_failure
observe_placement = Metrics.observe_placement
observe_publish = Metrics.observe_publish
observe_publish_stages = Metrics.observe_publish_stages
observe_request = Metrics.observe_request
observe_tokens = Metrics.observe_tokens























