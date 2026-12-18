"""Unified Resource Ledger aggregator.

Seven domains make up the cost of serving a session: space held, migrations,
recompute, control updates, forward compute, cache outcomes and pure waiting.
Each tracker owns one domain and records raw quantities; this aggregator joins
them into one summary and one per-session breakdown.

Pricing is deliberately not done here. The unified model turns quantities into
money, so a different price list can re-price the same history without losing
what was actually measured.
"""

from typing import Any, Dict, Optional

from sglang.srt.ledger.cost.cache import CacheCostTracker
from sglang.srt.ledger.cost.compute import ComputeCostTracker
from sglang.srt.ledger.cost.migration import MigrationCostTracker
from sglang.srt.ledger.cost.recompute import RecomputeCostTracker
from sglang.srt.ledger.cost.space import SpaceCostTracker
from sglang.srt.ledger.cost.time import TimeCostTracker
from sglang.srt.ledger.cost.update import UpdateCostTracker


class ResourceLedger:
    """Aggregates all cost trackers (CL1-CL8)."""

    def __init__(self, rank: int):
        self.rank = rank
        self.space = SpaceCostTracker(rank)
        self.migration = MigrationCostTracker(rank)
        self.recompute = RecomputeCostTracker(rank)
        self.update = UpdateCostTracker(rank)
        self.compute = ComputeCostTracker(rank)
        self.cache = CacheCostTracker(rank)
        self.time = TimeCostTracker(rank)

    def get_summary(self) -> Dict[str, Any]:
        """Return a combined summary of all costs and the session breakdown."""
        space_summary = self.space.get_summary()
        compute_summary = self.compute.get_summary()
        cache_summary = self.cache.get_summary()

        # A KV hit removes prefill work, so it is valued at the prefill rate.
        # The blended rate made unrelated decode traffic inflate the value of
        # the same hit; when no prefill was measured the saving is unknown, not
        # zero and not a guess.
        prefill_rate = compute_summary["ms_per_1k_prefill_tokens"]
        if prefill_rate is None:
            cache_summary["avoided_recompute_ms"] = None
            cache_summary["saving_status"] = "unknown"
        else:
            cache_summary["avoided_recompute_ms"] = (
                cache_summary["avoided_recompute_tokens"] * prefill_rate / 1000.0
            )
            cache_summary["saving_status"] = "estimated"
        cache_summary["paid_gpu_ms"] = compute_summary["forward_ms"]

        summary = {
            "rank": self.rank,
            "space": space_summary,
            "migration": self.migration.get_summary(),
            "recompute": self.recompute.get_summary(),
            "update": self.update.get_summary(),
            "compute": compute_summary,
            "cache": cache_summary,
            "time": self.time.get_summary(),
            "_total_primary_byte_s": space_summary.get("_total_primary_byte_s", 0.0),
        }
        summary["by_session"] = self._by_session(prefill_rate)
        return summary

    def _by_session(self, prefill_rate: Optional[float]) -> Dict[str, Dict[str, float]]:
        """Join every domain's per-session view into one record per session.

        Space is pool-level and cannot be attributed to one session, so it is
        absent here and only appears in the rank totals.
        """
        merged: Dict[str, Dict[str, float]] = {}

        def add(session_id: str, values: Dict[str, Any]) -> None:
            bucket = merged.setdefault(session_id, {})
            for key, value in values.items():
                if isinstance(value, (int, float)):
                    bucket[key] = bucket.get(key, 0) + value
                else:
                    bucket.setdefault(key, value)

        for session_id, values in self.migration.session_summary().items():
            add(session_id, values)
        for session_id, values in self.recompute.session_summary().items():
            add(session_id, values)
        for session_id, values in self.update.session_summary().items():
            add(session_id, values)
        for session_id, values in self.compute.session_summary().items():
            add(session_id, values)
        for session_id, values in self.time.session_summary().items():
            add(session_id, values)
        for session_id, values in self.cache.session_summary().items():
            add(session_id, values)
            bucket = merged[session_id]
            bucket["cache_avoided_ms"] = (
                bucket.get("avoided_recompute_tokens", 0) * prefill_rate / 1000.0
                if prefill_rate is not None
                else None
            )
            bucket["cache_saving_status"] = (
                "estimated" if prefill_rate is not None else "unknown"
            )

        return merged

    def reset(self):
        """Reset all trackers."""
        self.space.reset()
        self.migration.reset()
        self.recompute.reset()
        self.update.reset()
        self.compute.reset()
        self.cache.reset()
        self.time.reset()

    def flush(self, timestamp_ns: Optional[int] = None):
        """Flush time-based trackers (mostly space)."""
        self.space.flush(timestamp_ns)
