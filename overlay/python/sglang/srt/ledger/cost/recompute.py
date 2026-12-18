"""CL3: KV Recompute Cost Ledger implementation.

Not every recomputed token is a loss. A first prefill, an appended turn and a
version mismatch are work the request had to do; only tokens a policy could
have kept resident are candidates for savings. The tracker therefore classifies
each event by reason and keeps three buckets - avoidable, unavoidable and
unknown - so the figure comes from events, never from a fixed ratio.

The distinction the summary reports is *potentially optimizable*, not *measured
removable*: a speculative warm-up that was later reused still lands in the
avoidable bucket, and a capacity eviction counted here may be forced by the same
admission schedule the request itself needs. Proving a cost removable takes a
paired reference run (actual - reference), which is an experiment, not a
counter. Treat ``avoidable_ratio`` as the upper bound it is.

``avoidable`` can be passed explicitly when the call site knows better; the
reason only supplies the default.
"""

import logging
import time
from enum import Enum
from typing import Any, Dict, Optional

from sglang.srt.ledger.events.recorder import recorder
from sglang.srt.ledger.events.schema import (
    CostCategory,
    CostEvent,
    RecomputeReason,
    ResourceType,
)

logger = logging.getLogger(__name__)

# Reasons whose recompute could have been avoided by keeping the KV resident or
# by not building a speculative copy. A version mismatch is deliberately
# unavoidable: once memory changes, the old rows cannot answer the query.
AVOIDABLE_REASONS = {
    RecomputeReason.EVICTION,
    RecomputeReason.SHADOW_SPECULATIVE,
}
UNAVOIDABLE_REASONS = {
    RecomputeReason.COLD_PREFILL,
    RecomputeReason.NEW_TOKENS,
    RecomputeReason.VERSION_MISMATCH,
}


# Labels a call site may still use after the enum was introduced. The value is
# what the tracker keys on ("eviction_miss"); the alias exists so a deployed
# caller cannot silently land in the unknown bucket.
REASON_ALIASES = {"eviction": "eviction_miss"}


def _coerce_reason(reason: Any) -> Optional[RecomputeReason]:
    if reason is None or isinstance(reason, RecomputeReason):
        return reason
    try:
        return RecomputeReason(reason)
    except ValueError:
        alias = REASON_ALIASES.get(reason) if isinstance(reason, str) else None
        if alias is not None:
            return RecomputeReason(alias)
        # A label that is not an enum value used to become "unknown" without a
        # trace, which silently emptied the by-reason figure. Say so instead.
        logger.warning(
            "Unknown recompute reason %r; expected one of %s",
            reason,
            [item.value for item in RecomputeReason],
        )
        return None


class RecomputeCostTracker:
    def __init__(self, rank: int):
        self.rank = rank
        self.total_recomputed_tokens = 0
        self.count = 0
        self.avoidable_tokens = 0
        self.unavoidable_tokens = 0
        self.unknown_tokens = 0
        self.by_reason: Dict[str, int] = {}
        self.session_recompute: Dict[str, int] = {}
        self.session_avoidable: Dict[str, int] = {}

    def record_recompute(
        self,
        tokens: int,
        session_id: Optional[str] = None,
        request_id: Optional[str] = None,
        reason: Optional[RecomputeReason] = None,
        avoidable: Optional[bool] = None,
    ):
        """Record a recompute event with reason attribution."""
        if tokens <= 0:
            return

        reason = _coerce_reason(reason)
        if avoidable is None:
            if reason in AVOIDABLE_REASONS:
                avoidable = True
            elif reason in UNAVOIDABLE_REASONS:
                avoidable = False
        source = "event" if avoidable is not None else "unknown"

        self.total_recomputed_tokens += tokens
        self.count += 1
        self.by_reason[reason.value if reason else "unknown"] = (
            self.by_reason.get(reason.value if reason else "unknown", 0) + tokens
        )
        if avoidable is True:
            self.avoidable_tokens += tokens
        elif avoidable is False:
            self.unavoidable_tokens += tokens
        else:
            self.unknown_tokens += tokens

        if session_id:
            self.session_recompute[session_id] = (
                self.session_recompute.get(session_id, 0) + tokens
            )
            if avoidable is True:
                self.session_avoidable[session_id] = (
                    self.session_avoidable.get(session_id, 0) + tokens
                )

        recorder.record(
            CostEvent(
                category=CostCategory.RECOMPUTE,
                resource_type=ResourceType.KV_RECOMPUTE,
                timestamp_ns=time.monotonic_ns(),
                rank=self.rank,
                value=float(tokens),
                unit="tokens",
                session_id=session_id,
                request_id=request_id,
                metadata={
                    "reason": reason.value if reason else "unknown",
                    "avoidable": avoidable,
                    "avoidable_source": source,
                },
            )
        )

    def get_summary(self) -> Dict[str, Any]:
        classified = self.avoidable_tokens + self.unavoidable_tokens
        return {
            "total_recomputed_tokens": self.total_recomputed_tokens,
            "recompute_event_count": self.count,
            "avg_tokens_per_event": (
                self.total_recomputed_tokens / self.count if self.count > 0 else 0
            ),
            "avoidable_recompute_tokens": self.avoidable_tokens,
            "unavoidable_recompute_tokens": self.unavoidable_tokens,
            "unknown_recompute_tokens": self.unknown_tokens,
            # None means no event was classified: better unknown than a guess.
            "avoidable_ratio": (
                self.avoidable_tokens / classified if classified > 0 else None
            ),
            # This ratio bounds what a policy might remove; it is not a measured
            # saving. A reference run is what turns it into one.
            "avoidable_basis": "potential",
            "by_reason": dict(self.by_reason),
        }

    def session_summary(self) -> Dict[str, Dict[str, float]]:
        return {
            session_id: {
                "recompute_tokens": tokens,
                "avoidable_recompute_tokens": self.session_avoidable.get(
                    session_id, 0
                ),
            }
            for session_id, tokens in self.session_recompute.items()
        }

    def reset(self):
        self.total_recomputed_tokens = 0
        self.count = 0
        self.avoidable_tokens = 0
        self.unavoidable_tokens = 0
        self.unknown_tokens = 0
        self.by_reason.clear()
        self.session_recompute.clear()
        self.session_avoidable.clear()
