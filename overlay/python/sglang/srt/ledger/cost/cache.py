"""CL7: Cache cost ledger implementation.

A KV or Shadow-slot lookup either found rows that were already resident or had
to recompute them. The tracker keeps both sides apart:

* a hit saved the recompute of ``hit_tokens`` - the value of the cache;
* a miss paid for those tokens through the compute domain - the cost the cache
  failed to avoid;
* an eviction dropped rows nobody read, which is a pure loss.

The tracker records quantities only. Pricing a hit against the rank's observed
milliseconds-per-token belongs to the unified model, so the two numbers stay
separable and a reader can re-price history with a different rate.
"""

import logging
import time
from typing import Any, Dict, Optional

from sglang.srt.ledger.events.recorder import recorder
from sglang.srt.ledger.events.schema import CostCategory, CostEvent, ResourceType

logger = logging.getLogger(__name__)


class CacheCostTracker:
    def __init__(self, rank: int):
        self.rank = rank
        self.hits: int = 0
        self.misses: int = 0
        self.hit_tokens: int = 0
        self.miss_tokens: int = 0
        self.evictions: int = 0
        self.evicted_tokens: int = 0
        # session -> {hits, misses, hit_tokens, miss_tokens, evicted_tokens}
        self.session_cache: Dict[str, Dict[str, int]] = {}

    def _session(self, session_id: Optional[str]) -> Optional[Dict[str, int]]:
        if not session_id:
            return None
        return self.session_cache.setdefault(
            session_id,
            {
                "hits": 0,
                "misses": 0,
                "hit_tokens": 0,
                "miss_tokens": 0,
                "evicted_tokens": 0,
            },
        )

    # ---- recording --------------------------------------------------------

    def record_lookup(
        self,
        hit: bool,
        tokens: int = 0,
        session_id: Optional[str] = None,
        source: str = "kv",
    ) -> None:
        """Record one lookup, hit or miss, with the tokens it addressed."""
        tokens = max(int(tokens or 0), 0)
        if hit:
            self.hits += 1
            self.hit_tokens += tokens
        else:
            self.misses += 1
            self.miss_tokens += tokens

        session = self._session(session_id)
        if session is not None:
            session["hits" if hit else "misses"] += 1
            session["hit_tokens" if hit else "miss_tokens"] += tokens

        recorder.record(
            CostEvent(
                category=CostCategory.CACHE,
                resource_type=(
                    ResourceType.CACHE_HIT if hit else ResourceType.CACHE_MISS
                ),
                timestamp_ns=time.monotonic_ns(),
                rank=self.rank,
                value=float(tokens),
                unit="tokens",
                session_id=session_id,
                metadata={"source": source, "hit": hit},
            )
        )

    def record_eviction(
        self,
        tokens: int = 0,
        session_id: Optional[str] = None,
        reason: Optional[str] = None,
    ) -> None:
        """Record rows dropped without being read again."""
        tokens = max(int(tokens or 0), 0)
        self.evictions += 1
        self.evicted_tokens += tokens

        session = self._session(session_id)
        if session is not None:
            session["evicted_tokens"] += tokens

        recorder.record(
            CostEvent(
                category=CostCategory.CACHE,
                resource_type=ResourceType.CACHE_EVICTED,
                timestamp_ns=time.monotonic_ns(),
                rank=self.rank,
                value=float(tokens),
                unit="tokens",
                session_id=session_id,
                metadata={"reason": reason or "unknown"},
            )
        )

    # ---- derived views ----------------------------------------------------

    def get_summary(self) -> Dict[str, Any]:
        lookups = self.hits + self.misses
        tokens = self.hit_tokens + self.miss_tokens
        return {
            "lookups": lookups,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": self.hits / lookups if lookups > 0 else 0.0,
            "hit_tokens": self.hit_tokens,
            "miss_tokens": self.miss_tokens,
            "token_hit_rate": self.hit_tokens / tokens if tokens > 0 else 0.0,
            "evictions": self.evictions,
            "evicted_tokens": self.evicted_tokens,
            # Tokens whose recompute a hit avoided. Priced by the unified model.
            "avoided_recompute_tokens": self.hit_tokens,
        }

    def session_summary(self) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for session_id, entry in self.session_cache.items():
            lookups = entry["hits"] + entry["misses"]
            tokens = entry["hit_tokens"] + entry["miss_tokens"]
            out[session_id] = {
                **entry,
                "lookups": lookups,
                "hit_rate": entry["hits"] / lookups if lookups > 0 else 0.0,
                "token_hit_rate": (
                    entry["hit_tokens"] / tokens if tokens > 0 else 0.0
                ),
                "avoided_recompute_tokens": entry["hit_tokens"],
            }
        return out

    def reset(self) -> None:
        self.hits = 0
        self.misses = 0
        self.hit_tokens = 0
        self.miss_tokens = 0
        self.evictions = 0
        self.evicted_tokens = 0
        self.session_cache.clear()
