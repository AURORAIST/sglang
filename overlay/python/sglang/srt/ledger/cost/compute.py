"""CL6: Compute cost ledger implementation.

The compute domain prices the GPU work a request actually consumed. It is kept
apart from the memory domains because every request pays it, whether or not it
touches MemT, and because the per-token rate it produces is what the cache
domain needs in order to price the recompute a hit avoided.

Two rates are kept: prefill and decode. A KV hit removes prefill work, so its
counterfactual saving must use the prefill rate; pricing it with the blended
rate made unrelated decode traffic inflate the value of a cache hit.

Wall time, not a device timer, is recorded: it is available on every backend
and it includes the launch overhead the operator pays. Tokens whose request has
no session are reported as unattributed instead of being redistributed over
the sessions that happen to share the batch.
"""

import logging
import time
from typing import Any, Dict, Iterable, Optional, Tuple

from sglang.srt.ledger.events.recorder import recorder
from sglang.srt.ledger.events.schema import CostCategory, CostEvent, ResourceType

logger = logging.getLogger(__name__)

# (session_id, prefill_tokens, decode_tokens); session_id may be None.
SessionShare = Tuple[Optional[str], int, int]

PREFILL = "prefill"
DECODE = "decode"


class ComputeCostTracker:
    def __init__(self, rank: int):
        self.rank = rank
        self.forward_ns: int = 0
        self.forward_count: int = 0
        self.prefill_tokens: int = 0
        self.decode_tokens: int = 0
        self.prefill_forward_ns: int = 0
        self.prefill_forward_count: int = 0
        self.decode_forward_ns: int = 0
        self.decode_forward_count: int = 0
        # Tokens/requests that carry no session, kept apart from attribution.
        self.unattributed_ns: float = 0.0
        self.unattributed_prefill_tokens: int = 0
        self.unattributed_decode_tokens: int = 0
        # session -> {compute_ns, prefill_tokens, decode_tokens}
        self.session_compute: Dict[str, Dict[str, float]] = {}

    # ---- recording --------------------------------------------------------

    def _add_share(
        self,
        session_id: Optional[str],
        duration_ns: float,
        prefill_tokens: int,
        decode_tokens: int,
    ) -> None:
        if not session_id:
            self.unattributed_ns += duration_ns
            self.unattributed_prefill_tokens += prefill_tokens
            self.unattributed_decode_tokens += decode_tokens
            return
        entry = self.session_compute.setdefault(
            session_id,
            {"compute_ns": 0.0, "prefill_tokens": 0, "decode_tokens": 0},
        )
        entry["compute_ns"] += duration_ns
        entry["prefill_tokens"] += prefill_tokens
        entry["decode_tokens"] += decode_tokens

    def record_forward(
        self,
        duration_ns: int,
        prefill_tokens: int = 0,
        decode_tokens: int = 0,
        sessions: Optional[Iterable[SessionShare]] = None,
        mode: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Record one forward pass and the tokens it produced.

        ``sessions`` splits the batch time over every request, including the
        ones without a session. Those shares accumulate as unattributed, so
        ``attributed + unattributed == total`` holds by construction.
        """
        duration_ns = max(int(duration_ns or 0), 0)
        prefill_tokens = max(int(prefill_tokens or 0), 0)
        decode_tokens = max(int(decode_tokens or 0), 0)
        if duration_ns == 0 and prefill_tokens == 0 and decode_tokens == 0:
            return

        self.forward_ns += duration_ns
        self.forward_count += 1
        self.prefill_tokens += prefill_tokens
        self.decode_tokens += decode_tokens

        if mode is None:
            if decode_tokens > 0 and prefill_tokens == 0:
                mode = DECODE
            elif prefill_tokens > 0:
                mode = PREFILL
        if mode == PREFILL:
            self.prefill_forward_ns += duration_ns
            self.prefill_forward_count += 1
        elif mode == DECODE:
            self.decode_forward_ns += duration_ns
            self.decode_forward_count += 1

        shares = list(sessions or ())
        total_tokens = sum(max(p, 0) + max(d, 0) for _, p, d in shares)
        if shares and total_tokens > 0:
            for session_id, prefill, decode in shares:
                weight = (max(prefill, 0) + max(decode, 0)) / total_tokens
                self._add_share(
                    session_id,
                    duration_ns * weight,
                    max(prefill, 0),
                    max(decode, 0),
                )
        elif shares:
            # Decode produces one token per request; an even split keeps the
            # sum equal to the batch time even without usable token counts.
            per_share = duration_ns / len(shares)
            for session_id, prefill, decode in shares:
                self._add_share(session_id, per_share, prefill, decode)

        recorder.record(
            CostEvent(
                category=CostCategory.COMPUTE,
                resource_type=ResourceType.FORWARD_TIME,
                timestamp_ns=time.monotonic_ns(),
                rank=self.rank,
                value=duration_ns / 1e6,
                unit="ms",
                duration_ns=duration_ns,
                metadata={
                    "mode": mode,
                    "prefill_tokens": prefill_tokens,
                    "decode_tokens": decode_tokens,
                    **(metadata or {}),
                },
            )
        )

    # ---- derived views ----------------------------------------------------

    @staticmethod
    def _per_1k(tokens: int, duration_ns: int) -> Optional[float]:
        if tokens <= 0:
            return None
        return (duration_ns / 1e6) / (tokens / 1000.0)

    def get_summary(self) -> Dict[str, Any]:
        forward_ms = self.forward_ns / 1e6
        total_tokens = self.prefill_tokens + self.decode_tokens
        attributed_ms = sum(
            entry["compute_ns"] for entry in self.session_compute.values()
        ) / 1e6
        return {
            "forward_ms": forward_ms,
            "forward_count": self.forward_count,
            "prefill_ms": self.prefill_forward_ns / 1e6,
            "prefill_forward_count": self.prefill_forward_count,
            "decode_ms": self.decode_forward_ns / 1e6,
            "decode_forward_count": self.decode_forward_count,
            "prefill_tokens": self.prefill_tokens,
            "decode_tokens": self.decode_tokens,
            "total_tokens": total_tokens,
            "ms_per_1k_tokens": (
                forward_ms / (total_tokens / 1000.0) if total_tokens > 0 else 0.0
            ),
            "ms_per_1k_prefill_tokens": self._per_1k(
                self.prefill_tokens, self.prefill_forward_ns
            ),
            "ms_per_1k_decode_tokens": self._per_1k(
                self.decode_tokens, self.decode_forward_ns
            ),
            "avg_ms_per_forward": (
                forward_ms / self.forward_count if self.forward_count > 0 else 0.0
            ),
            "attributed_compute_ms": attributed_ms,
            "unattributed_compute_ms": max(forward_ms - attributed_ms, 0.0),
            "unattributed_prefill_tokens": self.unattributed_prefill_tokens,
            "unattributed_decode_tokens": self.unattributed_decode_tokens,
        }

    def session_summary(self) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for session_id, entry in self.session_compute.items():
            total_tokens = entry["prefill_tokens"] + entry["decode_tokens"]
            compute_ms = entry["compute_ns"] / 1e6
            out[session_id] = {
                "compute_ms": compute_ms,
                "prefill_tokens": entry["prefill_tokens"],
                "decode_tokens": entry["decode_tokens"],
                "total_tokens": total_tokens,
                "ms_per_1k_tokens": (
                    compute_ms / (total_tokens / 1000.0) if total_tokens > 0 else 0.0
                ),
            }
        return out

    def reset(self) -> None:
        self.forward_ns = 0
        self.forward_count = 0
        self.prefill_tokens = 0
        self.decode_tokens = 0
        self.prefill_forward_ns = 0
        self.prefill_forward_count = 0
        self.decode_forward_ns = 0
        self.decode_forward_count = 0
        self.unattributed_ns = 0.0
        self.unattributed_prefill_tokens = 0
        self.unattributed_decode_tokens = 0
        self.session_compute.clear()
