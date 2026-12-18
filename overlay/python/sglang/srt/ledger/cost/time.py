"""CL8: Time cost ledger implementation.

Compute time is the GPU's bill; waiting is everyone else's. Three quantities are
kept strictly apart because conflating them produces wrong conclusions:

* **waiting** - a request is ready to run but is not being served: queued for
  its first forward, or blocked on a cross-rank barrier. This is latency the
  operator pays but no token is produced for, and it is the only thing billed
  as ``time_wait_ms``.
* **control work** - admission, publish, shadow retirement and KV reset. These
  stages are the harness doing bookkeeping, and their enclosing action is
  already priced by the update domain (CL4). Counting them again as waiting
  would charge the same interval twice, so they are reported for diagnosis
  only.
* **cadence** - the interval between two decode steps on a rank. It includes
  the previous step's compute and any idle time, so it is a system pacing
  metric, never a per-request wait. An idle pipeline can show a 60 s cadence
  without any request having waited 60 s.
"""

import logging
import time
from typing import Any, Dict, Optional

from sglang.srt.ledger.events.recorder import recorder
from sglang.srt.ledger.events.schema import CostCategory, CostEvent, ResourceType

logger = logging.getLogger(__name__)

# Which resource name a stage belongs to. Unknown stages are control latency.
STAGE_RESOURCES = {
    "queue_wait": ResourceType.QUEUE_WAIT,
    "decode_cadence": ResourceType.DECODE_WAIT,
    "admit": ResourceType.ADMIT_WAIT,
    "publish": ResourceType.PUBLISH_WAIT,
    "retire_shadow": ResourceType.PUBLISH_WAIT,
    "active_check": ResourceType.PUBLISH_WAIT,
    "reset_kv": ResourceType.PUBLISH_WAIT,
    "announce": ResourceType.BARRIER_WAIT,
    "barrier": ResourceType.BARRIER_WAIT,
}

CONTROL_STAGES = ("admit", "retire_shadow", "active_check", "reset_kv", "publish")
# Only these stages mean a request was ready and not being served. Control
# stages are execution (priced by CL4) and cadence is pacing; neither is wait.
WAIT_STAGES = ("queue_wait", "barrier", "announce")


class TimeCostTracker:
    def __init__(self, rank: int):
        self.rank = rank
        self.stage_ns: Dict[str, int] = {}
        self.stage_count: Dict[str, int] = {}
        # session -> {stage: nanoseconds}
        self.session_time: Dict[str, Dict[str, int]] = {}
        # Start of the previous decode step, used to derive its cadence.
        self.last_decode_start_ns: int = 0

    # ---- recording --------------------------------------------------------

    def record_stage(
        self,
        stage: str,
        duration_ns: int,
        session_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        duration_ns = max(int(duration_ns or 0), 0)
        if duration_ns == 0:
            return

        self.stage_ns[stage] = self.stage_ns.get(stage, 0) + duration_ns
        self.stage_count[stage] = self.stage_count.get(stage, 0) + 1
        if session_id:
            entry = self.session_time.setdefault(session_id, {})
            entry[stage] = entry.get(stage, 0) + duration_ns

        recorder.record(
            CostEvent(
                category=CostCategory.TIME,
                resource_type=STAGE_RESOURCES.get(stage, ResourceType.PUBLISH_WAIT),
                timestamp_ns=time.monotonic_ns(),
                rank=self.rank,
                value=duration_ns / 1e6,
                unit="ms",
                duration_ns=duration_ns,
                session_id=session_id,
                metadata={"stage": stage, **(metadata or {})},
            )
        )

    def record_publish(self, session_id: Optional[str], stages: Dict[str, Any]) -> None:
        """Record the stages of one publish, as milliseconds."""
        for stage, milliseconds in (stages or {}).items():
            if not isinstance(milliseconds, (int, float)):
                continue
            self.record_stage(stage, int(milliseconds * 1e6), session_id=session_id)

    def record_cadence(self, start_ns: int) -> None:
        """Record the interval between two decode steps on this rank.

        The first step has no predecessor. The value is a pacing metric and is
        deliberately not attributed to a session or counted as waiting.
        """
        previous = self.last_decode_start_ns
        self.last_decode_start_ns = start_ns
        if previous and start_ns > previous:
            self.record_stage("decode_cadence", start_ns - previous)

    # ---- derived views ----------------------------------------------------

    def get_summary(self) -> Dict[str, Any]:
        stages: Dict[str, Dict[str, float]] = {}
        for stage, duration_ns in self.stage_ns.items():
            count = self.stage_count.get(stage, 0)
            total_ms = duration_ns / 1e6
            stages[stage] = {
                "total_ms": total_ms,
                "count": count,
                "avg_ms": total_ms / count if count > 0 else 0.0,
            }
        total_wait_ms = sum(
            stages[stage]["total_ms"] for stage in WAIT_STAGES if stage in stages
        )
        control_ms = sum(
            stages[stage]["total_ms"] for stage in CONTROL_STAGES if stage in stages
        )
        return {
            "stages": stages,
            "total_wait_ms": total_wait_ms,
            "control_ms": control_ms,
            "queue_wait_ms": stages.get("queue_wait", {}).get("total_ms", 0.0),
            "decode_cadence_ms": stages.get("decode_cadence", {}).get(
                "total_ms", 0.0
            ),
        }

    def session_summary(self) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for session_id, entry in self.session_time.items():
            values = {stage: duration_ns / 1e6 for stage, duration_ns in entry.items()}
            out[session_id] = {
                "stages": values,
                "time_wait_ms": sum(
                    value for stage, value in values.items() if stage in WAIT_STAGES
                ),
                "control_ms": sum(
                    value for stage, value in values.items() if stage in CONTROL_STAGES
                ),
                "decode_cadence_ms": values.get("decode_cadence", 0.0),
            }
        return out

    def reset(self) -> None:
        self.stage_ns.clear()
        self.stage_count.clear()
        self.session_time.clear()
        self.last_decode_start_ns = 0
