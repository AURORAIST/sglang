"""CL4: Update/Operation Cost Ledger implementation."""

import time
import logging
from typing import Dict, Any, Optional
from sglang.srt.ledger.events.schema import CostEvent, CostCategory, ResourceType
from sglang.srt.ledger.events.recorder import recorder

logger = logging.getLogger(__name__)

class UpdateCostTracker:
    def __init__(self, rank: int):
        self.rank = rank
        # total_duration_ns: {resource_type: ns}
        self.total_duration_ns: Dict[ResourceType, int] = {
            ResourceType.COMMIT_OP: 0,
            ResourceType.PUBLISH_OP: 0,
            ResourceType.KV_RESET_OP: 0,
            ResourceType.SHADOW_KV_OP: 0
        }
        # count: {resource_type: count}
        self.count: Dict[ResourceType, int] = {
            ResourceType.COMMIT_OP: 0,
            ResourceType.PUBLISH_OP: 0,
            ResourceType.KV_RESET_OP: 0,
            ResourceType.SHADOW_KV_OP: 0
        }
        # session -> nanoseconds
        self.session_duration_ns: Dict[str, int] = {}

    def record_update(self, resource_type: ResourceType, duration_ns: int, 
                      session_id: Optional[str] = None, request_id: Optional[str] = None,
                      metadata: Optional[Dict[str, Any]] = None):
        """Record an update operation event."""
        if resource_type not in self.total_duration_ns:
            logger.warning(f"Invalid update resource type: {resource_type}")
            return

        self.total_duration_ns[resource_type] += duration_ns
        self.count[resource_type] += 1
        if session_id:
            self.session_duration_ns[session_id] = (
                self.session_duration_ns.get(session_id, 0) + duration_ns
            )

        recorder.record(CostEvent(
            category=CostCategory.UPDATE,
            resource_type=resource_type,
            timestamp_ns=time.monotonic_ns(),
            rank=self.rank,
            value=float(duration_ns) / 1e6,  # Value in ms for easier summary
            unit="ms",
            duration_ns=duration_ns,
            session_id=session_id,
            request_id=request_id,
            metadata=metadata or {}
        ))

    def get_summary(self) -> Dict[str, Any]:
        summary = {}
        for rt in self.total_duration_ns:
            rt_val = rt.value
            summary[rt_val] = {
                "total_duration_ms": self.total_duration_ns[rt] / 1e6,
                "count": self.count[rt],
                "avg_duration_ms": (self.total_duration_ns[rt] / 1e6) / self.count[rt] if self.count[rt] > 0 else 0.0
            }
        return summary

    def session_summary(self) -> Dict[str, Dict[str, float]]:
        return {
            session_id: {"update_ms": duration_ns / 1e6}
            for session_id, duration_ns in self.session_duration_ns.items()
        }

    def reset(self):
        for rt in self.total_duration_ns:
            self.total_duration_ns[rt] = 0
            self.count[rt] = 0
        self.session_duration_ns.clear()
