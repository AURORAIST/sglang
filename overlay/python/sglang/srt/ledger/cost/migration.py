"""CL2: Migration Cost Ledger implementation."""

import time
import logging
from typing import Dict, Any, Optional
from sglang.srt.ledger.events.schema import (
    CostEvent, CostCategory, ResourceType, MigrationReason
)
from sglang.srt.ledger.events.recorder import recorder

logger = logging.getLogger(__name__)

class MigrationCostTracker:
    def __init__(self, rank: int):
        self.rank = rank
        # total_bytes_moved: {resource_type: bytes}
        self.total_bytes_moved: Dict[ResourceType, int] = {
            ResourceType.HBM_TO_DRAM: 0,
            ResourceType.DRAM_TO_HBM: 0
        }
        # total_duration_ns: {resource_type: ns}
        self.total_duration_ns: Dict[ResourceType, int] = {
            ResourceType.HBM_TO_DRAM: 0,
            ResourceType.DRAM_TO_HBM: 0
        }
        # count: {resource_type: count}
        self.count: Dict[ResourceType, int] = {
            ResourceType.HBM_TO_DRAM: 0,
            ResourceType.DRAM_TO_HBM: 0
        }
        # session -> {bytes, duration_ns, count}
        self.session_migration: Dict[str, Dict[str, int]] = {}
        # reason -> bytes moved
        self.by_reason: Dict[str, int] = {}
        # tenant -> bytes moved (who caused / who lost the rows)
        self.trigger_tenant_bytes: Dict[str, int] = {}
        self.victim_tenant_bytes: Dict[str, int] = {}

    def record_migration(self, resource_type: ResourceType, bytes_moved: int, duration_ns: int, 
                         session_id: Optional[str] = None, request_id: Optional[str] = None,
                         reason: Optional[MigrationReason] = None,
                         trigger_tenant_id: Optional[str] = None,
                         victim_tenant_id: Optional[str] = None):
        """Record a migration event with attribution."""
        if resource_type not in self.total_bytes_moved:
            logger.warning(f"Invalid migration resource type: {resource_type}")
            return

        self.total_bytes_moved[resource_type] += bytes_moved
        self.total_duration_ns[resource_type] += duration_ns
        self.count[resource_type] += 1

        if session_id:
            session = self.session_migration.setdefault(
                session_id, {"bytes": 0, "duration_ns": 0, "count": 0}
            )
            session["bytes"] += bytes_moved
            session["duration_ns"] += duration_ns
            session["count"] += 1

        reason_name = reason.value if isinstance(reason, MigrationReason) else (
            str(reason) if reason else "unknown"
        )
        self.by_reason[reason_name] = self.by_reason.get(reason_name, 0) + bytes_moved
        if trigger_tenant_id:
            self.trigger_tenant_bytes[trigger_tenant_id] = (
                self.trigger_tenant_bytes.get(trigger_tenant_id, 0) + bytes_moved
            )
        if victim_tenant_id:
            self.victim_tenant_bytes[victim_tenant_id] = (
                self.victim_tenant_bytes.get(victim_tenant_id, 0) + bytes_moved
            )

        # Metadata for lifecycle tracking
        metadata = {
            "reason": reason_name,
            "trigger_tenant": trigger_tenant_id,
            "victim_tenant": victim_tenant_id
        }

        recorder.record(CostEvent(
            category=CostCategory.MIGRATION,
            resource_type=resource_type,
            timestamp_ns=time.monotonic_ns(),
            rank=self.rank,
            value=float(bytes_moved),
            unit="bytes",
            duration_ns=duration_ns,
            session_id=session_id,
            request_id=request_id,
            metadata=metadata
        ))

    def get_summary(self) -> Dict[str, Any]:
        summary = {}
        for rt in [ResourceType.HBM_TO_DRAM, ResourceType.DRAM_TO_HBM]:
            rt_val = rt.value
            summary[rt_val] = {
                "total_bytes": self.total_bytes_moved[rt],
                "total_mib": self.total_bytes_moved[rt] / (1024 * 1024),
                "total_duration_ms": self.total_duration_ns[rt] / 1e6,
                "count": self.count[rt],
                "avg_bandwidth_mib_s": (
                    (self.total_bytes_moved[rt] / (1024 * 1024)) / (self.total_duration_ns[rt] / 1e9)
                    if self.total_duration_ns[rt] > 0 else 0.0
                )
            }
        summary["by_reason"] = dict(self.by_reason)
        summary["trigger_tenant_bytes"] = dict(self.trigger_tenant_bytes)
        summary["victim_tenant_bytes"] = dict(self.victim_tenant_bytes)
        return summary

    def session_summary(self) -> Dict[str, Dict[str, float]]:
        return {
            session_id: {
                "migration_bytes": entry["bytes"],
                "migration_ms": entry["duration_ns"] / 1e6,
                "migration_count": entry["count"],
            }
            for session_id, entry in self.session_migration.items()
        }

    def reset(self):
        for rt in self.total_bytes_moved:
            self.total_bytes_moved[rt] = 0
            self.total_duration_ns[rt] = 0
            self.count[rt] = 0
        self.session_migration.clear()
        self.by_reason.clear()
        self.trigger_tenant_bytes.clear()
        self.victim_tenant_bytes.clear()
