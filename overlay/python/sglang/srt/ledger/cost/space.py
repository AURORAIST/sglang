"""CL1: Space Cost Ledger implementation."""

import time
import logging
from typing import Dict, Any, Optional
from sglang.srt.ledger.events.schema import (
    CostEvent, CostCategory, ResourceType, ResourceLifecycle
)
from sglang.srt.ledger.events.recorder import recorder

logger = logging.getLogger(__name__)

class SpaceCostTracker:
    def __init__(self, rank: int):
        self.rank = rank
        # cumulative_bytes_s: {resource_type: byte_s}
        # We track byte-seconds for ALL types, but only "primary" are summed for totals.
        self.cumulative_byte_s: Dict[ResourceType, float] = {rt: 0.0 for rt in ResourceType}
        # last_sample: {resource_type: (timestamp_ns, bytes)}
        self.last_sample: Dict[ResourceType, tuple[int, int]] = {}
        # peak_bytes: {resource_type: bytes}
        self.peak_bytes: Dict[ResourceType, int] = {rt: 0 for rt in ResourceType}
        # Lifecycle-specific accumulation
        self.lifecycle_byte_s: Dict[ResourceLifecycle, float] = {lc: 0.0 for lc in ResourceLifecycle}
        # last_lifecycle_sample: {lifecycle: (timestamp_ns, bytes)}
        self.last_lifecycle_sample: Dict[ResourceLifecycle, tuple[int, int]] = {}
        # peak_lifecycle_bytes: {lifecycle: bytes}
        self.peak_lifecycle_bytes: Dict[ResourceLifecycle, int] = {lc: 0 for lc in ResourceLifecycle}
        # Coverage: a state that was never sampled must not look like a state
        # that was measured as zero, and the integrated seconds make the
        # carried-forward estimate visible instead of implied.
        self.lifecycle_seconds: Dict[ResourceLifecycle, float] = {lc: 0.0 for lc in ResourceLifecycle}
        self.lifecycle_samples: Dict[ResourceLifecycle, int] = {lc: 0 for lc in ResourceLifecycle}

    def update(self, resource_type: ResourceType, resident_bytes: Optional[int], timestamp_ns: Optional[int] = None):
        """Update the cumulative space cost for a resource type."""
        if resident_bytes is None:
            return

        if timestamp_ns is None:
            timestamp_ns = time.monotonic_ns()
            
        if resource_type in self.last_sample:
            prev_ts, prev_bytes = self.last_sample[resource_type]
            dt_ns = timestamp_ns - prev_ts
            if dt_ns < 0:
                logger.warning(f"Non-monotonic timestamp for {resource_type}: {timestamp_ns} < {prev_ts}")
                return
            
            dt_s = dt_ns / 1e9
            self.cumulative_byte_s[resource_type] += prev_bytes * dt_s
            
        self.last_sample[resource_type] = (timestamp_ns, resident_bytes)
        self.peak_bytes[resource_type] = max(self.peak_bytes[resource_type], resident_bytes)
        
        # Record as an event
        recorder.record(CostEvent(
            category=CostCategory.SPACE,
            resource_type=resource_type,
            timestamp_ns=timestamp_ns,
            rank=self.rank,
            value=float(resident_bytes),
            unit="bytes"
        ))

    def update_lifecycle(
        self,
        lifecycle: ResourceLifecycle,
        resident_bytes: Optional[int],
        timestamp_ns: Optional[int] = None,
    ):
        """Extend the byte-seconds a lifecycle state held.

        ``None`` means the state could not be measured this round; it is skipped
        rather than booked as zero, which would silently undercount. A state that
        stops being observable therefore keeps its last known bytes until it is
        observed again: that estimate is reported with its integrated seconds
        and sample count, so a figure never reads an unobserved state as free.
        """
        if resident_bytes is None:
            return
        if timestamp_ns is None:
            timestamp_ns = time.monotonic_ns()

        previous = self.last_lifecycle_sample.get(lifecycle)
        if previous is not None:
            prev_ts, prev_bytes = previous
            dt_ns = timestamp_ns - prev_ts
            if dt_ns < 0:
                logger.warning(
                    f"Non-monotonic timestamp for {lifecycle}: {timestamp_ns} < {prev_ts}"
                )
                return
            dt_s = dt_ns / 1e9
            self.lifecycle_byte_s[lifecycle] += prev_bytes * dt_s
            self.lifecycle_seconds[lifecycle] += dt_s

        self.last_lifecycle_sample[lifecycle] = (timestamp_ns, resident_bytes)
        self.lifecycle_samples[lifecycle] += 1
        self.peak_lifecycle_bytes[lifecycle] = max(
            self.peak_lifecycle_bytes[lifecycle], resident_bytes
        )

        recorder.record(CostEvent(
            category=CostCategory.SPACE,
            resource_type=ResourceType.KV_ALLOCATED,
            timestamp_ns=timestamp_ns,
            rank=self.rank,
            value=float(resident_bytes),
            unit="bytes",
            metadata={"lifecycle": lifecycle.value},
        ))

    def flush(self, timestamp_ns: Optional[int] = None):
        if timestamp_ns is None:
            timestamp_ns = time.monotonic_ns()

        for rt in list(self.last_sample.keys()):
            prev_ts, prev_bytes = self.last_sample[rt]
            dt_ns = timestamp_ns - prev_ts
            if dt_ns > 0:
                dt_s = dt_ns / 1e9
                self.cumulative_byte_s[rt] += prev_bytes * dt_s
                self.last_sample[rt] = (timestamp_ns, prev_bytes)

        for lifecycle in list(self.last_lifecycle_sample.keys()):
            prev_ts, prev_bytes = self.last_lifecycle_sample[lifecycle]
            dt_ns = timestamp_ns - prev_ts
            if dt_ns > 0:
                dt_s = dt_ns / 1e9
                self.lifecycle_byte_s[lifecycle] += prev_bytes * dt_s
                self.lifecycle_seconds[lifecycle] += dt_s
                self.last_lifecycle_sample[lifecycle] = (timestamp_ns, prev_bytes)

    def get_summary(self) -> Dict[str, Any]:
        """Return the current cumulative space cost summary."""
        summary = {}
        total_primary_byte_s = 0.0
        
        for rt in ResourceType:
            rt_val = rt.value
            byte_s = self.cumulative_byte_s.get(rt, 0.0)
            if ResourceType.is_primary(rt):
                total_primary_byte_s += byte_s
                
            summary[rt_val] = {
                "byte_s": byte_s,
                "mib_s": byte_s / (1024 * 1024),
                "last_resident_bytes": self.last_sample.get(rt, (0, 0))[1],
                "peak_bytes": self.peak_bytes.get(rt, 0),
                "peak_mib": self.peak_bytes.get(rt, 0) / (1024 * 1024)
            }
        
        summary["_total_primary_byte_s"] = total_primary_byte_s
        # ``observed`` separates "measured as zero" from "never measured". Only
        # ACTIVE / IDLE_VALID / SHADOW_READY are sampled today, so a zero for
        # the other states means the collector cannot see them, not that they
        # cost nothing. Missing samples in the middle of a run carry the last
        # value forward; ``seconds`` is how long that estimate was applied.
        summary["lifecycle_method"] = "last_value_carried_forward"
        summary["lifecycle"] = {
            lifecycle.value: {
                "byte_s": self.lifecycle_byte_s.get(lifecycle, 0.0),
                "mib_s": self.lifecycle_byte_s.get(lifecycle, 0.0) / (1024 * 1024),
                "seconds": self.lifecycle_seconds.get(lifecycle, 0.0),
                "samples": self.lifecycle_samples.get(lifecycle, 0),
                "observed": self.lifecycle_samples.get(lifecycle, 0) > 0,
                "last_resident_bytes": self.last_lifecycle_sample.get(
                    lifecycle, (0, 0)
                )[1],
                "peak_bytes": self.peak_lifecycle_bytes.get(lifecycle, 0),
                "peak_mib": self.peak_lifecycle_bytes.get(lifecycle, 0)
                / (1024 * 1024),
            }
            for lifecycle in ResourceLifecycle
        }
        return summary

    def reset(self):
        self.cumulative_byte_s = {rt: 0.0 for rt in ResourceType}
        self.last_sample.clear()
        self.peak_bytes = {rt: 0 for rt in ResourceType}
        self.lifecycle_byte_s = {lc: 0.0 for lc in ResourceLifecycle}
        self.last_lifecycle_sample.clear()
        self.peak_lifecycle_bytes = {lc: 0 for lc in ResourceLifecycle}
        self.lifecycle_seconds = {lc: 0.0 for lc in ResourceLifecycle}
        self.lifecycle_samples = {lc: 0 for lc in ResourceLifecycle}
