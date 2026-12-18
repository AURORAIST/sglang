"""In-memory event recorder for cost ledger."""

import logging
import json
import os
import dataclasses
import threading
from collections import deque
from typing import List, Optional
from sglang.srt.ledger.events.schema import CostEvent, CostCategory

logger = logging.getLogger(__name__)

class EventRecorder:
    def __init__(self, max_events: int = 10000):
        self.events = deque(maxlen=max_events)
        self.log_file: Optional[str] = os.environ.get("SGLANG_COST_LEDGER_PATH")
        self.dropped_events: int = 0
        self.persistence_errors: int = 0
        self._file_handle = None
        self._lock = threading.RLock()
        
        if self.log_file:
            try:
                # Ensure directory exists (CL1-P1)
                log_dir = os.path.dirname(self.log_file)
                if log_dir:
                    os.makedirs(log_dir, exist_ok=True)
                
                # Keep handle open for efficiency, but use line buffering
                self._file_handle = open(self.log_file, "a", encoding="utf-8", buffering=1)
                logger.info(f"Cost ledger recording events to {self.log_file}")
            except Exception as e:
                logger.error(f"Failed to initialize cost ledger file {self.log_file}: {e}")
                self.persistence_errors += 1

    def record(self, event: CostEvent):
        with self._lock:
            if len(self.events) == self.events.maxlen:
                self.dropped_events += 1
            self.events.append(event)
            
            # Persistent storage (CL1-P1: Optimized I/O)
            if self._file_handle:
                try:
                    event_dict = dataclasses.asdict(event)
                    event_dict["category"] = event.category.value
                    event_dict["resource_type"] = event.resource_type.value
                    self._file_handle.write(json.dumps(event_dict) + "\n")
                except Exception as e:
                    self.persistence_errors += 1
                    if self.persistence_errors % 100 == 1: # Throttled logging
                        logger.error(f"Failed to record event to file (error count: {self.persistence_errors}): {e}")

    def flush(self):
        """Ensure all buffered events are written to disk."""
        with self._lock:
            if self._file_handle:
                try:
                    self._file_handle.flush()
                    os.fsync(self._file_handle.fileno())
                except Exception as e:
                    logger.error(f"Failed to flush cost ledger file: {e}")

    def close(self):
        """Close the persistent storage handle."""
        with self._lock:
            if self._file_handle:
                try:
                    self.flush()
                    self._file_handle.close()
                    self._file_handle = None
                except Exception as e:
                    logger.error(f"Failed to close cost ledger file: {e}")

    def get_events(self, category: Optional[CostCategory] = None) -> List[CostEvent]:
        with self._lock:
            if category is None:
                return list(self.events)
            return [e for e in self.events if e.category == category]

    def clear(self):
        with self._lock:
            self.events.clear()

# Global recorder instance for the rank
recorder = EventRecorder()
