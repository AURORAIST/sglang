"""Worker-local lifecycle evidence. No payloads, pool operations or callbacks."""
from collections import deque
from time import monotonic_ns


class LifecycleTrace:
    def __init__(self, *, run_id, capacity=1024):
        if not isinstance(run_id, str) or not run_id or type(capacity) is not int or capacity < 1:
            raise ValueError("expected a run/worker ID and positive event capacity")
        self.run_id = run_id
        self.events = deque(maxlen=capacity)
        self.sequence = self.dropped = 0

    def record(self, kind, session, instance, handle, **fields):
        self.sequence += 1
        if len(self.events) == self.events.maxlen:
            self.dropped += 1
        self.events.append(dict(run_id=self.run_id, event_id=self.sequence, kind=kind,
                                timestamp_ns=monotonic_ns(), session=session, instance=instance,
                                slot=getattr(handle, "slot", None),
                                generation=getattr(handle, "generation", None), **fields))

    def drain(self):
        events = list(self.events)
        self.events.clear()
        return events
