"""One serial service path in seconds. Offline evidence never enters a quote."""
from dataclasses import dataclass
from math import isfinite

from sglang.srt.memory.resource.admission import Free, Need, assess




@dataclass(frozen=True, slots=True)
class Service:
    """Transfer is one aggregate quote OR the sum of measured transfers.
    Compute includes any prefix rebuilt during prefill. No second rebuild fee.
    """
    compute: float
    publish: float = 0.
    transfer: float = 0.
    decision: float = 0.

    def __post_init__(self):
        seconds(self.compute, self.publish, self.transfer, self.decision)

    @property
    def total(self):
        return self.compute + self.publish + self.transfer + self.decision

class ServicePath:
    @staticmethod
    def seconds(*values):
        if any(isinstance(x, bool) or not isinstance(x, (int, float))
               or not isfinite(x) or x < 0 for x in values):
            raise ValueError("expected finite nonnegative seconds")

    @staticmethod
    def project(free: Free, need: Need, service: Service | None, *,
                remaining, following=0., victim=None, write=False, unavailable=False):
        """Remaining budget already deducts elapsed time, including past waits."""
        check = assess(free, need, victim=victim, write=write, unavailable=unavailable)
        if check.status != "fits":
            return Opportunity(check.status, None)
        if service is None or remaining is None or following is None:
            return Opportunity("unknown", None)
        seconds(following)
        if isinstance(remaining, bool) or not isfinite(remaining):
            raise ValueError("invalid remaining deadline")
        slack = remaining - service.total - following
        return Opportunity("fit" if slack >= -1e-9 else "late", slack)

    @staticmethod
    def query_loss(ttft, gap, first_limit, gap_limit):
        """One request can lose the joint SLO once. Inputs share one unit."""
        seconds(ttft, gap, first_limit, gap_limit)
        return int(ttft > first_limit or gap > gap_limit)

project = ServicePath.project
query_loss = ServicePath.query_loss
seconds = ServicePath.seconds



@dataclass(frozen=True, slots=True)
class Wait:
    """Mutually exclusive intervals, starting at actual request release."""
    unseen: float
    blocked: float
    nonresident: float
    ready: float

    def __post_init__(self):
        seconds(self.unseen, self.blocked, self.nonresident, self.ready)

    @property
    def queued(self):
        return self.blocked + self.nonresident + self.ready

    def reconcile(self, service, elapsed, busy):
        # Busy is the same queue interval sliced by executor action.
        seconds(elapsed, busy)
        if abs(self.queued-busy) > 1e-7:
            raise ValueError("queue views disagree")
        if abs(self.unseen+self.queued+service.total-elapsed) > 1e-7:
            raise ValueError("service path does not close")


@dataclass(frozen=True, slots=True)
class Opportunity:
    """A prediction only. It cannot reserve or release capacity."""
    reason: str
    slack: float | None

    @property
    def fits(self):
        return self.reason == "fit"





