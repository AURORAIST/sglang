"""Read-only accounting. Relations are observations, not counterfactual gains."""
from dataclasses import dataclass, field
from math import isfinite


@dataclass(frozen=True)
class Relation:
    event_id: str
    subject_id: str
    relation: str
    subject_type: str = "tenant"
    weight: float | None = field(default=None, compare=False)

    def __post_init__(self):
        if not self.event_id or not self.subject_id or not self.relation:
            raise ValueError("missing relation identity")
        if self.subject_type not in ("tenant", "request"):
            raise ValueError("unknown subject type")
        w = self.weight
        if w is not None and (isinstance(w, bool) or not isinstance(w, (int, float))
                              or not isfinite(w) or w <= 0):
            raise ValueError("reserved metadata must be positive and finite")


@dataclass
class Impact:
    """Aggregate once per matched observation, within one comparison scope."""
    metric: str
    reference: str
    n: int = 0
    unknown: int = 0
    harm: float = 0.
    gain: float = 0.

    def add(self, candidate, baseline):
        if candidate is None or baseline is None:
            self.unknown += 1
            return
        if not all(isfinite(x) and x >= 0 for x in (candidate, baseline)):
            raise ValueError("expected finite nonnegative losses")
        delta = candidate - baseline
        self.n += 1
        self.harm += max(delta, 0.)
        self.gain += max(-delta, 0.)

    def snapshot(self, *, complete=True):
        valid = complete and self.n > 0 and not self.unknown
        return dict(metric=self.metric, reference=self.reference,
                    matched=self.n, unknown=self.unknown, complete=valid,
                    harm=self.harm if valid else None, gain=self.gain if valid else None,
                    net_loss=self.harm-self.gain if valid else None,
                    mean_harm=self.harm/self.n if valid else None)
