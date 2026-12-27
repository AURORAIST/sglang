"""Atomic actions and their online-calibrated duration.

An action is one unit of work the scheduler puts on the device: a prefill batch
(short or long), a decode step, a commit prefill, or a state transfer
(write-back / restore).  Each class owns one prediction and one observation
counter, so the scheduler never measures anything itself and the migration
module can price a transfer without knowing about batches.

The key names are kept from the executor (``p0``, ``p1``, ``d``, ``c0``, ``c1``,
``m0``, ``m1``) because the audit view and the experiment logs already use them.
"""

from __future__ import annotations

from dataclasses import dataclass

PREFILL = "prefill"
DECODE = "decode"
COMMIT = "commit"
PUBLISH = "publish"
WRITEBACK = "writeback"
RESTORE = "restore"

# (kind, short) -> prediction key. Only prefill and commit are length-split.
KEYS = {
    (PREFILL, True): "p0",
    (PREFILL, False): "p1",
    (DECODE, None): "d",
    (COMMIT, True): "c0",
    (COMMIT, False): "c1",
    (PUBLISH, None): "cp",
    (WRITEBACK, None): "m0",
    (RESTORE, None): "m1",
}


def key_of(kind: str, tokens: int, short_tokens: int) -> str:
    """Prediction key for one action, split by length where it matters."""
    short = tokens <= short_tokens
    if kind in (DECODE, PUBLISH, WRITEBACK, RESTORE):
        return KEYS[(kind, None)]
    return KEYS[(kind, short)]


@dataclass(frozen=True)
class Action:
    """One schedulable unit: what kind of work and how many tokens it moves."""

    kind: str
    tokens: int
    count: int = 1


class ActionCost:
    """One predicted duration per action class, corrected from observations."""

    def __init__(self, priors: dict[str, float], alpha: float, clip: float):
        self.predictions = dict(priors)
        self.observed = {key: 0 for key in priors}
        self.observed_seconds = {key: 0.0 for key in priors}
        self.alpha = alpha
        self.clip = clip

    def predict(self, key: str) -> float:
        return self.predictions.get(key, 0.0)

    def observe(self, key: str, observed_s: float) -> None:
        current = self.predictions.get(key)
        if current is None or current <= 0 or observed_s <= 0:
            return
        delta = max(-self.clip * current, min(self.clip * current, observed_s - current))
        self.predictions[key] = current + self.alpha * delta
        self.observed[key] += 1
        self.observed_seconds[key] += observed_s

    def snapshot(self) -> dict:
        return {
            "predictions_ms": {
                key: round(value * 1000.0, 3)
                for key, value in self.predictions.items()
            },
            "observed": dict(self.observed),
            "observed_seconds": {
                key: round(value, 6) for key, value in self.observed_seconds.items()
            },
        }
