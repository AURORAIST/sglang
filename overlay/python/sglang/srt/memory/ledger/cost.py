"""Atomic actions and their online-calibrated duration.

An action is one unit of work the scheduler puts on the device: a prefill batch
(short or long), a decode step, a commit prefill, or a state transfer
(write-back / restore).  ``ActionKey`` is the single canonical descriptor used
by schedulers and policies; ``ActionCost`` is the single estimator that stores
and corrects one prediction per resolved key.

The legacy string keys kept from the executor (``p0``, ``p1``, ``d``, ``c0``,
``c1``, ``cp``, ``m0``, ``m1``) remain accepted and are still used in snapshots
and experiment logs, so existing audits keep working while new callers use
``ActionKey``.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

PREFILL = "prefill"
DECODE = "decode"
COMMIT = "commit"
PUBLISH = "publish"
WRITEBACK = "writeback"
RESTORE = "restore"

# Roles distinguish the same physical device work by the caller's objective.
QUERY = "query"
MIXED = "mixed"

# Execution path for a batch: graph/eager are measured hardware paths, while
# auto resolves through the legacy short/long boundary.
AUTO = "auto"
GRAPH = "graph"
EAGER = "eager"

KINDS = frozenset({PREFILL, DECODE, COMMIT, PUBLISH, WRITEBACK, RESTORE})
ROLES = frozenset({"", QUERY, COMMIT, MIXED})
PATHS = frozenset({AUTO, GRAPH, EAGER})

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


class Cost:
    @staticmethod
    def key_of(kind: str, tokens: int, short_tokens: int) -> str:
        """Prediction key for one action, split by length where it matters."""
        short = tokens <= short_tokens
        if kind in (DECODE, PUBLISH, WRITEBACK, RESTORE):
            return KEYS[(kind, None)]
        return KEYS[(kind, short)]

key_of = Cost.key_of


@dataclass(frozen=True, slots=True)
class ActionKey:
    """One canonical cost-addressable action.

    ``role`` names the objective owner (query/commit/mixed), ``path`` names a
    measured execution regime (graph/eager) when it differs from the legacy
    short/long split, and ``count`` carries the decode batch width.
    """

    kind: str
    role: str = ""
    path: str = AUTO
    tokens: int = 0
    count: int = 1

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown action kind {self.kind!r}")
        if self.role not in ROLES:
            raise ValueError(f"unknown action role {self.role!r}")
        if self.path not in PATHS:
            raise ValueError(f"unknown execution path {self.path!r}")
        if type(self.tokens) is not int or self.tokens < 0:
            raise ValueError("action tokens must be a non-negative integer")
        if type(self.count) is not int or self.count <= 0:
            raise ValueError("action count must be a positive integer")

    @classmethod
    def batch(cls, role: str, tokens: int = 0, *, path: str = AUTO, count: int = 1):
        if role not in (QUERY, COMMIT, MIXED):
            raise ValueError("batch role must be query, commit or mixed")
        kind = COMMIT if role == COMMIT else PREFILL
        return cls(kind, role, path, tokens, count)

    @classmethod
    def decode(cls, count: int = 1, *, tokens: int = 0):
        return cls(DECODE, "", AUTO, tokens, count)


@dataclass(frozen=True)
class Action:
    """One schedulable unit: what kind of work and how many tokens it moves."""

    kind: str
    tokens: int
    count: int = 1


class ActionCost:
    """One predicted duration per action class, corrected from observations."""

    def __init__(
        self,
        priors: dict | None = None,
        alpha: float = 0.2,
        clip: float = 0.25,
        *,
        short_tokens: int = 64,
        graph_max: int = 128,
        adaptive: bool = True,
        min_gain: float | None = None,
        max_gain: float | None = None,
        noise_target: float = 0.10,
        change_threshold: float = 0.10,
        change_samples: int = 3,
        error_beta: float = 0.2,
    ):
        if type(short_tokens) is not int or short_tokens < 0:
            raise ValueError("short_tokens must be a non-negative integer")
        if type(graph_max) is not int or graph_max <= 0:
            raise ValueError("graph_max must be a positive integer")
        for name, value in (("alpha", alpha), ("clip", clip)):
            if (
                type(value) not in (int, float)
                or isinstance(value, bool)
                or not isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be finite and non-negative")
        if min_gain is None:
            min_gain = alpha * 0.25
        if max_gain is None:
            max_gain = max(alpha, min(0.75, alpha * 2.5))
        for name, value in (("min_gain", min_gain), ("max_gain", max_gain)):
            if (
                type(value) not in (int, float)
                or isinstance(value, bool)
                or not isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be finite and non-negative")
        if max_gain < min_gain:
            raise ValueError("max_gain must be at least min_gain")
        for name, value in (
            ("noise_target", noise_target),
            ("change_threshold", change_threshold),
        ):
            if (
                type(value) not in (int, float)
                or isinstance(value, bool)
                or not isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be finite and non-negative")
        if type(change_samples) is not int or change_samples <= 0:
            raise ValueError("change_samples must be a positive integer")
        if (
            type(error_beta) not in (int, float)
            or isinstance(error_beta, bool)
            or not isfinite(error_beta)
            or not 0 < error_beta <= 1
        ):
            raise ValueError("error_beta must be in (0, 1]")
        self.short_tokens = short_tokens
        self.graph_max = graph_max
        self.alpha = float(alpha)
        self.clip = float(clip)
        self.adaptive = bool(adaptive)
        self.min_gain = float(min_gain)
        self.max_gain = float(max_gain)
        self.noise_target = float(noise_target)
        self.change_threshold = float(change_threshold)
        self.change_samples = change_samples
        self.error_beta = float(error_beta)
        self.predictions = {}
        for key, value in (priors or {}).items():
            self.predictions[self.key_for(key)] = value
        self.observed = {key: 0 for key in self.predictions}
        self.observed_seconds = {key: 0.0 for key in self.predictions}
        self.error_mae = {key: 0.0 for key in self.predictions}
        self.error_bias = {key: 0.0 for key in self.predictions}
        self.last_gain = {key: 0.0 for key in self.predictions}
        self.change_streak = {key: 0 for key in self.predictions}
        self.last_sign = {key: 0 for key in self.predictions}
        self.last_error = {key: 0.0 for key in self.predictions}
        self.last_observed = {key: None for key in self.predictions}

    def _ensure_state(self, name: str) -> None:
        self.observed.setdefault(name, 0)
        self.observed_seconds.setdefault(name, 0.0)
        self.error_mae.setdefault(name, 0.0)
        self.error_bias.setdefault(name, 0.0)
        self.last_gain.setdefault(name, 0.0)
        self.change_streak.setdefault(name, 0)
        self.last_sign.setdefault(name, 0)
        self.last_error.setdefault(name, 0.0)
        self.last_observed.setdefault(name, None)

    def key_for(self, key: ActionKey | str) -> str:
        """Resolve a canonical key to the stable snapshot key."""
        if isinstance(key, str):
            return key
        if not isinstance(key, ActionKey):
            raise TypeError("action key must be ActionKey or str")
        kind = key.kind
        if kind == WRITEBACK:
            return KEYS[(WRITEBACK, None)]
        if kind == RESTORE:
            return KEYS[(RESTORE, None)]
        if kind == PUBLISH:
            return KEYS[(PUBLISH, None)]
        if kind == DECODE:
            return "d" if key.count == 1 else f"d{key.count}"
        role = key.role or (COMMIT if kind == COMMIT else QUERY)
        if role == MIXED:
            family = MIXED
        elif kind == COMMIT or role == COMMIT:
            family = COMMIT
        else:
            family = QUERY
        if key.path != AUTO:
            return f"{family}_{key.path}"
        if family == MIXED:
            return "mixed"
        short = key.tokens <= self.short_tokens
        if family == COMMIT:
            return KEYS[(COMMIT, short)]
        if family == QUERY:
            return KEYS[(PREFILL, short)]
        raise ValueError(f"unsupported action key {key!r}")

    def predict(self, key: ActionKey | str) -> float:
        return self.predictions.get(self.key_for(key), 0.0)

    def predict_decode(self, width: int) -> float:
        """Prefer an observed width bucket, falling back to the aggregate d."""
        name = f"d{width}"
        return self.predict(name if self.observed.get(name) else "d")

    def set(self, key: ActionKey | str, seconds: float) -> None:
        name = self.key_for(key)
        self.predictions[name] = seconds
        self._ensure_state(name)

    def _update(self, name: str, observed_s: float) -> None:
        current = self.predictions.get(name)
        if (current is None or not isfinite(current) or current <= 0
                or not isfinite(observed_s) or observed_s <= 0):
            return
        self._ensure_state(name)
        raw = observed_s - current
        relative = raw / current
        sign = 1 if raw > 0 else -1 if raw < 0 else 0
        count = self.observed[name]
        if count == 0:
            mae = abs(relative)
            bias = relative
            streak = 1 if sign else 0
        else:
            beta = self.error_beta
            mae = (1.0 - beta) * self.error_mae[name] + beta * abs(relative)
            bias = (1.0 - beta) * self.error_bias[name] + beta * relative
            if sign and sign == self.last_sign[name]:
                streak = self.change_streak[name] + 1
            elif sign:
                streak = 1
            else:
                streak = 0
        self.error_mae[name] = mae
        self.error_bias[name] = bias
        self.change_streak[name] = streak
        self.last_sign[name] = sign
        self.last_error[name] = relative

        gain = self.alpha
        if count > 0 and self.adaptive:
            # Damp the step when residuals are noisy, but accelerate when the
            # residuals keep pointing the same way (a real regime change rather
            # than one-off noise).
            if self.noise_target > 0 and mae > self.noise_target:
                gain = self.alpha * (self.noise_target / mae)
            if (
                abs(bias) >= self.change_threshold
                and streak >= self.change_samples
            ):
                gain = max(gain, self.max_gain)
            gain = min(self.max_gain, max(self.min_gain, gain))
        limit = self.clip * current
        delta = max(-limit, min(limit, raw))
        self.predictions[name] = current + gain * delta
        self.observed[name] = count + 1
        self.observed_seconds[name] += observed_s
        self.last_gain[name] = gain
        self.last_observed[name] = observed_s

    def observe(self, key: ActionKey | str, observed_s: float) -> None:
        name = self.key_for(key)
        self._update(name, observed_s)
        # A canonical decode key feeds its width bucket and the aggregate step
        # used as the fallback when a width has not been observed yet.
        if isinstance(key, ActionKey) and key.kind == DECODE:
            bucket = f"d{key.count}"
            if bucket != name:
                self._update(bucket, observed_s)
            if name != "d":
                self._update("d", observed_s)

    def snapshot(self) -> dict:
        calibration_keys = {}
        for key in self.predictions:
            count = self.observed.get(key, 0)
            mean = self.observed_seconds.get(key, 0.0) / count if count else None
            calibration_keys[key] = {
                "samples": count,
                "mean_observed_ms": round(mean * 1000.0, 3) if mean is not None else None,
                "last_observed_ms": (
                    round(self.last_observed[key] * 1000.0, 3)
                    if self.last_observed.get(key) is not None
                    else None
                ),
                "relative_mae": round(self.error_mae.get(key, 0.0), 4),
                "relative_bias": round(self.error_bias.get(key, 0.0), 4),
                "last_gain": round(self.last_gain.get(key, 0.0), 4),
                "change_streak": self.change_streak.get(key, 0),
            }
        return {
            "predictions_ms": {
                key: round(value * 1000.0, 3)
                for key, value in self.predictions.items()
            },
            "observed": dict(self.observed),
            "observed_seconds": {
                key: round(value, 6) for key, value in self.observed_seconds.items()
            },
            "calibration": {
                "adaptive": self.adaptive,
                "alpha": self.alpha,
                "clip": self.clip,
                "min_gain": self.min_gain,
                "max_gain": self.max_gain,
                "noise_target": self.noise_target,
                "change_threshold": self.change_threshold,
                "change_samples": self.change_samples,
                "error_beta": self.error_beta,
                "keys": calibration_keys,
            },
        }