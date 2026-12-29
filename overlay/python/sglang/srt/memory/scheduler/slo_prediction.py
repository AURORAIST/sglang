"""Explicit predicted vs observed SLO helpers for v3.2 B4.

The planner already evaluates deadlines and losses; this module gives those
quantities one named representation so a report or test can never silently
substitute a predicted miss for the client-observed SLO.  Values are plain
booleans (or ``None`` when a prediction is unavailable) at the decision clock.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class SloIndicators:
    """``s_*`` are boolean indicators; ``None`` means not yet observable/predicted."""

    s_ttft: int | None
    s_gap: int | None
    slo: int | None
    ttft_ms: float | None
    max_gap_ms: float | None
    source: str



class SloPrediction:
    @staticmethod
    def _finite(value, name: str) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a finite number") from exc
        if not math.isfinite(number) or number < 0:
            raise ValueError(f"{name} must be a finite non-negative number")
        return number

    @staticmethod
    def _theta(value, name: str) -> float:
        number = _finite(value, name)
        if number <= 0:
            raise ValueError(f"{name} must be positive")
        return number

    @staticmethod
    def _indicators(
        ttft_ms,
        max_gap_ms,
        theta_ttft_ms,
        theta_gap_ms,
        *,
        output_tokens: int | None,
        source: str,
    ) -> SloIndicators:
        theta_ttft = _theta(theta_ttft_ms, "theta_ttft_ms")
        theta_gap = _theta(theta_gap_ms, "theta_gap_ms")
        tokens = None
        if output_tokens is not None:
            tokens = int(output_tokens)
            if tokens < 0:
                raise ValueError("output_tokens must be non-negative")
        ttft = None if ttft_ms is None else _finite(ttft_ms, "ttft_ms")
        gap = None if max_gap_ms is None else _finite(max_gap_ms, "max_gap_ms")
        if tokens == 0:
            # R2: zero output tokens means no first token and no inter-token gap;
            # s_gap is conventionally 1, while the joint SLO is always 0.
            return SloIndicators(0, 1, 0, ttft, None, source)
        if ttft is None:
            return SloIndicators(None, None, None, None, None, source)
        s_ttft = int(ttft <= theta_ttft)
        if tokens == 1:
            return SloIndicators(s_ttft, 1, s_ttft, ttft, None, source)
        if gap is None:
            return SloIndicators(s_ttft, None, None, ttft, None, source)
        s_gap = int(gap <= theta_gap)
        slo = int(s_ttft == 1 and s_gap == 1)
        return SloIndicators(s_ttft, s_gap, slo, ttft, gap, source)

    @staticmethod
    def predicted_indicators(
        predicted_ttft_ms,
        predicted_max_gap_ms,
        theta_ttft_ms,
        theta_gap_ms,
        *,
        predicted_output_tokens: int | None = None,
    ) -> SloIndicators:
        """Predicted SLO indicators available at decision time (never actuals)."""
        return _indicators(
            predicted_ttft_ms,
            predicted_max_gap_ms,
            theta_ttft_ms,
            theta_gap_ms,
            output_tokens=predicted_output_tokens,
            source="predicted",
        )

    @staticmethod
    def observed_indicators(
        ttft_ms,
        max_gap_ms,
        theta_ttft_ms,
        theta_gap_ms,
        *,
        output_tokens: int | None = None,
    ) -> SloIndicators:
        """Client-observed SLO indicators for evaluation only."""
        return _indicators(
            ttft_ms,
            max_gap_ms,
            theta_ttft_ms,
            theta_gap_ms,
            output_tokens=output_tokens,
            source="observed",
        )

    @staticmethod
    def objective_term_source(name: str) -> str:
        try:
            return OBJECTIVE_TERM_SOURCES[name]
        except KeyError as exc:
            raise KeyError(f"unknown objective term {name!r}") from exc

_finite = SloPrediction._finite
_indicators = SloPrediction._indicators
_theta = SloPrediction._theta
objective_term_source = SloPrediction.objective_term_source
observed_indicators = SloPrediction.observed_indicators
predicted_indicators = SloPrediction.predicted_indicators











# Which side of the prediction/observation boundary each ServicePlanner F term
# lives on.  Keeping this table next to the formulas makes leakage reviewable.
OBJECTIVE_TERM_SOURCES = {
    "M_missed": "predicted",
    "W_tenant_missed": "predicted",
    "R_chain": "predicted",
    "B_blocked": "predicted",
    "P_protected": "observed",
    "L_excess": "observed",
    "L_overdue": "predicted",
    "F_fair": "observed",
    "A_aging": "observed",
    "C_cost": "predicted",
}




__all__ = [
    "OBJECTIVE_TERM_SOURCES",
    "SloIndicators",
    "objective_term_source",
    "observed_indicators",
    "predicted_indicators",
]