"""Scalarised residency economics for the v3.2 B3 break-even ratio.

A ratio of two resource vectors is undefined; callers must supply one fixed
non-negative price vector ``prices`` so both sides are projected into the same
scalar unit (``ms-eq``).  The residency cost is integrated over the same
prediction window as the expected avoided cost, and multiple expected reuses in
that window are explicit instead of being silently ignored.  Prefetch carries
its own copy and displaced-victim costs, so it is not judged by the eviction
ratio.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

_EPS = 1e-12



class Economics:
    @staticmethod
    def _finite_nonnegative(value, name: str) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a finite non-negative number") from exc
        if not math.isfinite(number) or number < 0:
            raise ValueError(f"{name} must be a finite non-negative number")
        return number

    @staticmethod
    def _price(number, name: str) -> float:
        price = _finite_nonnegative(number, name)
        if price < 0:
            raise ValueError(f"{name} must be non-negative")
        return price

    @staticmethod
    def scalarize_cost(
        resource_vector: Mapping[str, float],
        prices: Mapping[str, float],
    ) -> float:
        """Project a physical resource vector onto one ms-eq scalar.

        Every dimension in the vector must have an explicit price, and every price
        in the supplied vector must be present; this rejects accidental mixing of
        raw slot-seconds with milliseconds.
        """
        if not isinstance(resource_vector, Mapping) or not resource_vector:
            raise ValueError("resource_vector must be a non-empty mapping")
        if not isinstance(prices, Mapping) or not prices:
            raise ValueError("prices must be a non-empty mapping")
        total = 0.0
        for dimension, quantity in resource_vector.items():
            if dimension not in prices:
                raise ValueError(f"missing price for resource dimension {dimension!r}")
            total += _price(prices[dimension], f"prices[{dimension!r}]") * _finite_nonnegative(
                quantity, f"resource_vector[{dimension!r}]"
            )
        return total

    @staticmethod
    def residency_cost_ms_eq(
        occupancy: Mapping[str, float],
        prices: Mapping[str, float],
        *,
        window_s: float,
    ) -> float:
        """Opportunity cost of holding a state for one prediction window."""
        window = _finite_nonnegative(window_s, "window_s")
        if window <= 0:
            raise ValueError("window_s must be positive")
        # A price is ms-eq per unit resource per second.
        unit_cost = scalarize_cost(occupancy, prices)
        return unit_cost * window

    @staticmethod
    def avoided_cost_ms_eq(
        restore_ms: float,
        recompute_ms: float,
        *,
        p_reuse: float = 1.0,
        expected_reuses: float = 1.0,
        price_ms_equiv: float = 1.0,
    ) -> float:
        """Expected avoided restore/recompute cost in the same ms-eq unit."""
        restore = _finite_nonnegative(restore_ms, "restore_ms")
        recompute = _finite_nonnegative(recompute_ms, "recompute_ms")
        probability = _finite_nonnegative(p_reuse, "p_reuse")
        if probability > 1.0:
            raise ValueError("p_reuse must be in [0, 1]")
        reuses = _finite_nonnegative(expected_reuses, "expected_reuses")
        scale = _finite_nonnegative(price_ms_equiv, "price_ms_equiv")
        return probability * reuses * (restore + recompute) * scale

    @staticmethod
    def _ratio(c_res: float, saved: float) -> dict:
        if saved > _EPS:
            return {
                "rho": c_res / saved,
                "status": "defined",
                "c_res_ms_eq": c_res,
                "saved_ms_eq": saved,
            }
        if c_res > _EPS:
            return {
                "rho": math.inf,
                "status": "zero_benefit",
                "c_res_ms_eq": c_res,
                "saved_ms_eq": saved,
            }
        return {
            "rho": None,
            "status": "undefined_zero_over_zero",
            "c_res_ms_eq": c_res,
            "saved_ms_eq": saved,
        }

    @staticmethod
    def eviction_ratio_ms_eq(
        occupancy: Mapping[str, float],
        prices: Mapping[str, float],
        *,
        window_s: float,
        restore_ms: float,
        recompute_ms: float,
        p_reuse: float = 1.0,
        expected_reuses: float = 1.0,
        price_ms_equiv: float = 1.0,
    ) -> dict:
        """Residency cost / avoided cost for ranking eviction candidates."""
        c_res = residency_cost_ms_eq(occupancy, prices, window_s=window_s)
        saved = avoided_cost_ms_eq(
            restore_ms,
            recompute_ms,
            p_reuse=p_reuse,
            expected_reuses=expected_reuses,
            price_ms_equiv=price_ms_equiv,
        )
        result = _ratio(c_res, saved)
        result.update(
            {
                "ratio_kind": "eviction",
                "window_s": float(window_s),
                "expected_reuses": float(expected_reuses),
                "p_reuse": float(p_reuse),
            }
        )
        return result

    @staticmethod
    def prefetch_ratio_ms_eq(
        occupancy: Mapping[str, float],
        prices: Mapping[str, float],
        *,
        window_s: float,
        restore_ms: float,
        recompute_ms: float,
        prefetch_cost_ms_eq: float,
        displaced_loss_ms_eq: float = 0.0,
        p_reuse: float = 1.0,
        expected_reuses: float = 1.0,
        price_ms_equiv: float = 1.0,
    ) -> dict:
        """Ratio for a placement/prefetch action, including its own move cost.

        ``displaced_loss_ms_eq`` is the marginal net value lost when the state
        replaces another resident state; leaving it out would make prefetch look
        better than an eviction based on the same numbers.
        """
        c_res = residency_cost_ms_eq(occupancy, prices, window_s=window_s)
        prefetch = _finite_nonnegative(prefetch_cost_ms_eq, "prefetch_cost_ms_eq")
        displaced = _finite_nonnegative(displaced_loss_ms_eq, "displaced_loss_ms_eq")
        saved = avoided_cost_ms_eq(
            restore_ms,
            recompute_ms,
            p_reuse=p_reuse,
            expected_reuses=expected_reuses,
            price_ms_equiv=price_ms_equiv,
        )
        result = _ratio(c_res + prefetch + displaced, saved)
        result.update(
            {
                "ratio_kind": "prefetch",
                "window_s": float(window_s),
                "expected_reuses": float(expected_reuses),
                "p_reuse": float(p_reuse),
                "prefetch_cost_ms_eq": prefetch,
                "displaced_loss_ms_eq": displaced,
            }
        )
        return result

_finite_nonnegative = Economics._finite_nonnegative
_price = Economics._price
_ratio = Economics._ratio
avoided_cost_ms_eq = Economics.avoided_cost_ms_eq
eviction_ratio_ms_eq = Economics.eviction_ratio_ms_eq
prefetch_ratio_ms_eq = Economics.prefetch_ratio_ms_eq
residency_cost_ms_eq = Economics.residency_cost_ms_eq
scalarize_cost = Economics.scalarize_cost

















__all__ = [
    "avoided_cost_ms_eq",
    "eviction_ratio_ms_eq",
    "prefetch_ratio_ms_eq",
    "residency_cost_ms_eq",
    "scalarize_cost",
]