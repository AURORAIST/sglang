"""Compatibility entry point. Scoring is owned by the SGLang service planner."""
from __future__ import annotations

from typing import Iterable
from unified_tail_model import UnifiedTailModel
ModelViolation = UnifiedTailModel.ModelViolation
WindowScore = UnifiedTailModel.WindowScore
choose_window = UnifiedTailModel.choose_window
compare_window = UnifiedTailModel.compare_window
planner = UnifiedTailModel.planner


choose_shared_window = choose_window
class BatchWindowModel:
    UnifiedTailModel = UnifiedTailModel
    Iterable = Iterable
    ModelViolation = ModelViolation
    WindowScore = WindowScore
    choose_shared_window = choose_shared_window
    choose_window = choose_window
    compare_window = compare_window
    planner = planner

    @staticmethod
    def compare_shared_window(*, head_wait_ms: float, active_ages_ms: Iterable[float],
                              selected_batch_ms: float, candidate_batch_ms: float,
                              decode_ms: float, deferred_ms: float | None = None
                              ) -> tuple[WindowScore, WindowScore]:
        return BatchWindowModel.compare_window(head_wait_ms, active_ages_ms, selected_batch_ms,
                              candidate_batch_ms, decode_ms, deferred_ms=deferred_ms)





    @staticmethod
    def spillover(score: WindowScore, *, active_ages_ms: Iterable[float]) -> dict[str, float | bool]:
        try:
            ages = tuple(BatchWindowModel.planner.window_cost(v) for v in active_ages_ms)
            head = BatchWindowModel.planner.window_cost(score.head_wait_ms)
            marginal = BatchWindowModel.planner.window_cost(score.marginal_ms)
        except BatchWindowModel.planner.WindowCostError as exc:
            raise BatchWindowModel.ModelViolation(str(exc)) from exc
        slack = max(0., head - max(ages, default=0.))
        return {"marginal_ms": marginal, "age_slack_ms": slack, "spillover": marginal > slack}

