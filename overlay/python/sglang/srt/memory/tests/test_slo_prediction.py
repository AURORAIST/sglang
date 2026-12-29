"""B4 tests: predicted and observed SLO indicators never share a namespace."""

from __future__ import annotations

import pytest

from sglang.srt.memory.scheduler.slo_prediction import (
    OBJECTIVE_TERM_SOURCES,
    objective_term_source,
    observed_indicators,
    predicted_indicators,
)


def test_predicted_and_observed_sources_are_explicit():
    pred = predicted_indicators(100.0, 50.0, 120.0, 55.0, predicted_output_tokens=3)
    obs = observed_indicators(100.0, 50.0, 120.0, 55.0, output_tokens=3)
    assert pred.source == "predicted"
    assert obs.source == "observed"
    assert (pred.s_ttft, pred.s_gap, pred.slo) == (1, 1, 1)
    assert (obs.s_ttft, obs.s_gap, obs.slo) == (1, 1, 1)


def test_output_length_edge_cases_follow_the_actual_slo_rules():
    zero = predicted_indicators(100.0, None, 120.0, 55.0, predicted_output_tokens=0)
    assert zero.s_ttft == 0
    assert zero.s_gap == 1
    assert zero.slo == 0
    # No first token is not observable yet: all predicted indicators unknown.
    missing = predicted_indicators(None, None, 120.0, 55.0)
    assert missing.slo is None and missing.s_ttft is None
    # Two or more tokens need a gap prediction; unknown gap keeps SLO unknown.
    no_gap = predicted_indicators(100.0, None, 120.0, 55.0, predicted_output_tokens=2)
    assert no_gap.s_ttft == 1 and no_gap.s_gap is None and no_gap.slo is None


def test_violation_and_boundaries():
    at = observed_indicators(120.0, 55.0, 120.0, 55.0, output_tokens=2)
    assert (at.s_ttft, at.s_gap, at.slo) == (1, 1, 1)
    late = observed_indicators(120.1, 55.0, 120.0, 55.0, output_tokens=2)
    assert (late.s_ttft, late.s_gap, late.slo) == (0, 1, 0)
    stuck = observed_indicators(100.0, 55.1, 120.0, 55.0, output_tokens=2)
    assert (stuck.s_ttft, stuck.s_gap, stuck.slo) == (1, 0, 0)


def test_objective_terms_are_tagged_predicted_or_observed():
    assert objective_term_source("M_missed") == "predicted"
    assert objective_term_source("W_tenant_missed") == "predicted"
    assert objective_term_source("L_overdue") == "predicted"
    assert objective_term_source("P_protected") == "observed"
    assert objective_term_source("L_excess") == "observed"
    assert objective_term_source("F_fair") == "observed"
    assert objective_term_source("A_aging") == "observed"
    assert set(OBJECTIVE_TERM_SOURCES) == {
        "M_missed",
        "W_tenant_missed",
        "R_chain",
        "B_blocked",
        "P_protected",
        "L_excess",
        "L_overdue",
        "F_fair",
        "A_aging",
        "C_cost",
    }
    with pytest.raises(KeyError):
        objective_term_source("unknown")


def test_invalid_values_and_thresholds_are_rejected():
    with pytest.raises(ValueError):
        predicted_indicators(-1.0, 10.0, 120.0, 55.0)
    with pytest.raises(ValueError):
        observed_indicators(10.0, 10.0, 0.0, 55.0)
    with pytest.raises(ValueError):
        predicted_indicators(float("nan"), 10.0, 120.0, 55.0)