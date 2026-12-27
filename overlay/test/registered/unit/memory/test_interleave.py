"""L2-6：P0 优先的执行交错与提交预算。"""

from __future__ import annotations

import pytest

from sglang.srt.memory.lifecycle import (
    Demand,
    InterleaveConfig,
    b_knee,
    plan_step,
)


def _config(**overrides):
    base = {"commit_budget_tokens": 64, "p0_slack_tokens": 0}
    base.update(overrides)
    return InterleaveConfig(**base)


def test_p0_saturating_the_step_starves_commit_completely():
    decision = plan_step(
        Demand(decode_tokens=8, prefill_tokens=512, commit_tokens=256),
        _config(p0_slack_tokens=0),
    )

    assert decision.commit_tokens == 0
    assert decision.deferred_commit == 256
    assert decision.reason == "p0_saturated"


def test_commit_is_capped_by_the_budget_and_the_rest_is_deferred():
    decision = plan_step(
        Demand(commit_tokens=200), _config(commit_budget_tokens=64)
    )

    assert decision.commit_tokens == 64
    assert decision.deferred_commit == 136


def test_commit_runs_only_inside_the_declared_p0_slack():
    decision = plan_step(
        Demand(decode_tokens=4, commit_tokens=64),
        _config(p0_slack_tokens=8),
    )

    assert decision.commit_tokens == 64
    assert decision.reason == "budget"


def test_shadow_uses_only_leftover_budget_and_needs_the_gate_open():
    open_gate = plan_step(
        Demand(commit_tokens=32, shadow_tokens=64, shadow_gate_open=True),
        _config(commit_budget_tokens=64),
    )
    closed_gate = plan_step(
        Demand(commit_tokens=32, shadow_tokens=64, shadow_gate_open=False),
        _config(commit_budget_tokens=64),
    )

    assert (open_gate.commit_tokens, open_gate.shadow_tokens) == (32, 32)
    assert open_gate.reason == "shadow"
    assert closed_gate.shadow_tokens == 0
    assert closed_gate.reason == "shadow_gated"


def test_decode_width_caps_the_running_batch_before_commit_is_considered():
    decision = plan_step(
        Demand(decode_tokens=40), _config(decode_width=32, p0_slack_tokens=100)
    )

    assert decision.decode_tokens == 32


def test_budget_zero_keeps_the_feature_off():
    decision = plan_step(Demand(commit_tokens=999), _config(commit_budget_tokens=0))

    assert decision.commit_tokens == 0
    assert decision.deferred_commit == 999


def test_b_knee_snaps_down_to_the_chunk_boundary():
    assert b_knee(94.2, 0.0808) == 1_152
    assert b_knee(151.4, 0.2538) == 576
    with pytest.raises(ValueError):
        b_knee(1.0, 0.0)
