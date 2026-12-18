"""Tests for the expected-value admission model.

Each test pins one reason the old model admitted warm-ups that could not pay:
an impossible window, GPU waste left unpriced, and a slot taken from a better
occupant. A warm-up is admitted only when its expected gain clears all three.
"""

from sglang.srt.memory.shadow_admission import (
    AdmissionInput,
    calibrate_ratio,
    decide,
    hard_window_p,
)

PREFIX = 8192


def _close(actual, expected, tol=1e-6):
    return abs(actual - expected) <= tol


def _input(**overrides):
    values = {
        "prefix_tokens": PREFIX,
        "expected_reuse": 1.0,
        "declared_window_ms": 0.0,
        "warm_ms": 300.0,
        "saved_ms": 200.0,
    }
    values.update(overrides)
    return AdmissionInput(**values)


def test_p_zero_is_impossible_window():
    """A warm-up that cannot finish inside the window can only waste GPU."""
    decision = decide(_input(declared_window_ms=5000.0, p_complete=0.0))

    assert not decision.admit
    assert decision.reason == "impossible_window"
    assert decision.e_gain_ms == 0.0
    assert _close(decision.e_waste_ms, 300.0)


def test_positive_expected_gain_can_still_lose_to_waste():
    """E_gain above zero is not enough once waste and exposure are charged."""
    decision = decide(
        _input(
            expected_reuse=0.5,
            declared_window_ms=0.0,
            p_complete=0.2,
        )
    )

    assert _close(decision.e_gain_ms, 20.0)  # 0.2 * 0.5 * 200
    assert _close(decision.e_waste_ms, 240.0)  # 0.8 * 300
    assert decision.net_ms < 0
    assert not decision.admit
    assert decision.reason in {"no_window", "negative_latency"}


def test_slot_opportunity_cost_keeps_incumbent():
    """A candidate must beat the gain of the slot it would displace."""
    blocked = decide(_input(declared_window_ms=1000.0, slot_price_ms=500.0))
    assert not blocked.admit
    assert blocked.reason == "slot_opportunity_cost"

    admitted = decide(_input(declared_window_ms=1000.0, slot_price_ms=100.0))
    assert admitted.admit
    assert _close(admitted.net_ms, 200.0)


def test_certain_window_admits():
    """The default p=1 with enough window keeps the original admission."""
    decision = decide(_input(declared_window_ms=1000.0))

    assert decision.admit
    assert decision.reason == "admitted"
    assert decision.p_complete == 1.0
    assert _close(decision.net_ms, 200.0)


def test_no_window_rejects_certain_hit():
    """Without a window, exposure alone makes the sure hit unprofitable."""
    decision = decide(_input(declared_window_ms=0.0))

    assert not decision.admit
    assert decision.reason == "no_window"
    assert _close(decision.exposure_ms, 300.0)


def test_free_warm_needs_no_window():
    """A warm-up inside the scheduler slack is never charged exposure."""
    decision = decide(_input(warm_ms=10.0, declared_window_ms=0.0))

    assert decision.exposure_ms == 0.0
    assert decision.admit


def test_bootstrap_requires_certain_window():
    """Unsolicited exploration is only justified when completion is certain."""
    uncertain = decide(
        _input(expected_reuse=None, declared_window_ms=1000.0, p_complete=0.9),
        bootstrap_reuse=0.5,
    )
    assert not uncertain.admit
    assert uncertain.reason == "bootstrap_needs_certain_window"

    certain = decide(
        _input(expected_reuse=None, declared_window_ms=1000.0),
        bootstrap_reuse=0.5,
    )
    assert certain.admit
    assert _close(certain.net_ms, 100.0)  # 1.0 * 0.5 * 200


def test_hard_window_is_certain_when_warm_fits():
    """A warm-up that fits the window is a sure completion, else impossible."""
    assert hard_window_p(300.0, overlap_ms=0.0, window_ms=1000.0) == 1.0
    assert hard_window_p(300.0, overlap_ms=200.0, window_ms=100.0) == 1.0
    assert hard_window_p(300.0, overlap_ms=0.0, window_ms=0.0) == 0.0
    assert hard_window_p(300.0, overlap_ms=100.0, window_ms=100.0) == 0.0


def test_hard_window_free_warm_always_certain():
    """A warm-up inside the scheduler slack finishes whatever the window."""
    assert hard_window_p(10.0, window_ms=0.0) == 1.0


def test_calibrate_ratio_reads_back_observation():
    """The prior is rescaled by what the deployment measured, within bounds."""
    assert _close(calibrate_ratio(423.0, 292.0), 423.0 / 292.0, tol=1e-3)
    # No prediction yet: keep the prior untouched.
    assert calibrate_ratio(200.0, 0.0) == 1.0
    # A pathological ratio cannot swing admission across orders of magnitude.
    assert calibrate_ratio(1e9, 1.0) == 4.0
    assert calibrate_ratio(0.0, 100.0) == 0.25


def test_expected_reuses_amortise_one_warm():
    """One write can be repaid by the reads its rows still serve."""
    once = decide(_input(declared_window_ms=0.0))
    assert not once.admit
    assert once.net_ms < 0

    amortised = decide(_input(declared_window_ms=0.0, expected_reuses=3))
    assert amortised.admit
    assert _close(amortised.net_ms, 3 * 200.0 - 300.0)
    assert amortised.expected_reuses == 3.0


def test_expected_reuses_never_below_one():
    """A caller cannot make a warm-up look cheaper by zeroing the horizon."""
    decision = decide(_input(declared_window_ms=0.0, expected_reuses=0.0))
    assert decision.expected_reuses == 1.0
    assert not decision.admit


def test_config_reads_window_and_explore_overrides(monkeypatch):
    """The new controls are reachable from the environment."""
    from sglang.srt.memory.runtime.config import ShadowKVConfig

    monkeypatch.setenv("MEMT_SHADOW_KV_OBSERVE_WINDOW", "1")
    monkeypatch.setenv("MEMT_SHADOW_KV_EXPLORE_GPU_MS", "1234")
    config = ShadowKVConfig.from_env()
    assert config.observe_window is True
    assert config.explore_gpu_ms == 1234.0

