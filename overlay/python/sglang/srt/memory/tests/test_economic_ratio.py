"""B3 tests: one price vector, one window, explicit reuse and safe zero cases."""

from __future__ import annotations

import math

import pytest

from sglang.srt.memory.ledger.economics import (
    avoided_cost_ms_eq,
    eviction_ratio_ms_eq,
    prefetch_ratio_ms_eq,
    residency_cost_ms_eq,
    scalarize_cost,
)

PRICES = {"gpu_slot_s": 100.0, "kv_token_s": 0.5}


def test_vector_must_be_scalarised_with_common_prices():
    vector = {"gpu_slot_s": 2.0, "kv_token_s": 200.0}
    assert scalarize_cost(vector, PRICES) == pytest.approx(2.0 * 100.0 + 200.0 * 0.5)
    with pytest.raises(ValueError):
        scalarize_cost(vector, {"gpu_slot_s": 100.0})
    # A price vector may contain dimensions absent from this state; only vector
    # dimensions need prices.  Extra prices are harmless and preserved globally.
    assert scalarize_cost({"gpu_slot_s": 1.0}, PRICES) == pytest.approx(100.0)
    # A raw ms quantity has no slot-seconds dimension and cannot be divided in.
    with pytest.raises(ValueError):
        scalarize_cost({"slot_seconds": 1.0}, PRICES)


def test_window_and_reuse_multiplicity_share_the_same_basis():
    args = dict(
        occupancy={"gpu_slot_s": 1.0, "kv_token_s": 0.0},
        prices=PRICES,
        restore_ms=10.0,
        recompute_ms=20.0,
        p_reuse=0.5,
        expected_reuses=1.0,
    )
    one = eviction_ratio_ms_eq(window_s=2.0, **args)
    longer = eviction_ratio_ms_eq(window_s=4.0, **args)
    assert longer["c_res_ms_eq"] == pytest.approx(2.0 * one["c_res_ms_eq"])
    assert longer["rho"] == pytest.approx(2.0 * one["rho"])
    assert longer["saved_ms_eq"] == pytest.approx(0.5 * (10.0 + 20.0))

    reused = eviction_ratio_ms_eq(window_s=2.0, **{**args, "expected_reuses": 3.0})
    assert reused["saved_ms_eq"] == pytest.approx(3.0 * one["saved_ms_eq"])
    assert reused["rho"] == pytest.approx(one["rho"] / 3.0)


def test_price_vector_changes_rho_and_is_the_only_scalarisation():
    cost = {"gpu_slot_s": 1.0, "kv_token_s": 1000.0}
    cheap_kv = {"gpu_slot_s": 100.0, "kv_token_s": 0.1}
    expensive_kv = {"gpu_slot_s": 100.0, "kv_token_s": 1.0}
    a = eviction_ratio_ms_eq(
        cost, cheap_kv, window_s=1.0, restore_ms=20.0, recompute_ms=30.0
    )
    b = eviction_ratio_ms_eq(
        cost, expensive_kv, window_s=1.0, restore_ms=20.0, recompute_ms=30.0
    )
    assert a["saved_ms_eq"] == pytest.approx(50.0)
    assert b["c_res_ms_eq"] > a["c_res_ms_eq"]
    assert b["rho"] > a["rho"]


def test_zero_benefit_and_zero_over_zero_are_explicit():
    base = dict(
        occupancy={"gpu_slot_s": 1.0},
        prices=PRICES,
        window_s=1.0,
        restore_ms=0.0,
        recompute_ms=0.0,
        p_reuse=0.0,
    )
    zero_benefit = eviction_ratio_ms_eq(**base)
    assert math.isinf(zero_benefit["rho"])
    assert zero_benefit["status"] == "zero_benefit"

    zero_cost = eviction_ratio_ms_eq(
        **{**base, "occupancy": {"gpu_slot_s": 0.0}}
    )
    assert zero_cost["rho"] is None
    assert zero_cost["status"] == "undefined_zero_over_zero"

    no_cost = eviction_ratio_ms_eq(
        occupancy={"gpu_slot_s": 0.0},
        prices=PRICES,
        window_s=1.0,
        restore_ms=20.0,
        recompute_ms=0.0,
    )
    assert no_cost["rho"] == 0.0
    assert no_cost["status"] == "defined"


def test_prefetch_includes_move_and_displaced_victim_cost():
    kwargs = dict(
        occupancy={"gpu_slot_s": 1.0},
        prices=PRICES,
        window_s=1.0,
        restore_ms=20.0,
        recompute_ms=30.0,
    )
    evict = eviction_ratio_ms_eq(**kwargs)
    prefetch = prefetch_ratio_ms_eq(
        **kwargs, prefetch_cost_ms_eq=15.0, displaced_loss_ms_eq=10.0
    )
    assert prefetch["c_res_ms_eq"] == pytest.approx(
        evict["c_res_ms_eq"] + 15.0 + 10.0
    )
    assert prefetch["rho"] > evict["rho"]
    assert prefetch["ratio_kind"] == "prefetch"
    with pytest.raises(ValueError):
        prefetch_ratio_ms_eq(**kwargs, prefetch_cost_ms_eq=-1.0)


def test_invalid_inputs_and_bounds_are_rejected():
    with pytest.raises(ValueError):
        scalarize_cost({"gpu_slot_s": -1.0}, PRICES)
    with pytest.raises(ValueError):
        scalarize_cost({"gpu_slot_s": 1.0}, {"gpu_slot_s": -1.0})
    with pytest.raises(ValueError):
        residency_cost_ms_eq({"gpu_slot_s": 1.0}, PRICES, window_s=0.0)
    with pytest.raises(ValueError):
        avoided_cost_ms_eq(0.0, 0.0, p_reuse=1.1)
    with pytest.raises(ValueError):
        avoided_cost_ms_eq(float("nan"), 0.0)
    with pytest.raises(ValueError):
        eviction_ratio_ms_eq(
            {"gpu_slot_s": 1.0},
            PRICES,
            window_s=1.0,
            restore_ms=0.0,
            recompute_ms=0.0,
            expected_reuses=-1.0,
        )