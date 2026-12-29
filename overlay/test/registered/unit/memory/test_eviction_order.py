"""L2-5：真实驱逐走统一换出顺序（策略排序 + L2 物理优先级）。"""

from __future__ import annotations

import pytest

from sglang.srt.memory.mem.eviction import Eviction
order_victims = Eviction.order_victims
from sglang.srt.memory.resource import MoveEstimator, MoveMode, PoolKind


def _eligible(*sessions):
    return [(session, "i1", 1) for session in sessions]


def test_policy_order_is_preserved_when_every_mode_is_the_same(monkeypatch):
    monkeypatch.delenv("MEMT_EVICTION_ORDER", raising=False)

    ordered = order_victims(_eligible("b", "a"), slot_bytes=1_000)

    assert [item[0] for item in ordered] == ["b", "a"]


def test_legacy_mode_keeps_the_raw_policy_order(monkeypatch):
    monkeypatch.setenv("MEMT_EVICTION_ORDER", "legacy")

    assert [item[0] for item in order_victims(_eligible("b", "a"), slot_bytes=1_000)] == [
        "b",
        "a",
    ]


def test_invalid_mode_fails_fast(monkeypatch):
    monkeypatch.setenv("MEMT_EVICTION_ORDER", "fast")

    with pytest.raises(ValueError):
        order_victims(_eligible("a"), slot_bytes=1_000)


def test_zero_slot_bytes_falls_back_instead_of_dropping_candidates(monkeypatch):
    monkeypatch.delenv("MEMT_EVICTION_ORDER", raising=False)

    ordered = order_victims(_eligible("a", "b"), slot_bytes=0)

    assert [item[0] for item in ordered] == ["a", "b"]


def test_no_candidate_is_lost_when_the_plan_is_shorter(monkeypatch):
    monkeypatch.delenv("MEMT_EVICTION_ORDER", raising=False)

    ordered = order_victims(_eligible("a", "b", "c"), slot_bytes=500)

    assert [item[0] for item in ordered] == ["a", "b", "c"]


def test_estimator_is_used_to_price_the_same_pool_candidates(monkeypatch):
    monkeypatch.delenv("MEMT_EVICTION_ORDER", raising=False)
    estimator = MoveEstimator()
    estimator.observe(PoolKind.MEM, MoveMode.SWAP, 1_000, 2_500)

    ordered = order_victims(_eligible("a"), slot_bytes=1_000, estimator=estimator)

    assert [item[0] for item in ordered] == ["a"]
