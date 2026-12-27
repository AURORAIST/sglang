"""L1：三个池的容量/占用/可迁移性，以及按池观测的迁移代价。"""

from __future__ import annotations

import pytest

from sglang.srt.memory.resource import (
    Footprint,
    MoveEstimator,
    MoveMode,
    PoolInventory,
    PoolKind,
    PoolSpec,
)

MEM_SPEC = PoolSpec(
    kind=PoolKind.MEM, capacity_bytes=4_000, unit_bytes=1_000, move=MoveMode.SWAP,
    swap_tier="pinned",
)
MAMBA_SPEC = PoolSpec(
    kind=PoolKind.MAMBA, capacity_bytes=2_000, unit_bytes=1_000, move=MoveMode.NONE
)
KV_SPEC = PoolSpec(
    kind=PoolKind.KV, capacity_bytes=10_000, unit_bytes=10, move=MoveMode.REPLAY
)


def _inventory() -> PoolInventory:
    return PoolInventory(
        {PoolKind.MEM: MEM_SPEC, PoolKind.MAMBA: MAMBA_SPEC, PoolKind.KV: KV_SPEC}
    )


def test_footprint_reports_each_pool_and_total():
    footprint = Footprint(mem_bytes=1_000, mamba_bytes=2_000, kv_bytes=3_000)

    assert footprint.bytes_of(PoolKind.MEM) == 1_000
    assert footprint.bytes_of(PoolKind.MAMBA) == 2_000
    assert footprint.bytes_of(PoolKind.KV) == 3_000
    assert footprint.total_bytes == 6_000
    assert footprint.only(PoolKind.KV) == Footprint(kv_bytes=3_000)


def test_footprint_rejects_negative_bytes():
    with pytest.raises(ValueError):
        Footprint(mem_bytes=-1)


def test_inventory_tracks_usage_per_pool_and_per_session():
    inventory = _inventory()

    inventory.place("s1", Footprint(mem_bytes=1_000, mamba_bytes=1_000), tenant="a")
    inventory.place("s2", Footprint(kv_bytes=2_000), tenant="b")

    assert inventory.used(PoolKind.MEM) == 1_000
    assert inventory.used(PoolKind.MAMBA) == 1_000
    assert inventory.used(PoolKind.KV) == 2_000
    assert inventory.free(PoolKind.MEM) == 3_000
    assert inventory.tenant_of("s2") == "b"

    previous = inventory.place("s1", Footprint(mem_bytes=2_000), tenant="a")
    assert previous.mem_bytes == 1_000
    assert inventory.used(PoolKind.MEM) == 2_000
    assert inventory.used(PoolKind.MAMBA) == 0  # 覆盖而不是累加

    inventory.release("s1")
    assert inventory.used(PoolKind.MEM) == 0
    assert inventory.sessions() == ("s2",)


def test_inventory_reports_oversubscription_honestly():
    inventory = _inventory()
    inventory.place("s1", Footprint(mem_bytes=5_000))

    # 超额订阅是真实中间态：占用如实报出，是否放行由 L2 决定。
    assert inventory.free(PoolKind.MEM) == -1_000
    assert inventory.occupancy(PoolKind.MEM) == 1.25
    assert inventory.fits(PoolKind.MEM, 1) is False


def test_move_mode_comes_from_the_pool_spec():
    inventory = _inventory()

    assert inventory.move_mode(PoolKind.MEM) is MoveMode.SWAP
    assert inventory.move_mode(PoolKind.MAMBA) is MoveMode.NONE
    assert inventory.move_mode(PoolKind.KV) is MoveMode.REPLAY
    assert MEM_SPEC.slots == 4


def test_move_estimator_is_per_pool_and_ignores_bad_samples():
    estimator = MoveEstimator()

    assert estimator.estimate_ns(PoolKind.MEM, MoveMode.SWAP, 100) is None
    estimator.observe(PoolKind.MEM, MoveMode.SWAP, 0, 10)
    assert estimator.estimate_ns(PoolKind.MEM, MoveMode.SWAP, 100) is None

    estimator.observe(PoolKind.MEM, MoveMode.SWAP, 1_000, 1_000)  # 1 ns/B
    assert estimator.estimate_ns(PoolKind.MEM, MoveMode.SWAP, 100) == 100

    estimator.observe(PoolKind.MEM, MoveMode.SWAP, 1_000, 3_000)  # 3 ns/B -> EWMA 1.4
    assert estimator.estimate_ns(PoolKind.MEM, MoveMode.SWAP, 100) == 140
    # 别的池不会借用这次观测。
    assert estimator.estimate_ns(PoolKind.KV, MoveMode.REPLAY, 100) is None

    snapshot = estimator.snapshot()
    assert snapshot["mem:swap"]["samples"] == 2
