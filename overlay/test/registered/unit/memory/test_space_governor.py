"""统一空间治理入口：PoolInventory + Admission + Victim + Swap。"""

from __future__ import annotations

import pytest
from types import SimpleNamespace

from sglang.srt.memory.resource import (
    Footprint,
    MoveMode,
    PoolInventory,
    PoolKind,
    PoolSpec,
)
from sglang.srt.memory.space_governor import SpaceGovernor


def _inventory(*, kv_capacity=2_000, mem_capacity=2_000) -> PoolInventory:
    inventory = PoolInventory(
        {
            PoolKind.MEM: PoolSpec(
                PoolKind.MEM, mem_capacity, 1_000, MoveMode.SWAP
            ),
            PoolKind.MAMBA: PoolSpec(
                PoolKind.MAMBA, 2_000, 1_000, MoveMode.NONE
            ),
            PoolKind.KV: PoolSpec(PoolKind.KV, kv_capacity, 100, MoveMode.REPLAY),
        }
    )
    return inventory


def test_fits_without_victim_or_plan():
    inventory = _inventory()
    governor = SpaceGovernor(inventory, candidate_slots=1, host_slots=1)

    decision = governor.decide(
        session="new",
        footprint=Footprint(kv_bytes=100),
        kv_tokens=1,
        page=1,
    )

    assert decision.status == "fits"
    assert decision.resolved is True
    assert decision.admission.status == "fits"
    assert decision.victim is None
    assert decision.plan.actions == ()


def test_unified_memory_demotes_mem_before_dropping_kv():
    inventory = _inventory()
    inventory.place(
        "quiet",
        Footprint(mem_bytes=1_000, kv_bytes=2_000),
        tenant="quiet-tenant",
    )
    governor = SpaceGovernor(
        inventory,
        unified_memory=True,
        candidate_slots=1,
        host_slots=1,
    )

    decision = governor.decide(session="new", kv_tokens=10, page=10)

    assert decision.status == "reclaim"
    assert decision.resolved is True
    assert decision.admission.blocked == ("kv",)
    assert decision.pressure is PoolKind.KV
    assert decision.victim == "quiet"
    assert decision.ranked == ("quiet",)
    assert len(decision.plan.actions) == 1
    action = decision.plan.actions[0]
    assert action.session == "quiet"
    assert action.tenant == "quiet-tenant"
    assert action.pool is PoolKind.MEM
    assert action.mode is MoveMode.SWAP
    assert action.via is PoolKind.MEM
    assert decision.plan.destructive() is False


def test_without_unified_memory_only_replay_is_available():
    inventory = _inventory()
    inventory.place("quiet", Footprint(mem_bytes=1_000, kv_bytes=2_000))
    governor = SpaceGovernor(inventory, candidate_slots=1, host_slots=1)

    decision = governor.decide(session="new", kv_tokens=10, page=10)

    assert decision.status == "reclaim"
    assert decision.resolved is True
    assert [action.session for action in decision.plan.actions] == ["quiet"]
    action = decision.plan.actions[0]
    assert action.pool is PoolKind.KV
    assert action.mode is MoveMode.REPLAY
    assert action.via is None


def test_victim_policy_controls_reclaim_order():
    inventory = _inventory()
    inventory.place("first", Footprint(mem_bytes=1_000))
    inventory.place("second", Footprint(mem_bytes=1_000))
    policy = SimpleNamespace(order_candidates=lambda eligible: ["second", "first"])
    governor = SpaceGovernor(
        inventory,
        victim_policy=policy,
        candidate_slots=1,
        host_slots=1,
    )

    decision = governor.decide(session="new", published=True)

    assert decision.ranked == ("second", "first")
    assert decision.victim == "second"
    assert decision.status == "reclaim"
    assert decision.admission.blocked == ("mem",)
    assert [action.session for action in decision.plan.actions] == ["second"]
    assert decision.plan.actions[0].pool is PoolKind.MEM


def test_write_without_candidate_is_blocked_not_raised():
    inventory = _inventory()
    governor = SpaceGovernor(inventory, candidate_slots=1, host_slots=1)

    decision = governor.decide(session="new", write=True)

    assert decision.status == "blocked"
    assert decision.resolved is False
    assert decision.victim is None
    assert decision.admission.blocked == ("victim",)
    assert decision.plan.actions == ()


def test_missing_pool_capacity_stays_unknown():
    inventory = PoolInventory(
        {PoolKind.KV: PoolSpec(PoolKind.KV, 1_000, 100, MoveMode.REPLAY)}
    )
    governor = SpaceGovernor(inventory, candidate_slots=1, host_slots=1)

    decision = governor.decide(session="new", published=True)

    assert decision.status == "unknown"
    assert decision.resolved is False
    assert "mem" in decision.admission.unknown
    assert decision.plan.actions == ()


def test_partial_plan_reports_shortfall_as_blocked():
    inventory = _inventory(kv_capacity=300)
    inventory.place("tiny", Footprint(kv_bytes=300))
    governor = SpaceGovernor(inventory, candidate_slots=1, host_slots=1)

    decision = governor.decide(session="new", kv_tokens=10, page=10)

    assert decision.status == "blocked"
    assert decision.resolved is False
    assert decision.pressure is PoolKind.KV
    assert decision.plan.freed_bytes == 300
    assert decision.plan.shortfall_bytes == 700