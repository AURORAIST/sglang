"""L2：压力下的换出顺序，以及让位的受益/受损转移账本。"""

from __future__ import annotations

import pytest

from sglang.srt.memory.lifecycle import (
    Candidate,
    Conversion,
    TransferLedger,
    conversion_policy,
    plan_pressure,
)
from sglang.srt.memory.resource import MoveMode, PoolKind


def _candidate(pool, bytes_, mode, cost_ns, *, session="s", tenant="a", idle=0):
    return Candidate(
        session=session,
        tenant=tenant,
        pool=pool,
        bytes=bytes_,
        mode=mode,
        cost_ns=cost_ns,
        idle_ns=idle,
    )


def test_demotion_of_idle_mem_comes_before_dropping_kv_tail():
    plan = plan_pressure(
        pressure=PoolKind.KV,
        need_bytes=1_000,
        candidates=[
            _candidate(PoolKind.KV, 1_000, MoveMode.REPLAY, 900_000, session="kv"),
            _candidate(PoolKind.MEM, 800, MoveMode.SWAP, 2_500, session="mem", idle=5),
        ],
        conversions=[Conversion(PoolKind.MEM, PoolKind.KV, 1.0)],
    )

    assert [action.session for action in plan.actions] == ["mem", "kv"]
    assert plan.actions[0].via is PoolKind.MEM
    assert plan.freed_bytes == 1_800
    assert plan.shortfall_bytes == 0
    assert plan.destructive() is False


def test_same_pool_candidates_are_ordered_by_cost_per_freed_byte():
    plan = plan_pressure(
        pressure=PoolKind.MEM,
        need_bytes=2_000,
        candidates=[
            _candidate(PoolKind.MEM, 1_000, MoveMode.SWAP, 5_000, session="dear"),
            _candidate(PoolKind.MEM, 1_000, MoveMode.SWAP, 1_000, session="cheap"),
        ],
    )

    assert [action.session for action in plan.actions] == ["cheap", "dear"]
    assert plan.freed_bytes == 2_000


def test_destructive_release_is_only_touched_when_nothing_else_frees_enough():
    # 销毁整个会话来腾 KV（mode=NONE）必须排在“重放 KV”之后。
    plan = plan_pressure(
        pressure=PoolKind.KV,
        need_bytes=1_000,
        candidates=[
            _candidate(PoolKind.KV, 1_000, MoveMode.NONE, 1, session="destroy"),
            _candidate(PoolKind.KV, 200, MoveMode.REPLAY, 1_000, session="replay"),
        ],
    )

    assert [action.session for action in plan.actions] == ["replay", "destroy"]
    assert plan.actions[-1].destructive is True
    assert plan.destructive() is True


def test_mamba_bytes_cannot_be_counted_against_kv_pressure():
    # 没有声明 mamba -> kv 的换算时，Mamba 槽释放的字节不能冒充 KV。
    plan = plan_pressure(
        pressure=PoolKind.KV,
        need_bytes=1_000,
        candidates=[_candidate(PoolKind.MAMBA, 1_000, MoveMode.NONE, 1, session="m")],
    )

    assert plan.actions == ()
    assert plan.shortfall_bytes == 1_000


def test_shortfall_is_reported_instead_of_guessed():
    plan = plan_pressure(
        pressure=PoolKind.KV,
        need_bytes=1_000,
        candidates=[_candidate(PoolKind.KV, 300, MoveMode.REPLAY, 10)],
    )

    assert plan.freed_bytes == 300
    assert plan.shortfall_bytes == 700


def test_zero_need_and_candidates_from_other_pools_without_conversion_are_ignored():
    assert plan_pressure(pressure=PoolKind.KV, need_bytes=0, candidates=[]).actions == ()

    plan = plan_pressure(
        pressure=PoolKind.KV,
        need_bytes=500,
        candidates=[_candidate(PoolKind.MEM, 1_000, MoveMode.SWAP, 10)],
    )
    assert plan.actions == ()
    assert plan.shortfall_bytes == 500


def test_transfer_ledger_pairs_victim_with_beneficiaries():
    ledger = TransferLedger()
    ledger.record(
        window=1,
        victim_tenant="quiet",
        victim_session="s-quiet",
        pool=PoolKind.MEM,
        amount_bytes=1_000,
        victim_cost_ns=2_500,
        beneficiaries=[("heavy", 0.6), ("mid", 0.4)],
    )
    ledger.record(
        window=1,
        victim_tenant="heavy",
        victim_session="s-heavy",
        pool=PoolKind.KV,
        amount_bytes=2_000,
        victim_cost_ns=900_000,
        beneficiaries=[("quiet", 1.0)],
    )

    summary = ledger.summary(1)
    assert summary.harm_ns == 902_500
    assert summary.harm_bytes == 3_000
    assert summary.benefit_ns["heavy"] == pytest.approx(1_500)
    assert summary.benefit_ns["mid"] == pytest.approx(1_000)
    assert summary.benefit_ns["quiet"] == pytest.approx(900_000)
    assert summary.unclaimed_ns == 0

    totals = ledger.totals()
    assert totals["quiet"]["harm_ns"] == pytest.approx(2_500)
    assert totals["quiet"]["benefit_ns"] == pytest.approx(900_000)
    assert totals["quiet"]["net_ns"] == pytest.approx(897_500)
    assert totals["heavy"]["net_ns"] == pytest.approx(1_500 - 900_000)


def test_unclaimed_capacity_is_not_disguised_as_anyone_benefit():
    ledger = TransferLedger()
    ledger.record(
        window=2,
        victim_tenant="a",
        victim_session="s",
        pool=PoolKind.MEM,
        amount_bytes=1_000,
        victim_cost_ns=2_500,
    )

    summary = ledger.summary(2)
    assert summary.benefit_ns == {}
    assert summary.unclaimed_ns == 2_500
    assert ledger.totals()["a"]["net_ns"] == pytest.approx(-2_500)
    assert ledger.snapshot()["transfers"] == 1


def test_conversion_is_declared_only_with_a_unified_memory_pool():
    assert conversion_policy(unified_memory=False) == ()
    policy = conversion_policy(unified_memory=True)
    assert len(policy) == 1 and policy[0].from_pool is PoolKind.MEM
    assert policy[0].to_pool is PoolKind.KV


def test_kv_release_is_counted_in_tokens_not_fake_nanoseconds():
    ledger = TransferLedger()
    ledger.record(
        window=3,
        victim_tenant="a",
        victim_session="s",
        pool=PoolKind.KV,
        amount_bytes=0,
        victim_cost_ns=0,
        victim_tokens=2_000,
        beneficiaries=[("b", 1.0)],
    )

    summary = ledger.summary(3)
    assert summary.harm_tokens == 2_000
    assert summary.harm_ns == 0
    assert ledger.totals()["a"]["harm_tokens"] == 2_000
