"""L2 转移记录器：换出（受损）与占用（得益）在窗口内配对。"""

from __future__ import annotations

from sglang.srt.memory.ledger.transfers import TransferRecorder
from sglang.srt.memory.resource import PoolKind


def _recorder(clock, *, window_ns=1_000, enabled=True):
    return TransferRecorder(window_ns=window_ns, enabled=enabled, clock=clock)


def test_release_then_take_pairs_victim_with_beneficiary():
    now = [0]
    recorder = _recorder(lambda: now[0])

    recorder.release(
        session="quiet", tenant="quiet", bytes=1_000, cost_ns=2_500, at_ns=100
    )
    assert recorder.take(session="heavy", tenant="heavy", at_ns=200) == 1

    snapshot = recorder.snapshot(at_ns=200)
    assert snapshot["transfers"] == 1
    assert snapshot["pending"] == 0
    tenant = snapshot["tenants"]["quiet"]
    assert tenant["harm_ns"] == 2_500
    assert snapshot["tenants"]["heavy"]["benefit_ns"] == 2_500
    assert snapshot["tenants"]["heavy"]["net_ns"] == 2_500


def test_a_session_taking_its_own_slot_back_is_not_a_benefit():
    recorder = _recorder(lambda: 0)

    recorder.release(session="s1", tenant="a", bytes=1_000, cost_ns=2_500, at_ns=100)
    assert recorder.take(session="s1", tenant="a", at_ns=150) == 0

    snapshot = recorder.snapshot(at_ns=150)
    assert snapshot["transfers"] == 0
    assert snapshot["pending"] == 1


def test_unclaimed_release_expires_into_the_ledger_without_a_beneficiary():
    recorder = _recorder(lambda: 0, window_ns=1_000)

    recorder.release(session="s1", tenant="a", bytes=1_000, cost_ns=2_500, at_ns=100)
    assert recorder.expire(at_ns=2_000) == 1

    snapshot = recorder.snapshot(at_ns=2_000)
    assert snapshot["transfers"] == 1
    assert snapshot["tenants"]["a"]["net_ns"] == -2_500


def test_pending_cap_flushes_oldest_as_unclaimed():
    recorder = TransferRecorder(window_ns=10**12, max_pending=2, clock=lambda: 0)
    for index in range(3):
        recorder.release(
            session=f"s{index}", tenant=f"t{index}", bytes=10, cost_ns=5, at_ns=index
        )

    snapshot = recorder.snapshot(at_ns=3)
    assert snapshot["pending"] == 2
    assert snapshot["transfers"] == 1
    assert snapshot["tenants"]["t0"]["net_ns"] == -5


def test_disabled_recorder_records_nothing():
    recorder = _recorder(lambda: 0, enabled=False)

    recorder.release(session="s1", tenant="a", bytes=1_000, cost_ns=2_500, at_ns=0)
    assert recorder.take(session="s2", tenant="b", at_ns=1) == 0

    snapshot = recorder.snapshot()
    assert snapshot["enabled"] is False
    assert snapshot["transfers"] == 0


def test_pool_is_carried_on_the_transfer():
    recorder = _recorder(lambda: 0)
    recorder.release(
        session="s1",
        tenant="a",
        bytes=1_000,
        cost_ns=2_500,
        pool=PoolKind.MEM,
        at_ns=0,
    )
    recorder.take(session="s2", tenant="b", at_ns=1)

    transfer = recorder.ledger.transfers[0]
    assert transfer.pool is PoolKind.MEM
    assert transfer.beneficiaries == (("b", 1.0),)




def test_kv_obligations_outlive_the_slot_window_so_replays_can_still_settle():
    recorder = TransferRecorder(window_ns=1_000, kv_window_ns=100_000, clock=lambda: 0)
    recorder.release(
        session="s1", tenant="a", bytes=0, cost_ns=0, pool=PoolKind.KV, tokens=900, units=900
    )

    recorder.expire(at_ns=5_000)  # 已过槽窗口，但仍在 KV 窗口内
    assert recorder.written_off == 0
    assert recorder.settle(session="s1", tokens=900) == 900
    assert recorder.snapshot(at_ns=5_000)["tenants"]["a"]["harm_tokens"] == 900
