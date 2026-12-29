"""UT1-UT12 for the v3.2 B6 gap-debt ledger."""

from __future__ import annotations

import math

import pytest

from sglang.srt.memory.ledger.gap_debt import GapDebtLedger

THETA_MS = 55.0
THETA_S = 0.055
EPS = 1e-9


def new_ledger() -> GapDebtLedger:
    return GapDebtLedger(THETA_MS)


def test_ut1_normal_completion_clears_live_and_persists_late_hist():
    ledger = new_ledger()
    ledger.note_first_token("t1", "r1", 0.0)
    settled = ledger.note_token("t1", "r1", 0.100)
    assert settled["gap_s"] == pytest.approx(0.100)
    assert settled["late_s"] == pytest.approx(0.100 - THETA_S)
    assert ledger.live_debt_s(0.100) == pytest.approx(0.0)
    assert ledger.hist_debt_s("t1") == pytest.approx(0.045)
    assert ledger.hist_late_count("t1") == 1

    record = ledger.exit_request("t1", "r1", 0.150, "completed")
    assert record["counted_exit"] is False
    assert record["tail_debt_s"] == 0.0
    assert ledger.live_debt_s(0.150) == 0.0
    assert ledger.hist_debt_s("t1") == pytest.approx(0.045)
    assert ledger.exit_count("t1") == 0


@pytest.mark.parametrize(
    ("outcome", "expected_count"),
    [
        ("client_cancel", 1),
        ("server_timeout", 1),
        ("server_error", 1),
        ("decode_exit", 1),
        ("close", 1),
    ],
)
def test_ut2_ut3_ut4_ut5_noncompleted_exits_clear_live_and_count_tail(
    outcome, expected_count
):
    ledger = new_ledger()
    ledger.note_first_token("t1", "r1", 0.0)
    assert ledger.live_debt_s(0.100) == pytest.approx(0.045)
    record = ledger.exit_request("t1", "r1", 0.100, outcome)
    assert record["already_exited"] is False
    assert record["counted_exit"] is True
    assert record["tail_debt_s"] == pytest.approx(0.045)
    assert ledger.live_debt_s(0.200) == 0.0
    assert ledger.hist_debt_s("t1") == 0.0
    assert ledger.exit_count("t1") == expected_count
    assert ledger.exit_late_count("t1") == 1
    assert ledger.exit_late_debt_s("t1") == pytest.approx(0.045)
    assert ledger.active_count() == 0
    assert ledger.invariant_errors(0.200) == []


def test_ut6_repeated_exit_and_cancel_are_idempotent():
    ledger = new_ledger()
    ledger.note_first_token("t1", "r1", 0.0)
    first = ledger.exit_request("t1", "r1", 0.100, "client_cancel")
    second = ledger.exit_request("t1", "r1", 0.120, "client_cancel")
    assert first["already_exited"] is False
    assert second["already_exited"] is True
    assert second["counted_exit"] is False
    assert ledger.exit_count("t1") == 1
    assert ledger.exit_late_count("t1") == 1
    assert ledger.exit_late_debt_s("t1") == pytest.approx(0.045)
    assert ledger.live_debt_s(0.200) == 0.0
    # A late token for an already closed request must be ignored, not settled.
    assert ledger.note_token("t1", "r1", 0.130) is None
    assert ledger.ignored_tokens == 1
    assert ledger.hist_debt_s("t1") == 0.0
    assert ledger.invariant_errors(0.200) == []


def test_ut7_empty_active_set_implies_zero_live_debt():
    ledger = new_ledger()
    for idx, tenant in enumerate(("t1", "t2", "t3")):
        ledger.note_first_token(tenant, f"r{idx}", 0.0)
    assert ledger.live_debt_s(0.200) > 0
    for idx, tenant in enumerate(("t1", "t2", "t3")):
        ledger.exit_request(tenant, f"r{idx}", 0.200, "decode_exit")
    assert ledger.active_count() == 0
    assert ledger.active_rids() == ()
    assert ledger.live_debt_s(10.0) == 0.0
    assert ledger.live_by_tenant_s(10.0) == {}
    assert ledger.invariant_errors(10.0) == []


def test_ut8_boundary_and_multi_gap_accumulation():
    ledger = new_ledger()
    ledger.note_first_token("t1", "r1", 0.0)
    # gap exactly theta: no violation, no hist, no late count.
    exact = ledger.note_token("t1", "r1", THETA_S)
    assert exact["late_s"] == pytest.approx(0.0)
    assert ledger.hist_debt_s("t1") == 0.0
    assert ledger.hist_late_count("t1") == 0

    # gap theta + 1ms: exactly one late settle.
    plus = ledger.note_token("t1", "r1", THETA_S + 0.055 + 0.001)
    assert plus["late_s"] == pytest.approx(0.001)
    # short gap below theta adds nothing, then a long gap adds once.
    short = ledger.note_token("t1", "r1", THETA_S + 0.055 + 0.001 + 0.020)
    assert short["late_s"] == pytest.approx(0.0)
    long_now = THETA_S + 0.055 + 0.001 + 0.020 + 0.080
    long = ledger.note_token("t1", "r1", long_now)
    assert long["late_s"] == pytest.approx(0.080 - THETA_S)
    assert ledger.hist_debt_s("t1") == pytest.approx(0.001 + 0.025)
    assert ledger.hist_late_count("t1") == 2
    assert ledger.settled_gaps == 4
    # live only tracks the current segment, not historical late gaps.
    assert ledger.live_debt_s(long_now + 0.054) == 0.0
    assert ledger.live_debt_s(long_now + 0.060) == pytest.approx(0.005)
    assert ledger.hist_debt_s("t1") == pytest.approx(0.026)


def test_ut9_completed_request_past_late_gaps_persists_in_cumulative_hist():
    ledger = new_ledger()
    ledger.note_first_token("t1", "r1", 0.0)
    ledger.note_first_token("t1", "r2", 0.0)
    ledger.note_token("t1", "r1", 0.100)  # 45 ms late
    ledger.exit_request("t1", "r1", 0.120, "completed")
    assert ledger.active_rids("t1") == ("r2",)
    # r1 has left I_t^decode, but its settled violation remains in cum hist.
    assert ledger.hist_debt_s("t1") == pytest.approx(0.045)
    assert ledger.hist_late_count("t1") == 1
    assert "r1" not in ledger.active_rids()
    ledger.exit_request("t1", "r2", 0.130, "completed")
    # Empty active set must not erase historical violations.
    assert ledger.active_count("t1") == 0
    assert ledger.live_debt_s(0.130) == 0.0
    assert ledger.hist_debt_s("t1") == pytest.approx(0.045)
    assert ledger.hist_late_count("t1") == 1


def test_ut10_exit_before_at_and_after_threshold_count_once():
    ledger = new_ledger()
    for rid, tenant in (
        ("before", "t1"),
        ("at", "t1"),
        ("after", "t1"),
        ("normal", "t1"),
    ):
        ledger.note_first_token(tenant, rid, 0.0)
    before = ledger.exit_request("t1", "before", 0.040, "client_cancel")
    at = ledger.exit_request("t1", "at", THETA_S, "server_timeout")
    after = ledger.exit_request("t1", "after", 0.100, "server_error")
    assert before["tail_debt_s"] == pytest.approx(0.0)
    assert at["tail_debt_s"] == pytest.approx(0.0)
    assert after["tail_debt_s"] == pytest.approx(0.045)
    assert ledger.exit_count("t1") == 3
    assert ledger.exit_late_count("t1") == 1
    assert ledger.exit_late_debt_s("t1") == pytest.approx(0.045)
    assert ledger.hist_debt_s("t1") == 0.0
    # Normal completion at the same elapsed time is not an exit tail.
    normal = ledger.exit_request("t1", "normal", 0.100, "completed")
    assert normal["counted_exit"] is False
    assert normal["tail_debt_s"] == 0.0
    assert ledger.exit_count("t1") == 3
    assert ledger.invariant_errors(0.200) == []


def test_ut11_same_timestamp_event_order_and_monotonic_clock():
    ledger = new_ledger()
    ledger.note_first_token("t1", "r1", 0.0)
    settled = ledger.note_token("t1", "r1", 0.100)
    assert settled["late_s"] == pytest.approx(0.045)
    exited = ledger.exit_request("t1", "r1", 0.100, "completed")
    assert exited["tail_s"] == pytest.approx(0.0)
    assert ledger.live_debt_s(0.100) == 0.0
    assert ledger.hist_debt_s("t1") == pytest.approx(0.045)

    ledger.note_first_token("t2", "r2", 0.200)
    ledger.exit_request("t2", "r2", 0.300, "server_timeout")
    assert ledger.exit_late_debt_s("t2") == pytest.approx(0.045)
    late = ledger.note_token("t2", "r2", 0.300)
    assert late is None
    assert ledger.hist_debt_s("t2") == 0.0
    assert ledger.live_debt_s(0.500) == 0.0

    with pytest.raises(ValueError):
        ledger.note_first_token("t2", "r3", 0.250)


def test_ut12_multi_request_tenant_aggregation_snapshot():
    ledger = new_ledger()
    ledger.note_first_token("a", "a1", 0.0)
    ledger.note_first_token("a", "a2", 0.0)
    ledger.note_first_token("b", "b1", 0.0)
    ledger.note_token("a", "a2", 0.060)  # 5 ms late hist
    ledger.note_token("a", "a1", 0.100)  # 45 ms late hist, next gap restarts
    # At 0.120: a1 has gap 20ms (live 0), a2 has gap 60ms (5ms live),
    # b1 has gap 120ms (65ms live).
    live = ledger.live_by_tenant_s(0.120)
    assert live.get("a", 0.0) == pytest.approx(0.005)
    assert live["b"] == pytest.approx(0.065)
    assert ledger.live_debt_s(0.120, "a") == pytest.approx(0.005)

    # a1 exits; a2 remains active, so a's live debt only loses a1's share.
    ledger.exit_request("a", "a1", 0.120, "client_cancel")
    assert ledger.active_rids("a") == ("a2",)
    assert ledger.live_by_tenant_s(0.120).get("a", 0.0) == pytest.approx(0.005)
    assert ledger.live_by_tenant_s(0.120)["b"] == pytest.approx(0.065)
    assert ledger.hist_debt_s("a") == pytest.approx(0.050)
    snap = ledger.snapshot(0.120)
    assert snap["active_count"] == 2
    assert snap["active_by_tenant"] == {"a": 1, "b": 1}
    assert snap["live_by_tenant_s"]["a"] == pytest.approx(0.005)
    assert snap["live_by_tenant_s"]["b"] == pytest.approx(0.065)
    assert snap["hist_debt_s"] == {"a": pytest.approx(0.050)}
    assert ledger.invariant_errors(0.120) == []


def test_invalid_outcome_theta_and_tenant_mismatch():
    with pytest.raises(ValueError):
        GapDebtLedger(0)
    ledger = new_ledger()
    with pytest.raises(ValueError):
        ledger.exit_request("t1", "missing", 0.0, "bogus")
    ledger.note_first_token("t1", "r1", 0.0)
    with pytest.raises(ValueError):
        ledger.note_token("t2", "r1", 0.010)
    with pytest.raises(ValueError):
        ledger.exit_request("t2", "r1", 0.010, "bogus_outcome")
    with pytest.raises(ValueError):
        ledger.exit_request("t2", "r1", 0.010, "client_cancel")
    # Failed tenant mismatch must leave the active row intact.
    assert ledger.active_rids("t1") == ("r1",)
    assert math.isfinite(ledger.live_debt_s(0.060))