"""The tenant fairness guard on the native admission and dispatch path.

The guard owns no step and no request: it answers "may this request start" and
"in which order", which is why every case below can be checked without a
scheduler, a device or a model. The three bounds are pinned separately -- the
per-tenant lanes, the leading-quantity window with its bounded deferral, and the
back-pressure a missed objective creates -- plus the switch that keeps the whole
thing off by default.
"""

from __future__ import annotations

import time

import pytest

from sglang.srt.memory.params import Params
from sglang.srt.memory.scheduler.fair_guard import FairGuard
from sglang.srt.memory.system import System
build_fair_guard = System.build_fair_guard


class Req:
    def __init__(self, rid, session, tokens=8, priority=None, finished=False):
        self.rid = rid
        self.session_id = session
        self.origin_input_ids = [0] * tokens
        self.output_ids = []
        self.priority = priority
        self._finished = finished

    def finished(self):
        return self._finished


class Batch:
    class _Mode:
        def is_extend(self):
            return False

    def __init__(self, reqs):
        self.reqs = reqs
        self.forward_mode = self._Mode()


class Memory:
    pass


class Scheduler:
    def __init__(self, memory=True):
        self.memory = Memory() if memory else None


def session_of(req):
    return req.session_id


def tenant_of(session):
    if session and "#" in session:
        return session.split("#", 1)[0]
    return "default"


def guard(**overrides):
    return FairGuard(Params(fair_guard=True, **overrides), session_of, tenant_of)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("MEMT_FAIR_GUARD", raising=False)


# -- the switch -------------------------------------------------------------


def test_the_guard_is_off_by_default():
    assert Params.from_env().fair_guard is False
    assert build_fair_guard(Scheduler()) is None


def test_the_switch_builds_the_guard_on_the_service_path(monkeypatch):
    monkeypatch.setenv("MEMT_FAIR_GUARD", "1")
    assert isinstance(build_fair_guard(Scheduler()), FairGuard)
    # A scheduler without a memory mount has no tenant identity to guard.
    assert build_fair_guard(Scheduler(memory=False)) is None


def test_invalid_switch_value_is_rejected(monkeypatch):
    monkeypatch.setenv("MEMT_FAIR_GUARD", "yes")
    with pytest.raises(ValueError, match="MEMT_FAIR_GUARD"):
        Params.from_env()


# -- per-tenant lanes -------------------------------------------------------


def test_a_third_request_of_one_tenant_waits_instead_of_being_admitted():
    policy = guard(max_per_tenant=2)
    running = [Req("a", "t0#0#0"), Req("b", "t0#0#0")]
    assert policy.admit(Req("c", "t0#0#0"), running) is False
    assert policy.admit(Req("d", "t1#0#0"), running) is True
    assert policy.queued == 1


# -- the leading-quantity window -------------------------------------------


def test_a_leading_tenant_yields_then_is_served_after_max_deferrals():
    policy = guard(window_ms=50.0, max_deferrals=2)
    now = time.monotonic()
    policy.ledger.value["rich"] = 0.200
    policy.ledger.value["poor"] = 0.0
    poor, rich = Req("p", "poor#0#0"), Req("r", "rich#0#0")
    running, competing = [poor], [poor, rich]
    assert policy.admit(rich, running, competing) is False
    assert policy.admit(rich, running, competing) is False
    # The bound: a tenant that has yielded its turn twice is served next.
    assert policy.admit(rich, running, competing) is True
    assert policy.yielded == 2 and policy.forced == 1
    assert policy.deferrals["rich"] == 0
    # Idle-time credit is not carried: the ledger only decayed, it was not reset.
    assert policy.ledger.value["rich"] == pytest.approx(0.200, abs=1e-4)


def test_a_tenant_inside_the_window_is_admitted():
    policy = guard(window_ms=50.0)
    now = time.monotonic()
    policy.ledger.value.update({"a": 0.030, "b": 0.010})
    policy.ledger.stamp.update(
        {tenant: now for tenant in ("a", "b")}
    )
    running = [Req("r", "b#0#0")]
    assert policy.admit(Req("x", "a#0#0"), running, [*running]) is True


# -- back-pressure ----------------------------------------------------------


def test_a_missed_first_token_objective_boosts_the_tenant_past_the_window():
    policy = guard(window_ms=1.0, ttft_ms=120.0, max_deferrals=2)
    req = Req("late", "rich#0#0")
    policy.on_queued(req)
    policy.arrival["late"] = time.monotonic() - 0.200
    # The tenant is far ahead of everyone, but its own request missed TTFT.
    policy.ledger.value["rich"] = 10.0
    policy.on_batch(Batch([req]), 0.010)
    assert policy.ttft_violations == 1
    assert policy.snapshot()["behind"] == ["rich"]
    assert policy.admit(req, [], [req]) is True
    assert policy.boosted == 1
    # Serving it clears the violation; the next request faces the window again.
    assert policy.is_behind("rich") is False


def test_a_missed_token_gap_is_counted_and_fades():
    policy = guard(gap_ms=55.0)
    req = Req("a", "t0#0#0")
    policy.on_queued(req)
    policy.last_token["a"] = time.monotonic() - 0.100
    policy.on_batch(Batch([req]), 0.010)
    assert policy.gap_violations == 1
    policy.behind["t0"] = time.monotonic() - 0.500
    # One objective window after the violation, the boost is over.
    assert policy.is_behind("t0") is False


def test_order_puts_a_behind_tenant_first_but_native_priority_still_wins():
    policy = guard()
    now = time.monotonic()
    behind = Req("h", "slow#0#0")
    ahead = Req("a", "fast#0#0")
    urgent = Req("u", "fast#0#1", priority=0)
    policy.arrival.update({"h": now, "a": now - 0.100, "u": now})
    policy.behind["slow"] = now
    queue = [ahead, behind]
    policy.order(queue)
    assert [req.rid for req in queue] == ["h", "a"]
    queue = [ahead, urgent]
    policy.order(queue)
    assert queue[0].rid == "u"


# -- accounting -------------------------------------------------------------


def test_recent_service_is_charged_like_the_policy_charges_it():
    policy = guard(kv_weight=0.5, kv_base=191)
    req = Req("a", "t0#0#0", tokens=100)
    policy.on_batch(Batch([req]), 0.010)
    assert policy.ledger.value["t0"] == pytest.approx(0.010 + 0.5 * 100 * 0.010 / 191)


def test_a_finished_request_leaves_no_tracked_state():
    policy = guard()
    req = Req("a", "t0#0#0", finished=True)
    policy.on_queued(req)
    policy.on_batch(Batch([req]), 0.001)
    assert "a" not in policy.arrival
    assert "a" not in policy.last_token
    assert "a" not in policy.first_token


def test_snapshot_exposes_the_three_bounds_and_the_violation_counters():
    policy = guard(max_per_tenant=2, window_ms=50.0, max_deferrals=2)
    policy.admit(Req("a", "t0#0#0"), [])
    report = policy.snapshot()
    assert report["enabled"] is True
    assert report["max_per_tenant"] == 2
    assert report["window_ms"] == 50.0
    assert report["max_deferrals"] == 2
    for counter in (
        "admitted",
        "queued_over_lanes",
        "yielded",
        "forced",
        "boosted",
        "ttft_violations",
        "gap_violations",
    ):
        assert counter in report
    assert report["admitted"] == 1


# -- one clock per step -----------------------------------------------------


def test_the_guard_pins_its_clock_to_the_step_not_the_process():
    """Every attention-TP rank must decide this step from the same clock."""
    policy = guard(max_per_tenant=2, window_ms=50.0)

    policy.set_clock(1000.0)
    req = Req("a", "t0#0#0")
    policy.on_queued(req)
    assert policy.arrival["a"] == 1000.0
    assert policy.now() == 1000.0
    assert policy.admit(req, []) is True

    policy.set_clock(None)
    assert policy.now() == pytest.approx(time.monotonic(), abs=1.0)
