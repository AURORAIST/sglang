"""Resource-ledger fairness signals wired into VDQ and FairGuard decisions."""

from __future__ import annotations

import pytest

from sglang.srt.memory.ledger.cost import PREFILL, Action
from sglang.srt.memory.params import Params
from sglang.srt.memory.scheduler.fair_guard import FairGuard
from sglang.srt.memory.scheduler.fairness import TenantFairnessController
from sglang.srt.memory.scheduler.vdq import VdqScheduler


class Req:
    def __init__(self, rid, session, tokens=8, priority=None):
        self.rid = rid
        self.session_id = session
        self.origin_input_ids = [0] * tokens
        self.output_ids = []
        self.priority = priority

    def finished(self):
        return False


class Batch:
    class _Mode:
        def is_extend(self):
            return True

    def __init__(self, reqs):
        self.reqs = reqs
        self.forward_mode = self._Mode()


def session_of(req):
    return req.session_id


def tenant_of(session):
    if session and "#" in session:
        return session.split("#", 1)[0]
    return "default"


def classify(batch):
    tokens = max((len(r.origin_input_ids) for r in batch.reqs), default=0)
    return Action(PREFILL, tokens, len(batch.reqs))


def _params(**overrides):
    values = dict(
        enabled=True,
        fair_scheduling=True,
        fairness_interval_ms=1.0,
        fairness_halflife_ms=10000.0,
        fairness_over_ratio=1.5,
        fairness_under_ratio=0.67,
        fairness_min_queries=2,
        max_deferrals=2,
    )
    values.update(overrides)
    return Params(**values)


def _seed(controller, now=100.0):
    for _ in range(2):
        controller.note_demand("a", Req("a", "a#0#0"), now)
        controller.note_demand("b", Req("b", "b#0#0"), now)
    controller.note_resource("a", "compute_s", 3.0, now)
    controller.note_resource("b", "compute_s", 1.0, now)
    controller.refresh(now)


def test_controller_turns_resource_share_into_under_and_over_sets():
    controller = TenantFairnessController(_params())
    _seed(controller)
    assert controller.is_over("a") is True
    assert controller.is_under("b") is True
    snapshot = controller.snapshot()
    assert snapshot["ratio_mode"] == "query"
    assert snapshot["over_served"] == ["a"]
    assert snapshot["under_served"] == ["b"]
    assert snapshot["jain_resource"] == pytest.approx(0.8)
    assert snapshot["worst_share_ratio"] == pytest.approx(1.5)
    assert snapshot["worst_share_ratio_tenant"] == "a"
    assert snapshot["share_ratio"]["a"] == pytest.approx(1.5)
    assert snapshot["share_ratio"]["b"] == pytest.approx(0.5)


def test_controller_uses_weights_when_configured():
    controller = TenantFairnessController(
        _params(tenant_weights={"a": 1.0, "b": 3.0})
    )
    _seed(controller)
    assert controller.is_over("a") is True
    assert controller.is_under("b") is True
    snapshot = controller.snapshot()
    assert snapshot["ratio_mode"] == "weight"
    assert snapshot["share_ratio"]["a"] == pytest.approx(3.0)
    assert snapshot["share_ratio"]["b"] == pytest.approx(1.0 / 3.0, abs=1e-3)


def test_controller_decays_stale_resource_and_demand():
    controller = TenantFairnessController(_params(fairness_halflife_ms=10000.0))
    _seed(controller, now=100.0)
    controller.note_resource("b", "compute_s", 1.0, 110.0)
    controller.refresh(110.0)
    # a decayed 3.0 -> 1.5; b decayed 1.0 -> 0.5 then +1.0 = 1.5.
    assert controller.share_ratio["a"] == pytest.approx(1.0)
    assert controller.share_ratio["b"] == pytest.approx(1.0)


def test_vdq_orders_under_served_ahead_of_over_served():
    vdq = VdqScheduler(_params(), session_of, tenant_of, classify)
    _seed(vdq.fairness, now=100.0)
    vdq.set_clock(100.0)
    over = Req("a1", "a#0#0")
    under = Req("b1", "b#0#0")
    vdq.arrival.update({"a1": 99.9, "b1": 99.95})
    queue = [over, under]
    vdq.order(queue)
    assert queue[0] is under


def test_vdq_admission_boosts_under_served_and_bounds_over_served():
    vdq = VdqScheduler(_params(), session_of, tenant_of, classify)
    _seed(vdq.fairness, now=100.0)
    vdq.set_clock(100.0)
    over = Req("a1", "a#0#0")
    under = Req("b1", "b#0#0")
    vdq.arrival.update({"a1": 99.99, "b1": 99.99})
    assert vdq.admit(over, [], [over, under]) is False
    assert vdq.fairness_deferred == 1
    vdq.fairness_deferrals["a"] = vdq.params.max_deferrals
    assert vdq.admit(over, [], [over, under]) is True
    assert vdq.fairness_forced == 1
    assert vdq.admit(under, [], [over, under]) is True
    assert vdq.fairness_admitted == 1


def test_vdq_tracks_ledger_demand_and_batch_resources():
    vdq = VdqScheduler(_params(), session_of, tenant_of, classify)
    vdq.set_clock(50.0)
    req = Req("a1", "a#0#0", tokens=20)
    vdq.on_queued(req)
    vdq.on_queued(req)
    row = vdq.fairness.rows["a"]
    assert row["queries"] == 1.0
    assert row["tokens_read"] == 20.0
    vdq.on_batch(Batch([req]), 2.0)
    assert row["compute_s"] == pytest.approx(2.0)
    assert row["kv_hold_s"] > 0.0


def test_fair_guard_standalone_uses_ledger_fairness():
    guard = FairGuard(_params(fair_guard=True), session_of, tenant_of)
    _seed(guard.fairness, now=100.0)
    guard.set_clock(100.0)
    over = Req("a1", "a#0#0")
    under = Req("b1", "b#0#0")
    guard.arrival.update({"a1": 99.9, "b1": 99.95})
    queue = [over, under]
    guard.order(queue)
    assert queue[0] is under
    assert guard.admit(over, [], [over, under]) is False
    assert guard.fairness_yielded == 1
    assert guard.admit(under, [], [over, under]) is True
    assert guard.fairness_admitted == 1


def test_fairness_params_validate_thresholds():
    with pytest.raises(ValueError, match="fairness ratios"):
        Params(fair_scheduling=True, fairness_over_ratio=0.5)
    with pytest.raises(ValueError, match="fairness interval"):
        Params(fair_scheduling=True, fairness_interval_ms=0.0)