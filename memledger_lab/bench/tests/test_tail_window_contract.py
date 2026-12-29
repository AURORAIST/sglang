"""CPU protocol checks. Invalid observations here are never workload measurements."""
import asyncio
from dataclasses import replace
from types import SimpleNamespace as Obj

import pytest

from sglang.srt.memory.params import Params
from sglang.srt.memory.runtime.service import Session, SessionService, SessionError
from sglang.srt.memory.scheduler import service_plan
from test_service223 import policy, req, run
from unified_tail_model import UnifiedTailModel as model
from batch_window_model import BatchWindowModel as legacy


def tail_policy():
    p = policy()
    p.params = replace(p.params, objective="tail", slo_profile="off", gap_ms=None, ttft_ms=None)
    p.guard.params = p.params
    return p


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_config_and_observation(monkeypatch, value):
    p = tail_policy()
    monkeypatch.setenv("MEMT_VDQ_DECODE_MS", str(value))
    with pytest.raises(ValueError):
        Params.from_env()
    initial = p.actions.snapshot()
    batch = Obj(reqs=[req("queue")])
    p.actions.observe("d", value)
    p.planner.observe_extend(batch, value)
    p.on_batch(batch, value)
    assert p.actions.snapshot() == initial and not p.planner.batches


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_invalid_price_cannot_win_or_block_other_heads(value):
    p = tail_policy()
    a, b = req("first"), req("next")
    p.quotes[a.rid] = {"seconds": value, "blocked": False}
    assert run(p, [a, b], dispatch=False) == [b.rid]
    assert p.planner.counters["invalid_head_cost"] == 1
    p.planner.decode = lambda width: value
    assert run(p, [b], [a], dispatch=False) == []
    assert p.planner.last_score["order"] == "invalid_cost"
    assert not p.planner.pending


def test_only_ready_can_admit():
    s = model.SessionRecord("session", "generation", "tenant")
    q = model.RequestRecord("request", s.session_id, s.version)
    q.transition(model.RequestPhase.ELIGIBLE)
    pool = model.PoolLedger()
    for phase in model.SessionPhase:
        assert model.can_admit(replace(s, phase=phase), q, pool, dependency_ready=True) == (
            phase is model.SessionPhase.READY)


def test_no_confirmation_bypass_or_double_use():
    r = model.RequestPhase
    q = model.RequestRecord("request", "session", 0)
    for phase in (r.ELIGIBLE, r.ADMITTED, r.RUNNING, r.TERMINAL_PENDING):
        q.transition(phase)
    with pytest.raises(model.ModelViolation):
        q.transition(r.CONFIRMED)
    with pytest.raises(AttributeError):
        q.phase = r.CONFIRMED
    for ack in (None, True, 0, ""):
        with pytest.raises(model.ModelViolation):
            q.confirm(1, 2, inflight=ack)
    for fence, status in ((None, 2), (1, None), (2, 1), (-1, 0), (1, float("nan"))):
        with pytest.raises(model.ModelViolation):
            q.confirm(fence, status, inflight=False)
    assert q.phase is r.TERMINAL_PENDING and q.fence_ns is q.status_ns is None
    q.confirm(1, 2, inflight=False)
    with pytest.raises(model.ModelViolation):
        q.confirm(1, 2, inflight=False)
    q.transition(r.RELEASED)
    with pytest.raises(model.ModelViolation):
        q.transition(r.RELEASED)


@pytest.mark.parametrize("field", ["head_wait_ms", "active_ages_ms", "selected_batch_ms",
                                   "candidate_batch_ms", "decode_ms", "deferred_ms"])
def test_both_window_entry_points_reject_invalid_costs(field):
    cfg = Params.from_env()
    p, d = cfg.prefill_short_ms, cfg.decode_ms
    args = dict(head_wait_ms=0., active_ages_ms=[0.], selected_batch_ms=p,
                candidate_batch_ms=p + p, decode_ms=d, deferred_ms=p)
    for val in (float("nan"), float("inf"), -1., None):
        args[field] = [val] if field == "active_ages_ms" else val
        with pytest.raises(model.ModelViolation):
            legacy.compare_shared_window(**args)


def test_deferred_work_is_separate_from_batch_marginal():
    cfg = Params.from_env()
    p, d = cfg.prefill_short_ms, cfg.decode_ms
    assert p > 0 and d > 0
    # Protocol identity for a zero marginal price. A standalone forward still
    # has to execute. This is an arithmetic invariant, not a latency estimate.
    with pytest.raises(model.ModelViolation):
        model.compare_window(0., [0.], p, p, d)
    a, b = model.compare_window(0., [0.], p, p, d, deferred_ms=p)
    assert a.marginal_ms == b.marginal_ms == 0
    assert b.head_completion_ms == p + d + p
    assert a.active_wait_ms == b.active_wait_ms == (p + d,)
    assert legacy.choose_shared_window((b, a)) == "continue_extend"
    with pytest.raises(model.ModelViolation):
        model.choose_window((a, replace(b, peak_ms=float("nan"))))
    with pytest.raises(model.ModelViolation):
        model.compare_window(0., [0.], 0., 1e250, d)
    assert model.planner.tail_window is service_plan.tail_window


def finish_case(fence, statuses):
    class Channel:
        async def call(self, rank, action, **payload):
            assert payload["instance"] == state.instance
            if action == "fence":
                assert payload["request_id"] == state.active_internal
                return fence
            assert action == "status"
            return next(answers)
    answers = iter(statuses)
    svc = SessionService.__new__(SessionService)
    svc.clock = lambda: 0
    svc.channel = Channel
    svc._restore_gates = {}
    state = Session(0, token="lease", expires=1, busy=True, retain_kv=True, gpu_ready=True,
                    active_query="query", active_internal="physical", pending_input=[1])
    svc.sessions = {"session": state}
    request = Obj(operation="query", rid=state.active_query, session="session")
    internal = Obj(rid=state.active_internal)
    with pytest.raises(SessionError):
        svc._owned(request.session, state.token)
    task = svc.finish(request, internal, state, success=True, result={"output_ids": [2]})
    return svc, state, task


@pytest.mark.parametrize("fence,status", [
    (None, {"kv": {"inflight": False}}), ({"status": "idle"}, None),
    ({}, {"kv": {"inflight": False}}), ({"status": None}, {"kv": {"inflight": False}}),
    ({"status": "idle"}, {}), ({"status": "idle"}, {"kv": {}}),
    ({"status": "idle"}, {"kv": {"inflight": None}}),
    ({"status": "idle"}, {"kv": {"inflight": 0}}),
])
def test_malformed_control_quarantines_session(fence, status):
    svc, state, task = finish_case(fence, [status])
    with pytest.raises(SessionError):
        asyncio.run(task)
    assert state.uncertain and state.gpu_ready is None and not state.context_ids
    with pytest.raises(SessionError):
        svc._owned("session", state.token)


def test_confirm_after_inflight_clears():
    svc, state, task = finish_case({"status": "idle"},
        [{"kv": {"inflight": True}}, {"kv": {"inflight": False}}])
    asyncio.run(task)
    assert state.context_ids == [1, 2] and not state.uncertain
    assert svc._owned("session", state.token) is state


@pytest.mark.parametrize("action", ["recover", "release", "close"])
def test_failed_confirmation_survives_recovery_and_retry(action):
    svc, state, task = finish_case({"status": "idle"}, [{"kv": {}}])
    with pytest.raises(SessionError):
        asyncio.run(task)
    assert state.retirement_pending and state.uncertain
    calls = []
    statuses = iter([{"kv": {}}, {"kv": {"inflight": False}}, {"kv": {"inflight": False}}])
    resets = iter([None, {"status": "idle"}])

    class Retry:
        async def call(self, rank, name, **payload):
            calls.append(name)
            assert payload["instance"] == state.instance
            if name == "status":
                return next(statuses)
            if name == "kv_reset":
                return next(resets)
            assert name in {"fence", "close"}
            return {"status": "idle" if name == "fence" else "closed"}

    svc.channel = Retry
    svc.tenancy = Obj(enforced=False)
    payload = {"action": action, "session": "session", "lease": state.token}
    for expected in (["fence", "status"], ["fence", "status", "kv_reset"]):
        calls.clear()
        with pytest.raises(SessionError):
            asyncio.run(svc.control(payload))
        assert calls == expected
        assert state.retirement_pending and state.uncertain and state.token == "lease"
        assert not state.busy and svc.sessions["session"] is state
    calls.clear()
    asyncio.run(svc.control(payload))
    assert calls == ["fence", "status", "kv_reset"] + (["close"] if action == "close" else [])
    assert not state.uncertain and not state.retirement_pending
    if action == "recover":
        assert svc._owned("session", state.token) is state
        calls.clear()
        asyncio.run(svc.control(payload))
        assert calls == ["fence"]
    elif action == "release":
        assert state.token is None
    else:
        assert "session" not in svc.sessions


def test_interrupted_poll_does_not_clear_pending_retirement(monkeypatch):
    svc, state, task = finish_case({"status": "idle"}, [{"kv": {"inflight": True}}])
    async def interrupt(_):
        raise asyncio.CancelledError
    monkeypatch.setattr(asyncio, "sleep", interrupt)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(task)
    assert state.uncertain and state.retirement_pending and not state.busy
    with pytest.raises(SessionError):
        svc._owned("session", state.token)
