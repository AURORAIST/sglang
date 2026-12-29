import contextlib
import json
from types import SimpleNamespace as N

import torch

from sglang.srt.memory import control
from sglang.srt.memory.runtime.state import StatePool
from sglang.srt.memory.runtime.worker_sessions import WorkerSessions


def build(monkeypatch, *, sync=None):
    for key, value in {
        "MEMT_AUTO_EVICT": "1",
        "MEMT_POLICY": "lru",
        "MEMT_SLOT_POLICY": "lazy",
        "MEMT_MAX_HOST_STATE_BYTES": "128",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    pool = StatePool(
        {0: (2,)},
        max_sessions_per_rank=4,
        max_inflight_commits_per_rank=1,
        device="cpu",
        max_gpu_published_slots=2,
    )
    sessions = WorkerSessions(pool)
    runtime = N(worker_sessions=sessions, kv_sessions=set())
    calls = []

    def synchronize():
        calls.append("sync")
        if sync is not None:
            sync()

    scheduler = N(
        tp_worker=N(model_runner=N(model=N(memt_runtime=runtime))),
        forward_stream=N(synchronize=synchronize),
        ps=N(attn_tp_rank=0, attn_tp_size=1, pp_size=1, attn_cp_size=1, dp_rank=0),
        vdq=None,
    )
    return scheduler, sessions, calls


def call(scheduler, action, session, **kw):
    return control.execute_control(scheduler, dict(action=action, session=session, **kw))


def test_cpu_session_create_skips_forward_sync(monkeypatch):
    scheduler, sessions, syncs = build(monkeypatch)
    call(scheduler, "create", "fresh", instance="i1")
    assert syncs == []
    assert sessions.contains("fresh")


def test_cpu_query_controls_skip_forward_sync(monkeypatch):
    scheduler, sessions, syncs = build(monkeypatch)
    call(scheduler, "create", "a", instance="i1")
    sessions.pool.ensure("a")
    syncs.clear()
    request_id = "memt|a|query|q1"

    call(scheduler, "status", "a")
    call(
        scheduler,
        "prepare",
        "a",
        instance="i1",
        request_id=request_id,
        admission_id="adm1",
    )
    assert syncs == []
    assert request_id in sessions.requests


def test_commit_prepare_still_fences_forward(monkeypatch):
    scheduler, sessions, syncs = build(monkeypatch)
    call(scheduler, "create", "b", instance="i1")
    sessions.pool.ensure("b")
    call(scheduler, "begin", "b", instance="i1", transaction="tx")
    syncs.clear()

    call(
        scheduler,
        "prepare",
        "b",
        instance="i1",
        request_id="memt|b|commit:2|c1",
        transaction="tx",
        receipt="c1",
    )
    assert len(syncs) == 2


def test_control_pump_only_runs_decoupled_controls(monkeypatch):
    from sglang.srt.managers.scheduler import Scheduler

    scheduler, sessions, _ = build(monkeypatch)
    call(scheduler, "create", "a", instance="i1")
    sessions.pool.ensure("a")
    create = N(
        rid=control.control_prefix()
        + json.dumps({"action": "create", "session": "fresh", "rank": 0})
    )
    status = N(
        rid=control.control_prefix()
        + json.dumps({"action": "status", "session": "a", "rank": 0})
    )
    prepare = N(
        rid=control.control_prefix()
        + json.dumps(
            {
                "action": "prepare",
                "session": "a",
                "rank": 0,
                "request_id": "memt|a|query|pump",
            }
        )
    )
    commit = N(
        rid=control.control_prefix()
        + json.dumps(
            {
                "action": "prepare",
                "session": "a",
                "rank": 0,
                "request_id": "memt|a|commit:2|pump",
            }
        )
    )
    native = N(rid="native-request")
    received = []
    scheduler.request_receiver = N(
        recv_requests=lambda: [create, status, prepare, commit, native]
    )
    scheduler._memt_deferred_inputs = []
    scheduler.vdq = N(
        planner=N(counters={})
    )
    scheduler.process_input_requests = received.extend

    Scheduler._memt_pump_controls(scheduler)
    assert received == [create, status, prepare]
    assert scheduler._memt_deferred_inputs == [commit, native]
    assert scheduler.vdq.planner.counters == {
        "control_during_forward_create": 1,
        "control_during_forward_status": 1,
        "control_during_forward_prepare": 1,
    }


def test_forward_pump_eligibility():
    from sglang.srt.managers.scheduler import Scheduler

    batch = N(forward_mode=N(is_extend=lambda: True))
    base = dict(
        memory=object(),
        enable_overlap=False,
        is_generation=True,
        device="cuda",
        spec_algorithm=N(is_none=lambda: True),
        ps=N(tp_size=1, pp_size=1, attn_cp_size=1),
        server_args=N(enable_dp_attention=False),
        enable_pdmux=False,
        scripted_scheduler_hook=None,
        request_receiver=N(
            recv_from_tokenizer=object(), recv_skipper=None, input_blocker=None
        ),
    )
    assert Scheduler._memt_forward_pump_enabled(N(**base), batch)
    assert not Scheduler._memt_forward_pump_enabled(
        N(**{**base, "ps": N(tp_size=2, pp_size=1, attn_cp_size=1)}), batch
    )
    assert not Scheduler._memt_forward_pump_enabled(
        N(**{**base, "enable_overlap": True}), batch
    )
    assert not Scheduler._memt_forward_pump_enabled(
        N(**{**base, "server_args": N(enable_dp_attention=True)}), batch
    )
    assert Scheduler._memt_forward_pump_enabled(
        N(**base), N(forward_mode=N(is_extend=lambda: False))
    )