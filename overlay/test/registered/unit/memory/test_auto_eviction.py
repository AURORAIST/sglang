"""Pressure-triggered eviction through worker allocation and query admission."""

import asyncio
import os
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("MEMT_SLOT_POLICY", "lazy").strip().lower() != "lazy",
    reason="lazy GPU slot policy is disabled by MEMT_SLOT_POLICY",
)

from sglang.srt.memory import control
from sglang.srt.memory.protocol import (
    CapacityError,
    PublishedCapacityError,
    SessionError,
)
from sglang.srt.memory.runtime.service import SessionService

torch = pytest.importorskip("torch")
StatePool = pytest.importorskip("sglang.srt.memory.runtime.state").StatePool
WorkerSessions = pytest.importorskip(
    "sglang.srt.memory.runtime.worker_sessions"
).WorkerSessions


def _worker(monkeypatch, *, host_bytes=24, gpu_slots=2, enabled=True):
    monkeypatch.setenv("MEMT_MAX_HOST_STATE_BYTES", str(host_bytes))
    monkeypatch.setenv("MEMT_AUTO_EVICT", "1" if enabled else "0")
    pool = StatePool(
        {0: (3,)},
        max_sessions_per_rank=4,
        max_inflight_commits_per_rank=1,
        device="cpu",
        max_gpu_published_slots=gpu_slots,
    )
    sessions = WorkerSessions(pool)
    runtime = SimpleNamespace(worker_sessions=sessions, kv_sessions=set())
    scheduler = SimpleNamespace(
        tp_worker=SimpleNamespace(
            model_runner=SimpleNamespace(model=SimpleNamespace(memt_runtime=runtime))
        ),
        ps=SimpleNamespace(attn_tp_rank=0),
    )

    def worker_call(session, action, **payload):
        return control.execute_control(
            scheduler, {"action": action, "session": session, **payload}
        )

    return sessions, worker_call


def test_query_pressure_evicts_lru_and_cached_cold_session_restores(monkeypatch):
    sessions, worker_call = _worker(monkeypatch)
    pool = sessions.pool
    calls = []

    class Channel:
        async def call(self, rank, action, session, **payload):
            assert rank == 0
            calls.append((session, action))
            result = worker_call(session, action, **payload)
            if action == "prepare" and session == "c":
                # This control arrives as soon as the original call yields.
                # Had release and Prepare been separate, it could take C's slot.
                with pytest.raises(PublishedCapacityError):
                    worker_call("d", "prepare", request_id="memt|d|query|race")
                assert payload["request_id"] in sessions.requests
            return result

    async def scenario():
        service = SessionService(
            Channel,
            {
                "max_prefill_tokens": 8,
                "chunk_tokens": 1,
                "memt_runtime": {
                    "max_sessions_per_rank": 4,
                    "max_inflight_commits_per_rank": 1,
                    "min_kv_tokens": 1,
                },
            },
            dp_size=1,
            clock=lambda: 0,
        )
        for session in ("a", "b", "c", "d"):
            await service.control({"action": "create", "session": session})
            await service.control({"action": "acquire", "session": session})

        async def query(session):
            request, internal, state, _ = await service.prepare(
                {
                    "rid": f"memt|{session}|query|test",
                    "memt_lease": service.sessions[session].token,
                    "input_ids": [1],
                    "sampling_params": {"max_new_tokens": 1},
                }
            )
            sessions.note_request_access(internal.rid)
            await service.finish(request, internal, state, success=True)

        await query("a")
        await query("b")
        pool.storage[0][pool.published("b").slot].fill_(7)
        await query("a")
        assert not [call for call in calls if call[1] == "make_gpu_room"]
        await query("c")
        assert set(pool.sessions) == {"a", "c"}
        assert sessions.residency.state("b") == "dram_resident"
        assert service.sessions["b"].gpu_ready
        await query("b")
        assert set(pool.sessions) == {"b", "c"}
        assert sessions.residency.state("a") == "dram_resident"
        assert torch.equal(
            pool.storage[0][pool.published("b").slot], torch.full((3,), 7.0)
        )

        # Begin uses the same capacity path and still reserves a GPU Candidate.
        await service.control(
            {
                "session": "d",
                "action": "begin",
                "transaction": "turn",
                "lease": service.sessions["d"].token,
            }
        )
        assert set(pool.sessions) == {"b", "d"}
        assert sessions.residency.state("c") == "dram_resident"
        assert sessions.transactions["d"].handle.role == "candidate"
        assert not any(action in {"make_gpu_room", "ensure_gpu"} for _, action in calls)

    asyncio.run(scenario())


def test_pressure_skips_active_and_unpublished_sessions(monkeypatch):
    sessions, call = _worker(monkeypatch)
    for session in ("a", "b", "c"):
        call(session, "create")
    rid = "memt|a|query|first"
    call("a", "prepare", request_id=rid)
    call("b", "begin", transaction="pending")
    with pytest.raises(CapacityError, match="No idle"):
        call("c", "make_gpu_room", migration_id="pressure")
    assert set(sessions.pool.sessions) == {"a", "b"}
    assert sessions.residency.host.used_slots() == 0
    assert rid in sessions.requests
    assert sessions.transactions["b"].id == "pending"
    call("a", "fence", request_id=rid)
    result = call("c", "make_gpu_room", migration_id="after-fence")
    assert result == {"evicted": "a"}
    assert call("c", "make_gpu_room", migration_id="after-fence") == result
    assert set(sessions.pool.sessions) == {"b"}
    assert sessions.residency.host.used_slots() == 1


def test_full_host_keeps_the_resident_and_cold_copies(monkeypatch):
    sessions, call = _worker(monkeypatch, host_bytes=12, gpu_slots=1)
    for session in ("a", "b"):
        call(session, "create")
    call("a", "prepare", request_id="memt|a|query|first")
    call("a", "fence")
    call("a", "evict", migration_id="out")
    call("b", "prepare", request_id="memt|b|query|first")
    call("b", "fence")
    with pytest.raises(CapacityError, match="host state slot"):
        call("a", "restore", migration_id="back")
    assert set(sessions.pool.sessions) == {"b"}
    assert sessions.residency.state("a") == "dram_resident"
    assert sessions.residency.host.used_slots() == 1
    assert not sessions.residency.active


def test_automatic_eviction_is_opt_in(monkeypatch):
    sessions, call = _worker(monkeypatch, gpu_slots=1, enabled=False)
    call("a", "create")
    call("b", "create")
    call("a", "prepare", request_id="memt|a|query|first")
    call("a", "fence")
    with pytest.raises(PublishedCapacityError):
        call("b", "prepare", request_id="memt|b|query|first")
    with pytest.raises(SessionError, match="disabled"):
        call("b", "make_gpu_room", migration_id="disabled")
    assert set(sessions.pool.sessions) == {"a"}


def test_lru_orders_only_eligible_sessions_and_removes_closed_entries():
    from sglang.srt.memory.scheduler.lru import LRUPolicy

    policy = LRUPolicy()
    for session in ("a", "b", "c"):
        policy.on_create(session)
    policy.on_access("a")
    policy.on_access("c")
    assert policy.order_candidates(["c", "b", "a"]) == ["b", "a", "c"]
    assert policy.order_candidates(["c", "a"]) == ["a", "c"]
    policy.on_close("b")
    policy.on_create("d")
    policy.on_create("b")
    assert policy.order_candidates(["b", "d", "c", "a"]) == ["d", "b", "a", "c"]


@pytest.mark.parametrize("policy_name", ["drf", "space-fair"])
def test_fair_policies_evict_the_over_share_tenant_not_the_lru_session(
    monkeypatch, policy_name
):
    monkeypatch.setenv("MEMT_POLICY", policy_name)
    sessions, call = _worker(monkeypatch, gpu_slots=3)
    from sglang.srt.memory.ledger.stats import registry

    names = ("quiet-0", "heavy-0", "heavy-1")
    for session in names:
        call(session, "create")
        registry.bind(session, tenant_id=session.rsplit("-", 1)[0])
        rid = f"memt|{session}|query|first"
        call(session, "prepare", request_id=rid)
        sessions.note_request_access(rid)
        call(session, "fence", request_id=rid)
    call("heavy-2", "create")
    registry.bind("heavy-2", tenant_id="heavy")

    # Quiet is the global LRU victim, but heavy owns two of three slots. Both
    # fair policies must take one of heavy's slots; DRF ties recency inside it.
    assert call("heavy-2", "make_gpu_room", migration_id="fair") == {
        "evicted": "heavy-0"
    }
    assert set(sessions.pool.sessions) == {"quiet-0", "heavy-1"}
    resources = sessions.residency.tenant_resources(
        lambda session: session.rsplit("-", 1)[0]
    )
    assert resources["gpu"]["used_slots"] == {"quiet": 1, "heavy": 1}
    assert resources["dram"]["used_slots"] == {"heavy": 1}
    assert resources["kv_tokens"] is None


def test_restore_and_unexecuted_prepare_do_not_touch_lru(monkeypatch):
    sessions, call = _worker(monkeypatch)
    for session in ("a", "b", "c"):
        call(session, "create")
    for session in ("a", "b"):
        rid = f"memt|{session}|query|first"
        call(session, "prepare", request_id=rid)
        sessions.note_request_access(rid)
        call(session, "fence", request_id=rid)

    call("a", "evict", migration_id="out")
    call("a", "restore", migration_id="back")
    rid = "memt|a|query|cancelled"
    call("a", "prepare", request_id=rid)
    call("a", "fence", request_id=rid)
    call("c", "begin", transaction="turn", admission_id="begin-c")
    assert set(sessions.pool.sessions) == {"b", "c"}


def test_successful_forward_updates_recency_only_once(monkeypatch):
    from sglang.srt.memory.runtime.executor import MemoryRuntime

    sessions, call = _worker(monkeypatch)
    runtime = MemoryRuntime(sessions.pool)
    runtime.worker_sessions = sessions
    for session in ("a", "b"):
        call(session, "create")
    rid_a = "memt|a|query|first"
    rid_b = "memt|b|query|first"
    call("a", "prepare", request_id=rid_a)
    call("b", "prepare", request_id=rid_b)
    policy = sessions.residency.eviction.policy

    def finish(rid, success=True):
        runtime.plan = SimpleNamespace(
            samples=[SimpleNamespace(request=sessions.requests[rid].request)]
        )
        runtime._layers = set(sessions.pool.storage)
        runtime.finish(success=success)

    finish(rid_b, success=False)
    assert policy.order_candidates(["a", "b"]) == ["a", "b"]
    finish(rid_a)
    finish(rid_b)
    finish(rid_a)
    assert policy.order_candidates(["b", "a"]) == ["a", "b"]
    call("a", "fence", request_id=rid_a)
    call("b", "fence", request_id=rid_b)
    call("a", "memory_read", enabled=False)
    rid = "memt|a|query|masked"
    call("a", "prepare", request_id=rid)
    finish(rid)
    assert policy.order_candidates(["a", "b"]) == ["a", "b"]
