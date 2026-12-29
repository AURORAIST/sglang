"""Bounded, FIFO-ordered restore admission retries."""

import asyncio

import pytest

from sglang.srt.memory.protocol import CapacityError
from sglang.srt.memory.runtime.service import (
    RestoreAdmissionQueue,
    Session,
    SessionService,
)

IDENTITY = {
    "max_prefill_tokens": 8,
    "chunk_tokens": 1,
    "memt_runtime": {
        "max_sessions_per_rank": 2,
        "max_inflight_commits_per_rank": 1,
        "min_kv_tokens": 1,
    },
}


def test_queue_bounds_concurrency_and_preserves_fifo():
    async def scenario():
        queue = RestoreAdmissionQueue(1)
        first = queue.ticket()
        await queue.acquire(first)
        active = 0
        peak = 0
        order = []

        async def waiter(ticket, name):
            nonlocal active, peak
            await queue.acquire(ticket)
            try:
                active += 1
                peak = max(peak, active)
                order.append(name)
                await asyncio.sleep(0)
            finally:
                active -= 1
                queue.release()

        second = queue.ticket()
        third = queue.ticket()
        tasks = [
            asyncio.create_task(waiter(second, "second")),
            asyncio.create_task(waiter(third, "third")),
        ]
        await asyncio.sleep(0)
        assert order == []
        queue.release()
        await asyncio.gather(*tasks)
        assert order == ["second", "third"]
        assert peak == 1

    asyncio.run(scenario())


def test_queue_defer_paces_next_probe():
    async def scenario():
        queue = RestoreAdmissionQueue(1)
        await queue.acquire(queue.ticket())
        ticket = queue.ticket()

        async def waiter():
            await queue.acquire(ticket)
            queue.release()

        task = asyncio.create_task(waiter())
        await asyncio.sleep(0)
        queue.defer(0.05)
        queue.release()
        await asyncio.sleep(0.01)
        assert not task.done()
        await asyncio.wait_for(task, timeout=1)

    asyncio.run(scenario())


def test_queue_cancelled_grant_returns_permit():
    async def scenario():
        queue = RestoreAdmissionQueue(1)
        await queue.acquire(queue.ticket())
        ticket = queue.ticket()
        task = asyncio.create_task(queue.acquire(ticket))
        await asyncio.sleep(0)
        queue.release()
        # The permit was granted to the waiter; cancellation before it resumes
        # must hand the permit back instead of leaking it.
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.wait_for(queue.acquire(queue.ticket()), timeout=0.1)

    asyncio.run(scenario())


def test_capacity_refusal_is_retried_with_fresh_admission_id(monkeypatch):
    monkeypatch.setenv("MEMT_AUTO_EVICT", "1")
    monkeypatch.setenv("MEMT_MAX_HOST_STATE_BYTES", "64")
    monkeypatch.setenv("MEMT_RESTORE_CONCURRENCY", "1")
    monkeypatch.setenv("MEMT_RESTORE_RETRY_MS", "1")
    monkeypatch.setenv("MEMT_RESTORE_RETRY_MAX_MS", "1")
    monkeypatch.setenv("MEMT_RESTORE_ADMISSION_TIMEOUT_MS", "1000")

    async def scenario():
        admission_ids = []

        class Channel:
            async def call(self, rank, action, session, **payload):
                admission_ids.append(payload.get("admission_id"))
                if len(admission_ids) < 3:
                    raise CapacityError("No idle MemT GPU session can be evicted")
                return {"residency": "gpu_resident"}

        service = SessionService(Channel, IDENTITY, dp_size=1, clock=lambda: 0)
        state = service.sessions["s1"] = Session(0, token="lease", expires=30)

        result = await service._allocate_request(
            state, "prepare", "s1", can_restore=True, request_id="rid"
        )
        assert result == {"residency": "gpu_resident"}
        assert len(admission_ids) == 3
        assert len(set(admission_ids)) == 3

    asyncio.run(scenario())


def test_queue_disabled_keeps_immediate_capacity_error(monkeypatch):
    monkeypatch.setenv("MEMT_AUTO_EVICT", "1")
    monkeypatch.setenv("MEMT_MAX_HOST_STATE_BYTES", "64")
    monkeypatch.setenv("MEMT_RESTORE_CONCURRENCY", "0")
    monkeypatch.delenv("MEMT_ADMISSION_QUEUE_LIMIT", raising=False)

    async def scenario():
        calls = []

        class Channel:
            async def call(self, rank, action, session, **payload):
                calls.append(action)
                raise CapacityError("No idle MemT GPU session can be evicted")

        service = SessionService(Channel, IDENTITY, dp_size=1, clock=lambda: 0)
        state = service.sessions["s1"] = Session(0, token="lease", expires=30)

        with pytest.raises(CapacityError, match="No idle"):
            await service._allocate_request(
                state, "prepare", "s1", can_restore=True, request_id="rid"
            )
        assert calls == ["prepare"]

    asyncio.run(scenario())


def test_queue_fair_mode_interleaves_tenants():
    async def scenario():
        queue = RestoreAdmissionQueue(1, fair=True)
        await queue.acquire(100, tenant="holder", weight=1.0)
        order = []

        async def waiter(ticket, tenant):
            await queue.acquire(ticket, tenant=tenant, weight=1.0)
            order.append(tenant)
            queue.release()

        tasks = [
            asyncio.create_task(waiter(1, "A")),
            asyncio.create_task(waiter(2, "A")),
            asyncio.create_task(waiter(3, "B")),
        ]
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert order == []
        queue.release()
        await asyncio.gather(*tasks)
        assert order == ["A", "B", "A"]

    asyncio.run(scenario())


def test_service_fair_gate_uses_tenant(monkeypatch):
    monkeypatch.setenv("MEMT_AUTO_EVICT", "1")
    monkeypatch.setenv("MEMT_MAX_HOST_STATE_BYTES", "64")
    monkeypatch.setenv("MEMT_RESTORE_CONCURRENCY", "1")
    monkeypatch.setenv("MEMT_RESTORE_TENANT_FAIR", "1")
    monkeypatch.setenv("MEMT_RESTORE_RETRY_MS", "1")

    async def scenario():
        calls = []

        class Channel:
            async def call(self, rank, action, session, **payload):
                calls.append(action)
                if len(calls) == 1:
                    raise CapacityError("No idle MemT GPU session can be evicted")
                return {"residency": "gpu_resident"}

        service = SessionService(Channel, IDENTITY, dp_size=1, clock=lambda: 0)
        gate = service._restore_gate(0, "restore")
        await gate.acquire(gate.ticket())
        state = service.sessions["s1"] = Session(
            0, token="lease", expires=30, tenant_id="tenant-a"
        )
        task = asyncio.create_task(
            service._allocate_request(
                state, "prepare", "s1", can_restore=True, request_id="rid"
            )
        )
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert gate.fair is True
        assert gate._tenant_caps["tenant-a"] == 1
        gate.release()
        await asyncio.wait_for(task, timeout=1)

    asyncio.run(scenario())


def test_finish_grace_defers_restore_gate(monkeypatch):
    monkeypatch.setenv("MEMT_RESTORE_CONCURRENCY", "1")
    monkeypatch.setenv("MEMT_RESTORE_FINISH_GRACE_MS", "40")

    service = SessionService(None, IDENTITY, dp_size=1, clock=lambda: 0)
    gate = service._restore_gate(0, "restore")
    before = gate._probe_at
    service._defer_restore_grace()
    assert gate._probe_at > before


def test_commit_capacity_wait_does_not_block_restore_queue(monkeypatch):
    monkeypatch.setenv("MEMT_AUTO_EVICT", "1")
    monkeypatch.setenv("MEMT_MAX_HOST_STATE_BYTES", "64")
    monkeypatch.setenv("MEMT_RESTORE_CONCURRENCY", "1")
    monkeypatch.setenv("MEMT_RESTORE_RETRY_MS", "1")
    monkeypatch.setenv("MEMT_RESTORE_RETRY_MAX_MS", "1")
    monkeypatch.setenv("MEMT_RESTORE_ADMISSION_TIMEOUT_MS", "1000")

    async def scenario():
        started = asyncio.Event()
        allow_commit = asyncio.Event()
        attempts = {"begin": 0, "prepare": 0}

        class Channel:
            async def call(self, rank, action, session, **payload):
                attempts[action] += 1
                if action == "begin":
                    if not allow_commit.is_set():
                        started.set()
                        raise CapacityError("Transaction capacity exhausted")
                    return {"residency": "gpu_resident"}
                if attempts[action] == 1:
                    raise CapacityError("No idle MemT GPU session can be evicted")
                return {"residency": "gpu_resident"}

        service = SessionService(Channel, IDENTITY, dp_size=1, clock=lambda: 0)
        begin_state = service.sessions["b"] = Session(0, token="lease", expires=30)
        prepare_state = service.sessions["a"] = Session(0, token="lease", expires=30)

        begin = asyncio.create_task(
            service._allocate_request(
                begin_state, "begin", "b", can_restore=True, transaction="t"
            )
        )
        await asyncio.wait_for(started.wait(), timeout=1)
        await asyncio.sleep(0)
        result = await asyncio.wait_for(
            service._allocate_request(
                prepare_state, "prepare", "a", can_restore=True, request_id="rid"
            ),
            timeout=0.5,
        )
        assert result == {"residency": "gpu_resident"}
        assert not begin.done()
        allow_commit.set()
        assert await asyncio.wait_for(begin, timeout=1) == {
            "residency": "gpu_resident"
        }

    asyncio.run(scenario())


def test_permanent_capacity_error_is_not_retried(monkeypatch):
    monkeypatch.setenv("MEMT_AUTO_EVICT", "1")
    monkeypatch.setenv("MEMT_MAX_HOST_STATE_BYTES", "64")
    monkeypatch.setenv("MEMT_RESTORE_CONCURRENCY", "1")
    monkeypatch.setenv("MEMT_RESTORE_RETRY_MS", "1")

    async def scenario():
        calls = []

        class Channel:
            async def call(self, rank, action, session, **payload):
                calls.append(action)
                raise CapacityError("Automatic MemT eviction is disabled")

        service = SessionService(Channel, IDENTITY, dp_size=1, clock=lambda: 0)
        state = service.sessions["s1"] = Session(0, token="lease", expires=30)

        with pytest.raises(CapacityError, match="eviction is disabled"):
            await service._allocate_request(
                state, "prepare", "s1", can_restore=True, request_id="rid"
            )
        assert calls == ["prepare"]

    asyncio.run(scenario())


def test_default_capacity_wait_is_first_class_queue_state(monkeypatch):
    monkeypatch.setenv("MEMT_AUTO_EVICT", "1")
    monkeypatch.setenv("MEMT_MAX_HOST_STATE_BYTES", "64")
    monkeypatch.delenv("MEMT_RESTORE_CONCURRENCY", raising=False)
    monkeypatch.setenv("MEMT_RESTORE_RETRY_MS", "1")
    monkeypatch.setenv("MEMT_RESTORE_RETRY_MAX_MS", "1")
    monkeypatch.setenv("MEMT_RESTORE_ADMISSION_TIMEOUT_MS", "1000")

    async def scenario():
        started = asyncio.Event()
        release = asyncio.Event()
        seen_admission = []
        calls = []

        class Channel:
            async def call(self, rank, action, session, **payload):
                calls.append(action)
                seen_admission.append(payload.get("admission"))
                if len(calls) == 1:
                    started.set()
                    raise CapacityError("No idle MemT GPU session can be evicted")
                await release.wait()
                return {"residency": "gpu_resident"}

        service = SessionService(Channel, IDENTITY, dp_size=1, clock=lambda: 0)
        gate = service._restore_gate(0, "restore")
        await gate.acquire(gate.ticket())
        state = service.sessions["s1"] = Session(
            0, token="lease", expires=30, tenant_id="tenant-a"
        )
        timing = {}
        task = asyncio.create_task(
            service._allocate_request(
                state, "prepare", "s1", can_restore=True,
                request_id="rid", timing=timing,
            )
        )
        await asyncio.wait_for(started.wait(), timeout=1)
        await asyncio.sleep(0)
        queue = service.observations.snapshot()["admission_queue"]
        assert queue["enabled"] is True
        assert queue["config"]["limit"] == 1
        assert queue["depth"] == 1
        waiter = queue["waiting"][0]
        assert waiter["tenant"] == "tenant-a"
        assert waiter["session"] == "s1"
        assert waiter["action"] == "prepare"
        assert waiter["kind"] == "restore"
        assert waiter["resource"] == "gpu_slot"
        assert waiter["reason"] == "no_idle_victim"
        assert waiter["request_id"] == "rid"
        assert queue["by_tenant"] == {"tenant-a": 1}
        assert queue["by_reason"] == {"no_idle_victim": 1}
        release.set()
        gate.release()
        assert await asyncio.wait_for(task, timeout=1) == {"residency": "gpu_resident"}
        snap = service.observations.snapshot()["admission_queue"]
        assert snap["depth"] == 0 and snap["waiting"] == []
        assert snap["enqueued"] == 1 and snap["admitted"] == 1
        assert snap["peak_depth"] == 1
        assert snap["wait"]["count"] == 1
        assert snap["tenant_queue_wait"]["tenant-a"]["count"] == 1
        assert timing["capacity_wait_ms"] > 0
        assert timing["capacity_attempt_ms"] >= 0
        assert seen_admission[-1]["wait_kind"] == "restore"
        assert seen_admission[-1]["attempts"] == 1
        assert seen_admission[-1]["reason"] == "no_idle_victim"

    asyncio.run(scenario())


def test_bounded_queue_overflow_refuses_instead_of_growing(monkeypatch):
    monkeypatch.setenv("MEMT_AUTO_EVICT", "1")
    monkeypatch.setenv("MEMT_MAX_HOST_STATE_BYTES", "64")
    monkeypatch.setenv("MEMT_RESTORE_CONCURRENCY", "1")
    monkeypatch.setenv("MEMT_ADMISSION_QUEUE_LIMIT", "1")
    monkeypatch.setenv("MEMT_RESTORE_RETRY_MS", "1")
    monkeypatch.setenv("MEMT_RESTORE_RETRY_MAX_MS", "1")
    monkeypatch.setenv("MEMT_RESTORE_ADMISSION_TIMEOUT_MS", "1000")

    async def scenario():
        started = asyncio.Event()
        allow = asyncio.Event()

        class Channel:
            async def call(self, rank, action, session, **payload):
                if session == "s1" and not started.is_set():
                    started.set()
                if session == "s1" and not allow.is_set():
                    raise CapacityError("No idle MemT GPU session can be evicted")
                if session == "s2":
                    raise CapacityError("No idle MemT GPU session can be evicted")
                return {"residency": "gpu_resident"}

        service = SessionService(Channel, IDENTITY, dp_size=1, clock=lambda: 0)
        first = service.sessions["s1"] = Session(0, token="lease", expires=30)
        second = service.sessions["s2"] = Session(0, token="lease", expires=30)
        gate = service._restore_gate(0, "restore")
        await gate.acquire(gate.ticket())
        task = asyncio.create_task(
            service._allocate_request(
                first, "prepare", "s1", can_restore=True, request_id="rid1"
            )
        )
        await asyncio.wait_for(started.wait(), timeout=1)
        await asyncio.sleep(0)
        with pytest.raises(CapacityError, match="No idle"):
            await service._allocate_request(
                second, "prepare", "s2", can_restore=True, request_id="rid2"
            )
        snap = service.observations.snapshot()["admission_queue"]
        assert snap["depth"] == 1 and snap["overflow"] == 1
        allow.set()
        gate.release()
        await asyncio.wait_for(task, timeout=1)

    asyncio.run(scenario())


def test_cancelled_waiter_leaves_no_stale_queue_entry(monkeypatch):
    monkeypatch.setenv("MEMT_AUTO_EVICT", "1")
    monkeypatch.setenv("MEMT_MAX_HOST_STATE_BYTES", "64")
    monkeypatch.setenv("MEMT_RESTORE_CONCURRENCY", "1")
    monkeypatch.setenv("MEMT_RESTORE_RETRY_MS", "1")
    monkeypatch.setenv("MEMT_RESTORE_RETRY_MAX_MS", "1")
    monkeypatch.setenv("MEMT_RESTORE_ADMISSION_TIMEOUT_MS", "1000")

    async def scenario():
        started = asyncio.Event()

        class Channel:
            async def call(self, rank, action, session, **payload):
                started.set()
                raise CapacityError("No idle MemT GPU session can be evicted")

        service = SessionService(Channel, IDENTITY, dp_size=1, clock=lambda: 0)
        gate = service._restore_gate(0, "restore")
        await gate.acquire(gate.ticket())
        state = service.sessions["s1"] = Session(0, token="lease", expires=30)
        task = asyncio.create_task(
            service._allocate_request(
                state, "prepare", "s1", can_restore=True, request_id="rid"
            )
        )
        await asyncio.wait_for(started.wait(), timeout=1)
        await asyncio.sleep(0)
        assert service.observations.snapshot()["admission_queue"]["depth"] == 1
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        snap = service.observations.snapshot()["admission_queue"]
        assert snap["depth"] == 0 and snap["waiting"] == []
        assert snap["cancelled"] == 1
        gate.release()

    asyncio.run(scenario())