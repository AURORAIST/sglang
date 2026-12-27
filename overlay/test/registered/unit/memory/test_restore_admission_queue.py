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
    monkeypatch.delenv("MEMT_RESTORE_CONCURRENCY", raising=False)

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