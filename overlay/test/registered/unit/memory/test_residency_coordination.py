"""Admission coalescing and a two-rank migration using the Gloo CPU group."""

import asyncio
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from threading import Barrier, local
from types import SimpleNamespace

import pytest

from sglang.srt.memory.scheduler.lru import LRUPolicy

from sglang.srt.memory.protocol import SessionError
from sglang.srt.memory.runtime.service import Session, SessionService

pytestmark = pytest.mark.skipif(
    os.environ.get("MEMT_SLOT_POLICY", "lazy").strip().lower() != "lazy",
    reason="lazy GPU slot policy is disabled by MEMT_SLOT_POLICY",
)


def test_concurrent_cold_query_coalesces_restore(monkeypatch):
    monkeypatch.setenv("MEMT_MAX_HOST_STATE_BYTES", "64")

    async def scenario():
        started = asyncio.Event()
        release = asyncio.Event()
        actions = []

        class Channel:
            async def call(self, rank, action, **payload):
                actions.append(action)
                if action == "ensure_gpu":
                    started.set()
                    await release.wait()
                return {"residency": "gpu_resident"}

        service = SessionService(
            Channel,
            {
                "max_prefill_tokens": 8,
                "chunk_tokens": 1,
                "memt_runtime": {
                    "max_sessions_per_rank": 2,
                    "max_inflight_commits_per_rank": 1,
                    "min_kv_tokens": 1,
                },
            },
            dp_size=1,
            clock=lambda: 0,
        )
        service.sessions["s1"] = Session(0, token="lease", expires=30, gpu_ready=False)

        def query(nonce):
            return service.prepare(
                {
                    "rid": f"memt|s1|query|{nonce}",
                    "memt_lease": "lease",
                    "input_ids": [1],
                    "sampling_params": {"max_new_tokens": 1},
                }
            )

        first = asyncio.create_task(query("first"))
        await started.wait()
        second = asyncio.create_task(query("second"))
        third = asyncio.create_task(query("third"))
        await asyncio.sleep(0)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        release.set()
        results = await asyncio.gather(second, third, return_exceptions=True)
        assert actions == ["ensure_gpu", "prepare"]
        assert sum(isinstance(result, SessionError) for result in results) == 1
        assert sum(isinstance(result, tuple) for result in results) == 1

    asyncio.run(scenario())


def test_gpu_ready_follows_current_placement_without_initial_probe(monkeypatch):
    monkeypatch.setenv("MEMT_MAX_HOST_STATE_BYTES", "64")

    async def scenario():
        actions = []

        class Channel:
            async def call(self, rank, action, **payload):
                actions.append(action)
                if action == "evict":
                    return {"residency": "dram_resident"}
                if action == "restore":
                    if payload["migration_id"] == "old":
                        return {
                            "residency": "gpu_resident",
                            "current_residency": "dram_resident",
                        }
                    return {"residency": "gpu_resident"}
                return {}

        service = SessionService(
            Channel,
            {
                "max_prefill_tokens": 8,
                "chunk_tokens": 1,
                "memt_runtime": {
                    "max_sessions_per_rank": 2,
                    "max_inflight_commits_per_rank": 1,
                    "min_kv_tokens": 1,
                },
            },
            dp_size=1,
            clock=lambda: 0,
        )
        state = service.sessions["s1"] = Session(0, token="lease", expires=30)

        async def query():
            request, internal, entry, _ = await service.prepare(
                {
                    "rid": "memt|s1|query|test",
                    "memt_lease": "lease",
                    "input_ids": [1],
                    "sampling_params": {"max_new_tokens": 1},
                }
            )
            await service.finish(request, internal, entry, success=True)

        assert state.gpu_ready is None
        await query()
        assert actions == ["prepare", "fence"]
        assert state.gpu_ready is True

        async def migrate(action, migration_id):
            await service.control(
                {
                    "session": "s1",
                    "lease": "lease",
                    "action": action,
                    "migration_id": migration_id,
                }
            )

        await migrate("evict", "out")
        assert state.gpu_ready is False
        await migrate("restore", "back")
        assert state.gpu_ready is True
        await query()
        assert actions == ["prepare", "fence", "evict", "restore", "prepare", "fence"]
        await migrate("restore", "old")
        assert state.gpu_ready is False

    asyncio.run(scenario())


def _run_gloo(rank, rendezvous, scenario):
    import torch

    torch.distributed.init_process_group(
        "gloo",
        init_method=rendezvous,
        world_size=2,
        rank=rank,
        timeout=timedelta(seconds=15),
    )
    try:
        scenario(rank, torch.distributed.group.WORLD)
    finally:
        torch.distributed.destroy_process_group()


def _tp_migration(rank, group):
    import torch

    from sglang.srt.memory.protocol import CapacityError
    from sglang.srt.memory.mem.residency import MigrationPending, ResidencyManager
    from sglang.srt.memory.runtime.state import StatePool
    from sglang.srt.memory.mem.transfer import TransferError
    from sglang.srt.memory.runtime.worker_sessions import WorkerSessions

    pool = StatePool(
        {2: (3,)},
        max_sessions_per_rank=1,
        max_inflight_commits_per_rank=1,
        device="cpu",
    )
    sessions = WorkerSessions(pool)
    residency = ResidencyManager(
        sessions, 64, policy_factory=lambda _: LRUPolicy()
    )
    sessions.residency = residency
    scheduler = SimpleNamespace(
        ps=SimpleNamespace(attn_tp_size=2),
        attn_tp_cpu_group=group,
    )
    sessions.create("s1")
    pool.ensure("s1")
    original = pool.published("s1")
    pool.storage[2][original.slot].fill_(rank + 1)
    allocate = residency.host.allocate

    def fail_prepare(*args):
        raise CapacityError("rank prepare failed")

    if rank == 1:
        residency.host.allocate = fail_prepare
    with pytest.raises(CapacityError, match="rank prepare failed"):
        residency.migrate(scheduler, "s1", "evict", "rejected")
    assert pool.published("s1") == original
    assert residency.host.used_slots() == 0
    assert not residency.active
    residency.host.allocate = allocate
    copy = residency.transfer.copy_gpu_to_host

    def fail_copy(*args):
        raise TransferError("rank copy failed", settled=True)

    if rank == 1:
        residency.transfer.copy_gpu_to_host = fail_copy
    with pytest.raises(SessionError, match="rank copy failed"):
        residency.migrate(scheduler, "s1", "evict", "failed")
    assert pool.published("s1") == original
    assert residency.host.used_slots() == 0
    assert not residency.active
    residency.transfer.copy_gpu_to_host = copy

    commit = residency._commit

    def fail_commit(*args):
        raise SessionError("rank commit failed")

    if rank == 1:
        residency._commit = fail_commit
    with pytest.raises(MigrationPending, match="rank commit failed"):
        residency.migrate(scheduler, "s1", "evict", "out")
    assert pool.free_slots == 1
    with pytest.raises(MigrationPending):
        sessions.prepare("memt|s1|query|gated")
    residency._commit = commit
    assert (
        residency.migrate(scheduler, "s1", "evict", "out")["residency"]
        == "dram_resident"
    )
    assert pool.free_slots == 2
    assert (
        residency.migrate(scheduler, "s1", "restore", "in")["residency"]
        == "gpu_resident"
    )
    handle = pool.published("s1")
    assert torch.equal(pool.storage[2][handle.slot], torch.full((3,), rank + 1.0))
    # The restore keeps its host row as a same-version replica. Invalidate it the
    # way a publish would, so the evict below must copy again and can be made to
    # fail on one rank's source release.
    assert residency.host.used_slots() == 1
    residency.invalidate_replica("s1")
    assert residency.host.used_slots() == 0

    release = pool.return_slot
    released = []

    def fail_first_release(source):
        if rank == 1 and not released:
            released.append(False)
            raise SessionError("rank source release failed")
        released.append(True)
        release(source)

    pool.return_slot = fail_first_release
    with pytest.raises(MigrationPending, match="rank source release failed"):
        residency.migrate(scheduler, "s1", "evict", "release-failed")
    assert pool.published("s1") is None
    assert pool.free_slots == (1 if rank == 1 else 2)
    with pytest.raises(MigrationPending):
        sessions.prepare("memt|s1|query|release-pending")
    outcome = residency.migrate(scheduler, "s1", "evict", "release-failed")
    assert outcome["residency"] == "dram_resident"
    assert pool.free_slots == 2
    assert released.count(True) == 1
    assert residency.migrate(scheduler, "s1", "evict", "release-failed") == outcome
    assert released.count(True) == 1
    assert residency.host.used_slots() == 1


def _simulate_two_ranks(monkeypatch, scenario):
    torch = pytest.importorskip("torch")
    rank = local()
    barrier = Barrier(2, timeout=5)
    messages = [None, None]

    def gather(values, message, group):
        messages[rank.value] = message
        barrier.wait()
        values[:] = messages
        barrier.wait()

    def run(index):
        rank.value = index
        scenario(index, None)

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(run, index) for index in (0, 1)]
        for future in futures:
            future.result(timeout=15)


def _tp_auto_eviction(rank, group):
    from sglang.srt.memory.protocol import CapacityError
    from sglang.srt.memory.mem.residency import MigrationPending, ResidencyManager
    from sglang.srt.memory.runtime.state import StatePool
    from sglang.srt.memory.runtime.worker_sessions import WorkerSessions

    pool = StatePool(
        {0: (3,)},
        max_sessions_per_rank=3,
        max_inflight_commits_per_rank=1,
        max_gpu_published_slots=2,
        device="cpu",
    )
    sessions = WorkerSessions(pool)
    residency = ResidencyManager(
        sessions, 24, policy_factory=lambda _: LRUPolicy()
    )
    sessions.residency = residency
    scheduler = SimpleNamespace(
        ps=SimpleNamespace(attn_tp_size=2), attn_tp_cpu_group=group
    )
    for session in ("a", "b", "requester"):
        sessions.create(session, instance=session)
    pool.ensure("a")
    pool.ensure("b")
    blocked = ("a", "b")[rank]
    rid = f"memt|{blocked}|query|busy"
    sessions.prepare(rid)
    with pytest.raises(CapacityError, match="No idle"):
        residency.make_gpu_room(scheduler, "requester", "first", instance="requester")
    assert set(pool.sessions) == {"a", "b"}
    assert residency.host.used_slots() == 0
    if rank == 1:
        sessions.finalize_release(sessions.fence(blocked, rid))
    assert residency.make_gpu_room(
        scheduler, "requester", "second", instance="requester"
    ) == {"evicted": "b"}
    assert set(pool.sessions) == {"a"}
    assert residency.host.used_slots() == 1

    assert residency.make_gpu_room(
        scheduler, "requester", "second", instance="requester"
    ) == {"evicted": "b"}
    assert residency.eviction.audit()["evicted"] == 1
    assert residency.eviction.audit()["no_common_victim"] == 1

    if rank == 1:
        del residency.eviction.attempts["requester"]["second"]
    with pytest.raises(MigrationPending, match="disagree.*receipt"):
        residency.make_gpu_room(scheduler, "requester", "second", instance="requester")
    assert residency.eviction.audit()["replay_disagreement"] == 1
    assert set(pool.sessions) == {"a"}
    assert residency.host.used_slots() == 1

    # A rank with a pending receipt and a rank with no receipt must both
    # enter the same eviction collective before resuming this Restore.
    if rank == 0:
        residency.eviction.attempts["requester"]["second"].finished = False
    with pytest.raises(MigrationPending, match="disagree.*receipt"):
        residency.migrate(
            scheduler, "requester", "restore", "second", instance="requester"
        )
    assert residency.eviction.audit()["replay_disagreement"] == 2
    assert set(pool.sessions) == {"a"}
    assert residency.host.used_slots() == 1


def _tp_atomic_admission(rank, group):
    from sglang.srt.memory.control import Control
    execute_control = Control.execute_control
    from sglang.srt.memory.mem.residency import ResidencyManager
    from sglang.srt.memory.runtime.state import StatePool
    from sglang.srt.memory.runtime.worker_sessions import WorkerSessions

    pool = StatePool(
        {0: (3,)},
        max_sessions_per_rank=3,
        max_inflight_commits_per_rank=1,
        max_gpu_published_slots=1,
        device="cpu",
    )
    sessions = WorkerSessions(pool)
    residency = ResidencyManager(
        sessions, 24, policy_factory=lambda _: LRUPolicy()
    )
    sessions.residency = residency
    runtime = SimpleNamespace(worker_sessions=sessions, kv_sessions=set())
    scheduler = SimpleNamespace(
        ps=SimpleNamespace(attn_tp_size=2),
        attn_tp_cpu_group=group,
        tp_worker=SimpleNamespace(
            model_runner=SimpleNamespace(model=SimpleNamespace(memt_runtime=runtime))
        ),
    )
    for session in ("victim", "requester", "competitor"):
        sessions.create(session, instance=session)
    pool.ensure("victim")

    def prepare(session, operation):
        return execute_control(
            scheduler,
            {
                "action": "prepare",
                "session": session,
                "instance": session,
                "request_id": f"memt|{session}|query|{operation}",
                "admission_id": operation,
            },
        )

    original = sessions.prepare

    def fail_locally(*args, **kwargs):
        raise SessionError("local Prepare failed")

    if rank == 1:
        sessions.prepare = fail_locally
    with pytest.raises(SessionError, match="local Prepare failed"):
        prepare("requester", "first")
    sessions.prepare = original

    assert residency.state("victim") == "dram_resident"
    assert residency.state("requester") == "unallocated"
    assert not sessions.requests and not sessions.retiring
    prepare("requester", "second")
    assert set(pool.sessions) == {"requester"}
    assert "memt|requester|query|second" in sessions.requests
    with pytest.raises(SessionError, match="No idle"):
        prepare("competitor", "third")
    assert set(pool.sessions) == {"requester"}
    assert residency.eviction.audit()["evicted"] == 1


def test_two_rank_atomic_admission_releases_partial_prepares(monkeypatch):
    monkeypatch.setenv("MEMT_MAX_HOST_STATE_BYTES", "24")
    monkeypatch.setenv("MEMT_AUTO_EVICT", "1")
    _simulate_two_ranks(monkeypatch, _tp_atomic_admission)


def test_two_rank_auto_eviction_requires_a_common_victim(monkeypatch):
    monkeypatch.setenv("MEMT_MAX_HOST_STATE_BYTES", "24")
    monkeypatch.setenv("MEMT_AUTO_EVICT", "1")
    _simulate_two_ranks(monkeypatch, _tp_auto_eviction)


@pytest.mark.skipif(
    sys.platform != "linux" or os.environ.get("MEMT_TEST_GLOO") != "1",
    reason="opt-in integration test requires local TCP sockets and Linux fork",
)
@pytest.mark.parametrize(
    "case",
    [_tp_migration, _tp_auto_eviction, _tp_atomic_admission],
    ids=["migration", "pr4_lru", "pr4_atomic"],
)
def test_two_rank_gloo_acceptance(tmp_path, monkeypatch, case):
    if case in (_tp_auto_eviction, _tp_atomic_admission):
        monkeypatch.setenv("MEMT_MAX_HOST_STATE_BYTES", "24")
        monkeypatch.setenv("MEMT_AUTO_EVICT", "1")
    torch = pytest.importorskip("torch")
    if (
        not torch.distributed.is_available()
        or not torch.distributed.is_gloo_available()
    ):
        pytest.skip("requires the CPU Gloo process group")
    torch.multiprocessing.start_processes(
        _run_gloo,
        args=(f"file://{tmp_path / 'rendezvous'}", case),
        nprocs=2,
        start_method="fork",
    )


def test_audit_keeps_each_tp_rank_slot_and_lease_snapshot(monkeypatch):
    import json

    from sglang.srt.managers import io_struct
    from sglang.srt.memory import control

    torch = pytest.importorskip("torch")
    local_slots = {
        "gpu_used": 2,
        "host_used": 1,
        "active_leases": 0,
        "retiring_leases": 0,
    }
    peer_slots = {**local_slots, "retiring_leases": 1}
    scheduler = SimpleNamespace(
        ps=SimpleNamespace(dp_rank=0, attn_tp_size=2), attn_tp_cpu_group=object()
    )

    def gather(values, result, *, group):
        assert group is scheduler.attn_tp_cpu_group
        values[:] = [result, {**result, "result": {"memt_slots": peer_slots}}]

    monkeypatch.setattr(
        io_struct, "GetInternalStateReqOutput", SimpleNamespace, raising=False
    )
    monkeypatch.setattr(
        control, "audit_state", lambda scheduler: {"memt_slots": local_slots}
    )
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    message = SimpleNamespace(
        rid=control.AUDIT_PREFIX + json.dumps({"action": "audit", "rank": 0})
    )
    result = control.dispatch_control(scheduler, message).internal_state["result"]
    assert result["memt_slots"] == local_slots
    assert result["tp_memt_slots"] == [
        {"tp_rank": 0, **local_slots},
        {"tp_rank": 1, **peer_slots},
    ]
