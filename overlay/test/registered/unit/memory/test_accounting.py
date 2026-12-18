"""Accounting lives where placement is decided.

These tests pin the properties the economic policy depends on: the scheduler
process (not the tokenizer) writes the counters, a retried migration is counted
once, a failed transfer is a failure rather than a cost, and a session is
attributed to the tenant that created it.
"""

from types import SimpleNamespace

import pytest

from sglang.srt.ledger.accounting.ledger import Ledger
from sglang.srt.ledger.accounting.stores import MemoryStore
from sglang.srt.memory import control
from sglang.srt.memory.protocol import SessionError
from sglang.srt.memory.runtime import stats as stats_module
from sglang.srt.memory.runtime.policy import EconomicPolicy

torch = pytest.importorskip("torch")
StatePool = pytest.importorskip("sglang.srt.memory.runtime.state").StatePool
WorkerSessions = pytest.importorskip(
    "sglang.srt.memory.runtime.worker_sessions"
).WorkerSessions


def _account():
    return stats_module.MemoryStatsRegistry(ledger=Ledger(store=MemoryStore()))


def test_create_learns_the_tenant_and_totals_are_per_tenant():
    store = _account()
    store.observe("s1", "acme")
    store.record_query("s1")
    store.record_commit("s1", 64)

    view = store.get_stats()
    assert view["sessions"]["s1"]["tenant_id"] == "acme"
    assert view["tenants"]["acme"]["queries"] == 1
    assert view["tenants"]["acme"]["tokens_written"] == 64
    # The ledger carries the same tenant, so the account is not silently global.
    assert {event.tenant_id for event in store.ledger.events()} == {"acme"}


def test_migration_is_counted_once_per_identifier():
    store = _account()
    store.observe("s1", "acme")
    payload = {"bytes": 4 * 1024 * 1024, "duration": 0.25, "success": True}

    assert store.record_migration("s1", "m1", "evict", payload) is True
    # A retry replays the identifier: it must not inflate bytes or cost.
    assert store.record_migration("s1", "m1", "evict", payload) is False

    counters = store.get_stats()["sessions"]["s1"]
    assert counters["migrations"] == 1
    assert counters["migration_bytes"] == 4 * 1024 * 1024
    assert counters["migration_seconds"] == pytest.approx(0.25)

    migrations = [e for e in store.ledger.events() if e.action == "migrate"]
    assert len(migrations) == 1
    assert (migrations[0].from_tier, migrations[0].tier) == ("matrix", "retrieval")
    assert migrations[0].policy_params["bytes"] == 4 * 1024 * 1024


def test_restore_is_priced_as_a_read_from_host_memory():
    store = _account()
    store.observe("s1", "acme")
    store.record_migration(
        "s1", "m2", "restore", {"bytes": 1024 * 1024, "duration": 0.5}
    )

    migration = [e for e in store.ledger.events() if e.action == "migrate"][0]
    assert (migration.from_tier, migration.tier) == ("retrieval", "matrix")
    # read(retrieval) + write(matrix) = 10 + 1 per unit.
    assert migration.cost == pytest.approx(11.0)


def test_failed_migration_is_a_failure_not_a_cost():
    store = _account()
    store.observe("s1", "acme")

    assert store.record_migration_failure("s1", "evict", SessionError("boom")) == (
        "d2h",
        "SessionError",
    )

    counters = store.get_stats()["sessions"]["s1"]
    assert counters["migration_failures"] == 1
    assert counters["migrations"] == 0
    assert counters["migration_bytes"] == 0
    assert store.ledger.events() == []


def test_peer_tp_rank_keeps_no_account():
    peer = SimpleNamespace(ps=SimpleNamespace(attn_tp_rank=1))
    assert stats_module.accounting(peer) is None


def test_economic_policy_evicts_the_highest_tax_load_first(monkeypatch):
    store = _account()
    for session, reads, writes in (("cheap", 100, 3), ("costly", 1, 20)):
        store.observe(session, "acme")
        for _ in range(reads):
            store.ledger.read("acme", session, "kv")
        for _ in range(writes):
            store.ledger.write("acme", session, "kv")
    monkeypatch.setattr(stats_module, "registry", store)

    economics = store.economics()
    assert economics["costly"] > 1.0 > economics["cheap"]

    # Higher rho is the more expensive resident copy, so it goes first.
    assert EconomicPolicy().order_candidates(["cheap", "costly"])[0] == "costly"


def test_publish_is_accounted_in_the_scheduler_that_ran_it(monkeypatch):
    monkeypatch.setenv("MEMT_MAX_HOST_STATE_BYTES", "0")
    monkeypatch.setenv("MEMT_AUTO_EVICT", "0")
    store = _account()
    monkeypatch.setattr(stats_module, "registry", store)

    pool = StatePool(
        {0: (3,)},
        max_sessions_per_rank=2,
        max_inflight_commits_per_rank=1,
        device="cpu",
    )
    sessions = WorkerSessions(pool)
    runtime = SimpleNamespace(worker_sessions=sessions, kv_sessions=set())
    scheduler = SimpleNamespace(
        tp_worker=SimpleNamespace(
            model_runner=SimpleNamespace(model=SimpleNamespace(memt_runtime=runtime))
        ),
        ps=SimpleNamespace(attn_tp_rank=0),
    )

    def call(session, action, **payload):
        return control.execute_control(
            scheduler, {"action": action, "session": session, **payload}
        )

    call("s1", "create", tenant_id="acme", instance="i1")
    call("s1", "prepare", request_id="memt|s1|query|n1")
    call("s1", "fence", request_id="memt|s1|query|n1", outcome="completed")
    call("s1", "begin", transaction="t1")
    call("s1", "publish", transaction="t1")

    counters = store.get_stats()["sessions"]["s1"]
    assert counters["tenant_id"] == "acme"
    assert counters["partition_id"] == "s1@i1"
    assert counters["queries"] == 1
    assert counters["transactions_begun"] == 1
    assert counters["transactions_published"] == 1
    assert [e.action for e in store.ledger.events()] == ["read", "promote"]


def test_a_rejected_publish_never_enters_the_statistics(monkeypatch):
    monkeypatch.setenv("MEMT_MAX_HOST_STATE_BYTES", "0")
    monkeypatch.setenv("MEMT_AUTO_EVICT", "0")
    store = _account()
    monkeypatch.setattr(stats_module, "registry", store)

    pool = StatePool(
        {0: (3,)},
        max_sessions_per_rank=2,
        max_inflight_commits_per_rank=1,
        device="cpu",
    )
    sessions = WorkerSessions(pool)
    runtime = SimpleNamespace(worker_sessions=sessions, kv_sessions=set())
    scheduler = SimpleNamespace(
        tp_worker=SimpleNamespace(
            model_runner=SimpleNamespace(model=SimpleNamespace(memt_runtime=runtime))
        ),
        ps=SimpleNamespace(attn_tp_rank=0),
    )

    control.execute_control(
        scheduler, {"action": "create", "session": "s1", "tenant_id": "acme"}
    )
    with pytest.raises(SessionError):
        # No transaction was begun, so the worker refuses the publish.
        control.execute_control(
            scheduler, {"action": "publish", "session": "s1", "transaction": "nope"}
        )

    counters = store.get_stats()["sessions"]["s1"]
    assert counters["transactions_published"] == 0
    assert counters["queries"] == 0


def _scheduler(monkeypatch, store):
    monkeypatch.setenv("MEMT_MAX_HOST_STATE_BYTES", "0")
    monkeypatch.setenv("MEMT_AUTO_EVICT", "0")
    monkeypatch.setattr(stats_module, "registry", store)
    pool = StatePool(
        {0: (3,)},
        max_sessions_per_rank=2,
        max_inflight_commits_per_rank=1,
        device="cpu",
    )
    sessions = WorkerSessions(pool)
    runtime = SimpleNamespace(worker_sessions=sessions, kv_sessions=set())
    scheduler = SimpleNamespace(
        tp_worker=SimpleNamespace(
            model_runner=SimpleNamespace(model=SimpleNamespace(memt_runtime=runtime))
        ),
        ps=SimpleNamespace(attn_tp_rank=0, attn_tp_size=2),
    )

    def call(session, action, **payload):
        return control.execute_control(
            scheduler, {"action": action, "session": session, **payload}
        )

    return call


class _BrokenStore(MemoryStore):
    """A ledger sink whose disk is, for now, unavailable."""

    def __init__(self):
        super().__init__()
        self.broken = True

    def append(self, event):
        if self.broken:
            raise OSError("ledger store unavailable")
        super().append(event)


def test_ledger_failure_is_visible_and_retryable():
    broken = _BrokenStore()
    store = stats_module.MemoryStatsRegistry(ledger=Ledger(store=broken))
    store.observe("s1", "acme")
    payload = {"bytes": 4096, "duration": 0.1}

    # The event is not durable, so it must not be remembered as counted either.
    assert store.record_migration("s1", "m1", "evict", payload) is False
    counters = store.get_stats()["sessions"]["s1"]
    assert counters["ledger_failures"] == 1
    assert counters["migrations"] == 0

    broken.broken = False
    # Same identifier: the failed attempt did not claim the receipt.
    assert store.record_migration("s1", "m1", "evict", payload) is True
    counters = store.get_stats()["sessions"]["s1"]
    assert counters["migrations"] == 1
    assert [event.action for event in store.ledger.events()] == ["migrate"]


def test_publish_survives_a_failing_ledger(monkeypatch):
    broken = _BrokenStore()
    store = stats_module.MemoryStatsRegistry(ledger=Ledger(store=broken))
    call = _scheduler(monkeypatch, store)

    call("s1", "create", tenant_id="acme", instance="i1")
    call("s1", "prepare", request_id="memt|s1|query|n1")
    call("s1", "fence", request_id="memt|s1|query|n1", outcome="completed")
    # A failing ledger sink must not turn a committed publish into an error.
    call("s1", "begin", transaction="t1")
    call("s1", "publish", transaction="t1")

    counters = store.get_stats()["sessions"]["s1"]
    assert counters["transactions_published"] == 1
    assert counters["ledger_failures"] >= 1
    assert store.ledger.events() == []


def test_aborted_request_is_counted_but_not_priced(monkeypatch):
    store = _account()
    call = _scheduler(monkeypatch, store)

    call("s1", "create", tenant_id="acme", instance="i1")
    call("s1", "prepare", request_id="memt|s1|query|n2")
    call("s1", "fence", request_id="memt|s1|query|n2", outcome="aborted")

    counters = store.get_stats()["sessions"]["s1"]
    assert counters["queries"] == 0
    assert counters["queries_aborted"] == 1
    assert counters["saving"] == 0
    # Nothing ran, so nothing is billed.
    assert store.ledger.events() == []


def test_reused_identifier_belongs_to_the_new_tenant(monkeypatch):
    store = _account()
    call = _scheduler(monkeypatch, store)

    call("s1", "create", tenant_id="acme", instance="i1")
    call("s1", "prepare", request_id="memt|s1|query|n1")
    call("s1", "fence", request_id="memt|s1|query|n1", outcome="completed")
    call("s1", "close", instance="i1")

    # Same identifier, different tenant: a new lifecycle, not a continuation.
    call("s1", "create", tenant_id="beta", instance="i2")
    call("s1", "prepare", request_id="memt|s1|query|n2")
    call("s1", "fence", request_id="memt|s1|query|n2", outcome="completed")

    view = store.get_stats()
    assert view["sessions"]["s1"]["tenant_id"] == "beta"
    assert view["sessions"]["s1"]["partition_id"] == "s1@i2"
    assert view["sessions"]["s1"]["queries"] == 1
    assert view["tenants"]["beta"]["queries"] == 1
    assert "acme" not in view["tenants"]
    assert {event.tenant_id for event in store.ledger.events()} == {"acme", "beta"}


def test_tenant_summary_carries_cost_and_breakdown():
    store = _account()
    store.observe("s1", "acme")
    store.record_query("s1", 64)
    store.record_commit("s1", 4096)

    tenant = store.get_stats()["tenants"]["acme"]
    assert tenant["cost"] == tenant["ledger"]["cost"]
    assert tenant["ledger"]["by_tier"] == {"kv": 2}
    assert tenant["ledger"]["by_action"]["read"] == 1
    assert tenant["ledger"]["by_action"]["write"] == 1
    assert tenant["queries"] == 1 and tenant["commits"] == 1
    # Unit accounting follows physical work, not "one call".
    assert [event.units for event in store.ledger.events()] == [64.0, 4096.0]


def test_migration_bytes_are_per_rank_with_tp_size():
    store = _account()
    store.observe("s1", "acme")
    store.record_migration(
        "s1", "m1", "evict", {"bytes": 1024 * 1024, "duration": 0.2}, tp_size=2
    )

    entry = stats_module.merge_stats([store.get_stats(tp_size=2)])["sessions"]["s1"]
    assert entry["migration_bytes"] == 1024 * 1024
    assert entry["migration_group_bytes"] == 2 * 1024 * 1024


def test_rank_accounts_are_summed_not_replaced():
    left, right = _account(), _account()
    left.observe("s1", "acme")
    left.record_query("s1")
    right.observe("s2", "beta")
    right.record_query("s2")
    right.record_query("s2")

    merged = stats_module.merge_stats([left.get_stats(), right.get_stats()])
    assert merged["sessions"]["s1"]["queries"] == 1
    assert merged["sessions"]["s2"]["queries"] == 2
    assert merged["tenants"]["acme"]["queries"] == 1
    assert merged["tenants"]["beta"]["queries"] == 2


def test_native_metrics_use_bounded_labels():
    from prometheus_client import REGISTRY

    from sglang.srt.memory.runtime import metrics

    metrics.observe_eviction("evicted")
    metrics.observe_migration("d2h", 2048, 0.01)
    metrics.observe_migration_failure("h2d")

    samples = {
        (sample.name, tuple(sorted(sample.labels.items())))
        for metric in REGISTRY.collect()
        for sample in metric.samples
        if sample.name.startswith("memt_")
    }
    assert ("memt_evictions_total", (("result", "evicted"),)) in samples
    assert ("memt_migration_bytes_total", (("direction", "d2h"),)) in samples
    assert ("memt_migration_failures_total", (("direction", "h2d"),)) in samples
    # No sample is labelled by session or tenant identity.
    assert all(
        label not in {"session", "tenant", "tenant_id"}
        for _, labels in samples
        for label, _ in labels
    )


def test_stats_endpoint_aggregates_the_ranks(monkeypatch):
    import asyncio

    from sglang.srt.memory.runtime.service import SessionService

    left, right = _account(), _account()
    left.observe("s1", "acme")
    left.record_query("s1")
    right.observe("s2", "beta")
    right.record_query("s2")
    payloads = {0: left.get_stats(), 1: right.get_stats()}

    async def call_rank(manager, rank, action, **payload):
        assert action == "stats"
        return payloads[rank]

    manager = SimpleNamespace()
    identity = {
        "max_prefill_tokens": 64,
        "chunk_tokens": 8,
        "memt_runtime": {
            "max_sessions_per_rank": 2,
            "max_inflight_commits_per_rank": 1,
            "min_kv_tokens": 1,
        },
    }
    service = SessionService(
        lambda: SimpleNamespace(manager=manager), identity, dp_size=2
    )
    monkeypatch.setattr(control, "call_rank", call_rank)

    stats = asyncio.run(service.rank_stats())
    assert stats["sessions"]["s1"]["queries"] == 1
    assert stats["sessions"]["s2"]["queries"] == 1
    assert stats["tenants"]["acme"]["queries"] == 1
    assert "errors" not in stats


def test_stats_endpoint_survives_one_unreachable_rank(monkeypatch):
    import asyncio

    from sglang.srt.memory.runtime.service import SessionService

    store = _account()
    store.observe("s1", "acme")
    store.record_query("s1")

    async def call_rank(manager, rank, action, **payload):
        if rank == 1:
            raise RuntimeError("rank 1 is gone")
        return store.get_stats()

    identity = {
        "max_prefill_tokens": 64,
        "chunk_tokens": 8,
        "memt_runtime": {
            "max_sessions_per_rank": 2,
            "max_inflight_commits_per_rank": 1,
            "min_kv_tokens": 1,
        },
    }
    service = SessionService(
        lambda: SimpleNamespace(manager=SimpleNamespace()), identity, dp_size=2
    )
    monkeypatch.setattr(control, "call_rank", call_rank)

    stats = asyncio.run(service.rank_stats())
    assert stats["sessions"]["s1"]["queries"] == 1
    assert stats["errors"] == {1: "rank 1 is gone"}
