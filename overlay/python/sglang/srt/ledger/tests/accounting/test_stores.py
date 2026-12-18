import pytest

from sglang.srt.ledger.accounting.events import LedgerEvent
from sglang.srt.ledger.accounting.stores import EventStore, JsonlStore, MemoryStore, SQLiteStore


def _has_sqlite():
    try:
        import sqlite3  # noqa: F401
    except ImportError:
        return False
    return True


HAS_SQLITE = _has_sqlite()
DURABLE_BACKENDS = ["jsonl"] + (["sqlite"] if HAS_SQLITE else [])
ALL_BACKENDS = ["memory"] + DURABLE_BACKENDS


def _event(tenant_id="t1", partition_id="p1", ts=1.0):
    return LedgerEvent(
        ts=ts,
        tenant_id=tenant_id,
        partition_id=partition_id,
        action="read",
        tier="kv",
        cost=0.0,
    )


def _make_store(backend, tmp_path):
    if backend == "memory":
        return MemoryStore()
    if backend == "jsonl":
        return JsonlStore(tmp_path / "ledger.jsonl")
    return SQLiteStore(str(tmp_path / "ledger.db"))


def test_memory_store_append_and_iterate():
    store = MemoryStore()
    store.append(_event())
    store.append(_event(tenant_id="t2"))
    assert store.count() == 2
    assert store.count("t1") == 1
    assert [event.tenant_id for event in store.iter_events("t2")] == ["t2"]


def test_memory_store_context_manager():
    with MemoryStore() as store:
        store.append(_event())
    assert len(store.events()) == 1


@pytest.mark.parametrize("backend", ALL_BACKENDS)
def test_store_roundtrip_preserves_event(backend, tmp_path):
    store = _make_store(backend, tmp_path)
    original = LedgerEvent(
        ts=5.0,
        tenant_id="t1",
        partition_id="p1",
        action="migrate",
        tier="lora",
        from_tier="retrieval",
        cost=1010.0,
        saving=0.0,
        units=1.0,
        memory_id="m1",
        policy_id="threshold",
        policy_params={"theta": 0.05},
        risk_level=0.25,
        violates_risk_budget=True,
    )
    store.append(original)
    assert store.events()[0] == original
    store.close()


@pytest.mark.parametrize("backend", DURABLE_BACKENDS)
def test_durable_store_persists_across_reopen(backend, tmp_path):
    store = _make_store(backend, tmp_path)
    store.append(_event(ts=1.0))
    store.append(_event(tenant_id="t2", ts=2.0))
    store.close()

    reopened = _make_store(backend, tmp_path)
    assert reopened.count() == 2
    assert reopened.count("t2") == 1
    reopened.close()


def test_jsonl_store_is_line_per_event(tmp_path):
    path = tmp_path / "ledger.jsonl"
    store = JsonlStore(path)
    store.append(_event(ts=1.0))
    store.append(_event(ts=2.0))
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line]
    assert len(lines) == 2
    assert all(line.startswith("{") for line in lines)


def test_jsonl_store_filters_by_tenant(tmp_path):
    store = JsonlStore(tmp_path / "ledger.jsonl")
    store.append(_event(tenant_id="t1"))
    store.append(_event(tenant_id="t2"))
    assert [event.tenant_id for event in store.iter_events("t2")] == ["t2"]


@pytest.mark.skipif(not HAS_SQLITE, reason="host sqlite3 build is unusable")
def test_sqlite_store_orders_by_timestamp(tmp_path):
    store = SQLiteStore(str(tmp_path / "ledger.db"))
    store.append(_event(ts=3.0))
    store.append(_event(ts=1.0))
    store.append(_event(ts=2.0))
    assert [event.ts for event in store.iter_events()] == [1.0, 2.0, 3.0]
    store.close()


def test_all_stores_share_the_interface():
    assert issubclass(MemoryStore, EventStore)
    assert issubclass(JsonlStore, EventStore)
    assert issubclass(SQLiteStore, EventStore)
