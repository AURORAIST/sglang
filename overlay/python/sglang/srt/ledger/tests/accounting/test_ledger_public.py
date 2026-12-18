import sglang.srt.ledger.accounting as memt_ledger
from sglang.srt.ledger.accounting import (
    Action,
    CostParams,
    EventStore,
    JsonlStore,
    Ledger,
    LedgerConfig,
    LedgerEvent,
    MemoryStore,
    Tier,
    migration_cost,
    operation_cost,
)


def test_expected_symbols_are_exported():
    expected = {
        "ACTION_NAMES",
        "Action",
        "CostParams",
        "DEFAULT_BASELINE_TIER",
        "DEFAULT_BLAST_RADIUS",
        "DEFAULT_READ_COST",
        "DEFAULT_WRITE_COST",
        "EventStore",
        "JsonlStore",
        "Ledger",
        "LedgerConfig",
        "LedgerEvent",
        "MemoryStore",
        "SQLiteStore",
        "TIER_NAMES",
        "Tier",
        "action_name",
        "baseline_saving",
        "ledger_config",
        "migration_cost",
        "operation_cost",
        "tier_name",
    }
    assert expected <= set(memt_ledger.__all__)


def test_public_surface_is_usable(tmp_path):
    ledger = Ledger(LedgerConfig())
    ledger.read("t1", "p1", "retrieval")
    assert ledger.tenant_summary("t1")["events"] == 1
    assert memt_ledger.tier_name("lora") == "lora"
    assert isinstance(CostParams(), CostParams)
    assert isinstance(MemoryStore(), EventStore)
    assert isinstance(JsonlStore(tmp_path / "ledger.jsonl"), EventStore)
    assert operation_cost(CostParams(), "kv", "read") == 0.0
    assert migration_cost(CostParams(), "kv", "kv") == 0.0
    assert Action.READ.value == "read"
    assert Tier.KV.value == "kv"
    event = LedgerEvent(
        ts=0.0, tenant_id="t", partition_id="p", action="read", tier="kv", cost=0.0
    )
    assert isinstance(event, LedgerEvent)
