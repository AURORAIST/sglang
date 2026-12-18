import math

import pytest

from sglang.srt.ledger.accounting.config import LedgerConfig
from sglang.srt.ledger.accounting.cost import CostParams
from sglang.srt.ledger.accounting.events import Action
from sglang.srt.ledger.accounting.ledger import Ledger


def _ledger(**overrides):
    return Ledger(LedgerConfig(**overrides))


def test_disabled_ledger_is_a_noop():
    ledger = _ledger(enabled=False)
    assert ledger.read("t1", "p1", "retrieval") is None
    assert ledger.events() == []


def test_read_records_cost_and_saving():
    ledger = _ledger()
    event = ledger.read("t1", "p1", "lora", ts=1.0)
    params = CostParams()
    assert event.action == "read"
    assert event.cost == pytest.approx(params.read_cost["lora"])
    assert event.saving == pytest.approx(params.read_cost["retrieval"] - params.read_cost["lora"])


def test_write_to_lora_is_a_debt():
    ledger = _ledger()
    event = ledger.write("t1", "p1", "lora", ts=1.0)
    assert event.cost == pytest.approx(CostParams().write_cost["lora"])
    assert event.saving < 0


def test_units_scale_cost():
    ledger = _ledger()
    event = ledger.read("t1", "p1", "retrieval", units=3, ts=1.0)
    assert event.cost == pytest.approx(3 * CostParams().read_cost["retrieval"])
    assert event.units == 3.0


def test_migrate_requires_source_tier():
    ledger = _ledger()
    with pytest.raises(ValueError, match="from_tier"):
        ledger.record(Action.MIGRATE, "t1", "p1", "lora")


def test_migrate_cost_includes_export_and_cold_start():
    ledger = _ledger()
    event = ledger.migrate("t1", "p1", "retrieval", "lora", ts=1.0)
    params = CostParams()
    assert event.cost == pytest.approx(params.read_cost["retrieval"] + params.write_cost["lora"])
    assert event.from_tier == "retrieval"
    assert event.tier == "lora"
    assert event.saving == 0.0


def test_evict_is_free_but_recorded():
    ledger = _ledger()
    event = ledger.evict("t1", "p1", "lora", ts=1.0)
    assert event.cost == 0.0
    assert ledger.events()[0].action == "evict"


def test_savings_switch_off():
    ledger = _ledger(derive_savings=False)
    event = ledger.read("t1", "p1", "lora", ts=1.0)
    assert event.saving == 0.0
    assert event.cost > 0


def test_risk_budget_violation_is_flagged_not_rejected():
    ledger = _ledger(risk_budget=0.1)
    event = ledger.write("t1", "p1", "lora", ts=1.0)
    assert event.risk_level == 0.25
    assert event.violates_risk_budget is True
    assert ledger.events()  # still recorded


def test_tenant_summary_aggregates():
    ledger = _ledger()
    for stamp in range(3):
        ledger.read("t1", "p1", "retrieval", ts=float(stamp))
    ledger.write("t1", "p1", "retrieval", ts=0.0)
    ledger.migrate("t1", "p2", "retrieval", "lora", ts=0.0)
    ledger.read("t2", "p1", "retrieval", ts=1.0)

    summary = ledger.tenant_summary("t1")
    assert summary["events"] == 5
    assert summary["reads"] == 3
    assert summary["writes"] == 1
    assert summary["migrations"] == 1
    assert summary["partitions"] == 2
    assert summary["by_tier"]["retrieval"] == 4
    assert summary["cost"] == pytest.approx(
        sum(event.cost for event in ledger.events("t1"))
    )
    assert summary["saving"] == pytest.approx(
        sum(event.saving for event in ledger.events("t1"))
    )


def test_partition_metrics_rates():
    ledger = _ledger()
    for stamp in range(5):
        ledger.read("t1", "p1", "kv", ts=float(stamp))
    ledger.write("t1", "p1", "kv", ts=4.0)
    metrics = ledger.partition_metrics("t1", "p1")
    assert metrics["events"] == 6
    assert metrics["duration"] == pytest.approx(4.0)
    assert metrics["lambda"] == pytest.approx(5 / 4)
    assert metrics["phi"] == pytest.approx(1 / 4)


def test_tenancy_factor_counts_distinct_tenants():
    ledger = _ledger()
    ledger.read("t1", "shared", "retrieval", ts=0.0)
    ledger.read("t2", "shared", "retrieval", ts=1.0)
    ledger.read("t2", "private", "retrieval", ts=1.0)
    assert ledger.tenancy_factor("shared") == 2
    assert ledger.tenancy_factor("private") == 1


def test_tax_load_rho_matches_neff_ratio():
    ledger = _ledger()
    for stamp in range(10):
        ledger.read("t1", "p1", "retrieval", ts=float(stamp))
    ledger.write("t1", "p1", "retrieval", ts=0.0)

    load = ledger.tax_load("t1", "p1", "lora")
    assert load["delta_read_cost"] == pytest.approx(9.5)
    assert load["rho"] == pytest.approx(load["n_eff_star"] / load["n_eff"])
    assert load["rho"] > 1  # not yet worth promoting on these rates


def test_tax_load_without_changes_has_zero_rho():
    ledger = _ledger()
    for stamp in range(4):
        ledger.read("t1", "p1", "retrieval", ts=float(stamp))
    load = ledger.tax_load("t1", "p1", "lora")
    assert load["phi"] == 0.0
    assert load["rho"] == 0.0
    assert math.isinf(load["n_eff"])


def test_tax_load_rejects_cheaper_target():
    ledger = _ledger()
    ledger.read("t1", "p1", "retrieval", ts=1.0)
    ledger.write("t1", "p1", "retrieval", ts=1.0)
    # Demoting from LoRA to retrieval raises the read cost: no saving possible.
    load = ledger.tax_load("t1", "p1", "retrieval", source_tier="lora")
    assert load["delta_read_cost"] < 0
    assert math.isinf(load["rho"])


def test_events_and_partitions_views():
    ledger = _ledger()
    ledger.read("t1", "p1", "kv", ts=0.0)
    ledger.read("t1", "p2", "kv", ts=1.0)
    ledger.read("t2", "p1", "kv", ts=2.0)
    assert ledger.partitions("t1") == ["p1", "p2"]
    assert ledger.tenants() == ["t1", "t2"]
    assert len(ledger.events("t1")) == 2
