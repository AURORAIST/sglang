import pytest

from sglang.srt.ledger.accounting.cost import (
    DEFAULT_READ_COST,
    DEFAULT_WRITE_COST,
    CostParams,
    baseline_saving,
    migration_cost,
    operation_cost,
)


def test_read_cost_per_tier():
    params = CostParams()
    assert operation_cost(params, "kv", "read") == 0.0
    assert operation_cost(params, "retrieval", "read") == DEFAULT_READ_COST["retrieval"]
    assert operation_cost(params, "retrieval", "read", units=3) == 3 * DEFAULT_READ_COST["retrieval"]
    assert operation_cost(params, "lora", "read") == DEFAULT_READ_COST["lora"]


def test_write_cost_per_tier():
    params = CostParams()
    assert operation_cost(params, "kv", "write") == DEFAULT_WRITE_COST["kv"]
    assert operation_cost(params, "lora", "write", units=2) == 2 * DEFAULT_WRITE_COST["lora"]


def test_evict_is_free():
    assert operation_cost(CostParams(), "lora", "evict", units=5) == 0.0


def test_promote_costs_one_write_and_matrix_reads_are_free():
    params = CostParams()
    assert operation_cost(params, "matrix", "promote") == DEFAULT_WRITE_COST["matrix"]
    assert (
        operation_cost(params, "matrix", "promote", units=3)
        == 3 * DEFAULT_WRITE_COST["matrix"]
    )
    # Published memory is resident, so a hit pays no context tax.
    assert operation_cost(params, "matrix", "read") == 0.0
    assert params.read_cost["matrix"] < params.read_cost["retrieval"]


def test_promote_is_comparable_to_the_baseline_write():
    params = CostParams()
    saving = baseline_saving(params, "matrix", "promote", 1, "retrieval")
    assert saving == pytest.approx(
        params.write_cost["retrieval"] - params.write_cost["matrix"]
    )


def test_migrate_action_needs_migration_cost():
    with pytest.raises(ValueError, match="migration_cost"):
        operation_cost(CostParams(), "lora", "migrate")


def test_units_must_be_positive():
    with pytest.raises(ValueError):
        operation_cost(CostParams(), "kv", "read", units=0)


def test_migration_cost_exports_and_cold_starts():
    params = CostParams()
    expected = params.read_cost["retrieval"] + params.write_cost["lora"]
    assert migration_cost(params, "retrieval", "lora") == expected
    assert migration_cost(params, "retrieval", "lora", units=2) == 2 * expected


def test_migration_to_same_tier_is_free():
    assert migration_cost(CostParams(), "lora", "lora") == 0.0


def test_baseline_saving_positive_when_read_is_cheaper():
    params = CostParams()
    # Reading from LoRA is cheaper than reading from retrieval: a real saving.
    saving = baseline_saving(params, "lora", "read", 1, "retrieval")
    assert saving == pytest.approx(params.read_cost["retrieval"] - params.read_cost["lora"])
    assert saving > 0


def test_baseline_saving_negative_when_write_is_dearer():
    params = CostParams()
    # Writing a LoRA costs more than writing an index: a debt repaid by later reads.
    saving = baseline_saving(params, "lora", "write", 1, "retrieval")
    assert saving < 0


def test_baseline_saving_zero_for_migrate_and_evict():
    params = CostParams()
    assert baseline_saving(params, "lora", "migrate", 1, "retrieval") == 0.0
    assert baseline_saving(params, "lora", "evict", 1, "retrieval") == 0.0


def test_from_token_rates_builds_context_tax():
    params = CostParams.from_token_rates(
        token_cost=0.01, context_tokens=200, ann_cost=0.5, lora_overhead=0.2
    )
    assert params.read_cost["retrieval"] == pytest.approx(0.5 + 0.01 * 200)
    assert params.read_cost["lora"] == pytest.approx(0.2)
    assert params.write_cost["lora"] == DEFAULT_WRITE_COST["lora"]


def test_from_token_rates_rejects_negative():
    with pytest.raises(ValueError):
        CostParams.from_token_rates(token_cost=-1, context_tokens=10)


def test_cost_params_validation():
    with pytest.raises(ValueError, match="Unknown write_cost tiers"):
        CostParams(write_cost={**DEFAULT_WRITE_COST, "ssd": 1.0})
    with pytest.raises(ValueError, match="Missing read_cost tiers"):
        CostParams(read_cost={"kv": 0.0})
    with pytest.raises(ValueError, match="non-negative"):
        CostParams(read_cost={**DEFAULT_READ_COST, "kv": -1.0})


def test_cost_params_roundtrip():
    params = CostParams.from_dict(CostParams().to_dict())
    assert params.write_cost == CostParams().write_cost
    assert params.read_cost == CostParams().read_cost
