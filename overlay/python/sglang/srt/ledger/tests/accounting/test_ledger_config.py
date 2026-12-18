import json

import pytest

from sglang.srt.ledger.accounting.config import (
    DEFAULT_BLAST_RADIUS,
    LedgerConfig,
    ledger_config,
)
from sglang.srt.ledger.accounting.cost import CostParams


def test_defaults():
    config = LedgerConfig()
    assert config.enabled is True
    assert config.baseline_tier == "retrieval"
    assert config.derive_savings is True
    assert config.default_divergence == 1.0
    assert config.blast_radius == DEFAULT_BLAST_RADIUS
    assert isinstance(config.cost, CostParams)


def test_nested_cost_dict_is_upgraded():
    raw = LedgerConfig().to_dict()
    raw["cost"] = {"read_cost": {**raw["cost"]["read_cost"], "lora": 0.1}}
    config = LedgerConfig.from_dict(raw)
    assert isinstance(config.cost, CostParams)
    assert config.cost.read_cost["lora"] == 0.1


def test_roundtrip_json():
    config = LedgerConfig(default_divergence=3.0, risk_budget=0.5)
    restored = LedgerConfig.from_json(config.to_json())
    assert restored.to_dict() == config.to_dict()


def test_rejects_unknown_field():
    with pytest.raises(ValueError, match="Unknown LedgerConfig fields"):
        LedgerConfig.from_dict({"baseline": "kv"})


def test_rejects_bad_baseline_tier():
    with pytest.raises(ValueError, match="baseline_tier"):
        LedgerConfig(baseline_tier="ssd")


def test_rejects_bad_risk_budget():
    with pytest.raises(ValueError):
        LedgerConfig(risk_budget=1.5)


def test_rejects_bad_blast_radius():
    with pytest.raises(ValueError):
        LedgerConfig(blast_radius={**DEFAULT_BLAST_RADIUS, "lora": 2.0})
    with pytest.raises(ValueError, match="Unknown blast_radius"):
        LedgerConfig(blast_radius={"ssd": 0.1})


def test_from_env(monkeypatch):
    env = {
        "MEMT_LEDGER_ENABLED": "false",
        "MEMT_LEDGER_BASELINE_TIER": "kv",
        "MEMT_LEDGER_DERIVE_SAVINGS": "0",
        "MEMT_LEDGER_DIVERGENCE": "4",
        "MEMT_LEDGER_RISK_BUDGET": "0.3",
    }
    config = LedgerConfig.from_env(env)
    assert config.enabled is False
    assert config.baseline_tier == "kv"
    assert config.derive_savings is False
    assert config.default_divergence == 4.0
    assert config.risk_budget == 0.3


def test_from_env_empty_is_default():
    assert LedgerConfig.from_env({}).to_dict() == LedgerConfig().to_dict()


def test_ledger_config_helper():
    assert isinstance(ledger_config(None), LedgerConfig)
    config = LedgerConfig()
    assert ledger_config(config) is config
    assert isinstance(ledger_config(config.to_dict()), LedgerConfig)
    with pytest.raises(ValueError):
        ledger_config(42)


def test_to_json_is_stable():
    payload = LedgerConfig().to_json()
    assert payload == json.dumps(json.loads(payload), sort_keys=True)
