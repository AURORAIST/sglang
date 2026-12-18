"""Hyperparameter control for the ledger.

Every knob lives in one serialisable object so a run can be reproduced by
carrying its config alongside its events. Explicit record() arguments always win
over config defaults, mirroring memt-client's ClientConfig / SessionConfig.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, fields

from .cost import CostParams
from .events import TIER_NAMES

DEFAULT_BASELINE_TIER = "retrieval"

# Blast radius per tier: the fraction of other tenants' traffic a wrong write can
# contaminate. Base is global; LoRA is tenant-scoped; KV, matrix and retrieval
# are local.
DEFAULT_BLAST_RADIUS = {
    "kv": 0.0,
    "matrix": 0.0,
    "retrieval": 0.0,
    "lora": 0.25,
    "base": 1.0,
}

_TRUTHY = {"1", "true", "yes", "on"}


def _parse_bool(value, label):
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in _TRUTHY:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{label} must be a boolean, got {value!r}")


@dataclass
class LedgerConfig:
    """Feature switches and model hyperparameters."""

    # Master switch: when False the ledger is a no-op, so wiring it into a hot
    # path costs nothing in production.
    enabled: bool = True
    # Baseline placement used to compute savings (the "all retrieval" reference).
    baseline_tier: str = DEFAULT_BASELINE_TIER
    # When False, events are still recorded but savings are written as zero.
    derive_savings: bool = True
    # Exogenous divergence D: how many incompatible variants a topic needs.
    # Not observable from the ledger, so it is a hyperparameter.
    default_divergence: float = 1.0
    # Longest blast radius a tenant tolerates before upgrades are flagged.
    risk_budget: float = 1.0
    blast_radius: dict = field(default_factory=lambda: dict(DEFAULT_BLAST_RADIUS))
    cost: CostParams = field(default_factory=CostParams)

    def __post_init__(self):
        self.enabled = _parse_bool(self.enabled, "enabled")
        self.derive_savings = _parse_bool(self.derive_savings, "derive_savings")
        if self.baseline_tier not in TIER_NAMES:
            raise ValueError(f"baseline_tier must be one of {TIER_NAMES}")
        if not isinstance(self.default_divergence, (int, float)) or self.default_divergence < 0:
            raise ValueError("default_divergence must be a non-negative number")
        if not isinstance(self.risk_budget, (int, float)) or not 0 <= self.risk_budget <= 1:
            raise ValueError("risk_budget must be within [0, 1]")
        self.blast_radius = _validate_blast_radius(self.blast_radius)
        if isinstance(self.cost, dict):
            self.cost = CostParams.from_dict(self.cost)
        elif not isinstance(self.cost, CostParams):
            raise ValueError("cost must be a CostParams or a mapping")

    def to_dict(self):
        return {
            "enabled": self.enabled,
            "baseline_tier": self.baseline_tier,
            "derive_savings": self.derive_savings,
            "default_divergence": self.default_divergence,
            "risk_budget": self.risk_budget,
            "blast_radius": dict(self.blast_radius),
            "cost": self.cost.to_dict(),
        }

    @classmethod
    def from_dict(cls, values):
        if not isinstance(values, dict):
            raise ValueError("LedgerConfig requires a mapping")
        known = {item.name for item in fields(cls)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"Unknown LedgerConfig fields: {sorted(unknown)}")
        return cls(**values)

    def to_json(self):
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_json(cls, payload):
        return cls.from_dict(json.loads(payload))

    @classmethod
    def from_env(cls, environ=None):
        """Build a config from MEMT_LEDGER_* variables, leaving the rest default."""
        env = os.environ if environ is None else environ
        values = {}
        if "MEMT_LEDGER_ENABLED" in env:
            values["enabled"] = _parse_bool(env["MEMT_LEDGER_ENABLED"], "MEMT_LEDGER_ENABLED")
        if "MEMT_LEDGER_BASELINE_TIER" in env:
            values["baseline_tier"] = env["MEMT_LEDGER_BASELINE_TIER"].strip()
        if "MEMT_LEDGER_DERIVE_SAVINGS" in env:
            values["derive_savings"] = _parse_bool(
                env["MEMT_LEDGER_DERIVE_SAVINGS"], "MEMT_LEDGER_DERIVE_SAVINGS"
            )
        if "MEMT_LEDGER_DIVERGENCE" in env:
            values["default_divergence"] = float(env["MEMT_LEDGER_DIVERGENCE"])
        if "MEMT_LEDGER_RISK_BUDGET" in env:
            values["risk_budget"] = float(env["MEMT_LEDGER_RISK_BUDGET"])
        return cls(**values) if values else cls()


def _validate_blast_radius(values):
    if not isinstance(values, dict):
        raise ValueError("blast_radius must be a dict")
    unknown = set(values) - set(TIER_NAMES)
    if unknown:
        raise ValueError(f"Unknown blast_radius tiers: {sorted(unknown)}")
    clean = {}
    for name in TIER_NAMES:
        value = values.get(name, 0.0)
        if not isinstance(value, (int, float)) or not 0 <= value <= 1:
            raise ValueError(f"blast_radius[{name!r}] must be within [0, 1]")
        clean[name] = float(value)
    return clean


def ledger_config(value):
    if value is None:
        return LedgerConfig()
    if isinstance(value, LedgerConfig):
        return value
    if isinstance(value, dict):
        return LedgerConfig.from_dict(value)
    raise ValueError("config must be a LedgerConfig or a mapping")
