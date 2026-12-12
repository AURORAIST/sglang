"""Ledger event model.

An event is an immutable record of one accounting unit: a read, a write, a
migration between tiers, or an eviction. Costs are computed from the cost model
(see cost.py) before the event is created, so an event is self-describing and
can be replayed offline without the original hyperparameters.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, fields
from enum import Enum


class Tier(str, Enum):
    """Storage tiers ordered from cheapest-write to most-expensive-write."""

    KV = "kv"
    # MemT matrix memory: written once per committed turn, then read without
    # re-injecting context. It sits between KV (session-local) and retrieval.
    MATRIX = "matrix"
    RETRIEVAL = "retrieval"
    LORA = "lora"
    BASE = "base"


class Action(str, Enum):
    READ = "read"
    WRITE = "write"
    # A candidate promoted to published memory: one write at the target tier.
    PROMOTE = "promote"
    MIGRATE = "migrate"
    EVICT = "evict"


TIER_NAMES = tuple(item.value for item in Tier)
ACTION_NAMES = tuple(item.value for item in Action)


def tier_name(value):
    """Normalise a Tier or a tier string to its canonical string name."""
    if isinstance(value, Tier):
        return value.value
    if isinstance(value, str):
        if value not in TIER_NAMES:
            raise ValueError(f"Unknown tier: {value!r}; expected one of {TIER_NAMES}")
        return value
    raise ValueError(f"tier must be a Tier or a string, got {type(value).__name__}")


def action_name(value):
    if isinstance(value, Action):
        return value.value
    if isinstance(value, str):
        if value not in ACTION_NAMES:
            raise ValueError(f"Unknown action: {value!r}; expected one of {ACTION_NAMES}")
        return value
    raise ValueError(f"action must be an Action or a string, got {type(value).__name__}")


@dataclass
class LedgerEvent:
    ts: float
    tenant_id: str
    partition_id: str
    action: str
    tier: str
    cost: float
    saving: float = 0.0
    units: float = 1.0
    memory_id: str | None = None
    from_tier: str | None = None
    policy_id: str | None = None
    policy_params: dict = field(default_factory=dict)
    risk_level: float = 0.0
    violates_risk_budget: bool = False

    def __post_init__(self):
        if not isinstance(self.tenant_id, str) or not self.tenant_id:
            raise ValueError("tenant_id must be a non-empty string")
        if not isinstance(self.partition_id, str) or not self.partition_id:
            raise ValueError("partition_id must be a non-empty string")
        if not isinstance(self.ts, (int, float)):
            raise ValueError("ts must be a number")
        if not isinstance(self.cost, (int, float)) or self.cost < 0:
            raise ValueError("cost must be a non-negative number")
        if not isinstance(self.units, (int, float)) or self.units <= 0:
            raise ValueError("units must be a positive number")
        if not isinstance(self.policy_params, dict):
            raise ValueError("policy_params must be a dict")
        # Normalise enums so every event carries plain strings.
        self.action = action_name(self.action)
        self.tier = tier_name(self.tier)
        if self.from_tier is not None:
            self.from_tier = tier_name(self.from_tier)

    def to_dict(self):
        return {item.name: getattr(self, item.name) for item in fields(self)}

    @classmethod
    def from_dict(cls, values):
        if not isinstance(values, dict):
            raise ValueError("LedgerEvent requires a mapping")
        known = {item.name for item in fields(cls)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"Unknown LedgerEvent fields: {sorted(unknown)}")
        return cls(**values)

    def touched_tiers(self):
        """Tiers whose cost this event contributes to."""
        if self.from_tier is not None:
            return (self.from_tier, self.tier)
        return (self.tier,)


def now():
    return time.time()
