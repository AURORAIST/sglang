"""Unified cost model for memory placement.

Costs are expressed in abstract units (GPU-seconds by convention); only ratios
matter for accounting. Two structural facts drive the model:

* a write is a one-off capital expense per tier (``write_cost``);
* a read is a recurring rent per tier (``read_cost``), and retrieval reads carry
  an extra context-token tax because the memory has to be re-injected into the
  prompt on every request.

That split is what makes the ledger a rent-vs-buy account: retrieval is paid per
read, LoRA is paid once and then read almost for free.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields

from .events import TIER_NAMES, Action, action_name, tier_name

# Illustrative defaults in GPU-seconds. Override per deployment.
# KV is nearly free to write (a prefill) and free to read on a hit.
# Matrix memory costs one commit to write and is free to read, because the state
# is resident instead of being re-injected into the prompt.
# Retrieval is cheap to write but pays an ANN + context tax per read.
# LoRA is expensive to train but cheap to read.
# Base is a global offline retrain and is never an online action.
DEFAULT_WRITE_COST = {
    "kv": 0.0,
    "matrix": 1.0,
    "retrieval": 1.0,
    "lora": 1000.0,
    "base": 1_000_000.0,
}
DEFAULT_READ_COST = {
    "kv": 0.0,
    "matrix": 0.0,
    "retrieval": 10.0,
    "lora": 0.5,
    "base": 0.0,
}


@dataclass
class CostParams:
    """Per-tier hyperparameters of the accounting model."""

    write_cost: dict = field(default_factory=lambda: dict(DEFAULT_WRITE_COST))
    read_cost: dict = field(default_factory=lambda: dict(DEFAULT_READ_COST))

    def __post_init__(self):
        self.write_cost = _validate_cost_map(self.write_cost, "write_cost")
        self.read_cost = _validate_cost_map(self.read_cost, "read_cost")

    @classmethod
    def from_token_rates(
        cls,
        *,
        token_cost,
        context_tokens,
        ann_cost=0.0,
        lora_overhead=0.0,
        write_cost=None,
    ):
        """Derive read costs from the token model.

        ``read_cost["retrieval"] = ann_cost + token_cost * context_tokens`` is the
        context-injection tax; ``read_cost["lora"] = lora_overhead`` is the fusion
        overhead. Write costs stay explicit.
        """
        if token_cost < 0 or ann_cost < 0 or lora_overhead < 0:
            raise ValueError("token rates must be non-negative")
        if context_tokens < 0:
            raise ValueError("context_tokens must be non-negative")
        read_cost = dict(DEFAULT_READ_COST)
        read_cost["retrieval"] = ann_cost + token_cost * context_tokens
        read_cost["lora"] = lora_overhead
        return cls(write_cost=dict(write_cost or DEFAULT_WRITE_COST), read_cost=read_cost)

    def to_dict(self):
        return {item.name: getattr(self, item.name) for item in fields(self)}

    @classmethod
    def from_dict(cls, values):
        if not isinstance(values, dict):
            raise ValueError("CostParams requires a mapping")
        known = {item.name for item in fields(cls)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"Unknown CostParams fields: {sorted(unknown)}")
        return cls(**values)


def _validate_cost_map(values, label):
    if not isinstance(values, dict):
        raise ValueError(f"{label} must be a dict")
    unknown = set(values) - set(TIER_NAMES)
    if unknown:
        raise ValueError(f"Unknown {label} tiers: {sorted(unknown)}")
    missing = set(TIER_NAMES) - set(values)
    if missing:
        raise ValueError(f"Missing {label} tiers: {sorted(missing)}")
    clean = {}
    for name, value in values.items():
        if not isinstance(value, (int, float)) or value < 0:
            raise ValueError(f"{label}[{name!r}] must be a non-negative number")
        clean[name] = float(value)
    return clean


def operation_cost(params, tier, action, units=1):
    """Cost of a single logical operation on one tier."""
    name = tier_name(tier)
    verb = action_name(action)
    if not isinstance(units, (int, float)) or units <= 0:
        raise ValueError("units must be a positive number")
    if verb == Action.READ.value:
        return params.read_cost[name] * units
    if verb in (Action.WRITE.value, Action.PROMOTE.value):
        # Promotion is the one-off write that makes a candidate readable.
        return params.write_cost[name] * units
    if verb == Action.EVICT.value:
        # Evictions are bookkeeping only: deleting costs nothing.
        return 0.0
    raise ValueError(f"Use migration_cost for action {verb!r}")


def migration_cost(params, from_tier, to_tier, units=1):
    """Cost of moving a partition between tiers: export from source, cold-start at target."""
    source = tier_name(from_tier)
    target = tier_name(to_tier)
    if source == target:
        return 0.0
    if not isinstance(units, (int, float)) or units <= 0:
        raise ValueError("units must be a positive number")
    return (params.read_cost[source] + params.write_cost[target]) * units


def baseline_saving(params, tier, action, units, baseline_tier):
    """Cost avoided versus the baseline placement.

    Positive means the chosen tier is cheaper than the baseline for this
    operation; negative means it costs more and must be repaid by later reads.
    Only read, write and promote are comparable; migrations and evictions
    return zero.
    """
    verb = action_name(action)
    if verb not in (Action.READ.value, Action.WRITE.value, Action.PROMOTE.value):
        return 0.0
    actual = operation_cost(params, tier, verb, units)
    baseline = operation_cost(params, baseline_tier, verb, units)
    return baseline - actual
