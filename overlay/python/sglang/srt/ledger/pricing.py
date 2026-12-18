"""The one price list used by every priced view.

Records carry physical quantities - tokens, bytes, byte-seconds, milliseconds.
A price is applied when a view is read, so changing a unit price re-prices the
same recorded history instead of requiring a re-run.

Prices are relative, not currency. The numbers come from the unified cost model
(CL5); keeping them in one mapping is what lets the system summary, the tenant
rollup and the conversation view agree on what a unit costs.
"""

from __future__ import annotations

MIB = 1024 * 1024

# Per-unit prices. Names are quantities, not domains: a reader multiplies a
# recorded quantity by its price and gets one comparable number.
UNIT_PRICES: dict[str, float] = {
    # GPU compute and the tokens it processed.
    "compute_ms": 1.0,
    # Recomputing a prefix that should have been resident.
    "recompute_tokens": 0.05,
    # Waiting: a request was ready but not served.
    "time_wait_ms": 1.0,
    # Control actions (admission, publish, KV reset).
    "update_ms": 5.0,
    # Transfers. A migration millisecond also occupies the host link.
    "migration_ms": 10.0,
    # Residency, byte-seconds, by where the bytes live.
    "hbm_byte_s": 1e-9,
    "kv_byte_s": 1e-9,
    "mamba_byte_s": 1e-9,
    "shadow_kv_byte_s": 1e-9,
    "shadow_ready_byte_s": 1e-9,
    "dram_byte_s": 1e-10,
    # Scoped views price a reused token as the recompute it avoided. It is a
    # counterfactual, so readers report it separately from actual cost.
    "reused_tokens": 0.05,
}


def price(quantity: str, value: float, prices: dict[str, float] | None = None) -> float:
    """Price one recorded quantity. Unknown quantities are free, not guessed."""
    table = UNIT_PRICES if prices is None else prices
    unit = table.get(quantity, 0.0)
    return float(unit) * float(value)


def price_quantities(quantities: dict, prices: dict[str, float] | None = None) -> float:
    """Price a mapping of quantity name to measured value."""
    return sum(price(name, value, prices) for name, value in quantities.items())


def priced_breakdown(
    quantities: dict, prices: dict[str, float] | None = None
) -> dict[str, float]:
    """Per-quantity prices, so a total can be explained by its parts."""
    return {
        name: price(name, value, prices)
        for name, value in quantities.items()
        if price(name, value, prices)
    }
