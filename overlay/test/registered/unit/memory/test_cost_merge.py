"""Merging per-rank cost models must add quantities, never derived rates.

One rank can leave a measurement unknown (no prefill on that rank, an
unmeasured lifecycle state), so the merge has to tolerate ``None`` and rebuild
ratios from the summed primitives instead of adding them rank by rank.
"""

from sglang.srt.ledger.cost.ledger import ResourceLedger
from sglang.srt.ledger.events.schema import RecomputeReason
from sglang.srt.ledger.models.unified import UnifiedCostModel
from sglang.srt.memory.ledger.stats import Stats
merge_stats = Stats.merge_stats


def _payload(with_prefill):
    model = UnifiedCostModel()
    ledger = ResourceLedger(0)
    if with_prefill:
        ledger.compute.record_forward(
            100_000_000, prefill_tokens=1000, mode="prefill", sessions=[("A", 1000, 0)]
        )
        ledger.recompute.record_recompute(
            100, session_id="A", reason=RecomputeReason.EVICTION
        )
        ledger.cache.record_lookup(True, 500, session_id="A")
    else:
        # This rank saw decode only: the prefill rate and the cache saving are
        # unknown, so those fields are None rather than a guess.
        ledger.compute.record_forward(
            50_000_000, decode_tokens=1, mode="decode", sessions=[("A", 0, 1)]
        )
        ledger.recompute.record_recompute(100, session_id="A")
        ledger.cache.record_lookup(True, 500, session_id="A")
    return {
        "sessions": {},
        "tenants": {},
        "ledger": False,
        "tp_size": 2,
        "cost_model": model.summarize(ledger.get_summary(), tenant_of={"A": "t"}),
    }


def test_merge_sums_quantities_and_rebuilds_rates():
    merged = merge_stats([_payload(True), _payload(False)])["cost_model"]
    vector = merged["vector"]

    assert vector["recompute_tokens"] == 200
    assert vector["avoidable_recompute_tokens"] == 100
    assert vector["unknown_recompute_tokens"] == 100
    # 100 avoidable out of 100 classified, not 2x a per-rank ratio.
    assert vector["avoidable_ratio"] == 1.0
    assert merged["avoidable"]["ratio"] == 1.0
    # 100 ms of prefill over 1000 tokens from the rank that measured it.
    assert vector["ms_per_1k_prefill_tokens"] == 100.0

    assert merged["total_cost"] == sum(merged["priced"].values())
    assert merged["attribution"]["balanced"] is True
    assert merged["by_tenant"]["t"]["total_cost"] == merged["total_cost"]
