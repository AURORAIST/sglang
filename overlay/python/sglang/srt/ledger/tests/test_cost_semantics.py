"""Regression tests for the cost-model semantics frozen after the review.

Each test pins one conclusion that was previously wrong: a second pricing
entry, a fixed avoidable ratio, a blended per-token rate, idle time billed as
waiting, batch cost pushed onto the one tenant that had a session, and KV space
missing from the priced vector.
"""

from sglang.srt.ledger.cost.ledger import ResourceLedger
from sglang.srt.ledger.cost.recompute import RecomputeCostTracker
from sglang.srt.ledger.cost.space import SpaceCostTracker
from sglang.srt.ledger.cost.time import TimeCostTracker
from sglang.srt.ledger.events.schema import RecomputeReason, ResourceLifecycle
from sglang.srt.ledger.models.unified import UnifiedCostModel

MIB = 1024 * 1024
GIB = 1024 * MIB


def test_one_pricing_entry():
    model = UnifiedCostModel()
    assert not hasattr(model, "calculate_score")
    assert not hasattr(model, "net_cost")

    recompute = RecomputeCostTracker(0)
    recompute.record_recompute(8192, session_id="s", reason=RecomputeReason.EVICTION)
    summary = {"recompute": recompute.get_summary()}
    priced = model.priced_vector(summary)
    assert priced["recompute_tokens"] == 8192 * model.unit_prices["recompute_tokens"]


def test_avoidable_comes_from_events():
    expected = {
        None: (0, 100),
        RecomputeReason.COLD_PREFILL: (0, 0),
        RecomputeReason.NEW_TOKENS: (0, 0),
        RecomputeReason.EVICTION: (100, 0),
        # A version change makes the old rows unusable: rebuilding is required.
        RecomputeReason.VERSION_MISMATCH: (0, 0),
        RecomputeReason.SHADOW_SPECULATIVE: (100, 0),
    }
    for reason, (avoidable, unknown) in expected.items():
        tracker = RecomputeCostTracker(0)
        tracker.record_recompute(100, session_id="s", reason=reason)
        summary = tracker.get_summary()
        assert summary["avoidable_recompute_tokens"] == avoidable
        assert summary["unknown_recompute_tokens"] == unknown

    mixed = RecomputeCostTracker(0)
    for reason in expected:
        mixed.record_recompute(100, session_id="s", reason=reason)
    summary = mixed.get_summary()
    # Unknown is excluded from the denominator instead of being called avoidable.
    assert summary["avoidable_ratio"] == 200 / 500


def _cache_saving(with_unrelated_decode):
    ledger = ResourceLedger(0)
    ledger.compute.record_forward(
        100_000_000,
        prefill_tokens=1000,
        mode="prefill",
        sessions=[("A", 1000, 0)],
    )
    for _ in range(1000):
        ledger.cache.record_lookup(True, 1, session_id="A")
    if with_unrelated_decode:
        ledger.compute.record_forward(
            100_000_000,
            decode_tokens=1,
            mode="decode",
            sessions=[("OTHER", 0, 1)],
        )
    return ledger.get_summary()["cache"]


def test_cache_saving_uses_prefill_rate():
    before = _cache_saving(False)
    after = _cache_saving(True)
    assert before["avoided_recompute_ms"] == after["avoided_recompute_ms"] == 100.0

    unknown = ResourceLedger(0)
    for _ in range(10):
        unknown.cache.record_lookup(True, 1, session_id="A")
    cache = unknown.get_summary()["cache"]
    assert cache["avoided_recompute_ms"] is None
    assert cache["saving_status"] == "unknown"


def test_idle_interval_is_cadence_not_wait():
    tracker = TimeCostTracker(0)
    tracker.record_cadence(1_000_000_000)
    tracker.record_cadence(61_000_000_000)
    summary = tracker.get_summary()
    assert summary["decode_cadence_ms"] == 60_000.0
    assert summary["total_wait_ms"] == 0.0


def test_control_work_is_not_billed_as_waiting():
    tracker = TimeCostTracker(0)
    tracker.record_publish("s", {"publish": 30.0, "admit": 2.0})
    tracker.record_stage("queue_wait", 5_000_000, session_id="s")
    summary = tracker.get_summary()

    # The publish interval is already priced by CL4; billing it as waiting too
    # would charge the same 30 ms twice.
    assert summary["total_wait_ms"] == 5.0
    assert summary["control_ms"] == 32.0
    session = tracker.session_summary()["s"]
    assert session["time_wait_ms"] == 5.0
    assert session["control_ms"] == 32.0


def test_reason_uses_enum_values():
    tracker = RecomputeCostTracker(0)
    tracker.record_recompute(100, session_id="s", reason="eviction_miss")
    assert tracker.get_summary()["by_reason"] == {"eviction_miss": 100}

    # The deployed call site still says "eviction"; that label is the enum value
    # with the suffix dropped, so it must classify, not fall into unknown.
    alias = RecomputeCostTracker(0)
    alias.record_recompute(100, session_id="s", reason="eviction")
    summary = alias.get_summary()
    assert summary["by_reason"] == {"eviction_miss": 100}
    assert summary["avoidable_recompute_tokens"] == 100
    assert summary["avoidable_basis"] == "potential"

    # A label with no enum behind it is reported as unknown, with a warning.
    typo = RecomputeCostTracker(0)
    typo.record_recompute(100, session_id="s", reason="evicted")
    assert typo.get_summary()["unknown_recompute_tokens"] == 100


def test_mixed_batch_keeps_unattributed_share():
    model = UnifiedCostModel()
    ledger = ResourceLedger(0)
    ledger.compute.record_forward(
        100_000_000,
        prefill_tokens=100,
        mode="prefill",
        sessions=[("A", 10, 0), (None, 90, 0)],
    )
    compute = ledger.compute.get_summary()
    assert compute["attributed_compute_ms"] == 10.0
    assert compute["unattributed_compute_ms"] == 90.0

    attribution = model.summarize(ledger.get_summary())["attribution"]
    assert attribution["balanced"]


def test_kv_and_mamba_are_priced():
    model = UnifiedCostModel()
    summary = {
        "space": {
            "kv_allocated": {"byte_s": GIB},
            "mamba_allocated": {"byte_s": GIB},
        }
    }
    priced = model.priced_vector(summary)
    assert priced["kv_byte_s"] > 0
    assert priced["mamba_byte_s"] > 0
    assert model.total_cost(summary) > 0


def test_lifecycle_byte_seconds_accumulate():
    tracker = SpaceCostTracker(0)
    tracker.update_lifecycle(ResourceLifecycle.ACTIVE, GIB, timestamp_ns=1_000_000_000)
    tracker.update_lifecycle(
        ResourceLifecycle.SHADOW_READY, MIB, timestamp_ns=1_000_000_000
    )
    # An unmeasurable state is skipped, not booked as zero bytes.
    tracker.update_lifecycle(ResourceLifecycle.PENDING_PUBLISH, None, timestamp_ns=0)
    tracker.flush(timestamp_ns=2_000_000_000)

    lifecycle = tracker.get_summary()["lifecycle"]
    assert lifecycle["active"]["mib_s"] == 1024.0
    assert lifecycle["active"]["seconds"] == 1.0
    assert lifecycle["active"]["observed"] is True
    assert lifecycle["shadow_ready"]["mib_s"] == 1.0
    # Never sampled is reported as unobserved, not as a state that cost zero.
    assert lifecycle["pending"]["observed"] is False
    assert lifecycle["pending"]["samples"] == 0
    assert lifecycle["pending"]["last_resident_bytes"] == 0
    assert lifecycle["pending"]["mib_s"] == 0.0


def test_lifecycle_carries_last_value_forward():
    tracker = SpaceCostTracker(0)
    tracker.update_lifecycle(ResourceLifecycle.INVALID, MIB, timestamp_ns=1_000_000_000)
    # The state cannot be measured for nine seconds; when it is seen again the
    # interval is booked at the last known value, and the summary says so.
    tracker.flush(timestamp_ns=10_000_000_000)
    lifecycle = tracker.get_summary()
    assert lifecycle["lifecycle_method"] == "last_value_carried_forward"
    assert lifecycle["lifecycle"]["invalid"]["mib_s"] == 9.0
    assert lifecycle["lifecycle"]["invalid"]["seconds"] == 9.0
