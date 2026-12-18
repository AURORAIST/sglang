"""Caller-level checks for shadow accounting and window observation.

These pin the wiring the pure model depends on: a free slot costs nothing, a
crowded slot is priced by its best incumbent, displacement only takes settled
slots, and the warm coefficient is read back from measurement.
"""

import types

from sglang.srt.memory.runtime.config import ShadowKVConfig
from sglang.srt.memory.shadow_kv import MIN_WINDOW_SAMPLES, ShadowKV, WINDOW_EWMA_ALPHA


class _FakeCache:
    def __init__(self):
        self.shadow_slots = {}
        self.shadow_prefixes = {}
        self.on_slot_restored = None

    def discard_shadow_slot(self, session):
        self.shadow_slots.pop(session, None)


class _FakeMemory:
    def __init__(self):
        self.scheduler = types.SimpleNamespace(cost_tracker=None)
        self.retain_kv = True
        self.runtime = types.SimpleNamespace(kv_sessions=set())
        self.pending_commit = set()
        self.publishing = set()
        self.invalidation_pending = set()
        self.published = {}
        self._cache = _FakeCache()

    def _streaming_cache(self):
        return self._cache


def _kv(**config):
    return ShadowKV(_FakeMemory(), ShadowKVConfig(**config))


def test_free_slot_has_no_opportunity_cost():
    kv = _kv(max_slots=2)
    assert kv._slot_price("a") == 0.0


def test_crowded_slot_is_priced_by_best_incumbent():
    kv = _kv(max_slots=1)
    kv.memory._cache.shadow_slots["b"] = object()
    kv.slot_gain["b"] = 120.0
    assert kv._slot_price("a") == 120.0
    # The occupant itself is not displacing anyone, so it pays nothing.
    assert kv._slot_price("b") == 0.0


def test_displacement_only_takes_settled_slots():
    kv = _kv(max_slots=1)
    kv.inflight["c"] = "memt|c|shadow|n"
    decision = types.SimpleNamespace(net_ms=500.0)
    assert kv._displacement_victim("a", decision) is None

    kv.memory._cache.shadow_slots["b"] = object()
    kv.slot_gain["b"] = 100.0
    kv.memory._cache.shadow_slots["d"] = object()
    kv.slot_gain["d"] = 40.0
    assert kv._displacement_victim("a", decision) == "d"


def test_displace_records_and_bills_the_victim():
    kv = _kv(max_slots=1)
    kv.memory._cache.shadow_slots["b"] = object()
    kv.slot_gain["b"] = 50.0
    kv.warm_ms["b"] = 300.0
    decision = types.SimpleNamespace(net_ms=200.0)

    kv._displace("b", "a", decision)

    assert "b" not in kv.memory._cache.shadow_slots
    assert "b" not in kv.slot_gain
    assert "b" not in kv.warm_ms
    assert kv.wasted_gpu_ms == 300.0
    assert kv.displaced[-1]["victim"] == "b"
    assert kv.displaced[-1]["gainer"] == "a"


def test_warm_scale_reads_back_measurement():
    kv = _kv()
    assert kv._warm_scale() == 1.0
    kv.warm_samples = 1
    kv.warm_predicted_ms = 292.0
    kv.warm_measured_ms = 423.0
    assert abs(kv._warm_scale() - 423.0 / 292.0) < 1e-3


def test_observed_window_is_ewma_of_publish_gap():
    kv = _kv(observe_window=True)
    kv._published_at["s"] = __import__("time").monotonic() - 0.5
    kv._observe_window("s")
    first = kv.observed_window_ms["s"]
    assert 400.0 < first < 600.0

    kv._published_at["s"] = __import__("time").monotonic() - 0.1
    kv._observe_window("s")
    second = kv.observed_window_ms["s"]
    assert second < first
    assert abs(second - (WINDOW_EWMA_ALPHA * 100 + (1 - WINDOW_EWMA_ALPHA) * first)) < 1.0


def test_budget_charges_actual_warm_not_the_prediction():
    """A preempted warm-up must not keep the predicted charge on the budget.

    The 8k E5 run charged 292 ms for attempts that ran 87 ms, so the per-second
    budget stayed exhausted and rejected later candidates with "gpu_budget".
    """
    kv = _kv(gpu_budget_ms_per_s=500.0)
    kv._spent.append([__import__("time").monotonic(), 292.0, "rid-1"])
    assert kv._gpu_remaining() == 208.0

    kv._settle_spend("rid-1", 87.0)
    assert kv._gpu_remaining() == 413.0


def test_dropped_warm_refunds_the_budget():
    kv = _kv(gpu_budget_ms_per_s=500.0)
    kv._spent.append([__import__("time").monotonic(), 292.0, "rid-2"])
    kv._drop_spend("rid-2")
    assert kv._gpu_remaining() == 500.0


def test_append_only_commit_keeps_the_lineage():
    """Only a rewrite invalidates; an append keeps the warmed prefix valid."""
    kv = _kv()
    kv._lineage_tokens["s"] = 8192
    kv.memory._cache.shadow_slots["s"] = object()

    kv.before_native_prepare(
        types.SimpleNamespace(session="s", operation="commit", length=9000)
    )
    assert kv._lineage_tokens["s"] == 8192
    assert "s" in kv.memory._cache.shadow_slots

    # A shorter candidate rewrote the prefix: the rows can no longer represent it.
    kv.before_native_prepare(
        types.SimpleNamespace(session="s", operation="commit", length=4096)
    )
    assert "s" not in kv._lineage_tokens
    assert "s" not in kv.memory._cache.shadow_slots


def test_expected_reuses_grows_with_lineage_reads():
    """The horizon comes from reads this lineage already served."""
    kv = _kv()
    assert kv._expected_reuses("s") == 1.0

    kv._promoted.add("s")
    kv.on_slot_used("s", avoided_full_prefill=True)
    assert kv._expected_reuses("s") == 1.0
    kv.on_slot_used("s", avoided_full_prefill=False)
    kv.on_slot_used("s", avoided_full_prefill=False)
    assert kv._expected_reuses("s") == 1.0
    kv.on_slot_used("s", avoided_full_prefill=True)
    kv.on_slot_used("s", avoided_full_prefill=True)
    assert kv._expected_reuses("s") == 3.0


def test_window_gate_uses_widest_gap_and_needs_samples():
    """One idle span that fits the warm-up proves a warm-up can finish."""
    kv = _kv(observe_window=True, sim_reuse=1.0)
    kv._prefix_len = lambda session: 8192
    kv._estimate["s"] = (291.635, 195.789)
    kv._published_at["s"] = __import__("time").monotonic() - 0.4

    # One sample is not evidence yet: the prior keeps the gate open.
    kv._observe_window("s")
    assert kv.window_samples["s"] == 1
    assert kv._decide("s").p_complete == 1.0

    # A second span that covers the warm-up makes completion certain even if the
    # smoothed mean sits lower.
    kv._published_at["s"] = __import__("time").monotonic() - 0.4
    kv._observe_window("s")
    assert kv.observed_window_max_ms["s"] >= 300.0
    assert kv._decide("s").p_complete == 1.0


def test_window_gate_shuts_when_the_client_returns_before_the_warm():
    """A foreground submit retires the warm-up, so a shorter gap is a hard no."""
    kv = _kv(observe_window=True, sim_reuse=1.0)
    kv._prefix_len = lambda session: 8192
    kv._estimate["s"] = (291.635, 195.789)
    for _ in range(MIN_WINDOW_SAMPLES):
        kv._published_at["s"] = __import__("time").monotonic() - 0.05
        kv._observe_window("s")

    decision = kv._decide("s")
    assert decision.p_complete == 0.0
    assert not decision.admit
    assert decision.reason == "impossible_window"

