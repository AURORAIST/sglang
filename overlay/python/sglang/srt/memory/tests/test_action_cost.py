import pytest

from sglang.srt.memory.ledger.cost import ActionCost


def test_action_cost_accumulates_observed_wall_time():
    cost = ActionCost({"d": 0.01}, alpha=0.2, clip=0.25)
    cost.observe("d", 0.02)
    cost.observe("d", 0.03)

    snapshot = cost.snapshot()
    assert snapshot["observed"]["d"] == 2
    assert snapshot["observed_seconds"]["d"] == 0.05


def test_action_key_resolves_legacy_and_measured_paths():
    from sglang.srt.memory.ledger.cost import (
        COMMIT,
        EAGER,
        GRAPH,
        MIXED,
        PUBLISH,
        QUERY,
        RESTORE,
        WRITEBACK,
        ActionKey,
    )

    cost = ActionCost(
        {
            "c0": 0.01,
            "c1": 0.02,
            "p0": 0.03,
            "p1": 0.04,
            "mixed": 0.05,
            "cp": 0.06,
            "m0": 0.07,
            "m1": 0.08,
            "commit_graph": 0.001,
            "query_eager": 0.002,
        },
        short_tokens=64,
    )
    assert cost.key_for(ActionKey.batch(COMMIT, tokens=64)) == "c0"
    assert cost.key_for(ActionKey.batch(COMMIT, tokens=65)) == "c1"
    assert cost.key_for(ActionKey.batch(QUERY, tokens=64)) == "p0"
    assert cost.key_for(ActionKey.batch(QUERY, tokens=65)) == "p1"
    assert cost.key_for(ActionKey.batch(MIXED, tokens=512)) == "mixed"
    assert cost.key_for(ActionKey(PUBLISH)) == "cp"
    assert cost.key_for(ActionKey(WRITEBACK)) == "m0"
    assert cost.key_for(ActionKey(RESTORE)) == "m1"
    assert cost.key_for(ActionKey.batch(COMMIT, path=GRAPH)) == "commit_graph"
    assert cost.key_for(ActionKey.batch(QUERY, path=EAGER)) == "query_eager"
    assert cost.predict(ActionKey.batch(COMMIT, path=GRAPH)) == 0.001


def test_canonical_decode_observation_feeds_width_and_aggregate():
    from sglang.srt.memory.ledger.cost import ActionKey

    cost = ActionCost({"d": 0.01, "d2": 0.02}, alpha=1.0, clip=10.0)
    cost.observe(ActionKey.decode(2), 0.03)
    assert cost.observed["d"] == 1
    assert cost.observed["d2"] == 1
    assert cost.observed_seconds["d"] == 0.03
    assert cost.observed_seconds["d2"] == 0.03
    assert cost.predict_decode(2) == 0.03
    assert cost.predict_decode(4) == 0.03


def test_adaptive_gain_accelerates_a_persistent_regime_change():
    fixed = ActionCost({"c1": 0.1}, alpha=0.2, clip=0.25, adaptive=False)
    adaptive = ActionCost({"c1": 0.1}, alpha=0.2, clip=0.25)
    for _ in range(4):
        fixed.observe("c1", 0.2)
        adaptive.observe("c1", 0.2)
    assert adaptive.predict("c1") > fixed.predict("c1")
    stats = adaptive.snapshot()["calibration"]
    assert stats["keys"]["c1"]["last_gain"] > adaptive.alpha
    assert stats["keys"]["c1"]["change_streak"] >= adaptive.change_samples


def test_noisy_residuals_damp_gain_without_change_spike():
    cost = ActionCost({"p1": 0.1}, alpha=0.2, clip=0.25, noise_target=0.1)
    for observed in (0.12, 0.08, 0.12, 0.08, 0.12):
        cost.observe("p1", observed)
    stats = cost.snapshot()["calibration"]["keys"]["p1"]
    assert stats["last_gain"] < cost.alpha
    assert stats["samples"] == 5


def test_single_outlier_is_clipped_and_normal_sample_stays_stable():
    cost = ActionCost({"d": 0.01}, alpha=0.2, clip=0.25)
    cost.observe("d", 10.0)
    assert cost.predict("d") == pytest.approx(0.0105)
    cost.observe("d", 0.01)
    assert cost.predict("d") == pytest.approx(0.010475)
