import pytest

from memledger_lab.calibration.cost_model import (
    CostModel,
    compare,
    fit_affine,
    from_measurements,
    validate,
)


def test_perfect_affine_fit_is_recovered():
    xs = [1024, 2048, 4096, 8192]
    ys = [5.0 + 0.04 * x for x in xs]
    fit = fit_affine(xs, ys)
    assert fit.slope == pytest.approx(0.04)
    assert fit.intercept == pytest.approx(5.0)
    assert fit.r2 == pytest.approx(1.0)
    assert fit.mape == pytest.approx(0.0, abs=1e-12)
    assert validate(fit, name="prefill") == []


def test_noise_reduces_the_fit_quality():
    xs = [1024, 2048, 4096, 8192]
    ys = [5.0 + 0.04 * x for x in xs]
    ys[2] *= 1.5
    fit = fit_affine(xs, ys)
    assert fit.r2 < 0.98
    assert validate(fit, name="prefill")


def test_a_single_point_has_no_identifiable_slope():
    with pytest.raises(ValueError, match="at least two points"):
        fit_affine([1], [1])
    with pytest.raises(ValueError, match="one x value"):
        fit_affine([2, 2], [1, 3])


def test_cost_model_rejects_negative_rates():
    with pytest.raises(ValueError, match="must be non-negative"):
        CostModel(commit_ms_per_token=-1.0)


def test_predictions_compose_the_two_terms():
    model = CostModel(
        prefill_base_ms=2.0, prefill_ms_per_token=0.01, h2d_ms_per_mib=0.5
    )
    assert model.prefill_ms(1000) == pytest.approx(12.0)
    assert model.migration_ms(4 * 1024 * 1024) == pytest.approx(2.0)


def test_roundtrip_keeps_every_coefficient():
    model = CostModel(commit_ms_per_token=0.07)
    restored = CostModel.from_dict(model.to_dict())
    assert restored == model
    with pytest.raises(ValueError, match="Unknown CostModel"):
        CostModel.from_dict({"nope": 1})


def test_scaled_multiplies_rates_and_keeps_provenance():
    model = CostModel(commit_ms_per_token=0.05)
    scaled = model.scaled(2.0)
    assert scaled.commit_ms_per_token == pytest.approx(0.1)
    assert scaled.provenance.endswith("x2")


def test_measurements_produce_a_model_and_its_problems():
    prefill = {
        "rows": [
            {"tokens": 1024, "query_ms": 46.0, "commit_ms": 65.0},
            {"tokens": 2048, "query_ms": 87.0, "commit_ms": 125.0},
            {"tokens": 4096, "query_ms": 169.0, "commit_ms": 245.0},
        ]
    }
    migration = {
        "rows": [
            {"pinned": True, "chunks": 1, "h2d_ms": 2.4, "d2h_ms": 2.4},
            {"pinned": False, "chunks": 1, "h2d_ms": 9.0, "d2h_ms": 9.0},
        ]
    }
    session_bytes = 40 * 1024 * 1024
    model, problems = from_measurements(
        prefill, migration, session_bytes=session_bytes, strict=False
    )
    assert problems == []
    assert model.commit_ms_per_token == pytest.approx(0.0587, rel=0.02)
    assert model.h2d_ms_per_mib == pytest.approx(2.4 / 40.0)
    assert model.provenance == "measured"
    reference = CostModel()
    ratios = {row["coefficient"]: row["ratio"] for row in compare(reference, model)}
    assert ratios["h2d_ms_per_mib"] == pytest.approx(1.04, rel=0.02)


def test_strict_mode_rejects_a_bad_fit():
    prefill = {
        "rows": [
            {"tokens": 1024, "query_ms": 10.0, "commit_ms": 10.0},
            {"tokens": 2048, "query_ms": 900.0, "commit_ms": 10.0},
            {"tokens": 4096, "query_ms": 12.0, "commit_ms": 10.0},
        ]
    }
    migration = {"rows": [{"pinned": True, "chunks": 1, "h2d_ms": 2.0, "d2h_ms": 2.0}]}
    with pytest.raises(ValueError, match="calibration rejected"):
        from_measurements(
            prefill,
            migration,
            session_bytes=40 * 1024 * 1024,
            strict=True,
        )
