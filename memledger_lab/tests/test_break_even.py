import pytest

from memledger_lab.calibration.break_even import BreakEven, crossover_table, from_geometry


def test_formula_matches_the_closed_form():
    point = BreakEven(mu_tokens=2000, keep_tokens=100, window_tokens=900, share=0.5)
    assert point.fixed_tokens == 3000
    assert point.length == pytest.approx(6000)


def test_no_sharing_breaks_even_at_the_fixed_size():
    point = BreakEven(mu_tokens=2000, keep_tokens=100, window_tokens=900, share=0.0)
    assert point.length == pytest.approx(3000)
    assert point.advantage(3000) == pytest.approx(0.0)
    assert point.advantage(4000) > 0
    assert point.advantage(1000) < 0


def test_share_must_be_below_one():
    with pytest.raises(ValueError, match="share"):
        BreakEven(mu_tokens=1, keep_tokens=0, window_tokens=0, share=1.0)


def test_crossover_shrinks_as_sharing_grows():
    from memledger_lab.calibration.geometry import from_config

    geometry = from_config("/home/lxy/infra/1211/models/MemT-1.0-Nano")
    if geometry is None:  # pragma: no cover
        pytest.skip("checkpoint missing")
    rows = crossover_table(geometry, shares=(0.0, 0.5, 0.9))
    # The more prefix a deployment shares, the longer the history must be before
    # a fixed state becomes the cheaper of the two.
    assert rows[0]["length"] < rows[1]["length"] < rows[2]["length"]
    # 71 MiB of fixed state is worth about 3650 KV tokens at 20 KiB/token.
    first = from_geometry(geometry, share=0.0)
    assert first.length == pytest.approx(
        geometry.session_bytes / geometry.kv_bytes_per_token, rel=0.01
    )
