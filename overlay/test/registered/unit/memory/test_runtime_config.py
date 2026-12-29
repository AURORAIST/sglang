"""Hot-swap experiment knobs via the runtime config registry."""

from __future__ import annotations

import pytest

from sglang.srt.memory.runtime import features


@pytest.fixture(autouse=True)
def clear_runtime_config():
    saved = dict(features.runtime_config())
    features.runtime_config().clear()
    yield
    features.runtime_config().clear()
    features.runtime_config().update(saved)


def test_prefill_tile_runtime_override_wins_over_env(monkeypatch):
    monkeypatch.setenv("MEMT_PREFILL_TILE", "512")
    assert features.prefill_tile() == 512
    features.set_runtime("prefill_tile", 256)
    assert features.prefill_tile() == 256


def test_enabled_runtime_override_wins_over_env(monkeypatch):
    monkeypatch.delenv("MEMT_EXPERIMENT_QUERY_CHUNKS", raising=False)
    assert features.enabled("QUERY_CHUNKS") is False
    features.set_runtime("enabled:QUERY_CHUNKS", 1)
    assert features.enabled("QUERY_CHUNKS") is True
    features.set_runtime("enabled:QUERY_CHUNKS", 0)
    assert features.enabled("QUERY_CHUNKS") is False


def test_runtime_override_zero_tile(monkeypatch):
    monkeypatch.setenv("MEMT_PREFILL_TILE", "512")
    features.set_runtime("prefill_tile", 0)
    assert features.prefill_tile() == 0


def test_set_config_allows_any_int(monkeypatch):
    # set_runtime itself does not validate; validation lives in the HTTP/
    # ControlChannel handler (_set_config in runtime/control.py).
    features.set_runtime("prefill_tile", -1)
    assert features.runtime_config()["prefill_tile"] == -1


def test_continuation_shrink_runtime_override(monkeypatch):
    monkeypatch.delenv("MEMT_CONTINUATION_SHRINK", raising=False)
    assert features.continuation_shrink() is True
    monkeypatch.setenv("MEMT_CONTINUATION_SHRINK", "0")
    assert features.continuation_shrink() is False
    features.set_runtime("continuation_shrink", 1)
    assert features.continuation_shrink() is True
    features.set_runtime("continuation_shrink", 0)
    assert features.continuation_shrink() is False
