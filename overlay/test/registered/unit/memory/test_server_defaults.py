"""Startup policy decided in the parent process, before any worker exists."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

config = sys.modules["sglang.srt.memory.config"]


def memory_args(**kwargs):
    values = {
        "model_config": SimpleNamespace(hf_config={"memt_runtime": {"chunk_tokens": 8}}),
        "disable_radix_cache": True,
        "chunked_prefill_size": -1,
        "enable_streaming_session": True,
        "dp_size": 1,
    }
    values.update(kwargs)
    return SimpleNamespace(**values)


def test_an_ordinary_model_is_left_alone(monkeypatch):
    monkeypatch.delenv("SGLANG_EXTERNAL_MODEL_PACKAGE", raising=False)
    args = memory_args(model_config=SimpleNamespace(hf_config={"hidden_size": 8}))

    assert config.apply_server_defaults(args) is False
    assert "SGLANG_EXTERNAL_MODEL_PACKAGE" not in __import__("os").environ


def test_a_memory_server_must_disable_radix_cache(monkeypatch):
    with pytest.raises(ValueError, match="disable-radix-cache"):
        config.apply_server_defaults(memory_args(disable_radix_cache=False))


def test_chunked_prefill_is_disabled_for_memory_models(monkeypatch):
    monkeypatch.delenv("SGLANG_EXTERNAL_MODEL_PACKAGE", raising=False)
    args = memory_args(chunked_prefill_size=4096)

    assert config.apply_server_defaults(args) is True
    assert args.chunked_prefill_size == -1
    # The model implementation lives in the MemT package.
    assert __import__("os").environ["SGLANG_EXTERNAL_MODEL_PACKAGE"] == "sglang.srt.models.memt"


def test_query_chunks_keep_chunked_prefill_when_enabled(monkeypatch):
    monkeypatch.delenv("SGLANG_EXTERNAL_MODEL_PACKAGE", raising=False)
    monkeypatch.setenv("MEMT_EXPERIMENT_QUERY_CHUNKS", "1")
    args = memory_args(chunked_prefill_size=4096)

    assert config.apply_server_defaults(args) is True
    assert args.chunked_prefill_size == 4096


def test_an_explicit_model_package_is_not_overridden(monkeypatch):
    monkeypatch.setenv("SGLANG_EXTERNAL_MODEL_PACKAGE", "other.models")
    args = memory_args()

    assert config.apply_server_defaults(args) is True
    assert __import__("os").environ["SGLANG_EXTERNAL_MODEL_PACKAGE"] == "other.models"
