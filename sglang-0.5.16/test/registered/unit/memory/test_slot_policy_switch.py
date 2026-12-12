"""The MEMT_SLOT_POLICY switch selects lazy GPU slots or the MemT baseline."""

import pytest

from sglang.srt.memory.runtime.config import (
    gpu_published_slots,
    host_capacity_bytes,
    lazy_slots_enabled,
    slot_policy,
)


def test_default_is_lazy(monkeypatch):
    monkeypatch.delenv("MEMT_SLOT_POLICY", raising=False)
    assert slot_policy() == "lazy"
    assert lazy_slots_enabled() is True


def test_baseline_disables_lazy_slots(monkeypatch):
    monkeypatch.setenv("MEMT_SLOT_POLICY", "baseline")
    assert slot_policy() == "baseline"
    assert lazy_slots_enabled() is False


def test_baseline_keeps_one_published_slot_per_session(monkeypatch):
    monkeypatch.setenv("MEMT_SLOT_POLICY", "baseline")
    monkeypatch.setenv("MEMT_MAX_GPU_PUBLISHED_SLOTS", "2")
    assert gpu_published_slots(8) == 8


def test_baseline_never_reserves_host_state(monkeypatch):
    monkeypatch.setenv("MEMT_SLOT_POLICY", "baseline")
    monkeypatch.setenv("MEMT_MAX_HOST_STATE_BYTES", "1048576")
    assert host_capacity_bytes() == 0


def test_lazy_honours_published_slot_limit(monkeypatch):
    monkeypatch.setenv("MEMT_SLOT_POLICY", "lazy")
    monkeypatch.setenv("MEMT_MAX_GPU_PUBLISHED_SLOTS", "2")
    assert gpu_published_slots(8) == 2


def test_lazy_honours_host_capacity(monkeypatch):
    monkeypatch.setenv("MEMT_SLOT_POLICY", "lazy")
    monkeypatch.setenv("MEMT_MAX_HOST_STATE_BYTES", "4096")
    assert host_capacity_bytes() == 4096


def test_lazy_rejects_out_of_range_slots(monkeypatch):
    monkeypatch.setenv("MEMT_SLOT_POLICY", "lazy")
    monkeypatch.setenv("MEMT_MAX_GPU_PUBLISHED_SLOTS", "9")
    with pytest.raises(ValueError, match="MEMT_MAX_GPU_PUBLISHED_SLOTS"):
        gpu_published_slots(8)


def test_unknown_policy_is_rejected(monkeypatch):
    monkeypatch.setenv("MEMT_SLOT_POLICY", "sometimes")
    with pytest.raises(ValueError, match="MEMT_SLOT_POLICY"):
        slot_policy()
