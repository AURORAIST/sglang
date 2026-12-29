"""The MEMT_SLOT_POLICY switch selects lazy GPU slots or the MemT baseline."""

import pytest

from sglang.srt.memory.runtime.config import Config
effective_resident_slots = Config.effective_resident_slots
gpu_published_slots = Config.gpu_published_slots
host_capacity_bytes = Config.host_capacity_bytes
lazy_slots_enabled = Config.lazy_slots_enabled
slot_policy = Config.slot_policy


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


def test_lazy_derives_slots_from_gpu_state_budget(monkeypatch):
    monkeypatch.setenv("MEMT_SLOT_POLICY", "lazy")
    monkeypatch.delenv("MEMT_MAX_GPU_PUBLISHED_SLOTS", raising=False)
    monkeypatch.setenv("MEMT_MAX_GPU_STATE_BYTES", "320")
    # Forty tenants, eight sessions' worth of state storage.
    assert gpu_published_slots(40, 64, session_bytes=40) == 8


def test_lazy_gpu_state_budget_keeps_one_slot(monkeypatch):
    monkeypatch.setenv("MEMT_SLOT_POLICY", "lazy")
    monkeypatch.delenv("MEMT_MAX_GPU_PUBLISHED_SLOTS", raising=False)
    monkeypatch.setenv("MEMT_MAX_GPU_STATE_BYTES", "1")
    assert gpu_published_slots(40, 64, session_bytes=40) == 1


def test_lazy_published_slot_count_bounds_the_byte_budget(monkeypatch):
    monkeypatch.setenv("MEMT_SLOT_POLICY", "lazy")
    monkeypatch.setenv("MEMT_MAX_GPU_PUBLISHED_SLOTS", "2")
    monkeypatch.setenv("MEMT_MAX_GPU_STATE_BYTES", "320")
    assert gpu_published_slots(40, 64, session_bytes=40) == 2


def test_lazy_gpu_state_budget_is_capped_by_resident_pool(monkeypatch):
    monkeypatch.setenv("MEMT_SLOT_POLICY", "lazy")
    monkeypatch.delenv("MEMT_MAX_GPU_PUBLISHED_SLOTS", raising=False)
    monkeypatch.setenv("MEMT_MAX_GPU_STATE_BYTES", "100000")
    assert gpu_published_slots(8, 4, session_bytes=40) == 4


def test_lazy_gpu_state_budget_absent_keeps_session_count(monkeypatch):
    monkeypatch.setenv("MEMT_SLOT_POLICY", "lazy")
    monkeypatch.delenv("MEMT_MAX_GPU_PUBLISHED_SLOTS", raising=False)
    monkeypatch.delenv("MEMT_MAX_GPU_STATE_BYTES", raising=False)
    assert gpu_published_slots(8) == 8


def test_lazy_rejects_negative_gpu_state_budget(monkeypatch):
    monkeypatch.setenv("MEMT_SLOT_POLICY", "lazy")
    monkeypatch.setenv("MEMT_MAX_GPU_STATE_BYTES", "-1")
    with pytest.raises(ValueError, match="MEMT_MAX_GPU_STATE_BYTES"):
        gpu_published_slots(8, None, session_bytes=40)


def test_lazy_empty_slot_count_falls_back_to_the_budget(monkeypatch):
    monkeypatch.setenv("MEMT_SLOT_POLICY", "lazy")
    monkeypatch.setenv("MEMT_MAX_GPU_PUBLISHED_SLOTS", "")
    monkeypatch.setenv("MEMT_MAX_GPU_STATE_BYTES", "320")
    assert gpu_published_slots(40, 64, session_bytes=40) == 8


def test_gpu_state_budget_cannot_grow_the_declared_resident_pool(monkeypatch):
    monkeypatch.setenv("MEMT_MAX_GPU_STATE_BYTES", str(100 * 40))
    assert effective_resident_slots(21, 40) == 21


def test_gpu_state_budget_can_shrink_the_declared_resident_pool(monkeypatch):
    monkeypatch.setenv("MEMT_MAX_GPU_STATE_BYTES", str(8 * 40))
    assert effective_resident_slots(21, 40) == 8


def test_absent_gpu_state_budget_keeps_the_declared_resident_pool(monkeypatch):
    monkeypatch.delenv("MEMT_MAX_GPU_STATE_BYTES", raising=False)
    assert effective_resident_slots(21, 40) == 21


def test_gpu_state_autosize_grows_from_byte_budget(monkeypatch):
    monkeypatch.setenv("MEMT_SLOT_POLICY", "lazy")
    monkeypatch.setenv("MEMT_GPU_STATE_AUTOSIZE", "1")
    monkeypatch.setenv("MEMT_MAX_GPU_STATE_BYTES", str(24 * 40))
    assert effective_resident_slots(8, 40, max_sessions=40) == 24


def test_gpu_state_autosize_is_capped_by_logical_sessions(monkeypatch):
    monkeypatch.setenv("MEMT_SLOT_POLICY", "lazy")
    monkeypatch.setenv("MEMT_GPU_STATE_AUTOSIZE", "1")
    monkeypatch.setenv("MEMT_MAX_GPU_STATE_BYTES", str(100 * 40))
    assert effective_resident_slots(8, 40, max_sessions=40) == 40


def test_gpu_state_autosize_without_budget_keeps_declared_pool(monkeypatch):
    monkeypatch.setenv("MEMT_SLOT_POLICY", "lazy")
    monkeypatch.setenv("MEMT_GPU_STATE_AUTOSIZE", "1")
    monkeypatch.delenv("MEMT_MAX_GPU_STATE_BYTES", raising=False)
    assert effective_resident_slots(8, 40, max_sessions=40) == 8


def test_gpu_state_autosize_requires_lazy_slot_policy(monkeypatch):
    monkeypatch.setenv("MEMT_SLOT_POLICY", "baseline")
    monkeypatch.setenv("MEMT_GPU_STATE_AUTOSIZE", "1")
    with pytest.raises(ValueError, match="MEMT_GPU_STATE_AUTOSIZE"):
        effective_resident_slots(8, 40, max_sessions=40)


def test_gpu_state_autosize_rejects_invalid_value(monkeypatch):
    monkeypatch.setenv("MEMT_SLOT_POLICY", "lazy")
    monkeypatch.setenv("MEMT_GPU_STATE_AUTOSIZE", "yes")
    with pytest.raises(ValueError, match="MEMT_GPU_STATE_AUTOSIZE"):
        effective_resident_slots(8, 40, max_sessions=40)
