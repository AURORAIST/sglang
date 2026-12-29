"""The tri-pool shape is declared, optional, and validated like every other knob."""

import pytest

from sglang.srt.memory.runtime.config import RuntimeConfig, Config
gpu_published_slots = Config.gpu_published_slots

REQUIRED = {
    "max_sessions_per_rank": 6,
    "max_inflight_commits_per_rank": 2,
    "min_kv_tokens": 2048,
}


def hf(runtime):
    return {"memt_runtime": runtime}


def test_a_deployment_that_declares_only_the_required_fields_gets_the_24_slot_baseline():
    config = RuntimeConfig.from_hf_config(hf(dict(REQUIRED)))

    assert config.pools() == {
        "resident_slots": 24,
        "candidate_slots": 2,
        "host_slots": 32,
        "kv_units": 3477,
    }


def test_a_deployment_can_declare_its_own_shape():
    config = RuntimeConfig.from_hf_config(
        hf(
            {
                **REQUIRED,
                "max_inflight_commits_per_rank": 1,
                "resident_slots": 8,
                "candidate_slots": 1,
                "host_slots": 40,
                "kv_units": 999,
            }
        )
    )

    assert config.pools() == {
        "resident_slots": 8,
        "candidate_slots": 1,
        "host_slots": 40,
        "kv_units": 999,
    }


def test_vdq214_oversubscription(monkeypatch):
    monkeypatch.setenv("MEMT_SLOT_POLICY", "lazy")
    monkeypatch.setenv("MEMT_AUTO_EVICT", "1")
    monkeypatch.setenv("MEMT_MAX_HOST_STATE_BYTES", "1000000000")
    monkeypatch.delenv("MEMT_MAX_GPU_PUBLISHED_SLOTS", raising=False)
    cfg = RuntimeConfig.from_hf_config(hf({**REQUIRED, "max_sessions_per_rank":32}))
    assert gpu_published_slots(cfg.max_sessions_per_rank,cfg.resident_slots) == 24


def test_resident_slots_is_the_hard_cap_on_session_slots(monkeypatch):
    monkeypatch.setenv("MEMT_AUTO_EVICT","0")
    with pytest.raises(ValueError, match="hard cap on session slots"):
        RuntimeConfig.from_hf_config(hf({**REQUIRED, "resident_slots": 4}))


def test_candidate_slots_is_the_hard_cap_on_concurrent_commits():
    with pytest.raises(ValueError, match="hard cap on concurrent commits"):
        RuntimeConfig.from_hf_config(hf({**REQUIRED, "candidate_slots": 1}))


def test_the_published_slots_never_exceed_the_resident_pool():
    assert gpu_published_slots(8, 4) == 4
    assert gpu_published_slots(4, 21) == 4
    assert gpu_published_slots(6) == 6


def test_an_unknown_pool_field_is_still_rejected():
    with pytest.raises(ValueError, match="Invalid memt_runtime fields"):
        RuntimeConfig.from_hf_config(hf({**REQUIRED, "resident_slot": 8}))


def test_a_pool_cannot_be_zero_or_negative():
    for name in ("resident_slots", "candidate_slots", "host_slots", "kv_units"):
        with pytest.raises(ValueError, match=f"memt_runtime.{name}"):
            RuntimeConfig.from_hf_config(hf({**REQUIRED, name: 0}))


def test_capabilities_reports_declared_and_effective_capacity(monkeypatch):
    import asyncio

    import sglang.srt.memory.control as control
    from sglang.srt.memory.runtime.service import SessionService

    async def fake_call_rank(manager, rank, action, **payload):
        assert action == "capacity"
        return {
            "resident_slots": 21,
            "candidate_slots": 2,
            "host_slots": 21,
            "host_bytes": 21 * 41943040,
            "session_bytes": 41943040,
            "restore_scratch_slots": 1,
        }

    monkeypatch.setattr(control, "call_rank", fake_call_rank)

    class Channel:
        manager = object()

        async def call(self, rank, action, **payload):
            raise AssertionError("capabilities must not use a session action")

    async def scenario():
        service = SessionService(
            Channel,
            {
                "chunk_tokens": 8,
                "max_prefill_tokens": 8,
                "memt_runtime": {
                    **REQUIRED,
                    "resident_slots": 21,
                    "host_slots": 21,
                },
            },
            dp_size=1,
        )
        return await service.capabilities()

    caps = asyncio.run(scenario())
    assert caps["pools"]["resident_slots"] == 21
    assert caps["capacity"]["declared"] == caps["pools"]
    assert caps["capacity"]["effective"]["resident_slots"] == 21
    assert caps["capacity"]["effective"]["host_slots"] == 21
    assert caps["capacity"]["effective"]["restore_scratch_slots"] == 1
