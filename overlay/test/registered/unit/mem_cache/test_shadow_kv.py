from types import SimpleNamespace
import hashlib
from collections import deque
from typing import cast
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.managers.schedule_batch import FINISH_LENGTH, Req, ReqKvInfo
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache, MatchPrefixParams
from sglang.srt.memory import control
from sglang.srt.memory.protocol import (
    MemoryRequest,
    is_shadow_rid,
    validate_payload,
)
from sglang.srt.memory.mount import SessionMemory
from sglang.srt.memory.runtime.config import ShadowKVConfig
from sglang.srt.memory.runtime.state import StatePool
from sglang.srt.memory.runtime.worker_sessions import WorkerSessions
from sglang.srt.memory.shadow_kv import ShadowKV
from sglang.srt.session.session_controller import Session
from sglang.srt.session.streaming_session import SessionSlot, StreamingSession


def test_config_is_opt_in_and_independently_tunable(monkeypatch):
    for name in (
        "MEMT_SHADOW_KV",
        "MEMT_SHADOW_KV_PREFIX_SOURCE",
        "MEMT_SHADOW_KV_PREFIX_TEXT",
        "MEMT_SHADOW_KV_PREFIX_TOKENS",
        "MEMT_SHADOW_KV_MAX_INFLIGHT",
        "MEMT_SHADOW_KV_MAX_SLOTS",
        "MEMT_SHADOW_KV_IDLE_ONLY",
        "MEMT_SHADOW_KV_MIN_PREFIX_TOKENS",
        "MEMT_SHADOW_KV_MAX_WARM_MS",
        "MEMT_SHADOW_KV_MIN_HIT_RATE",
        "MEMT_SHADOW_KV_GPU_BUDGET_MS_PER_S",
        "MEMT_SHADOW_KV_DRY_RUN",
        "MEMT_SHADOW_KV_CHUNK_TOKENS",
        "MEMT_SHADOW_KV_SIM_REUSE",
        "MEMT_SHADOW_KV_SIM_WINDOW_MS",
    ):
        monkeypatch.delenv(name, raising=False)
    default = ShadowKVConfig.from_env()
    assert default.enabled is False
    assert default.prefix_tokens == 8192
    assert default.max_inflight == default.max_slots == 1
    assert default.idle_only is True
    assert default.min_prefix_tokens == 256
    assert default.max_warm_ms == 0
    assert default.min_hit_rate == 0
    assert default.gpu_budget_ms_per_s == 500
    assert default.dry_run is False
    assert default.chunk_tokens == 1024
    # Without a hint channel and without samples, admission stays shut.
    assert default.sim_reuse == 0

    monkeypatch.setenv("MEMT_SHADOW_KV", "1")
    monkeypatch.setenv("MEMT_SHADOW_KV_PREFIX_SOURCE", "text")
    monkeypatch.setenv("MEMT_SHADOW_KV_PREFIX_TEXT", "system prefix")
    monkeypatch.setenv("MEMT_SHADOW_KV_PREFIX_TOKENS", "128")
    monkeypatch.setenv("MEMT_SHADOW_KV_MAX_INFLIGHT", "2")
    monkeypatch.setenv("MEMT_SHADOW_KV_MAX_SLOTS", "3")
    monkeypatch.setenv("MEMT_SHADOW_KV_IDLE_ONLY", "0")
    monkeypatch.setenv("MEMT_SHADOW_KV_CHUNK_TOKENS", "512")
    configured = ShadowKVConfig.from_env()
    assert configured.enabled is True
    assert configured.prefix_source == "text"
    assert configured.prefix_text == "system prefix"
    assert configured.prefix_tokens == 128
    assert configured.max_inflight == 2
    assert configured.max_slots == 3
    assert configured.idle_only is False
    assert configured.chunk_tokens == 512


def test_shadow_requires_per_session_kv_retention():
    memory = SimpleNamespace(
        scheduler=None,
        retain_kv=True,
        runtime=SimpleNamespace(kv_sessions=set()),
    )
    shadow = ShadowKV(memory, ShadowKVConfig(enabled=True))

    shadow.on_candidate_ready("s")
    assert not shadow.pending

    memory.runtime.kv_sessions.add("s")
    shadow.on_candidate_ready("s")
    assert shadow.pending == {"s"}


def test_shadow_rid_cannot_enter_through_http():
    request = MemoryRequest("s", "shadow", "n")
    assert is_shadow_rid(request.rid)
    assert MemoryRequest.from_rid(request.rid) == request
    with pytest.raises(ValueError, match="internal"):
        validate_payload(
            {
                "rid": request.rid,
                "input_ids": [1],
                "sampling_params": {"max_new_tokens": 0},
            }
        )


def _runtime():
    pool = StatePool(
        {0: (2, 2)},
        max_sessions_per_rank=1,
        max_inflight_commits_per_rank=1,
        device="cpu",
    )
    return SimpleNamespace(worker_sessions=WorkerSessions(pool), kv_sessions=set())


def _scheduler(runtime):
    return SimpleNamespace(
        tp_worker=SimpleNamespace(
            model_runner=SimpleNamespace(model=SimpleNamespace(memt_runtime=runtime))
        ),
        forward_stream=None,
        abort_request=Mock(),
        memory=None,
    )


def test_candidate_lease_is_read_only_and_publish_cancels_it():
    runtime = _runtime()
    scheduler = _scheduler(runtime)
    sessions = runtime.worker_sessions
    control.execute_control(scheduler, {"action": "create", "session": "s"})
    control.execute_control(
        scheduler, {"action": "begin", "session": "s", "transaction": "t"}
    )
    commit = "memt|s|commit:1|c"
    control.execute_control(
        scheduler,
        {"action": "prepare", "session": "s", "request_id": commit, "transaction": "t"},
    )
    sessions.advance(commit, 1)
    sessions.finalize_release(sessions.fence("s", commit))
    candidate = sessions.transactions["s"].handle

    shadow = "memt|s|shadow|warm"
    control.execute_control(
        scheduler,
        {"action": "prepare", "session": "s", "request_id": shadow, "transaction": "t"},
    )
    assert sessions.requests[shadow].lease.handle == candidate
    assert set(sessions.transactions["s"].receipts) == {"c"}

    control.execute_control(
        scheduler, {"action": "publish", "session": "s", "transaction": "t"}
    )
    assert shadow not in sessions.requests
    assert shadow not in sessions.retiring
    assert sessions.pool.published("s").slot == candidate.slot
    assert not sessions.transactions


def test_foreground_prepare_yields_every_shadow_warmup():
    """The admission token is shared: a warm-up for another session yields too."""
    pool = StatePool(
        {0: (2, 2)},
        max_sessions_per_rank=2,
        max_inflight_commits_per_rank=2,
        device="cpu",
    )
    runtime = SimpleNamespace(worker_sessions=WorkerSessions(pool), kv_sessions=set())
    scheduler = _scheduler(runtime)
    sessions = runtime.worker_sessions

    for session in ("a", "b"):
        control.execute_control(scheduler, {"action": "create", "session": session})
        control.execute_control(
            scheduler, {"action": "begin", "session": session, "transaction": "t"}
        )
        commit = f"memt|{session}|commit:1|c"
        control.execute_control(
            scheduler,
            {
                "action": "prepare",
                "session": session,
                "request_id": commit,
                "transaction": "t",
            },
        )
        sessions.advance(commit, 1)
        sessions.finalize_release(sessions.fence(session, commit))
        warm = f"memt|{session}|shadow|warm"
        control.execute_control(
            scheduler,
            {
                "action": "prepare",
                "session": session,
                "request_id": warm,
                "transaction": "t",
            },
        )
        assert warm in sessions.requests

    # Foreground work for "a" must also free the token held by "b"'s warm-up.
    control.execute_control(
        scheduler,
        {"action": "prepare", "session": "a", "request_id": "memt|a|query|q"},
    )

    assert "memt|a|shadow|warm" not in sessions.requests
    assert "memt|b|shadow|warm" not in sessions.requests


def test_foreground_prepare_closes_the_preempted_warmup_bookkeeping():
    pool = StatePool(
        {0: (2, 2)},
        max_sessions_per_rank=1,
        max_inflight_commits_per_rank=1,
        device="cpu",
    )
    runtime = SimpleNamespace(worker_sessions=WorkerSessions(pool), kv_sessions=set())
    scheduler = _scheduler(runtime)
    shadow = SimpleNamespace(inflight={}, on_request_retired=Mock())
    scheduler.memory = SimpleNamespace(
        shadow=shadow,
        before_native_prepare=Mock(),
        before_control=Mock(),
        after_control=Mock(),
    )
    sessions = runtime.worker_sessions

    control.execute_control(scheduler, {"action": "create", "session": "s"})
    control.execute_control(
        scheduler, {"action": "begin", "session": "s", "transaction": "t"}
    )
    warm = "memt|s|shadow|w"
    control.execute_control(
        scheduler,
        {
            "action": "prepare",
            "session": "s",
            "request_id": warm,
            "transaction": "t",
        },
    )

    # A chunked warm-up is dropped by the scheduler, so it never reaches a batch
    # result; the retire that preempts it must close its bookkeeping.
    control.execute_control(
        scheduler,
        {"action": "prepare", "session": "s", "request_id": "memt|s|query|q"},
    )

    shadow.on_request_retired.assert_called_once_with(warm)
    assert warm not in sessions.requests


class _Allocator:
    def __init__(self):
        self.freed = []
    def free(self, indices):
        self.freed.append(indices.clone())


class _Inner:
    def __init__(self, pool, allocator):
        self.req_to_token_pool = pool
        self.token_to_kv_pool_allocator = allocator
        self.page_size = 1

    def cache_finished_req(self, *args, **kwargs):
        raise AssertionError("shadow request must not enter the native prefix cache")

    def dec_lock_ref(self, *args, **kwargs):
        pass


def _request(rid, ids, *, session=None):
    req = SimpleNamespace(
        rid=rid,
        session=session,
        req_pool_idx=0,
        kv_committed_len=len(ids),
        kv=ReqKvInfo(kv_allocated_len=len(ids), swa_evicted_seqlen=0),
        origin_input_ids=list(ids),
        origin_input_ids_unpadded=list(ids),
        full_untruncated_fill_ids=list(ids),
        output_ids=[],
        finished_reason=FINISH_LENGTH(0),
        finished_len=0,
        to_finish=None,
        last_node=None,
        cache_protected_len=0,
        swa_uuid_for_lock=None,
        mamba_pool_idx=None,
        mamba_ping_pong_track_buffer=None,
        mamba_next_track_idx=None,
        mamba_last_track_seqlen=None,
        mamba_branching_seqlen=None,
    )
    req.finished = lambda: True
    return req


def _cache():
    pool = SimpleNamespace(
        req_to_token=torch.arange(16, dtype=torch.int32).reshape(1, 16),
        free_slots=[],
    )
    allocator = _Allocator()
    cache = StreamingSession(cast(BasePrefixCache, _Inner(pool, allocator)))
    return cache, pool, allocator


def test_shadow_slot_promotion_and_prefix_guard():
    cache, pool, allocator = _cache()
    cache.prepare_shadow_slot("s", 1, (1, 2, 3))
    cache.cache_finished_req(cast(Req, _request("memt|s|shadow|n", [1, 2, 3])))

    assert cache.session_held_tokens() == 3
    assert cache.session_held_req_count() == 1
    assert "s" not in cache.slots
    assert cache.promote_shadow_slot("s", 1)
    assert cache.session_held_tokens() == 3
    assert cache.session_held_req_count() == 1
    assert cache.slots["s"].memory_version == 1

    native = Session(0, "s", streaming=True)
    user = _request("memt|s|query|q", [9, 9, 9], session=native)
    native._active_streaming_req = cast(Req, user)
    assert cache.find_active_slot(cast(Req, user)) is None
    assert "s" not in cache.slots
    assert pool.free_slots == [0]
    assert len(allocator.freed) == 1


def test_promoted_rows_are_dropped_by_a_later_publish():
    """Rows are only valid for the memory state they were computed against.

    Memory is injected into the hidden stream of every full-attention layer, so
    a publish changes the K/V of every layer above the first memory layer at
    every position. Reusing them after a publish would continue from state the
    model never had, even though the token ids still match.
    """
    cache, pool, _ = _cache()
    cache.set_memory_version("s", 1)
    cache.prepare_shadow_slot("s", 1, (1, 2, 3))
    cache.cache_finished_req(cast(Req, _request("memt|s|shadow|n", [1, 2, 3])))
    assert cache.promote_shadow_slot("s", 1)

    # A later publish advances the session version; the rows are now stale.
    cache.set_memory_version("s", 2)

    native = Session(0, "s", streaming=True)
    req = _request("memt|s|query|q", [1, 2, 3, 4], session=native)
    native._active_streaming_req = cast(Req, req)

    assert cache.find_active_slot(cast(Req, req)) is None
    assert "s" not in cache.slots
    assert pool.free_slots


def test_a_consumed_promoted_slot_adopts_the_grown_prefix():
    """After one turn the slot owns the whole row set, not just the warm prefix.

    The request verified the warmed prefix and computed the rest itself, so those
    rows describe its own token sequence. Keeping the warm identity would clamp
    every later turn back to it and recompute the appended history each time.
    """
    cache, _, _ = _cache()
    cache.set_memory_version("s", 1)
    cache.prepare_shadow_slot("s", 1, (1, 2, 3))
    cache.cache_finished_req(cast(Req, _request("memt|s|shadow|n", [1, 2, 3])))
    assert cache.promote_shadow_slot("s", 1)

    native = Session(0, "s", streaming=True)
    turn = _request("memt|s|query|q", [1, 2, 3, 4, 5, 6], session=native)
    native._active_streaming_req = cast(Req, turn)
    assert cache.find_active_slot(cast(Req, turn)) is not None

    cache.cache_finished_req(cast(Req, turn))

    slot = cache.slots["s"]
    assert slot.prefix_token_ids == (1, 2, 3, 4, 5, 6)
    assert slot.kv_committed_len == 6


def test_reuse_is_clamped_to_the_verified_prefix():
    """Rows beyond the warmed prefix are never handed to a rewritten request.

    The slot keeps growing as later turns append, but only the warmed prefix was
    matched token-by-token. Restoring the surplus after a rewrite would continue
    from KV the model never computed.
    """
    cache, _, _ = _cache()
    cache.set_memory_version("s", 1)
    cache.prepare_shadow_slot("s", 1, (1, 2, 3))
    cache.cache_finished_req(cast(Req, _request("memt|s|shadow|n", [1, 2, 3])))
    assert cache.promote_shadow_slot("s", 1)

    slot = cache.slots["s"]
    # Legitimate appends grew the slot to six tokens.
    slot.kv_committed_len = 6

    # Same first three tokens, different tail: the tail must be recomputed.
    native = Session(0, "s", streaming=True)
    req = _request("memt|s|query|q", [1, 2, 3, 9, 9, 9], session=native)
    native._active_streaming_req = cast(Req, req)

    found = cache.find_active_slot(cast(Req, req))
    assert found is slot
    found.restore_to_req(cast(Req, req))
    assert req.kv_committed_len == 3


@pytest.mark.parametrize(
    ("committed_origin_len", "avoided_full_prefill"),
    [(None, True), (3, False)],
)
def test_restore_reports_the_no_shadow_counterfactual(
    committed_origin_len, avoided_full_prefill
):
    cache, _, _ = _cache()
    cache.set_memory_version("s", 1)
    cache.prepare_shadow_slot("s", 1, (1, 2, 3))
    cache.cache_finished_req(cast(Req, _request("memt|s|shadow|n", [1, 2, 3])))
    assert cache.promote_shadow_slot("s", 1)
    cache.on_slot_restored = Mock()

    native = Session(0, "s", streaming=True)
    native.committed_origin_len = committed_origin_len
    req = _request("memt|s|query|q", [1, 2, 3, 4], session=native)
    native._active_streaming_req = cast(Req, req)

    result = cache.try_match_prefix(
        MatchPrefixParams(key=[1, 2, 3, 4], req=cast(Req, req))
    )

    assert result is not None
    cache.on_slot_restored.assert_called_once_with(
        "s", avoided_full_prefill=avoided_full_prefill
    )


def _shadow_fixture(**overrides):
    """One ready candidate whose session prefix is three tokens long."""
    captured = []
    native_req = SimpleNamespace(origin_input_ids=[10, 11, 12, 13])
    native_session = SimpleNamespace(
        req_nodes={"last": SimpleNamespace(req=native_req)}, committed_origin_len=4
    )
    scheduler = SimpleNamespace(
        session_controller=SimpleNamespace(get=lambda session: native_session),
        running_batch=SimpleNamespace(reqs=[]),
        last_batch=None,
        waiting_queue=[],
        chunked_req=None,
        grammar_manager=SimpleNamespace(grammar_queue=[]),
        max_prefill_tokens=8192,
        tokenizer=Mock(),
        handle_generate_request=lambda req: captured.append(req),
    )
    cache = SimpleNamespace(
        shadow_slots={},
        prepare_shadow_slot=Mock(),
        discard_shadow_slot=Mock(),
    )
    controls = []
    memory = SimpleNamespace(
        scheduler=scheduler,
        runtime=SimpleNamespace(
            worker_sessions=SimpleNamespace(
                transactions={"s": SimpleNamespace(id="t", receipts={})}
            ),
            kv_sessions={"s"},
        ),
        retain_kv=True,
        pending_commit={"s"},
        publishing=set(),
        invalidation_pending=set(),
        published={"s": 0},
        _streaming_cache=lambda: cache,
        _control=lambda envelope: controls.append(envelope),
    )
    config = dict(
        enabled=True,
        prefix_tokens=3,
        min_prefix_tokens=1,
        sim_reuse=1,
    )
    config.update(overrides)
    shadow = ShadowKV(memory, ShadowKVConfig(**config))
    return shadow, memory, captured, cache, controls


def test_scheduler_builds_internal_prefill_from_session_prefix():
    shadow, _, captured, cache, controls = _shadow_fixture()
    shadow.on_candidate_ready("s")
    shadow.on_batch_finished()

    assert len(captured) == 1
    request = captured[0]
    assert is_shadow_rid(request.rid)
    assert list(request.input_ids) == [10, 11, 12]
    assert request.session_params is None
    assert request.sampling_params.max_new_tokens == 0
    # Preemptible by default: the warm-up stops at a chunk boundary.
    assert request.chunk_tokens == 1024
    assert controls[0]["action"] == "prepare"
    assert controls[0]["transaction"] == "t"
    cache.prepare_shadow_slot.assert_called_once_with("s", 1, (10, 11, 12))


def test_publish_intent_stops_a_warmup_that_has_not_started():
    shadow, memory, captured, cache, _ = _shadow_fixture()
    shadow.on_candidate_ready("s")

    # The publish control message is already queued: the candidate is about to
    # be replaced, so spending a prefill on it would only delay that publish.
    memory.publishing.add("s")
    shadow.on_batch_finished()
    assert captured == []

    memory.publishing.clear()
    shadow.on_batch_finished()
    assert len(captured) == 1


def test_prefix_fingerprint_is_reproducible_by_a_client():
    from sglang.srt.session.streaming_session import prefix_fingerprint

    fingerprint = prefix_fingerprint([10, 11, 12])
    assert fingerprint["prefix_tokens"] == 3
    assert fingerprint["prefix_hash"] == hashlib.sha256(b"10,11,12").hexdigest()[:16]
    assert prefix_fingerprint([]) == {"prefix_tokens": 0, "prefix_hash": None}


def test_publish_timing_records_each_stage():
    memory = SessionMemory.__new__(SessionMemory)
    memory._publish_timings = deque(maxlen=32)
    assert memory._publish_timing_summary() == {"samples": 0}

    memory.record_publish_timing("s", {"admit": 0.1, "publish": 2.0})
    memory.add_publish_stage("s", "announce", 1.5)
    summary = memory._publish_timing_summary()
    assert summary["samples"] == 1
    assert summary["last"] == {"admit": 0.1, "publish": 2.0, "announce": 1.5}
    assert summary["p50"]["publish"] == 2.0


# -- admission model: two ledgers, never summed ------------------------------


def test_admission_rejects_prefixes_that_save_nothing():
    from sglang.srt.memory.shadow_admission import AdmissionInput, decide

    decision = decide(AdmissionInput(prefix_tokens=64, expected_reuse=3))
    assert decision.admit is False
    assert decision.reason == "prefix_too_short"


def test_admission_needs_a_reuse_signal():
    from sglang.srt.memory.shadow_admission import AdmissionInput, decide

    # No hint and too few samples: nothing may start, whatever the prefix.
    decision = decide(AdmissionInput(prefix_tokens=8192))
    assert decision.admit is False
    assert decision.reason == "no_reuse_signal"

    measured = decide(
        AdmissionInput(prefix_tokens=8192, measured_hit_rate=0.9, measured_samples=3)
    )
    assert measured.reason == "no_reuse_signal"


def test_admission_without_window_is_negative_on_latency_only():
    from sglang.srt.memory.shadow_admission import AdmissionInput, decide

    # 8k: warm 292 ms, saved 196 ms. One reuse without a window cannot repay it.
    decision = decide(AdmissionInput(prefix_tokens=8192, expected_reuse=1))
    assert decision.admit is False
    assert decision.reason == "no_window"
    assert decision.g_latency_ms < 0
    # The GPU ledger is reported on its own and is untouched by that verdict.
    assert decision.g_gpu_ms > 290


def test_admission_accepts_when_window_hides_the_warm():
    from sglang.srt.memory.shadow_admission import AdmissionInput, decide

    decision = decide(
        AdmissionInput(
            prefix_tokens=8192, expected_reuse=1, declared_window_ms=350
        )
    )
    assert decision.admit is True
    assert decision.exposure_ms == 0
    assert decision.g_latency_ms > 190


def test_admission_charges_the_pre_reply_overlap_as_delay():
    from sglang.srt.memory.shadow_admission import AdmissionInput, decide

    covered = decide(AdmissionInput(prefix_tokens=8192, expected_reuse=1))
    delayed = decide(
        AdmissionInput(
            prefix_tokens=8192,
            expected_reuse=1,
            pre_response_overlap_ms=100.0,
        )
    )
    assert delayed.response_delay_ms == 100.0
    # The overlap moves 100 ms from exposure to delay, so the total charged
    # time is unchanged: the same milliseconds are never billed twice.
    assert abs(delayed.g_latency_ms - covered.g_latency_ms) < 0.01
    assert abs(delayed.exposure_ms - (covered.exposure_ms - 100.0)) < 0.01
    assert (
        abs(delayed.exposure_ms + delayed.response_delay_ms - delayed.g_gpu_ms)
        < 0.01
    )


def test_admission_keeps_gpu_budget_separate_from_latency():
    from sglang.srt.memory.shadow_admission import AdmissionInput, decide

    denied = decide(
        AdmissionInput(
            prefix_tokens=8192,
            expected_reuse=2,
            declared_window_ms=350,
            gpu_remaining_ms=10,
        )
    )
    assert denied.admit is False
    assert denied.reason == "gpu_budget"
    # Even when the GPU ledger rejects it, the latency ledger stays positive.
    assert denied.g_latency_ms > 0

    capped = decide(
        AdmissionInput(prefix_tokens=8192, expected_reuse=2, declared_window_ms=350),
        max_warm_ms=100,
    )
    assert capped.admit is False
    assert capped.reason == "over_budget"


def test_admission_short_warm_needs_no_window():
    from sglang.srt.memory.shadow_admission import AdmissionInput, decide

    # A warm-up that fits in scheduler slack is not charged as exposure.
    decision = decide(AdmissionInput(prefix_tokens=512, expected_reuse=1))
    assert decision.admit is True
    assert decision.exposure_ms == 0


def test_admission_honours_min_hit_rate():
    from sglang.srt.memory.shadow_admission import AdmissionInput, decide

    decision = decide(
        # A hint that expects half a reuse is below a 0.9 threshold.
        AdmissionInput(prefix_tokens=8192, expected_reuse=0.5, declared_window_ms=350),
        min_hit_rate=0.9,
    )
    assert decision.admit is False
    assert decision.reason == "below_min_hit_rate"


def test_admission_counts_would_admit_while_shadow_is_disabled():
    memory = SimpleNamespace(
        scheduler=None,
        retain_kv=True,
        runtime=SimpleNamespace(kv_sessions={"s"}),
        pending_commit={"s"},
    )
    shadow = ShadowKV(memory, ShadowKVConfig(enabled=False, sim_reuse=2, min_prefix_tokens=1))
    # Prefix length comes from the scheduler, which this fake does not have.
    shadow._prefix_len = lambda session: 8192
    shadow.on_candidate_ready("s")
    assert shadow.pending == set()
    assert shadow.decisions == {"admitted": 1}
    assert shadow.would_admit_disabled == 1


# -- preemption: chunk-bounded warm-ups and the τ_KV gate --------------------


def test_chunked_shadow_prefill_pins_rows_to_the_request():
    from sglang.srt.utils.common import Range

    cache, pool, _ = _cache()
    req = _request("memt|s|shadow|c", [1, 2, 3, 4])
    req.extend_range = Range(0, 3)

    # A chunk boundary must not insert candidate rows into the shared radix
    # tree; they are pinned to the request until a publish promotes them.
    assert cache.cache_unfinished_req(req, chunked=True) is None
    assert req.prefix_indices.tolist() == [0, 1, 2]


def test_measured_reuse_opens_the_gate_after_enough_attempts():
    shadow, _, _, _, _ = _shadow_fixture(sim_reuse=0)
    assert shadow._decide("s").reason == "no_reuse_signal"

    for _ in range(30):
        shadow._begin_reuse("s")
        shadow._resolve_reuse("s", True)

    decision = shadow._decide("s")
    assert decision.admit is True
    assert decision.reuse > 0.9


def test_measured_reuse_below_threshold_keeps_the_gate_shut():
    shadow, _, _, _, _ = _shadow_fixture(sim_reuse=0, min_hit_rate=0.9)
    for _ in range(10):
        shadow._begin_reuse("s")
        shadow._resolve_reuse("s", True)
    for _ in range(20):
        shadow._begin_reuse("s")
        shadow._resolve_reuse("s", False)

    decision = shadow._decide("s")
    assert decision.admit is False
    assert decision.reason == "below_min_hit_rate"


def test_bootstrap_budget_below_the_sample_threshold_is_rejected(monkeypatch):
    from sglang.srt.memory.runtime.config import ShadowKVConfig

    monkeypatch.setenv("MEMT_SHADOW_KV_BOOTSTRAP_WARMUPS", "5")
    with pytest.raises(ValueError):
        ShadowKVConfig.from_env()


def test_bootstrap_prior_breaks_the_cold_start_deadlock():
    from sglang.srt.memory.shadow_admission import AdmissionInput, decide

    strict = decide(AdmissionInput(prefix_tokens=8192))
    assert strict.admit is False
    assert strict.reason == "no_reuse_signal"

    exploring = decide(
        AdmissionInput(prefix_tokens=8192, declared_window_ms=1200),
        bootstrap_reuse=0.5,
    )
    assert exploring.admit is True
    assert exploring.reuse == 0.5


def test_bootstrap_explores_only_the_first_attempts():
    shadow, _, captured, _, _ = _shadow_fixture(sim_reuse=0, bootstrap_warmups=1)
    shadow.on_candidate_ready("s")
    shadow.on_batch_finished()

    assert len(captured) == 1
    assert shadow.bootstrap_used == {"s": 1}

    # Still no sample, and the budget is spent: the gate closes again instead
    # of warming forever.
    shadow.on_request_retired(captured[0].rid)
    shadow.on_candidate_ready("s")
    shadow.on_batch_finished()
    assert len(captured) == 1


def test_promotion_counts_as_reuse_only_after_a_request_restores_it():
    shadow, _, _, cache, _ = _shadow_fixture(sim_reuse=0)
    shadow._begin_reuse("s")

    shadow.on_promoted("s", True)

    # Installed, not read: the sample is still open and nothing was earned.
    assert shadow.promotions == {"s": 1}
    assert shadow.reuses == {}
    assert shadow.reuse["s"] == {"attempts": 1, "hits": 0, "rate": 0.0}
    assert cache.on_slot_restored == shadow.on_slot_used

    shadow.on_slot_used("s", avoided_full_prefill=False)
    shadow.on_slot_used("s", avoided_full_prefill=True)
    shadow.on_slot_used("s", avoided_full_prefill=True)

    # A native continuation restores the slot but would also hit with Shadow KV
    # disabled, so only the two full-prefill avoidances count as amortisation.
    # The hit-rate sample still resolves once: one attempt, one observation.
    assert shadow.restores == 3
    assert shadow.native_continuation_restores == 1
    assert shadow.reused_count == 2
    assert shadow.reuses == {"s": 2}
    assert shadow.reuse["s"]["hits"] == 1
    assert shadow.reuse["s"]["rate"] > 0
    efficiency = shadow.audit()["shadow_efficiency"]
    assert efficiency["restores"] == 3
    assert efficiency["full_prefill_avoided"] == 2
    assert efficiency["native_continuation_restores"] == 1
    assert efficiency["value_saved_ms"] is None
    assert efficiency["value_per_gpu_ms"] is None


def test_a_promotion_nobody_reads_is_charged_as_a_miss():
    shadow, _, _, _, _ = _shadow_fixture(sim_reuse=0)
    shadow._begin_reuse("s")
    shadow.on_promoted("s", True)

    # The next candidate opens a new sample; the unread promotion resolves as
    # a miss, which is exactly the wasted GPU time the estimate must learn.
    shadow._begin_reuse("s")

    assert shadow.reuse["s"]["attempts"] == 2
    assert shadow.reuse["s"]["hits"] == 0
    assert shadow.reuses == {}


def test_invalidation_resolves_an_open_warm_as_a_miss():
    shadow, _, _, cache, _ = _shadow_fixture(sim_reuse=0)
    shadow._begin_reuse("s")

    shadow.invalidate("s")

    assert shadow.reuse["s"] == {"attempts": 1, "hits": 0, "rate": 0.0}
    cache.discard_shadow_slot.assert_called_once_with("s")
