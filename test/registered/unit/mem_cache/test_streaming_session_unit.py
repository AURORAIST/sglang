from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import torch

from sglang.srt.managers.io_struct import CloseSessionReqInput
from sglang.srt.managers.schedule_batch import (
    FINISH_ABORT,
    FINISH_LENGTH,
    Req,
    ReqKvInfo,
)
from sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    MatchPrefixParams,
    MatchResult,
)
from sglang.srt.session.session_controller import Session, SessionController
from sglang.srt.session.streaming_session import SessionSlot, StreamingSession
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


class _FakeAllocator:
    def __init__(self):
        self.freed = []

    def free(self, free_index: torch.Tensor):
        self.freed.append(free_index.clone())


class _FakeInnerCache:
    def __init__(self, req_to_token_pool, allocator, page_size, match_results=None):
        self.req_to_token_pool = req_to_token_pool
        self.token_to_kv_pool_allocator = allocator
        self.page_size = page_size
        self.match_results = list(match_results or [])
        self.dec_lock_ref_calls = []

    def cache_finished_req(self, *args, **kwargs):
        raise AssertionError("Streaming requests should not delegate to inner cache")

    def match_prefix(self, *args, **kwargs):
        if not self.match_results:
            raise AssertionError("Unexpected match_prefix call")
        return self.match_results.pop(0)

    def dec_lock_ref(self, node, *args, **kwargs):
        self.dec_lock_ref_calls.append(node)

    def supports_mamba(self):
        return False

    def sanity_check(self):
        return None


class _FakeReq:
    def __init__(
        self, session_id: str, req_pool_idx: int, committed: int, allocated: int
    ):
        self.rid = "turn"
        session = Session(0, session_id, streaming=True)
        session._active_streaming_req = cast(Req, self)
        self.session: Session | None = session
        self.req_pool_idx = req_pool_idx
        self.kv_committed_len = committed
        self.kv = ReqKvInfo(
            kv_allocated_len=allocated,
            swa_evicted_seqlen=0,
        )
        self.origin_input_ids = list(range(committed))
        self.origin_input_ids_unpadded = self.origin_input_ids
        self.full_untruncated_fill_ids = self.origin_input_ids
        self.output_ids = []
        self.multimodal_inputs = None
        self.extra_key = None
        self.last_node = None
        self.cache_protected_len = 0
        self.swa_uuid_for_lock = None
        self.mamba_pool_idx = None
        self.mamba_ping_pong_track_buffer = None
        self.mamba_next_track_idx = None
        self.mamba_last_track_seqlen = None
        self.mamba_branching_seqlen = None
        self.to_finish: FINISH_ABORT | None = None
        self.finished_reason: FINISH_ABORT | FINISH_LENGTH | None = None
        self.finished_len = None

    def finished(self) -> bool:
        return self.finished_reason is not None


def test_preabort_detaches_session_and_preserves_slot():
    """Pre-aborted req (to_finish set before match_prefix) is detached from
    the session: session=None, abort_req() called. Slot stays intact."""
    req_to_token = torch.arange(256, dtype=torch.int32).reshape(2, 128)
    req_to_token_pool = SimpleNamespace(req_to_token=req_to_token, free_slots=[])
    allocator = _FakeAllocator()
    inner = _FakeInnerCache(
        req_to_token_pool,
        allocator,
        page_size=16,
        match_results=[
            MatchResult(
                device_indices=torch.tensor([], dtype=torch.int64),
                last_device_node=None,
                last_host_node=None,
                best_match_node=None,
            )
        ],
    )
    tree_cache = StreamingSession(cast(BasePrefixCache, inner))
    tree_cache.slots["session-a"] = SessionSlot(
        req_pool_idx=0,
        kv_committed_len=48,
        kv=ReqKvInfo(kv_allocated_len=48, swa_evicted_seqlen=0),
        cache_protected_len=16,
    )

    # The scheduler may have restored the slot during an earlier attempt.
    req = _FakeReq("session-a", req_pool_idx=0, committed=48, allocated=48)
    req.to_finish = FINISH_ABORT("too long")

    result = tree_cache.match_prefix(
        cast(
            MatchPrefixParams,
            SimpleNamespace(req=req, key=SimpleNamespace(token_ids=list(range(64)))),
        )
    )

    # Req detached from session.
    assert req.session is None
    assert req.req_pool_idx is None
    assert req.kv is None
    # Slot untouched.
    slot = tree_cache.slots["session-a"]
    assert slot.req_pool_idx == 0
    assert slot.kv_committed_len == 48
    assert slot.kv is not None
    assert slot.kv.kv_allocated_len == 48
    assert len(result.device_indices) == 0


def test_first_mid_abort_nukes_ephemeral_slot():
    """First-request mid-processing abort: no slot exists yet, ephemeral
    slot is created from req state and nuked via release_session."""
    page_size = 1
    req_to_token = torch.arange(128, dtype=torch.int32).reshape(1, 128)
    req_to_token_pool = SimpleNamespace(req_to_token=req_to_token, free_slots=[])
    allocator = _FakeAllocator()
    inner = _FakeInnerCache(req_to_token_pool, allocator, page_size)
    tree_cache = StreamingSession(cast(BasePrefixCache, inner))

    # No slot exists yet (first request).
    req = _FakeReq("session-a", req_pool_idx=0, committed=0, allocated=20)
    req.finished_reason = FINISH_ABORT("input too long")

    tree_cache.cache_finished_req(cast(Req, req))

    # Slot must NOT be created.
    assert "session-a" not in tree_cache.slots
    # Transient pool slot freed.
    assert req.req_pool_idx is None
    assert req_to_token_pool.free_slots == [0]
    assert len(allocator.freed) == 1
    assert allocator.freed[0].tolist() == list(range(20))


def test_nth_mid_abort_nukes_session_slot():
    """Nth-request mid-processing abort: slot exists, restore_to_req ran.
    ALL KV is wiped (release_session). Slot is deleted. Token IDs stay
    in req_nodes for next turn's re-prefill."""
    page_size = 1
    req_to_token = torch.arange(256, dtype=torch.int32).reshape(2, 128)
    req_to_token_pool = SimpleNamespace(req_to_token=req_to_token, free_slots=[])
    allocator = _FakeAllocator()
    inner = _FakeInnerCache(req_to_token_pool, allocator, page_size)
    tree_cache = StreamingSession(cast(BasePrefixCache, inner))

    # Session already has a slot from a previous turn.
    tree_cache.slots["session-a"] = SessionSlot(
        req_pool_idx=0,
        kv_committed_len=50,
        kv=ReqKvInfo(kv_allocated_len=50, swa_evicted_seqlen=0),
        last_node=None,
        cache_protected_len=0,
    )

    # Mid-processing abort: req has the SESSION slot's pool_idx (restore_to_req ran).
    req = _FakeReq("session-a", req_pool_idx=0, committed=60, allocated=65)
    req.to_finish = FINISH_ABORT("out of memory while retracting")

    tree_cache.cache_finished_req(cast(Req, req), is_insert=False)

    # Slot wiped — deleted from slots dict.
    assert "session-a" not in tree_cache.slots
    # All KV freed: [0, 65) from release_session (slot extended to req's allocated).
    assert len(allocator.freed) == 1
    assert allocator.freed[0].tolist() == list(range(65))
    # Pool slot returned.
    assert req_to_token_pool.free_slots == [0]
    assert req.req_pool_idx is None
    assert req.session is not None and not req.session._inflight


def test_retract_releases_native_state_without_retiring_the_streaming_turn():
    pool = SimpleNamespace(req_to_token=torch.arange(8).reshape(1, 8), free_slots=[])
    allocator = _FakeAllocator()
    cache = StreamingSession(cast(BasePrefixCache, _FakeInnerCache(pool, allocator, 1)))
    req = _FakeReq("s", req_pool_idx=0, committed=3, allocated=3)
    session = req.session
    assert session is not None
    controller = SessionController(cache)
    controller.sessions["s"] = session
    close = CloseSessionReqInput(session_id="s")

    cache.cache_finished_req(cast(Req, req), is_insert=False)
    assert req.req_pool_idx is None
    assert pool.free_slots == [0]
    assert [tokens.tolist() for tokens in allocator.freed] == [[0, 1, 2]]
    assert session.owns_streaming_request(cast(Req, req))
    assert not session.req_nodes

    controller.close(close)
    controller.maybe_reap(now=2.0)
    assert session.close_on_finish
    assert controller.get("s") is session

    # Simulate a retry obtaining the returned row and finishing its turn.
    req.req_pool_idx = pool.free_slots.pop()
    req.kv = ReqKvInfo(kv_allocated_len=3, swa_evicted_seqlen=0)
    req.finished_reason = FINISH_LENGTH(0)
    cache.cache_finished_req(cast(Req, req))
    assert not session._inflight
    assert "s" in cache.slots
    assert list(session.req_nodes) == [req.rid]

    controller.maybe_reap(now=4.0)
    controller.close(close)
    assert controller.get("s") is None
    assert "s" not in cache.slots
    assert pool.free_slots == [0]
    assert [tokens.tolist() for tokens in allocator.freed] == [[0, 1, 2], [0, 1, 2]]


def test_preabort_without_a_slot_retires_the_streaming_turn():
    pool = SimpleNamespace(free_slots=[])
    cache = StreamingSession(
        cast(BasePrefixCache, _FakeInnerCache(pool, _FakeAllocator(), 1))
    )
    req = _FakeReq("s", req_pool_idx=0, committed=0, allocated=0)
    session = req.session
    assert session is not None
    req.to_finish = FINISH_ABORT("input rejected before allocation")
    assert cache.find_active_slot(cast(Req, req)) is None
    assert req.session is None
    assert not session._inflight


# Shrink tests removed: streaming sessions are append-only after the
# rollback fix in session_controller (rollback_aborted_req).  The shrink
# code path in cache_finished_req no longer exists.


def test_trim_overshoot_postcondition():
    """`_trim_overshoot` postcondition: every per-req KV field is capped at
    target = origin+finished_len, output_ids is truncated, and the tail
    KV slots are freed. Covers both non-SWA fields (kv_committed_len,
    kv_allocated_len, output_ids) and SWA bookkeeping (swa_evicted_seqlen)
    in one shot — same invariant `_free_tail` enforces on the match_prefix
    path.
    """
    page_size = 1
    req_to_token = torch.arange(128, dtype=torch.int32).reshape(1, 128)
    req_to_token_pool = SimpleNamespace(req_to_token=req_to_token, free_slots=[])
    allocator = _FakeAllocator()
    tree_cache = StreamingSession(
        cast(BasePrefixCache, _FakeInnerCache(req_to_token_pool, allocator, page_size))
    )

    # Overshoot scenario: origin=26, finished_len=12 -> target=38.
    # committed=40 (overshoot 2), allocated=44, swa_evicted=42 (> target),
    # output_ids extended to 14 by the overshoot round.
    req = _FakeReq("session-a", req_pool_idx=0, committed=40, allocated=44)
    req.origin_input_ids = list(range(26))
    req.output_ids = list(range(14))
    req.kv.swa_evicted_seqlen = 42

    tree_cache._trim_overshoot(cast(Req, req), finished_len=12)

    target = 38
    assert req.kv_committed_len == target
    assert req.kv.kv_allocated_len == target
    assert req.kv.swa_evicted_seqlen == target
    assert len(req.output_ids) == 12
    # Tail [38, 44) freed by _free_kv_aligned.
    assert len(allocator.freed) == 1
    assert allocator.freed[0].tolist() == list(range(38, 44))


def test_release_session_returns_only_allocated_lazy_mamba_slots():
    mamba_allocator = _FakeAllocator()
    kv_allocator = _FakeAllocator()
    pool = SimpleNamespace(
        req_to_token=torch.arange(8).reshape(1, 8),
        free_slots=[],
        mamba_allocator=mamba_allocator,
        enable_mamba_extra_buffer_lazy=True,
    )
    cache = StreamingSession(
        cast(BasePrefixCache, _FakeInnerCache(pool, kv_allocator, page_size=1))
    )
    cache.slots["session-a"] = SessionSlot(
        req_pool_idx=0,
        kv=ReqKvInfo(kv_allocated_len=3, swa_evicted_seqlen=0),
        mamba_pool_idx=torch.tensor(5),
        mamba_ping_pong_track_buffer=torch.tensor([-1, 6]),
        mamba_next_track_idx=1,
    )
    cache.release_session("session-a")
    cache.release_session("session-a")
    assert "session-a" not in cache.slots
    assert pool.free_slots == [0]
    assert [batch.tolist() for batch in kv_allocator.freed] == [[0, 1, 2]]
    assert [batch.tolist() for batch in mamba_allocator.freed] == [[5], [6]]


def test_empty_session_kv_record_is_skipped_by_accounting_and_release():
    mamba_allocator = _FakeAllocator()
    kv_allocator = _FakeAllocator()
    pool = SimpleNamespace(free_slots=[], mamba_allocator=mamba_allocator)
    cache = StreamingSession(
        cast(BasePrefixCache, _FakeInnerCache(pool, kv_allocator, page_size=1))
    )
    cache.slots["empty"] = SessionSlot(mamba_pool_idx=torch.tensor(4))

    assert cache.session_held_tokens() == 0
    assert cache.session_held_swa_tokens() == 0
    cache.release_session("empty")
    assert "empty" not in cache.slots
    assert not pool.free_slots
    assert not kv_allocator.freed
    assert [batch.tolist() for batch in mamba_allocator.freed] == [[4]]


def test_cache_attributes_are_read_and_written_on_inner_cache():
    inner = SimpleNamespace(
        req_to_token_pool=object(),
        token_to_kv_pool_allocator=_FakeAllocator(),
        page_size=1,
        disable=False,
        metrics_collector=None,
    )
    cache = StreamingSession(cast(BasePrefixCache, inner))
    replacements = {
        "req_to_token_pool": object(),
        "token_to_kv_pool_allocator": _FakeAllocator(),
        "page_size": 16,
        "disable": True,
        "metrics_collector": object(),
    }
    for name, value in replacements.items():
        assert getattr(cache, name) is getattr(inner, name)
        setattr(cache, name, value)
        assert getattr(inner, name) is value
        assert getattr(cache, name) is value

    inner.page_size = 32
    assert cache.page_size == 32


def test_abort_queued_streaming_turn_releases_admission():
    from sglang.srt.disaggregation.utils import DisaggregationMode
    from sglang.srt.managers.io_struct import AbortReq
    from sglang.srt.managers.scheduler import Scheduler

    session = Session(0, "session-a", streaming=True)
    request = SimpleNamespace(rid="turn", session=session, mamba_pool_idx=None)
    session._active_streaming_req = cast(Req, request)
    output = Mock()
    scheduler = SimpleNamespace(
        chunked_req=None,
        waiting_queue=[request],
        enable_hicache_storage=False,
        ipc_channels=SimpleNamespace(send_to_tokenizer=output),
        disaggregation_mode=DisaggregationMode.NULL,
        dllm_config=None,
        grammar_manager=Mock(),
        ps=SimpleNamespace(pp_size=1),
        running_batch=None,
        last_batch=None,
    )
    Scheduler.abort_request(cast(Scheduler, scheduler), AbortReq(rid="turn"))
    assert not session._inflight
    assert not scheduler.waiting_queue
    reply, source = output.send_output.call_args.args
    assert reply.rid == "turn"
    assert source is request


def test_radix_disabled_still_matches_the_streaming_prefix():
    """Ordinary radix cache is disabled, but the session prefix still matches.

    The inner fake asserts on any fallback, so a returned MatchResult proves the
    StreamingSession entry handled the request itself.
    """
    req_to_token = torch.arange(256, dtype=torch.int32).reshape(2, 128)
    pool = SimpleNamespace(req_to_token=req_to_token, free_slots=[])
    inner = _FakeInnerCache(pool, _FakeAllocator(), page_size=1)
    inner.disable = True
    cache = StreamingSession(cast(BasePrefixCache, inner))
    cache.slots["s"] = SessionSlot(
        req_pool_idx=0,
        kv_committed_len=4,
        kv=ReqKvInfo(kv_allocated_len=4, swa_evicted_seqlen=0),
    )
    req = _FakeReq("s", req_pool_idx=0, committed=4, allocated=4)

    result = cache.match_prefix(
        cast(
            MatchPrefixParams,
            SimpleNamespace(req=req, key=SimpleNamespace(token_ids=list(range(8)))),
        )
    )

    assert cache.disable is True
    assert result.device_indices.tolist() == [0, 1, 2, 3]
    assert req.kv_committed_len == 4
    assert "s" in cache.slots


_SENTINEL = object()


def test_plain_request_keeps_the_inner_cache_path():
    """No session (or a non-streaming one) must not touch session slots."""
    pool = SimpleNamespace(req_to_token=torch.arange(8).reshape(1, 8), free_slots=[])
    inner = _FakeInnerCache(pool, _FakeAllocator(), page_size=1, match_results=[_SENTINEL])
    finished = []
    inner.cache_finished_req = lambda *args, **kwargs: finished.append(args[0])
    cache = StreamingSession(cast(BasePrefixCache, inner))

    plain = SimpleNamespace(rid="plain", session=None)
    result = cache.match_prefix(
        cast(
            MatchPrefixParams,
            SimpleNamespace(req=plain, key=SimpleNamespace(token_ids=[1, 2])),
        )
    )
    assert result is _SENTINEL

    cache.cache_finished_req(cast(Req, plain))
    non_streaming = SimpleNamespace(rid="turn", session=Session(0, "s", streaming=False))
    cache.cache_finished_req(cast(Req, non_streaming))
    assert finished == [plain, non_streaming]
    assert not cache.slots


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
