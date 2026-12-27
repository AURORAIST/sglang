"""The streaming cache keeps a finished commit segment's native state.

Every segment of a commit payload is a native request of its own, so its KV rows
and its recurrent (mamba) state are detached the moment it finishes. Keeping them
in a commit slot is what lets the next segment extend the payload instead of
prefilling it from zero.
"""

from array import array
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.session.streaming_session import StreamingSession

PAYLOAD = tuple(range(96))
FIRST = "memt|s1|commit:64|n1"
SECOND = "memt|s1|commit:32|n2"


class _Key:
    """Only its length is read by the streaming match."""

    def __init__(self, length: int):
        self.length = length

    def __len__(self) -> int:
        return self.length


class FakeInner:
    """The allocator and lock boundaries the slot release actually touches."""

    page_size = 1

    def __init__(self):
        self.req_to_token_pool = SimpleNamespace(
            req_to_token=torch.arange(4 * 128).reshape(4, 128),
            free_slots=[],
        )
        self.freed = []
        self.token_to_kv_pool_allocator = SimpleNamespace(free=self.freed.append)
        self.locked = []

    def dec_lock_ref(self, node, params=None):
        self.locked.append(node)


class _Segment:
    """The native request fields a finishing commit segment is read through."""

    def __init__(
        self,
        rid,
        input_ids,
        *,
        pool_idx,
        committed,
        allocated,
        mamba,
        finished,
    ):
        self.rid = rid
        self.origin_input_ids = array("q", input_ids)
        self.output_ids = array("q")
        self.finished_len = None
        self.req_pool_idx = pool_idx
        self.kv_committed_len = committed
        self.kv = SimpleNamespace(kv_allocated_len=allocated, swa_evicted_seqlen=0)
        self.last_node = None
        self.cache_protected_len = 0
        self.swa_uuid_for_lock = None
        self.mamba_pool_idx = mamba
        self.mamba_ping_pong_track_buffer = None
        self.mamba_next_track_idx = None
        self.mamba_last_track_seqlen = committed
        self.mamba_branching_seqlen = None
        self.finished_reason = "length" if finished else None
        self.to_finish = None
        self.session = None

    def finished(self) -> bool:
        return self.finished_reason is not None


def segment(
    rid,
    input_ids,
    *,
    pool_idx=1,
    committed=0,
    allocated=0,
    mamba=None,
    finished=True,
):
    return _Segment(
        rid,
        input_ids,
        pool_idx=pool_idx,
        committed=committed,
        allocated=allocated,
        mamba=mamba,
        finished=finished,
    )


def build():
    inner = FakeInner()
    return StreamingSession(inner), inner


def keep_first_segment(cache, *, allocated=64, mamba=None):
    req = segment(
        FIRST, PAYLOAD[:64], committed=64, allocated=allocated, mamba=mamba
    )
    assert cache.try_cache_finished_req(req) is True
    assert req.req_pool_idx is None and req.kv is None
    return req


def test_a_finished_segment_keeps_its_native_state():
    cache, inner = build()

    keep_first_segment(cache, mamba=torch.tensor([7]))

    slot = cache.commit_slot("s1")
    assert slot is not None
    # The identity is the whole payload carried so far: the next segment is
    # checked against it before any of these rows are handed over.
    assert slot.prefix_token_ids == PAYLOAD[:64]
    assert slot.kv_committed_len == 64
    assert slot.mamba_pool_idx is not None
    assert slot.mamba_last_track_seqlen == 64
    # Nothing was returned: the rows are still held for the next segment.
    assert inner.freed == []
    assert inner.req_to_token_pool.free_slots == []


def test_the_next_segment_extends_the_kept_state():
    cache, inner = build()
    keep_first_segment(cache, mamba=torch.tensor([7]))
    second = segment(
        SECOND, PAYLOAD, committed=0, allocated=96, mamba=None
    )

    result = cache.match_prefix(MatchPrefixParams(key=_Key(len(PAYLOAD)), req=second))

    # The carried prefix *is* the matched prefix, so the model runs only the new
    # tokens at positions 64..95 and continues the recurrent state.
    assert len(result.device_indices) == 64
    assert second.kv_committed_len == 64
    assert second.req_pool_idx == 1
    assert second.mamba_pool_idx is not None
    assert second.mamba_last_track_seqlen == 64
    assert inner.freed == []


def test_the_unwritten_tail_is_returned_before_the_next_segment():
    cache, inner = build()
    keep_first_segment(cache, allocated=70)

    second = segment(SECOND, PAYLOAD, committed=0, allocated=96)
    cache.match_prefix(MatchPrefixParams(key=_Key(len(PAYLOAD)), req=second))

    assert [len(freed) for freed in inner.freed] == [6]
    assert second.kv.kv_allocated_len == 64


def test_a_segment_that_does_not_carry_the_kept_prefix_drops_it():
    cache, inner = build()
    keep_first_segment(cache)
    # A different payload: continuing from these rows would start from state the
    # model never had.
    other = segment(SECOND, tuple(range(1000, 1032)), committed=0, allocated=32)

    assert (
        cache.try_match_prefix(MatchPrefixParams(key=_Key(len(PAYLOAD)), req=other))
        is None
    )

    assert cache.commit_slot("s1") is None
    assert [len(freed) for freed in inner.freed] == [64]


def test_a_failed_segment_returns_the_rows_it_adopted_exactly_once():
    cache, inner = build()
    keep_first_segment(cache)
    # The second segment adopted the same row and was aborted mid-prefill.
    failed = segment(
        SECOND, PAYLOAD, committed=96, allocated=96, finished=False
    )

    assert cache.try_cache_finished_req(failed) is True

    assert cache.commit_slot("s1") is None
    assert [len(freed) for freed in inner.freed] == [96]


def test_the_kept_state_is_not_visible_to_a_conversation_turn():
    """A commit slot is candidate state, not the conversation's KV."""
    cache, _ = build()
    keep_first_segment(cache)

    assert cache.has_slot("s1") is False
    # It still holds real rows, so resource accounting must see it.
    assert cache.session_held_tokens() == 64
    assert cache.session_held_req_count() == 1


def test_discarding_the_kept_state_returns_every_row():
    cache, inner = build()
    keep_first_segment(cache, mamba=torch.tensor([7]))

    assert cache.discard_commit_slot("s1") is True

    assert [len(freed) for freed in inner.freed] == [64]
    assert inner.req_to_token_pool.free_slots == [1]
    assert cache.discard_commit_slot("s1") is False
    assert cache.session_held_tokens() == 0

