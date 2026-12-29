from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from itertools import chain
from typing import TYPE_CHECKING, Any, Dict, Optional

import torch

from sglang.srt.debug import probe
from sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    DecLockRefParams,
    DecLockRefResult,
    EvictParams,
    EvictResult,
    IncLockRefResult,
    InitLoadBackParams,
    MatchPrefixParams,
    MatchResult,
)
from sglang.srt.memory.protocol import prefix_fingerprint as _fingerprint
from sglang.srt.memory.runtime.features import Features
commit_continuation = Features.commit_continuation
from sglang.srt.utils.common import ceil_align

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req, ReqKvInfo
    from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool


logger = logging.getLogger(__name__)


class _VirtualNode:
    """Sentinel node for streaming session requests.

    Passed to inc_lock_ref / dec_lock_ref so the cache can distinguish
    streaming-session locks (no-op) from real radix-tree locks (forwarded).
    """

    pass


def _detach_native_state(req: Req) -> None:
    req.req_pool_idx = None
    req.kv = None
    req.mamba_pool_idx = None
    req.mamba_ping_pong_track_buffer = None
    req.mamba_next_track_idx = None
    req.mamba_last_track_seqlen = None
    req.mamba_branching_seqlen = None


def commit_session(req) -> Optional[str]:
    """The session of a commit segment, or None for every other request."""
    from sglang.srt.memory.protocol import MemoryRequest, is_memt_rid

    if not is_memt_rid(req.rid):
        return None
    try:
        request = MemoryRequest.from_rid(req.rid)
    except ValueError:
        return None
    return request.session if request.operation == "commit" else None


@dataclass
class SessionSlot:
    """Holds KV state between streaming session turns."""

    virtual_node: _VirtualNode = field(default_factory=_VirtualNode)

    # KV pool state (None means no KV is currently held by this slot)
    req_pool_idx: Optional[int] = None
    kv_committed_len: int = 0
    kv: Optional[ReqKvInfo] = None

    # Published session-memory version this KV was computed against. A publish
    # bumps the session's version, so a mismatch means these rows are stale.
    memory_version: int = 0

    # Shadow rows are computed outside the native conversation. Keep their exact
    # warm prefix so a later request cannot hit them with different token IDs.
    prefix_token_ids: Optional[tuple[int, ...]] = None

    # First req's radix tree node (for dec_lock_ref on session close)
    last_node: Any = None
    cache_protected_len: int = 0
    swa_uuid_for_lock: Optional[int] = None

    # Mamba states
    mamba_pool_idx: Any = None
    mamba_ping_pong_track_buffer: Any = None
    mamba_next_track_idx: Any = None
    mamba_last_track_seqlen: Any = None
    mamba_branching_seqlen: Any = None

    @property
    def is_holding_kv(self) -> bool:
        """Whether this slot currently holds KV pool resources."""
        return self.kv is not None

    def save_from_req(self, req: Req, is_first: bool):
        """Save KV state from a finishing request into this slot."""
        self.req_pool_idx = req.req_pool_idx
        self.kv_committed_len = req.kv_committed_len
        self.kv = copy.copy(req.kv)

        if is_first:
            self.last_node = req.last_node
            self.cache_protected_len = req.cache_protected_len
            self.swa_uuid_for_lock = req.swa_uuid_for_lock

        self.mamba_pool_idx = req.mamba_pool_idx
        self.mamba_ping_pong_track_buffer = req.mamba_ping_pong_track_buffer
        self.mamba_next_track_idx = req.mamba_next_track_idx
        self.mamba_last_track_seqlen = req.mamba_last_track_seqlen
        self.mamba_branching_seqlen = req.mamba_branching_seqlen

        # Ownership has transferred to the slot. Null *all* of the req's
        # references so any later alloc()/free path that inspects the req
        # (e.g. the alloc-skip check on `req.mamba_ping_pong_track_buffer
        # is None`, or the retract cleanup) sees no dangling pointers
        # into slot-owned tensors. Without this the alloc path can decide
        # the req still has a ping-pong buffer and skip alloc, causing
        # the slot's tensor to be reused by a new req and leaked when
        # the slot is later freed.
        _detach_native_state(req)

    def restore_to_req(self, req: Req):
        """Restore KV state from this slot into an incoming request."""
        req.req_pool_idx = self.req_pool_idx
        req.kv_committed_len = self.kv_committed_len
        if self.prefix_token_ids is not None:
            # Only the tokens this slot can prove are safe to hand over. A
            # promoted shadow verifies its warmed prefix, but the slot grows as
            # later turns append, and those extra rows were never matched
            # against the request. Reusing them after a rewrite would continue
            # from state the model never had, so the surplus is recomputed.
            req.kv_committed_len = min(
                req.kv_committed_len, len(self.prefix_token_ids)
            )
        req.kv = copy.copy(self.kv)
        req.swa_uuid_for_lock = self.swa_uuid_for_lock

        req.mamba_pool_idx = self.mamba_pool_idx
        req.mamba_ping_pong_track_buffer = self.mamba_ping_pong_track_buffer
        req.mamba_next_track_idx = self.mamba_next_track_idx
        req.mamba_last_track_seqlen = self.mamba_last_track_seqlen
        req.mamba_branching_seqlen = self.mamba_branching_seqlen

        # NOTE: req_pool_idx and mamba_pool_idx are intentionally NOT cleared
        # from the slot. During chunked prefill, a request may be rejected by
        # the scheduler (e.g. budget exhausted) and retried in the next cycle.
        # Each retry calls match_prefix -> restore_to_req again, so the slot
        # must remain intact for idempotent restoration.


def _forward_cache_attribute(name: str) -> property:
    def get(cache: StreamingSession):
        return getattr(cache.inner, name)

    def set_value(cache: StreamingSession, value: object) -> None:
        setattr(cache.inner, name, value)

    return property(get, set_value)


def prefix_fingerprint(token_ids) -> dict:
    """Stable identity of the prefix a warm-up was built from.

    A client reproduces it from its own ids: ``sha256`` over the decimal ids
    joined by commas, truncated to 16 hex characters. Comparing it with the
    head of the next request is the only honest reuse signal, because a
    streaming slot never compares token ids itself.

    The definition lives in :mod:`sglang.srt.memory.protocol` so the memory
    layer can price and audit a warm-up without importing this cache; it is
    re-exported here for the callers that already look for it in this module.
    """
    return _fingerprint(token_ids)


class StreamingSession(BasePrefixCache):
    """Adds streaming-session KV save/restore on top of any BasePrefixCache.

    Works both as an external wrapper (``StreamingSession(RadixCache(...))``)
    and in embedded composition (``StreamingSession(inner=self)``). For the
    embedded case, the composing cache must pre-check dispatch conditions
    (``find_active_slot`` / ``has_slot``) so the internal
    fall-through to ``self.inner.xxx`` never fires -- otherwise it recurses.
    """

    def __init__(self, inner: BasePrefixCache):
        self.inner = inner
        self.slots: Dict[str, SessionSlot] = {}
        # Current published memory version per session; absent means "not a
        # memory session", which leaves native behaviour untouched.
        self.memory_versions: Dict[str, int] = {}
        # Version each admitted request reads, keyed by request id. A request
        # whose session was published over while it ran must not cache its rows
        # under the new version, because they were computed from the old state.
        self.admission_versions: Dict[str, int] = {}
        # Candidate-backed rows stay invisible until their publish version is
        # installed. They are accounted separately from the published slots.
        self.shadow_slots: Dict[str, SessionSlot] = {}
        self.shadow_versions: Dict[str, int] = {}
        self.shadow_prefixes: Dict[str, tuple[int, ...]] = {}
        # A commit delivered in several segments keeps the native state its last
        # finished segment ended with, so the next segment extends that state
        # instead of prefilling the payload from zero. Separate from ``slots``:
        # a commit candidate is not the conversation's KV.
        self.commit_slots: Dict[str, SessionSlot] = {}
        # Set by SessionMemory: a promoted shadow only counts as reused once a
        # request actually reads the rows, not when the publish installs them.
        self.on_slot_restored = None

    def set_memory_version(
        self, session_id: Optional[str], version: Optional[int]
    ) -> None:
        """Record the session's published memory version (None forgets it).

        Existing slots keep the version they were built with, so a later
        publish makes them unusable instead of silently rewriting history.
        """
        if session_id is None:
            return
        if version is None:
            self.memory_versions.pop(session_id, None)
        else:
            self.memory_versions[session_id] = version

    def prepare_shadow_slot(
        self, session_id: str, version: int, prefix_token_ids
    ) -> None:
        """Describe the candidate rows an internal prefill is about to build."""
        self.discard_shadow_slot(session_id)
        self.shadow_versions[session_id] = version
        self.shadow_prefixes[session_id] = tuple(prefix_token_ids)

    def discard_shadow_slot(self, session_id: str) -> bool:
        self.shadow_versions.pop(session_id, None)
        self.shadow_prefixes.pop(session_id, None)
        slot = self.shadow_slots.pop(session_id, None)
        if slot is None:
            return False
        self._release_slot(slot)
        return True

    def promote_shadow_slot(self, session_id: str, version: int) -> bool:
        """Atomically make completed candidate rows the session's published KV."""
        self.shadow_versions.pop(session_id, None)
        self.shadow_prefixes.pop(session_id, None)
        slot = self.shadow_slots.pop(session_id, None)
        if slot is None:
            return False
        if probe.enabled():
            probe.event(
                "streaming_session.py:promote_shadow_slot",
                "[DEBUG] shadow promotion candidate",
                {
                    "session": session_id,
                    "slot_version": slot.memory_version,
                    "publish_version": version,
                    "slot_id": id(slot),
                    "kv_committed_len": slot.kv_committed_len,
                    "prefix": prefix_fingerprint(slot.prefix_token_ids),
                },
                hypothesis="B",
                run_id="pre-fix",
            )
        if slot.memory_version != version:
            self._release_slot(slot)
            return False
        self.discard_slot(session_id)
        self.slots[session_id] = slot
        logger.info(
            "Shadow KV promoted: %s version=%d tokens=%d",
            session_id,
            version,
            slot.kv_committed_len,
        )
        return True

    def _new_slot(self, session_id: str) -> SessionSlot:
        slot = SessionSlot(
            memory_version=self.memory_versions.get(session_id, 0)
        )
        self.slots[session_id] = slot
        return slot

    # Expose the writable fields required by the cache interface. At runtime,
    # descriptors keep their values in the wrapped cache.
    if TYPE_CHECKING:
        req_to_token_pool: ReqToTokenPool
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator
        page_size: int
        disable: bool
    else:
        req_to_token_pool = _forward_cache_attribute("req_to_token_pool")
        token_to_kv_pool_allocator = _forward_cache_attribute(
            "token_to_kv_pool_allocator"
        )
        page_size = _forward_cache_attribute("page_size")
        disable = _forward_cache_attribute("disable")
        metrics_collector = _forward_cache_attribute("metrics_collector")

    # -- Condition helpers (used by embedded-mode callers for pre-dispatch) --

    def has_slot(self, session_id: str) -> bool:
        return session_id in self.slots

    def any_holding_kv(self) -> bool:
        return any(s.is_holding_kv for s in self._held_slots())

    def _held_slots(self):
        return chain(
            self.slots.values(),
            self.shadow_slots.values(),
            self.commit_slots.values(),
        )

    # -- Try-handle entries for composition (see class docstring) --

    def try_inc_lock_ref(self, node: Any) -> Optional[IncLockRefResult]:
        """No-op lock if ``node`` is a session-internal sentinel; returns
        None to tell the caller to run its raw tree lock path."""
        if isinstance(node, _VirtualNode):
            return IncLockRefResult()
        return None

    def try_dec_lock_ref(
        self, node: Any, params: Optional[DecLockRefParams] = None
    ) -> Optional[DecLockRefResult]:
        if isinstance(node, _VirtualNode):
            return DecLockRefResult()
        return None

    def peek_query_prefix_len(self, req: Req) -> Optional[int]:
        """Read the current streaming prefix without borrowing a row or mutating KV.

        A preview is never a cache hit. Only try_match_prefix may hand out
        native state. Unknown or unsupported layouts deliberately return None.
        """
        session = getattr(req, "session", None)
        if (session is None or not session.owns_streaming_request(req)
                or req.to_finish is not None or req.output_ids
                or getattr(req, "input_embeds", None) is not None
                or getattr(req, "positional_embed_overrides", None) is not None
                or getattr(req, "return_logprob", False)):
            return None
        sid = session.session_id
        slot = self.slots.get(sid)
        if slot is None or not slot.is_holding_kv:
            return 0
        if (slot.req_pool_idx is None or slot.kv_committed_len < 0
                or slot.memory_version != self.memory_versions.get(sid, slot.memory_version)):
            return None
        ids = req.origin_input_ids
        limit = min(slot.kv_committed_len, max(0, len(ids)-1))
        required = slot.prefix_token_ids
        if required is not None:
            if tuple(ids[:len(required)]) != required:
                return None
            limit = min(limit, len(required))
        if limit < slot.cache_protected_len:
            return None
        return limit

    def find_active_slot(self, req: Optional[Req]) -> Optional[SessionSlot]:
        """Returns an active slot for this req, or None.

        Side effect: if req is pre-aborted (to_finish set, e.g. input too
        long), detach it from the session so cache_finished_req treats it
        as a normal req. The slot stays intact for the next request.
        """
        if req is None:
            return None
        session = req.session
        if session is None or not session.owns_streaming_request(req):
            return None
        slot = self.slots.get(session.session_id)
        if req.to_finish is not None:
            # An earlier scheduling attempt may already have restored this
            # slot. Drop the borrowed references before taking the raw path.
            if (
                slot is not None
                and slot.req_pool_idx is not None
                and req.req_pool_idx == slot.req_pool_idx
            ):
                _detach_native_state(req)
                req.kv_committed_len = 0
            session.abort_req(req)
            req.session = None
            return None
        if slot is None or slot.kv is None:
            return None
        required_prefix = slot.prefix_token_ids
        if required_prefix is not None and tuple(
            req.origin_input_ids[: len(required_prefix)]
        ) != required_prefix:
            # A promoted shadow is reusable only by the exact prefix it warmed.
            self.discard_slot(session.session_id)
            return None
        current = self.memory_versions.get(session.session_id, slot.memory_version)
        if probe.enabled():
            probe.event(
                "streaming_session.py:find_active_slot",
                "[DEBUG] restore candidate",
                {
                    "session": session.session_id,
                    "rid": req.rid,
                    "slot_version": slot.memory_version,
                    "current_version": current,
                    "slot_id": id(slot),
                    "kv_committed_len": slot.kv_committed_len,
                    "slot_prefix": prefix_fingerprint(required_prefix),
                    "input": prefix_fingerprint(req.origin_input_ids),
                },
                hypothesis="B",
                run_id="pre-fix",
            )
        if slot.memory_version != current:
            # Memory is injected into the hidden stream of every full-attention
            # layer, so the K/V of every layer above the first memory layer is a
            # function of the memory state at compute time. A publish therefore
            # changes those rows at every position: matching token ids do not
            # make them a valid prefix. Reusing them would continue from state
            # the model never had, so a version mismatch always recomputes.
            self.discard_slot(session.session_id)
            return None
        return slot

    def commit_slot(self, session_id: str) -> Optional[SessionSlot]:
        """The native state the last finished commit segment ended with."""
        return self.commit_slots.get(session_id)

    def discard_commit_slot(self, session_id: str) -> bool:
        """Return a commit segment's rows without touching the session's KV."""
        slot = self.commit_slots.pop(session_id, None)
        if slot is None:
            return False
        self._release_slot(slot)
        return True

    def find_commit_slot(self, req: Req) -> Optional[SessionSlot]:
        """The slot a commit segment continues, or None.

        Each segment is a separate native request, so its predecessor's rows and
        recurrent state are no longer owned by any request. They are kept here
        instead of being released, which is what turns the segment into an
        ordinary prefix extension. The carried tokens are the identity: rows
        built from a different payload must not be continued.
        """
        session_id = commit_session(req)
        if session_id is None or not commit_continuation():
            return None
        slot = self.commit_slots.get(session_id)
        if slot is None or slot.kv is None:
            return None
        prefix = slot.prefix_token_ids
        if prefix is None or tuple(req.origin_input_ids[: len(prefix)]) != prefix:
            logger.warning(
                "Commit continuation dropped for %s: the request does not carry the "
                "prefix the previous segment ended with",
                session_id,
            )
            self.discard_commit_slot(session_id)
            return None
        return slot

    # -- BasePrefixCache abstract methods --

    def reset(self):
        self.slots.clear()
        self.shadow_slots.clear()
        self.shadow_versions.clear()
        self.shadow_prefixes.clear()
        self.commit_slots.clear()
        self.inner.reset()

    # -- Streaming entries: contract with embedded composers (e.g.
    # UnifiedRadixCache) is a uniform "try_handle_*" pattern. Each method
    # executes the streaming body if applicable and signals whether the
    # caller still needs to run its raw path.

    def try_match_prefix(self, params: MatchPrefixParams) -> Optional[MatchResult]:
        """Returns a MatchResult iff the request hits an active session slot;
        otherwise None (caller falls back to its raw match)."""
        req = params.req
        if req is None:
            return None
        commit = commit_session(req)
        slot = (
            self.find_commit_slot(req)
            if commit is not None
            else self.find_active_slot(req)
        )
        if slot is None:
            return None

        if commit is None and probe.should_bypass_shadow_restore(
            req.session.session_id, slot.prefix_token_ids
        ):
            probe.event(
                "streaming_session.py:try_match_prefix",
                "[DEBUG] test-only shadow restore bypass",
                {
                    "session": req.session.session_id,
                    "rid": req.rid,
                    "slot_id": id(slot),
                    "kv_committed_len": slot.kv_committed_len,
                    "prefix": prefix_fingerprint(slot.prefix_token_ids),
                },
                hypothesis="F",
            )
            self.discard_slot(req.session.session_id)
            return None

        avoided_full_prefill = (
            req.session is not None and req.session.committed_origin_len is None
        )
        slot.restore_to_req(req)
        if probe.enabled():
            probe.event(
                "streaming_session.py:try_match_prefix",
                "[DEBUG] native state restored",
                {
                    "session": (
                        commit if req.session is None else req.session.session_id
                    ),
                    "rid": req.rid,
                    "slot_id": id(slot),
                    "req_kv_committed_len": req.kv_committed_len,
                    "slot_kv_committed_len": slot.kv_committed_len,
                    "mamba_pool_idx": str(req.mamba_pool_idx),
                    "mamba_next_track_idx": str(req.mamba_next_track_idx),
                    "mamba_last_track_seqlen": str(req.mamba_last_track_seqlen),
                },
                hypothesis="D",
                run_id="pre-fix",
            )
        if commit is None and self.on_slot_restored is not None:
            # The rows are consumed here, so this is the only honest reuse
            # signal; counting the publish instead would count wasted warm-ups.
            self.on_slot_restored(
                req.session.session_id,
                avoided_full_prefill=avoided_full_prefill,
            )

        # token_ids = get_fill_ids()[:input_len-1] (1-token logit reserve
        # already applied). min handles retract retry where committed_len
        # can exceed len(token_ids) by 1.
        prefix_len = min(req.kv_committed_len, len(params.key))

        # Streaming sessions are append-only (session_controller rollback
        # ensures req_nodes always points to the last successful req).
        assert prefix_len >= slot.cache_protected_len, (
            f"streaming session prefix shrank: {prefix_len=} < "
            f"{slot.cache_protected_len=}"
        )

        # Free orphaned tail: alloc_for_extend will overwrite
        # req_to_token[prefix_len:] with new indices. The range
        # [prefix_len, kv_allocated_len) has stale indices from the
        # previous turn's decode (e.g. alloc-commit gap on retract,
        # or speculative draft tokens).
        self._free_tail(slot, req, prefix_len)

        pool_idx = req.req_pool_idx
        assert pool_idx is not None, "A restored KV record must have a request pool row"
        device_indices = self.req_to_token_pool.req_to_token[pool_idx, :prefix_len].to(
            dtype=torch.int64
        )

        return MatchResult(
            device_indices=device_indices,
            last_device_node=slot.virtual_node,
            last_host_node=slot.virtual_node,
            best_match_node=slot.virtual_node,
            cache_protected_len=slot.cache_protected_len,
        )

    def _cache_shadow_req(self, req: Req, **kwargs) -> None:
        """Take ownership of an internal candidate-prefill request's native rows."""
        from sglang.srt.managers.schedule_batch import FINISH_ABORT
        from sglang.srt.memory.protocol import MemoryRequest

        session_id = MemoryRequest.from_rid(req.rid).session
        version = self.shadow_versions.get(session_id)
        prefix = self.shadow_prefixes.get(session_id)
        self.discard_shadow_slot(session_id)
        if req.kv is None:
            self.inner.cache_finished_req(req, is_insert=False, **kwargs)
            return

        reason = req.finished_reason or req.to_finish
        invalid = (
            version is None
            or prefix is None
            or isinstance(reason, FINISH_ABORT)
            or not req.finished()
        )
        if invalid:
            # save_from_req transfers every native reference, so the ordinary
            # slot release path also covers non-session shadow requests.
            scratch = SessionSlot()
            scratch.save_from_req(req, is_first=True)
            self._release_slot(scratch)
            return

        slot = SessionSlot(memory_version=version, prefix_token_ids=prefix)
        req_kv = req.kv
        finished_len = (
            req.finished_len if req.finished_len is not None else len(req.output_ids)
        )
        target = len(req.origin_input_ids) + finished_len
        self._trim_overshoot(req, finished_len)
        slot.save_from_req(req, is_first=True)
        slot.kv_committed_len = min(target, req_kv.kv_allocated_len)
        probe.emit_session_state(
            "streaming_session.py:_cache_shadow_req",
            session=session_id,
            rid=req.rid,
            operation="shadow",
            kv_committed_len=slot.kv_committed_len,
            slot=slot,
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
        )
        self.shadow_slots[session_id] = slot
        self.shadow_versions[session_id] = version
        self.shadow_prefixes[session_id] = prefix
        logger.info(
            "Shadow KV ready: %s version=%d tokens=%d",
            session_id,
            version,
            slot.kv_committed_len,
        )

    def _cache_commit_req(self, req: Req, **kwargs) -> None:
        """Take ownership of one finished commit segment's native rows.

        The next segment of the same payload needs exactly this state: the KV rows
        and the recurrent (mamba) state at the segment boundary. Retaining them is
        what makes n segments extend one prefix instead of each prefilling from
        zero. The rows never enter the shared tree: they belong to an unpublished
        candidate, like a shadow warm-up.
        """
        from sglang.srt.managers.schedule_batch import FINISH_ABORT
        from sglang.srt.memory.protocol import MemoryRequest

        session_id = MemoryRequest.from_rid(req.rid).session
        slot = self.commit_slots.pop(session_id, None)
        if req.kv is None or req.req_pool_idx is None:
            # The segment never allocated, so it hands over no state of its own;
            # the rows the previous segment left go back with it.
            if slot is not None:
                self._release_slot(slot)
            self.inner.cache_finished_req(req, is_insert=False, **kwargs)
            return

        reason = req.finished_reason or req.to_finish
        if isinstance(reason, FINISH_ABORT) or not req.finished():
            # Nothing continues from a failed segment. A request that adopted the
            # previous rows returns them itself, so the popped slot must not free
            # them again.
            if slot is not None and slot.req_pool_idx != req.req_pool_idx:
                self._release_slot(slot)
            scratch = SessionSlot()
            scratch.save_from_req(req, is_first=True)
            self._release_slot(scratch)
            return

        if slot is not None and slot.req_pool_idx != req.req_pool_idx:
            # This segment did not extend the previous rows, so nothing can read
            # them any more.
            self._release_slot(slot)
            slot = None
        is_first = slot is None
        if is_first:
            slot = SessionSlot(
                memory_version=self.memory_versions.get(session_id, 0)
            )
        # Everything the payload has carried so far, including this segment; the
        # dummy token of a prefill-only request was never prefilled, so neither
        # the committed length nor the identity includes it.
        committed = min(
            len(req.origin_input_ids), req.kv_committed_len, req.kv.kv_allocated_len
        )
        slot.save_from_req(req, is_first=is_first)
        slot.memory_version = self.memory_versions.get(session_id, slot.memory_version)
        slot.kv_committed_len = committed
        slot.prefix_token_ids = tuple(req.origin_input_ids)[:committed]
        self.commit_slots[session_id] = slot
        logger.info("Commit segment retained: %s tokens=%d", session_id, committed)

    def try_cache_finished_req(
        self, req: Req, is_insert: bool = True, **kwargs
    ) -> bool:
        """Retire or release the native state for a streaming request.
        Returns True if handled; False means caller runs its raw path."""
        from sglang.srt.memory.protocol import is_shadow_rid

        if is_shadow_rid(req.rid):
            self._cache_shadow_req(req, **kwargs)
            return True
        if commit_continuation() and commit_session(req) is not None:
            self._cache_commit_req(req, **kwargs)
            return True
        session = req.session
        if session is None or not session.streaming:
            return False
        assert session.owns_streaming_request(
            req
        ), "Streaming request is no longer active"

        from sglang.srt.managers.schedule_batch import FINISH_ABORT

        req_kv = req.kv
        assert req_kv is not None, "A finishing streaming request must own KV"
        session_id = session.session_id
        current = self.memory_versions.get(session_id)
        admitted = self.admission_versions.pop(req.rid, None)
        if admitted is not None and current is not None and admitted != current:
            # The session's state was published over while this request ran, so
            # its rows belong to a state nobody may read again. Hand this
            # request's native state to the slot and release it once, so the
            # pool rows go back exactly where they came from.
            slot = self.slots.get(session_id)
            if slot is not None and (
                slot.req_pool_idx is None or slot.req_pool_idx != req.req_pool_idx
            ):
                # A different row: releasing it and this request's row in one
                # slot would free the former without returning the latter.
                self.discard_slot(session_id)
                slot = None
            is_first = slot is None
            if is_first:
                slot = self._new_slot(session_id)
            slot.save_from_req(req, is_first=is_first)
            self.release_session(session_id)
            _detach_native_state(req)
            if isinstance(req.finished_reason or req.to_finish, FINISH_ABORT):
                session.abort_req(req)
            else:
                session.finish_req(req)
            return True
        slot = self.slots.get(session_id)
        # A slot whose rows this request did not adopt still owns KV, Mamba
        # state and a tree lock. Saving over it would drop those references
        # without returning them, so reclaim it first.
        slot = self._reclaim_stale_slot(session_id, req, slot)
        is_first = slot is None

        reason = req.finished_reason or req.to_finish
        aborted = isinstance(reason, FINISH_ABORT)
        if aborted or not req.finished():
            # Preemption must return the native capacity it was invoked to
            # recover. Retry rebuilds KV from the same request and retains
            # admission. Terminal abort retires admission after release.
            if slot is None:
                slot = self._new_slot(session_id)
            elif slot.kv is not None:
                req_kv.kv_allocated_len = max(
                    slot.kv.kv_allocated_len, req_kv.kv_allocated_len
                )
            slot.save_from_req(req, is_first=is_first)
            slot.memory_version = self.memory_versions.get(
                session_id, slot.memory_version
            )
            self.release_session(session_id)
            if aborted:
                session.abort_req(req)
            return True

        if slot is None:
            slot = self._new_slot(session_id)

        finished_len = (
            req.finished_len if req.finished_len is not None else len(req.output_ids)
        )
        target = len(req.origin_input_ids) + finished_len
        self._trim_overshoot(req, finished_len)

        slot.save_from_req(req, is_first=is_first)
        # These rows were just computed against the session's current memory.
        slot.memory_version = self.memory_versions.get(session_id, slot.memory_version)
        # Inherit the authoritative finished length on the slot, not the lagging
        # req clock (under overlap + honest committed the clock lags the in-flight
        # verify by ~1, which would short-change inheritance). Clamp to allocated
        # to keep committed <= allocated for prepare_for_decode.
        slot.kv_committed_len = min(target, req_kv.kv_allocated_len)
        if slot.prefix_token_ids is not None:
            # This request returned the whole row set: the part it restored was
            # verified against the warm identity, and the rest it computed
            # itself under the current memory. Adopting that as the identity is
            # what lets the slot grow; keeping the warm prefix would clamp every
            # later turn back to it and recompute the appended history each time.
            produced = tuple(req.origin_input_ids) + tuple(
                req.output_ids[:finished_len]
            )
            slot.prefix_token_ids = produced[: slot.kv_committed_len]
        probe.emit_session_state(
            "streaming_session.py:try_cache_finished_req",
            session=session_id,
            rid=req.rid,
            operation="query",
            kv_committed_len=slot.kv_committed_len,
            slot=slot,
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
        )

        # Update req_nodes to this successfully finished request.
        session.finish_req(req)

        return True

    def try_cache_unfinished_req(
        self, req: Req, chunked: bool = False, **kwargs
    ) -> bool:
        """Handles a streaming-session mid-flight cache op:
          - chunked prefill: snapshot current KV as prefix, skip radix
          - subsequent turn: skip radix (slot already holds KV)
        Returns False for first-turn non-chunked (caller must run raw radix
        insert to set up the initial tree lock)."""
        from sglang.srt.memory.protocol import is_shadow_rid

        if is_shadow_rid(req.rid):
            if not chunked:
                return False
            # Candidate rows stay invisible until their publish promotes the
            # slot. A chunk boundary therefore pins them to the request instead
            # of inserting them into the shared radix tree, where another
            # session could match a prefix that was never published.
            pool_idx, extend_range = req.req_pool_idx, req.extend_range
            assert pool_idx is not None and extend_range is not None
            kv_indices = self.req_to_token_pool.req_to_token[
                pool_idx, : extend_range.end
            ]
            req.prefix_indices = kv_indices.to(dtype=torch.int64, copy=True)
            return True
        session = req.session
        if session is None or not session.owns_streaming_request(req):
            return False
        if chunked:
            pool_idx, extend_range = req.req_pool_idx, req.extend_range
            assert pool_idx is not None and extend_range is not None
            kv_indices = self.req_to_token_pool.req_to_token[
                pool_idx, : extend_range.end
            ]
            req.prefix_indices = kv_indices.to(dtype=torch.int64, copy=True)
            return True
        if session.session_id in self.slots:
            return True
        return False

    # -- BasePrefixCache abstract methods: thin adapters over try_handle_* --

    def match_prefix(self, params: MatchPrefixParams) -> MatchResult:
        result = self.try_match_prefix(params)
        if result is not None:
            return result
        return self.inner.match_prefix(params)

    def cache_finished_req(self, req: Req, is_insert: bool = True, **kwargs):
        if self.try_cache_finished_req(req, is_insert=is_insert, **kwargs):
            return
        self.inner.cache_finished_req(req, is_insert=is_insert, **kwargs)

    def cache_unfinished_req(self, req: Req, **kwargs):
        if self.try_cache_unfinished_req(req, **kwargs):
            return
        self.inner.cache_unfinished_req(req, **kwargs)

    def evict(self, params: EvictParams) -> EvictResult:
        return self.inner.evict(params)

    def inc_lock_ref(self, node: Any) -> IncLockRefResult:
        result = self.try_inc_lock_ref(node)
        if result is not None:
            return result
        return self.inner.inc_lock_ref(node)

    def dec_lock_ref(
        self, node: Any, params: Optional[DecLockRefParams] = None
    ) -> DecLockRefResult:
        result = self.try_dec_lock_ref(node, params)
        if result is not None:
            return result
        return self.inner.dec_lock_ref(node, params)

    # -- Session lifecycle --

    def release_session(self, session_id: str) -> None:
        slot = self.slots.pop(session_id, None)
        if slot is None:
            return
        logger.info(
            "Session KV released: %s", session_id
        )
        self._release_slot(slot)

    def reclaim_session(self, session_id: str) -> int:
        """Return this session's physical KV rows while keeping it alive.

        The slot is popped exactly like ``release_session`` frees a closing
        session, but the native session object (and its token arrays) is left
        untouched by the caller. That is what makes the reclaim safe: the next
        request still sees the full history and recomputes the lost prefix
        instead of continuing from state the model never had.
        Returns the number of KV rows returned to the allocator.
        """
        slot = self.slots.pop(session_id, None)
        if slot is None:
            return 0
        released = 0
        if slot.kv is not None:
            released = max(
                0,
                ceil_align(slot.kv.kv_allocated_len, self.page_size)
                - slot.cache_protected_len,
            )
        logger.info("Session KV reclaimed: %s rows=%d", session_id, released)
        self._release_slot(slot)
        return released

    def discard_slot(self, session_id: str) -> bool:
        """Return a slot's resources to their allocators without closing the
        session. Used when the published memory moved on and its KV can never
        be read again."""
        slot = self.slots.pop(session_id, None)
        if slot is None:
            return False
        self._release_slot(slot)
        return True

    def _reclaim_stale_slot(
        self, session_id: str, req: Req, slot: Optional[SessionSlot]
    ) -> Optional[SessionSlot]:
        """Drop a slot this request is not taking over.

        A finishing request either adopted the slot's rows (same pool row) and
        is extending them, or it computed fresh KV. In the second case the
        slot's KV, Mamba state and tree lock belong to a state nothing can read
        any more and must be freed before the new state overwrites them.
        """
        if slot is None or slot.kv is None:
            return slot
        if slot.req_pool_idx is not None and slot.req_pool_idx == req.req_pool_idx:
            return slot
        self.discard_slot(session_id)
        return None

    def _release_slot(self, slot: SessionSlot) -> None:
        """Free the pool resources and tree lock a slot still holds."""
        protected_len = slot.cache_protected_len
        lock_node = slot.last_node
        slot_kv = slot.kv
        tokens_freed = (
            max(0, slot_kv.kv_allocated_len - protected_len)
            if slot_kv is not None
            else 0
        )
        logger.info("Session KV rows returned: %d tokens", tokens_freed)

        if lock_node is not None:
            if slot.swa_uuid_for_lock is not None:
                self.inner.dec_lock_ref(
                    lock_node,
                    DecLockRefParams(swa_uuid_for_lock=slot.swa_uuid_for_lock),
                )
            else:
                self.inner.dec_lock_ref(lock_node)

        if slot_kv is not None:
            pool_idx = slot.req_pool_idx
            assert (
                pool_idx is not None
            ), "A retained KV record must have a request pool row"
            start = protected_len
            end = slot_kv.kv_allocated_len
            if start < end:
                kv_indices = self.req_to_token_pool.req_to_token[pool_idx, start:end]
                self.token_to_kv_pool_allocator.free(kv_indices)
            self.req_to_token_pool.free_slots.append(pool_idx)

        self._free_slot_mamba(slot)

    def release_radix_session(self, session_id: str) -> None:
        self.inner.release_radix_session(session_id)

    def session_held_tokens(self, active_pool_idxs: Optional[set] = None) -> int:
        """Total KV tokens held by session slots, not tracked by the tree.

        Excludes slots whose KV is currently owned by an owning request --
        those tokens are counted via uncached_size in the busy mem check.
        A slot's pool_idx being in active_pool_idxs indicates a req owns it.
        """
        total = 0
        for slot in self._held_slots():
            in_batch = (
                active_pool_idxs is not None and slot.req_pool_idx in active_pool_idxs
            )
            slot_kv = slot.kv
            if slot_kv is not None and not in_batch:
                allocated = ceil_align(slot_kv.kv_allocated_len, self.page_size)
                total += allocated - slot.cache_protected_len
        return total

    def session_held_full_tokens(self, active_pool_idxs: Optional[set] = None) -> int:
        """An alias to align the naming style of SWA"""
        return self.session_held_tokens(active_pool_idxs)

    def session_held_swa_tokens(self, active_pool_idxs: Optional[set] = None) -> int:
        """Total SWA tokens held by session slots, not tracked by the tree."""
        total = 0
        for slot in self._held_slots():
            in_batch = (
                active_pool_idxs is not None and slot.req_pool_idx in active_pool_idxs
            )
            slot_kv = slot.kv
            if slot_kv is not None and not in_batch:
                allocated = ceil_align(slot_kv.kv_allocated_len, self.page_size)
                total += allocated - max(
                    slot.cache_protected_len, slot_kv.swa_evicted_seqlen
                )
        return total

    def session_held_req_count(self, active_pool_idxs: Optional[set] = None) -> int:
        """Number of req pool slots held by session slots."""

        def _owned(s):
            in_batch = (
                active_pool_idxs is not None and s.req_pool_idx in active_pool_idxs
            )
            return s.is_holding_kv and not in_batch

        return sum(_owned(s) for s in self._held_slots())

    def session_held_mamba_slots(self, active_pool_idxs: Optional[set] = None) -> int:
        """Total mamba_pool entries held by session slots (mamba_pool_idx +
        mamba_ping_pong_track_buffer). Excludes slots whose owning req is
        currently in the batch -- those slots are counted via the normal
        alloc/free paths (same convention as the sibling ``session_held_*``
        accessors).
        """
        from sglang.srt.memory.counts import Counts
        count_buffer_slots = Counts.count_buffer_slots
        count_index_slots = Counts.count_index_slots

        total = 0
        for slot in self._held_slots():
            in_batch = (
                active_pool_idxs is not None and slot.req_pool_idx in active_pool_idxs
            )
            if in_batch:
                continue
            total += count_index_slots(slot.mamba_pool_idx)
            # A lazy buffer keeps -1 in the entries it never allocated; counting
            # elements would report capacity instead of occupancy.
            total += count_buffer_slots(
                slot.mamba_ping_pong_track_buffer,
                getattr(self.req_to_token_pool, "enable_mamba_extra_buffer_lazy", False),
            )
        return total

    def _free_slot_mamba(self, slot: SessionSlot) -> None:
        """Return a session slot's mamba pool state to the allocator."""
        mamba_allocator = getattr(self.req_to_token_pool, "mamba_allocator", None)
        if mamba_allocator is None:
            return
        if slot.mamba_pool_idx is not None:
            mamba_allocator.free(slot.mamba_pool_idx.unsqueeze(0))
            slot.mamba_pool_idx = None
        if slot.mamba_ping_pong_track_buffer is not None:
            buffer = slot.mamba_ping_pong_track_buffer
            if getattr(self.req_to_token_pool, "enable_mamba_extra_buffer_lazy", False):
                buffer = buffer[buffer != -1]
            mamba_allocator.free(buffer)
            slot.mamba_ping_pong_track_buffer = None

    # -- Internal helpers (streaming body bits) --

    def _free_tail(self, slot: SessionSlot, req: Req, prefix_len: int) -> None:
        """match_prefix path: free orphaned KV in [prefix_len, kv_allocated_len)
        before alloc_for_extend overwrites it. The gap appears when spec
        decoding pushes allocated above committed, or when retract retry's
        logit-reserve pulls prefix_len below committed.
        """
        pool_idx, slot_kv, req_kv = slot.req_pool_idx, slot.kv, req.kv
        assert pool_idx is not None and slot_kv is not None and req_kv is not None
        self._free_kv_aligned(pool_idx, prefix_len, slot_kv.kv_allocated_len)
        slot_kv.kv_allocated_len = prefix_len
        slot.kv_committed_len = min(slot.kv_committed_len, prefix_len)
        slot_kv.swa_evicted_seqlen = min(slot_kv.swa_evicted_seqlen, prefix_len)
        req_kv.kv_allocated_len = prefix_len
        req.kv_committed_len = min(req.kv_committed_len, prefix_len)
        req_kv.swa_evicted_seqlen = min(req_kv.swa_evicted_seqlen, prefix_len)

    def _trim_overshoot(self, req: Req, finished_len: int) -> None:
        """Trim slot KV to finished_len boundary. Spec v2 may overshoot
        max_new_tokens (verify round commits M+1 at a time); next turn's
        input is output_ids[:finished_len], so positions past that must
        be released to avoid token/KV mismatch.
        """
        target = len(req.origin_input_ids) + finished_len
        pool_idx, kv = req.req_pool_idx, req.kv
        assert pool_idx is not None and kv is not None
        self._free_kv_aligned(pool_idx, target, kv.kv_allocated_len)
        kv.kv_allocated_len = min(kv.kv_allocated_len, target)
        req.kv_committed_len = min(req.kv_committed_len, target)
        kv.swa_evicted_seqlen = min(kv.swa_evicted_seqlen, target)
        req.output_ids = req.output_ids[:finished_len]

    def _free_kv_aligned(self, pool_idx: int, target: int, end: int) -> None:
        """Free req_to_token[pool_idx, ceil_align(target):end). Page-aligned
        because PagedTokenToKVPoolAllocator.free returns whole pages
        (free_index // page_size), so partial-page free would corrupt pages
        still holding committed tokens. The range [target, ceil_align(target))
        stays attached until release_session frees the whole page.
        """
        if end <= target:
            return
        start = target
        if self.page_size > 1:
            start = ceil_align(start, self.page_size)
        if start < end:
            tail = self.req_to_token_pool.req_to_token[pool_idx, start:end]
            self.token_to_kv_pool_allocator.free(tail)

    # -- Pass-through methods --

    def evictable_size(self):
        return self.inner.evictable_size()

    def full_evictable_size(self):
        return self.inner.full_evictable_size()

    def swa_evictable_size(self):
        return self.inner.swa_evictable_size()

    def protected_size(self):
        return self.inner.protected_size()

    def full_protected_size(self):
        return self.inner.full_protected_size()

    def swa_protected_size(self):
        return self.inner.swa_protected_size()

    def total_size(self):
        return self.inner.total_size()

    def pretty_print(self):
        return self.inner.pretty_print()

    def init_load_back(self, params: InitLoadBackParams):
        return self.inner.init_load_back(params)

    def ready_to_load_host_cache(self):
        return self.inner.ready_to_load_host_cache()

    def flush_write_through_acks(self) -> None:
        return self.inner.flush_write_through_acks()

    def check_hicache_events(self):
        return self.inner.check_hicache_events()

    def take_events(self):
        return self.inner.take_events()

    def supports_swa(self):
        return self.inner.supports_swa()

    def supports_mamba(self):
        return self.inner.supports_mamba()

    def supports_streaming_session(self) -> bool:
        return True

    def is_chunk_cache(self):
        return self.inner.is_chunk_cache()

    def is_tree_cache(self):
        return self.inner.is_tree_cache()

    def available_and_evictable_str(self):
        return self.inner.available_and_evictable_str()

    def init_metrics_collector(self):
        return self.inner.init_metrics_collector()

    def sanity_check(self):
        # Skip inner sanity check when sessions hold tree locks, because
        # the check asserts all nodes are unlocked during idle.
        if self.any_holding_kv():
            return
        sanity_check = getattr(self.inner, "sanity_check", None)
        if sanity_check is not None:
            sanity_check()

    # Forward attribute access for cache-specific methods (e.g.
    # sliding_window_size, all_values_flatten, etc.)
    def __getattr__(self, name):
        return getattr(self.inner, name)
