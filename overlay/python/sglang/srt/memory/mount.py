"""Attach memory state to a native SGLang session.

The native session is the only session object; memory state is attached to it,
never parked in a session of its own. SGLang owns the lifecycle, so it also owns
*when* memory state becomes resident and when it is released:

* ``open`` creates the native session first, with the caller's own parameters,
  and only then registers it for memory. A memory open never substitutes its
  own session object for the native one; if attaching fails the native session
  is rolled back.
* ``close`` is called when a native close has *completed*: either immediately
  (idle session) or later from ``SessionController``'s deferred-close path.
  The direction is one-way. A memory operation never re-enters the native
  close path; it only updates the register of sessions that retain KV.

Two orders are enforced here, because the protocol depends on them:

* a commit request that finished has *not* published anything. The candidate
  lives in its transaction until a publish moves it, so a turnaround that reads
  the session before publishing would read the previous state. Such a session
  is therefore closed to admission until it publishes (or is aborted).
* publishing invalidates every KV row computed against the previous state. The
  streaming cache is told the new version; slots keep the version they were
  built with and are discarded when the two disagree.
"""

from __future__ import annotations

import hashlib
import logging
import os
import time
from array import array
from collections import deque
from dataclasses import dataclass
from functools import wraps
from statistics import median
from typing import Any, Optional

from sglang.srt.memory.runtime import audit

logger = logging.getLogger(__name__)

# Control actions that reset the native KV while keeping the session alive.
NATIVE_RESET_ACTIONS = frozenset({"publish", "kv_reset", "memory_read", "reset"})


@dataclass
class _DeferredPublish:
    """A publish whose reply is owed by the merged commit forward it started."""

    rid: str
    session: str
    recv_req: Any
    envelope: dict


@dataclass
class _CommitYieldPlan:
    """The two NextBatchPlan fields its caller consumes, with no prefill."""

    running_batch: Any
    batch_to_run: Any = None



class Mount:
    @staticmethod
    def _is_memt_request(req: Any) -> bool:
        rid = getattr(req, "rid", None)
        return isinstance(rid, str) and rid.startswith("memt|") and rid.count("|") == 3

    @staticmethod
    def _prefill_has_memt(batch: Any) -> bool:
        continuing = getattr(batch, "chunked_req", None)
        if continuing is not None and _is_memt_request(continuing):
            return True
        return any(_is_memt_request(req) for req in (getattr(batch, "reqs", None) or ()))

    @staticmethod
    def _commit_write_window_required(scheduler: Any, running_batch: Any) -> bool:
        """Yield one scheduler turn between adjacent slices of one MemT prefill.

        Native arbitration prefers a ready prefill over decode. Without this rule a
        sliced prefill (a tiled commit, or a query chunked at the server budget)
        wins every turn until its last slice, and decode starves for the whole
        prefill. With QUERY_CHUNKS enabled, a completed MemT prefill batch also
        yields once before the next waiting prefill, so a burst of short queries
        cannot run back-to-back while decode waits. With no runnable decode the
        yield would just waste a turn, so the prefill keeps going.
        """
        previous = scheduler.last_batch
        if previous is None or not previous.forward_mode.is_extend():
            return False
        continuing = previous.chunked_req
        depends_on_memt = (
            getattr(scheduler, "_memt_prefill_pending", False)
            or getattr(previous, "_memt_prefill", False)
            or (continuing is not None and _is_memt_request(continuing))
        )
        if not depends_on_memt:
            return False
        # The native merge may already have filtered the continuing request out of
        # previous.reqs; chunked_req remains the identity of the paused prefill.
        return not running_batch.is_empty() and not running_batch.is_prefill_only

    @staticmethod
    def _install_commit_write_window(scheduler: Any) -> None:
        original = getattr(type(scheduler), "get_new_batch_prefill", None)
        if original is None or getattr(original, "_memt_write_window", False):
            return

        @wraps(original)
        def get_new_batch_prefill(self, running_batch):
            terminal = getattr(self, "terminal_delivery", None)
            planner = getattr(getattr(self, "vdq", None), "planner", None)
            natural_yield = _commit_write_window_required(self, running_batch)
            if not natural_yield and terminal is not None and terminal.pending and terminal.defer_prefill(
                time.monotonic_ns(),
                queued=bool(self.waiting_queue),
                has_continuation=self.chunked_req is not None,
                has_decode=(not running_batch.is_prefill_only and
                            any(not req.finished() for req in running_batch.reqs)),
            ):
                return _CommitYieldPlan(running_batch=running_batch)
            if natural_yield:
                # get_next_batch_to_run selects the running decode batch when this
                # plan carries no prefill. The next turn sees a decode last_batch,
                # so the following MemT prefill is admitted again.
                self._memt_prefill_pending = False
                return _CommitYieldPlan(running_batch=running_batch)
            if planner is not None and planner.defer_for_prepared(self):
                return _CommitYieldPlan(running_batch=running_batch)
            plan = original(self, running_batch)
            batch = getattr(plan, "batch_to_run", None)
            if batch is not None:
                from sglang.srt.memory.runtime.features import enabled

                marked = bool(enabled("QUERY_CHUNKS") and _prefill_has_memt(batch))
                # The scheduler-level flag survives any native batch copy (for
                # example under DP attention); the batch attribute keeps the unit
                # contract explicit.
                self._memt_prefill_pending = marked
                if marked:
                    batch._memt_prefill = True
            return plan

        get_new_batch_prefill._memt_write_window = True
        type(scheduler).get_new_batch_prefill = get_new_batch_prefill

_commit_write_window_required = Mount._commit_write_window_required
_install_commit_write_window = Mount._install_commit_write_window
_is_memt_request = Mount._is_memt_request
_prefill_has_memt = Mount._prefill_has_memt









class SessionMemory:
    """Per-worker session lifecycle owner for matrix memory."""

    def __init__(self, scheduler: Any, runtime: Any):
        self.scheduler = scheduler
        self.runtime = runtime
        self.versions: dict[str, int] = {}
        # Published counter seen by this rank. It is bumped by a local publish
        # and by the echo every other rank receives, so KV built before the
        # publish is invalidated everywhere, not only on the publishing rank.
        self.published: dict[str, int] = {}
        self._closing: set[str] = set()
        self._retiring: set[str] = set()
        # Sessions whose native KV MemT is resetting right now (publish, a
        # reading-policy change or an explicit KV reset). Those close events
        # close the native KV, not the session.
        self._native_reset: set[str] = set()
        # A finished commit whose candidate is not published yet, and the
        # publish currently in flight. Both keep the next turn out.
        self.pending_commit: set[str] = set()
        self.publishing: set[str] = set()
        # Where a publish spends its time, newest last. Client-observed publish
        # latency alone cannot tell a queued control message from promotion
        # work, so the stages are sampled here and exposed through the audit.
        self._publish_timings: deque = deque(maxlen=32)
        # Published, but the other ranks have not confirmed the KV invalidation.
        # The session stays unreadable until it is confirmed, so a failed fan-out
        # leaves it closed rather than silently open.
        self.invalidation_pending: set[str] = set()
        # The forward a publish turned into, and the publish replies it still
        # owes. A merged commit answers only after its own forward ends.
        self._merged_commit: set[str] = set()
        self._deferred_publish: dict[str, _DeferredPublish] = {}
        from sglang.srt.memory.runtime.config import ShadowKVConfig
        from sglang.srt.memory.shadow_kv import ShadowKV

        self.shadow = ShadowKV(self, ShadowKVConfig.from_env())
        _install_commit_write_window(scheduler)

    # -- read-only views used by the scheduler --

    def handles(self, session_id: Optional[str]) -> bool:
        return session_id is not None and session_id in self.versions

    def version(self, session_id: str) -> int:
        return self.versions.get(session_id, 0)

    @property
    def retain_kv(self) -> bool:
        return bool(
            getattr(self.scheduler.server_args, "enable_streaming_session", False)
        )

    # -- session lifecycle --

    def open(self, recv_req: Any) -> Any:
        """Open the native session, then register it for memory."""
        from sglang.srt.managers.io_struct import OpenSessionReqOutput

        session_id = recv_req.session_id
        output = self.scheduler.session_controller.open(recv_req)
        if session_id is None or not output.success:
            return output
        if self.attach(session_id, native_opened=True):
            return output
        return OpenSessionReqOutput(session_id=session_id, success=False)

    def attach(self, session_id: str, *, native_opened: bool) -> bool:
        """Give an existing native session its memory state."""
        if session_id in self.versions:
            return True
        adopted = self.runtime.worker_sessions.contains(session_id)
        if not adopted:
            try:
                # The native session already exists, so MemT must not open one.
                self._control(
                    {"action": "create", "session": session_id, "retain_kv": False}
                )
            except Exception as error:  # MemT capacity errors are user errors
                logger.warning(
                    "Memory session create failed for %s: %s", session_id, error
                )
                try:
                    # The create may have been applied even though its reply was
                    # lost; close is the only way to make the two sides agree.
                    self._control({"action": "close", "session": session_id})
                except Exception:
                    pass  # MemT never accepted it; nothing to roll back
                if native_opened:
                    self._close_native(session_id)
                return False
        self._adopt(session_id)
        self._register_retention(session_id)
        return True

    def close(self, session_id: str, *, native_released: bool) -> None:
        """Release memory state after the native session is gone (idempotent)."""
        if session_id not in self.versions or session_id in self._closing:
            return
        self._closing.add(session_id)
        try:
            if native_released and session_id in self.runtime.kv_sessions:
                # The native close already released the KV this worker opened;
                # keep MemT's register of retained sessions truthful so its own
                # close does not look for a session that is already gone.
                self.runtime.kv_sessions.discard(session_id)
            self._control({"action": "close", "session": session_id})
        except Exception as error:
            logger.warning("Memory session close failed for %s: %s", session_id, error)
        else:
            self._forget_session(session_id)
        finally:
            self._closing.discard(session_id)

    def _forget_session(self, session_id):
        terminal = getattr(self.scheduler, "terminal_delivery", None)
        if terminal is not None:
            terminal.forget_session(session_id)
        if session_id in self.versions:
            self._audit_lifecycle("close", session_id)
        self._fail_deferred_publish(
            session_id, "The session closed before its commit was published"
        )
        self.pending_commit.discard(session_id)
        self.publishing.discard(session_id)
        self.versions.pop(session_id, None)
        self.published.pop(session_id, None)
        self.invalidation_pending.discard(session_id)
        self.shadow.invalidate(session_id)
        self._discard_commit_slot(session_id)
        self._stamp_version(session_id, None)

    def on_native_closed(self, session_id: str) -> None:
        """Hook for ``SessionController`` once native KV is fully released."""
        if session_id in self._native_reset:
            # MemT closed the native KV on purpose (reset_kv) and reopens it
            # itself; the memory session is still alive.
            return
        self.close(session_id, native_released=True)

    def on_native_opened(self, session_id: str) -> None:
        """Hook for ``SessionController`` when a session starts existing.

        MemT's control plane opens the native session itself for a client's
        ``create``, and that path never passes through ``Scheduler.open_session``.
        Attaching here keeps "a session exists ⇒ it has memory state" true for
        both entry points instead of only for clients that call ``/open_session``.

        Failures propagate on purpose: a session without its memory state is
        not a session this server can serve, so the open has to fail and roll
        back rather than leave a half-built session behind.
        """
        if session_id in self.versions:
            return
        if not self.attach(session_id, native_opened=False):
            raise RuntimeError(
                f"memory state could not be attached to session {session_id}"
            )

    def note_publish(self, session_id: str) -> Optional[int]:
        """Record a published memory version; invalidates older KV rows."""
        previous = self.versions.get(session_id)
        self.pending_commit.discard(session_id)
        self.published[session_id] = self.published.get(session_id, 0) + 1
        version = self.published[session_id]
        self._stamp_version(session_id, version)
        if session_id in self.versions:
            self.versions[session_id] = version
        # Publishing is reversible from the client's point of view: until every
        # rank confirms, the turn is not readable anywhere.
        self.invalidation_pending.add(session_id)
        self._promote_shadow(session_id, version)
        self.shadow.on_published(session_id)
        self._invalidate_host_replica(session_id)
        self._audit_lifecycle("publish", session_id, old_version=previous, new_version=version)
        return version if session_id in self.versions else None

    def confirm_invalidation(self, session_id: str) -> int:
        """Every rank has applied the published version; the session is readable."""
        self.invalidation_pending.discard(session_id)
        return self.published.get(session_id, 0)

    def echo_publish(self, session_id: str, version: Optional[int] = None) -> int:
        """Apply a publish that happened on the rank that owns the session.

        Every rank keeps its own streaming slots, so a rank that served KV for
        this session must invalidate them too. The version is the owner's, so
        all ranks converge on the same number; nothing is published here,
        because the memory state lives on one rank only.
        """
        current = self.published.get(session_id, 0)
        if session_id in self.publishing:
            return current
        self.pending_commit.discard(session_id)
        target = max(current, int(version) if version is not None else current + 1)
        self.published[session_id] = target
        self._stamp_version(session_id, target)
        self._promote_shadow(session_id, target)
        self.shadow.on_published(session_id)
        self._invalidate_host_replica(session_id)
        self._audit_lifecycle(
            "publish_echo", session_id, old_version=current, new_version=target
        )
        return target

    def _promote_shadow(self, session_id: str, version: int) -> None:
        cache = self._streaming_cache()
        promote = getattr(cache, "promote_shadow_slot", None)
        if promote is not None:
            # The measured reuse of a warm-up: only a promoted slot becomes the
            # session's published KV, so only it repaid the prefill.
            self.shadow.on_promoted(session_id, promote(session_id, version))

    def _invalidate_host_replica(self, session_id: str) -> None:
        """Drop a stale host replica after the published version changed.

        The residency layer keeps a discardable same-version host copy after a
        restore (see ResidencyManager.replicas). Once a new version publishes,
        that copy is superseded and must be released so a later evict cannot
        promote old data. Runs on every rank (note_publish on the owner,
        echo_publish elsewhere) right after the version number advances.
        """
        residency = getattr(
            getattr(self.runtime, "worker_sessions", None), "residency", None
        )
        if residency is not None:
            residency.invalidate_replica(session_id)

    # -- control window (shared by every entry point) --

    def before_control(self, envelope: dict) -> None:
        """Mark what a control action is about to do to the native session."""
        action = envelope.get("action")
        session = envelope.get("session")
        if session is None:
            return
        if action in NATIVE_RESET_ACTIONS:
            self._native_reset.add(session)
        if action == "publish":
            self.publishing.add(session)

    def after_control(self, envelope: dict, ok: bool) -> None:
        action = envelope.get("action")
        session = envelope.get("session")
        if session is None:
            return
        if action in NATIVE_RESET_ACTIONS:
            self._native_reset.discard(session)
        if action == "close" and ok and session not in self._closing:
            self._forget_session(session)
        if action == "publish":
            self.publishing.discard(session)
            if ok:
                # Timed separately: the control call has returned by now, but
                # the client's publish only completes after the promotion.
                started = time.monotonic()
                self.note_publish(session)
                # The kept segment is superseded by the version just published.
                self._discard_commit_slot(session)
                self.add_publish_stage(
                    session, "announce", (time.monotonic() - started) * 1000
                )
            else:
                # A promotion the worker refused cannot leave the publish
                # waiting for a reply that will never come.
                self._fail_deferred_publish(
                    session, "The worker refused to publish the transaction"
                )
        if action == "abort" and ok:
            # The candidate is discarded, so the previously published state is
            # the readable one again; leaving the marker set would keep the
            # session unreadable for the rest of its life.
            self.pending_commit.discard(session)
            self.shadow.invalidate(session)
            self._discard_commit_slot(session)
            # The transaction is gone, so the forward the publish started can
            # only write rows of a dead candidate: drop it and answer the client.
            self._stop_merged_commit(
                session, "The publish was aborted before its forward finished"
            )
        if action in {"reset", "kv_reset", "memory_read"} and ok:
            self.shadow.invalidate(session)
            # The forward a publish is waiting on computed rows against KV that
            # no longer exists, so its promotion could not be trusted anyway.
            self._fail_deferred_publish(
                session, "The publish's forward was invalidated by a KV reset"
            )
            self._audit_lifecycle(action, session, reason="kv_invalidated")

    # -- request lifecycle --

    def before_native_prepare(self, request: Any) -> None:
        self.shadow.before_native_prepare(request)

    def check_admission(self, recv_req: Any) -> Any:
        """Reject a memory request before it is turned into a native ``Req``."""
        from sglang.srt.memory.protocol import is_memt_rid

        rid = getattr(recv_req, "rid", "") or ""
        if not is_memt_rid(rid):
            return None
        from sglang.srt.managers.io_struct import AbortReq

        record = self.runtime.worker_sessions.requests.get(rid)
        if record is None or record.complete:
            return AbortReq(
                rid=rid, abort_message="Memory request is absent or already retired"
            )
        request = record.request
        if recv_req.session_id is not None:
            return AbortReq(
                rid=rid,
                abort_message="Memory requests carry their session in the request ID",
            )
        if request.session in self.publishing and rid not in self._merged_commit:
            return AbortReq(
                rid=rid, abort_message="The session is publishing its memory state"
            )
        params = recv_req.session_params
        if request.operation == "shadow":
            if (
                request.session not in self.pending_commit
                or request.session in self.invalidation_pending
            ):
                return AbortReq(
                    rid=rid, abort_message="The shadow candidate is no longer current"
                )
            if params is not None:
                return AbortReq(
                    rid=rid,
                    abort_message="Shadow KV must not modify a native conversation",
                )
            return None
        if request.session in self.pending_commit and request.operation != "commit":
            # Request finish is not turn completion: the candidate is committed
            # to its transaction but not published, so the session's readable
            # state is still the previous one. A read has to wait for the
            # publish; a further write only extends the candidate that the
            # publish will expose, and the worker still checks that the
            # transaction is open. Gating writes here too would make a commit
            # of several segments fail on its second segment.
            return AbortReq(
                rid=rid,
                abort_message="The session has a commit that is not published yet",
            )
        if request.session in self.invalidation_pending:
            # Memory is published, but some rank has not confirmed its KV
            # invalidation yet. Nothing may read the session until it does.
            return AbortReq(
                rid=rid,
                abort_message="The session is waiting for KV invalidation to complete",
            )
        if request.operation == "commit":
            if params is not None:
                return AbortReq(
                    rid=rid,
                    abort_message="A commit must not continue a native session",
                )
            carried = self._carry_commit_prefix(recv_req, request)
            tokens = len(recv_req.input_ids or ())
            if rid in self._merged_commit:
                # The publish's own forward is sliced by the scheduler, so this
                # request carries a prefix extension of its payload, never more.
                if tokens > request.length + carried:
                    return AbortReq(
                        rid=rid, abort_message="A commit slice exceeds its payload"
                    )
            elif tokens != request.length + carried:
                return AbortReq(
                    rid=rid,
                    abort_message="A commit must be one complete prefill",
                )
            if getattr(self.scheduler, "chunked_prefill_size", None):
                from sglang.srt.memory.runtime.features import enabled, prefill_tile

                if not enabled("QUERY_CHUNKS"):
                    return AbortReq(
                        rid=rid,
                        abort_message="A commit cannot be split by chunked prefill",
                    )
                tile = prefill_tile()
                if rid in self._merged_commit and not tile:
                    return AbortReq(
                        rid=rid,
                        abort_message=(
                            "Query chunking with a merged commit requires a commit prefill tile"
                        ),
                    )
                if tile and self.scheduler.chunked_prefill_size < tile:
                    return AbortReq(
                        rid=rid,
                        abort_message=(
                            "Query chunk budget is smaller than the commit prefill tile"
                        ),
                    )
        elif params is not None and params.id != request.session:
            return AbortReq(rid=rid, abort_message="Memory request session mismatch")
        self._record_admission(rid, request.session)
        return None

    def _carry_commit_prefix(self, recv_req: Any, request: Any) -> int:
        """Prepend the prefix a kept commit slot already wrote to this segment.

        Continuation is the per-segment path: a merged commit is one forward, so
        it has nothing to continue and the native request keeps its own tokens.
        A kept slot lets a segment extend the previous one as an ordinary
        ``prefix + extend`` instead of starting from zero state, which is what
        makes the segments compose the way one uninterrupted pass does.

        Returns the number of tokens prepended, so admission can check the
        request against the committed length it declares.
        """
        from sglang.srt.memory.runtime.features import commit_continuation, commit_merge

        if commit_merge() or not commit_continuation():
            # One forward per transaction means nothing is continued, and with
            # the switch off a segment stands alone exactly as before.
            return 0
        if len(recv_req.input_ids or ()) != request.length:
            return 0
        cache = self._streaming_cache()
        slot_of = getattr(cache, "commit_slot", None)
        slot = slot_of(request.session) if callable(slot_of) else None
        if slot is None or slot.kv is None or not slot.prefix_token_ids:
            return 0
        carried = tuple(slot.prefix_token_ids)
        recv_req.input_ids = array("q", (*carried, *recv_req.input_ids))
        record = self.runtime.worker_sessions.requests.get(recv_req.rid)
        if record is not None:
            # The step plan bills only the new tokens of the extension.
            record.carried = len(carried)
        return len(carried)

    def _record_admission(self, rid: str, session_id: str) -> None:
        """Remember the version this request reads, so its rows can be judged.

        A request that finishes after the session's state was published over is
        holding rows computed against the superseded state; the streaming cache
        drops them instead of caching them under the new version.
        """
        cache = self._streaming_cache()
        versions = getattr(cache, "admission_versions", None)
        if versions is not None:
            versions[rid] = self.published.get(session_id, 0)

    def on_step_finished(self, reqs: Any) -> None:
        """Retire memory requests whose native request just reached a terminal state."""
        from sglang.srt.managers.schedule_batch import FINISH_ABORT

        for req in reqs:
            if req.finished_reason is None and req.to_finish is None:
                continue
            reason = req.finished_reason or req.to_finish
            self.retire(req.rid, succeeded=not isinstance(reason, FINISH_ABORT))
        self.shadow.on_batch_finished()

    def on_abort(self, rid: str) -> None:
        """A waiting or running request was aborted by the scheduler."""
        terminal = getattr(self.scheduler, "terminal_delivery", None)
        if terminal is not None:
            terminal.cancel(rid)
        self.retire(rid)

    def on_retract(self, req: Any) -> None:
        """Preemption frees KV but may be retried; a commit rolls its writes back.

        A query only reads published state, so keeping its prepared record lets
        the retried forward plan it again. A commit writes its candidate slot,
        and the retried forward starts again from the payload's first token, so
        the rows the earlier slices wrote are undone first. Fencing instead
        would make one preemption abort a transaction that is still live.
        """
        record = self.runtime.worker_sessions.requests.get(req.rid)
        if record is None or record.complete:
            return
        if record.request.operation != "commit" or not record.written:
            return
        self._control(
            {
                "action": "rewind",
                "session": record.request.session,
                "request_id": req.rid,
            }
        )

    def retire(self, rid: str, *, succeeded: bool = False) -> None:
        """Fence one memory request; late native steps then become no-ops."""
        if rid in self._retiring:
            return
        record = self.runtime.worker_sessions.requests.get(rid)
        if record is None:
            self.shadow.on_request_retired(rid, completed=succeeded)
            self._settle_merged_commit(rid, succeeded)
            return
        self._retiring.add(rid)
        candidate_ready = False
        try:
            self._control(
                {
                    "action": "fence",
                    "session": record.request.session,
                    "request_id": rid,
                }
            )
            if succeeded and record.request.operation == "commit":
                # The forward finished, so the transaction holds a new
                # candidate. It is readable only after a publish.
                self.pending_commit.add(record.request.session)
                candidate_ready = True
        except Exception as error:  # never let retirement break the scheduler loop
            logger.warning("Memory request retire failed for %s: %s", rid, error)
            if record.request.operation == "commit":
                # Fail closed. The forward may have run, so the candidate could
                # exist; without a successful fence there is no proof it does
                # not. The session stays unreadable until an explicit publish
                # succeeds or the session is closed. The kept segment is dropped
                # with it, since it holds rows of a candidate nobody owns.
                self.pending_commit.add(record.request.session)
                self._discard_commit_slot(record.request.session)
        finally:
            self._retiring.discard(rid)
            # Terminal requests that never reach the streaming save path (queue
            # cancels, aborts) must not leave an admission record behind.
            self._forget_admission(rid)
            self.shadow.on_request_retired(rid, completed=succeeded)
            if candidate_ready:
                self.shadow.on_candidate_ready(record.request.session)
            self._settle_merged_commit(rid, succeeded)

    def defer_publish(self, envelope: dict, recv_req: Any) -> bool:
        """Let the publish answer only after the forward it starts has run.

        A merged commit buffers its segments and forwards them once, here. The
        client's publish therefore cannot be answered by this call: its reply is
        owed by that forward, and settlement happens when the request retires.
        Returns True when the reply was deferred, so the caller answers nothing.
        """
        from sglang.srt.memory.runtime.features import commit_merge

        if not commit_merge():
            return False
        session, transaction = envelope.get("session"), envelope.get("transaction")
        if session is None or transaction is None:
            return False
        sessions = self.runtime.worker_sessions
        if session not in sessions.transactions:
            return False
        total = sessions.buffered_length(session, transaction)
        if not total:
            return False
        # Refuse before the buffer is handed over: a payload that cannot run as
        # one forward leaves the transaction intact, so the client can still
        # abort or publish something shorter.
        self._check_merged_payload(total)
        trace = getattr(sessions, "lifecycle_trace", None)
        payload = sessions.take_payload(session, transaction)
        merged = self._merged_request(session, transaction, len(payload))
        rid = merged.rid
        if trace is not None:
            sessions._trace_event("constructed", session, None, transaction=transaction, rid=rid)
        entry = _DeferredPublish(rid, session, recv_req, dict(envelope))
        # The session is publishing from here on: nothing else of it may run
        # until the merged forward and its promotion are done.
        self.publishing.add(session)
        self._merged_commit.add(rid)
        try:
            self._control(
                {
                    "action": "prepare",
                    "session": session,
                    "request_id": rid,
                    "transaction": transaction,
                    "receipt": merged.nonce,
                }
            )
            self._enqueue_merged_commit(rid, payload)
            if trace is not None:
                sessions._trace_event("enqueued", session, None, transaction=transaction, rid=rid)
        except BaseException:
            self._merged_commit.discard(rid)
            self.publishing.discard(session)
            # The forwarded request owns the transaction's payload, so the
            # transaction can no longer publish a part of it: fence the request
            # so its receipt is aborted rather than left pending.
            try:
                self.retire(rid)
            except Exception:
                logger.warning("Merged commit cleanup failed for %s", rid, exc_info=True)
            raise
        self._deferred_publish[rid] = entry
        return True

    def _check_merged_payload(self, total: int) -> None:
        """Refuse a payload the scheduler could not forward in one request."""
        from sglang.srt.memory.runtime.features import prefill_tile

        # A tile bound forwards the payload in bounded slices, so the step
        # budget bounds one slice, not the payload: what the whole merge has to
        # fit is the request's own context. Without a tile the merge really is
        # one prefill step and has to fit the step budget.
        if not prefill_tile():
            limit = getattr(self.scheduler, "max_prefill_tokens", None)
            if isinstance(limit, int) and limit > 0 and total > limit:
                raise ValueError(
                    f"A merged commit of {total} tokens exceeds max_prefill_tokens={limit}"
                )
        if getattr(self.scheduler, "chunked_prefill_size", None):
            from sglang.srt.memory.runtime.features import enabled

            if not enabled("QUERY_CHUNKS"):
                raise ValueError("A merged commit cannot be split by chunked prefill")
            tile = prefill_tile()
            if not tile:
                raise ValueError(
                    "Merged commit under query chunking requires MEMT_PREFILL_TILE > 0"
                )
            if self.scheduler.chunked_prefill_size < tile:
                raise ValueError(
                    "Query chunk budget must be at least the commit prefill tile"
                )
        longest = getattr(self.scheduler, "max_req_input_len", None)
        if isinstance(longest, int) and longest > 0 and total >= longest:
            raise ValueError(
                f"A merged commit of {total} tokens exceeds max_req_input_len={longest}"
            )

    @staticmethod
    def _merged_request(session: str, transaction: str, total: int):
        """The one native request a buffered transaction is forwarded as."""
        from sglang.srt.memory.protocol import MemoryRequest

        nonce = hashlib.sha256(
            f"{session}\x00{transaction}\x00commit-merge".encode()
        ).hexdigest()[:32]
        return MemoryRequest(session, "commit", nonce, length=total)

    def _enqueue_merged_commit(self, rid: str, payload: list) -> None:
        """Hand the payload to the scheduler as one request, sliced if asked."""
        from sglang.srt.managers.io_struct import TokenizedGenerateReqInput
        from sglang.srt.memory.runtime.features import prefill_tile
        from sglang.srt.sampling.sampling_params import SamplingParams

        # It generates nothing: the request exists to run the payload's prefill.
        tile = prefill_tile()
        zero_prefix = os.environ.get("MEMT_DEBUG_PREFILL_TILE_ZERO_PREFIX", "")
        rid_parts = rid.split("|")
        if (
            zero_prefix
            and len(rid_parts) > 1
            and rid_parts[1].startswith(zero_prefix)
        ):
            tile = 0
        # Only the internal publish forward needs a completion sentinel. Its
        # sampled ID is discarded. Preserve the native one-token finish path
        # without forcing greedy query rows into stochastic sampling.
        from sglang.srt.memory.runtime.features import enabled

        sampling = SamplingParams(
            max_new_tokens=1, n=1, ignore_eos=False,
            top_k=1 if enabled("COMMIT_GREEDY") else -1,
        )
        sampling.normalize(getattr(self.scheduler, "tokenizer", None))
        native = TokenizedGenerateReqInput(
            rid=rid,
            input_text=None,
            input_ids=array("q", payload),
            input_embeds=None,
            mm_inputs=None,
            token_type_ids=None,
            sampling_params=sampling,
            return_logprob=False,
            logprob_start_len=-1,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
            session_params=None,
            priority=None,
            chunk_tokens=tile,
        )
        rejection = self.scheduler.handle_generate_request(native)
        if rejection is not None:
            # The scheduler refused it, so nothing will ever write the payload.
            raise RuntimeError(
                f"Merged commit was not admitted: {rejection.abort_message}"
            )

    def _settle_merged_commit(self, rid: str, succeeded: bool) -> None:
        """Answer the publish whose forward just retired."""
        entry = self._deferred_publish.pop(rid, None)
        if entry is None:
            return
        self._merged_commit.discard(rid)
        if not succeeded:
            # Part of the payload never reached the candidate, so promoting it
            # would publish a prefix of the transaction's tokens.
            self.publishing.discard(entry.session)
            self._reply(
                entry,
                ok=False,
                error="The merged commit forward did not finish; abort the transaction",
                error_type="SessionError",
            )
            return
        from sglang.srt.memory.control import execute_control

        try:
            result = execute_control(self.scheduler, entry.envelope)
        except Exception as error:
            self.publishing.discard(entry.session)
            self._reply(
                entry, ok=False, error=str(error), error_type=type(error).__name__
            )
        else:
            self._reply(entry, ok=True, result=result)

    def _stop_merged_commit(self, session_id: str, message: str) -> None:
        """Drop a session's queued merged forward and fail the publish it owes."""
        for rid, entry in list(self._deferred_publish.items()):
            if entry.session != session_id:
                continue
            del self._deferred_publish[rid]
            self._merged_commit.discard(rid)
            self.publishing.discard(session_id)
            try:
                from sglang.srt.managers.io_struct import AbortReq

                self.scheduler.abort_request(AbortReq(rid=rid))
            except Exception:
                logger.warning(
                    "Merged commit abort failed for %s", rid, exc_info=True
                )
            self._reply(entry, ok=False, error=message, error_type="SessionError")

    def _reply(
        self,
        entry: _DeferredPublish,
        *,
        ok: bool,
        result: Any = None,
        **error,
    ) -> None:
        """Send the publish reply the merged forward was owing."""
        from sglang.srt.managers.io_struct import GetInternalStateReqOutput

        state = dict(
            rank=getattr(getattr(self.scheduler, "ps", None), "dp_rank", 0) or 0,
            ok=ok,
            result=result,
        )
        state.update(error)
        try:
            output = GetInternalStateReqOutput(
                rid=entry.recv_req.rid, internal_state=state
            )
            self.scheduler.ipc_channels.send_to_tokenizer.send_output(
                output, entry.recv_req
            )
        except (AttributeError, OSError):
            # The client is gone; the publish cannot be answered any more.
            logger.warning(
                "Publish reply could not be sent for %s",
                entry.session,
                exc_info=True,
            )

    def _fail_deferred_publish(self, session_id: str, message: str) -> None:
        """Fail every publish still owed for a session that cannot settle it."""
        for rid, entry in list(self._deferred_publish.items()):
            if entry.session != session_id:
                continue
            del self._deferred_publish[rid]
            self._merged_commit.discard(rid)
            self.publishing.discard(session_id)
            self._reply(entry, ok=False, error=message, error_type="SessionError")

    # -- internals --

    def _adopt(self, session_id: str) -> None:
        self.versions.setdefault(session_id, 0)
        self.published.setdefault(session_id, 0)
        self._stamp_version(session_id, self.published[session_id])

    def can_evict(self, session_id: str) -> bool:
        workers = getattr(self.runtime, "worker_sessions", None)
        if session_id in getattr(workers, "pending_kv_reopen", {}):
            return False
        return all(
            session_id not in pending
            for pending in (
                self.pending_commit,
                self.publishing,
                self.invalidation_pending,
                self._closing,
            )
        )

    def get_published_version(self, session_id: str) -> int:
        return self.published.get(session_id, 0)

    def capacity_snapshot(self) -> dict:
        """Effective per-rank pools as allocated, not the declared shape."""
        workers = getattr(self.runtime, "worker_sessions", None)
        pool = getattr(workers, "pool", None)
        if pool is None:
            return {}
        residency = getattr(workers, "residency", None)
        host = getattr(residency, "host", None)
        session_bytes = getattr(host, "slot_bytes", None)
        if not session_bytes:
            from sglang.srt.memory.runtime.state import state_bytes_per_session

            session_bytes = state_bytes_per_session(pool.layer_shapes)
        host_slots = int(getattr(host, "max_slots", 0) or 0) if host is not None else 0
        resident_slots = int(getattr(pool, "max_published", 0))
        budget_slots = int(getattr(pool, "published_budget", resident_slots))
        candidate_slots = int(getattr(pool, "max_commits", 0))
        from sglang.srt.memory.runtime.config import (
            gpu_state_autosize_enabled,
            gpu_state_budget_bytes,
        )

        budget_bytes = gpu_state_budget_bytes()
        published_bytes = resident_slots * session_bytes
        candidate_bytes = candidate_slots * session_bytes
        return {
            "resident_slots": resident_slots,
            "candidate_slots": candidate_slots,
            "host_slots": host_slots,
            "host_bytes": host_slots * session_bytes,
            "session_bytes": session_bytes,
            # Host slots carry the cold set, same-version replicas and the one
            # slot a restore needs beyond its source.
            "restore_scratch_slots": 1 if host_slots else 0,
            # Capacity-budget calibration: resident state bytes vs the
            # operator's published-tier byte budget (if one is configured).
            "published_budget_slots": budget_slots,
            "published_budget_bytes": budget_slots * session_bytes,
            "published_state_bytes": published_bytes,
            "candidate_state_bytes": candidate_bytes,
            "gpu_state_bytes": published_bytes + candidate_bytes,
            "state_budget_bytes": budget_bytes,
            "state_budget_slots": (
                budget_bytes // session_bytes if budget_bytes and session_bytes else None
            ),
            "state_budget_headroom_bytes": (
                max(0, budget_bytes - published_bytes) if budget_bytes else None
            ),
            "state_autosize": gpu_state_autosize_enabled(),
        }

    def resource_snapshot(self) -> dict:
        """Read-only resource accounting for native SGLang monitoring."""
        return self.runtime.worker_sessions.resource_snapshot()

    def record_publish_timing(self, session_id: str, stages: dict) -> None:
        """Keep one publish's stage durations (ms) for the audit view."""
        self._publish_timings.append({"session": session_id, **stages})

    def add_publish_stage(self, session_id: str, stage: str, duration_ms: float):
        """Attach a stage measured outside the publish call itself."""
        if self._publish_timings and self._publish_timings[-1]["session"] == session_id:
            self._publish_timings[-1][stage] = round(duration_ms, 3)

    def _publish_timing_summary(self) -> dict:
        if not self._publish_timings:
            return {"samples": 0}
        stages = (
            "queue_wait",
            "admit",
            "retire_shadow",
            "active_check",
            "reset_kv",
            "publish",
            "announce",
        )
        summary = {"samples": len(self._publish_timings), "last": {}}
        for stage in stages:
            values = [
                record[stage]
                for record in self._publish_timings
                if isinstance(record.get(stage), (int, float))
            ]
            if values:
                summary["last"][stage] = round(values[-1], 3)
                summary.setdefault("p50", {})[stage] = round(median(values), 3)
        return summary

    def audit(self) -> dict:
        """Read-only per-session accounting for acceptance tests."""
        return {
            "attached": sorted(self.versions),
            "published": dict(self.published),
            "pending_commit": sorted(self.pending_commit),
            "publishing": sorted(self.publishing),
            "invalidation_pending": sorted(self.invalidation_pending),
            "publish_timing": self._publish_timing_summary(),
            "shadow_kv": self.shadow.audit(),
        }

    def _register_retention(self, session_id: str) -> None:
        """Tell MemT that this native session's KV belongs to the session.

        Retained KV is what makes a turn extend the acknowledged prefix, so the
        memory side must own the reset/close of those rows.
        """
        if self.retain_kv and session_id in self.scheduler.session_controller:
            self.runtime.kv_sessions.add(session_id)

    def _close_native(self, session_id: str) -> None:
        from sglang.srt.managers.io_struct import CloseSessionReqInput

        if session_id in self.scheduler.session_controller:
            self.scheduler.session_controller.close(
                CloseSessionReqInput(session_id=session_id)
            )

    def _control(self, envelope: dict) -> Any:
        # Read-only entry point: MemT owns the state, SGLang owns the timing.
        # It goes through the same forward-stream fence as every other control
        # message, so a retire can never race an in-flight forward.
        from sglang.srt.memory.control import execute_control

        return execute_control(self.scheduler, envelope)

    def _forget_admission(self, rid: str) -> None:
        cache = self._streaming_cache()
        versions = getattr(cache, "admission_versions", None)
        if versions is not None:
            versions.pop(rid, None)

    def _stamp_version(self, session_id: str, version: Optional[int]) -> None:
        cache = self._streaming_cache()
        if cache is not None:
            cache.set_memory_version(session_id, version)

    def _streaming_cache(self) -> Any:
        cache = getattr(self.scheduler, "tree_cache", None)
        if hasattr(cache, "set_memory_version"):
            return cache
        inner = getattr(cache, "session", None)
        if hasattr(inner, "set_memory_version"):
            return inner
        return None

    def _discard_commit_slot(self, session_id: str) -> None:
        """Drop the committed segment a session kept for continuation."""
        cache = self._streaming_cache()
        discard = getattr(cache, "discard_commit_slot", None)
        if discard is not None:
            discard(session_id)

    def _audit_lifecycle(self, action: str, session_id: str, **fields) -> None:
        """Observation only: which state change actually took effect, and when."""
        if not audit.ENABLED:
            return
        cache = self._streaming_cache()
        slot = getattr(getattr(cache, "slots", None), "get", lambda _: None)(session_id)
        instance = None
        worker_sessions = getattr(self.runtime, "worker_sessions", None)
        if worker_sessions is not None:
            instance = getattr(worker_sessions, "instances", {}).get(session_id)
        audit.lifecycle(
            action,
            session_id,
            instance=instance,
            published_version=self.published.get(session_id),
            memory_version=self.versions.get(session_id),
            slot_present=slot is not None,
            slot_version=getattr(slot, "memory_version", None) if slot else None,
            slot_cover=getattr(slot, "kv_committed_len", None) if slot else None,
            **fields,
        )
