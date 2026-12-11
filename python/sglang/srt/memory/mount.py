"""Bind native SGLang sessions to MemT memory sessions.

SGLang owns the session lifecycle, so it also owns *when* memory state becomes
resident and when it is released:

* ``open`` is called from ``Scheduler.open_session``. It materializes the
  memory session (``create``) and, when KV retention is enabled, the native
  streaming session that MemT manages.
* ``close`` is called when a native close has *completed*: either immediately
  (idle session) or later from ``SessionController``'s deferred-close path.
  The direction is one-way. A memory operation never re-enters the native
  close path; it only updates the register of sessions that retain KV.

The published memory version is tracked here as well. A publish makes every
KV row computed against the previous state unusable, so the streaming cache is
told which version the session is now at; slots keep the version they were
built with and are ignored when the two disagree.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)


class SessionMemory:
    """Per-worker session lifecycle owner for matrix memory."""

    def __init__(self, scheduler: Any, runtime: Any):
        self.scheduler = scheduler
        self.runtime = runtime
        self.versions: dict[str, int] = {}
        self._closing: set[str] = set()
        self._retiring: set[str] = set()
        # Sessions whose native KV MemT is resetting right now (publish, a
        # reading-policy change or an explicit KV reset). Those close events
        # close the native KV, not the session.
        self._native_reset: set[str] = set()

    # -- read-only views used by the scheduler --

    def handles(self, session_id: Optional[str]) -> bool:
        return session_id is not None and session_id in self.versions

    def version(self, session_id: str) -> int:
        return self.versions.get(session_id, 0)

    @property
    def retain_kv(self) -> bool:
        return bool(getattr(self.scheduler.server_args, "enable_streaming_session", False))

    # -- session lifecycle --

    def open(self, recv_req: Any) -> Any:
        """Create memory state for a freshly opened native session."""
        from sglang.srt.managers.io_struct import OpenSessionReqOutput

        session_id = recv_req.session_id
        if session_id is None:
            return OpenSessionReqOutput(session_id=session_id, success=False)
        if session_id in self.versions:
            return OpenSessionReqOutput(session_id=session_id, success=True)

        # A client may have created the memory session before opening the
        # native one; adopt it instead of failing the open.
        if session_id in self.runtime.worker_sessions.pool.sessions:
            self._adopt(session_id)
            return OpenSessionReqOutput(session_id=session_id, success=True)

        native_exists = session_id in self.scheduler.session_controller
        retain = self.retain_kv and not native_exists
        try:
            self._control(
                {"action": "create", "session": session_id, "retain_kv": retain}
            )
        except Exception as error:  # MemT capacity/session errors are user errors
            logger.warning("Memory session create failed for %s: %s", session_id, error)
            return OpenSessionReqOutput(session_id=session_id, success=False)
        self._adopt(session_id)
        return OpenSessionReqOutput(session_id=session_id, success=True)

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
            try:
                self._control({"action": "close", "session": session_id})
            except Exception as error:
                logger.warning(
                    "Memory session close failed for %s: %s", session_id, error
                )
        finally:
            self._closing.discard(session_id)
            self.versions.pop(session_id, None)
            self._stamp_version(session_id, None)

    def on_native_closed(self, session_id: str) -> None:
        """Hook for ``SessionController`` once native KV is fully released."""
        if session_id in self._native_reset:
            # MemT closed the native KV on purpose (reset_kv) and reopens it
            # itself; the memory session is still alive.
            return
        self.close(session_id, native_released=True)

    def begin_native_reset(self, session_id: str) -> None:
        """Open a window in which a native close is not a session end."""
        self._native_reset.add(session_id)

    def end_native_reset(self, session_id: str) -> None:
        self._native_reset.discard(session_id)

    def note_publish(self, session_id: str) -> Optional[int]:
        """Record a published memory version; invalidates older KV rows."""
        if session_id not in self.versions:
            return None
        self.versions[session_id] += 1
        self._stamp_version(session_id, self.versions[session_id])
        return self.versions[session_id]

    # -- request lifecycle --

    def check_admission(self, recv_req: Any) -> Any:
        """Reject a memory request before it is turned into a native ``Req``."""
        from memt_sglang.protocol import is_memt_rid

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
        params = recv_req.session_params
        if request.operation == "commit":
            if params is not None:
                return AbortReq(
                    rid=rid,
                    abort_message="A commit must not continue a native session",
                )
            if len(recv_req.input_ids or ()) != request.length:
                return AbortReq(
                    rid=rid,
                    abort_message="A commit must be one complete prefill",
                )
            if getattr(self.scheduler, "chunked_prefill_size", None):
                return AbortReq(
                    rid=rid, abort_message="A commit cannot be split by chunked prefill"
                )
        elif params is not None and params.id != request.session:
            return AbortReq(rid=rid, abort_message="Memory request session mismatch")
        return None

    def on_step_finished(self, reqs: Any) -> None:
        """Retire memory requests whose native request just reached a terminal state."""
        for req in reqs:
            if req.finished_reason is None and req.to_finish is None:
                continue
            self.retire(req.rid)

    def on_abort(self, rid: str) -> None:
        """A waiting or running request was aborted by the scheduler."""
        self.retire(rid)

    def on_retract(self, req: Any) -> None:
        """Preemption frees KV but may be retried, except for a commit.

        A query only reads published state, so keeping its prepared record lets
        the retried forward plan it again. A commit writes its candidate slot;
        retrying is only safe before any forward ran, and admission already
        guarantees a commit is one unsplit prefill, so fence it conservatively.
        """
        record = self.runtime.worker_sessions.requests.get(req.rid)
        if record is None or record.complete:
            return
        if record.request.operation == "commit":
            self.retire(req.rid)

    def retire(self, rid: str) -> None:
        """Fence one memory request; late native steps then become no-ops."""
        if rid in self._retiring:
            return
        record = self.runtime.worker_sessions.requests.get(rid)
        if record is None:
            return
        self._retiring.add(rid)
        try:
            self._control(
                {
                    "action": "fence",
                    "session": record.request.session,
                    "request_id": rid,
                }
            )
        except Exception as error:  # never let retirement break the scheduler loop
            logger.warning("Memory request retire failed for %s: %s", rid, error)
        finally:
            self._retiring.discard(rid)

    # -- internals --

    def _adopt(self, session_id: str) -> None:
        self.versions.setdefault(session_id, 0)
        self._stamp_version(session_id, self.versions[session_id])

    def _control(self, envelope: dict) -> Any:
        # Read-only entry point: MemT owns the state, SGLang owns the timing.
        from memt_sglang.runtime.control import worker_control

        return worker_control(self.scheduler, envelope)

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
