"""The only place where the decision layer touches SGLang internals.

Everything below this file works on plain values (tenant names, seconds, token
counts).  Two facts can only be read from the running server:

* which session a request belongs to, and which tenant owns that session;
* whether a prefill is a commit (the memory runtime, not the request, knows).

If the memory runtime or the request shape changes, only this file changes.
"""

from __future__ import annotations

from sglang.srt.memory.ledger.cost import COMMIT, DECODE, PREFILL, Action



class Adapters:
    @staticmethod
    def session_of(req) -> str | None:
        session = getattr(req, "session", None)
        if session is not None:
            value = getattr(session, "session_id", None)
            if value is not None:
                return value
        sid = getattr(req, "session_id", None)
        if sid is not None:
            return sid
        from sglang.srt.memory.protocol.requests import MemoryRequest
        try:
            return MemoryRequest.from_rid(getattr(req, "rid", None)).session
        except ValueError:
            return None

    @staticmethod
    def tenant_of(session: str | None) -> str:
        if session is None:
            return "default"
        try:
            from sglang.srt.memory.ledger.stats import registry

            bound = registry.tenant_of.get(session)
            if not bound:
                bound = getattr(registry, "retired_tenant", {}).get(session)
            if bound:
                return bound
        except Exception:  # statistics must never gate scheduling
            pass
        # The bench names sessions "<tenant>#<slot>#<wave>"; fall back to it.
        return session.split("#", 1)[0] if "#" in session else "default"

    @staticmethod
    def is_commit(scheduler, req) -> bool:
        memory = getattr(scheduler, "memory", None)
        runtime = getattr(memory, "runtime", None)
        requests = getattr(getattr(runtime, "worker_sessions", None), "requests", None)
        record = requests.get(req.rid) if requests else None
        if record is not None:
            return record.request.operation == "commit"
        # For timing only. Never authorize a transaction from this fallback.
        from sglang.srt.memory.protocol.requests import MemoryRequest
        try:
            return MemoryRequest.from_rid(req.rid).operation == "commit"
        except ValueError:
            return False

    @staticmethod
    def batch_action(batch, commit: bool) -> Action:
        """Describe a finished batch as one atomic action."""
        reqs = list(getattr(batch, "reqs", ()) or ())
        longest = max(
            (len(getattr(req, "origin_input_ids", ()) or ()) for req in reqs), default=0
        )
        if not batch.forward_mode.is_extend():
            return Action(DECODE, longest, len(reqs))
        lengths = getattr(batch, "extend_lens", None)
        if lengths is not None and len(lengths) == len(reqs):
            longest = max(lengths, default=0)
        return Action(COMMIT if commit else PREFILL, longest, len(reqs))

batch_action = Adapters.batch_action
is_commit = Adapters.is_commit
session_of = Adapters.session_of
tenant_of = Adapters.tenant_of







