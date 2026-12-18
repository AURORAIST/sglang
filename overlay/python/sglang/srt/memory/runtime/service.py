"""Tokenizer-owned leases and worker-confirmed transactions on one server."""

import asyncio
import logging
from dataclasses import dataclass, field
from time import monotonic, monotonic_ns
from uuid import uuid4

from sglang.srt.memory.protocol import (
    DEFAULT_LEASE_SECONDS,
    HTTP_PROTOCOL,
    MAX_LEASE_SECONDS,
    SNAPSHOT_FORMAT,
    CapacityError,
    MemoryRequest,
    ReceiptStatus,
    RestoreRequired,
    SessionError,
    TransactionStatus,
    UnknownSessionError,
    validate_boolean,
    validate_payload,
    validate_session_id,
)
from sglang.srt.memory.runtime.stats import merge_stats
from sglang.srt.memory.runtime.tenancy import TenantDirectory, ensure_owner
from sglang.srt.memory.runtime.config import (
    MAX_CONTROL_ARGUMENT_LENGTH,
    RETIRE_POLL_SECONDS,
    RETIRE_TIMEOUT_SECONDS,
    RuntimeConfig,
    auto_eviction_enabled,
    host_capacity_bytes,
)

logger = logging.getLogger(__name__)


@dataclass
class Session:
    rank: int
    token: str | None = None
    expires: float = 0
    busy: bool = False
    uncertain: bool = False
    retain_kv: bool = False
    memory_read: bool = True
    # Logical conversation history: the acknowledged prompt+output tokens this
    # session may continue. It survives a physical KV reclaim, because the
    # native streaming session keeps the same history in its own token arrays.
    context_ids: list = field(default_factory=list)
    # How much of ``context_ids`` is still backed by resident native KV. They
    # diverge after an independent reclaim: the history stays valid, but the
    # rows are gone, so the next turn can reuse none of it.
    resident_prefix_len: int = 0
    pending_input: list = field(default_factory=list)
    # Start of the request the client is waiting for, in monotonic nanoseconds.
    started_ns: int = 0
    active_query: str | None = None
    active_internal: str | None = None
    last_query: str | None = None
    cancelled_query: str | None = None
    restore_task: asyncio.Task | None = None
    migration: tuple[str, str, int | None] | None = None
    instance: str = field(default_factory=lambda: uuid4().hex)
    tenant_id: str = "default"
    # None means unallocated or unknown. Only a known cold session needs an
    # ensure_gpu RPC before prepare; the worker remains authoritative.
    gpu_ready: bool | None = None


class SessionService:
    def __init__(
        self,
        channel,
        identity,
        *,
        dp_size,
        clock=monotonic,
        native_stream_incremental=None,
    ):
        config = RuntimeConfig.from_hf_config(identity)
        self.channel = channel
        self.dp_size = dp_size
        self.host_residency = host_capacity_bytes() > 0
        self.auto_eviction = auto_eviction_enabled()
        self.max_sessions = config.max_sessions_per_rank
        self.tenancy = TenantDirectory.from_env()
        self.max_prefill_tokens = identity["max_prefill_tokens"]
        self.chunk_tokens = identity["chunk_tokens"]
        self.sessions = {}
        self.clock = clock
        self.native_stream_incremental = native_stream_incremental or (lambda: False)
        self.epoch = uuid4().hex
        self.snapshot_identity = identity.get("snapshot_identity")
        self.memory_encoding = identity.get("memory_encoding")

        from sglang.srt.memory.runtime.optimizer import PlacementOptimizer

        self.optimizer = PlacementOptimizer(self)
        self.optimizer.start()

    def capabilities(self):
        return {
            "protocol": HTTP_PROTOCOL,
            "epoch": self.epoch,
            "memory_snapshot": SNAPSHOT_FORMAT,
            "chunk_tokens": self.chunk_tokens,
            "max_prefill_tokens": self.max_prefill_tokens,
            "snapshot_identity": self.snapshot_identity,
            "memory_encoding": self.memory_encoding,
            "host_residency": self.host_residency,
            "auto_eviction": self.auto_eviction,
            # A client can tell whether the tenant it names is trusted or must
            # be proven by an API key before it caches anything locally.
            "tenant_auth": self.tenancy.mode,
        }

    def authenticate(self, authorization, tenant_key=None):
        return self.tenancy.identify(authorization, tenant_key)

    def _authorize(self, state, tenant):
        ensure_owner(state.tenant_id, tenant, self.tenancy.enforced)

    def _check_epoch(self, epoch):
        if epoch is not None and epoch != self.epoch:
            raise SessionError("Engine epoch changed; create a new session")

    async def _call(self, state, action, session, **payload):
        try:
            return await self.channel().call(
                state.rank, action, session=session, instance=state.instance, **payload
            )
        except BaseException as error:
            # A correlated negative reply is known. Transport loss/cancellation
            # leaves only this session uncertain until a new fence is acknowledged.
            if not isinstance(error, (ValueError, SessionError)):
                state.uncertain = True
                state.gpu_ready = None
            if isinstance(error, RestoreRequired):
                state.gpu_ready = False
            raise

    def _state(self, session):
        if session not in self.sessions:
            # Same class the worker uses, so a recovery path can tell "the
            # entry is gone" from "the entry is busy" without inspecting text.
            raise UnknownSessionError("Unknown session; create_session first")
        return self.sessions[session]

    def _owned(self, session, token, *, recovery=False, join_restore=False):
        state = self._state(session)
        if not token or token != state.token:
            raise SessionError("A valid session lease is required")
        if state.busy and not (join_restore and state.restore_task is not None):
            raise SessionError("Session has an active operation")
        if not recovery and (state.uncertain or self.clock() >= state.expires):
            raise SessionError(
                "Lease expired or result uncertain; recover before reuse"
            )
        return state

    async def _recover(self, state, session):
        try:
            if state.migration is not None:
                await self._migrate(state, session, *state.migration)
            result = await self._call(state, "fence", session)
        except UnknownSessionError:
            # Only this error proves the worker holds no such session, so the
            # lost reply belonged to a create that never took effect or to a
            # close that did. Either way there is nothing left to fence, and
            # keeping the tokenizer entry would reserve a session slot that no
            # worker holds.
            del self.sessions[session]
            raise
        except SessionError:
            # Any other session error describes a session that still exists
            # (an active operation, a lease conflict, a worker that rejected
            # the fence for its own reason). The control channel maps unknown
            # worker errors onto SessionError too, so dropping the entry here
            # would destroy a live session -- and its memory slot -- on a
            # transient condition. Keep it and let the caller retry.
            raise
        if result["status"] == TransactionStatus.OPEN:
            result = await self._call(
                state, "abort", session, transaction=result["transaction"]
            )
        state.uncertain = False
        if type(result.get("memory_read")) is bool:
            state.memory_read = result["memory_read"]
        return result

    async def control(self, payload, tenant=None):
        if not isinstance(payload, dict):
            raise ValueError("Expected a control object")
        self._check_epoch(payload.get("epoch"))
        action = payload.get("action")
        session = payload.get("session")
        validate_session_id(session)
        if action != "create":
            # Ownership is checked before the action resolves anything: a
            # cross-tenant probe must not learn whether the session is busy,
            # leased or even alive.
            self._authorize(self._state(session), tenant)
        match action:
            case "create":
                return await self._create(payload, session, tenant=tenant)
            case "inspect":
                return await self._inspect(session, self._state(session))
            case "cancel":
                return await self._cancel(payload, session, self._state(session))
            case (
                "acquire"
                | "renew"
                | "release"
                | "begin"
                | "publish"
                | "abort"
                | "status"
                | "reset"
                | "close"
                | "kv_reset"
                | "kv_reclaim"
                | "export"
                | "import"
                | "memory_read"
                | "recover"
                | "evict"
                | "restore"
            ):
                state = self._state(session)
            case _:
                raise ValueError("Unknown control action")
        ttl = payload.get("ttl", DEFAULT_LEASE_SECONDS)
        if type(ttl) not in (int, float) or not 1 <= ttl <= MAX_LEASE_SECONDS:
            raise ValueError(
                f"Lease ttl must be between 1 and {MAX_LEASE_SECONDS} seconds"
            )
        if action == "acquire":
            return await self._acquire(session, state, ttl)
        
        state = self._owned(
            session,
            payload.get("lease"),
            recovery=action in {"recover", "status", "release", "close"}
            or (action in {"evict", "restore"} and state.migration is not None),
        )
        state.busy = True
        try:
            match action:
                case "renew":
                    return await self._renew(state, ttl)
                case "release":
                    return await self._release(session, state)
                case "recover":
                    return await self._recover_control(session, state, ttl)
                case "evict" | "restore":
                    if state.migration is not None and "migration_id" not in payload:
                        pending_action, migration_id, expected = state.migration
                        if action != pending_action:
                            raise SessionError(
                                "Recover the pending MemT migration first"
                            )
                    else:
                        migration_id = payload.get("migration_id", uuid4().hex)
                        expected = payload.get("expected_version")
                    return await self._migrate(
                        state, session, action, migration_id, expected
                    )
                case "begin":
                    return await self._begin(payload, session, state)
                case "publish":
                    return await self._publish(payload, session, state)
                case "abort":
                    return await self._abort(payload, session, state)
                case "status":
                    return await self._status(session, state)
                case "reset":
                    return await self._reset(session, state)
                case "close":
                    return await self._close(session, state)
                case "kv_reset":
                    return await self._kv_reset(session, state)
                case "kv_reclaim":
                    return await self._kv_reclaim(session, state)
                case "export":
                    return await self._export(payload, session, state)
                case "import":
                    return await self._import(payload, session, state)
                case "memory_read":
                    return await self._memory_read(payload, session, state)
        finally:
            state.busy = False

    async def _create(self, payload, session, tenant=None):
        if session in self.sessions:
            raise SessionError("Session already exists")
        source = payload.get("source")
        if source is not None:
            validate_session_id(source)
        source_state = (
            self._owned(source, payload.get("source_lease")) if source else None
        )
        if source_state is not None:
            # Cloning reads another session's memory, so it is an access too.
            self._authorize(source_state, tenant)
        counts = [
            sum(session_state.rank == rank for session_state in self.sessions.values())
            for rank in range(self.dp_size)
        ]
        candidates = [
            rank for rank, count in enumerate(counts) if count < self.max_sessions
        ]
        if source_state:
            candidates = (
                [source_state.rank]
                if counts[source_state.rank] < self.max_sessions
                else []
            )
        if not candidates:
            raise CapacityError("Session capacity exhausted")
        retain_kv = payload.get("retain_kv", False)
        validate_boolean(retain_kv, "retain_kv")
        memory_read = payload.get("memory_read", True)
        validate_boolean(memory_read, "memory_read")
        # With a key map configured the tenant comes from the credential; a
        # payload that names a different one is a refusal, not a rename.
        tenant_id = self.tenancy.resolve(tenant, payload.get("tenant_id"))
        state = Session(
            min(candidates, key=lambda rank: (counts[rank], rank)),
            busy=True,
            retain_kv=retain_kv,
            memory_read=memory_read,
            tenant_id=tenant_id,
        )
        self.sessions[session] = state
        if source_state:
            source_state.busy = True
        try:
            result = await self._call(
                state,
                "create",
                session,
                source=source,
                retain_kv=retain_kv,
                memory_read=memory_read,
                # The scheduler keeps the account, so it has to learn the tenant
                # once; every later event is attributed from this map.
                tenant_id=tenant_id,
            )
            return {"session": session, "epoch": self.epoch, **result}
        except (SessionError, ValueError):
            del self.sessions[session]
            raise
        finally:
            state.busy = False
            if source_state:
                source_state.busy = False

    async def _inspect(self, session, state):
        return {
            "session": session,
            "epoch": self.epoch,
            "busy": state.busy,
            "uncertain": state.uncertain,
            "memory_read": state.memory_read,
            "retain_kv": state.retain_kv,
            "lease_held": state.token is not None,
        }

    async def _cancel(self, payload, session, state):
        if not payload.get("lease") or payload["lease"] != state.token:
            raise SessionError("A valid session lease is required")
        rid = payload.get("request_id")
        if not isinstance(rid, str):
            raise ValueError("cancel requires request_id")
        if state.busy:
            if rid != state.active_query or state.active_internal is None:
                raise SessionError("Cancel ID does not match the active query")
            state.cancelled_query = rid
            await self._call(state, "fence", session, request_id=state.active_internal)
            deadline = monotonic() + RETIRE_TIMEOUT_SECONDS
            while state.busy:
                if monotonic() >= deadline:
                    state.uncertain = True
                    raise TimeoutError("Cancelled request has not retired")
                await asyncio.sleep(RETIRE_POLL_SECONDS)
        elif rid not in {state.last_query, state.cancelled_query}:
            raise SessionError("Cancel ID does not match the latest query")
        # Also handle stop arriving just after natural completion. The
        # caller keeps authoritative pre-turn context and replays it next.
        if state.uncertain:
            raise SessionError("Recover the uncertain cancellation before reuse")
        state.busy = True
        try:
            if state.retain_kv:
                await self._call(state, "kv_reset", session)
                state.context_ids.clear()
                state.resident_prefix_len = 0
            state.cancelled_query = rid
            return {"status": "cancelled", "request_id": rid}
        finally:
            state.busy = False

    async def _acquire(self, session, state, ttl):
        if state.busy or (state.token and self.clock() < state.expires):
            raise SessionError("Session lease is held by another operation")
        state.busy = True
        try:
            # Expiration is reclaimed lazily, always after a worker fence.
            if state.token or state.uncertain:
                await self._recover(state, session)
            state.token = uuid4().hex
            state.expires = self.clock() + ttl
            return {"lease": state.token, "ttl": ttl}
        finally:
            state.busy = False

    async def _renew(self, state, ttl):
        state.expires = self.clock() + ttl
        return {"ttl": ttl}

    async def _release(self, session, state):
        result = await self._recover(state, session)
        state.token = None
        return result

    async def _recover_control(self, session, state, ttl):
        result = await self._recover(state, session)
        state.expires = self.clock() + ttl
        return result

    @staticmethod
    def _string_arguments(**arguments):
        if any(
            not isinstance(value, str)
            or not value
            or len(value) > MAX_CONTROL_ARGUMENT_LENGTH
            for value in arguments.values()
        ):
            raise ValueError("Control arguments must be nonempty bounded strings")
        return arguments

    @staticmethod
    def _clear_context(state):
        # Even a lost acknowledgement may follow native KV invalidation.
        state.context_ids.clear()
        state.resident_prefix_len = 0
        state.last_query = None
        state.cancelled_query = None

    async def _begin(self, payload, session, state):
        arguments = self._string_arguments(transaction=payload.get("transaction"))
        return await self._allocate_request(
            state, "begin", session, can_restore=self.auto_eviction, **arguments
        )

    async def _publish(self, payload, session, state):
        arguments = self._string_arguments(transaction=payload.get("transaction"))
        if "memory_read" in payload:
            arguments["memory_read"] = validate_boolean(
                payload["memory_read"], "memory_read"
            )
        self._clear_context(state)
        result = await self._call(state, "publish", session, **arguments)
        if "memory_read" in arguments:
            state.memory_read = arguments["memory_read"]
        return result

    async def _abort(self, payload, session, state):
        arguments = self._string_arguments(transaction=payload.get("transaction"))
        return await self._call(state, "abort", session, **arguments)

    async def _status(self, session, state):
        return await self._call(state, "status", session)

    async def _reset(self, session, state):
        if self.host_residency:
            status = await self._status(session, state)
            if status.get("residency") == "dram_resident":
                raise SessionError("restore_required")
        self._clear_context(state)
        return await self._call(state, "reset", session)

    async def _close(self, session, state):
        result = await self._call(state, "close", session)
        del self.sessions[session]
        return result

    async def _kv_reset(self, session, state):
        self._clear_context(state)
        return await self._call(state, "kv_reset", session)

    async def _kv_reclaim(self, session, state):
        """Release the physical KV while keeping the logical conversation.

        Unlike ``kv_reset`` this does not forget the acknowledged prefix: the
        native streaming session still holds the same token history, so the
        next turn prepends it and rebuilds the rows from scratch. If that
        history had been dropped, forwarding only the suffix would silently
        change the model input, which is exactly what an honest reclaim must
        not do.
        """
        if not state.retain_kv:
            raise SessionError("Session does not retain native KV")
        result = await self._call(state, "kv_reclaim", session)
        state.resident_prefix_len = 0
        return result

    async def rank_stats(self):
        """Aggregate the account each scheduler rank keeps for itself.

        The numbers are written where placement is decided, so asking the ranks
        is the only way to read the same values the eviction policy sees.
        """
        from sglang.srt.memory.control import call_rank

        manager = self.channel().manager
        payloads, errors = [], {}
        for rank in range(self.dp_size):
            try:
                payloads.append(await call_rank(manager, rank, "stats"))
            except Exception as error:  # noqa: BLE001 - one rank must not hide the rest
                errors[rank] = str(error)
        stats = merge_stats(payloads)
        if errors:
            stats["errors"] = errors
        return stats

    async def prefetch(self, session):
        """Restore one idle session to the GPU under a lease of its own.

        A session nobody holds is the only one the optimizer may touch: taking
        the lease of a client would corrupt its turn. Restoring an already
        resident session is a no-op in the worker, so this stays idempotent.
        """
        state = self.sessions.get(session)
        if state is None or state.busy:
            return False
        if state.token and self.clock() < state.expires:
            return False
        acquired = await self.control(
            {"action": "acquire", "session": session, "ttl": DEFAULT_LEASE_SECONDS}
        )
        lease = acquired["lease"]
        try:
            await self.control(
                {
                    "action": "restore",
                    "session": session,
                    "lease": lease,
                    "migration_id": uuid4().hex,
                }
            )
        except (SessionError, ValueError) as error:
            # No capacity, a closed session, or a version change: the next
            # optimization round re-evaluates instead of retrying blindly.
            logger.info("MemT prefetch of %s skipped: %s", session, error)
            return False
        finally:
            await self.control(
                {"action": "release", "session": session, "lease": lease}
            )
        return True

    async def _export(self, payload, session, state):
        arguments = {
            "file": (
                uuid4().hex + ".safetensors"
                if payload.get("file") is None
                else payload["file"]
            ),
            "encoding": payload.get("encoding"),
        }
        if payload.get("transaction") is not None:
            arguments["transaction"] = payload["transaction"]
        arguments = self._string_arguments(**arguments)
        overwrite = validate_boolean(payload.get("overwrite", False), "overwrite")
        return await self._call(
            state,
            "export",
            session,
            **arguments,
            overwrite=overwrite,
        )

    async def _import(self, payload, session, state):
        arguments = self._string_arguments(
            **{key: payload.get(key) for key in ("transaction", "file", "encoding")}
        )
        return await self._call(state, "import", session, **arguments)

    async def _memory_read(self, payload, session, state):
        enabled = validate_boolean(payload.get("enabled"), "enabled")
        self._clear_context(state)
        result = await self._call(state, "memory_read", session, enabled=enabled)
        state.memory_read = enabled
        return result

    async def _migrate(self, state, session, action, migration_id, expected=None):
        self._string_arguments(migration_id=migration_id)
        if expected is not None and (type(expected) is not int or expected < 0):
            raise ValueError("expected_version must be a nonnegative integer")
        request = (action, migration_id, expected)
        if state.migration is not None and state.migration != request:
            raise SessionError("Retry the pending MemT migration with its original ID")
        state.migration = request
        try:
            # The transfer's bytes and duration are accounted where it finished,
            # on the scheduler that ran it; repeating the cost here would count
            # every migration twice.
            result = await self._call(
                state,
                action,
                session,
                migration_id=migration_id,
                expected_version=expected,
            )
        except (SessionError, ValueError):
            state.migration = None
            raise
        state.migration = None
        state.uncertain = False
        residency = result.get("current_residency", result.get("residency"))
        if residency is not None:
            state.gpu_ready = {"gpu_resident": True, "dram_resident": False}.get(
                residency
            )
        return result

    async def _allocate_request(
        self, state, action, session, *, can_restore, **payload
    ):
        if self.auto_eviction and can_restore:
            admission_id = uuid4().hex
            try:
                return await self._call(
                    state, action, session, admission_id=admission_id, **payload
                )
            except (SessionError, ValueError):
                raise
            except BaseException:
                # Reconcile a pending eviction/restore without replaying the
                # original Prepare or Begin after the caller has gone away.
                state.migration = ("ensure_gpu", admission_id, None)
                raise
        try:
            return await self._call(state, action, session, **payload)
        except RestoreRequired:
            if not can_restore:
                raise
            await self._migrate(state, session, "ensure_gpu", uuid4().hex)
            return await self._call(state, action, session, **payload)

    async def _ensure_gpu(self, session, state):
        try:
            await self._migrate(state, session, "ensure_gpu", uuid4().hex)
        finally:
            state.restore_task = None
            state.busy = False

    async def prepare(self, payload, tenant=None):
        self._check_epoch(payload.get("memt_epoch"))
        request = validate_payload(payload, max_prefill_tokens=self.max_prefill_tokens)
        # Identity is checked before any state is read for the request: a
        # foreign tenant learns nothing about the session's lease or placement.
        self._authorize(self._state(request.session), tenant)
        token = payload.get("memt_lease")
        automatic_restore = (
            self.host_residency
            and not self.auto_eviction
            and request.operation == "query"
            and self._state(request.session).gpu_ready is False
        )
        state = self._owned(request.session, token, join_restore=automatic_restore)
        if payload.get("session_params") and not state.retain_kv:
            raise SessionError("Session was not created with retain_kv")
        ids = payload["input_ids"]
        if request.operation == "query" and state.retain_kv:
            prefix = state.context_ids
            if ids[: len(prefix)] != prefix or len(ids) <= len(prefix):
                raise SessionError(
                    "KV continuation requires the exact acknowledged token prefix"
                )
        if automatic_restore:
            if state.restore_task is None:
                state.busy = True
                state.restore_task = asyncio.create_task(
                    self._ensure_gpu(request.session, state)
                )
                state.restore_task.add_done_callback(
                    lambda task: None if task.cancelled() else task.exception()
                )
            await asyncio.shield(state.restore_task)
            if self._owned(request.session, token) is not state:
                raise SessionError("MemT session changed during recovery")
        state.busy = True
        state.started_ns = monotonic_ns()
        if request.operation == "query":
            # The prompt is the denominator of a token-weighted hit rate: reuse
            # is the slice served from retained state, not "one cache hit".
            state.pending_input = list(ids)
        # Never let reused public RIDs authorize an old, still-retiring request.
        internal = MemoryRequest(
            request.session, request.operation, uuid4().hex, length=request.length
        )
        if request.operation == "query":
            state.active_query = request.rid
            state.active_internal = internal.rid
            state.cancelled_query = None
        # Query and commit traffic is accounted at the fence, in the process
        # that also ranks sessions for eviction; a prepared request that never
        # ran therefore never looks like a read or a write.
        try:
            await self._allocate_request(
                state,
                "prepare",
                request.session,
                can_restore=self.host_residency and request.operation == "query",
                request_id=internal.rid,
                transaction=payload.get("memt_transaction"),
                receipt=request.nonce,
            )
            state.gpu_ready = True
        except BaseException:
            state.busy = False
            state.active_query = state.active_internal = None
            raise
        forwarded = dict(payload)
        forwarded.pop("memt_lease", None)
        forwarded.pop("memt_transaction", None)
        forwarded.pop("memt_epoch", None)
        forwarded.update(rid=internal.rid, routed_dp_rank=state.rank)
        if request.operation == "query" and state.retain_kv:
            state.pending_input = list(ids)
            forwarded["input_ids"] = ids[len(state.context_ids) :]
            forwarded["session_params"] = {"id": request.session}
        from sglang.srt.memory.runtime import audit

        audit.tokenizer_event(
            "prepare",
            request.session,
            instance=state.instance,
            client_rid=request.rid,
            internal_rid=internal.rid,
            operation=request.operation,
            read_mode=state.memory_read,
            retain_kv=state.retain_kv,
            input_len=len(ids),
            # What this turn was handed: the whole prompt, or -- for a retained
            # query -- only the suffix the native session has not seen yet.
            context_len=len(state.context_ids),
            forwarded_len=len(forwarded.get("input_ids") or ()),
        )
        return request, internal, state, forwarded

    async def finish(self, request, internal, state, *, success, result=None):
        completed = bool(success) and state.cancelled_query != request.rid
        try:
            # Token identity travels with the fence: the scheduler prices what
            # was actually forwarded and how much of it came from retained
            # state, instead of guessing from a post-request counter.
            prompt_tokens = (
                len(state.pending_input)
                if request.operation == "query"
                else (request.length or 0)
            )
            reused_tokens = (
                state.resident_prefix_len
                if request.operation == "query" and state.retain_kv
                else 0
            )
            latency_ms = (
                (monotonic_ns() - state.started_ns) / 1e6
                if state.started_ns
                else 0.0
            )
            # The outcome travels with the fence: the worker counts a read or a
            # write only for a request that really produced one.
            status = await self._call(
                state,
                "fence",
                request.session,
                request_id=internal.rid,
                outcome="completed" if completed else "aborted",
                prompt_tokens=prompt_tokens,
                reused_tokens=reused_tokens,
                latency_ms=latency_ms,
            )
            if (
                success
                and request.operation == "commit"
                and status.get("receipts", {}).get(request.nonce)
                != ReceiptStatus.APPLIED
            ):
                raise SessionError("Commit did not finish; abort this transaction")
            if request.operation == "query" and state.retain_kv:
                # A memory fence retires authorization; native abort cleanup may
                # need another scheduler iteration before releasing KV/Mamba.
                deadline = self.clock() + RETIRE_TIMEOUT_SECONDS
                while True:
                    observation = await self._call(state, "status", request.session)
                    if not observation["kv"]["inflight"]:
                        break
                    if self.clock() >= deadline:
                        state.uncertain = True
                        raise TimeoutError("Native KV retirement timed out")
                    await asyncio.sleep(RETIRE_POLL_SECONDS)
                if success and state.cancelled_query != request.rid:
                    output = (
                        result.get("output_ids") if isinstance(result, dict) else None
                    )
                    if not isinstance(output, list) or any(
                        type(output_token) is not int for output_token in output
                    ):
                        state.uncertain = True
                        raise SessionError("Missing authoritative output token IDs")

                    state.context_ids = state.pending_input + output
                    # The turn just rebuilt every row of the new context, so the
                    # whole acknowledged history is resident again.
                    state.resident_prefix_len = len(state.context_ids)
                    result["memt_kv"] = observation["kv"]
                else:
                    # Native abort drops KV and retains old token arrays. Reset
                    # that internal cache context explicitly before full replay.
                    await self._call(state, "kv_reset", request.session)
                    state.context_ids.clear()
                    state.resident_prefix_len = 0
                state.pending_input.clear()
            if request.operation == "query":
                state.last_query = request.rid
                if state.cancelled_query == request.rid:
                    raise SessionError("Query cancelled by its lease owner")
            return status
        finally:
            if request.operation == "query":
                state.pending_input.clear()
            state.active_query = state.active_internal = None
            state.busy = False
