"""Session control channel and HTTP mount for matrix memory.

The wire protocol, leases, epochs and transactions stay MemT's. SGLang only
supplies the transport it already has:

* the scheduler dispatches a tagged ``GetInternalStateReq`` to MemT's worker
  control, on the forward stream, after the previous step's writes are fenced;
* the tokenizer owns the correlated reply channel, so MemT's ``ControlChannel``
  can await it exactly as it does under MemT's own launcher;
* the HTTP app mounts MemT's control routes once, before the server starts.

No MemT source is edited and no SGLang method is replaced: the two entry points
below are the ones a request dispatch table and a tokenizer dispatcher call.
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import nullcontext
from typing import Any, Optional

logger = logging.getLogger(__name__)

_CONTROL_PREFIX = None

# Control actions that reset the native KV while keeping the session alive.
_NATIVE_RESET_ACTIONS = frozenset({"publish", "kv_reset", "memory_read", "reset"})


def control_prefix() -> str:
    global _CONTROL_PREFIX
    if _CONTROL_PREFIX is None:
        from memt_sglang.runtime.control import PREFIX

        _CONTROL_PREFIX = PREFIX
    return _CONTROL_PREFIX


def is_control_rid(rid: Optional[str]) -> bool:
    return bool(rid) and rid.startswith(control_prefix())


def dispatch_control(scheduler: Any, recv_req: Any) -> Any:
    """Answer a memory control message addressed to this DP rank."""
    from sglang.srt.managers.io_struct import GetInternalStateReqOutput

    rid = recv_req.rid or ""
    rank = scheduler.ps.dp_rank or 0
    result: dict = {"rank": rank, "ok": True, "result": None}
    try:
        envelope = json.loads(rid[len(control_prefix()) :])
        if not isinstance(envelope, dict) or type(envelope.get("rank")) is not int:
            raise ValueError("Invalid memory control envelope")
    except ValueError as error:
        result.update(ok=False, error=str(error), error_type="ValueError")
        return GetInternalStateReqOutput(rid=rid, internal_state=result)

    if envelope["rank"] == rank:
        _run_control(scheduler, envelope, result)
        if scheduler.ps.attn_tp_size > 1:
            values: list[dict] = [{} for _ in range(scheduler.ps.attn_tp_size)]
            import torch

            torch.distributed.all_gather_object(
                values, result, group=scheduler.attn_tp_cpu_group
            )
            result = next((value for value in values if not value["ok"]), result)
    return GetInternalStateReqOutput(rid=rid, internal_state=result)


def _run_control(scheduler: Any, envelope: dict, result: dict) -> None:
    from memt_sglang.protocol import SessionError
    from memt_sglang.runtime.control import worker_control

    # A control operation may retire or publish state the previous forward was
    # still writing, so it runs between steps, not concurrently with one.
    stream = getattr(scheduler, "forward_stream", None)
    memory = getattr(scheduler, "memory", None)
    # These actions reset the native KV from inside MemT. The resulting native
    # close must not be mistaken for the end of the memory session.
    resets_kv = envelope["action"] in _NATIVE_RESET_ACTIONS and memory is not None
    if resets_kv:
        memory.begin_native_reset(envelope["session"])
    context = nullcontext()
    if stream is not None:
        import torch

        stream.synchronize()
        context = torch.cuda.stream(stream)
    try:
        with context:
            result["result"] = worker_control(scheduler, envelope)
    except (ValueError, SessionError, OSError) as error:
        result.update(ok=False, error=str(error), error_type=type(error).__name__)
        return
    finally:
        if stream is not None:
            stream.synchronize()
        if resets_kv:
            memory.end_native_reset(envelope["session"])
    if envelope["action"] == "publish" and result["ok"]:
        # Publishing changes the state every retained KV row was computed from.
        scheduler.memory.note_publish(envelope["session"])


def install_tokenizer_control(manager: Any) -> Any:
    """Give the tokenizer manager the correlated control channel MemT expects."""
    from sglang.srt.managers.io_struct import GetInternalStateReqOutput
    from memt_sglang.runtime.control import ControlChannel

    channel = getattr(manager, "memt_control", None)
    if channel is not None:
        return channel
    channel = ControlChannel(manager)
    manager.memt_control = channel
    original = manager._result_dispatcher

    def dispatch(message: Any) -> Any:
        if isinstance(message, GetInternalStateReqOutput) and is_control_rid(
            message.rid
        ):
            return channel.receive(message)
        return original(message)

    manager._result_dispatcher = dispatch
    return channel


def memory_identity(model_config: Any, server_args: Any) -> dict:
    """Static identity MemT's session service reports and validates against."""
    from collections.abc import Mapping

    from sglang.srt.memory.config import hf_value

    hf_config = getattr(model_config, "hf_config", None)
    section = hf_value(hf_config, "memt")
    runtime = hf_value(hf_config, "memt_runtime")
    if not isinstance(runtime, dict):
        raise ValueError("HF config requires a top-level memt_runtime object")

    def section_value(key: str) -> Any:
        if isinstance(section, Mapping):
            return section.get(key)
        return getattr(section, key, None)

    chunk_tokens = section_value("chunk_tokens")
    if chunk_tokens is None:
        raise ValueError("HF config memt section requires chunk_tokens")
    max_prefill = getattr(server_args, "max_prefill_tokens", None) or chunk_tokens
    architectures = getattr(hf_config, "architectures", None) or []
    return {
        "schema_version": 1,
        "model": architectures[0] if architectures else type(model_config).__name__,
        "chunk_tokens": int(chunk_tokens),
        "max_prefill_tokens": int(max_prefill),
        "memt_runtime": dict(runtime),
        "snapshot_identity": os.environ.get("MEMT_HF_SNAPSHOT_IDENTITY"),
        "memory_encoding": os.environ.get("MEMT_MEMORY_ENCODING"),
    }


def install_http_routes(http_server: Any, model_config: Any, server_args: Any):
    """Mount ``/memt/*`` on the running app, before it starts serving.

    Idempotent: MemT's own launcher installs the same protocol before handing
    over to ``launch_server``, and a second middleware layer would admit every
    generate request twice.
    """
    from memt_sglang.runtime.http import install_http

    app = getattr(http_server, "app", None)
    if app is not None and any(
        getattr(route, "path", None) == "/memt/capabilities" for route in app.routes
    ):
        return None
    identity = memory_identity(model_config, server_args)
    dp_size = int(getattr(server_args, "dp_size", 1) or 1)
    return install_http(http_server, identity, dp_size=dp_size)
