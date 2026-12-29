"""Opt-in debug probes for MemT serving.

All probes are no-ops unless explicitly enabled, so a production deployment
pays a single boolean check per call site. When enabled, probes POST JSON
events to a local collector and never raise into the caller.

Environment variables:
    MEMT_DEBUG_PROBE=1 or MEMT_DEBUG_FORWARD_TRACE=1
        Enable probe emission.
    MEMT_DEBUG_RUN_ID
        Tag attached to every event (default ``"pre-fix"``).
    MEMT_DEBUG_ENDPOINT
        Collector URL (default ``http://127.0.0.1:7777/event``).
    MEMT_DEBUG_SHADOW_BYPASS_RESTORE_PREFIX
        Test-only: shadow restore is bypassed for sessions using this prefix.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from typing import Any, Dict, Mapping, Optional

SESSION_ID = "shadow-kv-output-divergence"

_ENDPOINT = os.environ.get("MEMT_DEBUG_ENDPOINT", "http://127.0.0.1:7777/event")
_ENABLED = (
    os.environ.get("MEMT_DEBUG_PROBE") == "1"
    or os.environ.get("MEMT_DEBUG_FORWARD_TRACE") == "1"
)
_RUN_ID = os.environ.get("MEMT_DEBUG_RUN_ID", "pre-fix")
_BYPASS_PREFIX = os.environ.get("MEMT_DEBUG_SHADOW_BYPASS_RESTORE_PREFIX", "")
_TIMEOUT = 0.2


def enabled() -> bool:
    """True when probes should emit; the only check on the hot path."""
    return _ENABLED


def _hash(value, *, last_row: bool) -> Optional[str]:
    import torch

    if value is None:
        return None
    tensor = value.detach()
    if last_row:
        tensor = tensor.reshape(-1, tensor.shape[-1])[-1]
    return hashlib.sha256(
        tensor.to("cpu", torch.float32).contiguous().numpy().tobytes()
    ).hexdigest()[:16]


def tensor_hash(value, *, last_row: bool = False) -> Optional[str]:
    """Short SHA256 of a tensor (whole tensor or just its last row)."""
    if not _ENABLED:
        return None
    try:
        return _hash(value, last_row=last_row)
    except Exception:
        return None


def last_row_hashes(tensors: Mapping[str, Any]) -> Dict[str, Optional[str]]:
    return {name: tensor_hash(value, last_row=True) for name, value in tensors.items()}


def event(location: str, msg: str, data: Dict[str, Any], *, hypothesis: str = "F", run_id: Optional[str] = None) -> None:
    """Emit one debug event to the collector. Swallows all transport errors."""
    if not _ENABLED:
        return
    try:
        urllib.request.urlopen(
            urllib.request.Request(
                _ENDPOINT,
                data=json.dumps(
                    {
                        "sessionId": SESSION_ID,
                        "runId": run_id or _RUN_ID,
                        "hypothesisId": hypothesis,
                        "location": location,
                        "msg": msg,
                        "data": data,
                    }
                ).encode(),
                headers={"Content-Type": "application/json"},
            ),
            timeout=_TIMEOUT,
        ).read()
    except Exception:
        pass


def emit_stage(
    location: str,
    msg: str,
    *,
    meta: Mapping[str, Any],
    tensors: Mapping[str, Any],
    last_row: bool = True,
    hypothesis: str = "F",
    run_id: Optional[str] = None,
) -> None:
    """Emit per-stage tensor hashes (used for layer/GDN tracing)."""
    if not _ENABLED:
        return
    hashes = {
        name: tensor_hash(value, last_row=last_row) for name, value in tensors.items()
    }
    event(location, msg, {**meta, "hashes": hashes}, hypothesis=hypothesis, run_id=run_id)


def emit_rows(
    location: str,
    msg: str,
    *,
    meta: Mapping[str, Any],
    tensors: Mapping[str, Any],
    positions: Any,
    hypothesis: str = "F",
    run_id: Optional[str] = None,
) -> None:
    """Emit one hash per absolute token position for stage-by-stage A/B traces."""
    if not _ENABLED:
        return
    import torch

    try:
        position_values = positions.detach().reshape(-1).to("cpu").tolist()
        rows = {}
        for name, value in tensors.items():
            if value is None:
                rows[name] = None
                continue
            tensor = value.detach()
            if tensor.shape[0] == 1 and len(position_values) != 1:
                tensor = tensor.squeeze(0)
            tensor = (
                tensor.reshape(len(position_values), -1)
                .to("cpu", torch.float32)
                .contiguous()
                .numpy()
            )
            rows[name] = {
                str(int(position)): hashlib.sha256(tensor[index].tobytes()).hexdigest()[:16]
                for index, position in enumerate(position_values)
            }
        rank = (
            torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        )
        event(
            location,
            msg,
            {
                **meta,
                "rank": rank,
                "input_tokens": len(position_values),
                "position_first": int(position_values[0]),
                "position_last": int(position_values[-1]),
                "rows": rows,
            },
            hypothesis=hypothesis,
            run_id=run_id,
        )
    except Exception:
        pass


def emit_session_state(
    location: str,
    *,
    session: str,
    rid: Any,
    operation: str,
    kv_committed_len: int,
    slot: Any,
    req_to_token_pool: Any,
    token_to_kv_pool_allocator: Any,
    run_id: str = "pre-fix-native-state",
) -> None:
    """Emit Mamba state and layer-3 KV content hashes for a session slot."""
    if not _ENABLED:
        return
    import torch

    data: Dict[str, Any] = {
        "session": session,
        "rid": rid,
        "operation": operation,
        "kv_committed_len": kv_committed_len,
        "slot_id": id(slot),
    }
    try:
        index = int(slot.mamba_pool_idx)
        cache = req_to_token_pool.mamba_pool.mamba_cache
        data.update(
            mamba_temporal_sha256=_hash(cache.temporal[:, index], last_row=False),
            mamba_conv_sha256=_hash(cache.conv[0][:, index], last_row=False),
        )
    except Exception as error:
        data["mamba_error"] = str(error)
    try:
        indices = req_to_token_pool.req_to_token[
            slot.req_pool_idx, : min(8192, kv_committed_len)
        ].to(dtype=torch.int64)
        data["kv_sha256"] = _hash(
            token_to_kv_pool_allocator.get_kvcache().get_key_buffer(3)[indices],
            last_row=False,
        )
    except Exception as error:
        data["kv_error"] = str(error)
    event(location, "[DEBUG] native state content", data, hypothesis="C", run_id=run_id)


def emit_memory_state(
    *,
    plan: Any,
    pool: Any,
    worker_sessions: Any,
    location: str = "executor.py:begin",
    run_id: str = "pre-fix-state",
) -> None:
    """Emit per-sample memory-pool state hashes prepared for a forward step."""
    if not _ENABLED:
        return
    import torch

    try:
        layer = min(pool.storage) if plan.samples else None
        for sample in plan.samples:
            record = worker_sessions.requests[sample.request.rid]
            if getattr(record.lease, "empty", None) is not None:
                event(location, "[DEBUG] logical empty read",
                      {"rid": sample.request.rid, "session": sample.request.session,
                       "slot": None, "decode": sample.decode}, run_id=run_id)
                continue
            slot = int(record.slot)
            state = (
                pool.storage[layer][slot]
                .detach()
                .to("cpu", torch.float32)
                .contiguous()
                .numpy()
                .tobytes()
            )
            event(
                location,
                "[DEBUG] forward memory state",
                {
                    "session": sample.request.session,
                    "rid": sample.request.rid,
                    "operation": sample.request.operation,
                    "slot": slot,
                    "layer": layer,
                    "prefix_length": sample.prefix_length,
                    "decode": sample.decode,
                    "state_sha256": hashlib.sha256(state).hexdigest()[:16],
                },
                hypothesis="C",
                run_id=run_id,
            )
    except Exception:
        pass


def emit_commit_tensors(
    *,
    layer: int,
    rids: Any,
    hidden: Any,
    lengths: Any,
    read_states: Any,
    write_states: Any,
    final: Any,
    location: str = "executor.py:_run_prepared",
    run_id: Optional[str] = None,
) -> None:
    """Emit the states a commit segment read, wrote in and wrote out."""
    if not _ENABLED:
        return
    try:
        event(
            location,
            "[DEBUG] commit tensors",
            {
                "layer": layer,
                "rids": list(rids),
                "lengths": [int(value) for value in lengths],
                "rows": int(hidden.shape[0]),
                "hidden_sha256": _hash(hidden, last_row=False),
                "hidden_tail_sha256": _hash(hidden, last_row=True),
                "read_sha256": _hash(read_states, last_row=False),
                "write_in_sha256": _hash(write_states, last_row=False),
                "final_sha256": _hash(final, last_row=False),
            },
            hypothesis="G",
            run_id=run_id,
        )
    except Exception:
        pass


def emit_forward_metadata(
    *,
    forward_batch: Any,
    can_run_graph: bool,
    attn_backend: Any,
    prefill_graph_runner: Any,
    eager_runner: Any,
    location: str = "model_runner.py:_forward_raw",
    run_id: Optional[str] = None,
) -> None:
    """Emit batch shapes/modes and input hash for the forward under execution."""
    if not _ENABLED:
        return
    try:
        input_cpu = forward_batch.input_ids.detach().to("cpu").contiguous().numpy()
        data = {
            "rids": forward_batch.rids,
            "forward_mode": str(forward_batch.forward_mode),
            "batch_size": forward_batch.batch_size,
            "input_tokens": int(forward_batch.input_ids.numel()),
            "input_sha256": hashlib.sha256(input_cpu.tobytes()).hexdigest()[:16],
            "seq_lens": (
                forward_batch.seq_lens_cpu.tolist()
                if forward_batch.seq_lens_cpu is not None
                else None
            ),
            "extend_prefix_lens": forward_batch.extend_prefix_lens_cpu,
            "extend_seq_lens": forward_batch.extend_seq_lens_cpu,
            "attention_backend": type(attn_backend).__name__,
            "can_run_graph": can_run_graph,
            "prefill_graph_runner": type(prefill_graph_runner).__name__,
            "eager_runner": type(eager_runner).__name__,
        }
        event(location, "[DEBUG] forward batch metadata", data, hypothesis="F", run_id=run_id)
    except Exception:
        pass


def should_bypass_shadow_restore(session_id: str, prefix_token_ids: Optional[Any]) -> bool:
    """Test-only switch: drop a shadow slot instead of restoring it."""
    if not _BYPASS_PREFIX or prefix_token_ids is None:
        return False
    return session_id.startswith(_BYPASS_PREFIX)
