"""Opt-in debugging instrumentation for MemT serving.

Everything here is inert unless explicitly enabled through environment
variables. Production code only imports ``probe`` and pays a single boolean
check per call site.
"""

from sglang.srt.debug.probe import (
    emit_commit_tensors,
    emit_forward_metadata,
    emit_memory_state,
    emit_session_state,
    emit_stage,
    enabled,
    event,
    last_row_hashes,
    should_bypass_shadow_restore,
    tensor_hash,
)

__all__ = [
    "emit_commit_tensors",
    "emit_forward_metadata",
    "emit_memory_state",
    "emit_session_state",
    "emit_stage",
    "enabled",
    "event",
    "last_row_hashes",
    "should_bypass_shadow_restore",
    "tensor_hash",
]
