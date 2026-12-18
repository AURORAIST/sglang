"""SGLang's handle on the MemT forward-scoped runtime.

MemT's model adapters look the runtime up as ``model.memt_runtime`` and call
``begin`` / ``run_layer`` / ``finish`` plus a few read-only attributes
(``pool``, ``plan``). MemT's worker control additionally reads
``worker_sessions`` and ``kv_sessions``. The host keeps that contract intact
while making one thing explicit: every per-layer execute is resolved through a
:class:`~sglang.srt.memory.policy.MemoryMethodPolicy`.

Delegation is deliberately one-way. Nothing here creates sessions, allocates
slots, publishes, aborts or releases; those stay control operations performed
against MemT's own records.
"""

from __future__ import annotations

from typing import Any, Optional

from sglang.srt.memory.policy import MemoryMethodPolicy, resolve_policy


class MemoryHost:
    """Lifecycle-safe view of one worker's MemT runtime."""

    def __init__(self, runtime: Any, policy: Optional[MemoryMethodPolicy] = None):
        self._runtime = runtime
        self.policy = resolve_policy() if policy is None else policy

    @property
    def runtime(self) -> Any:
        """The underlying MemT runtime; control code owns its other operations."""
        return self._runtime

    @property
    def policy_name(self) -> str:
        return self.policy.name

    def begin(self, forward_batch: Any) -> Any:
        """Build this step's plan from already-prepared requests."""
        return self._runtime.begin(forward_batch)

    def run_layer(self, layer: int, hidden: Any, output: Any, compute: Any) -> Any:
        """Run one memory layer with the policy-resolved compute object."""
        return self._runtime.run_layer(
            layer, hidden, output, self.policy.resolve(layer, compute)
        )

    def finish(self, success: bool) -> None:
        """Close the step; a successful commit receives APPLIED here."""
        self._runtime.finish(success=success)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._runtime, name)
