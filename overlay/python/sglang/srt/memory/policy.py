"""The single seam between lifecycle code and the memory update procedure.

Lifecycle modules (session mount, request binding, control, KV invalidation)
never import a memory algorithm. They only hand a bound compute object to
``MemoryHost.run_layer``, which asks the active policy to resolve it.

Replacing read/update/fusion therefore means registering a policy here. The
default policy returns MemT's own bound block unchanged, so the first
integration keeps the existing fused ``packed`` / ``packed_query_slots``
kernels and their numerics bit for bit.

A resolved object must satisfy the duck type MemT already consumes:

* ``packed(hidden, states, *, lengths, commit, write_states)``
* optional ``packed_query_slots(hidden, state_pool, slots, *, lengths)``
"""

from __future__ import annotations

import os
from typing import Any, Protocol

POLICY_ENV = "SGLANG_MEMORY_POLICY"
DEFAULT_POLICY = "identity"


class MemoryMethodPolicy(Protocol):
    name: str

    def resolve(self, layer: int, compute: Any) -> Any: ...


class IdentityPolicy:
    """Use the compute object the model adapter bound to this layer."""

    name = DEFAULT_POLICY

    def resolve(self, layer: int, compute: Any) -> Any:
        return compute


_POLICIES: dict[str, MemoryMethodPolicy] = {DEFAULT_POLICY: IdentityPolicy()}



class Policy:
    @staticmethod
    def register_memory_policy(name: str, policy: MemoryMethodPolicy) -> None:
        """Register an alternative read/update/fusion provider."""
        if not isinstance(name, str) or not name:
            raise ValueError("Memory policy name must be a non-empty string")
        if not callable(getattr(policy, "resolve", None)):
            raise ValueError("Memory policy must define resolve(layer, compute)")
        if not isinstance(getattr(policy, "name", None), str):
            raise ValueError("Memory policy must expose a string name")
        _POLICIES[name] = policy

    @staticmethod
    def resolve_policy(name: str | None = None) -> MemoryMethodPolicy:
        """Return the policy selected by ``name`` or by ``SGLANG_MEMORY_POLICY``."""
        key = name or os.environ.get(POLICY_ENV, DEFAULT_POLICY)
        policy = _POLICIES.get(key)
        if policy is None:
            raise ValueError(
                f"Unknown memory policy {key!r}; registered: {sorted(_POLICIES)}"
            )
        return policy

register_memory_policy = Policy.register_memory_policy
resolve_policy = Policy.resolve_policy



