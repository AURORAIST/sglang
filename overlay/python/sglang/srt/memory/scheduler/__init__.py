"""Scheduling algorithms, one file per policy.

``build_eviction_policy`` is the only constructor the tier manager needs: every
returned object satisfies the ``RecencyOrder`` contract (create / access / close
/ order_candidates), so adding an algorithm never edits the eviction loop.

``VdqScheduler`` is the request-level policy: admission, ordering and the
decode-versus-prefill choice, built by ``memory.system``. ``FairGuard`` is the
tenant-fairness gate on the same path when VDQ itself is off.
"""

from __future__ import annotations

from sglang.srt.memory.scheduler.economic import EconomicPolicy
from sglang.srt.memory.scheduler.fair_guard import FairGuard
from sglang.srt.memory.scheduler.lru import LRUPolicy
from sglang.srt.memory.scheduler.vdq import VdqScheduler

__all__ = [
    "EconomicPolicy",
    "FairGuard",
    "LRUPolicy",
    "VdqScheduler",
    "build_eviction_policy",
]


def build_eviction_policy(name: str, residency=None, tenant_weights=None):
    """The victim-ranking algorithm selected by ``MEMT_POLICY``."""
    from sglang.srt.memory.runtime.config import adaptive_eviction_enabled

    adaptive = adaptive_eviction_enabled()
    if adaptive and name != "vdq":
        raise ValueError("MEMT_ADAPTIVE_EVICTION requires MEMT_POLICY=vdq")
    if name == "lru":
        return LRUPolicy()
    if name == "economic":
        return EconomicPolicy()
    if name == "vdq":
        from sglang.srt.memory.memkv.victims import (
            AdaptiveVdqVictimPolicy,
            VdqVictimPolicy,
        )

        from sglang.srt.memory.adapters import tenant_of
        policy = AdaptiveVdqVictimPolicy if adaptive else VdqVictimPolicy
        return policy(residency, tenant_of=tenant_of)
    if name in {"drf", "space-fair"}:
        from sglang.srt.memory.memkv.victims import (
            DRFVictimPolicy,
            SpaceFairVictimPolicy,
        )

        policy = DRFVictimPolicy if name == "drf" else SpaceFairVictimPolicy
        return policy(residency, weights=tenant_weights)
    raise ValueError(f"Unknown MEMT_POLICY {name!r}")
