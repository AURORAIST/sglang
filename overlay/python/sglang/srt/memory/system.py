"""The decision stack in one file: from environment to scheduler hooks.

One deployment's whole flow, in order:

* the workload enters as HTTP sessions (``memledger_lab/bench`` plans a dataset
  trace into that traffic; version and plan hashes are its ``run.json``);
* ``memory.params`` reads and validates every knob once, at startup;
* ``memory.scheduler`` decides which request goes next, who may start, and
  whether this step decodes or prefills;
* ``memory.memkv`` prices those decisions: action cost, tenant ledger,
  transfer price, victim ranking;
* ``memory.mem`` owns tiered state residency (GPU/DRAM, migration), and
  ``memory.kv`` owns the native session's KV rows;
* ``memory.adapters`` is the only module that reads SGLang request shapes.

``build_system`` and ``build_fair_guard`` are the entry points the SGLang
scheduler calls.  The first returns ``None`` when the policy is off and the
second when the guard is off, which is what keeps the native scheduling path
byte-for-byte unchanged.
"""

from __future__ import annotations

from sglang.srt.memory.adapters import batch_action, is_commit, session_of, tenant_of
from sglang.srt.memory.params import Params, policy_from_env
from sglang.srt.memory.scheduler import (
    FairGuard,
    VdqScheduler,
    build_eviction_policy,
)

__all__ = [
    "Params",
    "build_eviction_policy",
    "build_fair_guard",
    "build_system",
    "new_tier_manager",
    "policy_from_env",
]



class System:
    @staticmethod
    def _policy_factory(residency):
        """The victim-ranking algorithm this deployment selected."""
        params = Params.from_env()
        return build_eviction_policy(
            params.policy, residency, tenant_weights=params.tenant_weights
        )

    @staticmethod
    def new_tier_manager(sessions, host_bytes):
        """Build the tier manager with an injected ranking policy.

        Constructing it here is what keeps ``memory.mem`` independent of
        ``memory.scheduler``: the tier manager receives a policy, it never imports
        one.
        """
        from sglang.srt.memory.mem.residency import ResidencyManager

        return ResidencyManager(sessions, host_bytes, _policy_factory)

    @staticmethod
    def _tiers(scheduler):
        """Counts of published state per tier, owned by the tier manager."""
        runtime = getattr(getattr(scheduler, "memory", None), "runtime", None)
        residency = getattr(getattr(runtime, "worker_sessions", None), "residency", None)
        if residency is None:
            return None
        return {
            **residency.snapshot(),
            "resources": residency.tenant_resources(tenant_of),
        }

    @staticmethod
    def _state_of(scheduler, session):
        """Where this session's state lives, or ``None`` without a tier manager."""
        runtime = getattr(getattr(scheduler, "memory", None), "runtime", None)
        residency = getattr(getattr(runtime, "worker_sessions", None), "residency", None)
        if residency is None:
            return None
        try:
            return residency.state(session)
        except Exception:  # the price of an action must never gate admission
            return None

    @staticmethod
    def build_system(scheduler):
        """Create the decision stack for this scheduler, or ``None`` when off."""
        params = Params.from_env()
        if not params.enabled:
            return None
        if getattr(scheduler, "memory", None) is None:
            return None

        def classify(batch):
            reqs = list(getattr(batch, "reqs", ()) or ())
            if not batch.forward_mode.is_extend():
                return batch_action(batch, False)
            flags = [is_commit(scheduler, req) for req in reqs]
            action = batch_action(batch, any(flags))
            if any(flags) and not all(flags):
                from sglang.srt.memory.ledger.cost import Action
                return Action("mixed", action.tokens, action.count)
            return action

        return VdqScheduler(
            params,
            session_of,
            tenant_of,
            classify,
            tiers=lambda: _tiers(scheduler),
            commit_of=lambda req: is_commit(scheduler, req),
            state_of=lambda session: _state_of(scheduler, session),
        )

    @staticmethod
    def build_fair_guard(scheduler):
        """Create the tenant fairness guard, or ``None`` when ``MEMT_FAIR_GUARD`` is off.

        It is built independently of VDQ: the guard only bounds admission and
        dispatch order, so it is useful on a deployment that runs the native
        scheduler without the decision layer.
        """
        params = Params.from_env()
        if not params.fair_guard:
            return None
        if getattr(scheduler, "memory", None) is None:
            return None
        return FairGuard(params, session_of, tenant_of)

    @staticmethod
    def resource_sample(scheduler):
        runtime = getattr(scheduler.memory, "runtime", None)
        m = getattr(getattr(runtime, "worker_sessions", None), "residency", None)
        if m is None:
            return {}, 1, {}
        from collections import Counter
        counts = Counter(tenant_of(s) for s in m.gpu.sessions)
        writes = {}
        if m.eviction is not None:
            writes, m.eviction.writeback_seconds = m.eviction.writeback_seconds, {}
        return dict(counts), m.gpu.max_published, writes

    @staticmethod
    def price_queue(scheduler):
        from sglang.srt.memory.ledger.cost import RESTORE, WRITEBACK
        runtime = getattr(scheduler.memory, "runtime", None)
        m = getattr(getattr(runtime, "worker_sessions", None), "residency", None)
        if m is None:
            return {}
        policy = scheduler.vdq
        quotes = {}
        for req in scheduler.waiting_queue:
            session = policy._session(req)
            if session is None or session not in m.sessions.instances:
                continue
            state = m.state(session)
            if state == "gpu_resident":
                continue
            blocked = state not in ("dram_resident", "unallocated")
            seconds = policy.transfers.predict(RESTORE) if state == "dram_resident" else 0.
            victim, write = None, False
            if not blocked and not m.gpu.has_published_capacity():
                if m.eviction is None:
                    blocked = True
                else:
                    victim, write, blocked = m.eviction.preview(
                        scheduler, session, m.sessions.instances[session])
                    if write:
                        seconds += policy.transfers.predict(WRITEBACK)
            quotes[req.rid] = dict(seconds=seconds, victim=victim, blocked=blocked, write=write)
        return quotes

_policy_factory = System._policy_factory
_state_of = System._state_of
_tiers = System._tiers
build_fair_guard = System.build_fair_guard
build_system = System.build_system
new_tier_manager = System.new_tier_manager
price_queue = System.price_queue
resource_sample = System.resource_sample














