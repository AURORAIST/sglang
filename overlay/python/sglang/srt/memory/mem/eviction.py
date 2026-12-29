"""Demand-driven eviction of an owner's idle session, in the injected order."""

import os
from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256

from sglang.srt.memory.lifecycle import Candidate, plan_pressure
from sglang.srt.memory.protocol import CapacityError
from sglang.srt.memory.resource import MoveMode, PoolKind



class Eviction:
    @staticmethod
    def eviction_order() -> str:
        """``l2`` 让 L2 的换出顺序生效；``legacy`` 退回策略原顺序，便于回滚对比。"""
        mode = os.getenv("MEMT_EVICTION_ORDER", "l2")
        if mode not in {"l2", "legacy"}:
            raise ValueError("MEMT_EVICTION_ORDER must be l2|legacy")
        return mode

    @staticmethod
    def order_victims(eligible, *, slot_bytes, estimator=None):
        """把策略排好的候选交给 L2，得到唯一的换出顺序。

        策略仍然决定“同类里谁先走”（Candidates.rank），L2 只决定“先降级、再重放、
        最后销毁”这一层物理顺序；两者都不被另一套逻辑覆盖。
        """
        if eviction_order() == "legacy" or slot_bytes <= 0:
            return list(eligible)

        cost_ns = 0
        if estimator is not None:
            cost_ns = estimator.estimate_ns(PoolKind.MEM, MoveMode.SWAP, slot_bytes) or 0

        candidates = [
            Candidate(
                session=session,
                tenant="",
                pool=PoolKind.MEM,
                bytes=slot_bytes,
                mode=MoveMode.SWAP,
                cost_ns=cost_ns,
                rank=index,
            )
            for index, (session, _, _) in enumerate(eligible)
        ]
        plan = plan_pressure(
            pressure=PoolKind.MEM,
            need_bytes=slot_bytes * len(candidates),
            candidates=candidates,
        )
        by_session = {item[0]: item for item in eligible}
        ordered = [by_session[action.session] for action in plan.actions]
        # 计划里没覆盖到的候选（理论上不会发生）保持原相对顺序，绝不丢人。
        seen = {item[0] for item in ordered}
        ordered.extend(item for item in eligible if item[0] not in seen)
        return ordered

eviction_order = Eviction.eviction_order
order_victims = Eviction.order_victims





@dataclass
class EvictionAttempt:
    victim: str | None = None
    instance: str | None = None
    version: int | None = None
    migration_id: str | None = None
    finished: bool = False
    error: tuple[type[Exception], str] | None = None


class EvictionCoordinator:
    """Choose a common victim and reuse PR3's normal eviction transaction."""

    def __init__(self, residency, policy):
        self.residency = residency
        self.policy = policy
        self.attempts = {}
        self.writeback_seconds = {}
        self.decisions = {
            "selected": 0,
            "evicted": 0,
            "failed": 0,
            "no_common_victim": 0,
            "replay_disagreement": 0,
        }

    def forget(self, session):
        self.policy.on_close(session)
        self.attempts.pop(session, None)

    def pending(self, session, request_id):
        attempt = self.attempts.get(session, {}).get(request_id)
        return attempt is not None and not attempt.finished

    def audit(self):
        return dict(self.decisions)

    @staticmethod
    def _receipt(journal, request_id):
        from sglang.srt.memory.mem.residency import MigrationPending

        attempt = journal.get(request_id)
        if attempt is None:
            if any(not previous.finished for previous in journal.values()):
                raise MigrationPending("An automatic MemT eviction is still pending")
            return None
        error = (attempt.error[0].__name__, attempt.error[1]) if attempt.error else None
        return (
            attempt.victim,
            attempt.instance,
            attempt.version,
            attempt.migration_id,
            attempt.finished,
            error,
        )

    @staticmethod
    def _remember(journal, request_id, attempt):
        journal[request_id] = attempt
        if len(journal) > 128:
            oldest_finished = next(
                key for key, previous in journal.items() if previous.finished
            )
            del journal[oldest_finished]

    def _slot_bytes(self):
        pool = getattr(self.residency, "gpu", None)
        slots = int(getattr(pool, "max_published", 0) or 0) + int(
            getattr(pool, "max_commits", 0) or 0
        )
        nbytes = int(getattr(pool, "nbytes", 0) or 0)
        return nbytes // slots if slots else 0

    @staticmethod
    def _move_estimator(scheduler):
        from sglang.srt.memory.ledger.stats import accounting

        stats = accounting(scheduler)
        return getattr(stats, "moves", None)

    def _candidates(self, scheduler, requester, instance):
        manager = self.residency
        has_capacity, eligible = manager.eviction_candidates(
            scheduler, requester, instance
        )
        return has_capacity, [
            (session, *eligible[session])
            for session in self.policy.order_candidates(tuple(eligible))
        ]

    def preview(self, scheduler, requester, instance):
        """Local price hint only. Execution still intersects all TP votes."""
        free, choices = self._candidates(scheduler, requester, instance)
        if free:
            return None, False, False
        if not choices:
            return None, False, True
        ordered = order_victims(
            choices, slot_bytes=self._slot_bytes(), estimator=self._move_estimator(scheduler)
        )
        vdq = getattr(scheduler, "vdq", None)
        planner = getattr(vdq, "planner", None)
        if (planner is not None and vdq.params.policy == "vdq"
                and vdq.params.objective != "joint218" and hasattr(self.policy, "_weight")):
            # No apply here: a quote must not spend a retry or change a lease.
            # The actual TP intersection may still differ from the local set.
            victim, _, version = planner.placement(
                scheduler, self.residency, self.policy, requester, instance, ordered
            )[0]
        else:
            victim, _, version = ordered[0]
        replica = self.residency.replicas.get(victim)
        return victim, replica is None or replica[1] != version, False

    def make_room(self, scheduler, requester, request_id, instance):
        # Imported here because the policy uses the residency failure contract.
        from sglang.srt.memory.metrics import observe_eviction
        from sglang.srt.memory.mem.residency import MigrationPending

        manager = self.residency
        journal = self.attempts.setdefault(requester, OrderedDict())

        def receipt():
            manager.sessions.require(requester, instance)
            return self._receipt(journal, request_id)

        receipts = manager._vote(scheduler, receipt)
        if any(item != receipts[0] for item in receipts):
            self.decisions["replay_disagreement"] += 1
            raise MigrationPending(
                "TP ranks disagree on the automatic MemT eviction receipt"
            )
        attempt = journal.get(request_id)
        if attempt is None:
            votes = manager._vote(
                scheduler, lambda: self._candidates(scheduler, requester, instance)
            )
            if all(available for available, _ in votes):
                self._remember(journal, request_id, EvictionAttempt(finished=True))
                observe_eviction("not_needed")
                return {"evicted": None}
            common = set.intersection(*(set(candidates) for _, candidates in votes))
            slot_bytes = self._slot_bytes()
            ordered = order_victims(
                votes[0][1],
                slot_bytes=slot_bytes,
                estimator=self._move_estimator(scheduler),
            )
            choices = [v for v in ordered if v in common]
            victim = choices[0] if choices else None
            vdq = getattr(scheduler, "vdq", None)
            planner = getattr(vdq, "planner", None)
            if (victim is not None and planner is not None
                    and vdq.params.policy == "vdq" and hasattr(self.policy, "_weight")):
                # The leader alone prices a common, incarnation- and version-checked
                # set. All ranks consume exactly one proposal before touching state.
                decision = manager._vote(
                    scheduler, lambda: planner.placement(
                        scheduler, manager, self.policy, requester, instance, choices
                    ) if getattr(getattr(scheduler, "ps", None), "attn_tp_rank", 0)==0 else None
                )[0]
                if decision is None or decision[0] not in common:
                    raise MigrationPending("TP placement proposal lost eligibility")
                victim, postpone = planner.apply_placement(requester, instance, decision)
                if postpone:
                    raise CapacityError("MemT placement deferred for a running Decode step")
            if victim is None:
                self.decisions["no_common_victim"] += 1
                observe_eviction("no_common_victim")
                raise CapacityError("No idle MemT GPU session can be evicted")
            session, victim_instance, version = victim
            digest = sha256(f"{requester}:{instance}:{request_id}".encode()).hexdigest()
            attempt = EvictionAttempt(
                session, victim_instance, version, f"auto-{digest}"
            )
            self._remember(journal, request_id, attempt)
            self.decisions["selected"] += 1

        if not attempt.finished:
            try:
                manager.migrate(
                    scheduler,
                    attempt.victim,
                    "evict",
                    attempt.migration_id,
                    attempt.version,
                    instance=attempt.instance,
                )
            except MigrationPending:
                raise
            except Exception as error:
                attempt.finished = True
                attempt.error = (type(error), str(error))
                self.decisions["failed"] += 1
                observe_eviction("error")
                raise
            attempt.finished = True
            self.decisions["evicted"] += 1
            price = getattr(manager, "completed_writebacks", {}).pop(attempt.migration_id, 0.)
            if price and getattr(scheduler, "vdq", None) is not None:
                tenant = scheduler.vdq._tenant_of(requester)
                self.writeback_seconds[tenant] = self.writeback_seconds.get(tenant, 0.) + price
            record = getattr(self.policy, "displaced", None)
            if record is not None:
                record(attempt.victim, attempt.version, requester)
            adaptive = getattr(self.policy, "evicted", None)
            if adaptive is not None:
                adaptive(attempt.victim, attempt.version, copied=bool(price))
            observe_eviction("evicted")
        if attempt.error is not None:
            error_type, message = attempt.error
            raise error_type(message)
        return {"evicted": attempt.victim}
