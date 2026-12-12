"""Demand-driven eviction of an owner's least recently used idle session."""

from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from itertools import chain

from sglang.srt.memory.protocol import CapacityError


@dataclass
class EvictionAttempt:
    victim: str | None = None
    instance: str | None = None
    version: int | None = None
    migration_id: str | None = None
    finished: bool = False
    error: tuple[type[Exception], str] | None = None


class EvictionPolicy:
    """Choose a common victim and reuse PR3's normal eviction transaction."""

    def __init__(self, residency):
        self.residency = residency
        self.recent = OrderedDict()
        self.attempts = {}
        self.decisions = {
            "selected": 0,
            "evicted": 0,
            "failed": 0,
            "no_common_victim": 0,
            "replay_disagreement": 0,
        }

    def touch(self, session):
        self.recent[session] = None
        self.recent.move_to_end(session)

    def forget(self, session):
        self.recent.pop(session, None)
        self.attempts.pop(session, None)

    def pending(self, session, request_id):
        attempt = self.attempts.get(session, {}).get(request_id)
        return attempt is not None and not attempt.finished

    def audit(self):
        return dict(self.decisions)

    @staticmethod
    def _receipt(journal, request_id):
        from sglang.srt.memory.runtime.residency import MigrationPending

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

    def _candidates(self, scheduler, requester, instance):
        manager = self.residency
        manager.sessions.require(requester, instance)
        memory = getattr(scheduler, "memory", None)
        controller = getattr(scheduler, "session_controller", None)
        # Unvisited residents (for example a clone) precede sessions in the LRU.
        ordered = [s for s in manager.gpu.sessions if s not in self.recent]
        ordered.extend(self.recent)
        leased = {
            record.request.session
            for record in chain(
                manager.sessions.requests.values(), manager.sessions.retiring.values()
            )
        }
        candidates = []
        for session in ordered:
            if session == requester or not manager.can_evict(session, memory, leased):
                continue
            native = controller.get(session) if controller is not None else None
            if getattr(native, "_inflight", False) or getattr(
                native, "close_on_finish", False
            ):
                continue
            version = memory.published.get(session, 0) if memory is not None else 0
            candidates.append((session, manager.sessions.instances[session], version))
        return manager.gpu.has_published_capacity(), candidates

    def make_room(self, scheduler, requester, request_id, instance):
        # Imported here because the policy uses the residency failure contract.
        from sglang.srt.memory.runtime.residency import MigrationPending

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
                return {"evicted": None}
            common = set.intersection(*(set(candidates) for _, candidates in votes))
            victim = next(
                (candidate for candidate in votes[0][1] if candidate in common), None
            )
            if victim is None:
                self.decisions["no_common_victim"] += 1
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
                raise
            attempt.finished = True
            self.decisions["evicted"] += 1
        if attempt.error is not None:
            error_type, message = attempt.error
            raise error_type(message)
        return {"evicted": attempt.victim}
