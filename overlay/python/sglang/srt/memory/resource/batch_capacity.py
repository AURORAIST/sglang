"""Read-only R4 checks for dense paged KV. No dispatch, allocation or ranking."""
from dataclasses import dataclass, field
from .ownership import native_need, row_budget, published_headroom
from .adapters import _read_count


@dataclass(frozen=True)
class Sample:
    epoch: int
    free: dict
    # Per-claim amounts already subtracted from each specific free counter.
    reflected: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Claim:
    key: tuple  # session instance, operation, increment; stable across reserve -> alloc
    amounts: dict


@dataclass(frozen=True)
class Phase:
    name: str
    epoch: int
    samples: dict  # rank -> Sample
    live: dict     # rank -> complete simultaneous claims, including carry-over
    # Confirmed completion/cancellation, not a forecast. Does not add credit.
    completed: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Result:
    blocked: tuple
    unknown: tuple
    checks: tuple

    @property
    def status(self):
        return "blocked" if self.blocked else "unknown" if self.unknown else "fits"



class BatchCapacity:
    @staticmethod
    def _count(x):
        return type(x) is int and x >= 0

    @staticmethod
    def _sum(a, b):
        return a + b if _count(a) and _count(b) else None

    @staticmethod
    def page_growth(tokens, tail, page):
        if not (_count(tokens) and _count(tail) and _count(page) and page and tail < page):
            return None
        return -(-max(0, tokens-tail) // page) * page

    @staticmethod
    def extend(key, holder, req, *, tokens, tail, page, gap, prefill=True):
        """One incremental extend. Tail must be known reusable, not inferred from a prefix."""
        row, main, aux = native_need(holder, req)
        shared = 0 if main == 0 else gap if main == 1 else None
        growth = page_growth(tokens, tail, page)
        demand = dict(row=row, mamba=_sum(main, aux), kv=_sum(growth, shared))
        if prefill:
            if gap and main:
                demand["adder_mamba"] = main
            # Native prefill budget: rounded input + extra page + gap.
            demand["adder"] = _sum(_sum(page_growth(tokens, 0, page), page), shared)
        return Claim(key, demand)

    @staticmethod
    def begin_claim(manager, session, instance, transaction):
        """Read before WorkerSessions.begin at a serialized worker boundary.

        Propagate native session/version access errors to the lifecycle caller.
        A cold session needs a separate restore. No speculative capacity credit.
        """
        if instance is None or not isinstance(transaction, str) or not transaction:
            raise ValueError("instance and transaction required")
        workers = manager.sessions
        workers.require(session, instance)
        manager.require_gpu_access(session)
        key = (session, instance, "begin", transaction)
        if session in workers.transactions:
            workers.transaction(session, transaction)  # validate identity and handle
            return Claim(key, {})
        missing = int(manager.gpu.published(session) is None)
        return Claim(key, dict(device=1 + missing, published=missing, candidate=1))

    @staticmethod
    def memory(key, action):
        """A primitive target only. Use begin_claim for a session transaction."""
        # Only incremental targets. Neither source nor a future victim gives credit.
        return Claim(key, {"restore":dict(device=1,published=1),
                           "evict":dict(host=1), "reuse_replica":{},
                           "commit":dict(device=1,candidate=1)}[action])

    @staticmethod
    def sample(manager, epoch, *, holder=None, kv=None, adder=None, reflected=None):
        """Call at a serialized worker boundary; no receipt arithmetic."""
        gpu, host = manager.gpu, manager.host
        state = gpu.snapshot()
        headroom = published_headroom(gpu, state)
        free = dict(device=state["free_slots"],
                    published=None if headroom is None else max(0, headroom),
                    candidate=gpu.max_commits-state["candidate_allocated"],
                    host=host.max_slots-host.used_slots() if host is not None else None)
        if getattr(manager, "active", None):
            # A physical return may precede TP agreement or an acknowledgement.
            # Wait for the next settled snapshot, never expose speculative credit.
            for op in manager.active.values():
                if op.phase in ("committed", "released", "failed_pending_cleanup"):
                    free["device"] = free["published"] = free["host"] = None
                    break
        if holder is not None:
            free["row"] = row_budget(holder)
            allocator = getattr(holder, "mamba_allocator", None)
            free["mamba"] = _read_count(allocator, "available_size")
            if callable(getattr(allocator,"schedulable_available_size",None)):
                budget = _read_count(allocator,"schedulable_available_size")
                free["mamba"] = (min(free["mamba"],budget)
                                 if budget is not None and free["mamba"] is not None else None)
        if kv is not None:
            free["kv"] = _read_count(kv,"available_size")
        if adder is not None:
            value = getattr(adder,"cur_rem_tokens",None)
            free["adder"] = (max(0, int(value)) if type(value) in (float, int)
                             and float("-inf") < value < float("inf") else None)
            free["adder_mamba"] = getattr(adder, "rem_mamba_slots", None)
            if getattr(adder, "is_hybrid_swa", False) or getattr(adder, "is_all_swa", False):
                free["kv"] = free["adder"] = None
        return Sample(epoch,free,{} if reflected is None else reflected)

    @staticmethod
    def check(ranks, phases):
        """Check every simultaneous set independently. Do not pool slack across ranks."""
        ranks, phases = tuple(ranks), tuple(phases)
        if not ranks or len(set(ranks)) != len(ranks) or not phases:
            raise ValueError("explicit ranks and phases required")
        blocked, unknown, checks = [], [], []
        previous = {}
        last = -1
        for phase in phases:
            if not _count(phase.epoch) or phase.epoch < last:
                raise ValueError("invalid observation order")
            last = phase.epoch
            if (set(phase.samples) | set(phase.live) | set(phase.completed)) - set(ranks):
                raise ValueError("unexpected rank")
            for rank in ranks:
                prefix = (phase.name,rank)
                s = phase.samples.get(rank)
                if s is None or s.epoch != phase.epoch or rank not in phase.live:
                    unknown.append(prefix+("snapshot",))
                    continue
                seen, totals = {}, {}
                for c in phase.live[rank]:
                    if not isinstance(c.key,tuple) or not c.key:
                        raise ValueError("missing claim identity")
                    if c.key in seen:
                        if seen[c.key] != c.amounts:
                            unknown.append(prefix+("identity",))
                        continue
                    seen[c.key] = c.amounts
                    for pool, amount in c.amounts.items():
                        paid = s.reflected.get(c.key,{}).get(pool,0)
                        if not _count(amount) or not _count(paid) or paid > amount:
                            unknown.append(prefix+(pool,))
                            continue
                        totals[pool] = totals.get(pool,0) + amount-paid
                if rank in previous:
                    old_epoch, old = previous[rank]
                    done = set(phase.completed.get(rank, ()))
                    removed = set(old) - set(seen)
                    if removed != done or (removed and old_epoch == s.epoch):
                        unknown.append(prefix+("completion",))
                    if any(seen[k] != old[k] for k in seen.keys() & old.keys()):
                        unknown.append(prefix+("identity",))
                previous[rank] = s.epoch, seen
                for pool, demand in totals.items():
                    free = s.free.get(pool)
                    checks.append(prefix+(pool,demand,free))
                    if demand and not _count(free):
                        unknown.append(prefix+(pool,))
                    elif demand and demand > free:
                        blocked.append(prefix+(pool,))
        return Result(tuple(blocked),tuple(unknown),tuple(checks))

_count = BatchCapacity._count
_sum = BatchCapacity._sum
begin_claim = BatchCapacity.begin_claim
check = BatchCapacity.check
extend = BatchCapacity.extend
memory = BatchCapacity.memory
page_growth = BatchCapacity.page_growth
sample = BatchCapacity.sample















