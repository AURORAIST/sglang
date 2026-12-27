"""Read-only L1 peak check. KV is in tokens, all other pools in slots.

Free counts already exclude allocated and reserved capacity. Never count the
source of a restore as scratch space. Unknown is not the same as unlimited.
"""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Free:
    mem: int | None
    mamba: int | None
    kv: int | None
    candidate: int | None
    host: int | None
    reclaimable: int = 0


@dataclass(frozen=True)
class Need:
    published: bool = False
    mamba: bool = False
    kv_tokens: int = 0
    page: int = 1
    candidate: bool = False
    shared_gap: int = 0  # token equivalents only for a NEW shared Mamba slot


@dataclass(frozen=True)
class Decision:
    blocked: tuple
    unknown: tuple
    tokens: int
    reclaim: bool

    @property
    def status(self):
        return "blocked" if self.blocked else "unknown" if self.unknown else "fits"


def assess(free, need, *, victim=None, write=False, unavailable=False):
    """One extend, after earlier reservations. Only a legal victim gives MEM credit."""
    for value in (free.mem,free.mamba,free.kv,free.candidate,free.host):
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError("invalid available capacity")
    if any(type(x) is not int or x < 0 for x in
           (need.kv_tokens,need.page,need.shared_gap,free.reclaimable)) or not need.page:
        raise ValueError("invalid request or page size")
    if write and victim is None:
        raise ValueError("writeback without a victim")
    tokens = -(-need.kv_tokens//need.page)*need.page
    if need.mamba:
        tokens += need.shared_gap
    blocked = ["state"] if unavailable else []
    unknown = []

    def check(name, demand, available, credit=0):
        if not demand:
            return
        if available is None:
            unknown.append(name)
        elif demand > available + credit:
            blocked.append(name)

    check("mem",need.published,free.mem,int(victim is not None))
    check("host",write,free.host,free.reclaimable)
    check("candidate",need.candidate,free.candidate)
    check("kv",tokens,free.kv)
    check("mamba",need.mamba,free.mamba)
    return Decision(tuple(blocked),tuple(unknown),tokens,
                    bool(write and free.host == 0 and free.reclaimable))


def native_snapshot(manager, scheduler, adder, req, commit, quote):
    """Estimate the incremental peak at the native prefill boundary.

    Current budget includes native reclaim and previous adder reservations.
    This is not a replacement for chunking, SWA or distributed admission.
    """
    gpu = manager.gpu
    state = gpu.snapshot()
    published = max(0, gpu.max_published-state["published_allocated"])
    host = manager.host
    holder = scheduler.req_to_token_pool
    allocator = getattr(holder,"mamba_allocator",None)
    from .ownership import native_need, row_budget
    from .adapters import _read_count
    row, main, aux = native_need(holder, req)
    new_state = main == 1
    mamba = getattr(adder, "rem_mamba_slots", None)
    if (main or aux) and mamba is None:
        reader = ("schedulable_available_size"
                  if callable(getattr(allocator, "schedulable_available_size", None))
                  else "available_size")
        mamba = _read_count(allocator, reader)
    gap = getattr(adder,"_mamba_slot_cost",0) or 0
    kv = getattr(adder,"cur_rem_tokens",None)
    def remaining(v):
        return max(0,int(v)) if v is not None and isfinite(v) else None
    free = Free(min(state["free_slots"],published),remaining(mamba),remaining(kv),
                max(0,gpu.max_commits-state["candidate_allocated"]),
                max(0,host.max_slots-host.used_slots()) if host is not None else None,
                len(manager.replicas))
    sid = scheduler.vdq._session(req)
    held = any(h.role=="candidate" and h.owner==sid for h in gpu._allocated.values())
    need = Need(sid not in gpu.sessions,new_state,req.extend_input_len,
                adder.page_size,commit and not held,gap)
    base = assess(free, need, victim=quote.get("victim"), write=quote.get("write", False),
                  unavailable=quote.get("blocked", False))
    blocked, unknown = list(base.blocked), list(base.unknown)
    if main is None or aux is None:
        unknown.append("mamba_layout")
    elif main + aux and "mamba" not in blocked + unknown:
        if free.mamba is None:
            unknown.append("mamba")
        elif free.mamba < main + aux:
            blocked.append("mamba")
    if row:
        rows = row_budget(holder)
        if rows is None:
            unknown.append("request_row")
        elif rows == 0:
            blocked.append("request_row")
    elif row is None and hasattr(holder, "available_size"):
        unknown.append("request_row")
    return Decision(tuple(blocked), tuple(unknown), base.tokens, base.reclaim)


def observe(scheduler, adder, req):
    """Optional diagnostics only. Never gate a rank on a local observation."""
    p = scheduler.vdq
    counts = p.planner.counters
    try:
        m = scheduler.memory.runtime.worker_sessions.residency
        result = native_snapshot(m,scheduler,adder,req,p.is_commit(req),p.quotes.get(req.rid,{}))
        counts["l1_"+result.status] += 1
        for name in result.blocked:
            counts["l1_block_"+name] += 1
        for name in result.unknown:
            counts["l1_unknown_"+name] += 1
    except Exception:
        counts["l1_snapshot_error"] += 1
