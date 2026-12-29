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



class Admission:
    @staticmethod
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

    @staticmethod
    def native_snapshot(manager, scheduler, adder, req, commit, quote, *, details=None):
        """Estimate the incremental peak at the native prefill boundary.

        Current budget includes native reclaim and previous adder reservations.
        This is not a replacement for chunking, SWA or distributed admission.
        """
        gpu = manager.gpu
        state = gpu.snapshot()
        holder = scheduler.req_to_token_pool
        sessions = getattr(getattr(getattr(scheduler, "memory", None), "runtime", None),
                           "worker_sessions", None)
        sid = scheduler.vdq._session(req)
        common = snapshot_common(gpu, state, holder, adder, manager)
        cand = snapshot_candidate(scheduler, sessions, gpu, holder, req,
                                  tenant=None, session_id=sid, commit=commit,
                                  victim=quote.get("victim"), quote=quote)
        if cand["mamba_main"] or cand["mamba_aux"]:
            fill_mamba_fallback(common, holder)
        if details is not None:
            details["native_reservation"] = _native_reservation(adder, req, cand["extend_tokens"])
        return assess_snapshot(common, cand, details=details)

    @staticmethod
    def _remaining(value):
        if type(value) in (int, float) and isfinite(value):
            return max(0, int(value))
        return None

    @staticmethod
    def snapshot_common(gpu, state, holder, adder, manager):
        """Freeze the shared capacities once per scan; live check and replay share it."""
        from .ownership import row_budget, published_headroom

        host = manager.host
        replicas = getattr(manager, "replicas", None)
        def count(value):
            return value if type(value) is int else None

        remaining = getattr(adder, "cur_rem_tokens", None)
        return dict(physical_slots=state["free_slots"],
                    published_headroom=published_headroom(gpu, state),
                    published_allocated=state["published_allocated"],
                    candidate_allocated=state["candidate_allocated"],
                    candidate_headroom=gpu.max_commits-state["candidate_allocated"],
                    request_rows=row_budget(holder),
                    request_row_tracked=hasattr(holder, "available_size"),
                    kv_tokens=int(remaining) if type(remaining) in (int, float) and isfinite(remaining) else None,
                    page=count(getattr(adder, "page_size", None)),
                    mamba=count(getattr(adder, "rem_mamba_slots", None)),
                    mamba_fallback=None,
                    shared_gap=count(getattr(adder, "_mamba_slot_cost", None)),
                    host_slots=host.max_slots-host.used_slots() if host is not None else None,
                    reclaimable=(len(replicas)
                                 if isinstance(replicas, (dict, list, tuple, set)) else None),
                    migration_pending=bool(getattr(manager, "active", None)))

    @staticmethod
    def fill_mamba_fallback(common, holder):
        if common["mamba"] is not None or common["mamba_fallback"] is not None:
            return
        from .adapters import _read_count
        allocator = getattr(holder, "mamba_allocator", None)
        if allocator is None:
            return
        reader = ("schedulable_available_size"
                  if callable(getattr(allocator, "schedulable_available_size", None))
                  else "available_size")
        value = _read_count(allocator, reader)
        common["mamba_fallback"] = value if type(value) is int else None

    @staticmethod
    def extend_input_tokens(req):
        """Tokens this extend would process on the device before native matching."""
        fill = getattr(req, "full_untruncated_fill_ids", None)
        prefix = getattr(req, "prefix_indices", None)
        if fill is not None:
            return max(0, int(len(fill) - (len(prefix) if prefix is not None else 0)))
        ids = getattr(req, "origin_input_ids", None)
        outputs = getattr(req, "output_ids", None)
        return int((len(ids) if ids is not None else 0)
                   + (len(outputs) if outputs is not None else 0))

    @staticmethod
    def snapshot_candidate(scheduler, sessions, gpu, holder, req, *,
                           tenant, session_id, commit, victim, quote):
        """One candidate's frozen legality inputs; never allocates or matches."""
        from .ownership import native_need

        row, main, aux = native_need(holder, req)
        pub = gpu.published(session_id)
        transactions = getattr(sessions, "transactions", None)
        tx = transactions.get(session_id) if transactions is not None else None
        candidate = getattr(tx, "handle", None)
        instances = getattr(sessions, "instances", None)
        published = getattr(getattr(scheduler, "memory", None), "published", None)
        held = any(getattr(slot, "role", None) == "candidate"
                   and getattr(slot, "owner", None) == session_id
                   for slot in getattr(gpu, "_allocated", {}).values())
        def count(value):
            return value if type(value) is int else None
        return dict(rid=req.rid, tenant=tenant, session=session_id,
                    instance=instances.get(session_id) if instances is not None else None,
                    published_version=published.get(session_id) if isinstance(published, dict) else None,
                    published_generation=getattr(pub, "generation", None),
                    published_slot=getattr(pub, "slot", None),
                    candidate_generation=getattr(candidate, "generation", None),
                    candidate_slot=getattr(candidate, "slot", None),
                    base_version=getattr(tx, "base_version", None),
                    commit=commit, victim=victim, request_row=row,
                    mamba_main=main, mamba_aux=aux, mamba_need=bool(main == 1),
                    extend_tokens=extend_input_tokens(req),
                    publish_required=session_id not in gpu.sessions,
                    candidate_required=bool(commit and not held),
                    candidate_held=held,
                    quote_write=bool(quote.get("write", False)),
                    quote_blocked=bool(quote.get("blocked", False)),
                    input_tokens=(len(getattr(req, "origin_input_ids", ()))
                                  if getattr(req, "origin_input_ids", None) is not None else 0),
                    chunk_limit=count(getattr(req, "chunk_tokens_limit", None)))

    @staticmethod
    def assess_snapshot(common, cand, *, details=None):
        """Single legality check over frozen inputs; live admission and replay share it."""
        headroom = common.get("published_headroom")
        slots = common.get("physical_slots")
        free_mem = None if headroom is None or slots is None else min(slots, max(0, headroom))
        mamba_raw = common.get("mamba")
        if mamba_raw is None:
            mamba_raw = common.get("mamba_fallback")
        free_mamba = _remaining(mamba_raw)
        free_kv = _remaining(common.get("kv_tokens"))
        candidate_headroom = common.get("candidate_headroom")
        free_candidate = max(0, candidate_headroom) if type(candidate_headroom) is int else None
        host_slots = common.get("host_slots")
        free_host = max(0, host_slots) if type(host_slots) is int else None
        reclaimable = common.get("reclaimable")
        reclaim_unknown = False
        if type(reclaimable) is not int or reclaimable < 0:
            reclaimable, reclaim_unknown = 0, True
        gap = common.get("shared_gap")
        if type(gap) is not int:
            gap = 0
        page = common.get("page")
        extend_tokens = cand.get("extend_tokens")
        victim = cand.get("victim")
        write = bool(cand.get("quote_write", False))
        unavailable = bool(cand.get("quote_blocked", False))
        main = cand.get("mamba_main")
        aux = cand.get("mamba_aux")
        # A pre-match empty fill list is not evidence of a fully reused input.
        if extend_tokens is None or (extend_tokens == 0 and (cand.get("input_tokens") or 0) > 0):
            return Decision(("state",) if unavailable else (), ("unmatched_work",), 0, False)
        if ((type(extend_tokens) is not int or extend_tokens < 0
                or type(page) is not int or page <= 0)
                or (write and victim is None)):
            return Decision(("state",) if unavailable else (), ("snapshot",), 0, False)
        need = Need(bool(cand.get("publish_required")), bool(cand.get("mamba_need")),
                    extend_tokens, page, bool(cand.get("candidate_required")), gap)
        free = Free(free_mem, free_mamba, free_kv, free_candidate, free_host, reclaimable)
        base = assess(free, need, victim=victim, write=write, unavailable=unavailable)
        blocked, unknown = list(base.blocked), list(base.unknown)
        if write and reclaim_unknown:
            unknown.append("host")
        # One legal victim offsets at most one slot, including budget overhang.
        if need.published and headroom is not None and headroom < 0 and "mem" not in blocked:
            blocked.append("mem")
        if main is None or aux is None:
            unknown.append("mamba_layout")
        elif main + aux and "mamba" not in blocked and "mamba" not in unknown:
            if free_mamba is None:
                unknown.append("mamba")
            elif free_mamba < main + aux:
                blocked.append("mamba")
        rows = None
        row = cand.get("request_row")
        if row:
            rows = common.get("request_rows")
            rows = rows if type(rows) is int else None
            if rows is None:
                unknown.append("request_row")
            elif rows == 0:
                blocked.append("request_row")
        elif row is None and common.get("request_row_tracked"):
            unknown.append("request_row")
        if details is not None:
            details.update(free=dict(vars(free)), need=dict(vars(need)),
                           request_row_need=row, request_rows_free=rows,
                           mamba_main_need=main, mamba_aux_need=aux,
                           published_headroom=headroom,
                           published_allocated=common.get("published_allocated"),
                           candidate_allocated=common.get("candidate_allocated"),
                           candidate_held=cand.get("candidate_held"))
        return Decision(tuple(blocked), tuple(unknown), base.tokens, base.reclaim)

    @staticmethod
    def observe(scheduler, adder, req, *, trace=None, count=True):
        """Optional diagnostics only. Never gate a rank on a local observation."""
        p = scheduler.vdq
        counts = p.planner.counters
        try:
            m = scheduler.memory.runtime.worker_sessions.residency
            details = {} if trace is not None else None
            result = native_snapshot(m, scheduler, adder, req, p.is_commit(req),
                                     p.quotes.get(req.rid, {}), details=details)
            if trace is not None:
                trace.capacity(req, details, result)
            if not count:
                return
            counts["l1_"+result.status] += 1
            for name in result.blocked:
                counts["l1_block_"+name] += 1
            for name in result.unknown:
                counts["l1_unknown_"+name] += 1
        except Exception as exc:
            if count:
                counts["l1_snapshot_error"] += 1
            if trace is not None:
                trace.capacity(req, {"error": f"{type(exc).__name__}: {exc}"}, None)

    @staticmethod
    def _native_reservation(adder, req, remaining):
        """SGLang 0.5.16 pre-lock token gate, not a grant or a chunk length."""
        if (type(remaining) is not int or remaining <= 0
                or not hasattr(adder, "_mamba_gap_budget_for_req")
                or getattr(req.sampling_params, "ignore_eos", False)):
            return None
        from sglang.srt.managers.schedule_policy import CLIP_MAX_NEW_TOKENS
        generation = max(0, req.sampling_params.max_new_tokens - len(req.output_ids))
        return (remaining + min(generation, CLIP_MAX_NEW_TOKENS)
                + adder.page_size + adder._mamba_gap_budget_for_req(req))

    @staticmethod
    def _preview_candidate(scheduler, adder, head, candidate):
        """Observe the planner's pure preview before any request matches or borrows KV."""
        req = head.req
        candidate.update(raw_extend_tokens=candidate["extend_tokens"],
                         extend_tokens=None, demand_source="unknown",
                         first_span=None, native_reservation=None, needs_continuation=None)
        work = scheduler.vdq.planner.proposed_work(head, [req])
        span = work.get("member_tokens")
        prefix = work.get("prefix_preview")
        if head.commit and work.get("first_commit_tokens") is not None:
            prefix = 0  # _preview_write only prices a new, merged, prefix-free payload.
        if (type(span) is not int or type(prefix) is not int or prefix < 0
                or not 0 < span <= candidate["input_tokens"] - prefix):
            return
        remaining = candidate["input_tokens"] - prefix
        candidate.update(extend_tokens=remaining, first_span=span,
                         demand_source="merged_write" if head.commit else "streaming_prefix",
                         native_reservation=_native_reservation(adder, req, remaining),
                         needs_continuation=span < remaining)

    @staticmethod
    def competing_snapshot(scheduler, adder, heads):
        """TP1 observation before native matching. Never reserve, evict or call match."""
        sessions = scheduler.memory.runtime.worker_sessions
        manager = sessions.residency
        gpu = manager.gpu
        state = gpu.snapshot()
        holder = scheduler.req_to_token_pool
        quotes = getattr(getattr(scheduler, "vdq", None), "quotes", None) or {}
        common = snapshot_common(gpu, state, holder, adder, manager)
        total = getattr(adder, "rem_total_tokens", None)
        common.update(native_total_tokens=total if type(total) in (int, float) and isfinite(total) else None,
                      continuation_busy=(getattr(scheduler, "chunked_req", None) is not None
                                         or getattr(adder, "new_chunked_req", None) is not None))
        proposals = []
        mamba_needed = False
        for h in heads:
            quote = quotes.get(h.req.rid, {}) if isinstance(quotes, dict) else {}
            cand = snapshot_candidate(scheduler, sessions, gpu, holder, h.req,
                                      tenant=h.tenant, session_id=h.session,
                                      commit=h.commit, victim=h.victim, quote=quote)
            mamba_needed = mamba_needed or bool(cand["mamba_main"] or cand["mamba_aux"])
            try:
                _preview_candidate(scheduler, adder, h, cand)
            except Exception as exc:
                # Observation must not gate the request or silently revert to a zero estimate.
                cand.update(extend_tokens=None, demand_source="unknown",
                            first_span=None, native_reservation=None, needs_continuation=None,
                            preview_error=type(exc).__name__)
            proposals.append(cand)
        if mamba_needed:
            fill_mamba_fallback(common, holder)
        return dict(phase="before_select_before_match", schema=2, common=common, candidates=proposals)

_native_reservation = Admission._native_reservation
_preview_candidate = Admission._preview_candidate
_remaining = Admission._remaining
assess = Admission.assess
assess_snapshot = Admission.assess_snapshot
competing_snapshot = Admission.competing_snapshot
extend_input_tokens = Admission.extend_input_tokens
fill_mamba_fallback = Admission.fill_mamba_fallback
native_snapshot = Admission.native_snapshot
observe = Admission.observe
snapshot_candidate = Admission.snapshot_candidate
snapshot_common = Admission.snapshot_common























