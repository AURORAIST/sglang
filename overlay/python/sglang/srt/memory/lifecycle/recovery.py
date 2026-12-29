"""Opt-in, synchronous CPU recovery. No replay of free() by stale index."""
from dataclasses import dataclass
from ..kv.session import _cache
from ..protocol import SessionError
from .retirement import execute_reclaim, ReclaimUncertain, _history


@dataclass(frozen=True)
class Receipt:
    status: str
    returned: tuple
    compensated: int = 0



class Recovery:
    @staticmethod
    def _free(a):
        ids = a.free_slots.tolist()
        if len(ids) != len(set(ids)) or any(i < 1 or i > a.size for i in ids):
            raise SessionError("Invalid Mamba free list")
        return frozenset(ids)

    @staticmethod
    def _pages(kv):
        ids = kv.free_pages.tolist() + kv.release_pages.tolist()
        if len(ids) != len(set(ids)) or any(i < 1 or i > kv.num_pages for i in ids):
            raise SessionError("Invalid KV free list")
        return frozenset(ids)

    @staticmethod
    def _rows(h):
        values = tuple(h.free_slots)
        if len(values) != len(set(values)) or any(type(i) is not int or i < 1 for i in values):
            raise SessionError("Invalid row free list")
        return frozenset(values)

    @staticmethod
    def recover_inline(scheduler, plan):
        """Single serialized worker call only. Pending receipts from earlier calls stay blocked."""
        from sglang.srt.mem_cache.allocator.mamba import MambaSlotAllocator
        from sglang.srt.session.streaming_session import _detach_native_state
        from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
        mem = scheduler.memory
        key = (plan.session, plan.instance)
        pending = getattr(mem,"_uncertain_reclaims",{})
        if key in pending:
            raise ReclaimUncertain(dict(pending[key][1]))
        cache = _cache(scheduler)
        h = cache.req_to_token_pool
        a = getattr(h,"mamba_allocator",None)
        if (type(a) is not MambaSlotAllocator or a.free_slots.device.type != "cpu"
                or a._alloc_iter is not None or getattr(scheduler,"forward_stream",None) is not None):
            raise SessionError("Requires serialized static CPU pool outside group allocation")
        if cache.slots.get(plan.session) is not plan.slot:
            return Receipt("stale",(0,0,0))
        kv = cache.token_to_kv_pool_allocator
        if (type(kv) is not PagedTokenToKVPoolAllocator or kv.free_pages.device.type != "cpu"
                or kv.page_size != cache.page_size or not kv.is_not_in_free_group):
            raise SessionError("Requires independent paged CPU KV outside free groups")
        rows, pages = _rows(h), _pages(kv)
        if (plan.row in rows or pages & plan.pages or
                any(i < 1 or i > kv.num_pages for i in plan.pages)):
            raise SessionError("Row or KV page already free or out of range")
        before = _free(a)
        if before & plan.mamba or any(i < 1 or i > a.size for i in plan.mamba):
            raise SessionError("Slot already free or reserved")
        def exact_row_kv():
            return (cache.req_to_token_pool is h and h.mamba_allocator is a
                    and cache.token_to_kv_pool_allocator is kv and kv.is_not_in_free_group
                    and h.req_generation[plan.row].item() == plan.generation
                    and _rows(h) == rows | {plan.row} and _pages(kv) == pages | plan.pages)

        def mark(delta):
            if not hasattr(mem, "_uncertain_reclaims"):
                mem._uncertain_reclaims = {}
            mem._uncertain_reclaims[key] = (plan, dict(delta))
            return ReclaimUncertain(dict(delta))

        try:
            delta = execute_reclaim(scheduler,plan)
        except ReclaimUncertain as failure:
            # No scheduler yield, allocator handoff or delayed retry is allowed here.
            pending = mem._uncertain_reclaims
            d = failure.observed
            try:
                free = _free(a)
                verified = exact_row_kv()
            except SessionError:
                raise failure
            sid = plan.session
            native = scheduler.session_controller.get(sid)
            w = mem.runtime.worker_sessions
            if (not verified or pending[key][0] is not plan or sid in cache.slots
                    or w.instances.get(sid) != plan.instance or w.has_active_request(sid)
                    or mem.get_published_version(sid) != plan.version
                    or _history(native) != plan.history or a._alloc_iter is not None
                    or h.req_generation[plan.row].item() != plan.generation
                    or h.free_slots.count(plan.row) != 1 or d["row"] != 1
                    or d["kv"] != len(plan.pages)*cache.page_size
                    or not before <= free <= (before | plan.mamba)
                    or len(free-before) != d["mamba"]):
                raise
            missing = plan.mamba - free
            if missing:
                try:
                    a.free(a.free_slots.new_tensor(sorted(missing)))
                except Exception as exc:
                    # Counts are diagnostic only, never evidence for re-use.
                    raise mark(dict(d, mamba=a.available_size()-len(before))) from exc
            try:
                exact = exact_row_kv() and _free(a) == before | plan.mamba
            except SessionError:
                exact = False
            if not exact:
                raise mark(dict(d, mamba=a.available_size()-len(before))) from failure
            _detach_native_state(next(iter(native.req_nodes.values())).req)
            plan.slot.mamba_pool_idx = None
            plan.slot.mamba_ping_pong_track_buffer = None
            del pending[key]
            return Receipt("reconciled",(1,d["kv"],len(plan.mamba)),len(missing))
        if delta is None:
            return Receipt("stale",(0,0,0))
        # Matching counts cannot distinguish a different page, row or slot.
        try:
            exact = exact_row_kv() and _free(a) == before | plan.mamba
        except SessionError:
            exact = False
        if not exact:
            raise mark(delta)
        return Receipt("released",tuple(delta[k] for k in ("row","kv","mamba")))

_free = Recovery._free
_pages = Recovery._pages
_rows = Recovery._rows
recover_inline = Recovery.recover_inline







