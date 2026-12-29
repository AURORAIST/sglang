"""Read-only, worker-local snapshots. No allocator calls or device synchronization."""
from .adapters import _read_count



class Ownership:
    @staticmethod
    def native_need(holder, req):
        """One native alloc call, excluding future tracking and radix COW."""
        row = int(req.req_pool_idx is None) if hasattr(req, "req_pool_idx") else None
        if row == 0 and (type(req.req_pool_idx) is not int or req.req_pool_idx <= 0):
            row = None  # SGLang 0.5.16 reserves row zero for graph padding.
        if getattr(holder, "mamba_allocator", None) is None:
            return row, 0, 0
        main = int(req.mamba_pool_idx is None) if hasattr(req, "mamba_pool_idx") else None
        aux = 0
        if getattr(holder, "enable_mamba_extra_buffer", False):
            if not hasattr(req, "mamba_ping_pong_track_buffer"):
                aux = None
            elif req.mamba_ping_pong_track_buffer is None:
                aux = (1 if getattr(holder, "enable_mamba_extra_buffer_lazy", False)
                       else getattr(holder, "mamba_ping_pong_track_buffer_size", None))
                if type(aux) is not int or aux <= 0:
                    aux = None
        return row, main, aux

    @staticmethod
    def row_budget(holder):
        return _read_count(holder, "available_size")

    @staticmethod
    def _indices(value, *, lazy=False):
        if value is None:
            return set()
        if getattr(getattr(value, "device", None), "type", None) == "cpu":
            value = value.tolist()
        if type(value) is int:
            value = [value]
        if not isinstance(value, (list, tuple)):
            return None
        if any(type(i) is not int or i < (-1 if lazy else 0) for i in value):
            return None
        return {i for i in value if i >= 0}

    @staticmethod
    def native_held(holder, records):
        """Union within ONE pool and sampling instant, including handoff aliases."""
        rows, main, aux = set(), set(), set()
        exact = True
        for r in records:
            if not hasattr(r, "req_pool_idx"):
                rows = None
            elif rows is not None and r.req_pool_idx is not None:
                if type(r.req_pool_idx) is not int or r.req_pool_idx <= 0:
                    rows = None
                else:
                    rows.add(r.req_pool_idx)
            if getattr(holder, "mamba_allocator", None) is None:
                continue
            a = _indices(getattr(r, "mamba_pool_idx", ...))
            b = (_indices(getattr(r, "mamba_ping_pong_track_buffer", ...),
                          lazy=getattr(holder, "enable_mamba_extra_buffer_lazy", False))
                 if getattr(holder, "enable_mamba_extra_buffer", False) else set())
            if a is None or b is None:
                exact = False
            else:
                main.update(a)
                aux.update(b)
        return dict(rows=rows, main=main if exact else None, aux=aux if exact else None,
                    mamba=main | aux if exact else None)

    @staticmethod
    def kv_extent(record, page):
        """Logical extent only. Never infer physical page IDs or eviction credit."""
        n = getattr(getattr(record, "kv", None), "kv_allocated_len", None)
        protected = getattr(record, "cache_protected_len", None)
        if (type(page) is not int or page <= 0 or type(n) is not int or n < 0
                or type(protected) is not int or not 0 <= protected <= n):
            return None
        return dict(allocated=n, protected=protected, pages=-(-n // page), tail=(-n) % page)

    @staticmethod
    def mem_held(manager, memory, sid, instance):
        """Call inside the worker's serialized observation, never join by tenant."""
        if instance is None:
            raise ValueError("session instance required")
        manager.sessions.require(sid, instance)
        gpu = manager.gpu
        version = memory.get_published_version(sid)
        result = []
        for h in gpu._allocated.values():
            if h.owner != sid:
                continue
            bound = gpu.sessions.get(sid) == h.slot
            role = "published" if bound else ("candidate" if h.role == "candidate" else "unbound")
            result.append(("device", None, h.slot, h.generation, role, version if bound else None))
        host = manager.host
        replica = manager.replicas.get(sid)
        if host is not None:
            with host._lock:
                for chunk in host._chunks.values():
                    for h in chunk.allocated.values():
                        if h.owner != sid:
                            continue
                        role, v = "unbound", None
                        if manager.cold.get(sid) == h:
                            role, v = "cold", version
                        elif replica and replica[0] == h:
                            role, v = "replica", replica[1]
                        result.append(("host", h.chunk, h.slot, h.generation, role, v))
        return dict(session=sid, instance=instance, published_version=version, slots=result)

    @staticmethod
    def kv_pages(holder, record, page):
        """CPU-only sample of a stable, dense paged KV row, never a free list."""
        extent = kv_extent(record, page)
        row = getattr(record, "req_pool_idx", None)
        table = getattr(holder, "req_to_token", None)
        generations = getattr(holder, "req_generation", None)
        if extent is None or type(row) is not int or row <= 0:
            return None
        if any(getattr(getattr(t, "device", None), "type", None) != "cpu"
               for t in (table, generations)):
            return None
        n, protected = extent["allocated"], extent["protected"]
        if (table.ndim != 2 or generations.ndim != 1 or row >= len(generations)
                or row >= len(table) or n > table.shape[1]):
            return None
        generation = generations[row].item()
        if generation <= 0 or row in holder.free_slots:
            return None
        indices = table[row, :n].tolist()
        if any(type(i) is not int or i < page for i in indices):
            return None
        if generation != generations[row].item() or row in holder.free_slots:
            return None
        return dict(row=row, generation=generation,
                    protected_pages={i // page for i in indices[:protected]},
                    tail_pages={i // page for i in indices[protected:]},
                    pages={i // page for i in indices})

    @staticmethod
    def published_headroom(gpu, state):
        """Signed logical capacity, independent of the physical free list.

        Pending return slots are still allocated. After a budget cut a single
        eviction may leave the worker at or above its operational limit.
        """
        budget = state.get("published_budget", getattr(gpu, "published_budget", gpu.max_published))
        used = state["published_allocated"]
        if (type(budget) is not int or not 0 < budget <= gpu.max_published
                or type(used) is not int or used < 0):
            return None
        return budget - used

_indices = Ownership._indices
kv_extent = Ownership.kv_extent
kv_pages = Ownership.kv_pages
mem_held = Ownership.mem_held
native_held = Ownership.native_held
native_need = Ownership.native_need
published_headroom = Ownership.published_headroom
row_budget = Ownership.row_budget














