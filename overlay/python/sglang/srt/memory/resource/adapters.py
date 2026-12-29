"""L1 适配层：把运行时的槽位对象映射成池视图。

这是 L1 唯一接触运行时结构的地方；``resource.pools`` 本身不认识 SGLang。
"""

from __future__ import annotations

from typing import Any

from .pools import MoveMode

__all__ = ["gpu_mem_usage", "kv_bytes_per_token", "mem_slot_bytes", "pool_view"]



class Adapters:
    @staticmethod
    def _int(value: Any, default: int = 0) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def mem_slot_bytes(pool: Any) -> int:
        """一个槽的字节数：池按 (发布槽 + 候选槽) 均分。"""
        slots = _int(getattr(pool, "max_published", 0)) + _int(
            getattr(pool, "max_commits", 0)
        )
        nbytes = _int(getattr(pool, "nbytes", 0))
        return nbytes // slots if slots else 0

    @staticmethod
    def gpu_mem_usage(pool: Any) -> tuple[int, int]:
        """返回 (已占字节, 已分发槽位数)；已分发包含候选槽。"""
        slot_bytes = mem_slot_bytes(pool)
        allocated = getattr(pool, "_allocated", None)
        if isinstance(allocated, dict):
            slots = len(allocated)
        else:
            slots = len(getattr(pool, "sessions", {}) or {})
        return slots * slot_bytes, slots

    @staticmethod
    def kv_bytes_per_token(scheduler: Any) -> int:
        """KV 池每 token 的字节数（每 rank）；取不到就返回 0，由调用方少报。"""
        allocator = getattr(scheduler, "token_to_kv_pool_allocator", None)
        if allocator is None:
            return 0
        total = _int(getattr(allocator, "size", 0)) or _int(
            getattr(allocator, "total_size", 0)
        )
        if not total:
            return 0
        pool = getattr(scheduler, "token_to_kv_pool", None)
        if pool is None:
            pool = getattr(allocator, "kvcache", None)
        nbytes = 0
        if pool is not None:
            reader = getattr(pool, "get_kv_size_bytes", None)
            if callable(reader):
                try:
                    k_bytes, v_bytes = reader()
                    nbytes = _int(k_bytes) + _int(v_bytes)
                except Exception:  # noqa: BLE001 - layout without k/v buffers
                    nbytes = 0
            if not nbytes:
                value = getattr(pool, "nbytes", 0)
                nbytes = _int(value() if callable(value) else value)
        return nbytes // total if nbytes else 0

    @staticmethod
    def _read_count(allocator: Any, name: str) -> int | None:
        """Native counters only. Never coerce missing values or synchronize tensors."""
        try:
            value = getattr(allocator, name)()
        except Exception:
            return None
        return value if type(value) is int and value >= 0 else None

    @staticmethod
    def _availability(value: int | None) -> str:
        if value is None:
            return "unknown"
        return "available" if value else "exhausted"

    @staticmethod
    def _kv_view(scheduler: Any) -> dict | None:
        """KV 池：容量与余量都以 token 计（原生分配器的单位），不换算成猜测的字节。"""
        allocator = getattr(scheduler, "token_to_kv_pool_allocator", None)
        if allocator is None:
            return None
        total = _int(getattr(allocator, "size", 0)) or _int(
            getattr(allocator, "total_size", 0)
        )
        available = _read_count(allocator, "available_size")
        used = total - available if total > 0 and available is not None and available <= total else None
        view: dict[str, Any] = {
            "availability": _availability(available),
            "available_source": "available_size",
            "capacity_tokens": total or None,
            "available_tokens": available,
            "used_tokens": used,
            "move": MoveMode.REPLAY.value,
        }
        view["page_size"] = _int(getattr(allocator, "page_size", 0)) or None
        per_token = kv_bytes_per_token(scheduler)
        if total and per_token:
            view["bytes_per_token"] = per_token
            # k/v buffer 是每个 rank 自己的分片，整组要乘 TP。
            view["bytes_scope"] = "per_rank"
            view["capacity_bytes"] = total * per_token
            view["used_bytes"] = used * per_token if used is not None else None
        return view

    @staticmethod
    def _mamba_view(scheduler: Any) -> dict | None:
        """Mamba 池：固定槽位，只报槽数——每槽字节依赖模型内部布局，不猜。"""
        holder = getattr(scheduler, "req_to_token_pool", None)
        allocator = getattr(holder, "mamba_allocator", None)
        if allocator is None:
            return None
        total = _int(getattr(allocator, "size", 0))
        physical = _read_count(allocator, "available_size")
        has_budget = callable(getattr(allocator, "schedulable_available_size", None))
        budget = _read_count(allocator, "schedulable_available_size") if has_budget else None
        # Never replace an unreadable scheduling budget with a physical count.
        available = budget if has_budget else physical
        return {
            "availability": _availability(available),
            "available_source": "schedulable_available_size" if has_budget else "available_size",
            "physical_free_slots": physical,
            "schedulable_slots": budget,
            "physical_used_slots": (
                total - physical if total > 0 and physical is not None and physical <= total else None
            ),
            "capacity_slots": total or None,
            "available_slots": available,
            # Compatibility gauge relative to available_source, not physical ownership.
            "used_slots": (
                total - available if total > 0 and available is not None and available <= total else None
            ),
            "move": MoveMode.NONE.value,
        }

    @staticmethod
    def pool_view(residency: Any, *, scheduler: Any = None, extra: dict | None = None) -> dict:
        """给 ``/memt/stats`` 用的只读视图；缺字段时宁可少报，不猜。"""
        gpu = getattr(residency, "gpu", None)
        if gpu is None:
            return {}

        capacity = _int(getattr(gpu, "nbytes", 0))
        slot_bytes = mem_slot_bytes(gpu)
        used_bytes, used_slots = gpu_mem_usage(gpu)
        view: dict[str, Any] = {
            "mem": {
                "capacity_bytes": capacity,
                "used_bytes": used_bytes,
                "slot_bytes": slot_bytes,
                "slots": used_slots,
                "occupancy": round(used_bytes / capacity, 4) if capacity else 0.0,
                "move": MoveMode.SWAP.value,
            }
        }

        host = getattr(residency, "host", None)
        if host is not None:
            used = getattr(host, "used_slots", None)
            slots_used = _int(used() if callable(used) else used)
            slot_bytes = _int(getattr(host, "slot_bytes", 0))
            max_slots = _int(getattr(host, "max_slots", 0))
            view["host"] = {
                "capacity_bytes": max_slots * slot_bytes,
                "used_bytes": slots_used * slot_bytes,
                "slot_bytes": slot_bytes,
                "slots": slots_used,
                "move": MoveMode.SWAP.value,
            }

        server_args = getattr(scheduler, "server_args", None) if scheduler is not None else None
        view["conversion"] = (
            "available"
            if bool(getattr(server_args, "enable_unified_memory", False))
            else "unavailable"
        )

        if extra:
            view.update(extra)
        if scheduler is not None:
            for name, reader in (("kv", _kv_view), ("mamba", _mamba_view)):
                try:
                    detail = reader(scheduler)
                except Exception:  # noqa: BLE001 - a missing native pool is not an error
                    detail = None
                if detail:
                    view[name] = detail
        return view

_availability = Adapters._availability
_int = Adapters._int
_kv_view = Adapters._kv_view
_mamba_view = Adapters._mamba_view
_read_count = Adapters._read_count
gpu_mem_usage = Adapters.gpu_mem_usage
kv_bytes_per_token = Adapters.kv_bytes_per_token
mem_slot_bytes = Adapters.mem_slot_bytes
pool_view = Adapters.pool_view

















