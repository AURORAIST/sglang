"""Allocate session-scoped memory state before the native KV pools.

Order matters: memory state is charged against the same static budget as KV, so
it must exist before the KV configurator decides how many tokens it can keep.
The checks after KV allocation are the point of the ordering — a configuration
that starves KV is rejected at startup instead of during a request.

Everything numeric comes from MemT's own helpers (budget, per-session bytes,
native capacity validation). SGLang only decides *where* the pool lives and
when it is created. Allocation is one-shot per worker: native KV allocation can
leave partial resources behind on failure, so a retry would double-charge.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional

from sglang.srt.memory.config import declares_memory, state_shapes
from sglang.srt.memory.host import MemoryHost

logger = logging.getLogger(__name__)


class AllocationStatus(str, Enum):
    ALLOCATING = "allocating"
    READY = "ready"
    FAILED = "failed"


@dataclass
class MemoryAllocation:
    """One worker's memory state, plus the outcome of its allocation."""

    host: MemoryHost
    config: Any
    session_bytes: int
    pool_bytes: int
    status: AllocationStatus = AllocationStatus.ALLOCATING



class Allocation:
    @staticmethod
    def allocate_memory_state(runner: Any) -> Optional[MemoryAllocation]:
        """Create the memory pool for a memory model; ``None`` for every other run."""
        if getattr(runner, "is_draft_worker", False):
            return None
        model = getattr(runner, "model", None)
        shapes = state_shapes(model)
        if shapes is None:
            if declares_memory(getattr(runner, "model_config", None)):
                raise ValueError(
                    "Memory model did not expose memt_state_shapes before pool allocation"
                )
            return None

        previous = getattr(runner, "_memory_allocation", None)
        if getattr(model, "memt_runtime", None) is not None:
            # Pinned sglang 0.5.16 ModelRunner can be initialized twice in the same
            # process when external model packages use the older bootstrap hooks;
            # the allocation is idempotent if it reached READY.
            if previous is not None and previous.status == AllocationStatus.READY:
                return previous
            # If an external hook (like memt_sglang) already set memt_runtime, 
            # but sglang's own allocation hasn't run yet, we skip sglang's
            # redundant allocation and return None to let it continue with KV.
            return None

        if previous is not None:
            if previous.status != AllocationStatus.READY:
                raise RuntimeError(
                    "Memory pool initialization is incomplete or failed; restart the worker"
                )
            raise RuntimeError(
                "Cannot reconfigure initialized memory/KV pools; restart the worker"
            )

        # Read-only reuse of MemT's measurement and budget helpers.
        import torch

        from sglang.srt.memory.runtime.config import (
            RuntimeConfig,
            adaptive_initial_published_budget,
            auto_eviction_enabled,
            effective_resident_slots,
            gpu_published_slots,
            host_capacity_bytes,
        )
        from sglang.srt.memory.runtime.executor import MemoryRuntime
        from sglang.srt.memory.runtime.features import commit_chunk_policy
        from sglang.srt.memory.runtime.hooks import (
            _check_rank_layout,
            _measure_free_gib,
            calculate_budget,
        )
        from sglang.srt.memory.runtime.state import StatePool, state_bytes_per_session

        config = RuntimeConfig.from_hf_config(
            getattr(runner.model_config, "hf_config", None)
        )
        pools = config.pools()
        session_bytes = state_bytes_per_session(shapes)
        fraction = runner.server_args.mem_fraction_static
        resident_slots = effective_resident_slots(
            pools["resident_slots"],
            session_bytes,
            max_sessions=config.max_sessions_per_rank,
        )
        gpu_slots = gpu_published_slots(
            config.max_sessions_per_rank,
            resident_slots,
            session_bytes=session_bytes,
        )
        host_slots = pools["host_slots"]
        required = 0
        if config.max_sessions_per_rank > gpu_slots and auto_eviction_enabled():
            # Restore makes room before it consumes its host source, so the host tier
            # needs one slot beyond the sessions that cannot sit on the GPU.
            required = config.max_sessions_per_rank - gpu_slots + 1
            if required > host_slots:
                # The declared pool is a floor, not a ceiling: a deployment that
                # raises the session count without resizing the pool would otherwise
                # fail on a number it can compute itself.
                logger.info(
                    "memt host pool raised from %d to %d slots (%d sessions over "
                    "%d GPU slots)",
                    host_slots,
                    required,
                    config.max_sessions_per_rank,
                    gpu_slots,
                )
                host_slots = required
        host_bytes = host_capacity_bytes()
        if host_bytes:
            # The host pool holds at most ``host_slots`` offloaded sessions, so the
            # declared slot count and the byte budget both bound it.
            host_bytes = min(host_bytes, host_slots * session_bytes)
        if required and host_bytes < required * session_bytes:
            raise ValueError(
                f"MemT needs {required} host slots including restore scratch "
                f"({required * session_bytes} bytes), got {host_bytes} bytes"
            )
        logger.info(
            "memt capacity: sessions=%d gpu_slots=%d resident_cap=%d host_slots=%d "
            "host_bytes=%d session_bytes=%d kv_units=%d",
            config.max_sessions_per_rank,
            gpu_slots,
            resident_slots,
            host_slots,
            host_bytes,
            session_bytes,
            pools["kv_units"],
        )
        layout = (
            tuple(sorted(shapes.items())),
            config,
            fraction,
            commit_chunk_policy(),
            gpu_slots,
            host_bytes,
            auto_eviction_enabled(),
        )
        pool_type = StatePool
        if os.environ.get("MEMT_UNIFIED_POOL", "0") != "0":
            from .experimental.unified_pool import UnifiedPoolConfig, pool_factory

            paging = UnifiedPoolConfig.from_env()
            layout += (paging,)
            pool_type = pool_factory(paging)
            logger.info("MemT unified MEM storage enabled: %s", paging)
        _check_rank_layout(layout)

        free_before = _measure_free_gib(runner)
        budget = calculate_budget(
            free_gib=free_before,
            pre_model_load_gib=runner.pre_model_load_memory,
            mem_fraction_static=fraction,
            session_bytes=session_bytes,
            config=config,
            gpu_slots=gpu_slots,
        )
        if budget.remaining_bytes <= 0:
            raise MemoryError(
                f"Memory state needs {budget.pool_bytes} bytes and leaves no KV budget; "
                f"Published GPU slots must be <= {budget.max_sessions} with "
                f"max_inflight_commits_per_rank={config.max_inflight_commits_per_rank}. "
                "This bound still excludes native recurrent-state reservation and min_kv_tokens."
            )

        device = (
            torch.device(runner.device, runner.gpu_id)
            if runner.device == "cuda"
            else torch.device(runner.device)
        )
        pool = pool_type(
            shapes,
            max_sessions_per_rank=config.max_sessions_per_rank,
            max_inflight_commits_per_rank=config.max_inflight_commits_per_rank,
            device=device,
            max_gpu_published_slots=gpu_slots,
            published_budget=adaptive_initial_published_budget(gpu_slots),
        )
        runtime = MemoryRuntime(pool)
        if host_bytes:
            from sglang.srt.memory.system import new_tier_manager

            runtime.worker_sessions.residency = new_tier_manager(
                runtime.worker_sessions, host_bytes
            )
        host = MemoryHost(runtime)
        model.memt_runtime = host

        allocation = MemoryAllocation(host, config, session_bytes, budget.pool_bytes)
        runner._memory_allocation = allocation
        free_after = _measure_free_gib(runner)
        logger.info(
            "Memory state pool: %d bytes (policy=%s), free before=%.6f GiB, "
            "free after=%.6f GiB (world minimum); eager KV estimate=%d bytes",
            pool.nbytes,
            host.policy_name,
            free_before,
            free_after,
            budget.remaining_bytes,
        )
        return allocation

    @staticmethod
    def finalize_memory_state(runner: Any, allocation: Optional[MemoryAllocation]) -> None:
        """Validate the resulting KV budget and warm up memory tensors."""
        if allocation is None:
            return
        from sglang.srt.memory.runtime.features import validate_native_kv_capacity

        tokens = runner.max_total_num_tokens
        validate_native_kv_capacity(
            tokens, getattr(runner.server_args, "max_total_tokens", None)
        )
        if tokens < allocation.config.min_kv_tokens:
            raise MemoryError(
                f"SGLang max_total_num_tokens={tokens} is below "
                f"memt_runtime.min_kv_tokens={allocation.config.min_kv_tokens}; "
                "reduce max_sessions_per_rank and check --max-total-tokens."
            )
        if tokens < allocation.config.kv_units:
            raise MemoryError(
                f"SGLang max_total_num_tokens={tokens} is below the declared "
                f"memt_runtime.kv_units={allocation.config.kv_units}; the pool L1 "
                "declares is not actually available on this device."
            )
        hooks = getattr(runner.model, "_memory_hooks", None)
        if hooks is not None:
            hooks.warmup_memory(runner)
        allocation.status = AllocationStatus.READY

    @staticmethod
    def mark_memory_allocation_failed(allocation: Optional[MemoryAllocation]) -> None:
        """Record that this worker cannot be retried after a partial allocation."""
        if allocation is not None:
            allocation.status = AllocationStatus.FAILED

allocate_memory_state = Allocation.allocate_memory_state
finalize_memory_state = Allocation.finalize_memory_state
mark_memory_allocation_failed = Allocation.mark_memory_allocation_failed





