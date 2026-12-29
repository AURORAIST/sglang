"""Memory-state budget helpers shared by SGLang's native allocator.

All source line references below refer to SGLang v0.5.16,
fdebc938f7f4d16fe6b9f55dcd9a767cf0899ea1. Allocation itself lives in
``sglang.srt.memory.allocation``; this module only answers how many bytes the
state pool may take and whether every rank agrees on the geometry. Importing it
is CPU-safe: only the measurements import the SGLang runtime.
"""

from dataclasses import dataclass

import torch

from sglang.srt.memory.runtime.config import RuntimeConfig

_GIB = 1 << 30


@dataclass(frozen=True)
class PoolBudget:
    pool_bytes: int
    remaining_bytes: int
    max_sessions: int



class Hooks:
    @staticmethod
    def calculate_budget(
        *,
        free_gib: float,
        pre_model_load_gib: float,
        mem_fraction_static: float,
        session_bytes: int,
        config: RuntimeConfig,
        gpu_slots: int | None = None,
    ) -> PoolBudget:
        """Apply SGLang's eager budget; the session bound does not guarantee min KV."""
        # mem_cache/kv_cache_configurator.py:1527-1548,1570: inputs are GiB.
        # The eager path has no post-capture reserve. Qwen's native Mamba budget is
        # subsequently handled by SGLang (1549-1550), hence the post-KV token check.
        available_bytes = int(
            (free_gib - pre_model_load_gib * (1 - mem_fraction_static)) * _GIB
        )
        from .features import candidate_slots_per_transaction

        private_slots = (
            config.max_inflight_commits_per_rank * candidate_slots_per_transaction()
        )
        published = config.max_sessions_per_rank if gpu_slots is None else gpu_slots
        pool_bytes = (published + private_slots) * session_bytes
        # Leave at least one byte for KV; equality is insufficient. This is an upper
        # bound before native GDN reservation, allocator rounding and min_kv_tokens.
        max_sessions = max(
            0,
            (available_bytes - 1) // session_bytes - private_slots,
        )
        return PoolBudget(pool_bytes, available_bytes - pool_bytes, max_sessions)

    @staticmethod
    def _measure_free_gib(runner) -> float:
        from sglang.srt.distributed.parallel_state import get_world_group
        from sglang.srt.utils.common import get_available_gpu_memory

        world = get_world_group()
        # kv_cache_configurator.py:1531-1536 uses WORLD, not attention TP. This
        # includes every DeepSeek DP-attention rank even though attention TP is 1.
        # utils/common.py:392-412,531-538 empties cache, reduces MIN, returns GiB.
        return get_available_gpu_memory(
            runner.device,
            runner.gpu_id,
            distributed=world.world_size > 1,
            empty_cache=True,
            cpu_group=world.cpu_group,
        )

    @staticmethod
    def _check_rank_layout(layout: tuple) -> None:
        from sglang.srt.distributed.parallel_state import get_world_group

        world = get_world_group()
        if world.world_size > 1:
            layouts = [None] * world.world_size
            torch.distributed.all_gather_object(layouts, layout, group=world.cpu_group)
            if any(other != layout for other in layouts):
                raise ValueError(
                    "MemT state geometry and runtime capacity must match on all ranks"
                )

_check_rank_layout = Hooks._check_rank_layout
_measure_free_gib = Hooks._measure_free_gib
calculate_budget = Hooks.calculate_budget





