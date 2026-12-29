"""L1 适配层：把运行时槽位对象翻译成池视图。"""

from __future__ import annotations

from types import SimpleNamespace

from sglang.srt.memory.resource.adapters import Adapters
gpu_mem_usage = Adapters.gpu_mem_usage
kv_bytes_per_token = Adapters.kv_bytes_per_token
mem_slot_bytes = Adapters.mem_slot_bytes
pool_view = Adapters.pool_view


class _Pool:
    def __init__(self):
        self.nbytes = 4_000
        self.max_published = 2
        self.max_commits = 2
        self._allocated = {1: "handle-a", 2: "handle-b"}


class _Host:
    slot_bytes = 1_000
    max_slots = 8

    def used_slots(self) -> int:
        return 3


def test_slot_bytes_split_published_and_candidate_slots():
    assert mem_slot_bytes(_Pool()) == 1_000


def test_usage_counts_published_and_candidate_slots():
    used_bytes, slots = gpu_mem_usage(_Pool())

    assert slots == 2
    assert used_bytes == 2_000


def test_pool_view_reports_mem_and_host_without_guessing():
    view = pool_view(SimpleNamespace(gpu=_Pool(), host=_Host()))

    assert view["mem"]["capacity_bytes"] == 4_000
    assert view["mem"]["used_bytes"] == 2_000
    assert view["mem"]["occupancy"] == 0.5
    assert view["mem"]["move"] == "swap"
    assert view["host"]["capacity_bytes"] == 8_000
    assert view["host"]["slots"] == 3
    assert view["host"]["used_bytes"] == 3_000


def test_pool_view_is_empty_without_a_gpu_pool():
    assert pool_view(SimpleNamespace(gpu=None, host=_Host())) == {}


class _KVAllocator:
    size = 10_000

    def available_size(self) -> int:
        return 2_500


class _KVPool:
    nbytes = 20_000_000


class _MambaAllocator:
    size = 16

    def schedulable_available_size(self) -> int:
        return 6


def test_pool_view_reads_kv_capacity_from_the_native_allocator():
    scheduler = SimpleNamespace(
        token_to_kv_pool_allocator=_KVAllocator(), token_to_kv_pool=_KVPool()
    )

    view = pool_view(SimpleNamespace(gpu=_Pool(), host=_Host()), scheduler=scheduler)

    assert view["kv"]["capacity_tokens"] == 10_000
    assert view["kv"]["available_tokens"] == 2_500
    assert view["kv"]["used_tokens"] == 7_500
    assert view["kv"]["bytes_per_token"] == 2_000
    assert view["kv"]["used_bytes"] == 15_000_000
    assert view["kv"]["move"] == "replay"


class _KVCache:
    """0.5.16 里 KV 池挂在分配器上，字节数由 k/v buffer 之和给出。"""

    def get_kv_size_bytes(self):
        return 12_000_000, 8_000_000


def test_pool_view_falls_back_to_the_allocator_kvcache():
    scheduler = SimpleNamespace(
        token_to_kv_pool_allocator=SimpleNamespace(
            size=10_000, available_size=lambda: 2_500, kvcache=_KVCache()
        )
    )

    view = pool_view(SimpleNamespace(gpu=_Pool(), host=_Host()), scheduler=scheduler)

    assert view["kv"]["bytes_per_token"] == 2_000
    assert view["kv"]["capacity_bytes"] == 20_000_000
    assert view["kv"]["used_bytes"] == 15_000_000


def test_pool_view_reads_mamba_slots_and_never_guesses_slot_bytes():
    scheduler = SimpleNamespace(
        req_to_token_pool=SimpleNamespace(mamba_allocator=_MambaAllocator())
    )

    view = pool_view(SimpleNamespace(gpu=_Pool(), host=_Host()), scheduler=scheduler)

    assert view["mamba"]["capacity_slots"] == 16
    assert view["mamba"]["available_slots"] == 6
    assert view["mamba"]["used_slots"] == 10
    assert view["mamba"]["move"] == "none"
    assert "capacity_bytes" not in view["mamba"]


def test_missing_native_pools_simply_omit_the_section():
    view = pool_view(SimpleNamespace(gpu=_Pool(), host=_Host()), scheduler=SimpleNamespace())

    assert "kv" not in view
    assert "mamba" not in view
    assert view["mem"]["capacity_bytes"] == 4_000


def test_pool_view_reports_whether_cross_pool_conversion_is_available():
    residency = SimpleNamespace(gpu=_Pool(), host=_Host())

    disabled = pool_view(residency, scheduler=SimpleNamespace())
    enabled = pool_view(
        residency, scheduler=SimpleNamespace(server_args=SimpleNamespace(enable_unified_memory=True))
    )

    assert disabled["conversion"] == "unavailable"
    assert enabled["conversion"] == "available"


def test_kv_bytes_per_token_is_per_rank_and_zero_when_unknown():
    scheduler = SimpleNamespace(
        token_to_kv_pool_allocator=SimpleNamespace(
            size=10_000, available_size=lambda: 2_500, kvcache=_KVCache()
        )
    )
    assert kv_bytes_per_token(scheduler) == 2_000
    assert kv_bytes_per_token(SimpleNamespace()) == 0


def test_kv_view_marks_the_byte_scope_and_page_size():
    scheduler = SimpleNamespace(
        token_to_kv_pool_allocator=SimpleNamespace(
            size=10_000,
            available_size=lambda: 2_500,
            page_size=1,
            kvcache=_KVCache(),
        )
    )

    view = pool_view(SimpleNamespace(gpu=_Pool(), host=_Host()), scheduler=scheduler)

    assert view["kv"]["bytes_scope"] == "per_rank"
    assert view["kv"]["page_size"] == 1
