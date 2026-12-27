"""CPU integration tests for the actual ModelRunner allocation entry."""
import sys
from types import SimpleNamespace as NS

import pytest
import torch
from sglang.srt.memory.allocation import allocate_memory_state, finalize_memory_state
from sglang.srt.memory.runtime import hooks
from sglang.srt.memory.runtime.state import StatePool
from sglang.srt.memory.protocol import SessionError


def boot(mp, flag, mode):
    if flag is None:
        mp.delenv("MEMT_UNIFIED_POOL", raising=False)
    else:
        mp.setenv("MEMT_UNIFIED_POOL", flag)
    mp.setenv("MEMT_UNIFIED_MEM_MODE", mode)
    mp.setenv("MEMT_UNIFIED_PAGE_BYTES", "8")
    mp.setenv("MEMT_UNIFIED_EXTENT_BYTES", "32")
    mp.setattr(hooks, "_measure_free_gib", lambda _: 4)
    layouts = []
    mp.setattr(hooks, "_check_rank_layout", layouts.append)
    config = dict(max_sessions_per_rank=2, max_inflight_commits_per_rank=1,
                  min_kv_tokens=1, resident_slots=2, kv_units=1)
    runner = NS(model=NS(memt_state_shapes={2:(1,3), 7:(1,2,5)}),
                model_config=NS(hf_config={"memt_runtime": config}),
                server_args=NS(mem_fraction_static=0.9),
                pre_model_load_memory=4, device="cpu", max_total_num_tokens=8192)
    a = allocate_memory_state(runner)
    finalize_memory_state(runner, a)
    assert allocate_memory_state(runner) is a
    pool = a.host.runtime.pool
    assert pool.nbytes == 3*13*4
    assert all(x.is_contiguous() for x in pool.storage.values())
    return a.host.runtime.worker_sessions, layouts[0]


@pytest.mark.parametrize("flag,mode", [(None,"bad"), ("0","bad"),
                                       ("1","extent"), ("1","paged")])
def test_switch(monkeypatch, flag, mode):
    name = "sglang.srt.memory.experimental.unified_pool"
    prior = sys.modules.get(name)
    w, layout = boot(monkeypatch, flag, mode)
    p = w.pool
    if flag == "1":
        assert p.paging == layout[-1] and p.paging.mem_mode == mode
        assert p.arena.nbytes == p.nbytes
        assert p.snapshot()["unified_pool"]
    else:
        assert type(p) is StatePool and sys.modules.get(name) is prior
    w.create("a", instance="a1")
    if p.published("a") is None:
        p.ensure("a")
    old = p.published("a")
    for layer, x in p.storage.items():
        x[old.slot].flatten().copy_(torch.arange(x[old.slot].numel()) + layer)
    p.ensure("b", source="a")
    b = p.published("b")
    w.begin("a", "t")
    c = w.transaction("a","t").handle
    if flag == "1":
        occupied = set()
        for h in (old, b, c):
            table = p.page_table(h)
            assert len(set(row[0] for row in table)) == (7 if mode=="paged" else 2)
            spans = [p.arena[o//4:(o+n)//4] for _,o,n in table]
            assert torch.equal(torch.cat(spans), torch.cat(
                [x[h.slot].flatten() for x in p.storage.values()]))
            for _,o,n in table:
                assert occupied.isdisjoint(range(o,o+n))
                occupied.update(range(o,o+n))
        assert len(occupied) == p.nbytes
    for x in p.storage.values():
        assert torch.equal(x[c.slot],x[old.slot])
        x[c.slot].add_(17)
        assert torch.equal(x[b.slot],x[old.slot])
    p.pin(old)
    with pytest.raises(SessionError):
        w.publish("a","t")
    p.unpin(old)
    w.publish("a","t")
    assert p.published("a").slot == c.slot and p.free_slots == 0
    w.release_deferred("a")
    if flag == "1":
        with pytest.raises(SessionError):
            p.page_table(old)
    w.begin("a","u")
    w.abort("a","u")
    for x in p.storage.values():
        assert torch.equal(x[c.slot],x[b.slot]+17)
        assert not x[old.slot].count_nonzero()
    assert p.free_slots == 1


@pytest.mark.parametrize("flag,mode", [("yes","extent"), ("1","bad")])
def test_invalid(monkeypatch, flag, mode):
    with pytest.raises(ValueError, match="MEMT_UNIFIED"):
        boot(monkeypatch, flag, mode)
