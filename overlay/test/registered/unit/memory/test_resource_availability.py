"""CPU-only /memt/stats availability contract."""
from types import SimpleNamespace as NS

import pytest

from sglang.srt.memory.resource.adapters import Adapters
pool_view = Adapters.pool_view


def view(a):
    scheduler = NS(token_to_kv_pool_allocator=a, token_to_kv_pool=NS(nbytes=80),
                   req_to_token_pool=NS(mamba_allocator=a))
    return pool_view(NS(gpu=NS(nbytes=8, max_published=1, max_commits=0,
                               _allocated={})), scheduler=scheduler)


def failed():
    raise RuntimeError("counter unavailable")


@pytest.mark.parametrize("reader", [None, failed, lambda: None, lambda: False,
                                    lambda: -1, lambda: 2.5, lambda: "0"])
def test_unknown_never_implies_full(reader):
    a = NS(size=8)
    if reader is not None:
        a.available_size = reader
    pools = view(a)
    for key, unit in (("kv", "tokens"), ("mamba", "slots")):
        assert pools[key]["availability"] == "unknown"
        assert pools[key]["available_" + unit] is None
        assert pools[key]["used_" + unit] is None
    assert pools["kv"]["used_bytes"] is None
    assert pools["kv"]["capacity_bytes"] == 80


@pytest.mark.parametrize("n,status", [(0,"exhausted"), (3,"available")])
def test_known(n, status):
    pools = view(NS(size=8, available_size=lambda: n))
    assert pools["kv"]["availability"] == pools["mamba"]["availability"] == status
    assert pools["kv"]["used_bytes"] == (8-n)*10
    assert pools["mamba"]["physical_used_slots"] == 8-n


@pytest.mark.parametrize("reader,n", [(failed,None), (lambda: None,None), (lambda: 2,2)])
def test_distinct_budgets(reader, n):
    m = view(NS(size=8, available_size=lambda: 5, schedulable_available_size=reader))["mamba"]
    assert m["physical_free_slots"] == 5 and m["physical_used_slots"] == 3
    assert m["schedulable_slots"] == m["available_slots"] == n
    assert m["available_source"] == "schedulable_available_size"
    assert m["availability"] == ("unknown" if n is None else "available")
