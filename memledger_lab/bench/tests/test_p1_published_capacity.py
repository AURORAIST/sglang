"""Compare read-only resource observations to the actual CPU StatePool."""
from types import SimpleNamespace as NS
import pytest
from sglang.srt.memory.runtime.state import StatePool, PublishedCapacityError
from sglang.srt.memory.resource.admission import native_snapshot
from sglang.srt.memory.resource.batch_capacity import sample, check, Phase, memory


def pool():
    return StatePool({0:(3,)}, max_sessions_per_rank=6, max_gpu_published_slots=4,
                     max_inflight_commits_per_rank=2, device="cpu")


def observe(gpu, sid="new", victim=None):
    m=NS(gpu=gpu,host=None,replicas={})
    scheduler=NS(vdq=NS(_session=lambda r:sid),req_to_token_pool=NS())
    adder=NS(page_size=1,cur_rem_tokens=512,rem_mamba_slots=2)
    req=NS(rid=sid, extend_input_len=8)
    details={}
    decision=native_snapshot(m,scheduler,adder,req,False,dict(victim=victim),details=details)
    snapshot=sample(m,1)
    result=check([0],[Phase("restore",1,{0:snapshot},{0:[memory(("tx",),"restore")]})])
    return decision.status,result.status,details


@pytest.mark.parametrize("allocated", range(5))
@pytest.mark.parametrize("budget", range(1,5))
def test_snapshot_agrees_with_allocator(allocated,budget):
    gpu=pool()
    for i in range(allocated):
        gpu.ensure(str(i))
    gpu.set_published_budget(budget)
    before=gpu.snapshot()
    native,phase,details=observe(gpu)
    assert gpu.snapshot()==before
    can_allocate=gpu.has_published_capacity()
    assert native==phase==("fits" if can_allocate else "blocked")
    assert details["free"]["mem"]==max(0,budget-allocated)
    if can_allocate:
        gpu.ensure("new")
    else:
        with pytest.raises(PublishedCapacityError):
            gpu.ensure("new")


def test_budget_shrink_one_victim_and_existing_owner():
    gpu=pool()
    gpu.ensure("a")
    gpu.ensure("b")
    gpu.set_published_budget(1)
    assert observe(gpu,"b")[0]=="fits"
    assert observe(gpu,victim="a")[0]=="blocked"
    gpu.set_published_budget(2)
    assert observe(gpu,victim="a")[0]=="fits"


def test_deferred_old_slot_is_counted_until_return():
    from sglang.srt.memory.runtime.worker_sessions import WorkerSessions
    gpu=pool()
    w=WorkerSessions(gpu)
    w.create("a")
    w.begin("a","tx",base_version=0)
    w.publish("a","tx",current_version=0)
    gpu.set_published_budget(2)
    assert observe(gpu)[:2]==("blocked","blocked")
    w.release_deferred("a")
    assert observe(gpu)[:2]==("fits","fits")
