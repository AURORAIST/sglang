from types import SimpleNamespace as NS

import pytest
import torch

from sglang.srt.memory.params import Params
from sglang.srt.memory.planning import Forecast, Planning
validate_plan = Planning.validate_plan
collect_pages = Planning.collect_pages
from sglang.srt.memory.scheduler.vdq import VdqScheduler
from sglang.srt.memory.adapters import Adapters
batch_action = Adapters.batch_action
from sglang.srt.memory.runtime.control import WorkerControl
from sglang.srt.memory.protocol import SessionError


def policy():
    return VdqScheduler(Params(cost_aware=True, multi_version=True, physical_kv=True),
                        lambda r:r.session_id, lambda s:s.split(".")[0],
                        lambda b:batch_action(b,False),commit_of=lambda r:r.commit)


def request(s, row=None, n=0):
    return NS(rid=s, session_id=s, output_ids=[], origin_input_ids=[1],
              req_pool_idx=row, kv=NS(kv_allocated_len=n), commit=False)


def test_backward_across_three_versions():
    p = policy()
    p.set_clock(1.)
    a,b = request("A"),request("B")
    p.arrival.update(A=1.,B=.98)
    rows = validate_plan([[4,10,2,12,120],[5,10,2,12,220],[6,10,1,0,230]])
    p.forecasts["A"] = rows,"query",None
    # Last query's TTFT constrains both preceding updates.
    assert p.chain_start(a,1.) == pytest.approx(1.230 - .03*3 - .012*2 - .05*2)
    queue=[b,a]
    p.order(queue)
    assert queue[0] is a
    a.output_ids.extend([1,2])
    assert p.chain_start(a,1.) == pytest.approx(1.230 - .03*2 - .012 - .05*2)
    p.actions.observe("cp",.06)
    assert p.chain_start(a,1.) < 1.230 - .03*2 - .012 - .05*2
    a.commit=True
    p.forecasts["A"]=rows,"commit","tx"
    assert p.chain_start(a,1.) == pytest.approx(
        1.230 - .03*2 - .012 - 2*(.03+p.actions.predict("cp")))


@pytest.mark.parametrize("rows",[[],[[0,2,1,0,10],[1,1,1,0,20]],
                                 [[1,1,1,2,5],[3,2,1,0,8]],[[0,1,True,1,5]],
                                 [[i,1,1,1,1] for i in range(9)]])
def test_invalid_versions(rows):
    with pytest.raises(ValueError):
        validate_plan(rows)


def test_pages_shared_alias_and_release():
    p=policy()
    a,b = request("A.1",0,5),request("B.1",1,4)
    cache=NS(slots={"A.1":request("A.1",0,8)},
             commit_slots={"A.2":request("A.2",2,2)},
             shadow_slots={"B.2":request("B.2",3,1)})
    table=torch.tensor([[4,5,6,7,8,0,0,0],[4,5,6,7,0,0,0,0],
                        [8,9,0,0,0,0,0,0],[12,0,0,0,0,0,0,0]])
    sched=NS(req_to_token_pool=NS(req_to_token=table),
             token_to_kv_pool_allocator=NS(page_size=4),
             memory=NS(_streaming_cache=lambda:cache))
    def sample(now,*reqs):
        p.pages.update(*collect_pages(sched,reqs,p),now,p)
    sample(1,a,b)
    assert p.pages.current == {"A":1.5,"B":1.5}
    assert p.pages.shared == 1
    cache.slots.clear()
    cache.shadow_slots.clear()
    sample(2)
    assert p.pages.current == {"A":1}
    cache.commit_slots.clear()
    sample(3)
    assert p.pages.seconds == {"A":2.5,"B":1.5}
    assert p.pages.total == 4 and not p.pages.current
    sample(4,b)
    assert p.pages.current == {"B":1}
    assert p.pages.total == 4


def test_no_logical_double_charge():
    p=policy()
    p.set_clock(1.)
    r=request("A")
    p.on_batch(NS(reqs=[r],forward_mode=NS(is_extend=lambda:False)),.02)
    assert p.ledger.value["A"] == pytest.approx(.02)
    p.pages.update({1:{"A"}},4,1,p)
    p.pages.update({},4,2,p)
    assert p.ledger.value["A"] == pytest.approx(.02*2**(-.5)+.5*4/191)



def test_fence_and_abort():
    p=policy()
    worker=WorkerControl.__new__(WorkerControl)
    worker.sessions=NS(pending_kv_reopen={})
    worker.scheduler=NS(vdq=p,memory=NS(published={"A":1}))
    worker._account=lambda *args:None
    worker._prepare=worker._abort=worker._publish=lambda e: {}
    rows=[[1,3,1,2,120],[2,2,1,0,160]]
    e=dict(action="prepare", session="A", request_id="memt|A|commit:2|n",
           vdq_plan=rows,transaction="tx")
    worker.dispatch(e)
    assert p.forecasts["A"]==(rows,"commit","tx")
    worker.dispatch(dict(e,vdq_plan=None))
    assert "A" in p.forecasts
    worker.dispatch(dict(action="abort",session="A"))
    assert not p.forecasts
    worker.dispatch(e)
    worker.dispatch(dict(action="publish",session="A"))
    assert not p.forecasts
    worker.scheduler.memory.published["A"]=2
    with pytest.raises(SessionError):
        worker.dispatch(e)
    assert not p.forecasts
