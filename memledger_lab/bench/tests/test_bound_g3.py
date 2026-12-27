import pytest
from sglang.srt.memory.scheduler.release_bound import first_token_floor


def floor(**kw):
    return first_token_floor(**dict(dict(observed=.100,released=.080,service=.03001,
        free=0,need=1,remaining=[5,2,7],step=.01201,nonpreemptive=True,synchronous=True),**kw))


@pytest.mark.parametrize("k,expected", [(0,0),(1,2),(2,5),(3,7)])
def test_shared_rounds(k, expected):
    assert floor(need=k)==pytest.approx(.020+.03001+expected*.01201)
    assert floor(need=k+1,free=1)==floor(need=k)


@pytest.mark.parametrize("change",[
    dict(nonpreemptive=False),dict(synchronous=False),dict(need=4),dict(remaining=None),
    dict(remaining=[1,0]),dict(remaining=[False]),dict(step=-1),dict(observed=.07),
    dict(service=float('nan')),dict(free=-1)])
def test_unproven(change):
    assert floor(**change) is None
