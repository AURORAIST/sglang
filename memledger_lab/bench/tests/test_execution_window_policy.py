"""CPU contracts for the isolated tail policy."""
from types import SimpleNamespace
import pytest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

# Load the main overlay directly, without importing a deployment's GPU runtime.
_source = Path(__file__).resolve().parents[3] / "overlay/python/sglang/srt/memory/scheduler/execution_window.py"
_spec = spec_from_file_location("execution_window", _source)
_policy = module_from_spec(_spec)
_spec.loader.exec_module(_policy)
ExecutionWindow = _policy.ExecutionWindow
WindowCostError = _policy.WindowCostError
tail_window = _policy.tail_window


@pytest.mark.parametrize("key,value", [("query",0),("query",True),("query",513),("commit",-1),("commit",12.0)])
def test_invalid_quantum(key,value):
    with pytest.raises(ValueError):
        ExecutionWindow(**{key:value})


def test_native_quantum_safety():
    w=ExecutionWindow()
    for n in range(1,8193):
        def bound(write=False,existing=None,merged=False,page=1,capacity=8192):
            return w.bound(write=write,merged=merged,existing=existing,remaining=n,
                           page=page,step_capacity=capacity)
        assert bound(True,128,True) == (128 if n<=256 else w.commit)
        assert bound(True,128,False)==128 and bound(True,64,True)==64
        assert bound(True,128,True,capacity=256)==128
        assert bound(existing=64)==64 and bound(page=256) is None
        q=bound()
        if n<=w.query:
            assert q is None
        else:
            assert 0<q<=w.query and q%128==0 and (n+q-1)//q==(n+w.query-1)//w.query


def test_only_native_pressure_can_reclaim():
    strict=ExecutionWindow(pressure_only=True,shared_only=True)
    for reason in (None,"decode_first","advance_stream","request_limit","other"):
        assert not strict.allow_reclaim(reason)
    for reason in ("request_rows","no_token"):
        assert strict.allow_reclaim(reason)
    with pytest.raises(ValueError):
        ExecutionWindow(pressure_only=1)


def test_prepare_guard_never_uses_stale_or_queued_work():
    window=ExecutionWindow(prepare_guard=True)
    ready={"a":1.0}
    records={"a":SimpleNamespace(request=SimpleNamespace(operation="query"))}
    assert window.preparing(ready,records,[],1.001)==("a",1.0)
    assert window.preparing(ready,records,[],1.005) is None
    assert window.preparing(ready,records,[],.999) is None
    assert window.preparing(ready,{},[],1.001) is None
    assert window.preparing(ready,records,[SimpleNamespace(rid="a")],1.001) is None
    assert ExecutionWindow().preparing(ready,records,[],1.001) is None
    records["a"].request.operation="commit"
    assert window.preparing(ready,records,[],1.001) is None


def test_no_split_without_a_decoding_peer():
    shared=ExecutionWindow(pressure_only=True,shared_only=True)
    args=dict(write=False,merged=False,existing=None,remaining=4097,page=1,step_capacity=8192)
    assert shared.bound(**args) is None
    assert shared.bound(**args,decoding=True)==1408
    assert shared.bound(**{**args,"write":True,"merged":True,"existing":128})==512



def test_missing_deferred_quote_cannot_win():
    with pytest.raises(WindowCostError):
        tail_window(5, [2], 4, 1, selected=2)


def test_score_keeps_deferred_work():
    first, second = tail_window(5, [2], 4, 1, selected=2, deferred=3)
    assert first[1] == (9, 7)
    assert second[1] == (11, 5)
