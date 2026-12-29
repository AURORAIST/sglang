"""CPU contracts for the isolated tail policy."""
import pytest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

# Load the main overlay directly, without importing a deployment's GPU runtime.
_source = Path(__file__).resolve().parents[3] / "overlay/python/sglang/srt/memory/scheduler/terminal_delivery.py"
_spec = spec_from_file_location("terminal_delivery", _source)
_policy = module_from_spec(_spec)
_spec.loader.exec_module(_policy)
TerminalDelivery = _policy.TerminalDelivery


def test_separate_status_persists_until_false():
    t=TerminalDelivery()
    t.inline_retirement=True
    t.progress('s','v','q',1,False,1,2)
    t.progress('s','v','q',2,True,3,4)
    env=dict(session="s",instance="v",request_id="q",action="fence",outcome="completed")
    t.control_done(env,{},5)
    assert t.pending["s"][-1]["status"] is None
    for inflight in (True,None,0):
        t.control_done(dict(env,action="status"),{"kv":{"inflight":inflight}},6)
        assert "s" in t.pending
    t.control_done(dict(env,action="status"),{"kv":{"inflight":False}},8)
    assert not t.pending and t.counts["inline_retirement"]==0


def pending():
    tracker = TerminalDelivery(cap_ms=1)
    tracker.progress("s", "v", "memt|s|query|1", 1, False, 1, 2)
    tracker.progress("s", "v", "memt|s|query|1", 2, True, 3, 4)
    return tracker


def test_wrong_instance_and_expiration_do_not_release():
    tracker = pending()
    tracker.control_done(dict(session="s", instance="old", action="fence",
                              request_id="memt|s|query|1", outcome="completed"), {}, 5)
    assert not tracker.defer_prefill(1000004, queued=True, has_continuation=False, has_decode=True)
    assert tracker.pending["s"][2]["fence"] is None
    assert not tracker.counts["confirmed"]


def test_observation_mode_does_not_defer():
    tracker = pending()
    tracker.enabled = False
    assert not tracker.defer_prefill(5, queued=True, has_continuation=False, has_decode=True)
    assert tracker.pending["s"][2]["yields"] == 0
    tracker.cancel("memt|s|query|1")
    assert not tracker.pending


def test_inline_confirmation_requires_matching_identity():
    tracker = pending()
    tracker.inline_retirement = True
    env = dict(session="s", instance="v", action="fence",
               request_id="memt|s|query|1", outcome="completed")
    tracker.control_done(env, {"native_retirement": dict(env, kv={"inflight": False})}, 5)
    tracker.control_done(env, {}, 6)
    assert not tracker.pending and tracker.counts["confirmed"] == 1
