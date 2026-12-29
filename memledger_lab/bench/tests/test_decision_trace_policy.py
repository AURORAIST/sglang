"""CPU contracts for optional tracing on the production planner."""
import pytest
from test_service223 import policy, req, run


class Adder:
    def __init__(self):
        self.can_run_list = []

    def add_one_req(self, item, *, admit=True, fail=False):
        if fail:
            raise RuntimeError("native")
        if admit:
            self.can_run_list.append(item)
        return "stop"


def test_break_before_generator_resumes():
    p = policy()
    trace = p.planner.configure_decision_trace(run_id="cpu/worker")
    a = Adder()
    it = p.planner.candidates([req("A#0"), req("B#0")], [], a)
    item = next(it)
    assert trace.submit(a, item) == "stop"
    it.close()
    trace.finish()
    p.planner.dispatch(a.can_run_list)
    trace.dispatch(a.can_run_list, 17, False)
    rows = trace.drain()
    assert [r["kind"] for r in rows] == ["decision", "proposal", "submitted", "native_result", "dispatch"]
    assert rows[-2]["accepted"] is True
    assert rows[-1]["members"] == ((item.rid, rows[0]["decision_id"]),)
    assert rows[-1]["batch_id"] == 17 and not trace.drain()


def test_rejection_and_not_submitted_are_distinct():
    p = policy()
    trace = p.planner.configure_decision_trace(run_id="cpu")
    a = Adder()
    it = p.planner.candidates([req("A#0"), req("B#0")], [], a)
    trace.submit(a, next(it), admit=False)
    next(it)
    trace.finish()
    rows = trace.drain()
    assert rows[3]["accepted"] is False
    assert rows[-1]["kind"] == "not_submitted"
    assert rows[3]["decision_id"] != rows[-1]["decision_id"]


def test_exception_and_bounded_storage():
    p = policy()
    trace = p.planner.configure_decision_trace(run_id="cpu", capacity=2)
    a = Adder()
    it = p.planner.candidates([req("A#0")], [], a)
    with pytest.raises(RuntimeError, match="native"):
        trace.submit(a, next(it), fail=True)
    trace.finish()
    rows = trace.drain()
    assert trace.dropped == 2 and rows[-1]["accepted"] is None
    assert rows[-1]["kind"] == "native_error"


def test_trace_does_not_change_nomination():
    p, other = policy(), policy()
    assert p.planner.decision_trace is None
    other.planner.configure_decision_trace(run_id="cpu")
    def choose(scheduler):
        return run(scheduler, [req("A#0"), req("B#0")])
    assert choose(p) == choose(other)
    assert other.planner.configure_decision_trace() is None
