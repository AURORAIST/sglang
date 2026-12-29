from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

from test_service223 import policy, req
from sglang.srt.memory.resource.admission import (
    _preview_candidate, assess_snapshot, competing_snapshot, observe,
)


def test_read_only_capacity_observation():
    p = policy()
    trace = p.planner.configure_decision_trace(run_id="cpu")
    item = req("A#0", 16)
    item.full_untruncated_fill_ids = list(item.origin_input_ids)
    item.prefix_indices = range(4)
    it = p.planner.candidates([item], [], NS(can_run_list=[]))
    assert next(it) is item
    gpu = NS(max_published=21, max_commits=2, sessions={}, _allocated={},
             published=lambda sid: None,
             snapshot=lambda: dict(published_allocated=3, candidate_allocated=1, free_slots=19))
    manager = NS(gpu=gpu, host=None, replicas={})
    scheduler = NS(vdq=p, memory=NS(runtime=NS(worker_sessions=NS(residency=manager))),
                   req_to_token_pool=NS())
    adder = NS(page_size=1, cur_rem_tokens=100, rem_mamba_slots=4)
    trace.before_match(item)
    before = dict(p.planner.counters)
    observe(scheduler, adder, item, trace=trace, count=False)
    rows = trace.drain()
    assert rows[-2]["input_tokens"] == 16
    record = rows[-1]
    assert record["status"] == "fits"
    assert record["resources"]["free"]["mem"] == 18
    assert record["resources"]["free"]["candidate"] == 1
    assert record["resources"]["need"]["kv_tokens"] == 12
    assert before == dict(p.planner.counters)
    assert adder.cur_rem_tokens == 100


def test_missing_pool_is_unknown():
    p = policy()
    trace = p.planner.configure_decision_trace(run_id="cpu")
    item = req("A#0")
    it = p.planner.candidates([item], [], NS(can_run_list=[]))
    next(it)
    observe(NS(vdq=p), NS(), item, trace=trace, count=False)
    result = trace.drain()[-1]
    assert result["status"] == "unknown"
    assert result["unknown"] == ("snapshot",)
    assert not result["blocked"]
    assert "AttributeError" in result["resources"]["error"]
    assert "memory" in result["resources"]["error"]


def test_preview_is_read_only_and_keeps_remaining_separate_from_first_span():
    p = policy()
    item = req("A#0", 16)
    item.full_untruncated_fill_ids = []
    item.prefix_indices = []
    item.chunk_tokens_limit = 5
    p.planner.preview_prefix = lambda request: 4
    head = NS(req=item, commit=False)
    adder = NS(cur_rem_tokens=100, can_run_list=[])
    candidate = dict(input_tokens=16, extend_tokens=0)
    before = deepcopy((vars(item), vars(adder), p.planner.counters, p.ledger.value))
    _preview_candidate(NS(vdq=p), adder, head, candidate)
    assert candidate["raw_extend_tokens"] == 0
    assert candidate["extend_tokens"] == 12
    assert candidate["first_span"] == 5
    assert candidate["needs_continuation"] is True
    assert candidate["demand_source"] == "streaming_prefix"
    assert candidate["native_reservation"] is None
    assert (vars(item), vars(adder), p.planner.counters, p.ledger.value) == before


@pytest.mark.parametrize("prefix, span", [
    (None, 5), (-1, 5), (4, 0), (4, 13), (16, 1), (True, 5), (4, True),
])
def test_invalid_prefix_or_span_does_not_turn_unmatched_work_into_a_fit(prefix, span):
    item = req("A#0", 16)
    head = NS(req=item, commit=False)
    planner = NS(proposed_work=lambda h, batch: dict(prefix_preview=prefix, member_tokens=span))
    candidate = dict(input_tokens=16, extend_tokens=0)
    _preview_candidate(NS(vdq=NS(planner=planner)), NS(), head, candidate)
    assert candidate["demand_source"] == "unknown"
    assert all(candidate[k] is None for k in
               ("extend_tokens", "first_span", "native_reservation", "needs_continuation"))
    result = assess_snapshot({"page": 1}, candidate)
    assert result.status == "unknown" and result.unknown == ("unmatched_work",)


def test_failed_prefix_preview_is_reported_without_overriding_other_candidates():
    p = policy()
    first, second = req("A#0", 16), req("B#0", 16)
    def preview(item):
        if item is first:
            raise ValueError("prefix unavailable")
        return 4
    p.planner.preview_prefix = preview
    heads = [NS(req=item, tenant=item.sid[0], session=item.sid, commit=False, victim=None)
             for item in (first, second)]
    gpu = NS(max_published=4, max_commits=2, sessions={}, _allocated={},
             published=lambda sid: None,
             snapshot=lambda: dict(published_allocated=2, candidate_allocated=0, free_slots=4))
    manager = NS(gpu=gpu, host=None, replicas={})
    scheduler = NS(vdq=p, memory=NS(runtime=NS(worker_sessions=NS(residency=manager))),
                   req_to_token_pool=NS())
    adder = NS(page_size=1, cur_rem_tokens=100)
    snapshot = competing_snapshot(scheduler, adder, heads)
    bad, good = snapshot["candidates"]
    assert bad["preview_error"] == "ValueError"
    assert bad["extend_tokens"] is None and bad["demand_source"] == "unknown"
    assert assess_snapshot(snapshot["common"], bad).status == "unknown"
    assert good["first_span"] == good["extend_tokens"] == 12
    assert assess_snapshot(snapshot["common"], good).status == "fits"
    assert adder.cur_rem_tokens == 100 and not gpu._allocated
