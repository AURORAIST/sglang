"""Contracts for the preview entry on the real VDQ planner."""
from test_service223 import policy, req


def preview(p, heads, live=(), selected=(), after_extend=False):
    return p.planner.preview_tail(heads, live, selected, 1., allow_decode=True,
                                  last_forward_was_extend=after_extend)


def test_preview_is_opt_in_and_leaves_planner_unchanged():
    p = policy()
    a, b = req("A#0"), req("B#0")
    p.arrival.update({a.rid: .92, b.rid: .99})
    heads = p.planner._heads([a, b], [], [], set(), 1.)
    before = (dict(p.planner.counters), dict(p.planner.last_score),
              dict(p.planner.pending), dict(p.planner.missed), p.params.objective)
    winner, score = preview(p, heads)
    assert winner.req is a and score["order"] == "pack"
    assert before == (dict(p.planner.counters), dict(p.planner.last_score),
                      dict(p.planner.pending), dict(p.planner.missed), p.params.objective)


def test_empty_and_locked_prefix():
    p = policy()
    assert preview(p, [])[1]["order"] == "no_candidate"
    a, b, c = req("A#0"), req("B#0"), req("C#0")
    heads = p.planner._heads([a], [b], [c], set(), 1.)
    assert preview(p, heads, [b], [c], True)[1]["order"] == "pack"


def test_decode_turn_protected():
    p = policy()
    a, b = req("A#0"), req("B#0")
    heads = p.planner._heads([a], [b], [], set(), 1.)
    winner, score = preview(p, heads, [b], after_extend=True)
    assert winner is None and score["order"] == "advance_stream"


def test_commit_preview_uses_merged_span_without_mutating_request():
    from sglang.srt.memory.scheduler.execution_window import ExecutionWindow
    p = policy()
    item = req("A#0", 1786, commit=True)
    item.chunk_tokens_limit = 128
    heads = p.planner._heads([item], [], [], set(), 1.)
    _, score = p.planner.preview_tail(
        heads, [], [], 1., allow_decode=True, last_forward_was_extend=False,
        execution_window=ExecutionWindow(commit=512), merged_writes={item.rid},
        page=1, capacity=8192)
    assert score["window"]["before_preview_tokens"] == 128
    assert score["window"]["proposed_tokens"] == 512
    assert item.chunk_tokens_limit == 128


def test_query_preview_uses_read_only_prefix():
    p = policy()
    item = req("A#0", 120)
    heads = p.planner._heads([item], [], [], set(), 1.)
    _, score = p.planner.preview_tail(heads, [], [], 1., allow_decode=True,
        last_forward_was_extend=False, preview_prefix=lambda r: 80)
    assert score["window"]["proposed_tokens"] == 40
    assert p.action_tokens(item) == 120
