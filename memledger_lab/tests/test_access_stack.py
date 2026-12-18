import random

import pytest

from memledger_lab.simulator.access_stack import AccessStack


def reference_order(touched):
    # Most recent first, matching AccessStack.order().
    return list(reversed(touched))


def test_order_and_rank_follow_access_order():
    stack = AccessStack()
    for session in ("a", "b", "c"):
        stack.touch(session)
    assert stack.order() == ["c", "b", "a"]
    assert stack.rank_from_recent("c") == 0
    assert stack.rank_from_recent("a") == 2
    stack.touch("a")
    assert stack.order() == ["a", "c", "b"]
    assert len(stack) == 3


def test_within_implements_an_lru_cut():
    stack = AccessStack()
    for session in ("a", "b", "c"):
        stack.touch(session)
    assert stack.within("c", 1) is True
    assert stack.within("a", 1) is False
    assert stack.within("unknown", 3) is False


def test_remove_shrinks_the_stack():
    stack = AccessStack()
    stack.touch("a")
    stack.touch("b")
    assert stack.remove("a") is True
    assert stack.remove("missing") is False
    assert stack.order() == ["b"]
    assert len(stack) == 1


def test_random_operations_match_a_list():
    rng = random.Random(1211)
    stack = AccessStack()
    touched = []
    for _ in range(400):
        session = f"s{rng.randrange(12)}"
        stack.touch(session)
        touched = [item for item in touched if item != session]
        touched.append(session)
        assert stack.order() == reference_order(touched)
        assert stack.rank_from_recent(session) == 0
        assert stack.recent(0) == session
    assert len(stack) <= 12


def test_priorities_keep_the_tree_shallow():
    stack = AccessStack()
    for index in range(2000):
        stack.touch(f"s{index % 500}")
    # A random treap on 500 nodes stays near 2*log2(500) ~ 18 levels.
    assert stack.depth() < 40


def test_quota_must_be_non_negative():
    stack = AccessStack()
    stack.touch("a")
    with pytest.raises(ValueError, match="quota"):
        stack.within("a", -1)
