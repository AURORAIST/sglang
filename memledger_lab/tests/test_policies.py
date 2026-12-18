import pytest

from memledger_lab.policies import POLICIES, make
from memledger_lab.policies.base import Candidate, PolicyContext


def candidate(session, tenant, last, writes=0.0, reads=0.0):
    return Candidate(
        session=session,
        tenant=tenant,
        group=tenant.split("-")[0],
        last_access=last,
        write_tokens=writes,
        read_tokens=reads,
    )


def context(slots, weights, usage):
    return PolicyContext(now=100.0, gpu_slots=slots, weights=weights, usage=usage)


def test_unknown_policy_names_are_rejected():
    assert set(POLICIES) == {"lru", "economic", "drf", "space-fair"}
    with pytest.raises(ValueError, match="Unknown policy"):
        make("fifo")


def test_lru_takes_the_oldest_access():
    candidates = [candidate("q#0", "quiet-00", 10.0), candidate("h#0", "heavy-00", 50.0)]
    assert make("lru").select(candidates, context(2, {}, {"quiet-00": 1, "heavy-00": 1})) == "q#0"


def test_economic_takes_the_highest_cost_per_read():
    candidates = [
        candidate("paid#0", "quiet-00", 90.0, writes=100.0, reads=1000.0),
        candidate("tax#0", "heavy-00", 10.0, writes=1000.0, reads=10.0),
    ]
    assert make("economic").select(candidates, context(2, {}, {})) == "tax#0"


def test_economic_breaks_ties_by_lru():
    candidates = [
        candidate("old#0", "quiet-00", 10.0, writes=0.0, reads=0.0),
        candidate("new#0", "heavy-00", 50.0, writes=0.0, reads=0.0),
    ]
    assert make("economic").select(candidates, context(2, {}, {})) == "old#0"


def test_drf_evicts_from_the_most_over_represented_tenant():
    candidates = [
        candidate("q#0", "quiet-00", 90.0),
        candidate("h#0", "heavy-00", 10.0),
        candidate("h#1", "heavy-00", 20.0),
    ]
    usage = {"quiet-00": 1, "heavy-00": 3}
    weights = {"quiet-00": 1.0, "heavy-00": 1.0}
    assert make("drf").select(candidates, context(4, weights, usage)) == "h#0"


def test_space_fair_protects_a_tenant_below_its_share():
    candidates = [
        candidate("q#0", "quiet-00", 10.0),
        candidate("h#0", "heavy-00", 90.0),
        candidate("h#1", "heavy-00", 95.0),
    ]
    usage = {"quiet-00": 1, "heavy-00": 3}
    weights = {"quiet-00": 1.0, "heavy-00": 1.0}
    chosen = make("space-fair").select(candidates, context(4, weights, usage))
    assert chosen == "h#0", "the quiet tenant is below its share and must be spared"


def test_space_fair_falls_back_to_lru_when_nobody_is_over():
    candidates = [
        candidate("q#0", "quiet-00", 10.0),
        candidate("h#0", "heavy-00", 90.0),
    ]
    usage = {"quiet-00": 1, "heavy-00": 2}
    weights = {"quiet-00": 1.0, "heavy-00": 1.0}
    assert make("space-fair").select(candidates, context(4, weights, usage)) == "q#0"


def test_every_policy_refuses_an_empty_candidate_set():
    for name in POLICIES:
        with pytest.raises(ValueError, match="no candidates"):
            make(name).select([], context(2, {}, {}))
