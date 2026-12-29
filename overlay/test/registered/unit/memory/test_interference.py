"""The online interference replay and the recency stack it is built on.

The report defines per-tenant interference as

    phi_i = max(0, C_i^actual - C_i^isolated) / N_i

where ``C`` is recovery cost only. These tests pin the two halves that make the
online number trustworthy: the counterfactual cut (a session outside the
tenant's LRU quota would have paid a restore even alone) and the refusal to
report a value when the two sides do not cover the same requests.
"""

from __future__ import annotations

import pytest

from sglang.srt.memory.ledger.access_stack import AccessStack
from sglang.srt.memory.ledger.interference import OnlineInterference, Interference
quotas = Interference.quotas


def test_access_stack_ranks_the_most_recent_access_first():
    stack = AccessStack()
    for session in ("old", "mid", "new"):
        stack.touch(session)
    assert len(stack) == 3
    assert "old" in stack
    assert stack.within("new", 1)
    assert not stack.within("mid", 1)
    assert not stack.within("old", 2)
    assert stack.within("old", 3)


def test_touching_an_existing_session_moves_it_to_the_front():
    stack = AccessStack()
    for session in ("a", "b", "c"):
        stack.touch(session)
    stack.touch("a")
    assert len(stack) == 3
    assert stack.within("a", 1)
    assert stack.within("c", 2)
    assert not stack.within("b", 2)
    assert stack.within("b", 3)


def test_an_unknown_session_is_never_inside_the_quota():
    stack = AccessStack()
    assert not stack.within("missing", 0)
    assert not stack.within("missing", 4)
    with pytest.raises(ValueError, match="non-negative"):
        stack.within("missing", -1)


def test_quotas_split_slots_by_weight_with_a_one_slot_floor():
    assert quotas(4, {"a": 1.0, "b": 1.0}, ["a", "b"]) == {"a": 2, "b": 2}
    assert quotas(4, {"a": 3.0, "b": 1.0}, ["a", "b"]) == {"a": 3, "b": 1}
    # The floor is what keeps a quiet tenant visible at all: two tenants cannot
    # both get a slot out of one, so the pool is reported over-subscribed rather
    # than silently dropping a tenant from the counterfactual.
    assert quotas(1, {"a": 1.0, "b": 1.0}, ["a", "b"]) == {"a": 1, "b": 1}
    assert quotas(1, {}, []) == {}
    with pytest.raises(ValueError, match="positive"):
        quotas(0, {"a": 1.0}, ["a"])


def _query(interference, rid, session, at_ns, tenant="acme", instance="i1"):
    interference.record_access(
        rid,
        session,
        tenant,
        "query",
        instance,
        at_ns,
        migration_ms=30.0,
    )


def test_interference_prices_only_the_misses_the_tenant_would_not_have_paid():
    interference = OnlineInterference()
    # One slot for one tenant: the second session pushed the first one out even
    # with the GPU to itself, so that access is not interference.
    _query(interference, "memt|s1|query|q1", "s1", 10)
    _query(interference, "memt|s2|query|q2", "s2", 20)
    _query(interference, "memt|s1|query|q3", "s1", 30)
    interference.record_recovery("memt|s1|query|q3", "i1", "m1", 0.5)

    snapshot = interference.snapshot(gpu_slots=1, weights={"acme": 1.0})

    assert snapshot["status"] == "ok"
    assert snapshot["quota"] == {"acme": 1}
    row = snapshot["tenants"]["acme"]
    assert row["requests"] == 3
    assert row["recovered_queries"] == 1
    assert row["actual_recovery_ms"] == pytest.approx(500.0)
    assert row["isolated_recovery_ms"] == pytest.approx(30.0)
    assert row["phi_ms"] == pytest.approx((500.0 - 30.0) / 3)
    assert snapshot["phi_mean_ms"] == pytest.approx((500.0 - 30.0) / 3)
    assert snapshot["phi_worst"] == "acme"


def test_interference_is_zero_when_the_tenant_stays_inside_its_quota():
    interference = OnlineInterference()
    _query(interference, "memt|s1|query|q1", "s1", 10)
    _query(interference, "memt|s1|query|q2", "s1", 20)

    snapshot = interference.snapshot(gpu_slots=4, weights={"acme": 1.0})

    row = snapshot["tenants"]["acme"]
    assert row["isolated_recovery_ms"] == 0.0
    assert row["phi_ms"] == 0.0
    assert snapshot["status"] == "ok"


def test_interference_is_a_floor_because_a_tenant_can_beat_the_counterfactual():
    interference = OnlineInterference()
    _query(interference, "memt|s1|query|q1", "s1", 10)
    _query(interference, "memt|s2|query|q2", "s2", 20)
    _query(interference, "memt|s1|query|q3", "s1", 30)
    interference.record_recovery("memt|s1|query|q3", "i1", "m1", 0.005)

    row = interference.snapshot(gpu_slots=1, weights={"acme": 1.0})["tenants"][
        "acme"
    ]

    assert row["actual_recovery_ms"] == pytest.approx(5.0)
    assert row["isolated_recovery_ms"] == pytest.approx(30.0)
    assert row["phi_ms"] == 0.0


def test_a_recovery_without_its_access_makes_the_snapshot_partial():
    interference = OnlineInterference()
    _query(interference, "memt|s1|query|q1", "s1", 10)
    interference.record_recovery("memt|s1|query|unknown", "i1", "m1", 0.25)

    snapshot = interference.snapshot(gpu_slots=2, weights={"acme": 1.0})

    assert snapshot["status"] == "partial"
    assert snapshot["pending_recoveries"] == 1
    assert snapshot["tenants"]["acme"]["phi_ms"] is None
    assert snapshot["phi_mean_ms"] is None


def test_an_access_without_a_timestamp_is_counted_as_dropped():
    interference = OnlineInterference()
    interference.record_access(
        "memt|s1|query|q1", "s1", "acme", "query", "i1", None, migration_ms=30.0
    )

    snapshot = interference.snapshot(gpu_slots=2, weights={"acme": 1.0})

    assert snapshot["dropped_accesses"] == 1
    assert snapshot["status"] == "partial"
    assert snapshot["events"] == 0
    assert snapshot["phi_max_ms"] is None


def test_commits_share_the_recency_stack_but_are_not_requests():
    interference = OnlineInterference()
    interference.record_access(
        "memt|s1|commit:12|n1", "s1", "acme", "commit", "i1", 10, migration_ms=30.0
    )
    _query(interference, "memt|s2|query|q1", "s2", 20)
    _query(interference, "memt|s1|query|q2", "s1", 30)

    snapshot = interference.snapshot(gpu_slots=1, weights={"acme": 1.0})

    row = snapshot["tenants"]["acme"]
    # The commit took the tenant's only slot, so the return to ``s1`` arrived
    # outside the quota; only the queries count as requests.
    assert row["requests"] == 2
    assert row["isolated_recovery_ms"] == pytest.approx(30.0)
    assert row["phi_ms"] == pytest.approx(0.0)


def test_capacity_is_unavailable_rather_than_guessed():
    interference = OnlineInterference()
    _query(interference, "memt|s1|query|q1", "s1", 10)

    snapshot = interference.snapshot(gpu_slots=None, weights={"acme": 1.0})

    assert snapshot["status"] == "unavailable"
    assert snapshot["reason"]
    assert snapshot["tenants"] == {}
    assert snapshot["phi_mean_ms"] is None


def test_weights_cover_tenants_the_policy_has_never_seen():
    interference = OnlineInterference()
    _query(interference, "memt|s1|query|q1", "s1", 10, tenant="acme")
    _query(interference, "memt|s2|query|q2", "s2", 20, tenant="beta")

    snapshot = interference.snapshot(
        gpu_slots=4, weights={"acme": 3.0, "beta": 1.0}
    )

    assert snapshot["quota"] == {"acme": 3, "beta": 1}
    assert set(snapshot["tenants"]) == {"acme", "beta"}


def test_the_registry_links_a_restore_to_the_request_that_paid_for_it():
    from sglang.srt.memory.ledger.stats import MemoryStatsRegistry

    registry = MemoryStatsRegistry(ledger=False)
    registry.bind("s1", "acme", "i1")
    registry.record_query(
        "s1", tokens_read=4, prompt_tokens=4, nonce="q1", instance="i1", at_ns=10
    )
    registry.record_query(
        "s1", tokens_read=4, prompt_tokens=4, nonce="q2", instance="i1", at_ns=20
    )
    # The restore that ran for the second query carries that request's id, so
    # its transfer duration is the actual recovery of that request.
    registry.record_migration(
        "s1",
        "m1",
        "restore",
        {"bytes": 1024, "duration": 0.25},
        request_id="memt|s1|query|q2",
    )

    snapshot = registry.interference.snapshot(gpu_slots=1, weights={"acme": 1.0})

    row = snapshot["tenants"]["acme"]
    assert row["requests"] == 2
    assert row["recovered_queries"] == 1
    assert row["actual_recovery_ms"] == pytest.approx(250.0)
    assert row["isolated_recovery_ms"] == 0.0
    assert row["phi_ms"] == pytest.approx(125.0)
    assert snapshot["status"] == "ok"
