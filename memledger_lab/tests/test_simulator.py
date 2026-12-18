import pytest

from memledger_lab.calibration.cost_model import CostModel
from memledger_lab.policies import make
from memledger_lab.simulator.engine import SimConfig, simulate
from memledger_lab.workloads.replay import Arrival

MIB = 1024 * 1024
COSTS = CostModel(
    query_base_ms=0.0,
    kv_read_ms_per_token=0.0,
    commit_base_ms=0.0,
    commit_ms_per_token=0.0,
    h2d_ms_per_mib=1.0,
    d2h_ms_per_mib=1.0,
    prefill_base_ms=0.0,
    prefill_ms_per_token=0.01,
)


def arrival(at, session, op="query", tokens=100, tenant=None, turn=0):
    return Arrival(
        at_ms=at,
        tenant=tenant or session.split("#")[0],
        group="quiet",
        session=session,
        wave=0,
        op=op,
        tokens=tokens,
        turn=turn,
    )


def config(**overrides):
    values = dict(
        gpu_slots=2,
        cpu_slots=2,
        kv_tokens=10_000,
        session_bytes=MIB,
        costs=COSTS,
    )
    values.update(overrides)
    return SimConfig(**values)


def test_a_cold_query_pays_prefill_but_no_recovery():
    result = simulate([arrival(0.0, "a#0")], config(), make("lru"))
    (event,) = result.events
    assert event.source == "prefill"
    assert event.service_ms == pytest.approx(1.0)
    assert event.recovery_ms == 0.0


def test_publishing_invalidates_kv_and_the_next_query_re_prefills():
    arrivals = [
        arrival(0.0, "a#0"),
        arrival(10.0, "a#0", op="commit"),
        arrival(20.0, "a#0"),
    ]
    result = simulate(arrivals, config(), make("lru"))
    query, commit, again = result.events
    assert commit.source == "commit"
    assert again.source == "prefill"
    assert again.publish_ms == pytest.approx(1.0), "the publish invalidated its own KV"
    assert again.recovery_ms == 0.0
    assert result.prefills == 2


def test_shadow_kv_turns_the_re_prefill_into_a_hit():
    arrivals = [
        arrival(0.0, "a#0"),
        arrival(10.0, "a#0", op="commit"),
        arrival(20.0, "a#0"),
    ]
    result = simulate(
        arrivals, config(invalidate_kv_on_publish=False), make("lru")
    )
    assert result.events[-1].source == "kv"
    assert result.events[-1].recovery_ms == 0.0
    assert result.prefills == 1


def test_eviction_moves_the_state_to_host_and_costs_a_migration():
    arrivals = [
        arrival(0.0, "a#0"),
        arrival(10.0, "b#0"),
        arrival(20.0, "a#0"),
    ]
    result = simulate(arrivals, config(gpu_slots=1, cpu_slots=1), make("lru"))
    assert result.evictions == 2, "a leaves for b, then b leaves for a"
    assert result.migrations == 1
    back = result.events[-1]
    assert back.recovery_ms == pytest.approx(2.0), "1 ms transfer + 1 ms prefill"
    # Only the first eviction found a free host slot; the second fell off the pool.
    assert result.d2h_ms == pytest.approx(1.0)


def test_a_full_host_pool_makes_the_next_return_a_full_recompute():
    arrivals = [
        arrival(0.0, "a#0"),
        arrival(10.0, "b#0"),
        arrival(20.0, "a#0"),
    ]
    result = simulate(arrivals, config(gpu_slots=1, cpu_slots=0), make("lru"))
    assert result.migrations == 0
    assert result.evictions == 2
    assert result.events[-1].recovery_ms == pytest.approx(1.0)
    assert result.events[-1].source == "prefill"


def test_kv_capacity_evicts_other_sessions_pages():
    arrivals = [arrival(0.0, "a#0", tokens=100), arrival(10.0, "b#0", tokens=100)]
    result = simulate(arrivals, config(kv_tokens=150), make("lru"))
    assert result.kv_evictions == 1
    assert [event.source for event in result.events] == ["prefill", "prefill"]


def test_kv_held_by_a_parked_session_still_occupies_the_budget():
    """State C: memory in DRAM, KV retained. Those pages are not free."""
    arrivals = [arrival(0.0, "a#0", tokens=100), arrival(10.0, "b#0", tokens=100)]
    result = simulate(
        arrivals,
        config(gpu_slots=1, cpu_slots=1, kv_tokens=150, kv_survives_eviction=True),
        make("lru"),
    )
    # a keeps its KV while parked, so b's admission must evict a's pages.
    assert result.kv_evictions == 1


def test_a_session_dropped_from_every_pool_loses_its_kv():
    arrivals = [arrival(0.0, "a#0", tokens=100), arrival(10.0, "b#0", tokens=100)]
    result = simulate(
        arrivals,
        config(gpu_slots=1, cpu_slots=0, kv_tokens=150, kv_survives_eviction=True),
        make("lru"),
    )
    assert result.evictions == 1
    assert result.kv_evictions == 0


def test_slots_are_never_exceeded():
    arrivals = [arrival(float(t), f"s{t}#0") for t in range(5)]
    result = simulate(arrivals, config(gpu_slots=2, cpu_slots=2), make("lru"))
    assert result.evictions == 3
    assert result.config.gpu_slots == 2


def test_unknown_operations_are_rejected():
    with pytest.raises(ValueError, match="Unknown operation"):
        simulate([arrival(0.0, "a#0", op="publish")], config(), make("lru"))


def test_configuration_is_validated():
    with pytest.raises(ValueError, match="gpu_slots"):
        SimConfig(gpu_slots=0)
    with pytest.raises(ValueError, match="session_bytes"):
        SimConfig(session_bytes=0)
    with pytest.raises(ValueError, match="weights"):
        SimConfig(weights={"a": 0.0})
