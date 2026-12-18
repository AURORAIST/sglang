import pytest

from memledger_lab.policies import make
from memledger_lab.simulator.engine import SimConfig, simulate
from memledger_lab.simulator.interference import isolated_recovery, measure, quotas, summary
from memledger_lab.calibration.cost_model import CostModel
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


def arrival(at, tenant, session, op="query", tokens=100):
    return Arrival(at, tenant, "quiet", session, 0, op, tokens, 0)


def mixed_arrivals():
    """Quiet tenant returns last, after three heavy sessions have taken slots."""
    return [
        arrival(0.0, "quiet-00", "quiet-00#0"),
        arrival(10.0, "heavy-00", "heavy-00#0"),
        arrival(20.0, "heavy-00", "heavy-00#1"),
        arrival(30.0, "heavy-00", "heavy-00#2"),
        arrival(40.0, "quiet-00", "quiet-00#0"),
    ]


def run(arrivals, slots=2, weights=None):
    config = SimConfig(
        gpu_slots=slots,
        cpu_slots=8,
        kv_tokens=10_000,
        session_bytes=MIB,
        costs=COSTS,
        weights=weights or {},
    )
    return simulate(arrivals, config, make("lru"))


def test_quotas_split_by_weight_and_never_drop_below_one():
    quota = quotas(6, {"quiet-00": 1.0, "heavy-00": 3.0})
    assert quota == {"quiet-00": 1, "heavy-00": 4}
    crowded = quotas(2, {"a": 1.0, "b": 1.0, "c": 1.0})
    assert all(value >= 1 for value in crowded.values())


def test_an_isolated_tenant_pays_nothing_inside_its_quota():
    arrivals = mixed_arrivals()
    totals, requests = isolated_recovery(arrivals, {"quiet-00": 1, "heavy-00": 3}, migration_ms=1.0)
    assert requests == {"quiet-00": 2, "heavy-00": 3}
    assert totals.get("quiet-00", 0.0) == 0.0


def test_the_counterfactual_charges_a_migration_when_the_quota_is_too_small():
    arrivals = [
        arrival(10.0, "heavy-00", "heavy-00#0"),
        arrival(20.0, "heavy-00", "heavy-00#1"),
        arrival(30.0, "heavy-00", "heavy-00#2"),
        arrival(40.0, "heavy-00", "heavy-00#0"),
    ]
    totals, _ = isolated_recovery(
        arrivals, {"heavy-00": 2}, migration_ms=1.0
    )
    # Three sessions rotate through two slots, so the oldest one is fetched back.
    assert totals["heavy-00"] == pytest.approx(1.0)


def test_interference_is_positive_for_the_crowded_out_tenant():
    rows = measure(
        run(mixed_arrivals()),
        mixed_arrivals(),
        quota={"quiet-00": 1, "heavy-00": 1},
        migration_ms=1.0,
    )
    phi = {row.tenant: row.phi_ms for row in rows}
    assert phi["quiet-00"] > 0, "the quiet tenant was evicted by heavy traffic"
    assert phi["quiet-00"] >= phi["heavy-00"]


def test_a_tenant_that_fits_pays_no_interference():
    arrivals = [arrival(0.0, "quiet-00", "quiet-00#0"), arrival(10.0, "quiet-00", "quiet-00#0")]
    rows = measure(
        run(arrivals, slots=4),
        arrivals,
        quota={"quiet-00": 4},
        migration_ms=1.0,
    )
    assert rows[0].phi_ms == 0.0
    assert summary(rows)["phi_worst"] == "quiet-00"


def test_measure_refuses_a_counterfactual_that_misses_a_tenant():
    arrivals = mixed_arrivals()
    result = run(arrivals)
    with pytest.raises(ValueError, match="quota is missing tenants"):
        # Only the quiet tenant is given a quota; heavy tenants would default.
        measure(result, arrivals, quota={"quiet-00": 1}, migration_ms=1.0)
