from sglang.srt.memory.ledger.cost_fairness import CostFairness
cost_fairness_report = CostFairness.cost_fairness_report


def pair(victim, cost, beneficiaries=()):
    return {
        "victim_tenant": victim,
        "victim_cost_ns": cost,
        "beneficiaries": list(beneficiaries),
    }


def tenant(report, name):
    return next(row for row in report["tenants"] if row["tenant"] == name)


def test_only_harm_is_not_assigned_to_a_beneficiary():
    result = cost_fairness_report(
        [pair("quiet", 2_500)], {"quiet": 0.2}, high_frequency_qps=1.0
    )

    row = tenant(result, "quiet")
    assert row["evictions"] == 1
    assert row["harm_cost_ns"] == 2_500
    assert row["slot_takes"] == 0
    assert row["benefit_cost_ns"] == 0
    assert row["net_benefit_ns"] == -2_500
    assert result["frequency_groups"]["low"]["net_benefit_ns"] == -2_500
    assert result["frequency_groups"]["high"]["tenant_count"] == 0


def test_only_benefit_has_no_invented_eviction_or_harm():
    result = cost_fairness_report(
        [pair("quiet", 2_500, [("busy", 1.0)])],
        {"quiet": 0.2, "busy": 4.0},
        high_frequency_qps=1.0,
    )

    row = tenant(result, "busy")
    assert row["evictions"] == 0
    assert row["harm_cost_ns"] == 0
    assert row["slot_takes"] == 1
    assert row["benefit_cost_ns"] == 2_500
    assert row["net_benefit_ns"] == 2_500


def test_high_frequency_net_harm_transfers_to_low_frequency_benefit():
    pairs = [
        pair("hot", 1_000, [("cold", 1.0)]),
        pair("hot", 500, [("cold", 1.0)]),
        pair("cold", 200, [("hot", 1.0)]),
    ]
    result = cost_fairness_report(
        pairs,
        {"hot": 8.0, "cold": 0.5},
        high_frequency_qps=2.0,
        slo_jain=0.75,
    )

    assert tenant(result, "hot")["net_benefit_ns"] == -1_300
    assert tenant(result, "cold")["net_benefit_ns"] == 1_300
    assert result["frequency_groups"]["high"] == {
        "tenant_count": 1,
        "evictions": 2,
        "harm_cost_ns": 1_500,
        "slot_takes": 1,
        "benefit_cost_ns": 200.0,
        "net_benefit_ns": -1_300.0,
    }
    assert result["frequency_groups"]["low"] == {
        "tenant_count": 1,
        "evictions": 1,
        "harm_cost_ns": 200,
        "slot_takes": 2,
        "benefit_cost_ns": 1_500.0,
        "net_benefit_ns": 1_300.0,
    }
    assert result["fairness_slo_jain"] == 0.75


def test_empty_pairs_and_rates_keep_empty_groups_and_undefined_jain():
    result = cost_fairness_report([])

    assert result["tenants"] == []
    assert result["fairness_slo_jain"] is None
    for group in result["frequency_groups"].values():
        assert group["tenant_count"] == 0
        assert group["evictions"] == group["slot_takes"] == 0
        assert group["harm_cost_ns"] == group["benefit_cost_ns"] == 0
        assert group["net_benefit_ns"] == 0
