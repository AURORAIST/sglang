from sglang.srt.memory.ledger.cost import ActionCost


def test_action_cost_accumulates_observed_wall_time():
    cost = ActionCost({"d": 0.01}, alpha=0.2, clip=0.25)
    cost.observe("d", 0.02)
    cost.observe("d", 0.03)

    snapshot = cost.snapshot()
    assert snapshot["observed"]["d"] == 2
    assert snapshot["observed_seconds"]["d"] == 0.05
