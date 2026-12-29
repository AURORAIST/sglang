import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1] / "bench" / "python"
sys.path.insert(0, str(BENCH))

from report import Plots
FAIRNESS_FIELD = Plots.FAIRNESS_FIELD
dominated = Plots.dominated
from report import Report
action_seconds = Report.action_seconds
fairness_metrics = Report.fairness_metrics
interference_metrics = Report.interference_metrics
slo_metrics = Report.slo_metrics


def query(tenant, *, ok=True, ttft=80.0, wait=20.0, gaps=None):
    return {
        "op": "query",
        "tenant": tenant,
        "ok": ok,
        "skipped": False,
        "ttft_ms": ttft if ok else None,
        "admission_wait_ms": wait if ok else None,
        "gaps_ms": gaps or [],
    }


def timed(tenant, group, *, due, start, ttft, wait=0.0, wave=0):
    return {
        "op": "query",
        "tenant": tenant,
        "group": group,
        "wave": wave,
        "at_ms": due,
        "start_ms": start,
        "ttft_ms": ttft,
        "admission_wait_ms": wait,
        "gaps_ms": [],
        "ok": True,
    }


def test_slo_counts_failures_as_misses_and_uses_end_to_end_ttft():
    rows = [
        query("a", gaps=[10.0, 20.0]),
        query("a", ttft=110.0, wait=20.0),
        query("a", ok=False),
    ]
    result = slo_metrics(rows, 10.0, 120.0, 55.0)
    assert result["slo_queries"] == 3
    assert result["slo_attaining_queries"] == 1
    assert result["slo_attainment_rate"] == 0.3333
    assert result["slo_goodput_qps"] == 0.1


def test_slo_uses_each_requests_p95_gap():
    rows = [query("a", gaps=[10.0] * 19 + [100.0])]
    strict = slo_metrics(rows, 1.0, 120.0, 55.0)
    assert strict["slo_gap_rule"] == "max" and strict["slo_attainment_rate"] == 0
    assert slo_metrics(rows, 1.0, 120.0, 55.0, gap_rule="p95")["slo_attainment_rate"] == 1.0
    rows.append(query("a", gaps=[100.0]))
    assert slo_metrics(rows, 1.0, 120.0, 55.0, gap_rule="p95")["slo_attainment_rate"] == 0.5


def test_fairness_keeps_tenant_count_and_worst_attainment_only():
    # The achievement-rate Jain and the p95 dispersion indices were removed;
    # what survives is the count and the worst tenant's rate.
    a = query("a", ttft=80.0, wait=20.0)
    b = query("b", ttft=280.0, wait=20.0)
    groups = {"all": [a, b], "a": [a], "b": [b]}
    assert fairness_metrics(groups, 1.0, 120.0, 55.0) == {
        "fairness_tenants": 2,
        "fairness_worst_tenant_slo_rate": 0.0,
    }


def test_a_reply_inside_its_window_counts_from_the_planned_arrival():
    rows = [
        timed("quiet-00", "quiet", due=0, start=0, ttft=100.0),
        # Late to send, but the user still saw a first token 500 ms after due.
        timed("quiet-00", "quiet", due=3000, start=3200, ttft=300.0),
    ]
    groups = {"all": rows, "quiet-00": rows}
    result = interference_metrics(groups, 3000)
    assert result["interference_window_queries"] == 2
    assert result["interference_window_low_rate"] == 1.0


def test_a_reply_past_its_window_misses_and_becomes_a_low_tail():
    rows = [
        timed("quiet-00", "quiet", due=0, start=0, ttft=100.0),
        timed("quiet-00", "quiet", due=3000, start=3000, ttft=4000.0),
    ]
    groups = {"all": rows, "quiet-00": rows}
    result = interference_metrics(groups, 3000)
    assert result["interference_window_low_rate"] == 0.5
    assert result["interference_low_max_ms"] == 4000.0
    assert result["interference_low_tail_ratio"] == 40.0


def test_direction_ratio_above_one_says_high_frequency_paid():
    rows = [
        timed("quiet-00", "quiet", due=0, start=0, ttft=100.0),
        timed("heavy-00", "heavy", due=0, start=0, ttft=300.0),
    ]
    groups = {"all": rows, "quiet-00": rows[:1], "heavy-00": rows[1:]}
    assert interference_metrics(groups, 3000)["interference_direction_ratio"] == 3.0


def test_wait_is_measured_from_the_planned_arrival_plus_admission():
    rows = [timed("quiet-00", "quiet", due=0, start=250.0, ttft=100.0, wait=150.0)]
    groups = {"all": rows, "quiet-00": rows}
    assert interference_metrics(groups, 3000)["interference_low_wait_p95_ms"] == 400.0


def test_action_cost_is_a_nonnegative_snapshot_delta():
    before = {"/memt/vdq": {"observed_seconds": {"d": 2.0, "p0": 1.0}}}
    after = {"/memt/vdq": {"observed_seconds": {"d": 3.5, "p0": 2.0}}}
    assert action_seconds(before, after) == 2.5
    assert action_seconds(after, before) is None


def test_pareto_dominance_maximizes_goodput_and_window_reply_rate():
    a = {"slo_goodput_qps": 1.0, FAIRNESS_FIELD: 0.8}
    b = {"slo_goodput_qps": 0.5, FAIRNESS_FIELD: 0.9}
    c = {"slo_goodput_qps": 0.2, FAIRNESS_FIELD: 0.5}
    rows = [a, b, c]
    assert not dominated(a, rows)
    assert not dominated(b, rows)
    assert dominated(c, rows)
