"""The per-batch sampling path must not build the audit views.

``audit_state`` serves two callers with very different budgets: the audit
endpoint asks for everything once, and the space ledger samples pools once per
batch. Building the priced snapshot (and the per-session views) on the second
path costs O(sessions) per batch and would show up in the latency the same
experiment measures.
"""

from types import SimpleNamespace

from sglang.srt.ledger.state import collector as collector_module
from sglang.srt.memory.control import Control
audit_state = Control.audit_state


def _scheduler(calls):
    tracker = SimpleNamespace(
        flush=lambda: calls.append("flush"),
        get_summary=lambda: calls.append("summary") or {"by_session": {}},
    )
    return SimpleNamespace(
        ps=SimpleNamespace(dp_rank=0),
        memory=None,
        token_to_kv_pool_allocator=None,
        req_to_token_pool=None,
        cost_tracker=tracker,
    )


def test_sampling_state_skips_cost_snapshot_and_views():
    calls = []
    state = audit_state(_scheduler(calls), sampling=True)

    assert calls == []
    for key in ("cost_ledger", "accounting", "sessions", "space_cost", "memt_slots"):
        assert key not in state
    assert state["rank"] == 0


def test_full_audit_state_still_prices():
    calls = []
    state = audit_state(_scheduler(calls))

    assert "cost_ledger" in state
    assert "accounting" in state
    assert "space_cost" in state
    assert "flush" in calls


def test_collector_samples_instead_of_auditing(monkeypatch):
    seen = {}

    def fake_audit(scheduler, *, sampling=False):
        seen["sampling"] = sampling
        return {"timestamp_ns": 0, "snapshot_id": "test"}

    monkeypatch.setattr(collector_module, "audit_state", fake_audit)
    collector_module.StateCollector.collect_resident_bytes(object())

    assert seen["sampling"] is True
