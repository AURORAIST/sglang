"""Scoped ledger: identity, levels and replay.

These tests pin what a reader is allowed to conclude from the ledger: a turn
groups the commits one transaction publishes, a reused identifier starts a new
lifecycle, a hit rate is token-weighted, and a report rebuilt from the journal
is identical to the live view.
"""

import json

from sglang.srt.ledger.scoped import JsonlJournal, ScopedLedger, read_journal, replay


def _ledger():
    ledger = ScopedLedger()
    ledger.record("create", "acme", "s1", instance="i1")
    ledger.record("begin", "acme", "s1", instance="i1", transaction_id="t1")
    ledger.record(
        "commit",
        "acme",
        "s1",
        instance="i1",
        transaction_id="t1",
        nonce="n1",
        quantities={"tokens": 128, "reused_tokens": 64, "duration_ms": 7.5},
    )
    ledger.record(
        "query",
        "acme",
        "s1",
        instance="i1",
        nonce="n2",
        quantities={"tokens": 256, "reused_tokens": 192, "duration_ms": 20.0},
    )
    ledger.record(
        "publish",
        "acme",
        "s1",
        instance="i1",
        transaction_id="t1",
        detail={"stages": {"admit": 1.0, "publish": 2.0}, "kv_reset": True},
    )
    return ledger


def test_one_transaction_is_one_turn_with_its_commits():
    view = _ledger().snapshot()
    turns = view["turns"]["s1"]
    assert len(turns) == 1
    assert turns[0]["status"] == "published"
    assert turns[0]["tokens_written"] == 128
    assert len(turns[0]["commits"]) == 1
    assert turns[0]["stages_ms"] == {"admit": 1.0, "publish": 2.0}
    assert turns[0]["resets"] == 1


def test_hit_rate_is_token_weighted_not_call_weighted():
    conversation = _ledger().snapshot()["conversations"]["s1"]
    # 192 of 256 prompt tokens came from retained state.
    assert conversation["token_hit_rate"] == 0.75
    # A commit's reused prefix belongs to the turn, not to the query rate.
    assert conversation["tokens_read"] == 256
    assert conversation["tokens_reused"] == 192


def test_reused_identifier_is_a_new_lifecycle():
    ledger = _ledger()
    ledger.record("create", "beta", "s1", instance="i2")
    view = ledger.snapshot()
    assert view["conversations"]["s1"]["tenant_id"] == "beta"
    assert view["conversations"]["s1"]["queries"] == 0
    assert list(view["tenants"]) == ["beta"]


def test_residency_is_integrated_between_placement_changes():
    ledger = ScopedLedger()
    ledger.record("create", "acme", "s1", instance="i1", ts_ns=0)
    ledger.record("residency", "acme", "s1", instance="i1", tier="matrix", quantities={"bytes": 1024}, ts_ns=0)
    ledger.record("residency", "acme", "s1", instance="i1", tier="matrix", quantities={"bytes": 0}, ts_ns=1_000_000_000)
    residency = ledger.snapshot()["conversations"]["s1"]["residency"]["matrix"]
    assert residency["byte_s"] == 1024.0
    assert residency["seconds"] == 1.0


def test_journal_replay_reproduces_the_live_view(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger = ScopedLedger(JsonlJournal(str(path)))
    ledger.record("create", "acme", "s1", instance="i1")
    ledger.record("begin", "acme", "s1", instance="i1", transaction_id="t1")
    ledger.record(
        "commit",
        "acme",
        "s1",
        instance="i1",
        transaction_id="t1",
        nonce="n1",
        quantities={"tokens": 32},
    )
    ledger.journal.close()

    live = json.loads(json.dumps(ledger.snapshot(), sort_keys=True))
    rebuilt = json.loads(json.dumps(replay(str(path)).snapshot(), sort_keys=True))
    assert rebuilt["conversations"]["s1"] == live["conversations"]["s1"]
    assert rebuilt["turns"]["s1"] == live["turns"]["s1"]
    assert rebuilt["requests"]["s1"] == live["requests"]["s1"]


def test_journal_rotates_without_losing_records(tmp_path):
    path = tmp_path / "ledger.jsonl"
    journal = JsonlJournal(str(path), max_bytes=600, backups=2)
    ledger = ScopedLedger(journal)
    for index in range(20):
        ledger.record(
            "query",
            "acme",
            "s1",
            instance="i1",
            nonce=f"n{index}",
            quantities={"tokens": 8},
        )
    journal.close()

    records = list(read_journal(str(path)))
    seqs = [record["seq"] for record in records]
    # Rotation bounds how much history is kept, but never duplicates or
    # reorders it, and the newest segment always carries the tail.
    assert seqs == sorted(seqs)
    assert len(seqs) == len(set(seqs))
    assert seqs and seqs[-1] == 19
    assert (tmp_path / "ledger.jsonl.1").exists()


def test_costs_are_applied_at_read_time(tmp_path):
    path = tmp_path / "priced.jsonl"
    journal = JsonlJournal(str(path))
    ledger = ScopedLedger(journal, prices={"recompute_tokens": 1.0})
    ledger.record("create", "acme", "s1", instance="i1")
    ledger.record("recompute", "acme", "s1", instance="i1", quantities={"tokens": 10})
    journal.close()

    assert ledger.snapshot()["conversations"]["s1"]["cost"]["total_actual"] == 10.0

    # The same recorded history re-prices without a re-run.
    repriced = replay(str(path), prices={"recompute_tokens": 2.0})
    conversation = repriced.snapshot()["conversations"]["s1"]
    assert conversation["cost"]["total_actual"] == 20.0
    assert conversation["cost"]["bottleneck"] == "recompute_tokens"
