"""Counter tests for the session statistics view.

A hit rate alone cannot separate "the cache worked" from "the cache was thrown
away and rebuilt"; the reset count is what tells them apart.
"""

from sglang.srt.memory.ledger.stats import MemoryStatsRegistry


def test_kv_resets_are_counted_separately_from_commits():
    registry = MemoryStatsRegistry(ledger=False)
    registry.record_transaction("s", "begin")
    registry.record_transaction("s", "publish")
    registry.record_transaction("s", "kv_reset")

    counters = registry.session_stats["s"]
    assert counters.transactions_begun == 1
    assert counters.transactions_published == 1
    assert counters.kv_resets == 1
    assert registry.summary()["kv_resets"] == 1


def test_reset_and_kv_reset_share_the_counter():
    registry = MemoryStatsRegistry(ledger=False)
    registry.record_transaction("s", "kv_reset")
    registry.record_transaction("s", "reset")

    assert registry.session_stats["s"].kv_resets == 2


def test_commit_belongs_to_the_turn_that_published_it():
    registry = MemoryStatsRegistry(ledger=False)
    registry.bind("s", "acme", "i1")
    registry.record_transaction(
        "s", "begin", tenant_id="acme", transaction_id="t1", instance="i1"
    )
    registry.record_commit(
        "s",
        128,
        tenant_id="acme",
        nonce="n1",
        transaction_id="t1",
        instance="i1",
        reused_tokens=64,
    )
    registry.record_transaction(
        "s",
        "publish",
        tenant_id="acme",
        transaction_id="t1",
        instance="i1",
        stages={"admit": 1.0, "publish": 2.0},
        kv_reset=True,
    )

    ledger = registry.get_stats()["ledger"]
    conversation = ledger["conversations"]["s"]
    assert conversation["commits"] == 1
    assert conversation["turns"] == 1
    assert conversation["kv_resets"] == 1
    turn = ledger["turns"]["s"][0]
    assert turn["status"] == "published"
    assert turn["tokens_written"] == 128
    assert turn["stages_ms"] == {"admit": 1.0, "publish": 2.0}


def test_hit_rate_uses_forwarded_prompt_tokens():
    registry = MemoryStatsRegistry(ledger=False)
    registry.bind("s", "acme", "i1")
    registry.record_query(
        "s",
        0,
        tenant_id="acme",
        prompt_tokens=256,
        reused_tokens=192,
        nonce="n1",
        instance="i1",
    )

    conversation = registry.get_stats()["ledger"]["conversations"]["s"]
    assert conversation["tokens_read"] == 256
    assert conversation["token_hit_rate"] == 0.75


def test_aborted_request_is_journalled_but_not_counted():
    registry = MemoryStatsRegistry(ledger=False)
    registry.bind("s", "acme", "i1")
    registry.record_abort("s", "query", tenant_id="acme", nonce="n1", instance="i1")

    view = registry.get_stats()["ledger"]
    conversation = view["conversations"]["s"]
    assert conversation["queries"] == 0
    assert conversation["queries_aborted"] == 1
    assert view["requests"]["s"][-1]["outcome"] == "aborted"


def test_release_closes_scoped_conversation_and_final_residency_interval():
    registry = MemoryStatsRegistry(ledger=False)
    now = [1_000_000_000]
    registry.scoped.clock = lambda: now[0]
    registry.bind("s", "acme", "i1")
    now[0] += 1_000_000_000
    registry.record_residency("s", "matrix", 4096, tenant_id="acme", instance="i1")
    now[0] += 3_000_000_000
    events = registry.scoped.events
    registry.release("s", tenant_id="acme", instance="i1")
    registry.release("s", tenant_id="acme", instance="i1")

    view = registry.get_stats()["ledger"]
    assert registry.scoped.events == events + 1
    conversation = view["conversations"]["s"]
    assert conversation["closed"] is True
    assert conversation["residency"]["matrix"]["byte_s"] == 4096 * 3
    assert "s" in registry.retired
