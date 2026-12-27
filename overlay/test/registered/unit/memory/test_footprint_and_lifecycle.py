"""L1 会话 footprint 与 L2 顺序机的影子模式。"""

from __future__ import annotations

from sglang.srt.memory.ledger.stats import MemoryStatsRegistry
from sglang.srt.memory.lifecycle import CommitPhase, RequestPhase


def _stats(mode: str = "shadow") -> MemoryStatsRegistry:
    registry = MemoryStatsRegistry(ledger=False, scoped=None)
    registry.lifecycle_mode = mode
    return registry


def test_footprint_totals_add_up_per_pool():
    stats = _stats()
    stats.place_session("s1", mem_bytes=1_000, kv_bytes=2_000)
    stats.place_session("s2", mem_bytes=500, kv_bytes=1_500, mamba_bytes=300)

    totals = stats.footprint_totals()

    assert totals["sessions"] == 2
    assert totals["mem_bytes"] == 1_500
    assert totals["kv_bytes"] == 3_500
    assert totals["mamba_bytes"] == 300
    assert totals["total_bytes"] == 5_300

    stats.drop_session("s1")
    assert stats.footprint_totals()["sessions"] == 1


def test_lifecycle_shadow_counts_violations_without_raising():
    stats = _stats("shadow")
    stats.track_lifecycle("request", "r1", RequestPhase.PREFILL)
    stats.track_lifecycle("request", "r1", RequestPhase.DECODE)
    stats.track_lifecycle("request", "r1", RequestPhase.FENCED)
    # 跳过 fence 直接解码：非法，影子模式只记一笔。
    stats.track_lifecycle("request", "r2", RequestPhase.DECODE)

    snapshot = stats.get_stats(scheduler=None)
    assert snapshot["lifecycle"]["mode"] == "shadow"
    assert snapshot["lifecycle"]["violations"] >= 1


def test_lifecycle_enforce_mode_raises_on_illegal_order():
    stats = _stats("enforce")
    stats.track_lifecycle("request", "r1", RequestPhase.PREFILL)

    try:
        stats.track_lifecycle("request", "r1", RequestPhase.FENCED)
    except Exception as error:  # IllegalTransition
        assert "illegal" in str(error)
    else:  # pragma: no cover - enforce must fail here
        raise AssertionError("enforce mode must raise on an illegal transition")


def test_commit_shadow_tracks_begin_then_publish():
    stats = _stats("shadow")
    stats.track_lifecycle("commit", "t1", CommitPhase.CANDIDATE)
    stats.track_lifecycle("commit", "t1", CommitPhase.PUBLISHED)
    # 已发布后再 begin：非法，记账本一笔违规。
    stats.track_lifecycle("commit", "t1", CommitPhase.CANDIDATE)

    assert stats.get_stats(scheduler=None)["lifecycle"]["violations"] >= 1
