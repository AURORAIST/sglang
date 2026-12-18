import hashlib
import json

import pytest

from memledger_lab.simulator.trace import load_trace
from memledger_lab.workloads import replay
from memledger_lab.workloads.plan import load_plan


def write_trace(root, rows=6, turns=3):
    corpus = []
    for index in range(rows):
        corpus.append(
            {
                "id": str(index),
                "bucket": "short-multi",
                "tokens": 0,
                "turns": [
                    {
                        "prompt": [1] * (10 + index),
                        "history": [2] * (20 + index + turn),
                    }
                    for turn in range(turns)
                ],
            }
        )
    root.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(row) for row in corpus) + "\n"
    (root / "corpus.jsonl").write_text(text, encoding="utf8")
    digest = hashlib.sha256(text.encode()).hexdigest()
    (root / "manifest.json").write_text(
        json.dumps({"hashes": {"corpus.jsonl": digest}}), encoding="utf8"
    )
    return root


def write_canonical_plan(root, trace):
    corpus = [json.loads(line) for line in (trace / "corpus.jsonl").read_text().splitlines()]
    rows = []
    for wave, row in enumerate(corpus):
        events = []
        prefix_tokens = 0
        for turn_index, turn in enumerate(row["turns"]):
            prompt_tokens = len(turn["prompt"])
            history_tokens = len(turn["history"])
            due = turn_index * 1000
            events.append(
                {
                    "op": "query",
                    "turn": turn_index,
                    "at_ms": due,
                    "tokens": prefix_tokens + prompt_tokens,
                    "prompt_tokens": prompt_tokens,
                    "history_tokens": history_tokens,
                    "prefix_tokens": prefix_tokens,
                }
            )
            # Both branches below publish, which clears the session prefix.
            prefix_tokens = 0
            if turn_index == 0:
                events.append(
                    {
                        "op": "commit",
                        "turn": turn_index,
                        "first": 0,
                        "at_ms": due,
                        "tokens": history_tokens,
                    }
                )
            else:
                events.append(
                    {
                        "op": "burst",
                        "turn": turn_index,
                        "at_ms": due,
                        "tokens": 8192,
                    }
                )
        rows.append(
            {
                "group": "quiet",
                "tenant": "quiet-00",
                "slot": 0,
                "weight": 1.0,
                "wave": wave,
                "source": row["id"],
                "session_key": f"quiet-00#0#{wave}",
                "events": events,
            }
        )
    root.mkdir()
    text = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)
    (root / "plan.jsonl").write_text(text, encoding="utf8")
    metadata = {
        "schema": "memt-workload-v1",
        "parameters": {"profile": "small"},
        "trace": {"corpus_sha256": json.loads((trace / "manifest.json").read_text())["hashes"]["corpus.jsonl"]},
        "timing": "per-wave-relative-ms",
        "query_tokens": "prompt_plus_session_prefix_estimate",
        "session_scope": "wave",
        "counts": {
            "tenants": 1,
            "waves": 2,
            "sessions": 2,
            "query": 4,
            "commit": 2,
            "burst": 2,
        },
        "plan_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    (root / "plan.json").write_text(json.dumps(metadata), encoding="utf8")
    return root


def test_trace_round_trip(tmp_path):
    root = write_trace(tmp_path / "trace")
    trace = load_trace(root)
    assert len(trace) == 6
    assert trace.conversations[0].turns[0].context_tokens == 30


def test_a_corrupt_trace_is_rejected(tmp_path):
    root = write_trace(tmp_path / "trace")
    (root / "corpus.jsonl").write_text("{}\n", encoding="utf8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_trace(root)


def test_plan_covers_every_lane_of_the_profile(tmp_path):
    root = write_trace(tmp_path / "trace", rows=6)
    arrivals = replay.plan(root, profile="small", waves=1, commit_every=2)
    assert {item.tenant for item in arrivals} == {
        "quiet-00",
        "quiet-01",
        "heavy-00",
        "deferred-00",
    }
    assert len({item.session for item in arrivals}) == 6
    per_session = {}
    for item in arrivals:
        per_session.setdefault(item.session, []).append(item)
    for events in per_session.values():
        ops = [item.op for item in events]
        assert ops.count("query") == 3
        expected_commits = 1 if events[0].group == "deferred" else 2
        assert ops.count("commit") == expected_commits
    assert arrivals == sorted(arrivals, key=lambda item: item.at_ms)


def test_deferred_tenants_commit_late(tmp_path):
    root = write_trace(tmp_path / "trace", rows=6)
    arrivals = replay.plan(
        root, profile="small", waves=1, commit_every=2, deferred_delay_ms=500.0
    )
    deferred = [item for item in arrivals if item.group == "deferred" and item.op == "commit"]
    assert deferred
    assert len(deferred) == 1
    # Deferred tenants publish only after the final turn plus the configured delay.
    assert deferred[0].at_ms == pytest.approx(
        2 * replay.INTERVALS["deferred"] + 500.0
    )
    quiet = [item for item in arrivals if item.group == "quiet" and item.op == "commit"]
    assert quiet[0].at_ms % replay.INTERVALS["quiet"] == 0


def test_plan_refuses_to_reuse_conversations(tmp_path):
    root = write_trace(tmp_path / "trace", rows=6)
    with pytest.raises(ValueError, match="needs 12 conversations"):
        replay.plan(root, profile="small", waves=2)


def test_weights_and_sessions_match_the_layout():
    weights = replay.weights("small")
    assert weights == {
        "quiet-00": 1.0,
        "quiet-01": 1.0,
        "heavy-00": 3.0,
        "deferred-00": 1.0,
    }
    assert len(replay.sessions("small")) == 6


def test_legacy_plan_scopes_sessions_to_each_wave(tmp_path):
    root = write_trace(tmp_path / "trace", rows=12)
    arrivals = replay.plan(root, profile="small", waves=2)
    assert len({item.session for item in arrivals}) == 12
    assert all(item.session.endswith(f"#{item.wave}") for item in arrivals)


def test_canonical_plan_expands_sessions_and_maps_bursts(tmp_path):
    trace = write_trace(tmp_path / "trace", rows=2, turns=2)
    root = write_canonical_plan(tmp_path / "plan", trace)
    planned = load_plan(root, trace)
    assert len(planned.arrivals) == 8
    assert len({item.session for item in planned.arrivals}) == 2
    assert planned.weights == {"quiet-00": 1.0}
    for wave in (0, 1):
        events = [item for item in planned.arrivals if item.wave == wave]
        assert [item.op for item in events] == ["query", "commit", "query", "commit"]
        assert events[-1].tokens == 8192
    assert min(item.at_ms for item in planned.arrivals if item.wave == 1) == max(
        item.at_ms for item in planned.arrivals if item.wave == 0
    )


def test_canonical_plan_rejects_tampering(tmp_path):
    trace = write_trace(tmp_path / "trace", rows=2, turns=2)
    root = write_canonical_plan(tmp_path / "plan", trace)
    with (root / "plan.jsonl").open("a", encoding="utf8") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="Plan checksum mismatch"):
        load_plan(root, trace)


def test_canonical_plan_rejects_wrong_trace_and_counts(tmp_path):
    trace = write_trace(tmp_path / "trace", rows=2, turns=2)
    root = write_canonical_plan(tmp_path / "plan", trace)
    other = write_trace(tmp_path / "other", rows=2, turns=3)
    with pytest.raises(ValueError, match="Plan trace checksum mismatch"):
        load_plan(root, other)

    metadata = json.loads((root / "plan.json").read_text())
    metadata["counts"]["sessions"] = 99
    (root / "plan.json").write_text(json.dumps(metadata), encoding="utf8")
    with pytest.raises(ValueError, match="Plan counts mismatch"):
        load_plan(root, trace)
