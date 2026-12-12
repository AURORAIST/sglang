"""Real-server acceptance for Published memory round-trips on one or two GPUs."""

import os
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import pytest
from conftest import MEMORY_ENCODING, SNAPSHOT_IDENTITY, _launch, audit, status


def _residency_launch(tp_size, tmp_path, *, auto_evict):
    if not SNAPSHOT_IDENTITY or not MEMORY_ENCODING:
        pytest.fail(
            "set MEMT_ACCEPTANCE_SNAPSHOT_IDENTITY and MEMT_ACCEPTANCE_MEMORY_ENCODING"
        )
    if int(os.environ.get("MEMT_MAX_HOST_STATE_BYTES", "0")) <= 0:
        pytest.fail("set MEMT_MAX_HOST_STATE_BYTES for the tested model")
    torch = pytest.importorskip("torch")
    if torch.cuda.device_count() < tp_size:
        pytest.skip(f"requires {tp_size} CUDA devices")
    env = {"MEMT_AUTO_EVICT": "1" if auto_evict else "0"}
    if auto_evict:
        env["MEMT_MAX_GPU_PUBLISHED_SLOTS"] = "2"
    return _launch(tmp_path, extra_flags=("--tp-size", str(tp_size)), env_overrides=env)


@pytest.fixture(scope="module", params=[1, 2], ids=["gpu1", "tp2"])
def residency_server(request, tmp_path_factory):
    if os.environ.get("MEMT_ACCEPTANCE_RESIDENCY") != "1":
        pytest.skip("set MEMT_ACCEPTANCE_RESIDENCY=1 to run real MemT migration")
    running = _residency_launch(
        request.param, tmp_path_factory.mktemp("memt_residency"), auto_evict=False
    )
    try:
        yield running
    finally:
        running.stop()


@pytest.fixture(scope="module", params=[1, 2], ids=["gpu1", "tp2"])
def pr4_server(request, tmp_path_factory):
    if os.environ.get("MEMT_ACCEPTANCE_PR4") != "1":
        pytest.skip("set MEMT_ACCEPTANCE_PR4=1 to run real PR4 pressure eviction")
    running = _residency_launch(
        request.param, tmp_path_factory.mktemp("memt_pr4"), auto_evict=True
    )
    try:
        yield running
    finally:
        running.stop()


def _migrate(client, session, action, version):
    with client.lease(session) as lease:
        return client.control(
            session,
            action,
            lease=lease,
            migration_id=uuid4().hex,
            expected_version=version,
        )


def _snapshot(server, client, session, *, remove=False):
    from safetensors.torch import load_file

    with client.lease(session) as lease:
        result = client.control(
            session, "export", lease=lease, encoding=MEMORY_ENCODING
        )
    assert result["has_memory"] is True
    path = Path(server.log_path).parent / "state" / result["snapshot_id"]
    try:
        return load_file(str(path))
    finally:
        if remove:
            path.unlink()


def _query(client, session, tokens):
    result = client.query(
        session, tokens, max_new_tokens=4, sampling={"temperature": 0.0}
    )
    assert result["output_ids"]
    return result["output_ids"]


def _assert_quiescent(state):
    assert state["memt_slots"]["active_leases"] == 0
    assert state["memt_slots"]["retiring_leases"] == 0


def _round_trip(server, client, session, tokens, *, automatic=False):
    import torch

    before = status(client, session)
    version = before["published_version"]
    assert before["residency"] == "gpu_resident"
    initial = _snapshot(server, client, session)
    output = _query(client, session, tokens)
    original = audit(server)
    _assert_quiescent(original)

    assert _migrate(client, session, "evict", version)["residency"] == "dram_resident"
    cold = audit(server)["memt_slots"]
    assert cold["gpu_used"] == original["memt_slots"]["gpu_used"] - 1
    assert cold["host_used"] == original["memt_slots"]["host_used"] + 1
    assert session not in cold["published"]
    assert status(client, session)["published_version"] == version

    if not automatic:
        assert (
            _migrate(client, session, "restore", version)["residency"] == "gpu_resident"
        )
    assert _query(client, session, tokens) == output
    after = status(client, session)
    assert after["residency"] == "gpu_resident"
    assert after["published_version"] == version
    restored = _snapshot(server, client, session)
    assert initial.keys() == restored.keys()
    assert initial
    for layer in initial:
        assert torch.equal(initial[layer], restored[layer]), layer

    end = audit(server)
    _assert_quiescent(end)
    for name in ("gpu_used", "host_used"):
        assert end["memt_slots"][name] == original["memt_slots"][name]
    old = original["memt_slots"]["published"][session]
    new = end["memt_slots"]["published"][session]
    if old["slot"] == new["slot"]:
        assert new["generation"] > old["generation"]
    for name in ("kv", "mamba"):
        if name in original and name in end:
            assert end[name]["in_use"] == original[name]["in_use"]


def test_published_round_trip_preserves_forward(residency_server):
    from sglang.srt.memory.client import NativeClient

    client = NativeClient(residency_server.base_url)
    session = client.create_session()
    try:
        client.commit(session, [41, 79, 132, 94])
        _round_trip(residency_server, client, session, [72, 105, 85])
        _round_trip(residency_server, client, session, [72, 105, 85], automatic=True)
    finally:
        client.close(session)


def test_mixed_hot_cold_trace_releases_resources(residency_server):
    from sglang.srt.memory.client import NativeClient

    if os.environ.get("MEMT_ACCEPTANCE_MIXED_TRACE") != "1":
        pytest.skip("enable on a model configured for at least five MemT sessions")
    client = NativeClient(residency_server.base_url)
    server = residency_server
    baseline = audit(server)
    with ExitStack() as cleanup:
        sessions = []
        for index in range(5):
            session = client.create_session()
            cleanup.callback(client.close, session)
            sessions.append(session)
            client.commit(session, [41, 79, 132, 90 + index])
        a, b, c, d, e = sessions
        for index in range(3):
            for hot in (a, c):
                _query(client, hot, [73, 106])
            for cold in (b, d):
                _round_trip(server, client, cold, [72, 105], automatic=True)
                client.commit(cold, [41, 79, 132, 100 + index])
            if index % 2 == 0:
                _round_trip(server, client, e, [71, 104])
        _migrate(client, d, "evict", status(client, d)["published_version"])
    final = audit(server)
    _assert_quiescent(final)
    for name in ("gpu_used", "host_used"):
        assert final["memt_slots"][name] == baseline["memt_slots"][name]
    for name in ("kv", "mamba"):
        if name in baseline and name in final:
            assert final[name]["in_use"] == baseline[name]["in_use"]


def test_pr4_capacity_pressure_evicts_lru_and_restores_published_state(pr4_server):
    import torch

    from sglang.srt.memory.client import NativeClient

    client = NativeClient(pr4_server.base_url)
    before = audit(pr4_server)["memt_slots"]
    with ExitStack() as cleanup:
        sessions = []
        for _ in range(3):
            session = client.create_session()
            cleanup.callback(client.close, session)
            sessions.append(session)
        a, b, c = sessions

        client.commit(a, [41, 79, 132, 101])
        client.commit(b, [41, 79, 132, 102])
        expected_version = status(client, b)["published_version"]
        expected_state = _snapshot(pr4_server, client, b)
        tokens = [72, 105, 85]
        expected_output = _query(client, b, tokens)
        _query(client, a, tokens)

        client.commit(c, [41, 79, 132, 103])
        assert status(client, b)["residency"] == "dram_resident"
        assert status(client, b)["published_version"] == expected_version
        assert set(audit(pr4_server)["memt_slots"]["published"]) == {a, c}

        assert _query(client, b, tokens) == expected_output
        assert status(client, b)["published_version"] == expected_version
        restored = _snapshot(pr4_server, client, b)
        assert expected_state.keys() == restored.keys()
        for layer, tensor in expected_state.items():
            assert torch.equal(tensor, restored[layer]), layer
        slots = audit(pr4_server)["memt_slots"]
        assert set(slots["published"]) == {b, c}
        assert (
            slots["auto_eviction"]["evicted"] - before["auto_eviction"]["evicted"] == 2
        )

    final = audit(pr4_server)
    _assert_quiescent(final)
    for name in ("gpu_used", "host_used"):
        assert final["memt_slots"][name] == before[name]


def _state_fingerprint(server, client, session):
    tensors = _snapshot(server, client, session, remove=True)
    assert tensors
    return {
        layer: (
            tuple(value.shape),
            str(value.dtype),
            sha256(memoryview(value.contiguous().numpy()).cast("B")).hexdigest(),
        )
        for layer, value in tensors.items()
    }


def test_pr4_mixed_hot_cold_trace(pr4_server):
    from sglang.srt.memory.client import NativeClient

    client = NativeClient(pr4_server.base_url)
    tp_size = int(
        pr4_server.process.args[pr4_server.process.args.index("--tp-size") + 1]
    )
    baseline = audit(pr4_server)["tp_memt_slots"]
    assert [rank["tp_rank"] for rank in baseline] == list(range(tp_size))
    assert all(not rank["published"] for rank in baseline)
    hot = []
    expected_evictions = 0

    def touch(session):
        nonlocal expected_evictions
        if session in hot:
            hot.remove(session)
        elif len(hot) == 2:
            hot.pop(0)
            expected_evictions += 1
        hot.append(session)

    def check(seeded):
        observed = audit(pr4_server)["tp_memt_slots"]
        assert [rank["tp_rank"] for rank in observed] == list(range(tp_size))
        for initial, rank in zip(baseline, observed, strict=True):
            assert set(rank["published"]) == set(hot), rank
            assert rank["gpu_used"] == initial["gpu_used"] + len(hot), rank
            assert rank["host_used"] == initial["host_used"] + seeded - len(hot), rank
            for key in ("active_leases", "retiring_leases"):
                assert rank[key] == initial[key] == 0, rank
            policy = rank["auto_eviction"]
            assert (
                policy["selected"] - initial["auto_eviction"]["selected"]
                == expected_evictions
            )
            assert (
                policy["evicted"] - initial["auto_eviction"]["evicted"]
                == expected_evictions
            )
            for key in ("failed", "no_common_victim", "replay_disagreement"):
                assert policy[key] == initial["auto_eviction"][key], rank

    inputs = [72, 105, 85]
    with ExitStack() as cleanup:
        sessions = {}
        for index, label in enumerate("ABCDE"):
            session = client.create_session()
            cleanup.callback(client.close, session)
            client.commit(session, [41, 79, 132, 101 + index])
            sessions[label] = (
                session,
                status(client, session)["published_version"],
                _query(client, session, inputs),
                _state_fingerprint(pr4_server, client, session),
            )
            touch(session)
            check(len(sessions))

        # A/C are frequently reused, B/D are cold, and E returns intermittently.
        for label in "ACACBACADCAECACBDAC":
            session, version, tokens, fingerprint = sessions[label]
            was_cold = session not in hot
            assert _query(client, session, inputs) == tokens, label
            touch(session)
            check(len(sessions))
            assert status(client, session)["published_version"] == version
            if was_cold:
                assert (
                    _state_fingerprint(pr4_server, client, session) == fingerprint
                ), label

    final = audit(pr4_server)["tp_memt_slots"]
    assert [rank["tp_rank"] for rank in final] == list(range(tp_size))
    for initial, rank in zip(baseline, final, strict=True):
        for key in (
            "gpu_used",
            "host_used",
            "active_leases",
            "retiring_leases",
            "published",
        ):
            assert rank[key] == initial[key], rank
