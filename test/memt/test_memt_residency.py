"""Real-server acceptance for Published memory round-trips on one or two GPUs."""

import os
from contextlib import ExitStack
from pathlib import Path
from uuid import uuid4

import pytest
from conftest import MEMORY_ENCODING, SNAPSHOT_IDENTITY, _launch, audit, status


@pytest.fixture(scope="module", params=[1, 2], ids=["gpu1", "tp2"])
def residency_server(request, tmp_path_factory):
    if os.environ.get("MEMT_ACCEPTANCE_RESIDENCY") != "1":
        pytest.skip("set MEMT_ACCEPTANCE_RESIDENCY=1 to run real MemT migration")
    if not SNAPSHOT_IDENTITY or not MEMORY_ENCODING:
        pytest.fail(
            "set MEMT_ACCEPTANCE_SNAPSHOT_IDENTITY and MEMT_ACCEPTANCE_MEMORY_ENCODING"
        )
    if int(os.environ.get("MEMT_MAX_HOST_STATE_BYTES", "0")) <= 0:
        pytest.fail("set MEMT_MAX_HOST_STATE_BYTES for the tested model")
    if os.environ.get("MEMT_AUTO_EVICT", "0") != "0":
        pytest.fail("run the PR1–PR3 acceptance with MEMT_AUTO_EVICT=0")
    torch = pytest.importorskip("torch")
    if torch.cuda.device_count() < request.param:
        pytest.skip(f"requires {request.param} CUDA devices")
    running = _launch(
        tmp_path_factory.mktemp(f"memt_residency_tp{request.param}"),
        extra_flags=("--tp-size", str(request.param)),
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


def _snapshot(server, client, session):
    from safetensors.torch import load_file

    with client.lease(session) as lease:
        result = client.control(
            session, "export", lease=lease, encoding=MEMORY_ENCODING
        )
    assert result["has_memory"] is True
    return load_file(
        str(Path(server.log_path).parent / "state" / result["snapshot_id"])
    )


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
