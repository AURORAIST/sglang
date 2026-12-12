"""Acceptance harness: a real memory server on real GPUs.

Everything under this directory is black box. It starts ``launch_server`` with
the configuration a matrix-memory model requires, talks to it over the public
protocol, and asserts observable state only.

Nothing here may be run against a mocked runtime and reported as acceptance
evidence. When the environment is missing, the tests skip with the reason.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

import pytest

pytest.importorskip("sglang.srt.models.memt", reason="In-tree memory models are required")
pytest.importorskip("sglang", reason="SGLang must be importable (Linux + GPU)")

MODEL_PATH = os.environ.get("MEMT_ACCEPTANCE_MODEL")
# Tensor-parallel size for the served model. The 67G bf16 checkpoint does not fit
# on a single 80G/97G device together with its KV budget, so multi-GPU hosts pass
# 2 (or more) here.
TP_SIZE = int(os.environ.get("MEMT_ACCEPTANCE_TP", "1"))
# The server derives its snapshot identity from these; without them MemT's
# snapshot API is disabled and identity comparison is skipped.
SNAPSHOT_IDENTITY = os.environ.get("MEMT_ACCEPTANCE_SNAPSHOT_IDENTITY")
# ``memt_runtime`` is a serving declaration the checkpoint does not ship, and the
# override channel is the only field MemT lets a launch override.
RUNTIME_OVERRIDE = os.environ.get(
    "MEMT_ACCEPTANCE_RUNTIME",
    json.dumps(
        {
            "memt_runtime": {
                "max_sessions_per_rank": 4,
                "max_inflight_commits_per_rank": 4,
                "min_kv_tokens": 1,
            }
        }
    ),
)



MEMORY_ENCODING = os.environ.get("MEMT_ACCEPTANCE_MEMORY_ENCODING", "")

REQUIRED_FLAGS = (
    "--disable-radix-cache",
    "--enable-streaming-session",
    # A commit is one complete prefill; chunking is rejected by admission.
    "--chunked-prefill-size",
    "-1",
)

# The audit endpoint is off unless a token is configured; it exposes session
# identifiers and pool internals, so a serving deployment must not have it.
AUDIT_TOKEN = os.environ.get("MEMT_AUDIT_TOKEN", "memt-acceptance")


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _get(base_url: str, path: str, headers: dict | None = None):
    request = urllib.request.Request(base_url + path, headers=headers or {})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def _wait_ready(base_url: str, process: subprocess.Popen, timeout: float) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"server exited with {process.returncode} before becoming ready"
            )
        try:
            with urllib.request.urlopen(base_url + "/health", timeout=30) as reply:
                if reply.status == 200:
                    return
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(2)
    raise RuntimeError(f"server did not become ready within {timeout}s")


@dataclass
class Server:
    base_url: str
    process: subprocess.Popen
    log_path: str

    def metrics(self) -> str:
        with urllib.request.urlopen(self.base_url + "/metrics", timeout=30) as reply:
            return reply.read().decode()

    def metric(self, name: str) -> float:
        total = 0.0
        for line in self.metrics().splitlines():
            if line.startswith(name + " ") or line.startswith(name + "{"):
                total += float(line.rsplit(" ", 1)[1])
        return total

    def stop(self) -> None:
        self.process.terminate()
        try:
            self.process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=60)


def _launch(tmp_path, *, extra_flags=(), timeout=1800.0) -> Server:
    if not MODEL_PATH:
        pytest.skip("set MEMT_ACCEPTANCE_MODEL to a MemT model directory")
    port = _free_port()
    env = os.environ.copy()
    env["SGLANG_EXTERNAL_MODEL_PACKAGE"] = "sglang.srt.models.memt"
    env["MEMT_STATE_DIRECTORY"] = str(tmp_path / "state")
    env["MEMT_AUDIT_TOKEN"] = AUDIT_TOKEN
    if MEMORY_ENCODING:
        env["MEMT_MEMORY_ENCODING"] = MEMORY_ENCODING
    if SNAPSHOT_IDENTITY:
        env["MEMT_HF_SNAPSHOT_IDENTITY"] = SNAPSHOT_IDENTITY
    log_path = str(tmp_path / "server.log")
    command = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        MODEL_PATH,
        *REQUIRED_FLAGS,
        "--port",
        str(port),
        "--mem-fraction-static",
        os.environ.get("MEMT_ACCEPTANCE_MEM_FRACTION", "0.6"),
        "--tp-size",
        str(TP_SIZE),
        "--json-model-override-args",
        RUNTIME_OVERRIDE,
        *extra_flags,
    ]
    log = open(log_path, "w")
    process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
    base_url = f"http://127.0.0.1:{port}"
    try:
        _wait_ready(base_url, process, timeout)
    except BaseException:
        process.kill()
        log.close()
        raise
    return Server(base_url=base_url, process=process, log_path=log_path)


@pytest.fixture(scope="session")
def server(tmp_path_factory) -> Server:
    """One server for the whole run: single rank, fixed memory configuration."""
    running = _launch(tmp_path_factory.mktemp("memt_server"))
    yield running
    running.stop()


@pytest.fixture(scope="session")
def dp_server(tmp_path_factory) -> Server:
    """Two data-parallel ranks; every rank must publish the same turn."""
    if os.environ.get("MEMT_ACCEPTANCE_DP", "").lower() not in ("1", "true"):
        pytest.skip("set MEMT_ACCEPTANCE_DP=1 on a multi-GPU host")
    running = _launch(
        tmp_path_factory.mktemp("memt_dp_server"), extra_flags=("--dp-size", "2")
    )
    yield running
    running.stop()


@pytest.fixture()
def client(server):
    """A protocol client with an empty session and its own lease scope."""
    from sglang.srt.memory.client import NativeClient

    return NativeClient(server.base_url)


@pytest.fixture()
def dp_client(dp_server):
    from sglang.srt.memory.client import NativeClient

    return NativeClient(dp_server.base_url)


@pytest.fixture()
def session(client):
    """Create a server session and always close it, even on failure."""
    session_id = client.create_session()
    try:
        yield session_id
    finally:
        try:
            client.close(session_id)
        except Exception:
            # A test may already have closed it; that is not a failure here.
            pass


def status(client, session_id: str) -> dict:
    """The session's own account of its state, as the protocol reports it."""
    with client.lease(session_id) as lease:
        return client.control(session_id, "status", lease=lease)


def audit_ranks(server: Server) -> list[dict]:
    """Per-rank allocator and session accounting (read-only endpoint)."""
    payload = _get(
        server.base_url, "/memt/audit", {"x-memt-audit-token": AUDIT_TOKEN}
    )
    return payload["ranks"]


def audit(server: Server) -> dict:
    return audit_ranks(server)[0]
