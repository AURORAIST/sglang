"""The memory-update seam, and the boundary that keeps lifecycle code free of it."""

from __future__ import annotations

from pathlib import Path

import pytest

from sglang.srt.memory.host import MemoryHost
from sglang.srt.memory.policy import (
    IdentityPolicy,
    register_memory_policy,
    resolve_policy,
)

MEMORY_DIR = Path(__file__).resolve().parents[4] / "python" / "sglang" / "srt" / "memory"


class FakeRuntime:
    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.pool = {"storage": "pool"}
        self.plan = "plan"
        self.worker_sessions = "sessions"
        self.kv_sessions = set()

    def begin(self, forward_batch):
        self.calls.append(("begin", forward_batch))
        return "plan"

    def run_layer(self, layer, hidden, output, compute):
        self.calls.append(("layer", layer, compute))
        return ("ran", layer, compute)

    def finish(self, success):
        self.calls.append(("finish", success))


class RecordingPolicy:
    name = "recording"

    def __init__(self) -> None:
        self.resolved: list[tuple[int, object]] = []

    def resolve(self, layer, compute):
        self.resolved.append((layer, compute))
        return ("wrapped", layer, compute)


def test_default_policy_keeps_memt_numerics():
    runtime = FakeRuntime()
    host = MemoryHost(runtime)
    compute = object()

    assert host.policy_name == "identity"
    assert isinstance(host.policy, IdentityPolicy)
    assert host.run_layer(7, "hidden", "output", compute) == (
        "ran",
        7,
        compute,
    )


def test_a_registered_policy_replaces_the_update_procedure():
    policy = RecordingPolicy()
    register_memory_policy(policy.name, policy)
    runtime = FakeRuntime()
    host = MemoryHost(runtime, policy=policy)
    compute = object()

    host.run_layer(3, "hidden", "output", compute)

    assert policy.resolved == [(3, compute)]
    assert runtime.calls == [("layer", 3, ("wrapped", 3, compute))]


def test_policy_selection_is_explicit_and_fails_loudly(monkeypatch):
    assert resolve_policy("identity").name == "identity"

    monkeypatch.setenv("SGLANG_MEMORY_POLICY", "missing-policy")
    with pytest.raises(ValueError, match="Unknown memory policy"):
        resolve_policy()


def test_host_delegates_read_only_state_without_owning_lifecycle():
    runtime = FakeRuntime()
    host = MemoryHost(runtime)

    assert host.pool is runtime.pool
    assert host.plan == "plan"
    assert host.worker_sessions == "sessions"
    assert host.kv_sessions is runtime.kv_sessions

    host.begin("batch")
    host.finish(True)
    assert runtime.calls == [("begin", "batch"), ("finish", True)]


def test_lifecycle_modules_do_not_import_the_algorithm():
    """No model package, kernel or update procedure may enter lifecycle code."""
    forbidden = ("sglang.srt.models.memt", "sglang.srt.models", "kernels", "memory_ops")
    for name in ("mount.py", "control.py"):
        source = (MEMORY_DIR / name).read_text(encoding="utf-8")
        imports = "\n".join(
            line
            for line in source.splitlines()
            if line.lstrip().startswith(("import ", "from "))
        )
        for needle in forbidden:
            assert needle not in imports, f"{name} imports {needle}"

    # The session/request lifecycle never touches tensors at all; only the
    # control transport does (stream fencing and cross-rank gathering).
    mount_source = (MEMORY_DIR / "mount.py").read_text(encoding="utf-8")
    assert "torch" not in mount_source


def test_policy_module_does_not_import_lifecycle():
    source = (MEMORY_DIR / "policy.py").read_text(encoding="utf-8")

    assert "memory.mount" not in source
    assert "memory.control" not in source


def test_model_registry_entries_do_not_patch_sglang_at_import():
    """One allocation path: an entry module is an import and an EntryClass."""
    models_dir = MEMORY_DIR.parent / "models" / "memt"
    for name in ("qwen3_5_moe.py", "nemotron_h.py", "deepseek_v4.py"):
        source = (models_dir / name).read_text(encoding="utf-8")
        assert "install_" not in source, f"{name} installs a hook at import time"
        assert "EntryClass" in source


def test_runtime_hooks_expose_no_installers():
    """The budget helpers are all that remains; nothing patches a runner."""
    source = (MEMORY_DIR / "runtime" / "hooks.py").read_text(encoding="utf-8")

    assert "def install_" not in source
    assert "alloc_memory_pool" not in source

