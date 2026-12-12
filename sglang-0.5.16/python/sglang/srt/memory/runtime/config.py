"""Deployment capacity, control policy, and server protocol limits.

Wire-format values shared with the client are in sglang.srt.memory.protocol.
"""

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, fields

# Tokenizer -> worker control round trip.
CONTROL_TIMEOUT_SECONDS = 180
# Wait for a cancelled or finished request to leave the worker (and its KV).
RETIRE_TIMEOUT_SECONDS = 30
RETIRE_POLL_SECONDS = 0.01
# String arguments of /memt/control (lease, transaction, request ID, file).
MAX_CONTROL_ARGUMENT_LENGTH = 512
# Commit requests per transaction before it must be published or aborted.
MAX_TRANSACTION_RECEIPTS = 1024
# Snapshot file names: [A-Za-z0-9_.-]{1,MAX_SNAPSHOT_NAME_LENGTH}.safetensors.
MAX_SNAPSHOT_NAME_LENGTH = 120
# Largest single SSE event accepted from the native stream.
MAX_SSE_EVENT_BYTES = 16 * 1024 * 1024


def control_timeout_seconds():
    """Deployment timeout; independent of model structure and memory capacity."""
    value = float(
        os.environ.get("MEMT_CONTROL_TIMEOUT_SECONDS", CONTROL_TIMEOUT_SECONDS)
    )
    if not math.isfinite(value) or value <= 0:
        raise ValueError("MEMT_CONTROL_TIMEOUT_SECONDS must be finite and positive")
    return value


@dataclass(frozen=True)
class RuntimeConfig:
    max_sessions_per_rank: int = 1
    max_inflight_commits_per_rank: int = 1
    min_kv_tokens: int = 1

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) is not int or value < 1:
                raise ValueError(
                    f"memt_runtime.{field.name} must be a positive integer"
                )

    @classmethod
    def from_hf_config(cls, hf_config) -> "RuntimeConfig":
        # SGLang v0.5.16 (fdebc938f7f4d16fe6b9f55dcd9a767cf0899ea1):
        # configs/model_config.py:274-291 keeps the outer HF config;
        # utils/hf_transformers/config.py:256-257 applies a shallow update.
        # Never read runtime fields from memt or from a nested text_config.
        value = (
            hf_config.get("memt_runtime")
            if isinstance(hf_config, Mapping)
            else getattr(hf_config, "memt_runtime", None)
        )
        if not isinstance(value, Mapping):
            raise ValueError("HF config requires a top-level memt_runtime object")
        expected = {field.name for field in fields(cls)}
        missing, unknown = expected - value.keys(), value.keys() - expected
        if missing or unknown:
            raise ValueError(
                "Invalid memt_runtime fields: "
                f"missing={sorted(missing)}, unknown={sorted(unknown, key=str)}"
            )
        return cls(**value)


MIGRATION_ACTIONS = frozenset({"evict", "restore", "ensure_gpu", "make_gpu_room"})

# Memory management policy. ``lru`` is the standard least-recently-used;
# ``economic`` uses the cost ledger (rho/net benefit) to rank sessions.
POLICIES = frozenset({"lru", "economic"})


def memory_policy():
    value = os.environ.get("MEMT_POLICY", "lru").strip().lower()
    if value not in POLICIES:
        raise ValueError("MEMT_POLICY must be 'lru' or 'economic'")
    return value


# Slot allocation policy. ``lazy`` allocates a Published GPU slot on first use and
# permits host residency/eviction; ``baseline`` reserves one slot per session at
# create time and never migrates, which is the pre-existing MemT behaviour.
SLOT_POLICIES = frozenset({"lazy", "baseline"})


def slot_policy():
    value = os.environ.get("MEMT_SLOT_POLICY", "lazy").strip().lower()
    if value not in SLOT_POLICIES:
        raise ValueError("MEMT_SLOT_POLICY must be 'lazy' or 'baseline'")
    return value


def lazy_slots_enabled():
    return slot_policy() == "lazy"


def host_capacity_bytes():
    if not lazy_slots_enabled():
        # The baseline never moves published state off the GPU.
        return 0
    value = int(os.environ.get("MEMT_MAX_HOST_STATE_BYTES", "0"))
    if value < 0:
        raise ValueError("MEMT_MAX_HOST_STATE_BYTES must be nonnegative")
    return value


def gpu_published_slots(logical_sessions):
    if not lazy_slots_enabled():
        # The baseline keeps one published slot per logical session.
        return logical_sessions
    slots = int(os.environ.get("MEMT_MAX_GPU_PUBLISHED_SLOTS", str(logical_sessions)))
    if not 1 <= slots <= logical_sessions:
        raise ValueError(
            "MEMT_MAX_GPU_PUBLISHED_SLOTS is outside the logical session limit"
        )
    return slots


def auto_eviction_enabled():
    mode = os.environ.get("MEMT_AUTO_EVICT", "0")
    if mode not in {"0", "1"}:
        raise ValueError("MEMT_AUTO_EVICT must be 0 or 1")
    return mode == "1" and host_capacity_bytes() > 0


def prefetch_enabled():
    """Let the background optimizer restore idle sessions it judges cheap."""
    mode = os.environ.get("MEMT_AUTO_PREFETCH", "0")
    if mode not in {"0", "1"}:
        raise ValueError("MEMT_AUTO_PREFETCH must be 0 or 1")
    return mode == "1" and host_capacity_bytes() > 0


def coordinated_admission(envelope):
    return (
        envelope.get("action") in {"begin", "prepare"}
        and envelope.get("admission_id") is not None
    )
