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


def kv_pressure_reclaim_enabled():
    """Reclaim an idle session's KV when a prefill cannot get tokens.

    Independent of Mem placement: the matrix stays wherever it is and only the
    physical KV rows are returned, least-recently-used idle session first.
    """
    mode = os.environ.get("MEMT_KV_PRESSURE_RECLAIM", "0")
    if mode not in {"0", "1"}:
        raise ValueError("MEMT_KV_PRESSURE_RECLAIM must be 0 or 1")
    return mode == "1"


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


def _boolean_env(name, default=False):
    value = os.environ.get(name, "1" if default else "0")
    if value not in {"0", "1"}:
        raise ValueError(f"{name} must be 0 or 1")
    return value == "1"


@dataclass(frozen=True)
class ShadowKVConfig:
    """Optional candidate-memory prefill, independently of MemT placement."""

    enabled: bool = False
    prefix_source: str = "session_or_text"
    prefix_text: str = ""
    prefix_tokens: int = 8192
    max_inflight: int = 1
    max_slots: int = 1
    idle_only: bool = True
    # Admission control: a warm-up must pass the pure model in
    # memory/shadow_admission.py before it may use the GPU.
    min_prefix_tokens: int = 256
    max_warm_ms: float = 0.0
    min_hit_rate: float = 0.0
    # Cold start: with no samples the estimate rejects every candidate, so its
    # warm-ups can never be observed. The first N attempts per session explore
    # with a prior instead of deadlocking on the missing signal.
    bootstrap_warmups: int = 0
    bootstrap_reuse: float = 0.5
    gpu_budget_ms_per_s: float = 500.0
    dry_run: bool = False
    # Preemptible warm-up: the largest prefill a candidate may occupy before it
    # yields at a chunk boundary. 0 restores one uninterrupted prefill.
    chunk_tokens: int = 1024
    # Simulation-only stand-ins for a client hint channel that does not exist
    # yet. Production leaves both at 0, which makes admission reject every
    # candidate with "no_reuse_signal".
    sim_reuse: float = 0.0
    sim_window_ms: float = 0.0
    # Without a client-declared window, infer it from the idle gap between a
    # publish and the session's next request. Off by default so a fixed
    # experiment keeps using its simulated window.
    observe_window: bool = False
    # Cumulative GPU milliseconds exploration may spend across all sessions.
    # 0 keeps only the per-session bootstrap bound. Exploration is also refused
    # unless completion is certain, so it never manufactures its own failures.
    explore_gpu_ms: float = 0.0

    @classmethod
    def from_env(cls):
        source = os.environ.get("MEMT_SHADOW_KV_PREFIX_SOURCE", "session_or_text")
        if source not in {"session", "text", "session_or_text"}:
            raise ValueError(
                "MEMT_SHADOW_KV_PREFIX_SOURCE must be session, text, or session_or_text"
            )
        numbers = {}
        for name, default in (
            ("MEMT_SHADOW_KV_PREFIX_TOKENS", 8192),
            ("MEMT_SHADOW_KV_MAX_INFLIGHT", 1),
            ("MEMT_SHADOW_KV_MAX_SLOTS", 1),
        ):
            value = int(os.environ.get(name, str(default)))
            if value < 1:
                raise ValueError(f"{name} must be a positive integer")
            numbers[name] = value
        min_prefix = int(os.environ.get("MEMT_SHADOW_KV_MIN_PREFIX_TOKENS", "256"))
        if min_prefix < 1:
            raise ValueError("MEMT_SHADOW_KV_MIN_PREFIX_TOKENS must be positive")
        max_warm = float(os.environ.get("MEMT_SHADOW_KV_MAX_WARM_MS", "0"))
        if max_warm < 0:
            raise ValueError("MEMT_SHADOW_KV_MAX_WARM_MS must not be negative")
        min_hit_rate = float(os.environ.get("MEMT_SHADOW_KV_MIN_HIT_RATE", "0"))
        if not 0 <= min_hit_rate <= 1:
            raise ValueError("MEMT_SHADOW_KV_MIN_HIT_RATE must be within [0, 1]")
        bootstrap = int(os.environ.get("MEMT_SHADOW_KV_BOOTSTRAP_WARMUPS", "0"))
        if bootstrap < 0:
            raise ValueError("MEMT_SHADOW_KV_BOOTSTRAP_WARMUPS must not be negative")
        if bootstrap:
            from sglang.srt.memory.shadow_admission import MIN_SAMPLES_FOR_PREDICTION

            if bootstrap < MIN_SAMPLES_FOR_PREDICTION:
                raise ValueError(
                    "MEMT_SHADOW_KV_BOOTSTRAP_WARMUPS must be 0 or at least "
                    f"{MIN_SAMPLES_FOR_PREDICTION}: fewer explorations can never "
                    "produce enough samples for the measured estimate"
                )
        bootstrap_reuse = float(os.environ.get("MEMT_SHADOW_KV_BOOTSTRAP_REUSE", "0.5"))
        if not 0 < bootstrap_reuse <= 1:
            raise ValueError("MEMT_SHADOW_KV_BOOTSTRAP_REUSE must be within (0, 1]")
        budget = float(os.environ.get("MEMT_SHADOW_KV_GPU_BUDGET_MS_PER_S", "500"))
        if budget < 0:
            raise ValueError("MEMT_SHADOW_KV_GPU_BUDGET_MS_PER_S must not be negative")
        chunk = int(os.environ.get("MEMT_SHADOW_KV_CHUNK_TOKENS", "1024"))
        if chunk < 0:
            raise ValueError("MEMT_SHADOW_KV_CHUNK_TOKENS must not be negative")
        explore = float(os.environ.get("MEMT_SHADOW_KV_EXPLORE_GPU_MS", "0"))
        if explore < 0:
            raise ValueError("MEMT_SHADOW_KV_EXPLORE_GPU_MS must not be negative")
        return cls(
            enabled=_boolean_env("MEMT_SHADOW_KV"),
            prefix_source=source,
            prefix_text=os.environ.get("MEMT_SHADOW_KV_PREFIX_TEXT", ""),
            prefix_tokens=numbers["MEMT_SHADOW_KV_PREFIX_TOKENS"],
            max_inflight=numbers["MEMT_SHADOW_KV_MAX_INFLIGHT"],
            max_slots=numbers["MEMT_SHADOW_KV_MAX_SLOTS"],
            idle_only=_boolean_env("MEMT_SHADOW_KV_IDLE_ONLY", True),
            min_prefix_tokens=min_prefix,
            max_warm_ms=max_warm,
            min_hit_rate=min_hit_rate,
            bootstrap_warmups=bootstrap,
            bootstrap_reuse=bootstrap_reuse,
            explore_gpu_ms=explore,
            gpu_budget_ms_per_s=budget,
            dry_run=_boolean_env("MEMT_SHADOW_KV_DRY_RUN"),
            chunk_tokens=chunk,
            sim_reuse=float(os.environ.get("MEMT_SHADOW_KV_SIM_REUSE", "0")),
            sim_window_ms=float(os.environ.get("MEMT_SHADOW_KV_SIM_WINDOW_MS", "0")),
            observe_window=_boolean_env("MEMT_SHADOW_KV_OBSERVE_WINDOW"),
        )
