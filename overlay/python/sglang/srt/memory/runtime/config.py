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



class Config:
    @staticmethod
    def control_timeout_seconds():
        """Deployment timeout; independent of model structure and memory capacity."""
        value = float(
            os.environ.get("MEMT_CONTROL_TIMEOUT_SECONDS", CONTROL_TIMEOUT_SECONDS)
        )
        if not math.isfinite(value) or value <= 0:
            raise ValueError("MEMT_CONTROL_TIMEOUT_SECONDS must be finite and positive")
        return value

    @staticmethod
    def slot_policy():
        value = os.environ.get("MEMT_SLOT_POLICY", "lazy").strip().lower()
        if value not in SLOT_POLICIES:
            raise ValueError("MEMT_SLOT_POLICY must be 'lazy' or 'baseline'")
        return value

    @staticmethod
    def lazy_slots_enabled():
        return slot_policy() == "lazy"

    @staticmethod
    def host_capacity_bytes():
        if not lazy_slots_enabled():
            # The baseline never moves published state off the GPU.
            return 0
        value = int(os.environ.get("MEMT_MAX_HOST_STATE_BYTES", "0"))
        if value < 0:
            raise ValueError("MEMT_MAX_HOST_STATE_BYTES must be nonnegative")
        return value

    @staticmethod
    def gpu_state_budget_bytes():
        """Storage the published tier may hold, in bytes; 0 means uncapped."""
        raw = os.environ.get("MEMT_MAX_GPU_STATE_BYTES", "").strip()
        if not raw:
            return 0
        value = int(raw)
        if value < 0:
            raise ValueError("MEMT_MAX_GPU_STATE_BYTES must be nonnegative")
        return value

    @staticmethod
    def gpu_state_autosize_enabled():
        """Let a GPU state byte budget size the resident pool up to max sessions."""
        raw = os.environ.get("MEMT_GPU_STATE_AUTOSIZE", "0").strip()
        if raw not in {"0", "1"}:
            raise ValueError("MEMT_GPU_STATE_AUTOSIZE must be 0 or 1")
        if raw == "1" and not lazy_slots_enabled():
            raise ValueError("MEMT_GPU_STATE_AUTOSIZE requires MEMT_SLOT_POLICY=lazy")
        return raw == "1"

    @staticmethod
    def effective_resident_slots(resident_slots, session_bytes, *, max_sessions=None):
        """Resolve the worker's resident pool.

        By default the declared resident pool is the hard cap and a GPU state byte
        budget may only shrink it. With ``MEMT_GPU_STATE_AUTOSIZE=1`` the byte
        budget may also grow it, bounded by ``max_sessions`` (the logical session
        count), so deployments size residency from state bytes instead of a fixed
        slot count.
        """
        if type(resident_slots) is not int or resident_slots < 1:
            raise ValueError("resident_slots must be a positive integer")
        if session_bytes is not None and (
            type(session_bytes) is not int or session_bytes < 1
        ):
            raise ValueError("session_bytes must be a positive integer")
        if max_sessions is not None and (
            type(max_sessions) is not int or max_sessions < 1
        ):
            raise ValueError("max_sessions must be a positive integer")
        budget = gpu_state_budget_bytes()
        autosize = gpu_state_autosize_enabled()
        if not budget or not session_bytes:
            return resident_slots
        fits = max(1, budget // session_bytes)
        if autosize:
            upper = max_sessions if max_sessions is not None else resident_slots
            return min(upper, fits)
        return min(resident_slots, fits)

    @staticmethod
    def adaptive_budget_enabled():
        """Let observations adjust the published working-set budget online.

        Enabled by default as part of the 24-slot baseline; set
        ``MEMT_ADAPTIVE_BUDGET=0`` to use a static published budget.
        """
        raw = os.environ.get("MEMT_ADAPTIVE_BUDGET", "1").strip()
        if raw not in {"0", "1"}:
            raise ValueError("MEMT_ADAPTIVE_BUDGET must be 0 or 1")
        if raw == "1" and not lazy_slots_enabled():
            raise ValueError("MEMT_ADAPTIVE_BUDGET requires MEMT_SLOT_POLICY=lazy")
        return raw == "1"

    @staticmethod
    def _adaptive_env_int(name, default, *, minimum=0):
        raw = os.environ.get(name, "").strip()
        if not raw:
            value = default
        else:
            try:
                value = int(raw)
            except ValueError as error:
                raise ValueError(f"{name} must be an integer") from error
        if value < minimum:
            raise ValueError(f"{name} must be >= {minimum}")
        return value

    @staticmethod
    def adaptive_budget_interval_ms():
        return _adaptive_env_int("MEMT_ADAPTIVE_BUDGET_INTERVAL_MS", 200, minimum=10)

    @staticmethod
    def adaptive_budget_min_slots():
        return _adaptive_env_int("MEMT_ADAPTIVE_BUDGET_MIN_SLOTS", 8, minimum=1)

    @staticmethod
    def adaptive_budget_initial_slots():
        """Initial operating budget; 0 starts at the provisioned ceiling."""
        return _adaptive_env_int("MEMT_ADAPTIVE_BUDGET_INITIAL_SLOTS", 8, minimum=0)

    @staticmethod
    def adaptive_budget_step_slots():
        return _adaptive_env_int("MEMT_ADAPTIVE_BUDGET_STEP_SLOTS", 1, minimum=1)

    @staticmethod
    def adaptive_budget_cooldown_ticks():
        return _adaptive_env_int("MEMT_ADAPTIVE_BUDGET_COOLDOWN_TICKS", 3, minimum=1)

    @staticmethod
    def adaptive_budget_low_ticks():
        return _adaptive_env_int("MEMT_ADAPTIVE_BUDGET_LOW_TICKS", 10, minimum=1)

    @staticmethod
    def adaptive_budget_high_wait_ms():
        raw = os.environ.get("MEMT_ADAPTIVE_BUDGET_HIGH_WAIT_MS", "").strip()
        value = 100.0 if not raw else float(raw)
        if not math.isfinite(value) or value <= 0:
            raise ValueError("MEMT_ADAPTIVE_BUDGET_HIGH_WAIT_MS must be positive")
        return value

    @staticmethod
    def adaptive_budget_high_occupancy():
        raw = os.environ.get("MEMT_ADAPTIVE_BUDGET_HIGH_OCCUPANCY", "").strip()
        value = 0.85 if not raw else float(raw)
        if not 0 < value <= 1:
            raise ValueError("MEMT_ADAPTIVE_BUDGET_HIGH_OCCUPANCY must be in (0, 1]")
        return value

    @staticmethod
    def adaptive_budget_low_occupancy():
        raw = os.environ.get("MEMT_ADAPTIVE_BUDGET_LOW_OCCUPANCY", "").strip()
        value = 0.35 if not raw else float(raw)
        if not 0 <= value < 1:
            raise ValueError("MEMT_ADAPTIVE_BUDGET_LOW_OCCUPANCY must be in [0, 1)")
        return value

    @staticmethod
    def adaptive_initial_published_budget(provisioned_slots):
        """Initial operating budget for the adaptive controller (startup helper)."""
        if type(provisioned_slots) is not int or provisioned_slots < 1:
            raise ValueError("provisioned_slots must be a positive integer")
        if not adaptive_budget_enabled():
            return provisioned_slots
        floor = min(adaptive_budget_min_slots(), provisioned_slots)
        initial = adaptive_budget_initial_slots()
        if initial <= 0:
            return provisioned_slots
        return max(floor, min(provisioned_slots, initial))

    @staticmethod
    def adaptive_eviction_enabled():
        """Let observations tune VDQ victim ranking (default off)."""
        raw = os.environ.get("MEMT_ADAPTIVE_EVICTION", "0").strip()
        if raw not in {"0", "1"}:
            raise ValueError("MEMT_ADAPTIVE_EVICTION must be 0 or 1")
        return raw == "1"

    @staticmethod
    def adaptive_eviction_interval_ms():
        return _adaptive_env_int("MEMT_ADAPTIVE_EVICTION_INTERVAL_MS", 2000, minimum=10)

    @staticmethod
    def adaptive_eviction_calm_ticks():
        return _adaptive_env_int("MEMT_ADAPTIVE_EVICTION_CALM_TICKS", 3, minimum=1)

    @staticmethod
    def adaptive_eviction_high_wait_ms():
        raw = os.environ.get("MEMT_ADAPTIVE_EVICTION_HIGH_WAIT_MS", "").strip()
        value = 100.0 if not raw else float(raw)
        if not math.isfinite(value) or value <= 0:
            raise ValueError("MEMT_ADAPTIVE_EVICTION_HIGH_WAIT_MS must be positive")
        return value

    @staticmethod
    def adaptive_eviction_high_occupancy():
        raw = os.environ.get("MEMT_ADAPTIVE_EVICTION_HIGH_OCCUPANCY", "").strip()
        value = 0.85 if not raw else float(raw)
        if not 0 < value <= 1:
            raise ValueError("MEMT_ADAPTIVE_EVICTION_HIGH_OCCUPANCY must be in (0, 1]")
        return value

    @staticmethod
    def adaptive_eviction_balance_threshold_s():
        raw = os.environ.get(
            "MEMT_ADAPTIVE_EVICTION_BALANCE_THRESHOLD_S", ""
        ).strip()
        value = 0.005 if not raw else float(raw)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(
                "MEMT_ADAPTIVE_EVICTION_BALANCE_THRESHOLD_S must be positive"
            )
        return value

    @staticmethod
    def adaptive_eviction_pingpong_window_s():
        raw = os.environ.get(
            "MEMT_ADAPTIVE_EVICTION_PINGPONG_WINDOW_MS", ""
        ).strip()
        value = 5000.0 if not raw else float(raw)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(
                "MEMT_ADAPTIVE_EVICTION_PINGPONG_WINDOW_MS must be positive"
            )
        return value / 1000.0

    @staticmethod
    def gpu_published_slots(logical_sessions, resident_slots=None, session_bytes=None):
        if not lazy_slots_enabled():
            # The baseline keeps one published slot per logical session, capped by
            # the resident pool L1 declares.
            if resident_slots is None:
                return logical_sessions
            return min(logical_sessions, resident_slots)
        cap = (
            logical_sessions
            if resident_slots is None
            else min(logical_sessions, resident_slots)
        )
        slots = None
        declared = os.environ.get("MEMT_MAX_GPU_PUBLISHED_SLOTS", "").strip()
        if declared:
            slots = int(declared)
            if not 1 <= slots <= logical_sessions:
                raise ValueError(
                    "MEMT_MAX_GPU_PUBLISHED_SLOTS is outside the logical session limit"
                )
        budget = gpu_state_budget_bytes()
        if budget and session_bytes:
            # A byte budget lowers the published slot count; it can never raise it
            # above the declared resident pool.
            fits = max(1, budget // session_bytes)
            slots = fits if slots is None else min(slots, fits)
        if slots is None:
            slots = cap
        # The resident pool is the hard cap on published slots, whatever the
        # environment asks for.
        return min(slots, cap)

    @staticmethod
    def auto_eviction_enabled():
        mode = os.environ.get("MEMT_AUTO_EVICT", "0")
        if mode not in {"0", "1"}:
            raise ValueError("MEMT_AUTO_EVICT must be 0 or 1")
        return mode == "1" and host_capacity_bytes() > 0

    @staticmethod
    def kv_pressure_reclaim_enabled():
        """Reclaim an idle session's KV when a prefill cannot get tokens.

        Independent of Mem placement: the matrix stays wherever it is and only the
        physical KV rows are returned, least-recently-used idle session first.
        """
        mode = os.environ.get("MEMT_KV_PRESSURE_RECLAIM", "0")
        if mode not in {"0", "1"}:
            raise ValueError("MEMT_KV_PRESSURE_RECLAIM must be 0 or 1")
        return mode == "1"

    @staticmethod
    def prefetch_enabled():
        """Let the background optimizer restore idle sessions it judges cheap."""
        mode = os.environ.get("MEMT_AUTO_PREFETCH", "0")
        if mode not in {"0", "1"}:
            raise ValueError("MEMT_AUTO_PREFETCH must be 0 or 1")
        return mode == "1" and host_capacity_bytes() > 0

    @staticmethod
    def coordinated_admission(envelope):
        return (
            envelope.get("action") in {"begin", "prepare"}
            and envelope.get("admission_id") is not None
        )

    @staticmethod
    def _boolean_env(name, default=False):
        value = os.environ.get(name, "1" if default else "0")
        if value not in {"0", "1"}:
            raise ValueError(f"{name} must be 0 or 1")
        return value == "1"

_adaptive_env_int = Config._adaptive_env_int
_boolean_env = Config._boolean_env
adaptive_budget_cooldown_ticks = Config.adaptive_budget_cooldown_ticks
adaptive_budget_enabled = Config.adaptive_budget_enabled
adaptive_budget_high_occupancy = Config.adaptive_budget_high_occupancy
adaptive_budget_high_wait_ms = Config.adaptive_budget_high_wait_ms
adaptive_budget_initial_slots = Config.adaptive_budget_initial_slots
adaptive_budget_interval_ms = Config.adaptive_budget_interval_ms
adaptive_budget_low_occupancy = Config.adaptive_budget_low_occupancy
adaptive_budget_low_ticks = Config.adaptive_budget_low_ticks
adaptive_budget_min_slots = Config.adaptive_budget_min_slots
adaptive_budget_step_slots = Config.adaptive_budget_step_slots
adaptive_eviction_balance_threshold_s = Config.adaptive_eviction_balance_threshold_s
adaptive_eviction_calm_ticks = Config.adaptive_eviction_calm_ticks
adaptive_eviction_enabled = Config.adaptive_eviction_enabled
adaptive_eviction_high_occupancy = Config.adaptive_eviction_high_occupancy
adaptive_eviction_high_wait_ms = Config.adaptive_eviction_high_wait_ms
adaptive_eviction_interval_ms = Config.adaptive_eviction_interval_ms
adaptive_eviction_pingpong_window_s = Config.adaptive_eviction_pingpong_window_s
adaptive_initial_published_budget = Config.adaptive_initial_published_budget
auto_eviction_enabled = Config.auto_eviction_enabled
control_timeout_seconds = Config.control_timeout_seconds
coordinated_admission = Config.coordinated_admission
effective_resident_slots = Config.effective_resident_slots
gpu_published_slots = Config.gpu_published_slots
gpu_state_autosize_enabled = Config.gpu_state_autosize_enabled
gpu_state_budget_bytes = Config.gpu_state_budget_bytes
host_capacity_bytes = Config.host_capacity_bytes
kv_pressure_reclaim_enabled = Config.kv_pressure_reclaim_enabled
lazy_slots_enabled = Config.lazy_slots_enabled
prefetch_enabled = Config.prefetch_enabled
slot_policy = Config.slot_policy



# L1: the three pools a deployment declares up front. Resident slots hold the
# published working set on the GPU and are the hard cap (a GPU state byte budget
# may only shrink them), candidate slots bound in-flight transactions, host slots
# are the minimum cold/replica/restore-scratch tier (raised when the session
# count needs more), and kv_units is the minimum native KV capacity validated at
# startup — not a per-session reservation or a runtime cap. Defaults are the
# converged 24-slot production baseline (24/2/32/3477) with the adaptive budget
# starting at 8 slots and growing up to the 24-slot resident ceiling; they are
# configuration, never derived from the model or the workload.
TRI_POOL_FIELDS = ("resident_slots", "candidate_slots", "host_slots", "kv_units")


@dataclass(frozen=True)
class RuntimeConfig:
    max_sessions_per_rank: int = 1
    max_inflight_commits_per_rank: int = 1
    min_kv_tokens: int = 1
    resident_slots: int = 24
    candidate_slots: int = 2
    host_slots: int = 32
    kv_units: int = 3477

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) is not int or value < 1:
                raise ValueError(
                    f"memt_runtime.{field.name} must be a positive integer"
                )
        # Only automatic tiering may oversubscribe logical sessions. The
        # candidate pool always bounds concurrent transactions.
        if self.max_sessions_per_rank > self.resident_slots and not (
            lazy_slots_enabled() and auto_eviction_enabled()
        ):
            raise ValueError(
                "memt_runtime.resident_slots is the hard cap on session slots: "
                f"max_sessions_per_rank={self.max_sessions_per_rank} > "
                f"resident_slots={self.resident_slots}"
            )
        if self.max_inflight_commits_per_rank > self.candidate_slots:
            raise ValueError(
                "memt_runtime.candidate_slots is the hard cap on concurrent "
                "commits: max_inflight_commits_per_rank="
                f"{self.max_inflight_commits_per_rank} > "
                f"candidate_slots={self.candidate_slots}"
            )

    def pools(self) -> dict:
        """The declared tri-pool shape, as reported by /memt/capabilities."""
        return {name: getattr(self, name) for name in TRI_POOL_FIELDS}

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
        # The tri-pool shape is optional so existing deployments keep working;
        # everything else stays mandatory.
        required = expected - set(TRI_POOL_FIELDS)
        missing, unknown = required - value.keys(), value.keys() - expected
        if missing or unknown:
            raise ValueError(
                "Invalid memt_runtime fields: "
                f"missing={sorted(missing)}, unknown={sorted(unknown, key=str)}"
            )
        return cls(**value)


MIGRATION_ACTIONS = frozenset({"evict", "restore", "ensure_gpu", "make_gpu_room"})


# The victim-ranking policy and its knobs live in ``memory.params``; this module
# only keeps the runtime toggles that gate the tier manager itself.


# Slot allocation policy. ``lazy`` allocates a Published GPU slot on first use and
# permits host residency/eviction; ``baseline`` reserves one slot per session at
# create time and never migrates, which is the pre-existing MemT behaviour.
SLOT_POLICIES = frozenset({"lazy", "baseline"})
































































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
