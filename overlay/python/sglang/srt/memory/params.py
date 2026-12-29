"""Unified hyperparameters for the memory decision layer.

Every scheduler algorithm reads its numbers from here, so a run is reproduced
by its environment alone: the policy choice (``lru`` / ``economic`` / ``vdq``),
the admission objectives, the online cost priors and the transfer prices.

The module imports nothing from the server: a tool can price an action or
validate a launch without loading SGLang, torch or a model.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

# Victim-ranking algorithms. Fair policies use published GPU slots, the same
# resource the simulator's DRF and Space-Fair policies divide among tenants.
POLICIES = frozenset({"lru", "economic", "vdq", "drf", "space-fair"})



class ParamsOps:
    @staticmethod
    def _int(name: str, default: int) -> int:
        value = int(os.environ.get(name, str(default)))
        if value < 1:
            raise ValueError(f"{name} must be a positive integer")
        return value

    @staticmethod
    def _float(name: str, default: float) -> float:
        value = float(os.environ.get(name, str(default)))
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative")
        return value

    @staticmethod
    def _bool(name: str, default: bool = False) -> bool:
        value = os.environ.get(name, "1" if default else "0")
        if value not in {"0", "1"}:
            raise ValueError(f"{name} must be 0 or 1")
        return value == "1"

    @staticmethod
    def tenant_weights_from_env() -> dict[str, float]:
        """Positive tenant weights shared by fair eviction and interference."""
        raw = os.environ.get("MEMT_TENANT_WEIGHTS", "").strip()
        if not raw:
            return {}
        try:
            values = json.loads(raw)
        except json.JSONDecodeError as error:
            raise ValueError("MEMT_TENANT_WEIGHTS must be a JSON object") from error
        if not isinstance(values, dict):
            raise ValueError("MEMT_TENANT_WEIGHTS must be a JSON object")
        weights = {}
        for tenant, weight in values.items():
            if (
                not tenant
                or isinstance(weight, bool)
                or not isinstance(weight, (int, float))
                or not math.isfinite(weight)
                or weight <= 0
            ):
                raise ValueError("MEMT_TENANT_WEIGHTS values must be positive numbers")
            weights[tenant] = float(weight)
        return weights

    @staticmethod
    def policy_from_env() -> str:
        """Which victim-ranking algorithm the resource manager should build."""
        value = os.environ.get("MEMT_POLICY", "lru").strip().lower()
        if value not in POLICIES:
            raise ValueError(
                "MEMT_POLICY must be 'lru', 'economic', 'vdq', 'drf' or 'space-fair'"
            )
        return value

_bool = ParamsOps._bool
_float = ParamsOps._float
_int = ParamsOps._int
policy_from_env = ParamsOps.policy_from_env
tenant_weights_from_env = ParamsOps.tenant_weights_from_env











@dataclass(frozen=True)
class Params:
    # Victim-ranking algorithm; independent of whether VDQ admission is on.
    policy: str = "lru"
    # Empty means every active tenant has weight one. Unconfigured tenants
    # joining a weighted run also receive weight one.
    tenant_weights: dict[str, float] = field(default_factory=dict)
    enabled: bool = False
    multi_version: bool = False
    physical_kv: bool = False
    # Widest decode batch the scheduler may keep running at once.
    decode_width: int = 8
    # At most this many requests of one tenant may be admitted together.
    max_per_tenant: int = 2
    # Lead threshold for tie-breaking in slo_first, eligibility in joint218.
    window_ms: float = 50.0
    # Objectives the admission order is meant to protect.
    ttft_ms: float | None = 120.0
    gap_ms: float | None = 55.0
    # Online calibration: c <- c + alpha * clip(observed - c, +-clip * c).
    # Adaptive gain damps noisy keys and accelerates persistent regime changes.
    alpha: float = 0.2
    clip: float = 0.25
    adaptive_cost: bool = True
    cost_noise_target: float = 0.10
    cost_change_threshold: float = 0.10
    cost_change_samples: int = 3
    cost_error_beta: float = 0.2
    # KV hold is priced per token-second, normalised by this base length.
    kv_weight: float = 0.5
    kv_base: int = 191
    # A session whose successor is already queued gets this much head start.
    chain_bonus_ms: float = 60.0
    # Opportunity protection threshold; not a hard skip cap in slo_first.
    max_deferrals: int = 2
    # Price every action class (prefill, commit, publish, restore, write-back)
    # into the admission and ordering score, not just the prefill.
    cost_aware: bool = False
    # Tenant fairness guard on the native admission/dispatch path: per-tenant
    # width, leading-quantity window, bounded deferrals and deadline
    # back-pressure. Off by default; the native loop is unchanged without it.
    fair_guard: bool = False
    # Resource-ledger fairness scheduling: turn the tenant resource ledger's
    # share ratio into bounded ordering/admission priority. Off by default;
    # requires VDQ or FairGuard to be active.
    fair_scheduling: bool = False
    fairness_interval_ms: float = 1000.0
    fairness_halflife_ms: float = 10000.0
    fairness_over_ratio: float = 1.5
    fairness_under_ratio: float = 0.67
    fairness_min_queries: int = 2
    # The ledger only remembers recent service, so tenants with different
    # offered load (high/medium/low frequency) are compared on rate rather than
    # lifetime spend. Half-life in milliseconds; 0 disables the decay.
    ledger_halflife_ms: float = 2000.0
    # Migration priors for victim scoring (write back / restore one session).
    writeback_ms: float = 20.0
    restore_ms: float = 20.0
    # Initial action priors; replaced by observations after the first steps.
    prefill_short_ms: float = 30.0
    prefill_long_ms: float = 60.0
    decode_ms: float = 12.0
    commit_short_ms: float = 30.0
    commit_long_ms: float = 60.0
    # A commit's second half: the publish control round trip, priced so the
    # commit a session pays for is not just its prefill.
    publish_ms: float = 20.0
    # Inputs at or below this length use the short action class.
    short_tokens: int = 64

    # The former ordering remains available for controlled comparisons.
    objective: str = "slo_first"

    slo_profile: str = "fixed"

    def first_ms(self, req):
        if self.objective == "tail":
            raise RuntimeError("No per-request SLO exists in tail mode")
        from sglang.srt.memory.slo import ttft_budget_ms
        n = len(getattr(req, "origin_input_ids", ()) or ())
        return ttft_budget_ms(n, self.ttft_ms, self.slo_profile)

    def __post_init__(self):
        if self.objective == "tail":
            if (self.slo_profile, self.ttft_ms, self.gap_ms) != ("off", None, None):
                raise ValueError("tail requires disabled latency thresholds")
        else:
            if self.slo_profile not in {"fixed","length"}:
                raise ValueError("MEMT_VDQ_SLO_PROFILE must be fixed or length")
            if (not math.isfinite(self.ttft_ms) or self.ttft_ms<=0 or
                    not math.isfinite(self.gap_ms) or self.gap_ms<=0):
                raise ValueError("SLO budgets must be finite and positive")
            if self.objective not in {"joint218", "slo_first", "slack_fit", "slot_fit"}:
                raise ValueError("MEMT_VDQ_OBJECTIVE must be tail, joint218, slo_first, slack_fit or slot_fit")
        if (
            not math.isfinite(self.fairness_interval_ms)
            or self.fairness_interval_ms <= 0
            or not math.isfinite(self.fairness_halflife_ms)
            or self.fairness_halflife_ms <= 0
        ):
            raise ValueError("fairness interval and half-life must be positive")
        if not (
            0 < self.fairness_under_ratio < 1
            and self.fairness_over_ratio > 1
            and self.fairness_under_ratio < self.fairness_over_ratio
        ):
            raise ValueError(
                "fairness ratios must satisfy 0 < under < 1 < over"
            )
        if self.fairness_min_queries < 1:
            raise ValueError("fairness min queries must be positive")
        if (
            not math.isfinite(self.cost_noise_target)
            or self.cost_noise_target < 0
            or not math.isfinite(self.cost_change_threshold)
            or self.cost_change_threshold < 0
        ):
            raise ValueError("cost calibration targets must be finite and non-negative")
        if self.cost_change_samples < 1:
            raise ValueError("cost change samples must be positive")
        if not 0 < self.cost_error_beta <= 1:
            raise ValueError("cost error beta must be in (0, 1]")

    @classmethod
    def from_env(cls) -> "Params":
        enabled = _bool("MEMT_VDQ")
        objective = os.environ.get("MEMT_VDQ_OBJECTIVE",
                                   "tail" if os.environ.get("MEMT_VDQ_SLO_PROFILE","").strip().lower()=="off" else "slack_fit" if enabled else "slo_first").strip().lower()
        tail = objective == "tail"
        if tail and ({"MEMT_VDQ_TTFT_MS", "MEMT_VDQ_GAP_MS"} & os.environ.keys()):
            raise ValueError("Remove fixed TTFT and gap budgets in tail mode")
        profile = os.environ.get("MEMT_VDQ_SLO_PROFILE",
                                 "off" if tail else "length" if objective in ("slack_fit","slot_fit") else "fixed").strip().lower()
        return cls(
            slo_profile=profile,
            policy=policy_from_env(),
            objective=objective,
            tenant_weights=tenant_weights_from_env(),
            enabled=enabled,
            multi_version=_bool("MEMT_VDQ_MULTIVERSION"),
            physical_kv=_bool("MEMT_VDQ_PHYSICAL_KV"),
            decode_width=_int("MEMT_VDQ_DECODE_WIDTH", 8),
            max_per_tenant=_int("MEMT_VDQ_MAX_PER_TENANT", 2),
            window_ms=_float("MEMT_VDQ_WINDOW_MS", 50.0),
            ttft_ms=None if tail else _float("MEMT_VDQ_TTFT_MS", 120.0),
            gap_ms=None if tail else _float("MEMT_VDQ_GAP_MS", 120.0 if profile=="length" else 55.0),
            alpha=_float("MEMT_VDQ_ALPHA", 0.2),
            clip=_float("MEMT_VDQ_CLIP", 0.25),
            adaptive_cost=_bool("MEMT_VDQ_COST_ADAPTIVE", True),
            cost_noise_target=_float("MEMT_VDQ_COST_NOISE_TARGET", 0.10),
            cost_change_threshold=_float("MEMT_VDQ_COST_CHANGE_THRESHOLD", 0.10),
            cost_change_samples=_int("MEMT_VDQ_COST_CHANGE_SAMPLES", 3),
            cost_error_beta=_float("MEMT_VDQ_COST_ERROR_BETA", 0.2),
            kv_weight=_float("MEMT_VDQ_KV_WEIGHT", 0.5),
            kv_base=_int("MEMT_VDQ_KV_BASE", 191),
            chain_bonus_ms=_float("MEMT_VDQ_CHAIN_BONUS_MS", 60.0),
            max_deferrals=_int("MEMT_VDQ_MAX_DEFERRALS", 2),
            cost_aware=_bool("MEMT_VDQ_COST_AWARE"),
            fair_guard=_bool("MEMT_FAIR_GUARD"),
            fair_scheduling=_bool("MEMT_FAIR_SCHEDULING"),
            fairness_interval_ms=_float("MEMT_FAIR_INTERVAL_MS", 1000.0),
            fairness_halflife_ms=_float("MEMT_FAIR_HALFLIFE_MS", 10000.0),
            fairness_over_ratio=_float("MEMT_FAIR_OVER_RATIO", 1.5),
            fairness_under_ratio=_float("MEMT_FAIR_UNDER_RATIO", 0.67),
            fairness_min_queries=_int("MEMT_FAIR_MIN_QUERIES", 2),
            ledger_halflife_ms=_float("MEMT_VDQ_LEDGER_HALFLIFE_MS", 2000.0),
            writeback_ms=_float("MEMT_VDQ_WRITEBACK_MS", 20.0),
            restore_ms=_float("MEMT_VDQ_RESTORE_MS", 20.0),
            prefill_short_ms=_float("MEMT_VDQ_PREFILL_SHORT_MS", 30.0),
            prefill_long_ms=_float("MEMT_VDQ_PREFILL_LONG_MS", 60.0),
            decode_ms=_float("MEMT_VDQ_DECODE_MS", 12.0),
            commit_short_ms=_float("MEMT_VDQ_COMMIT_SHORT_MS", 30.0),
            commit_long_ms=_float("MEMT_VDQ_COMMIT_LONG_MS", 60.0),
            publish_ms=_float("MEMT_VDQ_PUBLISH_MS", 20.0),
            short_tokens=_int("MEMT_VDQ_SHORT_TOKENS", 64),
        )
