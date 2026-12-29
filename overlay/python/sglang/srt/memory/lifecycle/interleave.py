"""L2：一步之内的执行交错（P0 优先，提交有预算，影子最后）。

这一层只做**决策算术**，不碰模型 kernel：给定这一步各队列的待办量，算出
「P0 decode / P0 prefill / commit chunk / shadow warm」各能拿多少 token，
以及被推后的量。真正的 64-token 分块发生在 commit 的前向里（WY-Tile），
本模块负责给它定预算与优先级，并保证三条不变量：

1. P0 永远先算；P0 饱和时 commit 拿 0，不给延迟敏感路径插队；
2. commit 每步最多 ``commit_budget_tokens``，由 ``B_knee`` 自动定档；
3. shadow 只能用 commit 没花完的预算，且必须通过复用门（τ_KV）。

默认全关（预算为 0）：未显式配置时不改变任何现有行为。
"""

from __future__ import annotations

import os
from dataclasses import dataclass

__all__ = [
    "Demand",
    "InterleaveConfig",
    "StepDecision",
    "b_knee",
    "plan_step",
]


@dataclass(frozen=True)
class Demand:
    decode_tokens: int = 0
    prefill_tokens: int = 0
    commit_tokens: int = 0
    shadow_tokens: int = 0
    shadow_gate_open: bool = False


@dataclass(frozen=True)
class InterleaveConfig:
    commit_budget_tokens: int = 0
    decode_width: int = 0
    p0_slack_tokens: int = 0

    def __post_init__(self) -> None:
        for name in ("commit_budget_tokens", "decode_width", "p0_slack_tokens"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")

    @classmethod
    def from_environment(cls) -> "InterleaveConfig":
        return cls(
            commit_budget_tokens=_env("MEMT_COMMIT_BUDGET_TOKENS", 0),
            decode_width=_env("MEMT_VDQ_DECODE_WIDTH", 0),
            p0_slack_tokens=_env("MEMT_P0_SLACK_TOKENS", 0),
        )


@dataclass(frozen=True)
class StepDecision:
    decode_tokens: int
    prefill_tokens: int
    commit_tokens: int
    shadow_tokens: int
    deferred_commit: int
    deferred_shadow: int
    reason: str



class Interleave:
    @staticmethod
    def _env(name: str, default: int) -> int:
        raw = os.getenv(name)
        if raw is None or raw == "":
            return default
        value = int(raw)
        if value < 0:
            raise ValueError(f"{name} must be >= 0")
        return value

    @staticmethod
    def b_knee(t0_ms: float, a_ms_per_token: float, snap: int = 64) -> int:
        """发射下界自动定档：``snap64(t0 / a)``。

        ``t0`` 是单次 kernel 发射开销，``a`` 是每 token 的边际耗时；两者都来自
        启动时的两点探针。预算低于拐点时提交批太小（发射开销摊不掉），高于它
        收益趋平，所以取拐点并向下对齐到分块边界。
        """
        if a_ms_per_token <= 0:
            raise ValueError("per-token cost must be positive")
        if snap <= 0:
            raise ValueError("snap must be positive")
        knee = int(t0_ms / a_ms_per_token)
        return (knee // snap) * snap

    @staticmethod
    def plan_step(demand: Demand, config: InterleaveConfig) -> StepDecision:
        """按 P0 优先给出这一步的分配；不改任何状态。"""
        decode = max(int(demand.decode_tokens), 0)
        prefill = max(int(demand.prefill_tokens), 0)
        if config.decode_width:
            decode = min(decode, config.decode_width)

        p0_tokens = decode + prefill
        commit = 0
        shadow = 0
        reason = "p0_saturated" if p0_tokens > config.p0_slack_tokens else "idle"

        if p0_tokens <= config.p0_slack_tokens and config.commit_budget_tokens > 0:
            commit = min(max(int(demand.commit_tokens), 0), config.commit_budget_tokens)
            reason = "budget" if commit else "idle"
            leftover = config.commit_budget_tokens - commit
            if leftover > 0 and demand.shadow_gate_open:
                shadow = min(max(int(demand.shadow_tokens), 0), leftover)
                reason = "shadow" if shadow else reason
            elif demand.shadow_tokens and not demand.shadow_gate_open:
                reason = "shadow_gated"

        return StepDecision(
            decode_tokens=decode,
            prefill_tokens=prefill,
            commit_tokens=commit,
            shadow_tokens=shadow,
            deferred_commit=max(int(demand.commit_tokens), 0) - commit,
            deferred_shadow=max(int(demand.shadow_tokens), 0) - shadow,
            reason=reason,
        )

_env = Interleave._env
b_knee = Interleave.b_knee
plan_step = Interleave.plan_step





