"""L2：压力下的换出计划（先降级、再重放、最后销毁）。

这里不比较“跨池统一代价”，只执行一条与物理属性一致的顺序：

1. 同池可换出（swap）的候选，代价最小者优先；
2. 若压力池自己没有足够可换出的对象，允许把别的池“降级”腾出的字节按声明
   的换算比转入压力池（典型是 mem → kv：把空闲记忆矩阵换出到 host，保住昂贵
   的 KV 尾巴）；
3. 仍不够时才动只能重放（replay）的 KV 尾巴；
4. 最后才是不可换出（none）的 Mamba 会话——它一旦被选中就是销毁。

代价只用于同一档内的排序（ns/目标字节），不会跨档抵消顺序。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from ..resource import MOVE_RANK, MoveMode, PoolKind

__all__ = [
    "Candidate",
    "Conversion",
    "SwapAction",
    "SwapPlan",
    "conversion_policy",
    "plan_pressure",
]


@dataclass(frozen=True)
class Candidate:
    """一个可被回收的对象：它属于哪个池、能释放多少、受害者要付多少。"""

    session: str
    tenant: str
    pool: PoolKind
    bytes: int
    mode: MoveMode
    cost_ns: int
    idle_ns: int = 0
    #: 上层策略给出的偏好名次（越小越优先）；L2 只用它做同档内的稳定排序。
    rank: int = 0

    def __post_init__(self) -> None:
        if self.bytes <= 0 or self.cost_ns < 0 or self.idle_ns < 0:
            raise ValueError("candidate needs positive bytes and non-negative costs")


@dataclass(frozen=True)
class Conversion:
    """降级换算：释放 ``from_pool`` 的字节可让 ``to_pool`` 多出多少字节。"""

    from_pool: PoolKind
    to_pool: PoolKind
    ratio: float = 1.0

    def __post_init__(self) -> None:
        if not 0 < self.ratio <= 1:
            raise ValueError("conversion ratio must be in (0, 1]")


@dataclass(frozen=True)
class SwapAction:
    session: str
    tenant: str
    pool: PoolKind
    bytes: int  # 在目标池释放出的字节
    cost_ns: int  # 受害者为这次让位付出的代价
    mode: MoveMode
    via: PoolKind | None = None  # 非空表示这是跨池降级
    destructive: bool = False


@dataclass(frozen=True)
class SwapPlan:
    actions: tuple[SwapAction, ...]
    freed_bytes: int
    shortfall_bytes: int

    def destructive(self) -> bool:
        return any(action.destructive for action in self.actions)

    def as_dict(self) -> dict:
        return {
            "actions": [
                {
                    "session": action.session,
                    "tenant": action.tenant,
                    "pool": action.pool.value,
                    "bytes": action.bytes,
                    "cost_ns": action.cost_ns,
                    "mode": action.mode.value,
                    "via": action.via.value if action.via else None,
                }
                for action in self.actions
            ],
            "freed_bytes": self.freed_bytes,
            "shortfall_bytes": self.shortfall_bytes,
            "destructive": self.destructive(),
        }



class Swap:
    @staticmethod
    def conversion_policy(*, unified_memory: bool) -> tuple[Conversion, ...]:
        """没有统一内存池时，释放 Mem 并不会让 KV 变多，因此不声明换算。

        这是对物理事实的显式编码：默认配置下 ``plan_pressure`` 只会在池内腾挪，
        不会假装 ``mem -> kv`` 的字节可以互换。
        """
        if not unified_memory:
            return ()
        return (Conversion(PoolKind.MEM, PoolKind.KV, 1.0),)

    @staticmethod
    def _options(
        pressure: PoolKind,
        candidates: Iterable[Candidate],
        conversions: dict[PoolKind, Conversion],
    ) -> list[tuple[tuple[int, float, int, str], SwapAction]]:
        options: list[tuple[tuple[int, float, int, str], SwapAction]] = []
        for candidate in candidates:
            if candidate.pool == pressure:
                target_bytes = candidate.bytes
                via = None
            else:
                conversion = conversions.get(candidate.pool)
                if conversion is None or candidate.mode is not MoveMode.SWAP:
                    continue
                target_bytes = max(1, int(candidate.bytes * conversion.ratio))
                via = candidate.pool
            action = SwapAction(
                session=candidate.session,
                tenant=candidate.tenant,
                pool=candidate.pool,
                bytes=target_bytes,
                cost_ns=candidate.cost_ns,
                mode=candidate.mode,
                via=via,
                destructive=candidate.mode is MoveMode.NONE,
            )
            key = (
                MOVE_RANK[candidate.mode],
                candidate.rank,
                candidate.cost_ns / target_bytes,
                -candidate.idle_ns,
                candidate.session,
            )
            options.append((key, action))
        options.sort(key=lambda item: item[0])
        return options

    @staticmethod
    def plan_pressure(
        *,
        pressure: PoolKind,
        need_bytes: int,
        candidates: Sequence[Candidate],
        conversions: Sequence[Conversion] = (),
    ) -> SwapPlan:
        """给出满足 ``need_bytes`` 的最小动作序列；凑不够时如实返回缺口。"""
        if need_bytes <= 0:
            return SwapPlan(actions=(), freed_bytes=0, shortfall_bytes=0)

        conversion_map = {item.from_pool: item for item in conversions}
        actions: list[SwapAction] = []
        freed = 0
        for _, action in _options(pressure, candidates, conversion_map):
            if freed >= need_bytes:
                break
            actions.append(action)
            freed += action.bytes

        return SwapPlan(
            actions=tuple(actions),
            freed_bytes=freed,
            shortfall_bytes=max(0, need_bytes - freed),
        )

_options = Swap._options
conversion_policy = Swap.conversion_policy
plan_pressure = Swap.plan_pressure





