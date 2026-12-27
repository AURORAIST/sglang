"""L1 出口：参数与资源层的公开类型。

``memory.lifecycle`` 只依赖这里的 ``PoolKind`` / ``Footprint`` / ``MoveMode``，
不反向依赖调度器或 KV 实现。
"""

from .pools import (
    MOVE_RANK,
    Footprint,
    MoveEstimator,
    MoveMode,
    PoolInventory,
    PoolKind,
    PoolSpec,
)

__all__ = [
    "MOVE_RANK",
    "Footprint",
    "MoveEstimator",
    "MoveMode",
    "PoolInventory",
    "PoolKind",
    "PoolSpec",
]
