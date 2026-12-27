"""L1：参数与资源层。

三类参数，三种物理属性，三种换出能力：

- ``mem``   租户可变的记忆矩阵（“私有权重”）。可分片、可换出到 host、可零拷贝回迁。
- ``mamba`` 循环状态槽不单独迁移。可重放历史完整时可与原生 KV 联合回收，逻辑会话仍保留。
- ``kv``    按 token 连续增长的注意力尾巴。丢掉只能整体重放，publish 后作废。

本层只回答“在哪、占多少、挪动要付什么”。它不做排序、不做准入、不定义跨池
价格：``MoveEstimator`` 的观测值只在同一个池内部用来比较候选，不充当公共货币。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping

__all__ = [
    "MOVE_RANK",
    "Footprint",
    "MoveEstimator",
    "MoveMode",
    "PoolInventory",
    "PoolKind",
    "PoolSpec",
]


class PoolKind(str, Enum):
    MEM = "mem"
    MAMBA = "mamba"
    KV = "kv"


class MoveMode(str, Enum):
    """换出方式，决定压力下能否“降级”而不是“销毁”。"""

    SWAP = "swap"  # 拷到 host，之后可以拷回（mem）
    REPLAY = "replay"  # 丢掉后靠重算恢复（kv）
    NONE = "none"  # 没有独立迁移动作，联合回收须由会话层验证可恢复性


#: 越小越优先：先降级，再重放，最后才销毁。
MOVE_RANK: dict[MoveMode, int] = {
    MoveMode.SWAP: 0,
    MoveMode.REPLAY: 1,
    MoveMode.NONE: 2,
}


@dataclass(frozen=True)
class PoolSpec:
    """一个池的静态规格：容量、单位、换出方式、换到哪一档。"""

    kind: PoolKind
    capacity_bytes: int
    unit_bytes: int
    move: MoveMode
    swap_tier: str | None = None

    def __post_init__(self) -> None:
        if self.capacity_bytes < 0 or self.unit_bytes <= 0:
            raise ValueError("pool capacity must be >= 0 and unit_bytes > 0")

    @property
    def slots(self) -> int:
        return self.capacity_bytes // self.unit_bytes


@dataclass(frozen=True)
class Footprint:
    """一个会话同时占用的三类字节数。"""

    mem_bytes: int = 0
    mamba_bytes: int = 0
    kv_bytes: int = 0

    def __post_init__(self) -> None:
        for name in ("mem_bytes", "mamba_bytes", "kv_bytes"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")

    def bytes_of(self, kind: PoolKind) -> int:
        return {
            PoolKind.MEM: self.mem_bytes,
            PoolKind.MAMBA: self.mamba_bytes,
            PoolKind.KV: self.kv_bytes,
        }[kind]

    @property
    def total_bytes(self) -> int:
        return self.mem_bytes + self.mamba_bytes + self.kv_bytes

    def only(self, kind: PoolKind) -> "Footprint":
        return Footprint(**{f"{kind.value}_bytes": self.bytes_of(kind)})


class PoolInventory:
    """按池维护容量与占用，并按会话维护 footprint。

    超出容量不抛错：超额订阅是真实存在的中间状态，由 L2 的准入与让位处理；
    本层只负责如实报出 ``free``/``occupancy``，并提供 ``fits`` 供上层判断。
    """

    def __init__(self, specs: Mapping[PoolKind, PoolSpec]) -> None:
        self.specs = dict(specs)
        self._used: dict[PoolKind, int] = {kind: 0 for kind in self.specs}
        self._footprints: dict[str, Footprint] = {}
        self._tenants: dict[str, str] = {}

    # ---- 会话侧 -------------------------------------------------------
    def place(self, session: str, footprint: Footprint, *, tenant: str = "") -> Footprint:
        """登记/覆盖一个会话的占用，返回它此前的占用。"""
        previous = self._footprints.get(session, Footprint())
        for kind in self.specs:
            self._used[kind] += footprint.bytes_of(kind) - previous.bytes_of(kind)
        self._footprints[session] = footprint
        if tenant:
            self._tenants[session] = tenant
        return previous

    def release(self, session: str) -> Footprint:
        previous = self._footprints.pop(session, Footprint())
        for kind in self.specs:
            self._used[kind] -= previous.bytes_of(kind)
        self._tenants.pop(session, None)
        return previous

    def footprint(self, session: str) -> Footprint:
        return self._footprints.get(session, Footprint())

    def tenant_of(self, session: str) -> str:
        return self._tenants.get(session, "")

    def sessions(self) -> tuple[str, ...]:
        return tuple(self._footprints)

    # ---- 池侧 ---------------------------------------------------------
    def capacity(self, kind: PoolKind) -> int:
        return self.specs[kind].capacity_bytes

    def used(self, kind: PoolKind) -> int:
        return self._used[kind]

    def free(self, kind: PoolKind) -> int:
        return self.capacity(kind) - self._used[kind]

    def occupancy(self, kind: PoolKind) -> float:
        capacity = self.capacity(kind)
        return 0.0 if capacity <= 0 else self._used[kind] / capacity

    def fits(self, kind: PoolKind, extra_bytes: int) -> bool:
        return self.free(kind) >= extra_bytes

    def move_mode(self, kind: PoolKind) -> MoveMode:
        return self.specs[kind].move

    def snapshot(self) -> dict:
        return {
            kind.value: {
                "capacity_bytes": self.capacity(kind),
                "used_bytes": self.used(kind),
                "free_bytes": self.free(kind),
                "occupancy": round(self.occupancy(kind), 4),
                "move": self.specs[kind].move.value,
                "sessions": sum(
                    1 for fp in self._footprints.values() if fp.bytes_of(kind) > 0
                ),
            }
            for kind in self.specs
        }


@dataclass
class _MoveStats:
    samples: int = 0
    ewma_ns_per_byte: float = 0.0


class MoveEstimator:
    """按 (池, 换出方式) 观测迁移代价，只用于同池内比较。

    这里刻意不提供一个统一价格：不同池的数值单位相同（ns/byte）但不代表可交换，
    跨池取舍由 L2 的“先降级、再重放、最后销毁”规则决定，而不是谁更便宜。
    """

    ALPHA = 0.2

    def __init__(self) -> None:
        self._stats: dict[tuple[PoolKind, MoveMode], _MoveStats] = {}

    def observe(self, kind: PoolKind, mode: MoveMode, bytes_: int, ns: int) -> None:
        if bytes_ <= 0 or ns < 0:
            return
        stats = self._stats.setdefault((kind, mode), _MoveStats())
        sample = ns / bytes_
        if stats.samples == 0:
            stats.ewma_ns_per_byte = sample
        else:
            stats.ewma_ns_per_byte = (
                self.ALPHA * sample + (1 - self.ALPHA) * stats.ewma_ns_per_byte
            )
        stats.samples += 1

    def ns_per_byte(self, kind: PoolKind, mode: MoveMode) -> float | None:
        stats = self._stats.get((kind, mode))
        return None if stats is None or stats.samples == 0 else stats.ewma_ns_per_byte

    def estimate_ns(self, kind: PoolKind, mode: MoveMode, bytes_: int) -> int | None:
        rate = self.ns_per_byte(kind, mode)
        return None if rate is None else int(round(rate * bytes_))

    def snapshot(self) -> dict:
        return {
            f"{kind.value}:{mode.value}": {
                "samples": stats.samples,
                "ns_per_byte": round(stats.ewma_ns_per_byte, 6),
            }
            for (kind, mode), stats in self._stats.items()
        }
