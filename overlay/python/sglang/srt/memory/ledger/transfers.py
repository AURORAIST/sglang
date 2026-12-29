"""把真实的换入换出事件转成“受损 → 得益”的转移记录。

两个可观测事件就够用，不需要任何反事实基线：

- ``release``：一次换出。Mem 槽按“槽”记（1 个单位），KV 尾巴按 token 记。
- ``take``：一次占用被腾出槽位的动作（publish 或 restore）；可以用 ``units``
  表示一次占用吃掉了多少单位，因此支持“一个释放被多次占用”与“一次占用跨多个
  释放”的按比例分摊，而不是只配一个得益者。

KV 的受损是**延迟结算**的：回收时先记成待结算义务（provisional），只有该会话
之后真的重放时才记一笔真实损害；窗口结束仍未重放的义务直接写掉——它没有被
需要，就不算有人受损。所有时间都来自 ``monotonic_ns``。
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

from ..lifecycle.transfer import TransferLedger
from ..resource import PoolKind

__all__ = ["TransferRecorder"]


@dataclass
class _Pending:
    window: int
    session: str
    tenant: str
    pool: PoolKind
    bytes: int
    cost_ns: int
    at_ns: int
    tokens: int
    units: int
    units_left: int
    provisional: bool



class Transfers:
    @staticmethod
    def _env_int(name: str, default: int, *, minimum: int) -> int:
        raw = os.getenv(name)
        if raw is None:
            return default
        value = int(raw)
        if value < minimum:
            raise ValueError(f"{name} must be >= {minimum}")
        return value

_env_int = Transfers._env_int



class TransferRecorder:
    """有界、可关闭的记录器；所有时间都来自 ``monotonic_ns``。"""

    def __init__(
        self,
        *,
        window_ns: int = 5_000_000_000,
        kv_window_ns: int = 60_000_000_000,
        max_pending: int = 256,
        enabled: bool = True,
        clock=time.monotonic_ns,
    ) -> None:
        if window_ns <= 0 or kv_window_ns <= 0 or max_pending <= 0:
            raise ValueError("transfer window and pending cap must be positive")
        self.window_ns = window_ns
        # KV 义务的结算窗口要长得多：重放可能隔几轮对话才发生。
        self.kv_window_ns = kv_window_ns
        self.max_pending = max_pending
        self.enabled = enabled
        self.clock = clock
        self.ledger = TransferLedger()
        self._pending: list[_Pending] = []
        # 从未被重放的 KV 义务：不是损害，只是写掉。
        self.written_off = 0
        self.settled = 0

    @classmethod
    def from_environment(cls) -> "TransferRecorder":
        return cls(
            window_ns=_env_int("MEMT_TRANSFER_WINDOW_MS", 5_000, minimum=1) * 1_000_000,
            kv_window_ns=_env_int("MEMT_TRANSFER_KV_WINDOW_MS", 60_000, minimum=1)
            * 1_000_000,
            enabled=os.getenv("MEMT_TRANSFER_LEDGER", "1") != "0",
        )

    # ---- 决策点入口 ---------------------------------------------------
    def release(
        self,
        *,
        session: str,
        tenant: str,
        bytes: int,
        cost_ns: int,
        pool: PoolKind = PoolKind.MEM,
        tokens: int = 0,
        units: int = 1,
        at_ns: int | None = None,
    ) -> bool:
        """一次换出；``units`` 是这次让出的可配对数（槽数或 token 数）。"""
        if not self.enabled:
            return False
        units = max(int(units), 0)
        if bytes <= 0 and tokens <= 0 and units <= 0:
            return False
        now = self.clock() if at_ns is None else at_ns
        self._pending.append(
            _Pending(
                window=self._window(now),
                session=session,
                tenant=tenant,
                pool=pool,
                bytes=int(bytes),
                cost_ns=max(int(cost_ns), 0),
                at_ns=now,
                tokens=max(int(tokens), 0),
                units=units,
                units_left=units,
                provisional=pool is PoolKind.KV,
            )
        )
        self._trim(now)
        return True

    def take(self, *, session: str, tenant: str, units: int = 1, at_ns: int | None = None) -> int:
        """一次占用；返回真正配对到（并记账）的单位数。

        占用可以跨多个待配对释放，按单位比例分摊它们的代价，因此一次 publish
        不会再“整块”吃掉只需要一个槽的释放。
        """
        if not self.enabled or not tenant:
            return 0
        now = self.clock() if at_ns is None else at_ns
        self.expire(now)
        want = max(int(units), 1)
        consumed_total = 0
        index = 0
        while index < len(self._pending) and consumed_total < want:
            pending = self._pending[index]
            if pending.session == session or pending.provisional or pending.units_left <= 0:
                index += 1
                continue
            consumed = min(pending.units_left, want - consumed_total)
            self._settle_pending(pending, consumed, beneficiary=tenant)
            consumed_total += consumed
            if pending.units_left == 0:
                del self._pending[index]
            else:
                index += 1
        return consumed_total

    def settle(self, *, session: str, tokens: int, cost_ns: int = 0, at_ns: int | None = None) -> int:
        """KV 义务的真实结算：会话重放了，损害才发生。

        重放 token 数决定这次结算多少义务；没有重放的部分继续待着，窗口到期写掉。
        """
        if not self.enabled or tokens <= 0:
            return 0
        now = self.clock() if at_ns is None else at_ns
        self.expire(now)
        remaining = int(tokens)
        settled = 0
        index = 0
        while index < len(self._pending) and remaining > 0:
            pending = self._pending[index]
            if pending.session != session or not pending.provisional:
                index += 1
                continue
            consumed = min(pending.units_left, remaining)
            share = consumed / pending.units if pending.units else 1.0
            self.ledger.record(
                window=pending.window,
                victim_tenant=pending.tenant,
                victim_session=pending.session,
                pool=pending.pool,
                amount_bytes=int(pending.bytes * share),
                victim_cost_ns=int(cost_ns * share),
                victim_tokens=consumed,
            )
            pending.units_left -= consumed
            remaining -= consumed
            settled += consumed
            if pending.units_left == 0:
                del self._pending[index]
            else:
                index += 1
        self.settled += 1 if settled else 0
        return settled

    # ---- 内部 ---------------------------------------------------------
    def _settle_pending(self, pending: _Pending, consumed: int, *, beneficiary: str) -> None:
        share = consumed / pending.units if pending.units else 1.0
        self.ledger.record(
            window=pending.window,
            victim_tenant=pending.tenant,
            victim_session=pending.session,
            pool=pending.pool,
            amount_bytes=int(pending.bytes * share),
            victim_cost_ns=int(pending.cost_ns * share),
            victim_tokens=int(pending.tokens * share),
            # 没有占用方时落成 unclaimed，不能伪造一个空租户。
            beneficiaries=[(beneficiary, 1.0)] if beneficiary else (),
        )
        pending.units_left -= consumed

    def expire(self, at_ns: int | None = None) -> int:
        """窗口结束：普通释放记 unclaimed；KV 义务直接写掉（没有被需要）。"""
        if not self.enabled or not self._pending:
            return 0
        now = self.clock() if at_ns is None else at_ns
        expired = [
            p
            for p in self._pending
            if now - p.at_ns
            > (self.kv_window_ns if p.provisional else self.window_ns)
        ]
        for pending in expired:
            if pending.provisional:
                self.written_off += 1
            elif pending.units_left > 0:
                self._settle_pending(pending, pending.units_left, beneficiary="")
        if expired:
            expired_ids = {id(p) for p in expired}
            self._pending = [p for p in self._pending if id(p) not in expired_ids]
        return len(expired)

    def _window(self, at_ns: int) -> int:
        return at_ns // self.window_ns

    def _trim(self, at_ns: int) -> None:
        while len(self._pending) > self.max_pending:
            pending = self._pending.pop(0)
            if pending.provisional:
                self.written_off += 1
            elif pending.units_left > 0:
                self._settle_pending(pending, pending.units_left, beneficiary="")
        self.expire(at_ns)

    # ---- 读视图 -------------------------------------------------------
    def snapshot(self, at_ns: int | None = None) -> dict:
        self.expire(at_ns)
        view = self.ledger.snapshot()
        transfers = self.ledger.transfers
        paired = sum(1 for transfer in transfers if transfer.beneficiaries)
        view["paired"] = paired
        view["pairing_rate"] = round(paired / len(transfers), 4) if transfers else None
        view["pending"] = len(self._pending)
        view["written_off"] = self.written_off
        view["kv_settlements"] = self.settled
        view["window_ms"] = self.window_ns // 1_000_000
        view["enabled"] = self.enabled
        return view
