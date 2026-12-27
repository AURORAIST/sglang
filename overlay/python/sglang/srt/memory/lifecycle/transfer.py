"""Release/take associations. Historical benefit_ns is allocated victim cost.
A causal gain cannot be identified from this window alone.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

from ..resource import PoolKind

__all__ = ["Transfer", "TransferLedger", "WindowSummary"]


@dataclass(frozen=True)
class Transfer:
    """一条让位记录：谁付了代价，谁在同一窗口里吃到了释放出来的容量。"""

    window: int
    victim_tenant: str
    victim_session: str
    pool: PoolKind
    amount_bytes: int
    victim_cost_ns: int
    #: KV 尾巴按 token 计，才能和原生池的口径对齐；0 表示这条转移不涉及 token。
    victim_tokens: int = 0
    beneficiaries: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        if self.amount_bytes < 0 or self.victim_cost_ns < 0 or self.victim_tokens < 0:
            raise ValueError("transfer amounts must be >= 0")
        for tenant, weight in self.beneficiaries:
            if not tenant:
                raise ValueError("beneficiary tenant must be non-empty")
            if weight <= 0:
                raise ValueError("beneficiary weight must be > 0")

    def as_dict(self) -> dict:
        return {
            "window": self.window,
            "victim_tenant": self.victim_tenant,
            "victim_session": self.victim_session,
            "pool": self.pool.value,
            "amount_bytes": self.amount_bytes,
            "victim_cost_ns": self.victim_cost_ns,
            "victim_tokens": self.victim_tokens,
            "beneficiaries": [list(item) for item in self.beneficiaries],
        }


@dataclass(frozen=True)
class WindowSummary:
    window: int
    harm_ns: int
    harm_bytes: int
    benefit_ns: dict[str, float]
    unclaimed_ns: float
    harm_tokens: int = 0

    def as_dict(self) -> dict:
        return {
            "window": self.window,
            "harm_ns": self.harm_ns,
            "harm_bytes": self.harm_bytes,
            "harm_tokens": self.harm_tokens,
            "benefit_ns": {
                tenant: round(value, 3) for tenant, value in self.benefit_ns.items()
            },
            "unclaimed_ns": round(self.unclaimed_ns, 3),
        }


class TransferLedger:
    """按窗口累积转移，并按租户汇总净受益/净受损。

    未点名得益者（例如释放出去但本窗口没人用上）的代价记为 ``unclaimed``，
    既不算到受害者头上，也不算成谁的收益——这样“空转的换出”不会被伪装成公平。
    """

    def __init__(self) -> None:
        self._transfers: list[Transfer] = []

    def record(
        self,
        *,
        window: int,
        victim_tenant: str,
        victim_session: str,
        pool: PoolKind,
        amount_bytes: int,
        victim_cost_ns: int,
        beneficiaries: Sequence[tuple[str, float]] = (),
        victim_tokens: int = 0,
    ) -> Transfer:
        transfer = Transfer(
            window=window,
            victim_tenant=victim_tenant,
            victim_session=victim_session,
            pool=pool,
            amount_bytes=amount_bytes,
            victim_cost_ns=victim_cost_ns,
            victim_tokens=victim_tokens,
            beneficiaries=tuple(beneficiaries),
        )
        self._transfers.append(transfer)
        return transfer

    @property
    def transfers(self) -> tuple[Transfer, ...]:
        return tuple(self._transfers)

    def windows(self) -> tuple[int, ...]:
        return tuple(sorted({transfer.window for transfer in self._transfers}))

    def summary(self, window: int) -> WindowSummary:
        selected = [t for t in self._transfers if t.window == window]
        harm_ns = sum(t.victim_cost_ns for t in selected)
        harm_bytes = sum(t.amount_bytes for t in selected)
        harm_tokens = sum(t.victim_tokens for t in selected)
        benefit: dict[str, float] = {}
        unclaimed = 0.0
        for transfer in selected:
            shares = transfer.beneficiaries
            if not shares:
                unclaimed += transfer.victim_cost_ns
                continue
            total_weight = sum(weight for _, weight in shares)
            for tenant, weight in shares:
                benefit[tenant] = benefit.get(tenant, 0.0) + (
                    transfer.victim_cost_ns * weight / total_weight
                )
        return WindowSummary(
            window=window,
            harm_ns=harm_ns,
            harm_bytes=harm_bytes,
            benefit_ns=benefit,
            unclaimed_ns=unclaimed,
            harm_tokens=harm_tokens,
        )

    def totals(self) -> dict[str, dict[str, float]]:
        """每个租户的累计受损、得益与净额；净额 = 得益 − 受损。"""
        totals: dict[str, dict[str, float]] = {}
        for window in self.windows():
            summary = self.summary(window)
            for transfer in (t for t in self._transfers if t.window == window):
                row = totals.setdefault(
                    transfer.victim_tenant,
                    {"harm_ns": 0.0, "benefit_ns": 0.0, "net_ns": 0.0, "harm_tokens": 0},
                )
                row["harm_ns"] += transfer.victim_cost_ns
                row["harm_tokens"] += transfer.victim_tokens
            for tenant, value in summary.benefit_ns.items():
                row = totals.setdefault(
                    tenant,
                    {"harm_ns": 0.0, "benefit_ns": 0.0, "net_ns": 0.0, "harm_tokens": 0},
                )
                row["benefit_ns"] += value
        for row in totals.values():
            row["net_ns"] = row["benefit_ns"] - row["harm_ns"]
        return totals

    def snapshot(self) -> dict:
        windows = [self.summary(window).as_dict() for window in self.windows()]
        return {
            "transfers": len(self._transfers),
            "pairs": [transfer.as_dict() for transfer in self._transfers],
            "windows": windows,
            "tenants": {
                tenant: {key: round(value, 3) for key, value in row.items()}
                for tenant, row in self.totals().items()
            },
        }
