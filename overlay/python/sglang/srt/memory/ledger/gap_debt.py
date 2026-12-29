"""Per-tenant live and historical gap-debt ledger (v3.2 B6 / 6.3).

The ledger separates two views that must never be conflated:

* ``live`` debt: active decode requests whose next token is already late
  (``max(0, now - t_last - theta_G)``), used by online fairness control;
* ``hist`` debt: completed inter-token gaps already settled, kept in a
  cumulative per-tenant ledger independent of active-set membership so a
  request leaving ``I_t^decode`` cannot erase its past violations.

Exits that do not complete a gap (client cancel, timeout, error, decode exit)
clear the request from the live view and are accounted separately as an
interrupted tail.  The incomplete tail never enters ``hist`` and a normal
completed request has no unclosed gap.  Every operation is idempotent on a
missing/closed request, and time must be monotonic.
"""

from __future__ import annotations

from dataclasses import dataclass

OUTCOMES = frozenset(
    {
        "completed",
        "client_cancel",
        "server_timeout",
        "server_error",
        "decode_exit",
        "close",
    }
)
_TERMINAL_WITHOUT_TAIL = frozenset({"completed"})
_EPS = 1e-9




@dataclass
class _ActiveDecode:
    tenant: str
    last_token_s: float


class GapDebtLedger:
    """In-memory gap-debt state for one worker.

    All times are monotonic seconds; ``theta_gap_ms`` is converted once.
    Tenant names are normalised to strings with ``None -> "default"`` so an
    empty active set can be checked by tenant without hidden keys.
    """

    def __init__(self, theta_gap_ms: float = 55.0):
        theta = _number(theta_gap_ms, "theta_gap_ms")
        if theta <= 0:
            raise ValueError("theta_gap_ms must be positive")
        self.theta_gap_s = theta / 1000.0
        self._active: dict[str, _ActiveDecode] = {}
        self._hist_s: dict[str, float] = {}
        self._hist_late_count: dict[str, int] = {}
        self._exit_count: dict[str, int] = {}
        self._exit_late_count: dict[str, int] = {}
        self._exit_late_debt_s: dict[str, float] = {}
        self._last_event_s: float | None = None
        self.settled_gaps = 0
        self.ignored_tokens = 0
        self.duplicate_exits = 0

    # -- helpers ------------------------------------------------------------

    @staticmethod
    def _tenant(tenant) -> str:
        return "default" if tenant is None else str(tenant)

    @staticmethod
    def _add(target: dict, key: str, amount: float) -> None:
        target[key] = target.get(key, 0.0) + amount

    @staticmethod
    def _bump(target: dict, key: str, amount: int = 1) -> None:
        target[key] = target.get(key, 0) + amount

    def _check_time(self, now: float, *, record: bool = True) -> float:
        now = _number(now, "now")
        if record:
            if self._last_event_s is not None and now < self._last_event_s - _EPS:
                raise ValueError("now must be monotonic")
            self._last_event_s = now if self._last_event_s is None else max(
                self._last_event_s, now
            )
        return now

    def _require_active(self, rid: str) -> str:
        if rid not in self._active:
            raise KeyError(f"request {rid!r} is not in decode")
        return rid

    # -- event entry points -------------------------------------------------

    def note_first_token(self, tenant, rid: str, now: float) -> dict:
        """Enter ``I_t^decode`` when the first token arrives."""
        now = self._check_time(now)
        key = self._tenant(tenant)
        if rid in self._active:
            existing = self._active[rid]
            if existing.last_token_s == now:
                return {
                    "rid": rid,
                    "tenant": key,
                    "gap_s": 0.0,
                    "late_s": 0.0,
                    "already_active": True,
                }
            raise ValueError(f"request {rid!r} already active")
        self._active[rid] = _ActiveDecode(tenant=key, last_token_s=now)
        return {
            "rid": rid,
            "tenant": key,
            "gap_s": 0.0,
            "late_s": 0.0,
            "already_active": False,
        }

    def note_token(self, tenant, rid: str, now: float) -> dict | None:
        """Settle one completed gap; late part moves to cumulative ``hist``."""
        now = self._check_time(now)
        key = self._tenant(tenant)
        active = self._active.get(rid)
        if active is None:
            self.ignored_tokens += 1
            return None
        if active.tenant != key:
            raise ValueError(
                f"tenant mismatch for {rid!r}: active={active.tenant!r} got {key!r}"
            )
        gap = max(0.0, now - active.last_token_s)
        late = max(0.0, gap - self.theta_gap_s)
        self.settled_gaps += 1
        if late > 0:
            self._add(self._hist_s, key, late)
            self._bump(self._hist_late_count, key)
        active.last_token_s = now
        return {
            "rid": rid,
            "tenant": key,
            "gap_s": gap,
            "late_s": late,
            "settled_hist_s": late,
        }

    def exit_request(
        self,
        tenant,
        rid: str,
        now: float,
        outcome: str = "completed",
    ) -> dict:
        """Remove one request from decode; never mutates cumulative ``hist``."""
        now = self._check_time(now)
        key = self._tenant(tenant)
        if outcome not in OUTCOMES:
            raise ValueError(f"unknown outcome {outcome!r}")
        active = self._active.pop(rid, None)
        if active is None:
            self.duplicate_exits += 1
            return {
                "rid": rid,
                "tenant": key,
                "outcome": outcome,
                "already_exited": True,
                "tail_s": 0.0,
                "tail_debt_s": 0.0,
                "counted_exit": False,
            }
        if active.tenant != key:
            # Restore the row instead of silently charging another tenant.
            self._active[rid] = active
            raise ValueError(
                f"tenant mismatch for {rid!r}: active={active.tenant!r} got {key!r}"
            )
        elapsed = max(0.0, now - active.last_token_s)
        interrupted = outcome not in _TERMINAL_WITHOUT_TAIL
        tail_debt = max(0.0, elapsed - self.theta_gap_s) if interrupted else 0.0
        if interrupted:
            self._bump(self._exit_count, key)
            if tail_debt > 0:
                self._add(self._exit_late_debt_s, key, tail_debt)
                self._bump(self._exit_late_count, key)
        return {
            "rid": rid,
            "tenant": key,
            "outcome": outcome,
            "already_exited": False,
            "tail_s": elapsed,
            "tail_debt_s": tail_debt,
            "counted_exit": interrupted,
        }

    # -- read views ---------------------------------------------------------

    def live_debt_s(self, now: float, tenant=None) -> float:
        """Current unclosed gap debt; computed from active rows, never cached."""
        now = self._check_time(now, record=False)
        key = None if tenant is None else self._tenant(tenant)
        total = 0.0
        for active in self._active.values():
            if key is not None and active.tenant != key:
                continue
            total += max(0.0, now - active.last_token_s - self.theta_gap_s)
        return total

    def live_by_tenant_s(self, now: float) -> dict[str, float]:
        now = self._check_time(now, record=False)
        totals: dict[str, float] = {}
        for active in self._active.values():
            debt = max(0.0, now - active.last_token_s - self.theta_gap_s)
            if debt > 0:
                self._add(totals, active.tenant, debt)
        return totals

    def hist_debt_s(self, tenant=None) -> float:
        """Cumulative completed-gap violation amount, independent of active set."""
        if tenant is None:
            return sum(self._hist_s.values())
        return self._hist_s.get(self._tenant(tenant), 0.0)

    def hist_late_count(self, tenant=None) -> int:
        if tenant is None:
            return sum(self._hist_late_count.values())
        return self._hist_late_count.get(self._tenant(tenant), 0)

    def exit_late_debt_s(self, tenant=None) -> float:
        if tenant is None:
            return sum(self._exit_late_debt_s.values())
        return self._exit_late_debt_s.get(self._tenant(tenant), 0.0)

    def exit_count(self, tenant=None) -> int:
        if tenant is None:
            return sum(self._exit_count.values())
        return self._exit_count.get(self._tenant(tenant), 0)

    def exit_late_count(self, tenant=None) -> int:
        if tenant is None:
            return sum(self._exit_late_count.values())
        return self._exit_late_count.get(self._tenant(tenant), 0)

    def active_count(self, tenant=None) -> int:
        if tenant is None:
            return len(self._active)
        key = self._tenant(tenant)
        return sum(1 for active in self._active.values() if active.tenant == key)

    def active_rids(self, tenant=None) -> tuple[str, ...]:
        key = None if tenant is None else self._tenant(tenant)
        return tuple(
            sorted(
                rid
                for rid, active in self._active.items()
                if key is None or active.tenant == key
            )
        )

    def invariant_errors(self, now: float) -> list[str]:
        """Return human-readable violations of C5 active/live invariants."""
        live = self.live_by_tenant_s(now)
        errors = []
        active = active_tenants(self)
        for tenant in sorted(set(live) - active):
            errors.append(f"tenant {tenant!r} has live debt with no active request")
        for tenant in self._hist_s:
            if self.active_count(tenant) == 0 and live.get(tenant, 0.0) > 0:
                errors.append(f"tenant {tenant!r} has residual live debt after exit")
        return errors

    def snapshot(self, now: float | None = None) -> dict:
        live_now = self._last_event_s if now is None else now
        live_by_tenant = {} if live_now is None else self.live_by_tenant_s(live_now)
        return {
            "theta_gap_ms": round(self.theta_gap_s * 1000.0, 6),
            "active_count": len(self._active),
            "active_by_tenant": {
                tenant: self.active_count(tenant)
                for tenant in sorted(active_tenants(self))
            },
            "live_debt_s": sum(live_by_tenant.values()),
            "live_by_tenant_s": live_by_tenant,
            "hist_debt_s": dict(self._hist_s),
            "hist_late_count": dict(self._hist_late_count),
            "exit_count": dict(self._exit_count),
            "exit_late_count": dict(self._exit_late_count),
            "exit_late_debt_s": dict(self._exit_late_debt_s),
            "settled_gaps": self.settled_gaps,
            "ignored_tokens": self.ignored_tokens,
            "duplicate_exits": self.duplicate_exits,
        }

class GapDebt:
    @staticmethod
    def _number(value, name: str) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a finite number") from exc
        if number != number or number in (float("inf"), float("-inf")):
            raise ValueError(f"{name} must be finite")
        return number

    @staticmethod
    def active_tenants(ledger: GapDebtLedger) -> set[str]:
        return {active.tenant for active in ledger._active.values()}

_number = GapDebt._number
active_tenants = GapDebt.active_tenants





__all__ = ["GapDebtLedger", "OUTCOMES", "active_tenants"]