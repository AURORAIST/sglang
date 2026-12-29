"""Ledger-driven tenant fairness signals for scheduling.

The runtime's ``tenant_resources`` view answers "who consumes what".  This
controller keeps a decayed, scheduler-local version of the same resource
ledger and turns it into bounded scheduling signals:

* ``under_served`` tenants consume less than their demand/weight share and get
  promoted in ordering and may skip the recent-service window check;
* ``over_served`` tenants consume more than their share and yield to an
  under-served waiting tenant, with bounded deferrals and a deadline override.

The signals are advisory: FairGuard/VDQ keep the existing width, lane and
deadline bounds, so a fairness bias can never make a request starve.
"""

from __future__ import annotations

import math
import time

from sglang.srt.memory.ledger.tenant_resources import compute_fairness

_DIMENSIONS = (
    "compute_s",
    "gpu_slot_s",
    "kv_hold_s",
    "publish_s",
    "writeback_s",
)
_FIELDS = ("queries", "tokens_read", *_DIMENSIONS)
_MAX_TENANTS = 512
_OVERFLOW = "__other__"



class Fairness:
    @staticmethod
    def _num(value):
        if isinstance(value, bool) or value is None:
            return 0.0
        try:
            number = float(value)
        except (TypeError, ValueError):
            return 0.0
        return number if math.isfinite(number) else 0.0

_num = Fairness._num



class TenantFairnessController:
    """Decayed per-tenant resource ledger -> ordering/admission classes."""

    def __init__(self, params):
        self.params = params
        self.weights = dict(params.tenant_weights or {})
        self.half_life_s = max(params.fairness_halflife_ms / 1000.0, 1e-6)
        self.interval_s = max(params.fairness_interval_ms / 1000.0, 1e-3)
        self.over_ratio = float(params.fairness_over_ratio)
        self.under_ratio = float(params.fairness_under_ratio)
        self.min_queries = int(params.fairness_min_queries)
        self.rows: dict[str, dict[str, float]] = {}
        self.stamps: dict[str, float] = {}
        self.mapping: dict[str, str] = {}
        self.overflow_tenants = 0
        self.last_refresh: float | None = None
        self.refreshes = 0
        self.under: set[str] = set()
        self.over: set[str] = set()
        self.share_ratio: dict[str, float] = {}
        self.fairness: dict | None = None

    # -- ledger updates -----------------------------------------------------

    def _key(self, tenant) -> str:
        key = str(tenant) if tenant is not None else "default"
        mapped = self.mapping.get(key)
        if mapped is not None:
            return mapped
        if len(self.mapping) >= _MAX_TENANTS:
            self.overflow_tenants += 1
            return _OVERFLOW
        self.mapping[key] = key
        return key

    def _touch(self, tenant, now: float):
        key = self._key(tenant)
        if key == _OVERFLOW:
            return None
        row = self.rows.get(key)
        if row is None:
            row = {name: 0.0 for name in _FIELDS}
            self.rows[key] = row
            self.stamps[key] = now
            return row
        last = self.stamps.get(key, now)
        if now > last:
            factor = 0.5 ** ((now - last) / self.half_life_s)
            for name in _FIELDS:
                row[name] *= factor
        self.stamps[key] = now
        return row

    def note_demand(self, tenant, req, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        row = self._touch(tenant, now)
        if row is None:
            return
        row["queries"] += 1.0
        tokens = len(getattr(req, "origin_input_ids", ()) or ())
        row["tokens_read"] += float(tokens)

    def note_resource(self, tenant, name: str, value, now: float | None = None) -> None:
        if name not in _DIMENSIONS:
            return
        amount = _num(value)
        if amount <= 0:
            return
        now = time.monotonic() if now is None else now
        row = self._touch(tenant, now)
        if row is None:
            return
        row[name] += amount

    # -- fairness snapshot --------------------------------------------------

    def refresh(self, now: float | None = None) -> dict:
        now = time.monotonic() if now is None else now
        totals = {name: 0.0 for name in _FIELDS}
        for key, row in self.rows.items():
            last = self.stamps.get(key, now)
            if now > last:
                factor = 0.5 ** ((now - last) / self.half_life_s)
                for name in _FIELDS:
                    row[name] *= factor
                self.stamps[key] = now
            for name in _FIELDS:
                totals[name] += row[name]
        self.last_refresh = now
        self.refreshes += 1
        if not self.rows:
            self.under = set()
            self.over = set()
            self.share_ratio = {}
            self.fairness = None
            return {}
        snapshot = {"tenants": self.rows, "totals": totals}
        fairness = compute_fairness(
            snapshot,
            weights=self.weights or None,
            min_queries=1,
        )
        self.fairness = fairness
        ratio_field = "share_ratio_weight" if self.weights else "share_ratio"
        self.share_ratio = {}
        under = set()
        over = set()
        if fairness.get("included_tenants", 0) >= 2:
            for tenant, row in (fairness.get("tenants") or {}).items():
                ratio = row.get(ratio_field)
                if ratio is None:
                    continue
                self.share_ratio[tenant] = float(ratio)
                if float(row.get("queries", 0) or 0) < self.min_queries:
                    continue
                if ratio >= self.over_ratio:
                    over.add(tenant)
                elif ratio <= self.under_ratio:
                    under.add(tenant)
        self.under = under
        self.over = over
        return fairness

    def refresh_if_due(self, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        if self.last_refresh is None or now - self.last_refresh >= self.interval_s - 1e-12:
            self.refresh(now)

    # -- scheduling signals -------------------------------------------------

    def classify(self, tenant) -> str:
        key = self.mapping.get(str(tenant) if tenant is not None else "default")
        if key in self.under:
            return "under"
        if key in self.over:
            return "over"
        return "normal"

    def is_under(self, tenant) -> bool:
        return self.classify(tenant) == "under"

    def is_over(self, tenant) -> bool:
        return self.classify(tenant) == "over"

    def snapshot(self) -> dict:
        fairness = self.fairness or {}
        return {
            "enabled": True,
            "ratio_mode": "weight" if self.weights else "query",
            "interval_ms": self.params.fairness_interval_ms,
            "halflife_ms": self.params.fairness_halflife_ms,
            "over_ratio": self.over_ratio,
            "under_ratio": self.under_ratio,
            "min_queries": self.min_queries,
            "refreshed_at": self.last_refresh,
            "refreshes": self.refreshes,
            "tenants": len(self.rows),
            "overflow_tenants": self.overflow_tenants,
            "under_served": sorted(self.under),
            "over_served": sorted(self.over),
            "jain_resource": fairness.get("jain_resource"),
            "jain_demand_relative": fairness.get("jain_demand_relative"),
            "worst_share_ratio": fairness.get("worst_share_ratio"),
            "worst_share_ratio_tenant": fairness.get("worst_share_ratio_tenant"),
            "share_ratio_median": fairness.get("share_ratio_median"),
            "share_ratio": {
                tenant: round(value, 4)
                for tenant, value in sorted(self.share_ratio.items())
            },
        }