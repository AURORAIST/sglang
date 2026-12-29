"""Tenant and request-frequency totals for observed victim/beneficiary pairs."""

from __future__ import annotations

from collections.abc import Mapping

__all__ = ["cost_fairness_report"]

_COST_FIELDS = ("evictions", "harm_cost_ns", "slot_takes", "benefit_cost_ns")



class CostFairness:
    @staticmethod
    def _totals():
        return {
            "evictions": 0,
            "harm_cost_ns": 0,
            "slot_takes": 0,
            "benefit_cost_ns": 0.0,
        }

    @staticmethod
    def _field(pair, name):
        return pair.get(name) if isinstance(pair, Mapping) else getattr(pair, name)

    @staticmethod
    def cost_fairness_report(
        pairs, request_rates=None, high_frequency_qps=1.0, slo_jain=None
    ):
        """Sum actual pair costs; net benefit is benefit minus harm.

        ``request_rates`` contains measured requests/second, not configured load.
        Tenants without a measured rate stay visible but are not assigned to either
        frequency group. No MEM-residency charge is added here: the input event's
        ``victim_cost_ns`` is the complete cost to apportion.
        """
        threshold = float(high_frequency_qps)
        if threshold < 0:
            raise ValueError("high_frequency_qps must be nonnegative")
        rates = {tenant: float(rate) for tenant, rate in (request_rates or {}).items()}
        tenants = {tenant: _totals() for tenant in rates}

        for pair in pairs:
            victim = _field(pair, "victim_tenant")
            cost = _field(pair, "victim_cost_ns")
            row = tenants.setdefault(victim, _totals())
            row["evictions"] += 1
            row["harm_cost_ns"] += cost
            beneficiaries = _field(pair, "beneficiaries") or ()
            total_weight = sum(weight for _, weight in beneficiaries)
            for tenant, weight in beneficiaries:
                row = tenants.setdefault(tenant, _totals())
                row["slot_takes"] += 1
                row["benefit_cost_ns"] += cost * weight / total_weight

        tenant_rows = []
        for tenant in sorted(tenants):
            rate = rates.get(tenant)
            group = None if rate is None else ("high" if rate >= threshold else "low")
            row = tenants[tenant]
            tenant_rows.append(
                {
                    "tenant": tenant,
                    "request_rate_qps": rate,
                    "frequency_group": group,
                    **row,
                    "net_benefit_ns": row["benefit_cost_ns"] - row["harm_cost_ns"],
                }
            )

        groups = {}
        for group in ("high", "low"):
            selected = [row for row in tenant_rows if row["frequency_group"] == group]
            totals = _totals()
            for row in selected:
                for field in _COST_FIELDS:
                    totals[field] += row[field]
            groups[group] = {
                "tenant_count": len(selected),
                **totals,
                "net_benefit_ns": totals["benefit_cost_ns"] - totals["harm_cost_ns"],
            }

        return {
            "high_frequency_qps": threshold,
            "fairness_slo_jain": slo_jain,
            "tenants": tenant_rows,
            "frequency_groups": groups,
        }

_field = CostFairness._field
_totals = CostFairness._totals
cost_fairness_report = CostFairness.cost_fairness_report





