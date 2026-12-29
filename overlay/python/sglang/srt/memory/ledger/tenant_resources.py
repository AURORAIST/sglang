"""Read-only per-tenant resource ledger and fairness summary.

The ledger is a view, not a policy: it merges session counters, the scoped
ledger, VDQ resource accounting and the tier manager's live placement view into
one tenant-keyed vector. Fairness metrics are computed from that same view and
never feed back into scheduling or placement.
"""

from __future__ import annotations

import math
import statistics

INT_FIELDS = (
    "queries",
    "commits",
    "tokens_read",
    "tokens_written",
    "tokens_reused",
    "tokens_recomputed",
    "sessions",
    "migrations",
    "migration_bytes",
    "evict_bytes",
    "restore_bytes",
    "service_first",
    "service_gaps",
    "late_first",
    "late_gap",
    "failed_queries",
    "live_gpu_slots",
    "live_host_slots",
)

FLOAT_FIELDS = (
    "compute_s",
    "extend_s",
    "decode_s",
    "kv_hold_s",
    "publish_s",
    "gpu_slot_s",
    "gpu_slot_fraction_s",
    "writeback_s",
    "evict_s",
    "restore_s",
    "migration_s",
    "gpu_state_bytes_s",
    "host_state_bytes_s",
    "kv_state_bytes_s",
)

FIELDS = INT_FIELDS + FLOAT_FIELDS

PLANNER_FIELDS = {
    "compute": "compute_s",
    "extend": "extend_s",
    "decode": "decode_s",
    "kv": "kv_hold_s",
    "publish": "publish_s",
    "slot_s": "gpu_slot_s",
    "mem": "gpu_slot_fraction_s",
    "writeback": "writeback_s",
}

SERVICE_FIELDS = {
    "first": "service_first",
    "gaps": "service_gaps",
    "late_first": "late_first",
    "late_gap": "late_gap",
    "failed_queries": "failed_queries",
}

_SCALAR_FIELDS = (
    "queries",
    "commits",
    "tokens_read",
    "tokens_written",
    "migrations",
    "migration_bytes",
    "migration_seconds",
)

# A dimension is included in the composite share only when the run actually
# used it. GPU slot-seconds and normalized slot-seconds are the same resource;
# prefer the raw unit and fall back to the normalized one when needed.
_COMPOSITE_CANDIDATES = (
    "compute_s",
    "kv_hold_s",
    "publish_s",
    "writeback_s",
    "evict_s",
    "restore_s",
    "gpu_state_bytes_s",
    "host_state_bytes_s",
    "kv_state_bytes_s",
)

_EXCLUDED_FROM_FAIRNESS = frozenset({"__other__", "__memt_warmup__"})

SEMANTICS = {
    "compute_s": "per-request share of measured batch seconds",
    "gpu_slot_s": "raw published GPU slot-seconds",
    "gpu_slot_fraction_s": "published slot usage normalized by capacity",
    "writeback_s": "writeback triggered by this tenant's requester",
    "evict_s": "migration seconds of this tenant's evicted sessions",
    "restore_s": "migration seconds restoring this tenant's sessions",
    "gpu_state_bytes_s": "matrix residency byte-seconds",
    "host_state_bytes_s": "host residency byte-seconds",
    "kv_state_bytes_s": "KV residency byte-seconds",
    "service_compliance": "1 - (late_first + late_gap) / observed token events",
}



class TenantResources:
    @staticmethod
    def _empty_row():
        row = {name: 0 for name in INT_FIELDS}
        row.update({name: 0.0 for name in FLOAT_FIELDS})
        return row

    @staticmethod
    def _number(value):
        if value is None or isinstance(value, bool):
            return 0
        if isinstance(value, (int, float)):
            return value
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0

    @staticmethod
    def _add(row, field, value):
        number = _number(value)
        if field in INT_FIELDS:
            row[field] += int(number)
        else:
            row[field] += float(number)

    @staticmethod
    def _round(value, digits=6):
        if value is None:
            return None
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return None
        number = float(value)
        if not math.isfinite(number):
            return None
        return round(number, digits)

    @staticmethod
    def jain_index(values):
        """Jain's fairness index: 1.0 is equal, lower is more concentrated."""
        clean = []
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            number = float(value)
            if math.isfinite(number) and number >= 0:
                clean.append(number)
        if not clean:
            return None
        total = sum(clean)
        squares = sum(value * value for value in clean)
        if squares <= 0:
            return None
        return (total * total) / (len(clean) * squares)

    @staticmethod
    def _composite_dimensions(totals):
        dimensions = []
        if totals.get("compute_s", 0) > 0:
            dimensions.append("compute_s")
        if totals.get("gpu_slot_s", 0) > 0:
            dimensions.append("gpu_slot_s")
        elif totals.get("gpu_slot_fraction_s", 0) > 0:
            dimensions.append("gpu_slot_fraction_s")
        for name in _COMPOSITE_CANDIDATES[1:]:
            if totals.get(name, 0) > 0:
                dimensions.append(name)
        if (
            not any(totals.get(name, 0) > 0 for name in ("writeback_s", "evict_s", "restore_s"))
            and totals.get("migration_s", 0) > 0
        ):
            dimensions.append("migration_s")
        return dimensions

    @staticmethod
    def compute_fairness(
        snapshot,
        *,
        weights=None,
        min_queries=8,
        min_service_samples=20,
    ):
        """Compute resource and service fairness from a tenant resource snapshot.

        Resource fairness compares each tenant's composite resource share with its
        query/token demand share and configured tenant weight. Service fairness uses
        the per-tenant token-event violation counters, with a minimum sample guard.
        """
        rows = {
            str(tenant): row
            for tenant, row in (snapshot.get("tenants") or {}).items()
            if isinstance(row, dict)
        }
        excluded = sorted(tenant for tenant in rows if tenant in _EXCLUDED_FROM_FAIRNESS)
        candidates = [
            tenant for tenant in rows if tenant not in _EXCLUDED_FROM_FAIRNESS
        ]
        pending = dict(snapshot.get("totals") or {})
        dimensions = _composite_dimensions(pending)

        included = []
        for tenant in candidates:
            row = rows[tenant]
            queries = float(_number(row.get("queries")))
            has_resource = any(float(_number(row.get(d))) > 0 for d in dimensions)
            if queries > 0 or has_resource:
                included.append(tenant)

        totals_by_dim = {
            name: sum(float(_number(rows[tenant].get(name))) for tenant in included)
            for name in dimensions
        }
        total_queries = sum(float(_number(rows[t].get("queries"))) for t in included)
        total_tokens = sum(
            float(_number(rows[t].get("tokens_read")))
            + float(_number(rows[t].get("tokens_written")))
            for t in included
        )
        tenant_weights = {}
        for tenant in included:
            value = 1.0
            if weights is not None:
                value = float(_number(weights.get(tenant, 1.0)))
            if not math.isfinite(value) or value <= 0:
                value = 1.0
            tenant_weights[tenant] = value
        total_weight = sum(tenant_weights.values())

        tenant_metrics = {}
        composite_shares = {}
        query_ratios = []
        for tenant in included:
            row = rows[tenant]
            shares = {}
            for name in dimensions:
                total = totals_by_dim[name]
                shares[name] = (
                    float(_number(row.get(name))) / total if total > 0 else 0.0
                )
            composite = sum(shares.values()) / len(dimensions) if dimensions else 0.0
            composite_shares[tenant] = composite
            queries = float(_number(row.get("queries")))
            demand_queries = queries / total_queries if total_queries > 0 else 0.0
            tokens = float(_number(row.get("tokens_read"))) + float(
                _number(row.get("tokens_written"))
            )
            demand_tokens = tokens / total_tokens if total_tokens > 0 else 0.0
            weight_share = (
                tenant_weights[tenant] / total_weight if total_weight > 0 else 0.0
            )
            share_ratio = (
                composite / demand_queries if demand_queries > 0 else None
            )
            share_ratio_tokens = (
                composite / demand_tokens if demand_tokens > 0 else None
            )
            share_ratio_weight = (
                composite / weight_share if weight_share > 0 else None
            )
            if share_ratio is not None:
                query_ratios.append(share_ratio)
            first = int(_number(row.get("service_first")))
            gaps = int(_number(row.get("service_gaps")))
            late_first = int(_number(row.get("late_first")))
            late_gap = int(_number(row.get("late_gap")))
            samples = first + gaps
            compliance = (
                max(0.0, min(1.0, 1.0 - (late_first + late_gap) / samples))
                if samples > 0
                else None
            )
            tenant_metrics[tenant] = {
                "queries": int(queries),
                "tokens": int(tokens),
                "resource_share": {
                    name: _round(value) for name, value in shares.items()
                },
                "composite_share": _round(composite),
                "demand_share_queries": _round(demand_queries),
                "demand_share_tokens": _round(demand_tokens),
                "weight_share": _round(weight_share),
                "share_ratio": _round(share_ratio),
                "share_ratio_tokens": _round(share_ratio_tokens),
                "share_ratio_weight": _round(share_ratio_weight),
                "service_samples": samples,
                "service_compliance": _round(compliance),
                "service_eligible": bool(
                    compliance is not None and samples >= min_service_samples
                ),
            }

        ratio_items = [
            (tenant, tenant_metrics[tenant]["share_ratio"])
            for tenant in included
            if tenant_metrics[tenant]["share_ratio"] is not None
        ]
        worst_ratio_tenant = None
        worst_ratio = None
        best_ratio = None
        median_ratio = None
        ratio_imbalance = None
        if ratio_items:
            worst_ratio_tenant, worst_ratio = max(
                ratio_items, key=lambda item: item[1]
            )
            best_ratio = min(value for _, value in ratio_items)
            median_ratio = statistics.median(value for _, value in ratio_items)
            ratio_imbalance = (
                worst_ratio / median_ratio if median_ratio > 0 else None
            )

        share_values = list(composite_shares.values())
        worst_share_tenant = (
            max(composite_shares, key=composite_shares.get) if composite_shares else None
        )
        worst_share = (
            composite_shares[worst_share_tenant] if worst_share_tenant else None
        )
        median_share = statistics.median(share_values) if share_values else None
        max_to_median = (
            worst_share / median_share
            if worst_share is not None and median_share and median_share > 0
            else None
        )

        by_dimension = {}
        for name in dimensions:
            values = [
                tenant_metrics[tenant]["resource_share"][name] for tenant in included
            ]
            if not values:
                by_dimension[name] = {"jain": None, "max_share": None, "max_tenant": None}
                continue
            max_tenant = max(
                included,
                key=lambda tenant: tenant_metrics[tenant]["resource_share"][name],
            )
            by_dimension[name] = {
                "jain": _round(jain_index(values)),
                "max_share": _round(max(values)),
                "max_tenant": max_tenant,
            }

        fair_sample = [
            tenant
            for tenant in included
            if float(_number(rows[tenant].get("queries"))) >= min_queries
        ]
        service_eligible = [
            tenant
            for tenant in included
            if tenant_metrics[tenant]["service_eligible"]
        ]
        low_sample_service = [
            tenant
            for tenant in included
            if 0 < tenant_metrics[tenant]["service_samples"] < min_service_samples
        ]
        service_jain = _round(
            jain_index(
                tenant_metrics[t]["service_compliance"] for t in service_eligible
            )
        )
        service_worst_tenant = None
        service_worst = None
        service_median = None
        service_imbalance = None
        if service_eligible:
            service_worst_tenant = min(
                service_eligible,
                key=lambda tenant: tenant_metrics[tenant]["service_compliance"],
            )
            service_worst = tenant_metrics[service_worst_tenant]["service_compliance"]
            service_median = statistics.median(
                tenant_metrics[t]["service_compliance"] for t in service_eligible
            )
            if service_worst and service_worst > 0:
                service_imbalance = service_median / service_worst

        return {
            "included_tenants": len(included),
            "excluded_tenants": excluded,
            "composite_dimensions": dimensions,
            "min_queries": min_queries,
            "min_service_samples": min_service_samples,
            "weighted": bool(weights),
            "jain_resource": _round(jain_index(composite_shares.values())),
            "jain_demand_relative": _round(jain_index(query_ratios)),
            "jain_weighted": _round(
                jain_index(
                    tenant_metrics[tenant]["share_ratio_weight"]
                    for tenant in included
                    if tenant_metrics[tenant]["share_ratio_weight"] is not None
                )
            ),
            "jain_resource_fair_sample": _round(
                jain_index(composite_shares[t] for t in fair_sample)
            ),
            "fair_sample_tenants": len(fair_sample),
            "worst_share_ratio": _round(worst_ratio),
            "worst_share_ratio_tenant": worst_ratio_tenant,
            "best_share_ratio": _round(best_ratio),
            "share_ratio_median": _round(median_ratio),
            "share_ratio_imbalance": _round(ratio_imbalance),
            "worst_resource_share": _round(worst_share),
            "worst_resource_tenant": worst_share_tenant,
            "max_to_median_resource_share": _round(max_to_median),
            "by_dimension": by_dimension,
            "service": {
                "eligible_tenants": len(service_eligible),
                "low_sample_tenants": len(low_sample_service),
                "jain_service": service_jain,
                "worst_service_tenant": service_worst_tenant,
                "worst_service_compliance": _round(service_worst),
                "median_service_compliance": _round(service_median),
                "service_imbalance": _round(service_imbalance),
            },
            "tenants": tenant_metrics,
        }

    @staticmethod
    def build_tenant_resources(
        *,
        tenants=None,
        scoped_tenants=None,
        planner_resources=None,
        resource_seconds=None,
        residency=None,
        service_tenants=None,
        weights=None,
        min_queries=8,
        min_service_samples=20,
        max_tenants=512,
    ):
        """Build a bounded tenant resource and fairness view without side effects."""
        limit = max(1, int(max_tenants or 512))
        rows = {}
        seen = set()
        collapsed = set()
        mapping = {}

        def row_for(tenant):
            key = str(tenant) if tenant is not None else "default"
            target = mapping.get(key)
            if target is None:
                if len(seen) < limit:
                    seen.add(key)
                    target = key
                else:
                    collapsed.add(key)
                    target = "__other__"
                mapping[key] = target
            return rows.setdefault(target, _empty_row())

        stats_tenants = tenants or {}
        for tenant, entry in stats_tenants.items():
            row = row_for(tenant)
            for name in _SCALAR_FIELDS:
                if name in entry:
                    target = "migration_s" if name == "migration_seconds" else name
                    _add(row, target, entry.get(name))

        stats_keys = {str(key) for key in stats_tenants}
        for tenant, entry in (scoped_tenants or {}).items():
            if not isinstance(entry, dict):
                continue
            row = row_for(tenant)
            _add(row, "sessions", entry.get("conversations"))
            _add(row, "tokens_reused", entry.get("tokens_reused"))
            _add(row, "tokens_recomputed", entry.get("tokens_recomputed"))
            if str(tenant) not in stats_keys:
                for name in _SCALAR_FIELDS:
                    target = "migration_s" if name == "migration_seconds" else name
                    _add(row, target, entry.get(name))
            _add(row, "evict_bytes", entry.get("evict_bytes"))
            _add(row, "evict_s", entry.get("evict_seconds"))
            _add(row, "restore_bytes", entry.get("restore_bytes"))
            _add(row, "restore_s", entry.get("restore_seconds"))
            resident = entry.get("residency") or {}
            if isinstance(resident, dict):
                matrix = resident.get("matrix") or {}
                host = resident.get("host") or {}
                kv = resident.get("kv") or {}
                _add(row, "gpu_state_bytes_s", matrix.get("byte_s"))
                _add(row, "host_state_bytes_s", host.get("byte_s"))
                _add(row, "kv_state_bytes_s", kv.get("byte_s"))

        planner_tenants = set(planner_resources or {}) | set(resource_seconds or {})
        for tenant in planner_tenants:
            row = row_for(tenant)
            planned = (planner_resources or {}).get(tenant) or {}
            fallback = (resource_seconds or {}).get(tenant) or {}
            for source, target in PLANNER_FIELDS.items():
                value = planned.get(source)
                if value is None:
                    value = fallback.get(source)
                _add(row, target, value)

        for tenant, entry in (service_tenants or {}).items():
            if not isinstance(entry, dict):
                continue
            row = row_for(tenant)
            for source, target in SERVICE_FIELDS.items():
                _add(row, target, entry.get(source))

        placement = residency or {}
        gpu = placement.get("gpu") or {}
        dram = placement.get("dram") or {}
        for tenant, count in (gpu.get("used_slots") or {}).items():
            _add(row_for(tenant), "live_gpu_slots", count)
        for tenant, count in (dram.get("used_slots") or {}).items():
            _add(row_for(tenant), "live_host_slots", count)

        totals = _empty_row()
        for row in rows.values():
            for name in FIELDS:
                totals[name] += row[name]

        result = {
            "schema": 1,
            "read_only": True,
            "capacity": {
                "gpu_slots": gpu.get("capacity_slots"),
                "host_slots": dram.get("capacity_slots"),
                "kv_tokens": placement.get("kv_tokens"),
            },
            "tenants": rows,
            "totals": totals,
            "overflow_tenants": len(collapsed),
            "semantics": dict(SEMANTICS),
        }
        result["fairness"] = compute_fairness(
            result,
            weights=weights,
            min_queries=min_queries,
            min_service_samples=min_service_samples,
        )
        return result

_add = TenantResources._add
_composite_dimensions = TenantResources._composite_dimensions
_empty_row = TenantResources._empty_row
_number = TenantResources._number
_round = TenantResources._round
build_tenant_resources = TenantResources.build_tenant_resources
compute_fairness = TenantResources.compute_fairness
jain_index = TenantResources.jain_index















