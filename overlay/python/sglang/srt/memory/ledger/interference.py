"""Online, request-linked counterfactual interference accounting.

The simulator's LRU-quota counterfactual is replayed from successful request
entry timestamps, not completion order. Actual recovery is the measured H2D
copy time linked to a query by its internal request ID. Counterfactual misses
use the restore EWMA captured when that request entered. Native-KV recompute is
not inferred or silently added.
"""

from __future__ import annotations

from sglang.srt.memory.ledger.access_stack import AccessStack


from .impact import Impact



class Interference:
    @staticmethod
    def quotas(gpu_slots, weights, tenants):
        """Weighted integer slot quotas with the simulator's one-slot floor."""
        names = sorted(set(tenants) | set(weights))
        if not names:
            return {}
        if gpu_slots < 1:
            raise ValueError("gpu_slots must be positive")
        total = sum(weights.get(name, 1.0) for name in names)
        shares = {name: gpu_slots * weights.get(name, 1.0) / total for name in names}
        result = {name: max(1, int(share)) for name, share in shares.items()}
        while sum(result.values()) > gpu_slots:
            name = max(result, key=lambda key: (result[key] - shares[key], key))
            if result[name] <= 1:
                break
            result[name] -= 1
        return result

quotas = Interference.quotas



class OnlineInterference:
    def __init__(self):
        self.reset()

    def reset(self):
        self.accesses = {}
        self.recoveries = {}
        self.dropped_accesses = 0

    def record_access(
        self,
        request_id,
        session,
        tenant,
        operation,
        instance,
        at_ns,
        migration_ms,
    ):
        if not request_id:
            return
        if not isinstance(at_ns, int) or at_ns < 0:
            self.dropped_accesses += 1
            return
        key = (request_id, instance)
        self.accesses[key] = {
            "request_id": request_id,
            "session": session if instance is None else f"{session}@{instance}",
            "tenant": tenant,
            "operation": operation,
            "instance": instance,
            "at_ns": at_ns,
            "migration_ms": float(migration_ms),
        }

    def record_recovery(self, request_id, instance, migration_id, seconds):
        if not request_id or seconds <= 0:
            return
        key = (request_id, instance)
        migrations = self.recoveries.setdefault(key, {})
        migrations[migration_id] = float(seconds)

    def snapshot(self, gpu_slots, weights):
        base = {
            "model": "per-tenant-lru-quota-v1",
            "gpu_slots": gpu_slots,
            "weights": dict(weights),
            "actual_recovery_scope": "query-linked H2D copy seconds",
            "isolated_recovery_scope": "LRU quota misses priced by restore EWMA at entry",
            "dropped_accesses": self.dropped_accesses,
        }
        if not isinstance(gpu_slots, int) or gpu_slots < 1:
            return {
                **base,
                "status": "unavailable",
                "reason": "published GPU slot capacity is unavailable",
                "tenants": {},
                "phi_mean_ms": None,
                "phi_max_ms": None,
                "phi_worst": None,
            }

        events = sorted(
            self.accesses.values(),
            key=lambda event: (
                event["at_ns"],
                event["session"],
                event["operation"],
                event["request_id"],
            ),
        )
        quota = quotas(
            gpu_slots, weights, [event["tenant"] for event in events]
        )
        impacts = {}
        stacks = {}
        rows = {}
        for event in events:
            tenant = event["tenant"]
            stack = stacks.setdefault(tenant, AccessStack())
            row = rows.setdefault(
                tenant,
                {
                    "requests": 0,
                    "actual_recovery_ms": 0.0,
                    "isolated_recovery_ms": 0.0,
                    "recovered_queries": 0,
                },
            )
            recovery = sum(
                self.recoveries.get(
                    (event["request_id"], event["instance"]), {}
                ).values()
            )
            if event["operation"] == "query":
                row["requests"] += 1
                row["actual_recovery_ms"] += recovery * 1000.0
                row["recovered_queries"] += bool(recovery)
            session = event["session"]
            miss = session in stack and not stack.within(session, quota[tenant])
            # Commits update recency but neither side bills them to a query.
            if event["operation"] == "query":
                if tenant not in impacts:
                    impacts[tenant] = Impact("query_h2d_ms", "per-tenant-lru-quota-v1")
                impacts[tenant].add(recovery*1000., event["migration_ms"] if miss else 0.)
            if miss:
                row["isolated_recovery_ms"] += event["migration_ms"]
            stack.touch(session)

        event_ids = {event["request_id"] for event in events}
        pending = sum(
            request_id not in event_ids for request_id, _ in self.recoveries
        )
        complete = self.dropped_accesses == 0 and pending == 0
        for row in rows.values():
            actual = row["actual_recovery_ms"]
            isolated = row["isolated_recovery_ms"]
            row["actual_recovery_ms"] = round(actual, 6)
            row["isolated_recovery_ms"] = round(isolated, 6)
            row["phi_ms"] = (
                round(max(0.0, actual - isolated) / row["requests"], 6)
                if complete and row["requests"]
                else None
            )
        # Preserve v1, including its historical request-only matching convention.
        unmatched = sum(key not in self.accesses for key in self.recoveries)
        impact_ok = not self.dropped_accesses and not unmatched
        measured = [row["phi_ms"] for row in rows.values() if row["phi_ms"] is not None]
        worst = max(
            (tenant for tenant, row in rows.items() if row["phi_ms"] is not None),
            key=lambda tenant: rows[tenant]["phi_ms"],
            default=None,
        )
        return {
            **base,
            "status": "ok" if complete else "partial",
            "query_impact_v2": {
                "unmatched_recoveries": unmatched,
                "quota_oversubscribed": sum(quota.values()) > gpu_slots,
                "tenants": {k: v.snapshot(complete=impact_ok) for k, v in impacts.items()},
            },
            "events": len(events),
            "pending_recoveries": pending,
            "quota": quota,
            "tenants": rows,
            "phi_mean_ms": (
                round(sum(measured) / len(measured), 6) if measured else None
            ),
            "phi_max_ms": rows[worst]["phi_ms"] if worst is not None else None,
            "phi_worst": worst,
        }
