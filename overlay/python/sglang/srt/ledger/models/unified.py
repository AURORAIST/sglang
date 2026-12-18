"""CL5: Unified Cost Model implementation.

The ledger records quantities - byte-seconds, tokens, milliseconds. This model
turns them into one comparable number with a single price list:

    cost = Σ (unit_price[d] × quantity[d])

There is exactly one pricing entry point. The old weighted score and the price
vector disagreed by orders of magnitude on recompute, so a bottleneck could
flip depending on which one a reader called; that is gone. Weights are now just
entries in ``unit_prices``.

Two things are deliberately *not* folded into the total:

* **cache saving** is a counterfactual benefit (what a hit avoided), reported
  next to the actual cost with its own status. Subtracting it from the actual
  GPU time would double-count the win.
* **avoidable recompute** is classified from events, never from a fixed ratio.
  It is reported as its own analysis so the reader can compare "how much was
  spent" with "how much could have been avoided".
"""

from typing import Any, Dict, Optional, Tuple

from sglang.srt.ledger.pricing import UNIT_PRICES

# Relative prices, not currency. The table lives in ``ledger.pricing`` so the
# system summary, the tenant rollup and the conversation view cannot drift
# apart; override an entry there and every priced view moves together.
DEFAULT_UNIT_PRICES: Dict[str, float] = dict(UNIT_PRICES)


class UnifiedCostModel:
    """One price list, one total, and the analyses that justify it."""

    def __init__(self, unit_prices: Optional[Dict[str, float]] = None):
        self.unit_prices = {**DEFAULT_UNIT_PRICES, **(unit_prices or {})}

    # ---- quantities -------------------------------------------------------

    def get_cost_vector(self, ledger_summary: Dict[str, Any]) -> Dict[str, Any]:
        """Return the raw physical quantities in one flat vector."""
        space = ledger_summary.get("space", {})
        lifecycle = space.get("lifecycle") or {}
        costs: Dict[str, Any] = {
            "hbm_byte_s": space.get("hbm_allocated", {}).get("byte_s", 0.0),
            "kv_byte_s": space.get("kv_allocated", {}).get("byte_s", 0.0),
            "mamba_byte_s": space.get("mamba_allocated", {}).get("byte_s", 0.0),
            "dram_byte_s": space.get("dram_allocated", {}).get("byte_s", 0.0),
            # Collected by the space tracker but previously left out of the
            # priced vector, so a warm-up's residency never reached the total.
            "shadow_kv_byte_s": space.get("shadow_kv_allocated", {}).get("byte_s", 0.0),
            "shadow_ready_byte_s": (lifecycle.get("shadow_ready") or {}).get(
                "byte_s", 0.0
            ),
        }

        migration = ledger_summary.get("migration", {})
        costs["migration_ms"] = sum(
            d.get("total_duration_ms", 0.0)
            for d in migration.values()
            if isinstance(d, dict)
        )
        costs["migration_mib"] = sum(
            d.get("total_mib", 0.0)
            for d in migration.values()
            if isinstance(d, dict)
        )

        recompute = ledger_summary.get("recompute", {})
        costs["recompute_tokens"] = recompute.get("total_recomputed_tokens", 0)
        costs["avoidable_recompute_tokens"] = recompute.get(
            "avoidable_recompute_tokens", 0
        )
        costs["unknown_recompute_tokens"] = recompute.get(
            "unknown_recompute_tokens", 0
        )
        costs["avoidable_ratio"] = recompute.get("avoidable_ratio")

        update = ledger_summary.get("update", {})
        costs["update_ms"] = sum(
            d.get("total_duration_ms", 0.0)
            for d in update.values()
            if isinstance(d, dict)
        )

        compute = ledger_summary.get("compute", {})
        costs["compute_ms"] = compute.get("forward_ms", 0.0)
        costs["prefill_ms"] = compute.get("prefill_ms", 0.0)
        costs["decode_ms"] = compute.get("decode_ms", 0.0)
        costs["prefill_tokens"] = compute.get("prefill_tokens", 0)
        costs["decode_tokens"] = compute.get("decode_tokens", 0)
        costs["ms_per_1k_tokens"] = compute.get("ms_per_1k_tokens", 0.0)
        costs["ms_per_1k_prefill_tokens"] = compute.get(
            "ms_per_1k_prefill_tokens"
        )
        costs["attributed_compute_ms"] = compute.get("attributed_compute_ms", 0.0)
        costs["unattributed_compute_ms"] = compute.get(
            "unattributed_compute_ms", 0.0
        )

        cache = ledger_summary.get("cache", {})
        costs["cache_hit_tokens"] = cache.get("hit_tokens", 0)
        costs["cache_miss_tokens"] = cache.get("miss_tokens", 0)
        costs["cache_evicted_tokens"] = cache.get("evicted_tokens", 0)
        costs["cache_avoided_ms"] = cache.get("avoided_recompute_ms")
        costs["saving_status"] = cache.get("saving_status", "unknown")

        time_summary = ledger_summary.get("time", {})
        costs["time_wait_ms"] = time_summary.get("total_wait_ms", 0.0)
        costs["queue_wait_ms"] = time_summary.get("queue_wait_ms", 0.0)
        costs["control_ms"] = time_summary.get("control_ms", 0.0)
        costs["decode_cadence_ms"] = time_summary.get("decode_cadence_ms", 0.0)

        return costs

    # ---- pricing ----------------------------------------------------------

    def priced_vector(self, ledger_summary: Dict[str, Any]) -> Dict[str, float]:
        """Multiply each priced quantity by its single unit price."""
        vector = self.get_cost_vector(ledger_summary)
        return {
            name: price * (vector.get(name) or 0.0)
            for name, price in self.unit_prices.items()
        }

    def saving_vector(
        self, ledger_summary: Dict[str, Any]
    ) -> Tuple[Dict[str, float], str]:
        """Counterfactual value of cache hits, and whether it is measurable."""
        vector = self.get_cost_vector(ledger_summary)
        avoided = vector.get("cache_avoided_ms")
        if avoided is None:
            return {}, "unknown"
        price = self.unit_prices.get("compute_ms", 1.0)
        return {"cache_avoided_ms": avoided * price}, "estimated"

    def total_cost(self, ledger_summary: Dict[str, Any]) -> float:
        return sum(self.priced_vector(ledger_summary).values())

    # ---- aggregation ------------------------------------------------------

    def summarize(
        self,
        ledger_summary: Dict[str, Any],
        tenant_of: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Price the ledger and aggregate it by session and tenant."""
        tenant_of = tenant_of or {}
        vector = self.get_cost_vector(ledger_summary)
        priced = self.priced_vector(ledger_summary)
        saving, saving_status = self.saving_vector(ledger_summary)
        total = sum(priced.values())
        saved = sum(saving.values())

        recompute_price = self.unit_prices.get("recompute_tokens", 0.0)
        avoidable = {
            "recompute_tokens": vector["avoidable_recompute_tokens"],
            "cost": vector["avoidable_recompute_tokens"] * recompute_price,
            "ratio": vector["avoidable_ratio"],
            "unknown_tokens": vector["unknown_recompute_tokens"],
            # An upper bound from event reasons, not a measured saving: only a
            # paired reference run proves a cost removable.
            "basis": "potential",
        }

        compute_price = self.unit_prices.get("compute_ms", 1.0)
        attributed_ms = vector["attributed_compute_ms"]
        unattributed_ms = vector["unattributed_compute_ms"]
        attribution = {
            "attributed_compute_ms": attributed_ms,
            "unattributed_compute_ms": unattributed_ms,
            "total_compute_ms": vector["compute_ms"],
            "attributed_cost": attributed_ms * compute_price,
            "unattributed_cost": unattributed_ms * compute_price,
            "balanced": abs(attributed_ms + unattributed_ms - vector["compute_ms"])
            <= 1e-6,
        }

        by_session: Dict[str, Dict[str, Any]] = {}
        by_tenant: Dict[str, Dict[str, Any]] = {}
        for session_id, quantities in (
            ledger_summary.get("by_session") or {}
        ).items():
            session_vector = self._vector_from_quantities(quantities)
            session_priced = {
                name: price * (session_vector.get(name) or 0.0)
                for name, price in self.unit_prices.items()
            }
            session_total = sum(session_priced.values())
            tenant_id = tenant_of.get(session_id, "default")
            session_avoidable = (
                session_vector["avoidable_recompute_tokens"] * recompute_price
            )
            by_session[session_id] = {
                "tenant_id": tenant_id,
                "vector": session_vector,
                "priced": session_priced,
                "total_cost": session_total,
                "avoidable_cost": session_avoidable,
            }

            bucket = by_tenant.setdefault(
                tenant_id,
                {
                    "priced": {},
                    "total_cost": 0.0,
                    "avoidable_cost": 0.0,
                    "sessions": 0,
                },
            )
            for name, value in session_priced.items():
                bucket["priced"][name] = bucket["priced"].get(name, 0.0) + value
            bucket["total_cost"] += session_total
            bucket["avoidable_cost"] += session_avoidable
            bucket["sessions"] += 1

        return {
            "vector": vector,
            "priced": priced,
            "saving": saving,
            "saving_status": saving_status,
            "total_cost": total,
            "total_saving": saved,
            "bottleneck": self._identify_bottleneck(priced),
            "avoidable": avoidable,
            "attribution": attribution,
            "by_session": by_session,
            "by_tenant": by_tenant,
            "unit_prices": dict(self.unit_prices),
        }

    @staticmethod
    def _vector_from_quantities(quantities: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "hbm_byte_s": quantities.get("hbm_byte_s", 0.0),
            "kv_byte_s": quantities.get("kv_byte_s", 0.0),
            "mamba_byte_s": quantities.get("mamba_byte_s", 0.0),
            "dram_byte_s": quantities.get("dram_byte_s", 0.0),
            "migration_ms": quantities.get("migration_ms", 0.0),
            "migration_mib": quantities.get("migration_bytes", 0.0) / (1024 * 1024),
            "recompute_tokens": quantities.get("recompute_tokens", 0.0),
            "avoidable_recompute_tokens": quantities.get(
                "avoidable_recompute_tokens", 0.0
            ),
            "update_ms": quantities.get("update_ms", 0.0),
            "compute_ms": quantities.get("compute_ms", 0.0),
            "prefill_tokens": quantities.get("prefill_tokens", 0.0),
            "decode_tokens": quantities.get("decode_tokens", 0.0),
            "ms_per_1k_tokens": quantities.get("ms_per_1k_tokens", 0.0),
            "cache_hit_tokens": quantities.get("hit_tokens", 0.0),
            "cache_miss_tokens": quantities.get("miss_tokens", 0.0),
            "cache_evicted_tokens": quantities.get("evicted_tokens", 0.0),
            "cache_avoided_ms": quantities.get("cache_avoided_ms"),
            "time_wait_ms": quantities.get("time_wait_ms", 0.0),
            "queue_wait_ms": quantities.get("stages", {}).get("queue_wait", 0.0),
            "decode_cadence_ms": quantities.get("decode_cadence_ms", 0.0),
        }

    # ---- diagnosis --------------------------------------------------------

    @staticmethod
    def _identify_bottleneck(priced: Dict[str, float]) -> str:
        if not priced or max(priced.values(), default=0.0) <= 0:
            return "none"
        return max(priced, key=priced.get)
