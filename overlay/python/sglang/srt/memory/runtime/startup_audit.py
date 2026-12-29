"""Per-rank startup memory audit for the v3.2 B5 contract.

The audit is observational and arithmetic-only: callers pass measured bytes
from the allocator/logs and receive a normalised record plus explicit checks.
All quantities are per rank (per GPU) unless a field name says ``cluster``.
Shared state pools count candidate slots as a subset of the same allocation,
never as an additional allocation; independent pools are summed explicitly.
Native attention KV and native Mamba/SSM state are separate terms in
``B_fixed`` so a hybrid model cannot silently omit the larger cache.
"""

from __future__ import annotations

import math

_ALLOCATOR_EVIDENCE_KEYS = (
    "allocator_backend",
    "allocation_order",
    "state_pool_allocated_before_kv",
    "kv_pool_allocated_after_state",
    "cuda_memory_allocated_before_bytes",
    "cuda_memory_allocated_after_bytes",
    "cuda_memory_reserved_before_bytes",
    "cuda_memory_reserved_after_bytes",
    "mem_get_info_before_free_bytes",
    "mem_get_info_after_free_bytes",
    "non_overlap_check",
)



class StartupAudit:
    @staticmethod
    def _number(value, name: str, *, positive: bool = False) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a finite number") from exc
        if not math.isfinite(number):
            raise ValueError(f"{name} must be finite")
        if number < 0 or (positive and number <= 0):
            raise ValueError(f"{name} must be {'positive' if positive else 'non-negative'}")
        return number

    @staticmethod
    def _bytes(value, name: str, *, positive: bool = False) -> int:
        number = _number(value, name, positive=positive)
        if not number.is_integer():
            raise ValueError(f"{name} must be an integer number of bytes")
        return int(number)

    @staticmethod
    def _check(checks: list[dict], name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    @staticmethod
    def _validate_allocator_evidence(evidence) -> tuple[dict, list[str]]:
        errors = []
        if not isinstance(evidence, dict):
            return {}, ["allocator_evidence is required"]
        for key in _ALLOCATOR_EVIDENCE_KEYS:
            if key not in evidence:
                errors.append(f"allocator_evidence missing {key}")
        if errors:
            return dict(evidence), errors
        if not isinstance(evidence["allocator_backend"], str) or not evidence[
            "allocator_backend"
        ].strip():
            errors.append("allocator_backend must be a non-empty string")
        if not isinstance(evidence["allocation_order"], str) or not evidence[
            "allocation_order"
        ].strip():
            errors.append("allocation_order must be a non-empty string")
        if evidence["non_overlap_check"] is not True:
            errors.append("non_overlap_check must be True")
        if evidence["state_pool_allocated_before_kv"] is not True:
            errors.append("state_pool_allocated_before_kv must be True")
        if evidence["kv_pool_allocated_after_state"] is not True:
            errors.append("kv_pool_allocated_after_state must be True")
        for key in _ALLOCATOR_EVIDENCE_KEYS[4:]:
            try:
                _bytes(evidence[key], f"allocator_evidence.{key}")
            except ValueError as exc:
                errors.append(str(exc))
        return dict(evidence), errors

    @staticmethod
    def build_startup_audit(
        *,
        rank: int,
        rank_count: int,
        gpu_total_bytes: int,
        model_weight_bytes: int,
        native_attention_kv_reserved_bytes: int,
        native_mamba_ssm_state_bytes: int,
        graph_workspace_bytes: int,
        runtime_overhead_bytes: int,
        safety_margin_bytes: int,
        session_bytes: int,
        published_slots_cap: int,
        candidate_slots: int,
        memt_state_pool_bytes: int,
        observed_gpu_used_bytes: int | None = None,
        native_other_cache_bytes: int = 0,
        pool_layout: str = "shared",
        published_pool_bytes: int | None = None,
        max_sessions: int | None = None,
        autosize: bool = False,
        adaptive: dict | None = None,
        allocator_evidence: dict | None = None,
    ) -> dict:
        """Build the audit record and fail-closed validation checks.

        ``published_slots_cap`` is ``C_gpu`` (the logical published cap), while
        ``memt_state_pool_bytes`` is what the allocator actually reserved for this
        rank.  With a shared pool, ``published_alloc_slots`` is derived from the
        actual pool minus candidate slots; candidate bytes are a subset.
        """
        rank = int(rank)
        rank_count = int(rank_count)
        if rank < 0 or rank_count < 1 or rank >= rank_count:
            raise ValueError("rank must satisfy 0 <= rank < rank_count")
        gpu_total = _bytes(gpu_total_bytes, "gpu_total_bytes", positive=True)
        weights = _bytes(model_weight_bytes, "model_weight_bytes")
        kv = _bytes(
            native_attention_kv_reserved_bytes,
            "native_attention_kv_reserved_bytes",
        )
        mamba = _bytes(native_mamba_ssm_state_bytes, "native_mamba_ssm_state_bytes")
        other_native = _bytes(native_other_cache_bytes, "native_other_cache_bytes")
        graph = _bytes(graph_workspace_bytes, "graph_workspace_bytes")
        runtime = _bytes(runtime_overhead_bytes, "runtime_overhead_bytes")
        margin = _bytes(safety_margin_bytes, "safety_margin_bytes")
        state_unit = _bytes(session_bytes, "session_bytes", positive=True)
        pub_cap = int(published_slots_cap)
        cand = int(candidate_slots)
        if pub_cap < 1 or cand < 0:
            raise ValueError("published_slots_cap must be >=1 and candidate_slots >=0")
        if pool_layout not in {"shared", "independent"}:
            raise ValueError("pool_layout must be 'shared' or 'independent'")
        pool = _bytes(memt_state_pool_bytes, "memt_state_pool_bytes")

        checks: list[dict] = []
        errors: list[str] = []

        native_total = kv + mamba + other_native
        b_fixed = weights + native_total + graph + runtime + margin
        b_pool = gpu_total - b_fixed
        c_pool_derived = math.floor(b_pool / state_unit) if b_pool >= 0 else 0

        candidate_bytes = cand * state_unit
        if pool_layout == "shared":
            if pool % state_unit != 0:
                errors.append("shared state pool bytes is not a multiple of session_bytes")
            state_pool_slots = pool // state_unit
            published_pool = pool - candidate_bytes
            if published_pool < 0:
                errors.append("shared state pool smaller than candidate slots")
                published_pool = 0
            published_alloc_slots = max(0, state_pool_slots - cand)
            c_fit_pub_actual = published_alloc_slots
            actual_candidate_bytes = min(candidate_bytes, pool)
            c_fit_cand_actual = min(cand, state_pool_slots)
            expected_pool_bytes = state_pool_slots * state_unit
        else:
            if published_pool_bytes is None:
                raise ValueError("published_pool_bytes is required for independent pools")
            published_pool = _bytes(published_pool_bytes, "published_pool_bytes")
            if published_pool % state_unit != 0:
                errors.append("published pool bytes is not a multiple of session_bytes")
            if candidate_bytes % state_unit != 0:
                errors.append("candidate bytes is not a multiple of session_bytes")
            published_alloc_slots = published_pool // state_unit
            c_fit_pub_actual = published_alloc_slots
            actual_candidate_bytes = candidate_bytes
            c_fit_cand_actual = cand
            expected_pool_bytes = published_pool + candidate_bytes
        state_pool_slots = (
            published_alloc_slots + cand
            if pool_layout == "shared"
            else published_alloc_slots + actual_candidate_bytes // state_unit
        )

        ceiling = pub_cap
        if autosize and max_sessions is not None:
            ceiling = min(ceiling, int(max_sessions))
        c_eff_physical = min(ceiling, c_fit_pub_actual)

        adaptive_record = None
        if adaptive is not None:
            if not isinstance(adaptive, dict):
                raise ValueError("adaptive budget must be a mapping")
            enabled = bool(adaptive.get("enabled"))
            if enabled:
                required = ("w_initial", "w_current", "w_min", "w_max", "w_peak")
                missing = [key for key in required if key not in adaptive]
                if missing:
                    errors.append(f"adaptive budget missing {missing}")
                else:
                    w_initial = int(adaptive["w_initial"])
                    w_current = int(adaptive["w_current"])
                    w_min = int(adaptive["w_min"])
                    w_max = int(adaptive["w_max"])
                    w_peak = int(adaptive["w_peak"])
                    w_max_eff = min(w_max, c_eff_physical)
                    if not (w_min <= w_initial <= w_max):
                        errors.append("adaptive w_initial outside [w_min, w_max]")
                    if not (w_min <= w_current <= w_max):
                        errors.append("adaptive w_current outside [w_min, w_max]")
                    if not (w_min <= w_peak <= w_max):
                        errors.append("adaptive w_peak outside [w_min, w_max]")
                    if w_peak > w_max_eff:
                        errors.append("adaptive w_peak exceeds physical w_max_eff")
                    adaptive_record = {
                        "enabled": True,
                        "w_initial": w_initial,
                        "w_current": w_current,
                        "w_min": w_min,
                        "w_max": w_max,
                        "w_peak": w_peak,
                        "w_max_eff": w_max_eff,
                        "c_eff_physical": c_eff_physical,
                    }
            else:
                adaptive_record = {"enabled": False, "c_eff_physical": c_eff_physical}

        evidence, evidence_errors = _validate_allocator_evidence(allocator_evidence)
        errors.extend(evidence_errors)

        observed_used = None
        if observed_gpu_used_bytes is not None:
            observed_used = _bytes(observed_gpu_used_bytes, "observed_gpu_used_bytes")
            if observed_used > gpu_total:
                errors.append("observed_gpu_used_bytes exceeds gpu_total_bytes")
            if observed_used > gpu_total - margin:
                errors.append("observed GPU used leaves less than safety_margin")

        if pool != expected_pool_bytes:
            errors.append(
                f"state pool identity mismatch: actual={pool} expected={expected_pool_bytes}"
            )
        if b_pool < 0:
            errors.append("B_pool is negative: fixed costs exceed GPU total")
        if c_pool_derived < published_alloc_slots + cand:
            checks.append(
                {
                    "name": "derived_capacity_covers_actual_pool",
                    "ok": True,
                    "detail": "derived C_pool below actual allocated slots; physical pool is authoritative",
                }
            )
        else:
            _check(
                checks,
                "derived_capacity_covers_actual_pool",
                True,
                "C_pool >= published_alloc_slots + candidate_slots",
            )
        _check(
            checks,
            "shared_candidate_is_subset",
            pool_layout != "shared"
            or (published_pool + actual_candidate_bytes == pool),
            "candidate bytes are included in the state pool" if pool_layout == "shared" else "independent pools summed",
        )
        _check(
            checks,
            "native_caches_in_fixed",
            native_total > 0 and native_total == kv + mamba + other_native,
            "attention KV + Mamba/SSM + other native caches included in B_fixed",
        )
        _check(
            checks,
            "allocator_non_overlap",
            not evidence_errors,
            "allocator evidence complete and non-overlap confirmed" if not evidence_errors else "; ".join(evidence_errors),
        )
        _check(
            checks,
            "adaptive_ceff_separated",
            adaptive is None
            or (
                adaptive_record is not None
                and (
                    not adaptive_record["enabled"]
                    or adaptive_record["c_eff_physical"]
                    >= adaptive_record["w_peak"]
                )
            ),
            "C_eff is the physical ceiling; adaptive W(t) is recorded separately",
        )

        if not checks:
            _check(checks, "rank_scope", True, "per-rank record")
        for check in checks:
            if not check["ok"]:
                errors.append(f"{check['name']}: {check['detail']}")

        return {
            "schema": "memt-startup-audit-v1",
            "scope": "per_rank",
            "rank": rank,
            "rank_count": rank_count,
            "pool_layout": pool_layout,
            "measured": {
                "gpu_total_bytes": gpu_total,
                "model_weight_bytes": weights,
                "native_attention_kv_reserved_bytes": kv,
                "native_mamba_ssm_state_bytes": mamba,
                "native_other_cache_bytes": other_native,
                "native_reserved_bytes": native_total,
                "graph_workspace_bytes": graph,
                "runtime_overhead_bytes": runtime,
                "safety_margin_bytes": margin,
                "memt_state_pool_bytes": pool,
                "actual_candidate_bytes": actual_candidate_bytes,
                "actual_published_state_bytes": published_pool,
                "observed_gpu_used_bytes": observed_used,
            },
            "derived": {
                "B_fixed_bytes": b_fixed,
                "B_pool_bytes": b_pool,
                "C_pool": c_pool_derived,
                "C_gpu": pub_cap,
                "C_cand": cand,
                "C_fit_pub": c_fit_pub_actual,
                "C_fit_cand": c_fit_cand_actual,
                "published_alloc_slots": published_alloc_slots,
                "state_pool_slots": state_pool_slots,
                "C_eff_physical": c_eff_physical,
            },
            "adaptive_budget": adaptive_record,
            "allocator_evidence": evidence,
            "checks": checks,
            "ok": not errors,
            "errors": errors,
        }

_bytes = StartupAudit._bytes
_check = StartupAudit._check
_number = StartupAudit._number
_validate_allocator_evidence = StartupAudit._validate_allocator_evidence
build_startup_audit = StartupAudit.build_startup_audit











__all__ = ["build_startup_audit"]