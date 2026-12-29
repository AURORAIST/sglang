"""B5 tests: per-rank audit, native cache split, shared-pool identity and W(t)."""

from __future__ import annotations

import copy

import pytest

from sglang.srt.memory.runtime.startup_audit import build_startup_audit

MiB = 1024 * 1024
GiB = 1024 * MiB
SESSION = 40 * MiB


def evidence():
    return {
        "allocator_backend": "cuda",
        "allocation_order": "weights -> state_pool -> native_kv -> graph",
        "state_pool_allocated_before_kv": True,
        "kv_pool_allocated_after_state": True,
        "cuda_memory_allocated_before_bytes": 70 * GiB,
        "cuda_memory_allocated_after_bytes": 76 * GiB,
        "cuda_memory_reserved_before_bytes": 72 * GiB,
        "cuda_memory_reserved_after_bytes": 80 * GiB,
        "mem_get_info_before_free_bytes": 26 * GiB,
        "mem_get_info_after_free_bytes": 19 * GiB,
        "non_overlap_check": True,
    }


def base_kwargs(**overrides):
    kwargs = dict(
        rank=0,
        rank_count=1,
        gpu_total_bytes=96 * GiB,
        model_weight_bytes=64 * GiB,
        native_attention_kv_reserved_bytes=2560 * MiB,
        native_mamba_ssm_state_bytes=2560 * MiB,
        graph_workspace_bytes=3 * GiB,
        runtime_overhead_bytes=3 * GiB,
        safety_margin_bytes=7 * GiB,
        session_bytes=SESSION,
        published_slots_cap=8,
        candidate_slots=2,
        memt_state_pool_bytes=10 * SESSION,
        observed_gpu_used_bytes=76 * GiB,
        allocator_evidence=evidence(),
    )
    kwargs.update(overrides)
    return kwargs


def test_shared_pool_counts_candidate_as_subset_not_extra_allocation():
    audit = build_startup_audit(**base_kwargs())
    assert audit["ok"], audit["errors"]
    assert audit["scope"] == "per_rank"
    assert audit["measured"]["actual_candidate_bytes"] == 2 * SESSION
    assert audit["measured"]["actual_published_state_bytes"] == 8 * SESSION
    assert audit["measured"]["memt_state_pool_bytes"] == 10 * SESSION
    assert audit["derived"]["state_pool_slots"] == 10
    assert audit["derived"]["published_alloc_slots"] == 8
    assert audit["derived"]["C_eff_physical"] == 8
    # candidate is a subset: published + candidate == pool, not pool + candidate
    assert (
        audit["measured"]["actual_published_state_bytes"]
        + audit["measured"]["actual_candidate_bytes"]
        == audit["measured"]["memt_state_pool_bytes"]
    )
    check = {c["name"]: c for c in audit["checks"]}
    assert check["shared_candidate_is_subset"]["ok"] is True


def test_native_attention_kv_and_mamba_ssm_both_enter_fixed_cost():
    full = build_startup_audit(**base_kwargs())
    no_mamba = build_startup_audit(**base_kwargs(native_mamba_ssm_state_bytes=0))
    no_kv = build_startup_audit(
        **base_kwargs(native_attention_kv_reserved_bytes=0)
    )
    assert full["measured"]["native_attention_kv_reserved_bytes"] == 2560 * MiB
    assert full["measured"]["native_mamba_ssm_state_bytes"] == 2560 * MiB
    assert full["measured"]["native_reserved_bytes"] == 5120 * MiB
    assert full["derived"]["B_fixed_bytes"] - no_mamba["derived"]["B_fixed_bytes"] == 2560 * MiB
    assert full["derived"]["B_fixed_bytes"] - no_kv["derived"]["B_fixed_bytes"] == 2560 * MiB
    assert full["derived"]["B_fixed_bytes"] == (
        64 * GiB + 5120 * MiB + 3 * GiB + 3 * GiB + 7 * GiB
    )
    assert full["derived"]["B_pool_bytes"] == 96 * GiB - full["derived"]["B_fixed_bytes"]


def test_adaptive_ceff_is_physical_ceiling_and_wt_is_separate():
    adaptive = {
        "enabled": True,
        "w_initial": 8,
        "w_current": 12,
        "w_min": 8,
        "w_max": 24,
        "w_peak": 24,
    }
    audit = build_startup_audit(
        **base_kwargs(
            published_slots_cap=24,
            memt_state_pool_bytes=26 * SESSION,
            published_pool_bytes=None,
            max_sessions=40,
            autosize=True,
            adaptive=adaptive,
        )
    )
    assert audit["ok"], audit["errors"]
    assert audit["derived"]["C_eff_physical"] == 24
    ab = audit["adaptive_budget"]
    assert ab["enabled"] is True
    assert ab["w_initial"] == 8
    assert ab["w_current"] == 12
    assert ab["w_peak"] == 24
    assert ab["w_max_eff"] == 24
    assert ab["c_eff_physical"] == 24
    assert audit["measured"]["actual_candidate_bytes"] == 2 * SESSION
    assert audit["derived"]["published_alloc_slots"] == 24


def test_adaptive_peak_over_physical_ceiling_and_bad_window_are_errors():
    bad = {
        "enabled": True,
        "w_initial": 8,
        "w_current": 12,
        "w_min": 8,
        "w_max": 24,
        "w_peak": 25,
    }
    audit = build_startup_audit(
        **base_kwargs(
            published_slots_cap=24,
            memt_state_pool_bytes=26 * SESSION,
            autosize=True,
            adaptive=bad,
        )
    )
    assert audit["ok"] is False
    assert any("w_peak" in err or "adaptive_ceff_separated" in err for err in audit["errors"])

    invalid_init = dict(bad, w_peak=24, w_initial=7)
    audit2 = build_startup_audit(
        **base_kwargs(
            published_slots_cap=24,
            memt_state_pool_bytes=26 * SESSION,
            autosize=True,
            adaptive=invalid_init,
        )
    )
    assert audit2["ok"] is False
    assert any("w_initial" in err for err in audit2["errors"])


def test_independent_pools_sum_explicitly_and_keep_rank_scope():
    audit = build_startup_audit(
        **base_kwargs(
            rank=1,
            rank_count=2,
            pool_layout="independent",
            published_pool_bytes=20 * SESSION,
            memt_state_pool_bytes=22 * SESSION,
            published_slots_cap=24,
            observed_gpu_used_bytes=77 * GiB,
        )
    )
    assert audit["ok"], audit["errors"]
    assert audit["rank"] == 1
    assert audit["scope"] == "per_rank"
    assert audit["derived"]["published_alloc_slots"] == 20
    assert audit["derived"]["C_eff_physical"] == 20
    assert audit["measured"]["actual_candidate_bytes"] == 2 * SESSION
    assert audit["measured"]["actual_published_state_bytes"] == 20 * SESSION
    assert audit["measured"]["memt_state_pool_bytes"] == 22 * SESSION


def test_allocator_evidence_is_required_and_fail_closed():
    no_evidence = build_startup_audit(**base_kwargs(allocator_evidence=None))
    assert no_evidence["ok"] is False
    assert any("allocator_evidence" in err for err in no_evidence["errors"])

    bad = copy.deepcopy(evidence())
    bad["non_overlap_check"] = False
    bad["mem_get_info_after_free_bytes"] = -1
    audit = build_startup_audit(**base_kwargs(allocator_evidence=bad))
    assert audit["ok"] is False
    text = " ".join(audit["errors"])
    assert "non_overlap_check" in text
    assert "mem_get_info_after_free_bytes" in text


def test_pool_identity_safety_margin_and_invalid_rank_fail():
    mismatched = build_startup_audit(
        **base_kwargs(memt_state_pool_bytes=10 * SESSION + 1)
    )
    assert mismatched["ok"] is False
    assert any("multiple" in err or "identity" in err for err in mismatched["errors"])

    unsafe = build_startup_audit(
        **base_kwargs(observed_gpu_used_bytes=96 * GiB - 7 * GiB + 1)
    )
    assert unsafe["ok"] is False
    assert any("safety_margin" in err for err in unsafe["errors"])

    too_small = build_startup_audit(
        **base_kwargs(memt_state_pool_bytes=1 * SESSION)
    )
    assert too_small["ok"] is False
    assert any("smaller than candidate" in err for err in too_small["errors"])

    with pytest.raises(ValueError):
        build_startup_audit(**base_kwargs(rank=2, rank_count=2))
    with pytest.raises(ValueError):
        build_startup_audit(**base_kwargs(gpu_total_bytes=-1))