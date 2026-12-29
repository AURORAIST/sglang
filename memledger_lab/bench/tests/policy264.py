"""Read-only L3 action selector for exact prefill replay.

The selector has no scheduler hooks and cannot grant, drop or reorder a request.
It chooses an already legal native action after comparing the same physical
batch under an eager and an exact-shape graph estimate. Unknown estimates fall
back to native. A candidate must improve the affected domains without paying
for the improvement in another domain.
"""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Optional


class Policy264:
    Enum = Enum
    Optional = Optional
    dataclass = dataclass

    class Action(str, Enum):
        NATIVE = "native"
        EXACT_QUERY_GRAPH = "exact_query_graph"
        EXACT_COMMIT_GRAPH = "exact_commit_graph"
        DECODE_YIELD = "decode_yield"



    @dataclass(frozen=True)
    class Eligibility:
        action: Action
        ok: bool
        reason: str



    @dataclass(frozen=True)
    class CostVector:
        """A cost estimate at one decision point, in milliseconds.

        Values are deltas of the candidate against the same native action. A
        positive value is a new cost. None means the estimator has no evidence.
        """
        ttft: Optional[float] = None
        gap: Optional[float] = None
        commit_queue: Optional[float] = None
        candidate_overlap: Optional[float] = None
        tenant_debt: Optional[float] = None



    @staticmethod
    def exact_eligibility(
        *,
        role: str,
        live_tokens: int,
        physical_tokens: int,
        capture_tokens,
        single_request: bool,
        mixed: bool = False,
        query_enabled: bool,
        commit_enabled: bool,
        correctness_proven: bool,
        commit_tokens: int = 128,
    ) -> Eligibility:
        """Admit only the exact shape proved equivalent in isolation."""
        try:
            gears = frozenset(int(x) for x in capture_tokens)
        except (TypeError, ValueError):
            return Policy264.Eligibility(Policy264.Action.NATIVE, False, "invalid_capture_shapes")
        if role not in ("Q", "C"):
            return Policy264.Eligibility(Policy264.Action.NATIVE, False, "unknown_role")
        if not single_request:
            return Policy264.Eligibility(Policy264.Action.NATIVE, False, "multiple_requests")
        if mixed:
            return Policy264.Eligibility(Policy264.Action.NATIVE, False, "mixed_batch")
        if type(live_tokens) is not int or type(physical_tokens) is not int:
            return Policy264.Eligibility(Policy264.Action.NATIVE, False, "invalid_token_count")
        if live_tokens <= 0 or live_tokens != physical_tokens:
            return Policy264.Eligibility(Policy264.Action.NATIVE, False, "padding_or_span_mismatch")
        if live_tokens not in gears:
            return Policy264.Eligibility(Policy264.Action.NATIVE, False, "uncaptured_shape")
        if not correctness_proven:
            return Policy264.Eligibility(Policy264.Action.NATIVE, False, "equivalence_unproven")
        if role == "Q":
            return (
                Policy264.Eligibility(Policy264.Action.EXACT_QUERY_GRAPH, True, "exact_query")
                if query_enabled
                else Policy264.Eligibility(Policy264.Action.NATIVE, False, "query_graph_disabled")
            )
        if not commit_enabled:
            return Policy264.Eligibility(Policy264.Action.NATIVE, False, "commit_graph_disabled")
        if live_tokens != commit_tokens:
            return Policy264.Eligibility(Policy264.Action.NATIVE, False, "commit_shape_not_proven")
        return Policy264.Eligibility(Policy264.Action.EXACT_COMMIT_GRAPH, True, "exact_commit")



    @staticmethod
    def _known_nonincrease(values) -> bool:
        return all(value is not None and value <= 0 for value in values)



    @staticmethod
    def accept(
        action: Action,
        delta: CostVector,
        *,
        candidate_slots_free: int = 0,
        already_failed: bool = False,
    ) -> bool:
        """Apply the no-transfer rule to a legal action estimate.

        SLO-safe traffic is protected first. An action that helps a request already
        in violation may reduce its debt only when it cannot create debt elsewhere.
        Capacity, commit queue and per-tenant debt are hard guards in both cases.
        """
        if action == Policy264.Action.NATIVE:
            return True
        if candidate_slots_free < 0:
            return False
        fields = (
            delta.ttft,
            delta.gap,
            delta.commit_queue,
            delta.candidate_overlap,
            delta.tenant_debt,
        )
        if any(value is None for value in fields):
            return False
        if any(value > 0 for value in (delta.commit_queue, delta.candidate_overlap, delta.tenant_debt)):
            return False
        if any(value > 0 for value in (delta.ttft, delta.gap)):
            return False
        return Policy264._known_nonincrease(fields)



    @staticmethod
    def choose(
        *,
        eligibility: Eligibility,
        delta: CostVector,
        candidate_slots_free: int,
        already_failed: bool = False,
    ) -> Action:
        """Return one action. The caller keeps the native path for every rejection."""
        if not eligibility.ok:
            return Policy264.Action.NATIVE
        if eligibility.action == Policy264.Action.EXACT_COMMIT_GRAPH and candidate_slots_free < 0:
            return Policy264.Action.NATIVE
        return (
            eligibility.action
            if Policy264.accept(
                eligibility.action,
                delta,
                candidate_slots_free=candidate_slots_free,
                already_failed=already_failed,
            )
            else Policy264.Action.NATIVE
        )

