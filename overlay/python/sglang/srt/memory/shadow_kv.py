"""Low-priority candidate prefill for post-publish KV reuse.

The scheduler owns the native request, while MemT owns the candidate lease. No
user session or token history is borrowed: completed rows enter a separate
shadow slot and SessionMemory promotes them only after a successful publish.
"""

from __future__ import annotations

import hashlib
import logging
import time
from array import array

from sglang.srt.memory.protocol import MemoryRequest, is_shadow_rid
from sglang.srt.memory.runtime.config import ShadowKVConfig

logger = logging.getLogger(__name__)

# Weight of the newest warm-up outcome in the per-session reuse estimate.
REUSE_EWMA_ALPHA = 0.3
# Weight of the newest observed idle window in the per-session estimate.
WINDOW_EWMA_ALPHA = 0.5
# Gaps that must be observed before an inferred window may gate admission. One
# sample is a scheduling accident; two is weak evidence, and below that the
# prior is kept instead of rejecting every candidate on a guess.
MIN_WINDOW_SAMPLES = 2
# Upper bound on the reads one warm-up is credited with. A lineage can serve a
# long session, but admission should not extrapolate a dozens-turn horizon from
# a handful of observed reads.
MAX_EXPECTED_REUSES = 32


class ShadowKV:
    def __init__(self, memory, config: ShadowKVConfig):
        self.memory = memory
        self.scheduler = memory.scheduler
        self.config = config
        self.pending: set[str] = set()
        self.inflight: dict[str, str] = {}
        self._text_prefix: tuple[int, ...] | None = None
        self._started: dict[str, float] = {}
        self.last_warm_ms: float | None = None
        # Exact warm duration per session, kept after promotion so a client can
        # attribute the cost of each warm-up to its publish.
        self.warm_ms: dict[str, float] = {}
        # Admission accounting. Every candidate is decided once, even when the
        # feature is off, so an operator can see what admission would do.
        self.decisions: dict[str, int] = {}
        self.would_admit_disabled = 0
        self.last_decision: dict | None = None
        # [timestamp, gpu_ms, rid]. The millisecond charge is provisional until
        # the warm-up retires: a preempted attempt costs what it actually ran,
        # not what admission predicted it would run.
        self._spent: list[list] = []
        # Expected gain of each session currently holding a shadow slot. When the
        # slots are scarce this is the opportunity cost a new candidate must
        # beat; a candidate that loses simply leaves the incumbent in place.
        self.slot_gain: dict[str, float] = {}
        # Warm-ups evicted because a better candidate needed their slot. Kept so
        # the price of admission is visible, not just the winner.
        self.displaced: list[dict] = []
        self._max_displaced = 200
        # Strategy efficiency, measured against what it actually spent. A warm-up
        # that never becomes a reuse is GPU time with no return; reporting both
        # sides keeps admission honest instead of looking good on hit rate alone.
        self.started = 0
        self.restores = 0
        self.reused_count = 0
        self.native_continuation_restores = 0
        self.gpu_spent_ms = 0.0
        self.wasted_gpu_ms = 0.0
        # Publishes that arrived while a warm-up was still running: those rows
        # can never be read by the version that just published.
        self.expired_at_publish = 0
        # Calibration readback: predicted vs measured warm over completed
        # warm-ups, so the coefficients can be checked against reality.
        self.warm_predicted_ms = 0.0
        self.warm_measured_ms = 0.0
        self.warm_samples = 0
        # The raw estimate used for the newest decision per session. Kept apart
        # from the calibrated value so feedback cannot compound on itself.
        self._estimate: dict[str, tuple[float, float]] = {}
        # Measured window per session: the idle span between a publish and the
        # next foreground request. That is the whole deadline a warm-up has — a
        # foreground submit retires it — so it is what completion is tested
        # against.
        self._published_at: dict[str, float] = {}
        self.observed_window_ms: dict[str, float] = {}
        # One commit that already covers the warm-up proves a warm-up that size
        # can finish, so the completion test uses the longest interval seen. A
        # smoothed mean can sit below the warm-up even when every interval could
        # fit it, which would make p zero forever and shut admission on its own
        # evidence.
        self.observed_window_max_ms: dict[str, float] = {}
        self.window_samples: dict[str, int] = {}
        # Warm-ups whose publish already passed while they were still running.
        # Their rows can never be promoted, so the GPU time still owed to them is
        # pure waste; they are retired at the next batch boundary.
        self._abandoned: dict[str, str] = {}
        # Warm-up identity is the prefix it built, not the publish version it
        # was built for. ``_lineage_tokens`` is how many tokens that prefix has,
        # so an append-only commit can be recognised as a continuation instead of
        # a change; ``_lineage_hits`` counts reads that avoided a full prefill,
        # which is the only evidence of how many more beneficial reads to expect.
        self._lineage_tokens: dict[str, int] = {}
        self._lineage_hits: dict[str, int] = {}
        # Measured reuse, keyed by session: how often a warm-up this session
        # paid for actually became the published KV. Admission consumes it only
        # after enough resolved attempts, and an attempt stays "open" until it
        # is promoted or invalidated so one attempt is never counted twice.
        self.reuse: dict[str, dict] = {}
        self._reuse_open: set[str] = set()
        # A publish installs rows; a later restore that avoids a full prefill is
        # the reuse. The two are counted apart so a promotion nobody reads is not
        # mistaken for benefit.
        self.promotions: dict[str, int] = {}
        self.reuses: dict[str, int] = {}
        self._promoted: set[str] = set()
        self.bootstrap_used: dict[str, int] = {}
        # Global exploration spend, so unsampled priors cannot run forever.
        self.explore_spent_ms = 0.0
        # Warm-ups the scheduler killed before they produced rows: the price of
        # a preemptible token, reported so it can be weighed against what it
        # bought.
        self.preempted = 0
        self.total_warmed_tokens = 0
        # Detailed event history for cost model verification (E5)
        self.history: list[dict] = []
        self._max_history = 1000

    def _record_event(self, event_type: str, **kwargs) -> None:
        self.history.append({
            "type": event_type,
            "timestamp": time.time(),
            "mono": time.monotonic(),
            **kwargs
        })
        if len(self.history) > self._max_history:
            self.history.pop(0)

    def on_candidate_ready(self, session: str) -> None:
        if not self.memory.retain_kv:
            return
        if session not in self.memory.runtime.kv_sessions:
            return
        if self.config.enabled and not self.config.dry_run:
            self.pending.add(session)
            return
        # Off or dry-run: nothing may start, but the decision is still recorded.
        self._count(self._decide(session), disabled=True)

    def on_batch_finished(self) -> None:
        """Run at the same batch boundary on every TP rank."""
        for session in sorted(tuple(self._abandoned)):
            rid = self._abandoned.pop(session)
            if self.inflight.get(session) != rid:
                continue
            retire = getattr(self.memory, "retire", None)
            if retire is None:
                continue
            try:
                retire(rid)
            except Exception:
                logger.warning(
                    "Shadow KV could not retire abandoned warm-up %s", rid, exc_info=True
                )
        if not self.pending:
            return
        for session in sorted(tuple(self.pending)):
            self._try_start(session)

    def on_request_retired(self, rid: str, completed: bool = True) -> None:
        """Close the warm-up that ``rid`` owned, if any.

        ``completed`` is what the caller observed about the request. It is
        recorded with the event but does not decide the outcome: the shadow slot
        is, because a completed warm-up can still save no rows.
        """
        if not is_shadow_rid(rid):
            return
        session = MemoryRequest.from_rid(rid).session
        if self.inflight.get(session) == rid:
            self.inflight.pop(session, None)
            started = self._started.pop(session, None)
            if started is not None:
                warm = round((time.monotonic() - started) * 1000, 2)
                self.last_warm_ms = warm
                self.warm_ms[session] = warm
                self._settle_spend(rid, warm)
                self.gpu_spent_ms += warm
                cache = self.memory._streaming_cache()
                slot = getattr(cache, "shadow_slots", {}).get(session)
                if slot is not None:
                    # Calibration only trusts warm-ups that produced rows; an
                    # aborted prefill stopped early and would bias the ratio.
                    predicted = self._estimate.get(session, (warm, 0.0))[0]
                    self.warm_samples += 1
                    self.warm_predicted_ms += predicted
                    self.warm_measured_ms += warm
                    self.total_warmed_tokens += slot.kv_committed_len

                # The warm-up's milliseconds are already priced through the
                # compute domain, which the prefill shares with every other
                # forward. Recording the same interval again as a control
                # "update" charged it twice, and at the update unit price.
                self._record_event(
                    "complete", session=session, rid=rid, warm_ms=warm,
                    completed=completed,
                )
            cache = self.memory._streaming_cache()
            if session not in getattr(cache, "shadow_slots", {}):
                # An aborted warm-up never reaches the save path, so its slot
                # description would otherwise outlive the request that owned it.
                self.preempted += 1
                self.slot_gain.pop(session, None)
                wasted = self.warm_ms.get(session)
                if wasted:
                    self.wasted_gpu_ms += wasted
                self._record_event(
                    "preempted", session=session, rid=rid, completed=completed
                )
                discard = getattr(cache, "discard_shadow_slot", None)
                if discard is not None:
                    discard(session)
        self.pending.discard(session)

    def on_published(self, session: str) -> None:
        """A publish happened: start the idle clock the next turn will close.

        A warm-up still running belongs to the previous state and can no longer
        be read, so it is retired at the next batch boundary instead of being
        allowed to finish.
        """
        self._published_at[session] = time.monotonic()
        rid = self.inflight.get(session)
        if rid is not None:
            self.expired_at_publish += 1
            self._abandoned[session] = rid
            self._record_event("expired_at_publish", session=session, rid=rid)
        self.pending.discard(session)

    def on_promoted(self, session: str, promoted: bool) -> None:
        """A publish tried to promote this session's warmed rows.

        Promotion installs the rows; it does not prove anyone will read them.
        The reuse sample stays open until a restore avoids a full prefill, and
        the next warm-up charges it as a miss if that never happens.
        """
        if not promoted:
            self._resolve_reuse(session, False)
            wasted = self.warm_ms.get(session)
            if wasted:
                self.wasted_gpu_ms += wasted
            self._record_event("promotion_failed", session=session)
            return
        self.promotions[session] = self.promotions.get(session, 0) + 1
        self._promoted.add(session)
        # The promoted rows are no longer a candidate competing for the warm slot.
        self.slot_gain.pop(session, None)
        self._record_event("promoted", session=session)
        cache = self.memory._streaming_cache()
        if cache is not None and getattr(cache, "on_slot_restored", None) is None:
            cache.on_slot_restored = self.on_slot_used

    def on_slot_used(self, session: str, avoided_full_prefill: bool) -> None:
        """Classify a promoted-slot read by its no-Shadow counterfactual.

        A native continuation would have reused the previous turn's KV without
        Shadow KV, so it is a restore but not a reuse and must not extend the
        lineage horizon or resolve the warm-up's hit-rate sample.
        """
        if session not in self._promoted:
            return
        self.restores += 1
        self._record_event(
            "restored",
            session=session,
            avoided_full_prefill=avoided_full_prefill,
        )
        if not avoided_full_prefill:
            self.native_continuation_restores += 1
            return
        self.reuses[session] = self.reuses.get(session, 0) + 1
        self.reused_count += 1
        self._lineage_hits[session] = self._lineage_hits.get(session, 0) + 1
        self._record_event(
            "reused", session=session, lineage_hits=self._lineage_hits[session]
        )
        self._resolve_reuse(session, True)

    def _expected_reuses(self, session: str) -> float:
        """Reads one warm-up is expected to serve before the prefix changes.

        Admission needs a horizon of counterfactual full-prefill avoidances, not
        a count of native continuations that would hit without Shadow KV. The
        observed beneficial reads are floored at one (the pessimistic case) and
        capped so a few reads cannot project an unlimited session.
        """
        hits = self._lineage_hits.get(session, 0)
        if hits > 0:
            return float(min(MAX_EXPECTED_REUSES, hits))
        promotions = self.promotions.get(session, 0)
        if promotions:
            # No read on the current lineage yet: fall back to the average the
            # previous ones delivered.
            return float(
                min(
                    MAX_EXPECTED_REUSES,
                    max(1.0, self.reuses.get(session, 0) / promotions),
                )
            )
        return 1.0

    def invalidate(self, session: str) -> None:
        """Invalidate rows when the candidate changes or disappears."""
        self.pending.discard(session)
        self._promoted.discard(session)
        self.warm_ms.pop(session, None)
        self.slot_gain.pop(session, None)
        self._lineage_tokens.pop(session, None)
        self._lineage_hits.pop(session, None)
        self._published_at.pop(session, None)
        self._abandoned.pop(session, None)
        cache = self.memory._streaming_cache()
        # A slot that never reaches a publish paid GPU time for nothing: it is
        # exactly the outcome the reuse estimate has to learn from.
        warming = session in self._reuse_open or session in getattr(
            cache, "shadow_slots", {}
        )
        slot = getattr(cache, "shadow_slots", {}).get(session)
        warm_tokens = int(getattr(slot, "kv_committed_len", 0) or 0) if slot else 0
        discard = getattr(cache, "discard_shadow_slot", None)
        if discard is not None:
            discard(session)
        if warming:
            # CL7: rows built for a candidate that never published are a pure
            # cache loss; the compute paid for them through the compute domain.
            from sglang.srt.ledger.integration import record_cache_eviction

            record_cache_eviction(
                getattr(self.scheduler, "cost_tracker", None),
                session,
                tokens=warm_tokens,
                reason="shadow_invalidate",
            )
            self._resolve_reuse(session, False)

    def before_native_prepare(self, request: MemoryRequest) -> None:
        # Any foreground request closes the idle window that opened at the last
        # publish. That span is the whole deadline a warm-up has: it is retired
        # the moment real work arrives, so a warm-up longer than this window can
        # never be read.
        self._observe_window(request.session)
        if request.operation != "commit":
            return
        # A commit that only appends keeps the warmed rows a valid prefix of the
        # new candidate, so it is a continuation, not a change. Invalidating on
        # every commit tied each warm-up to a single publish and made it
        # impossible to amortise; only a rewrite (a shorter or diverging
        # candidate) really invalidates the lineage.
        warmed = self._lineage_tokens.get(request.session)
        length = request.length or 0
        if warmed is not None and length >= warmed:
            return
        self.invalidate(request.session)

    def _observe_window(self, session: str) -> None:
        """Close the publish-to-next-request gap into a window estimate."""
        if not self.config.observe_window:
            self._published_at.pop(session, None)
            return
        published = self._published_at.pop(session, None)
        if published is None:
            return
        gap = (time.monotonic() - published) * 1000
        previous = self.observed_window_ms.get(session)
        window = (
            gap
            if previous is None
            else WINDOW_EWMA_ALPHA * gap + (1 - WINDOW_EWMA_ALPHA) * previous
        )
        self.observed_window_ms[session] = window
        self.window_samples[session] = self.window_samples.get(session, 0) + 1
        self.observed_window_max_ms[session] = max(
            gap, self.observed_window_max_ms.get(session, 0.0)
        )
        self._record_event(
            "observed_window",
            session=session,
            window_ms=round(gap, 2),
            ewma_ms=round(window, 2),
            max_ms=round(self.observed_window_max_ms[session], 2),
            samples=self.window_samples[session],
        )

    def audit(self) -> dict:
        from sglang.srt.session.streaming_session import prefix_fingerprint

        cache = self.memory._streaming_cache()
        slots = getattr(cache, "shadow_slots", {})
        prefixes = getattr(cache, "shadow_prefixes", {})
        return {
            "enabled": self.config.enabled,
            "pending": sorted(self.pending),
            "inflight": dict(self.inflight),
            "last_warm_ms": self.last_warm_ms,
            "warm_ms": dict(self.warm_ms),
            "preempted_warmups": self.preempted,
            "total_warmed_tokens": self.total_warmed_tokens,
            "expired_at_publish": self.expired_at_publish,
            "wasted_gpu_ms": round(self.wasted_gpu_ms, 3),
            "shadow_efficiency": {
                "starts": self.started,
                "restores": self.restores,
                "reused": self.reused_count,
                "full_prefill_avoided": self.reused_count,
                "native_continuation_restores": self.native_continuation_restores,
                "reuse_rate": (
                    self.reused_count / self.started if self.started else 0.0
                ),
                "gpu_spent_ms": round(self.gpu_spent_ms, 3),
                "wasted_gpu_ms": round(self.wasted_gpu_ms, 3),
                # The server observes only the Shadow arm. Real saved latency
                # requires the paired off/always TTFT comparison in the E5 bench.
                "value_saved_ms": None,
                "value_per_gpu_ms": None,
                "value_measurement": "requires_paired_off_always_ttft",
            },
            "calibration": {
                "warm_samples": self.warm_samples,
                "warm_predicted_ms": round(self.warm_predicted_ms, 3),
                "warm_measured_ms": round(self.warm_measured_ms, 3),
                "warm_ratio": round(self._warm_scale(), 3),
                # Saved latency is not observable on the server; the coefficient
                # stays a prior until a client reports a hit's wall time.
                "saved_samples": 0,
            },
            "observed_window_ms": {
                session: round(value, 2)
                for session, value in sorted(self.observed_window_ms.items())
            },
            "observed_window_max_ms": {
                session: round(value, 2)
                for session, value in sorted(self.observed_window_max_ms.items())
            },
            "slot_e_gain": dict(self.slot_gain),
            "displaced": list(self.displaced),
            "promotions": dict(self.promotions),
            "reuses": dict(self.reuses),
            "bootstrap_used": dict(self.bootstrap_used),
            "explore_spent_ms": round(self.explore_spent_ms, 3),
            "ready": {
                session: {
                    "cached_tokens": slot.kv_committed_len,
                    "memory_version": slot.memory_version,
                    **prefix_fingerprint(
                        getattr(slot, "prefix_token_ids", None)
                        or prefixes.get(session)
                    ),
                }
                for session, slot in slots.items()
            },
            "config": {
                "prefix_source": self.config.prefix_source,
                "prefix_tokens": self.config.prefix_tokens,
                "max_inflight": self.config.max_inflight,
                "max_slots": self.config.max_slots,
                "idle_only": self.config.idle_only,
                "min_prefix_tokens": self.config.min_prefix_tokens,
                "max_warm_ms": self.config.max_warm_ms,
                "min_hit_rate": self.config.min_hit_rate,
                "bootstrap_warmups": self.config.bootstrap_warmups,
                "bootstrap_reuse": self.config.bootstrap_reuse,
                "gpu_budget_ms_per_s": self.config.gpu_budget_ms_per_s,
                "dry_run": self.config.dry_run,
                "chunk_tokens": self.config.chunk_tokens,
                "explore_gpu_ms": self.config.explore_gpu_ms,
                "observe_window": self.config.observe_window,
            },
            "decisions": dict(self.decisions),
            "would_admit_but_shadow_disabled": self.would_admit_disabled,
            "last_decision": self.last_decision,
            "reuse": {
                session: dict(stat) for session, stat in sorted(self.reuse.items())
            },
            "history": list(self.history),
        }

    def _decide(self, session: str):
        """Run the pure admission model once per candidate."""
        from sglang.srt.memory.shadow_admission import (
            AdmissionInput,
            decide,
            estimate_costs,
            hard_window_p,
        )

        length = self._prefix_len(session)
        est_warm_raw, saved = estimate_costs(length)
        # Read the coefficient back from what was observed: a session with its
        # own measurement uses it directly, and a cold session inherits the
        # deployment-wide ratio. ``_estimate`` stores the raw prior so scoring
        # measured against predicted never compounds the correction.
        self._estimate[session] = (est_warm_raw, saved)
        est_warm = est_warm_raw * self._warm_scale()
        warm = self.warm_ms.get(session)
        if warm is None:
            warm = est_warm
        # The deadline is the idle span after the last publish: a foreground
        # submit retires the warm-up, so a warm-up longer than the widest span
        # observed can never be read. One span that fits is proof enough, and
        # before two spans exist the inference is not evidence, so the prior
        # (p=1) is kept instead of rejecting everything on one noisy sample.
        window_ms = self.config.sim_window_ms
        if self.config.observe_window and (
            self.window_samples.get(session, 0) >= MIN_WINDOW_SAMPLES
        ):
            window_ms = max(window_ms, self.observed_window_max_ms.get(session, 0.0))
        p = hard_window_p(warm, 0.0, window_ms) if window_ms > 0 else 1.0
        stat = self.reuse.get(session)
        exploring = self._bootstrap_left(session) > 0
        if (
            exploring
            and self.config.explore_gpu_ms > 0
            and self.explore_spent_ms >= self.config.explore_gpu_ms
        ):
            # The global exploration budget is spent; fall back to measured or
            # declared reuse instead of paying for more priors.
            exploring = False
        slot_price = self._slot_price(session)
        expected_reuses = self._expected_reuses(session)
        decision = decide(
            AdmissionInput(
                prefix_tokens=length,
                expected_reuse=self.config.sim_reuse or None,
                # τ_KV: the session's own measured reuse, only trusted after
                # enough resolved warm-ups. A session that never reuses stops
                # receiving shadow slots.
                measured_hit_rate=stat["rate"] if stat is not None else None,
                measured_samples=stat["attempts"] if stat is not None else 0,
                declared_window_ms=window_ms,
                warm_ms=warm,
                saved_ms=saved,
                gpu_remaining_ms=self._gpu_remaining(),
                p_complete=p,
                slot_price_ms=slot_price,
                expected_reuses=expected_reuses,
            ),
            min_prefix_tokens=self.config.min_prefix_tokens,
            max_warm_ms=self.config.max_warm_ms,
            min_hit_rate=self.config.min_hit_rate,
            bootstrap_reuse=self.config.bootstrap_reuse if exploring else None,
        )
        self.last_decision = {
            "session": session,
            "prefix_tokens": length,
            "admit": decision.admit,
            "reason": decision.reason,
            "g_latency_ms": decision.g_latency_ms,
            "g_gpu_ms": decision.g_gpu_ms,
            "exposure_ms": decision.exposure_ms,
            "p_complete": decision.p_complete,
            "e_gain_ms": decision.e_gain_ms,
            "e_waste_ms": decision.e_waste_ms,
            "net_ms": decision.net_ms,
            "slot_price_ms": slot_price,
            "expected_reuses": decision.expected_reuses,
            "reuse": decision.reuse,
            "measured_samples": stat["attempts"] if stat is not None else 0,
        }
        self._record_event(
            "decision",
            session=session,
            prefix_tokens=length,
            admit=decision.admit,
            reason=decision.reason,
            predicted_gain_ms=decision.g_latency_ms,
            net_ms=decision.net_ms,
            p_complete=decision.p_complete,
            slot_price_ms=slot_price,
            expected_reuses=decision.expected_reuses,
            predicted_reuse=decision.reuse,
            measured_samples=stat["attempts"] if stat is not None else 0,
            exploring=exploring,
        )
        return decision

    def _occupied(self) -> set[str]:
        get_cache = getattr(self.memory, "_streaming_cache", None)
        cache = get_cache() if callable(get_cache) else None
        return set(self.inflight) | set(getattr(cache, "shadow_slots", {}))

    def _slot_price(self, session: str) -> float:
        """Opportunity cost of the slot: zero while there is free capacity.

        Only scarcity makes a slot worth something. When every slot is taken the
        best incumbent's expected gain is the price a new candidate must beat;
        otherwise the candidate is not displacing anyone and pays nothing.
        """
        occupied = self._occupied()
        crowded = (
            session not in occupied and len(occupied) >= self.config.max_slots
        )
        if not crowded:
            return 0.0
        return max(
            (gain for other, gain in self.slot_gain.items() if other != session),
            default=0.0,
        )

    def _warm_scale(self) -> float:
        """Deployment-wide warm coefficient read back from measurements.

        Returns 1.0 until a warm-up completes; afterwards the observed ratio
        scales the prior for sessions that have no measurement of their own.
        """
        if self.warm_samples <= 0:
            return 1.0
        from sglang.srt.memory.shadow_admission import calibrate_ratio

        return calibrate_ratio(self.warm_measured_ms, self.warm_predicted_ms)

    def _displacement_victim(self, session: str, decision) -> str | None:
        """The resident slot a winner may take, choosing the least valuable.

        A resident is a settled slot that is not currently warming. Evicting an
        in-flight warm-up would throw away work already on the GPU, so those are
        left alone and the candidate waits instead.
        """
        resident = self._occupied() - set(self.inflight) - {session}
        if not resident:
            return None
        victim = min(resident, key=lambda other: self.slot_gain.get(other, 0.0))
        if decision.net_ms <= self.slot_gain.get(victim, 0.0):
            return None
        return victim

    def _displace(self, victim: str, gainer: str, decision) -> None:
        """Evict a lower-value resident and record what the swap cost."""
        victim_gain = round(self.slot_gain.get(victim, 0.0), 3)
        self.displaced.append(
            {
                "victim": victim,
                "victim_e_gain_ms": victim_gain,
                "gainer": gainer,
                "gainer_net_ms": decision.net_ms,
            }
        )
        if len(self.displaced) > self._max_displaced:
            self.displaced.pop(0)
        self._record_event(
            "displaced",
            victim=victim,
            victim_e_gain_ms=victim_gain,
            gainer=gainer,
            gainer_net_ms=decision.net_ms,
        )
        wasted = self.warm_ms.get(victim)
        if wasted:
            self.wasted_gpu_ms += wasted
        # Displacing settles the victim as a miss: its client's publish will not
        # find the rows, and the reuse estimate must learn that this slot was
        # worth less than the candidate that took it.
        self.invalidate(victim)

    def _count(self, decision, disabled: bool = False) -> None:
        self.decisions[decision.reason] = self.decisions.get(decision.reason, 0) + 1
        if disabled and decision.admit:
            self.would_admit_disabled += 1

    def _begin_reuse(self, session: str) -> None:
        """Open one reuse sample for the warm-up that is about to start."""
        # A still-open sample means the previous warm-up never resolved (its
        # publish never came); it paid GPU time and returned nothing.
        self._resolve_reuse(session, False)
        stat = self.reuse.get(session)
        if stat is None:
            stat = {"attempts": 0, "hits": 0, "rate": 0.0}
            self.reuse[session] = stat
        stat["attempts"] += 1
        self._reuse_open.add(session)

    def _resolve_reuse(self, session: str, hit: bool) -> None:
        """Record whether the open warm-up was reused, once per attempt."""
        if session not in self._reuse_open:
            return
        self._reuse_open.discard(session)
        stat = self.reuse[session]
        if hit:
            stat["hits"] += 1
        observed = 1.0 if hit else 0.0
        stat["rate"] = (
            REUSE_EWMA_ALPHA * observed + (1 - REUSE_EWMA_ALPHA) * stat["rate"]
        )

    def _bootstrap_left(self, session: str) -> int:
        """Exploratory warm-ups a session may still start without samples."""
        if self.config.bootstrap_warmups <= 0:
            return 0
        return max(0, self.config.bootstrap_warmups - self.bootstrap_used.get(session, 0))

    def _gpu_remaining(self) -> float:
        """Warm-up GPU milliseconds still available in the last second."""
        if self.config.gpu_budget_ms_per_s <= 0:
            return float("inf")
        now = time.monotonic()
        self._spent = [entry for entry in self._spent if now - entry[0] < 1.0]
        return max(
            0.0,
            self.config.gpu_budget_ms_per_s - sum(entry[1] for entry in self._spent),
        )

    def _settle_spend(self, rid: str, warm_ms: float) -> None:
        """Charge the budget what the warm-up actually cost.

        The start-time charge is the prediction; leaving it in place overstated
        a preempted attempt by the ratio of predicted to actual warm (3.4x in
        the 8k E5 run), which starved every later candidate with "gpu_budget".
        """
        for entry in self._spent:
            if entry[2] == rid:
                entry[1] = warm_ms
                return

    def _drop_spend(self, rid: str) -> None:
        """Refund a warm-up that never reached the scheduler."""
        self._spent = [entry for entry in self._spent if entry[2] != rid]

    def _prefix_len(self, session: str) -> int:
        """Prefix length without materialising the ids (cheap enough to audit)."""
        length = 0
        if self.config.prefix_source in {"session", "session_or_text"}:
            native = self.scheduler.session_controller.get(session)
            if native is not None and native.req_nodes:
                last = next(iter(native.req_nodes.values())).req
                committed = native.committed_origin_len
                length = committed if committed is not None else len(last.origin_input_ids)
        if not length and self.config.prefix_source in {"text", "session_or_text"}:
            if self._text_prefix is None:
                self._text_prefix = (
                    tuple(self.scheduler.tokenizer.encode(self.config.prefix_text))
                    if self.config.prefix_text
                    else ()
                )
            length = len(self._text_prefix)
        limit = self.config.prefix_tokens
        max_prefill = getattr(self.scheduler, "max_prefill_tokens", None)
        if max_prefill is not None and max_prefill > 0:
            limit = min(limit, max_prefill)
        return min(length, limit)

    def _try_start(self, session: str) -> None:
        if session in self.inflight:
            return
        if session not in self.memory.pending_commit:
            self.pending.discard(session)
            return
        # A publish that has been read by the scheduler (but not yet applied)
        # is intent: the candidate is about to disappear, so warming it would
        # only make the publish wait for rows nobody can use.
        if (
            session in self.memory.publishing
            or session in self.memory.invalidation_pending
        ):
            return
        decision = self._decide(session)
        self._count(decision)
        if not decision.admit:
            self.pending.discard(session)
            return
        transaction = self.memory.runtime.worker_sessions.transactions.get(session)
        if transaction is None:
            self.pending.discard(session)
            return
        if self.config.idle_only and self._foreground_busy():
            return
        if len(self.inflight) >= self.config.max_inflight:
            return
        cache = self.memory._streaming_cache()
        if cache is None or not hasattr(cache, "prepare_shadow_slot"):
            self.pending.discard(session)
            return
        occupied = set(self.inflight) | set(getattr(cache, "shadow_slots", {}))
        if session not in occupied and len(occupied) >= self.config.max_slots:
            victim = self._displacement_victim(session, decision)
            if victim is None:
                # Only in-flight warm-ups hold the slots; their rows are not
                # settled yet, so wait instead of evicting work already paid for
                # on the GPU.
                return
            self._displace(victim, session, decision)
        prefix = self._prefix_ids(session)
        if not prefix:
            self.pending.discard(session)
            return
        self._start(
            session,
            transaction.id,
            len(transaction.receipts),
            prefix,
            decision.g_gpu_ms,
            decision.e_gain_ms,
        )

    def _foreground_busy(self) -> bool:
        scheduler = self.scheduler
        batches = (
            getattr(scheduler, "running_batch", None),
            getattr(scheduler, "last_batch", None),
        )
        requests = list(getattr(scheduler, "waiting_queue", ()))
        for batch in batches:
            requests.extend(getattr(batch, "reqs", ()))
        chunked = getattr(scheduler, "chunked_req", None)
        if chunked is not None:
            requests.append(chunked)
        grammar = getattr(scheduler, "grammar_manager", None)
        requests.extend(getattr(grammar, "grammar_queue", ()))
        return any(
            not is_shadow_rid(req.rid) and not req.finished() for req in requests
        )

    def _prefix_ids(self, session: str) -> tuple[int, ...]:
        ids = ()
        if self.config.prefix_source in {"session", "session_or_text"}:
            native = self.scheduler.session_controller.get(session)
            if native is not None and native.req_nodes:
                last = next(iter(native.req_nodes.values())).req
                committed = native.committed_origin_len
                if committed is None:
                    committed = len(last.origin_input_ids)
                ids = tuple(last.origin_input_ids[:committed])
        if not ids and self.config.prefix_source in {"text", "session_or_text"}:
            if self._text_prefix is None:
                self._text_prefix = (
                    tuple(self.scheduler.tokenizer.encode(self.config.prefix_text))
                    if self.config.prefix_text
                    else ()
                )
            ids = self._text_prefix
        limit = self.config.prefix_tokens
        max_prefill = getattr(self.scheduler, "max_prefill_tokens", None)
        if max_prefill is not None and max_prefill > 0:
            limit = min(limit, max_prefill)
        return ids[:limit]

    def _start(
        self,
        session: str,
        transaction: str,
        attempt: int,
        prefix: tuple[int, ...],
        gpu_ms: float = 0.0,
        e_gain_ms: float = 0.0,
    ) -> None:
        exploring = self._bootstrap_left(session) > 0
        self.bootstrap_used[session] = self.bootstrap_used.get(session, 0) + 1
        self.started += 1
        if exploring:
            self.explore_spent_ms += gpu_ms
        from sglang.srt.managers.io_struct import TokenizedGenerateReqInput
        from sglang.srt.sampling.sampling_params import SamplingParams

        version = self.memory.published.get(session, 0) + 1
        # Every TP rank derives the same RID at the same batch boundary.
        nonce = hashlib.sha256(
            f"{session}\0{transaction}\0{version}\0{attempt}".encode()
        ).hexdigest()[:32]
        request = MemoryRequest(session, "shadow", nonce)
        cache = self.memory._streaming_cache()
        cache.prepare_shadow_slot(session, version, prefix)
        self.inflight[session] = request.rid
        self.slot_gain[session] = e_gain_ms
        # The rows this warm-up builds are a valid prefix for every later request
        # that starts with them, so the lineage is keyed by their length.
        self._lineage_tokens[session] = len(prefix)
        self._started[session] = time.monotonic()
        self._spent.append([time.monotonic(), gpu_ms, request.rid])
        self._record_event(
            "start",
            session=session,
            rid=request.rid,
            transaction=transaction,
            version=version,
            tokens=len(prefix),
        )
        prepared = False
        try:
            self.memory._control(
                {
                    "action": "prepare",
                    "session": session,
                    "request_id": request.rid,
                    "transaction": transaction,
                }
            )
            prepared = True
            sampling = SamplingParams(max_new_tokens=0, n=1, ignore_eos=False)
            sampling.normalize(getattr(self.scheduler, "tokenizer", None))
            native = TokenizedGenerateReqInput(
                rid=request.rid,
                input_text=None,
                input_ids=array("q", prefix),
                input_embeds=None,
                mm_inputs=None,
                token_type_ids=None,
                sampling_params=sampling,
                return_logprob=False,
                logprob_start_len=-1,
                top_logprobs_num=0,
                token_ids_logprob=None,
                stream=False,
                session_params=None,
                # None receives the native scheduler's lowest default priority.
                priority=None,
                # Preemptible: the warm-up stops at this chunk boundary, so a
                # foreground submit never waits behind a whole long prefix.
                chunk_tokens=self.config.chunk_tokens,
            )
            self._begin_reuse(session)
            rejection = self.scheduler.handle_generate_request(native)
            if rejection is not None:
                raise RuntimeError(rejection.abort_message)
            logger.info(
                "Shadow KV scheduled: %s version=%d tokens=%d",
                session,
                version,
                len(prefix),
            )
        except Exception as error:
            self.inflight.pop(session, None)
            self.slot_gain.pop(session, None)
            self._drop_spend(request.rid)
            self.pending.discard(session)
            cache.discard_shadow_slot(session)
            # The attempt never reached a chunk boundary, so nothing was learned
            # about reuse; close the sample instead of leaving it open.
            self._resolve_reuse(session, False)
            if prepared:
                try:
                    self.memory.retire(request.rid)
                except Exception:
                    logger.warning(
                        "Shadow KV cleanup failed for %s", session, exc_info=True
                    )
            logger.info("Shadow KV skipped for %s: %s", session, error)
