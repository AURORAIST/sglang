"""Pure admission model for candidate warm-ups.

Admission weighs an expected value, not a guaranteed hit:

* expected latency gained: ``p * reuse * saved``
* expected GPU time wasted when the warm-up never completes: ``(1 - p) * warm``
* user-visible exposure the client cannot hide: ``warm - overlap - window``

Exposure is what the client cannot hide. A warm-up shorter than the scheduler's
slack never reaches a control point. A longer one is hidden only by the window
the client declares after the commit reply; time spent before that reply is
reported separately as response delay because it delays the reply itself.

Waste is charged in latency-equivalent units (``waste_price``) so it can enter
the same comparison, and the candidate must also beat the slot's opportunity
cost, the best expected gain it would displace. The two native ledgers —
latency and GPU time — are still reported separately.
"""

from __future__ import annotations

from dataclasses import dataclass

# Calibrated on MemT-1.0-Nano, TP=2, 8k prefix (runs/ledger-sleep): 292 ms to
# warm, 196 ms saved on a hit. Short warm-ups hide in scheduling slack; the
# threshold is a measurement, not a token count.
WARM_MS_PER_TOKEN = 0.0356
SAVED_MS_PER_TOKEN = 0.0239
FREE_WARM_MS = 20.0
MIN_SAMPLES_FOR_PREDICTION = 30


@dataclass(frozen=True)
class AdmissionInput:
    prefix_tokens: int
    # Client intent, None when the client said nothing.
    expected_reuse: float | None = None
    # Observed behaviour of the same client/prefix class.
    measured_hit_rate: float | None = None
    measured_samples: int = 0
    # Only the idle window the client can actually offer, after the reply.
    declared_window_ms: float = 0.0
    pre_response_overlap_ms: float = 0.0
    warm_ms: float | None = None
    saved_ms: float | None = None
    gpu_remaining_ms: float = float("inf")
    # P(the warmed rows are actually consumed before the client publishes
    # again, given ``warm_ms`` and the window). A hard window collapses this to
    # ``1{warm <= overlap + window}``; the caller may pass a softer estimate.
    # Default 1 keeps the model's original "a hit is a hit" assumption so the
    # value is opt-in rather than a silent behaviour change.
    p_complete: float = 1.0
    # Latency-equivalent value of the slot this warm-up would occupy: the best
    # expected gain some other candidate could collect instead. Admitting means
    # displacing that incumbent, so the new warm-up must beat it.
    slot_price_ms: float = 0.0
    # Reads one warm-up is expected to serve before the prefix changes. A warm-up
    # is a single write; the rows stay a valid prefix for every later request
    # that shares it, so the gain is amortised over those reads. Default 1 keeps
    # the original "one warm, one hit" accounting for callers that have no
    # evidence about the lineage yet.
    expected_reuses: float = 1.0


@dataclass(frozen=True)
class AdmissionDecision:
    admit: bool
    reason: str
    g_latency_ms: float = 0.0
    g_gpu_ms: float = 0.0
    exposure_ms: float = 0.0
    response_delay_ms: float = 0.0
    reuse: float = 0.0
    p_complete: float = 1.0
    e_gain_ms: float = 0.0
    e_waste_ms: float = 0.0
    net_ms: float = 0.0
    expected_reuses: float = 1.0



class ShadowAdmission:
    @staticmethod
    def estimate_costs(prefix_tokens: int) -> tuple[float, float]:
        """(warm_ms, saved_ms) for a prefix, from the calibrated coefficients."""
        tokens = max(0, int(prefix_tokens))
        return WARM_MS_PER_TOKEN * tokens, SAVED_MS_PER_TOKEN * tokens

    @staticmethod
    def calibrate_ratio(measured_ms: float, predicted_ms: float) -> float:
        """How far the calibrated prior missed, clamped to a usable range.

        The same warm-up measured 423 ms in E5 while the coefficient predicted 292,
        so the prior is read back from what the deployment observed. Clamping keeps
        a few noisy samples from swinging admission across orders of magnitude.
        """
        if predicted_ms <= 0:
            return 1.0
        return min(4.0, max(0.25, measured_ms / predicted_ms))

    @staticmethod
    def hard_window_p(warm_ms: float, overlap_ms: float = 0.0, window_ms: float = 0.0) -> float:
        """P(complete) when the client declares a hard window.

        A warm-up inside the scheduler slack always finishes, so it is certain even
        with no window. Otherwise completion is certain only when the warm-up fits
        in the pre-reply overlap plus the post-reply window; past that the client
        would publish first and the rows are never read.
        """
        if warm_ms <= FREE_WARM_MS:
            return 1.0
        return 1.0 if warm_ms <= max(0.0, overlap_ms) + max(0.0, window_ms) else 0.0

    @staticmethod
    def decide(
        request: AdmissionInput,
        *,
        min_prefix_tokens: int = 256,
        max_warm_ms: float = 0.0,
        min_hit_rate: float = 0.0,
        bootstrap_reuse: float | None = None,
        waste_price: float = 1.0,
    ) -> AdmissionDecision:
        """Decide whether a candidate warm-up may start.

        ``max_warm_ms == 0`` means "only warm-ups that need no declared window";
        a positive value is an additional hard cap. ``bootstrap_reuse`` is the prior
        used while a session has no samples yet; None keeps the strict behaviour.
        ``waste_price`` converts a millisecond of wasted GPU time into latency-
        equivalent value; the two ledgers stay separate but the admission test needs
        one comparable unit.
        """
        if request.prefix_tokens < min_prefix_tokens:
            return AdmissionDecision(False, "prefix_too_short")

        if request.expected_reuse is not None:
            reuse = float(request.expected_reuse)
            source = "hint"
        elif (
            request.measured_hit_rate is not None
            and request.measured_samples >= MIN_SAMPLES_FOR_PREDICTION
        ):
            reuse = float(request.measured_hit_rate)
            source = "measured"
        elif bootstrap_reuse is not None and bootstrap_reuse > 0:
            # No sample can ever appear if every candidate is rejected for lacking
            # one, so a bounded number of warm-ups explores on a prior instead.
            reuse = float(bootstrap_reuse)
            source = "bootstrap"
        else:
            return AdmissionDecision(False, "no_reuse_signal")
        if reuse <= 0:
            return AdmissionDecision(False, f"no_reuse_signal:{source}", reuse=reuse)
        if reuse < min_hit_rate:
            return AdmissionDecision(False, "below_min_hit_rate", reuse=reuse)

        p = min(1.0, max(0.0, float(request.p_complete)))

        warm = request.warm_ms
        saved = request.saved_ms
        if warm is None or saved is None:
            warm, saved = estimate_costs(request.prefix_tokens)

        # A short warm-up never outlives the boundary it was queued on, so it is
        # not charged as exposure. The pre-reply overlap is already charged as
        # delay, so only the remainder can be hidden by the post-reply window;
        # charging the whole warm would bill the same milliseconds twice.
        response_delay = min(warm, max(0.0, request.pre_response_overlap_ms))
        exposure = (
            0.0
            if warm <= FREE_WARM_MS
            else max(0.0, warm - response_delay - request.declared_window_ms)
        )

        # Expected value splits into what a hit is worth, weighted by the chance it
        # actually completes, and the GPU time burned when it does not. The old model
        # priced only the hit and the overrun, which made a warm-up that could never
        # be consumed look profitable. ``expected_reuses`` amortises one warm-up over
        # the reads its rows can still serve.
        reuses = max(1.0, float(request.expected_reuses))
        e_gain = p * reuse * saved * reuses
        e_waste = (1.0 - p) * warm
        # Response delay and post-reply exposure are disjoint parts of the same
        # wall-clock cost; the GPU time wasted on an incomplete attempt is charged
        # in latency-equivalent units so both fit in one admission test.
        net = e_gain - exposure - response_delay - waste_price * e_waste

        decision = AdmissionDecision(
            True,
            "admitted",
            g_latency_ms=round(e_gain - exposure - response_delay, 3),
            g_gpu_ms=round(warm, 3),
            exposure_ms=round(exposure, 3),
            response_delay_ms=round(response_delay, 3),
            reuse=reuse,
            p_complete=p,
            e_gain_ms=round(e_gain, 3),
            e_waste_ms=round(e_waste, 3),
            net_ms=round(net, 3),
            expected_reuses=reuses,
        )

        if p <= 0:
            # No window can hide the warm-up, so a hit is impossible; the only
            # thing this attempt can produce is waste.
            return _reject(decision, "impossible_window")
        if source == "bootstrap" and p < 1.0:
            # Exploration spends GPU on an unsampled prior; it is only justified
            # when completion is certain, otherwise it manufactures the very
            # failures it is supposed to learn from.
            return _reject(decision, "bootstrap_needs_certain_window")
        if net <= 0:
            return _reject(decision, "no_window" if exposure > 0 else "negative_latency")
        if net <= request.slot_price_ms:
            # Admitting means displacing the incumbent, whose own expected gain is
            # the price of the slot. A candidate that does not beat it keeps the
            # slot where it is.
            return _reject(decision, "slot_opportunity_cost")
        if max_warm_ms > 0 and warm > max_warm_ms:
            return _reject(decision, "over_budget")
        if warm > request.gpu_remaining_ms:
            return _reject(decision, "gpu_budget")
        return decision

    @staticmethod
    def _reject(decision: AdmissionDecision, reason: str) -> AdmissionDecision:
        return AdmissionDecision(
            False,
            reason,
            g_latency_ms=decision.g_latency_ms,
            g_gpu_ms=decision.g_gpu_ms,
            exposure_ms=decision.exposure_ms,
            response_delay_ms=decision.response_delay_ms,
            reuse=decision.reuse,
            p_complete=decision.p_complete,
            e_gain_ms=decision.e_gain_ms,
            e_waste_ms=decision.e_waste_ms,
            net_ms=decision.net_ms,
            expected_reuses=decision.expected_reuses,
        )

_reject = ShadowAdmission._reject
calibrate_ratio = ShadowAdmission.calibrate_ratio
decide = ShadowAdmission.decide
estimate_costs = ShadowAdmission.estimate_costs
hard_window_p = ShadowAdmission.hard_window_p









