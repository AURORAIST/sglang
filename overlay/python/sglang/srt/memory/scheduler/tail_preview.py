"""One disposable tail comparison. Never updates the native planner ledger."""
from collections import Counter
from math import isfinite

from .execution_window import WindowCostError, tail_window, window_cost


class TailScoring:
    """Common scoring for the live tail objective and disposable previews."""
    def _preview_write(self, req):
        # The normal per-segment path can inherit a commit prefix. Only a
        # merged, first admission owns its complete new payload here.
        if (self.execution_window is None or req.rid not in self._merged_writes
                or getattr(req, "session", None) is not None
                or getattr(req, "to_finish", None) is not None
                or getattr(req, "output_ids", None) or getattr(req, "host_hit_length", 0)
                or getattr(req, "is_retracted", False)):
            return None
        prefix = getattr(req, "prefix_indices", None)
        if prefix is not None and len(prefix):
            return None
        return self.execution_window.first_merged_span(
            remaining=len(getattr(req, "origin_input_ids", ()) or ()),
            existing=getattr(req, "chunk_tokens_limit", None),
            page=self._window_page, step_capacity=self._window_capacity)

    def proposed_work(self, head, batch):
        """Account only the additional work of the proposed member, once, before scoring."""
        req = head.req
        token_fn = getattr(self.p, "action_tokens", None)
        roles = "".join("C" if self.p.is_commit(r) else "Q" for r in batch)
        raw = tuple(token_fn(r) for r in batch) if token_fn is not None else ()
        prefix = write = member = None
        if raw and self.p.is_commit(req):
            member = write = self._preview_write(req)
        elif raw and self.preview_prefix is not None:
            prefix = self.preview_prefix(req)
            if prefix is not None:
                remaining = max(1, len(req.origin_input_ids) - prefix)
                cap = getattr(req, "chunk_tokens_limit", None)
                if self.execution_window is not None:
                    cap = self.execution_window.request_limit(
                        req, write=False, merged=False, remaining=remaining,
                        page=self._window_page, step_capacity=self._window_capacity,
                        decoding=getattr(head, "decoding", False))
                member = min(remaining, cap) if type(cap) is int and cap > 0 else remaining
        lengths = raw[:-1] + (member,) if member is not None else raw
        return dict(roles=roles, before_preview_tokens=sum(raw) if raw else None,
                    prefix_preview=prefix, first_commit_tokens=write,
                    proposed_tokens=sum(lengths) if lengths else None,
                    member_tokens=member, decoding=getattr(head, "decoding", False))

    def execution_window_quote(self, head, batch, now, extend, decode, *, decode_first, work=None):
        """Keep work, quoted time and confirmed execution distinct."""
        sent, prepare, native = self.window_times.get(head.req.rid, (None, None, None))
        order_delay = decode if decode_first else 0.
        if work is None:
            work = self.proposed_work(head, batch)
        q = dict(work, extend_s=extend, before_extend_s=order_delay,
                 action_finish_s=order_delay + extend)
        if native is not None and native <= now:
            q.update(prepare_to_native_s=native-prepare, native_to_choice_s=now-native)
            if sent is not None:
                q.update(rpc_to_prepare_s=prepare-sent,
                         rpc_to_action_s=now-sent+order_delay+extend)
        return q

    def _tail(self, heads, live, selected, now, allow_decode):
        """Compare both orders of the same native forward and Decode step.

        Both orders price the exact same set of operations, including the work
        still queued after them. No deadline, synthetic completion or assumed
        batching discount enters this comparison. The native adder may reject
        any individual suggestion, in which case the queue is re-evaluated.
        """
        p = self.p
        # The oldest eligible session is served first. The ledger only resolves
        # identical arrival times. Native admission enforces widths and leases.
        first = min(heads, key=lambda h: (h.arrival, h.service, h.charge))
        waiting_age = now - first.arrival
        active = [now - p.last_token.get(r.rid, p.arrival.get(r.rid, now))
                  for r in live if not p.is_commit(r)]
        batch = [*selected, first.req]
        work = self.proposed_work(first, batch)
        # A token preview is not a calibrated time model. Preserve the verified
        # time path until a held-out ordering comparison supports a replacement.
        extend = self.packed(batch)
        decode = self.decode(len(live))
        order = "pack"
        winner = first
        # Only compare orders at an empty native adder. Once Extend has won,
        # fill that same launch subject to the real adder and resource limits.
        compare = not selected and bool(active) and allow_decode
        try:
            if not isfinite(waiting_age) or not all(map(isfinite, active)):
                raise WindowCostError("invalid scheduler clock")
            waiting_age = max(0., waiting_age)
            active = [max(0., age) for age in active]
            pref, dec = tail_window(waiting_age, active, extend, decode, compare=compare)
            # Never publish a non-finite telemetry score after unit conversion.
            for loss, _ in ((pref, dec) if compare else (pref,)):
                window_cost(loss[1] * 1e6)
        except WindowCostError:
            # Leave the native batch and any runnable Decode untouched. Never
            # label an unpriced suggestion as an accepted or completed action.
            self.counters["invalid_window_cost"] += 1
            self.last_score = dict(choices=len(heads), order="invalid_cost", selected="wait")
            return None
        if compare:
            # A running stream must make actual progress between two
            # discretionary prefills. Native continuation is never preempted.
            # Under the max-wait objective both orders share the same E/D work,
            # so peak comparison reduces to the ages: h < max(active) -> decode
            # first. Execution-time prediction belongs to the physical window /
            # continuation decision, not to this tail-guard arbitration.
            if getattr(self, "last_forward_was_extend", False):
                order = "advance_stream"
                winner = None
            elif waiting_age < max(active):
                order = "decode_first"
                winner = None
            else:
                order = "extend_first"
        self.counters["tail_comparisons"] += 1
        self.counters[order] += 1
        self.counters["visible_heads"] += len(heads)
        self.counters["heads_priced_for_order"] += 1
        self.counters["actions_evaluated"] += 1 + int(compare)
        (peak, squared), _ = dec if winner is None else pref
        self.last_score = dict(choices=len(heads), priced_heads=1,
                               scored_orders=1 + int(compare), peak_ms=1000*peak,
                               squared_ms2=1e6*squared, order=order,
                               extend_ms=1000*extend, decode_ms=1000*decode,
                               head_wait_ms=1000*waiting_age,
                               window=self.execution_window_quote(
                                   first, batch, now, extend, decode, decode_first=winner is None, work=work),
                               selected="decode" if winner is None else
                                        "commit" if winner.commit else "prefill")
        return winner


class TailPreview(TailScoring):
    def __init__(self, planner, *, last_forward_was_extend, execution_window=None,
                 preview_prefix=None, merged_writes=(), page=None, capacity=None,
                 window_times=None):
        self.p = planner.p
        self.packed = planner.packed
        self.decode = planner.decode
        self.counters = Counter()
        self.last_score = {}
        self.last_forward_was_extend = last_forward_was_extend
        self.execution_window = execution_window
        self.preview_prefix = preview_prefix
        self._merged_writes = merged_writes
        self._window_page = page
        self._window_capacity = capacity
        self.window_times = {} if window_times is None else window_times

    def compare(self, heads, live, selected, now, *, allow_decode):
        if not heads:
            return None, {"order": "no_candidate", "choices": 0}
        winner = self._tail(heads, live, selected, now, allow_decode)
        return winner, self.last_score
