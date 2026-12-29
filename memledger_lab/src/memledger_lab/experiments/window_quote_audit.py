"""Opt-in, worker-local observation of the two shape keys. No scheduling writes."""
from pathlib import Path
import json
import time


class WindowQuoteAudit:
    """Capture the actual choice and its paired shadow quote before native add."""

    def __init__(self, planner, root, limit=8192):
        self.planner = planner
        self.output = (Path(root) / "window_quotes.jsonl").open("x", buffering=1)
        self.limit = limit
        self.choose = planner._select
        self.observe = planner.observe_extend

    def _write(self, record):
        if self.limit < 0:
            return
        if not self.limit:
            record = {"error": "capture_limit"}
        self.limit -= 1
        self.output.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")

    def _capture(self, f, *args):
        try:
            self._write(f(*args))
        except Exception as exc:
            try:
                self._write({"error": type(exc).__name__, "detail": str(exc)[:160]})
            except Exception:
                self.limit = -1

    def _quote(self, heads, live, selected, now, allow_decode):
        from sglang.srt.memory.scheduler.execution_window import tail_window

        plan = self.planner
        p = plan.p
        score = plan.last_score
        cand = min(heads, key=lambda h: (h.arrival, h.service, h.charge))
        reqs = [*selected, cand.req]
        lengths = [p.action_tokens(r) for r in selected] + [score["window"]["member_tokens"]]
        raw = plan._shape(reqs)
        exact = plan._shape(reqs, lengths) if None not in lengths else None
        history = [plan.batches.get(k, (0, None)) for k in (raw, exact)]
        setup = compute = 0.
        for req in reqs:
            ext = p.quotes.get(req.rid, {}).get("seconds", 0.)
            if p.is_commit(req):
                ext += p.actions.predict("cp")
            setup += ext
            compute += max(0., p.predict_cost_s(req) - ext)
        quoted = [setup + (fit if n >= 3 else compute) for n, fit in history]
        active = [max(0., now - p.last_token.get(r.rid, p.arrival.get(r.rid, now)))
                  for r in live if not p.is_commit(r)]
        age = max(0., now - cand.arrival)
        decode = score["decode_ms"] / 1000
        def order(cost):
            if selected or not active or not allow_decode:
                return "pack"
            if getattr(plan, "last_forward_was_extend", False):
                return "advance_stream"
            pref, dec = tail_window(age, active, cost, decode, compare=True)
            return "decode_first" if dec[0] < pref[0] else "extend_first"
        return dict(kind="quote", decision=plan.decision_trace.sequence, rid=cand.req.rid,
                    lengths=lengths, raw=raw, preview=exact, history=history,
                    setup=setup, fallback=compute, estimates=quoted,
                    actual_quote=score["extend_ms"]/1000, decode=decode, age=age,
                    active=max(active, default=None), orders=[order(q) for q in quoted],
                    order=score["order"], prefix=len(selected), heads=len(heads),
                    timestamp_ns=time.monotonic_ns())

    def select(self, heads, live, selected, now, allow_decode):
        choice = self.choose(heads, live, selected, now, allow_decode)
        if self.planner.decision_trace is not None:
            self._capture(self._quote, heads, live, selected, now, allow_decode)
        return choice

    def observed(self, batch, seconds):
        result = self.observe(batch, seconds)
        if self.planner.decision_trace is not None:
            self._capture(self._receipt, batch, seconds)
        return result

    def _receipt(self, batch, seconds):
        key = self.planner._shape(batch.reqs, getattr(batch, "extend_lens", None))
        return dict(kind="observed", members=[r.rid for r in batch.reqs],
                    shape=key, duration=seconds, updated=self.planner.batches.get(key),
                    timestamp_ns=time.monotonic_ns())

    @classmethod
    def install(cls, scheduler, root):
        probe = cls(scheduler.vdq.planner, root)
        probe.planner._select = probe.select
        probe.planner.observe_extend = probe.observed
        return probe
