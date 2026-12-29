"""Bounded per-worker decision evidence. No callbacks or policy writes."""
from collections import deque
import json
from time import perf_counter_ns


class DecisionTrace:
    def __init__(self, *, run_id, capacity=1024, sink=None):
        if not isinstance(run_id, str) or not run_id or type(capacity) is not int or capacity < 1:
            raise ValueError("expected a run/worker ID and positive event capacity")
        self.run_id = run_id
        self.events = deque(maxlen=capacity)
        self.dropped = self.scan_id = self.sequence = 0
        self.current = None
        self.accepted = {}
        self.resource_source = None
        self._sink = None
        if sink is not None:
            self.attach_sink(sink)

    def attach_sink(self, path):
        """Mirror every emitted row to a line-delimited file for offline replay."""
        if not isinstance(path, str) or not path:
            raise ValueError("expected a non-empty sink path")
        if self._sink is not None:
            raise RuntimeError("decision trace sink already attached")
        self._sink = open(path, "w", encoding="utf8", buffering=1)

    def close(self):
        if self._sink is not None:
            self._sink.close()
            self._sink = None

    def _emit(self, kind, **fields):
        if len(self.events) == self.events.maxlen:
            self.dropped += 1
        row = dict(kind=kind, run_id=self.run_id, scan_id=self.scan_id,
                   timestamp_ns=perf_counter_ns(), **fields)
        self.events.append(row)
        if self._sink is not None:
            self._sink.write(json.dumps(row, default=str) + "\n")

    def begin(self):
        self.finish()
        self.accepted.clear()
        self.scan_id += 1

    def admission(self, **fields):
        """Record the capacity wait a request paid before entering the queue."""
        reserved = {"kind", "run_id", "scan_id", "timestamp_ns"}
        payload = {key: value for key, value in fields.items() if key not in reserved}
        self._emit("admission", **payload)

    def snapshot(self, heads, live, selected, allow_decode, *, adder=None, admission=None):
        self.finish()
        self.sequence += 1
        self.current = (self.sequence, None)
        fields = {}
        if admission:
            fields["admission"] = admission
        if self.resource_source is not None and not selected and len({h.tenant for h in heads}) > 1:
            try:
                from ..resource.admission import competing_snapshot
                fields["pre_match"] = competing_snapshot(self.resource_source, adder, heads)
            except Exception as exc:
                # Telemetry must not change the decision or turn missing data into a fit.
                fields["pre_match_error"] = type(exc).__name__
        self._emit("decision", decision_id=self.sequence, **fields,
                   heads=tuple((h.tenant, h.req.rid, h.arrival, h.commit) for h in heads),
                   active=tuple(r.rid for r in live), prefix=tuple(r.rid for r in selected),
                   allow_decode=allow_decode, counterfactual_feasible=None)

    def proposed(self, choice, elapsed_ns, *, score=None):
        rid = choice.req.rid if choice is not None else None
        fields = {}
        if score is not None:
            work = score.get("window") or {}
            fields["tail"] = dict(order=score["order"], visible=score["choices"],
                priced_heads=score.get("priced_heads", 0), scored_orders=score.get("scored_orders", 0),
                member_tokens=work.get("member_tokens"), proposed_tokens=work.get("proposed_tokens"),
                prefix_tokens=work.get("prefix_preview"), decoding=work.get("decoding"))
        self._emit("proposal", decision_id=self.sequence, rid=rid, decision_ns=elapsed_ns, **fields)
        self.current = (self.sequence, rid) if choice is not None else None

    def finish(self):
        if self.current is not None:
            decision, rid = self.current
            self._emit("not_submitted", decision_id=decision, rid=rid)
            self.current = None

    def before_match(self, req):
        if self.current is not None and self.current[1] == req.rid:
            ids = getattr(req, "origin_input_ids", None)
            self._emit("before_match", decision_id=self.current[0], rid=req.rid,
                       input_tokens=len(ids) if ids is not None else None,
                       chunk_limit=getattr(req, "chunk_tokens_limit", None))

    def capacity(self, req, details, result):
        if self.current is None or self.current[1] != req.rid:
            return
        self._emit("capacity", decision_id=self.current[0], rid=req.rid,
                   phase="after_match_before_add", resources=details,
                   status=result.status if result is not None else "unknown",
                   blocked=result.blocked if result is not None else (),
                   unknown=result.unknown if result is not None else ("snapshot",))

    def submit(self, adder, req, **kwargs):
        if self.current is None or self.current[1] != req.rid:
            return adder.add_one_req(req, **kwargs)
        decision, rid = self.current
        self.current = None
        busy = bool(kwargs.get("has_chunked_req") or getattr(adder, "new_chunked_req", None) is not None)
        self._emit("submitted", decision_id=decision, rid=rid, continuation_busy=busy,
                   matched_remaining=(len(req.full_untruncated_fill_ids) - len(req.prefix_indices)
                                      if getattr(req, "full_untruncated_fill_ids", None) is not None
                                      and getattr(req, "prefix_indices", None) is not None else None),
                   effective_limit=getattr(req, "chunk_tokens_limit", None))
        try:
            result = adder.add_one_req(req, **kwargs)
        except BaseException:
            self._emit("native_error", decision_id=decision, rid=rid, accepted=None)
            raise
        added = any(member is req for member in adder.can_run_list)
        if added:
            self.accepted[rid] = decision
        # SGLang 0.5.16 records the admitted slice as Range(start, end).
        span = getattr(req, "extend_range", None) if added else None
        length = getattr(span, "length", None)
        self._emit("native_result", decision_id=decision, rid=rid, accepted=added,
                   result=getattr(result, "name", None),
                   continuation_conflict=bool(getattr(adder, "memt_continuation_conflict", False)),
                   accepted_extend_tokens=length)
        return result

    def dispatch(self, reqs, batch_id, decode, *, extend_lens=None):
        self.finish()
        lengths = None
        if not decode and isinstance(extend_lens, (list, tuple)) and len(extend_lens)==len(reqs):
            lengths = tuple(v if type(v) is int and v > 0 else None for v in extend_lens)
        self._emit("dispatch", batch_id=batch_id, decode=decode, extend_lens=lengths,
                   members=tuple((r.rid, None if decode else self.accepted.get(r.rid)) for r in reqs))
        self.accepted.clear()

    def drain(self):
        records = list(self.events)
        self.events.clear()
        return records
