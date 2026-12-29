"""Worker-side generation and retirement acknowledgement tracking."""
from collections import Counter


class TerminalDelivery:
    """One per non-overlap TP1 worker. Observe acknowledgments, never issue or infer them.

    Completion of generation only removes the stream from Decode. Yield eligibility
    and the lifetime of the worker-side confirmation are independent.
    """
    def __init__(self, *, cap_ms=4):
        if not 0 < cap_ms:
            raise ValueError("invalid terminal confirmation budget")
        self.cap_ns = round(cap_ms * 1_000_000)
        self.enabled = True
        self.inline_retirement = False
        self.previous = {}
        self.pending = {}
        self.counts = Counter()
        self.observer = None

    def forget_session(self, session):
        self.previous.pop(session, None)
        if self.pending.pop(session, None) is not None:
            self.counts["discarded"] += 1

    def cancel(self, rid):
        if not isinstance(rid, str) or "|query|" not in rid:
            return
        for slots in (self.previous, self.pending):
            session = rid.split("|", 2)[1]
            current = slots.get(session)
            if current and current[0] == rid:
                slots.pop(session)
                self.counts["cancelled"] += 1

    def progress(self, session, instance, rid, count, done, entry_ns, end_ns):
        if instance is None or count < 1:
            return
        key = (rid, instance)
        old = self.previous.get(session)
        if old and old[:2] == key and count <= old[2]:
            if done:
                self.previous.pop(session, None)
            return
        if not done:
            self.previous[session] = (rid, instance, count, entry_ns)
            return
        if not old or old[:2] != key:
            return
        self.previous.pop(session, None)
        if old[2] + 1 != count:
            self.counts["noncontiguous"] += 1
            return
        last = old[3]
        expires = end_ns + self.cap_ns
        item = dict(last=last, entry=entry_ns, terminal=end_ns, expires=expires,
                    fence=None, status=None, status_expires=None,
                    opportunity=None, first_yield=None, last_yield=None, yields=0,
                    fence_yields=0, status_yields=0, post_expiry_opportunities=0,
                    active_turns=[], offered_turns=[])
        self.pending[session] = (rid, instance, item)
        self.counts["terminal"] += 1
        if self.observer is not None:
            self.observer(rid, item)

    def batch_done(self, reqs, instances, entry_ns, end_ns):
        from sglang.srt.managers.schedule_batch import FINISH_ABORT
        from sglang.srt.memory.protocol import MemoryRequest

        for req in reqs:
            rid = getattr(req, "rid", None)
            if not isinstance(rid, str) or not rid.startswith("memt|") or "|query|" not in rid:
                continue
            try:
                request = MemoryRequest.from_rid(rid)
            except ValueError:
                continue
            if request.operation != "query":
                continue
            if isinstance(req.finished_reason or req.to_finish, FINISH_ABORT):
                self.cancel(rid)
                continue
            self.progress(request.session, instances.get(request.session), rid,
                          len(req.output_ids), req.finished(), entry_ns, end_ns)

    def control_done(self, envelope, result, now_ns):
        session = envelope.get("session")
        current = self.pending.get(session)
        if not current:
            return
        rid, instance, item = current
        if envelope.get("instance") != instance:
            return
        action = envelope.get("action")
        if action == "fence" and envelope.get("request_id") == rid:
            # The local retirement fence has no completed outcome. Wait for the
            # correlated external control, even if the internal record is gone.
            if envelope.get("outcome") == "aborted":
                self.cancel(rid)
            elif envelope.get("outcome") == "completed" and item["fence"] is None:
                item["fence"] = now_ns
                # A late first acknowledgment is progress, not a completed status.
                # Only that event may open one further bounded window.
                item["status_expires"] = now_ns + self.cap_ns
                self.counts["fenced"] += 1
                proof = result.get("native_retirement") if isinstance(result, dict) else None
                if (self.inline_retirement and isinstance(proof, dict)
                        and proof.get("instance") == instance and proof.get("request_id") == rid
                        and proof.get("session") == session and isinstance(proof.get("kv"), dict)
                        and proof["kv"].get("inflight") is False):
                    item["status"] = now_ns
                    item["compound"] = True
                    self.pending.pop(session)
                    self.counts["confirmed"] += 1
                    self.counts["inline_retirement"] += 1
        elif action == "status" and item["fence"] is not None:
            kv = result.get("kv") if isinstance(result, dict) else None
            if isinstance(kv, dict) and kv.get("inflight") is False:
                item["status"] = now_ns
                self.pending.pop(session)
                self.counts["confirmed"] += 1

    def defer_prefill(self, now_ns, *, queued, has_continuation, has_decode):
        # An active Decode may run once per actual confirmation stage. The
        # native continuation stays in its slot, including across this turn.
        if not (queued or has_continuation) or (has_continuation and not has_decode):
            return False
        defer = False
        for _, _, item in self.pending.values():
            fenced = item["fence"] is not None
            limit = item["status_expires"] if fenced else item["expires"]
            if now_ns >= limit:
                # Keep the obligation. Never block progress just because status
                # is late, and never manufacture a completion or capacity credit.
                item["post_expiry_opportunities"] += 1
                continue
            if has_decode:
                if any(turn[2] == fenced for turn in item["offered_turns"]):
                    continue
                turn = (now_ns, has_continuation, fenced)
                item["offered_turns"].append(turn)
                if self.enabled:
                    item["active_turns"].append(turn)
            if item["opportunity"] is None:
                item["opportunity"] = now_ns
            if self.enabled:
                if item["first_yield"] is None:
                    item["first_yield"] = now_ns
                item["last_yield"] = now_ns
                item["yields"] += 1
                item["status_yields" if fenced else "fence_yields"] += 1
                defer = True
        if defer:
            self.counts["yield_turns"] += 1
        return defer
