"""Pure L3 gate between two L2-authorized actions. No clocks, requests or IPC here."""
from dataclasses import dataclass
from math import isfinite

class StreamWindow252:
    dataclass = dataclass
    isfinite = isfinite

    @dataclass(frozen=True)
    class Stream:
        last_ms: float             # time of actual Query output, not an Extend receipt
        viable: bool               # TTFT met and no gap missed so far


    @dataclass(frozen=True)
    class Offer:
        ready_ms: float            # first ready time of this action, never reset by a veto
        first_due_ms: float | None # None for Commit or non-output work


    @dataclass(frozen=True)
    class Choice:
        decode: bool
        reason: str
        risk_gap: int = 0
        risk_first: int = 0


    @staticmethod
    def choose(now, live, proposals, extend_ms, decode_ms, limit_ms, *,
               gap_ms=55., can_yield=True, spread=True):
        """One shared clock per TP step. No output lengths, later arrivals or future costs.
        Call only with two legal alternatives. A veto runs exactly one Decode.
        Rebuild live/ready on actual receipts. Unknown or mandatory work passes through.
        """
        if not can_yield or not live or not proposals:
            return StreamWindow252.Choice(False,'native')
        if (any(x is None or not StreamWindow252.isfinite(x) or x<=0 for x in (extend_ms,decode_ms,gap_ms))
                or not StreamWindow252.isfinite(now) or not StreamWindow252.isfinite(limit_ms) or limit_ms<0
                or any(not StreamWindow252.isfinite(s.last_ms) or s.last_ms>now for s in live)
                or any(not StreamWindow252.isfinite(o.ready_ms) or o.ready_ms>now or
                       (o.first_due_ms is not None and not StreamWindow252.isfinite(o.first_due_ms))
                       for o in proposals)):
            return StreamWindow252.Choice(False,'unknown')
        d=now+decode_ms
        e=now+extend_ms
        both=e+decode_ms
        loss_d=sum(s.viable and d<=s.last_ms+gap_ms<both for s in live)
        loss_q=sum(o.first_due_ms is not None and e<=o.first_due_ms<both for o in proposals)
        # One step cannot erase a first miss. Protect a viable stream only while
        # waiting has less marginal cost. Break ties in native order.
        if d-min(o.ready_ms for o in proposals)>limit_ms:
            return StreamWindow252.Choice(False,'age',loss_d,loss_q)
        if loss_d>loss_q:
            return StreamWindow252.Choice(True,'protect',loss_d,loss_q)
        if loss_q:
            return StreamWindow252.Choice(False,'first',loss_d,loss_q)
        # Already broken streams still need progress. Interrupt a chain of long
        # Extends with one Decode. A fresh token resets this condition.
        if spread and any(d>s.last_ms+gap_ms for s in live):
            return StreamWindow252.Choice(True,'drain',loss_d,loss_q)
        return StreamWindow252.Choice(False,'fit',loss_d,loss_q)

