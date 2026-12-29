"""Completion-aware alternative, using output cap, never realized EOS."""
from math import isfinite
from dataclasses import dataclass
from stream_window252 import StreamWindow252
Offer = StreamWindow252.Offer
Stream = StreamWindow252.Stream
Choice = StreamWindow252.Choice
choose = StreamWindow252.choose

class Finish252:
    StreamWindow252 = StreamWindow252
    Choice = Choice
    Offer = Offer
    Stream = Stream
    choose = choose
    dataclass = dataclass
    isfinite = isfinite

    @dataclass(frozen=True)
    class Progress(Stream):
        remaining_cap: int  # declared output limit minus observed emitted count


    @staticmethod
    def finish(now,live,proposals,extend_ms,decode_ms,limit_ms,*,gap_ms=55.,
               can_yield=True,spread=True):
        one=Finish252.choose(now,live,proposals,extend_ms,decode_ms,limit_ms,
                   gap_ms=gap_ms,can_yield=can_yield,spread=spread)
        if one.reason in ('unknown','native','age') or one.risk_gap==0:
            return one
        if decode_ms>gap_ms or any(type(s.remaining_cap) is not int or s.remaining_cap<=0 for s in live):
            return Finish252.Choice(False,'uncertain')
        until=min(o.ready_ms for o in proposals)+limit_ms
        viable=sorted(now+s.remaining_cap*decode_ms for s in live if s.viable and
                      now+decode_ms<=s.last_ms+gap_ms<now+extend_ms+decode_ms)
        best=0
        decision=Finish252.Choice(False,'no_finish')
        # For each reachable completion horizon, count each threatened query once.
        # Sorted traversal preserves the shortest horizon in ties.
        for i,end in enumerate(viable,1):
            if end>until:
                break
            loss=sum(o.first_due_ms is not None and
                     now+extend_ms<=o.first_due_ms<end+extend_ms for o in proposals)
            if i-loss>best:
                best=i-loss
                decision=Finish252.Choice(True,'protect',i,loss)
        if not best and one.reason=='drain':
            return one
        return decision

