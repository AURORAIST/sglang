"""CPU shadow selector. Caller owns legality and revalidates before reserve."""
from dataclasses import dataclass
import os
from pathlib import Path
from retained236 import Retained236 as base
from closed230 import Closed230
pages = Closed230.pages


class Selector246:
    Closed230 = Closed230
    Path = Path
    base = base
    dataclass = dataclass
    os = os
    pages = pages

    @dataclass(frozen=True)
    class Option:
        sid: str
        rows: int
        age: int
        flips: int
        extra_us: int



    @staticmethod
    def choose(original, options, deficit):
        # Preserve the exact number of native slots and at least the KV credit.
        # No MEM, host or candidate credit is implied by this action.
        if len(original) != 1:
            return original
        prev = options.get(original[0])
        if prev is None or not prev.flips:
            return original
        safe = [x for x in options.values() if x.rows >= deficit
                and x.flips == 0 and x.extra_us == 0]
        return [min(safe, key=lambda x: x.age).sid] if safe else original



    class Shadow(base.Retained):
        def quote(self,p,now,queue,live,gpu,host,replica,freq,last):
            super().quote(p,now,queue,live,gpu,host,replica,freq,last)
            self.active_sessions = {x.sid for x in live}
            self.visible = {q.sid:q for q in queue}
            self.now, self.policy = now,p

        def reserve(self,r,q,gpu,host,replica):
            original = self.victims[r.rid]
            if len(original) == 1:
                opts = {}
                for sid,(ver,n,stamp) in self.idle_state.items():
                    if sid == r.sid or self.logical.get(sid) != (ver,n) or sid in self.active_sessions:
                        continue
                    w = self.visible.get(sid)
                    if w is None or w.version != ver:
                        continue
                    flip = extra = 0
                    if not w.commit:
                        if not 0 < n < w.n:
                            continue
                        extra = 30000 if w.n-n <= 64 < w.n else 0
                        slack = w.arrival + self.policy.params.first_ms(w)/1000 - self.now
                        # Earliest serial service: current extend then the waiting query.
                        service = .03 if getattr(r,'replay_extend_tokens',r.n)<=64 else .06
                        service += .02 * int(r.commit) + .00002
                        service += sum(self.policy.quotes.get(x.rid,{}).get('seconds',0.)
                                       for x in (r,w))
                        flip = int(extra > 0 and service+.03 <= slack < service+.06)
                    opts[sid] = Selector246.Option(sid,Selector246.pages(n),stamp,flip,extra)
                old = opts.get(original[0])
                self.used['risk'] += int(old is not None and old.flips)
                own = self.idle_state.get(r.sid) if not r.commit else None
                _, used = self.check()
                deficit = max(0, used + Selector246.base.size(r) - (Selector246.pages(own[1]) if own else 0)
                              - self.limits.kv)
                proposed = Selector246.choose(original, opts, deficit)
                if old and old.flips:
                    others = [x for x in opts.values() if x.sid != old.sid]
                    reason = ("only_idle" if len(self.idle_state) == 1 else
                              "no_visible_alternative" if not others else
                              "shortfall" if all(x.rows < deficit for x in others) else
                              "other_cost" if proposed == original else "replace")
                    self.used[reason] += 1
                if proposed != original:
                    self.used['changed'] += 1
                    self.victims[r.rid] = proposed
            super().reserve(r,q,gpu,host,replica)



if __name__ == '__main__':
    root = Path(os.environ['V'])
    for arm, model in [('deficit',Selector246.Shadow)]:
        base.Retained = model
        for sc in ('day','skew','return'):
            base.run(root,Path(os.environ['PLAN'])/sc,arm)

