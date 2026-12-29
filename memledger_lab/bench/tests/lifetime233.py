"""CPU-only one-step test. No future event access or production policy changes."""
from retained232 import Retained232 as base
from pathlib import Path
from collections import Counter
import os,json
class Lifetime233:
    Counter = Counter
    Path = Path
    base = base
    json = json
    os = os

    class Short(base.Retained):
        def __init__(self,mode,log):
            super().__init__('eager',log)
            self.test=mode
            self.once=set()
            self.pending_step=None

        def release(self,r):
            before=self.check()
            super().release(r)
            after=self.check()
            if not r.commit:
                assert before==after
                self.used['finish_to_idle']+=1
            else:
                assert before[0]-after[0] in (1,2)
                self.used['publish_freed_slots']+=before[0]-after[0]

        def quote(self,p,now,queue,live,gpu,host,replica,freq,last):
            super().quote(p,now,queue,live,gpu,host,replica,freq,last)
            self.pending_step=None
            if not any(len(r.output_ids)==63 for r in live):return
            feasible=[r for r in queue if r.rid in self.victims]
            if not feasible or any(not self.victims[r.rid] for r in feasible):return
            self.used['opportunity']+=1
            if any(r.rid in self.once for r in feasible):return
            if self.test=='guard':
                # Protect Commit, and do not spend the last SLO slack of a known query.
                if any(r.commit for r in feasible):return
                for r in feasible:
                    own=(.03 if r.n<=64 else .06)+p.quotes.get(r.rid,{}).get('seconds',0)
                    if now+.01202+own>r.arrival+p.params.first_ms(r)/1000+1e-9:return
            self.pending_step=[r.rid for r in feasible]
            for r in feasible:
                p.quotes[r.rid]=dict(p.quotes.get(r.rid,{}),blocked=True)
                self.reasons[r.rid]='short_hold'

        def account(self,queue,batch,clock):
            super().account(queue,batch,clock)
            if self.pending_step:
                assert not batch
                self.once.update(self.pending_step)
                self.used['forced_steps']+=1
                self.used['held_requests']+=len(self.pending_step)

        def reserve(self,r,q,gpu,host,replica):
            a,k=self.check()
            v=self.victims[r.rid]
            need=int(r.commit or r.sid not in self.idle_state)
            assert len(v)==max(0,a+need-self.limits.mamba)
            super().reserve(r,q,gpu,host,replica)
            assert self.check()[0]==a+need-len(v)
            if r.rid in self.once:
                self.used['after_hold_reclaim' if v else 'after_hold_no_reclaim']+=1

        def finish(self,now,replica):
            super().finish(now,replica)
            assert self.used['finish_to_idle']==3584
            assert self.used['held_requests']==self.used['after_hold_reclaim']+self.used['after_hold_no_reclaim']
            assert self.used['publish_freed_slots']+self.used['reclaim']==5000-self.used['hit']


if __name__=='__main__':
    base.Retained=Lifetime233.Short
    for mode in ('guard','one'):
        for scene in ('day','skew','return'):
            base.run(Path(os.environ['G']),Path(os.environ['PLAN'])/scene,mode)
