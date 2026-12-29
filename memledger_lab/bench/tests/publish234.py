"""CPU only. Compare a legal, state-retiring commit to a chosen cold query."""
from retained232 import Retained232 as base
from pathlib import Path
import csv,os
from closed230 import Closed230
size = Closed230.size
pages = Closed230.pages

class Publish234:
    Closed230 = Closed230
    Path = Path
    base = base
    csv = csv
    os = os
    pages = pages
    size = size

    @staticmethod
    def protect(now,duration,live,waiting):
        boundary=now+duration
        if any(boundary+.01201>r.last+.120+1e-9 for r in live):
            return 'gap'
        for due,cost in waiting:
            if now+cost<=due+1e-9 and boundary+cost>due+1e-9:
                return 'first'
        return 'pass'


    class Publish(base.Retained):
        def __init__(self,mode,log):
            super().__init__('eager',log)
            self.arm=mode
            self.moves={}
            self.deferred=set()

        def quote(self,p,now,queue,live,gpu,host,replica,freq,last):
            super().quote(p,now,queue,live,gpu,host,replica,freq,last)
            self.q=queue
            self.p=p
            if not hasattr(self,'original'):
                self.original=p.planner._select
                p.planner._select=self.select

        def select(self,heads,live,selected,now,allow_decode):
            h=self.original(heads,live,selected,now,allow_decode)
            if h is None or h.commit or selected or not self.victims[h.req.rid]:return h
            self.used['query_pressure']+=1
            # Only legal heads. Commit requires its own scratch slot before retirement.
            choices=[x for x in heads if x.commit and x.req.sid in self.idle_state]
            if not choices:return h
            self.used['opportunity']+=1
            def seconds(x):
                return .00001+(.03 if x.req.n<=64 else .06)+.02+self.p.quotes.get(x.req.rid,{}).get('seconds',0.)
            c=min(choices,key=lambda x:(seconds(x),x.arrival,x.req.rid))
            assert len(self.victims[c.req.rid])==1
            assert c.req.sid not in self.victims[c.req.rid]
            # Full logical prefill plus current transfer quote, no future arrivals.
            waiting=[(r.arrival+self.p.params.first_ms(r)/1000,
                .00001+(.03 if r.n<=64 else .06)+self.p.quotes.get(r.rid,{}).get('seconds',0.))
                for r in self.q if not r.commit]
            why=Publish234.protect(now,seconds(c),live,waiting)
            self.used['check_'+why]+=1
            if self.arm=='guard' and (why!='pass' or h.req.rid in self.deferred):
                return h
            self.used['promoted']+=1
            self.deferred.add(h.req.rid)
            self.moves[c.req.rid]=(h.req.rid,why,seconds(c))
            return c

        def reserve(self,r,q,gpu,host,replica):
            if r.rid in self.deferred:
                self.used['later_reclaim' if self.victims[r.rid] else 'later_no_reclaim']+=1
                self.deferred.remove(r.rid)
            if r.commit:
                a,k=self.check()
                vs=self.victims[r.rid]
                old=self.idle_state.get(r.sid)
                own=Publish234.pages(old[1]) if old else 0
                other=sum(Publish234.pages(self.idle_state[s][1]) for s in vs)
                self.start=(a,k,len(vs),own,other)
            super().reserve(r,q,gpu,host,replica)
            if r.commit:
                assert self.check()==(a+1-len(vs),k+Publish234.size(r)-other)
                self.peak=self.check()

        def release(self,r):
            super().release(r)
            if not r.commit:return
            a,k,n,own,other=self.start
            b,z=self.check()
            assert (a-b,k-z)==(n+int(bool(own)),other+own)
            assert self.peak[0]-b==1+int(bool(own))
            assert self.peak[1]-z==Publish234.size(r)+own
            self.used['own_retired']+=int(bool(own))
            self.used['borrowed']+=n
            self.used['no_net']+=int(a==b)
            target,why,dt=self.moves.pop(r.rid,('', '',0))
            if target:assert n==1 and own>0 and a-b==2
            self.audit.writerow([r.rid,target,why,round(dt*1000,3),a,self.peak[0],b,n,own,other,Publish234.size(r),k,self.peak[1],z])

        def finish(self,now,replica):
            super().finish(now,replica)
            assert not self.moves and not self.deferred
            assert self.used['own_retired']==self.used['published_free']
            if self.arm=='guard':
                assert self.used['promoted']==self.used['later_no_reclaim']+self.used['later_reclaim']


if __name__=='__main__':
    base.Retained=Publish
    for arm in ('guard','first'):
        for sc in ('day','skew','return'):
            root=Path(os.environ['H'])
            (root/arm).mkdir(exist_ok=True)
            with (root/arm/(sc+'.publish')).open('x',newline='') as f:
                Publish.audit=csv.writer(f)
                Publish.audit.writerow('id deferred check predicted_ms before peak after borrowed own_kv other_kv temp_kv kv_before kv_peak kv_after'.split())
                base.run(root,Path(os.environ['PLAN'])/sc,arm)
