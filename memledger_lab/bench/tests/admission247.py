"""Offline only: compare admission before native eviction. No future arrivals."""
import csv, os, sys
from pathlib import Path
from retained236 import Retained236 as base
from closed230 import Closed230
pages = Closed230.pages
size = Closed230.size

class Admission247:
    Closed230 = Closed230
    Path = Path
    base = base
    csv = csv
    os = os
    pages = pages
    size = size
    sys = sys

    @staticmethod
    def gate(legal, collateral, gap, local, peak, due):
        if not legal: return 'not_head'
        if collateral: return 'other_reclaim'
        if not gap: return 'decode'
        if not peak: return 'peak'
        if not local: return 'placement'
        if not due: return 'deadline'
        return 'ready'


    @staticmethod
    def release_window(remaining, read, commit):
        # Frozen executor generates 64 tokens/query. Decode steps are shared.
        # This is an optimistic time to an idle slot, never actual free credit.
        if not remaining or min(remaining) <= 0:
            return False
        return read + min(remaining)*.01201 <= commit + 1e-9


    class Admission(base.Retained):
        def quote(self,p,now,queue,live,gpu,host,replica,freq,last):
            super().quote(p,now,queue,live,gpu,host,replica,freq,last)
            self.p,self.gpu,self.queue=p,gpu,{r.sid:r for r in queue}
            if not hasattr(self,'original'):
                self.original=p.planner._select
                p.planner._select=self.select
                self.moved=set()

        def select(self,heads,live,selected,now,allow_decode):
            h=self.original(heads,live,selected,now,allow_decode)
            if h is None or selected: return h
            a=h.req
            vs=self.victims[a.rid]
            if len(vs)!=1: return h
            sid=vs[0]
            b=self.queue.get(sid)
            ver,n,_=self.idle_state[sid]
            if not b or b.commit or b.version!=ver or not 0<n<b.n or not b.n-n<=64<b.n:
                return h
            def move(r): return self.p.quotes.get(r.rid,{}).get('seconds',0.)
            def slack(r): return r.arrival+self.p.params.first_ms(r)/1000-now
            ta=.00001+(.03 if a.n<=64 else .06)+.02*int(a.commit)+move(a)
            tb=.03001+move(b)
            if not ta+tb<=slack(b)<ta+tb+.03: return h
            choice=next((x for x in heads if x.req is b),None)
            gap=all(now+tb+.01201<=x.last+.120+1e-9 for x in live)
            slots,kv=self.check()
            free=self.limits.mamba-slots
            need=max(0,Admission247.size(b)-Admission247.pages(n))+Admission247.size(a)
            peak=free>=1 and self.limits.kv-kv>=need
            local=a.sid in self.gpu and sid in self.gpu
            due=not a.commit and slack(a)>=ta+tb+.01201
            why=Admission247.gate(choice is not None,bool(self.victims.get(b.rid)),gap,local,peak,due)
            safe=why=='ready'
            probe=choice is not None and gap and not self.victims.get(b.rid)
            remaining=[64-len(x.output_ids) for x in live]
            window=Admission247.release_window(remaining,tb,ta)
            bounded=(probe and a.commit and window and sid in self.gpu
                     and a.sid not in self.p.forecasts)
            change=(self.mode=='bounded' and bounded or self.mode=='probe' and probe or self.mode=='strict' and safe) and a.rid not in self.moved
            self.used['risk']+=1
            self.used['gate_'+why]+=1
            self.writer.writerow([self.scene,round(now,6),a.rid,b.rid,int(a.commit),len(live),free,int(choice is not None),int(gap),int(local),int(peak),int(due),why,int(change),round(slack(b)*1000,3),round(tb*1000,3),min(remaining,default=-1),round(ta*1000,3),int(window),int(a.sid in self.p.forecasts)])
            if change:
                self.moved.add(a.rid)
                self.used['changed']+=1
                return choice
            return h


if __name__=='__main__':
    root=Path(os.environ['V'])
    base.Retained=Admission
    for arm in sys.argv[1:]:
        with (root/(arm+'.cases')).open('x',newline='') as f:
            Admission.writer=csv.writer(f)
            Admission.writer.writerow('scene time original protected commit live free head gap local peak due reason change slack_ms cost_ms remaining commit_ms window forecast'.split())
            for sc in ('day','skew','return'):
                Admission.scene=sc
                base.run(root,Path(os.environ['PLAN'])/sc,arm)

