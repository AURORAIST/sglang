"""Offline case selection over legal heads, using currently observed state only."""
from publish234 import Publish234
Publish = Publish234.Publish
protect = Publish234.protect
base = Publish234.base
Path = Publish234.Path
csv = Publish234.csv
os = Publish234.os
import sys
D=.01201

class Branch235:
    Publish234 = Publish234
    D = D
    Path = Path
    Publish = Publish
    base = base
    csv = csv
    os = os
    protect = protect
    sys = sys

    @staticmethod
    def classify(slack,query,commit,live,why,stable,strict):
        if slack<=0:return 'expired'
        if slack+1e-9<query:return 'unreachable'
        if why!='pass':return why
        if slack+1e-9<query+commit+(Branch235.D if live else 0.):return 'tight'
        if strict and not stable:return 'placement'
        return 'advance'


    @staticmethod
    def alternative(idle,commits,current):
        if current in commits:return current
        return min((s for s in idle if s in commits),key=lambda s:idle[s][2],default=current)


    class Branch(Publish):
        def quote(self,p,now,queue,live,gpu,host,replica,freq,last):
            self.gpu=gpu
            super().quote(p,now,queue,live,gpu,host,replica,freq,last)

        def select(self,heads,live,selected,now,allow_decode):
            h=self.original(heads,live,selected,now,allow_decode)
            if h is None or h.commit or selected or not self.victims[h.req.rid]:return h
            self.used['pressure']+=1
            choices=[x for x in heads if x.commit and x.req.sid in self.idle_state]
            if not choices:return h
            self.used['opportunity']+=1
            def cost(r):
                n=r.n
                if not r.commit and r.sid in self.idle_state:n-=self.idle_state[r.sid][1]
                return .00001+(.03 if n<=64 else .06)+.02*int(r.commit)+self.p.quotes.get(r.rid,{}).get('seconds',0.)
            c=min(choices,key=lambda x:(cost(x.req),x.arrival,x.req.rid))
            r=h.req
            qid=r.rid
            assert r.sid not in self.idle_state
            v=self.victims[qid][0]
            cv=self.victims[c.req.rid][0]
            assert c.req.sid!=cv
            waiting=[(z.arrival+self.p.params.first_ms(z)/1000,cost(z)) for z in self.q if not z.commit]
            due=r.arrival+self.p.params.first_ms(r)/1000.
            dt=cost(c.req)
            why=Branch235.protect(now,dt,live,waiting)
            stable=r.sid in self.gpu and c.req.sid in self.gpu and v==cv
            reason=Branch235.classify(due-now,cost(r),dt,live,why,stable,self.arm=='stable')
            new=v
            if self.arm=='redirect':
                new=Branch235.alternative(self.idle_state,{x.req.sid for x in choices},v)
                self.victims[qid]=[new]
                reason='redirect' if new!=v else 'already'
            elif qid in self.deferred:reason='repeat'
            self.used['case_'+reason]+=1
            self.decisions.writerow([round(now,6),qid,c.req.rid,reason,round((due-now)*1000,4),round(cost(r)*1000,3),round(dt*1000,3),len(live),int(r.sid in self.gpu),int(c.req.sid in self.gpu),v,cv,new])
            if reason!='advance':return h
            self.used['promoted']+=1
            self.deferred.add(qid)
            self.moves[c.req.rid]=(qid,why,dt)
            return c

        def finish(self,now,replica):
            super().finish(now,replica)
            assert self.used['promoted']==self.used['later_no_reclaim']+self.used['later_reclaim']
            assert sum(v for k,v in self.used.items() if k.startswith('case_'))==self.used['opportunity']


if __name__=='__main__':
    base.Retained=Branch
    for arm in sys.argv[1:] or ('stable','window','redirect'):
        for sc in ('day','skew','return'):
            root=Path(os.environ['J'])
            (root/arm).mkdir(exist_ok=True)
            with (root/arm/(sc+'.publish')).open('x',newline='') as f,(root/arm/(sc+'.cases')).open('x',newline='') as g:
                Branch.audit=csv.writer(f)
                Branch.audit.writerow('id deferred check predicted_ms before peak after borrowed own_kv other_kv temp_kv kv_before kv_peak kv_after'.split())
                Branch.decisions=csv.writer(g)
                Branch.decisions.writerow('now query commit reason slack_ms query_ms commit_ms live resident commit_resident query_victim commit_victim actual_query_victim'.split())
                base.run(root,Path(os.environ['PLAN'])/sc,arm)
