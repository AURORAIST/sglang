"""Offline joint-window experiment. No allocator or planner policy changes."""
import csv, os
from pathlib import Path
from copy import copy
from admission247 import Admission247
Admission = Admission247.Admission
base = Admission247.base
pages = Admission247.pages
size = Admission247.size
from pools229 import Pools229
Bridge = Pools229.Bridge
from sglang.srt.memory.resource.admission import Free, Need
from sglang.srt.memory.ledger.service_path import Service, project

class Joint248:
    Admission247 = Admission247
    Pools229 = Pools229
    Admission = Admission
    Bridge = Bridge
    Free = Free
    Need = Need
    Path = Path
    Service = Service
    base = base
    copy = copy
    csv = csv
    os = os
    pages = pages
    project = project
    size = size

    @staticmethod
    def window(cost, decode, gap, kv_free, kv_need, slots, blocked):
        result = Joint248.project(Joint248.Free(None, slots, kv_free, None, None),
                         Joint248.Need(mamba=True, kv_tokens=kv_need),
                         None if cost is None else Joint248.Service(cost),
                         remaining=gap, following=decode, unavailable=blocked)
        return {"blocked":"capacity", "late":"gap"}.get(result.reason, result.reason)



    class Joint(Admission):
        def __init__(self,mode,log):
            super().__init__('bounded',log)
            self.arm=mode
            self.waiting_moves={}

        def quote(self,p,now,queue,live,gpu,host,replica,freq,last):
            super().quote(p,now,queue,live,gpu,host,replica,freq,last)
            self.state=(queue,host,replica,freq,last)
            for r in queue:
                if r.rid in self.waiting_moves and r.rid in self.victims:
                    self.waiting_moves[r.rid].setdefault('eligible',now)

        def reserve(self,r,q,gpu,host,replica):
            rec=self.waiting_moves.pop(r.rid,None)
            if rec:
                self.receipts.writerow([self.scene,r.rid,round(1000*(rec['eligible']-rec['start']),3),
                    round(1000*(self.now-rec['start']),3),q.get('write',False),q.get('seconds',0.)])
            super().reserve(r,q,gpu,host,replica)

        def select(self,heads,live,selected,now,allow_decode):
            old=set(self.moved)
            choice=super().select(heads,live,selected,now,allow_decode)
            diff=self.moved-old
            if not diff:return choice
            rid,=diff
            original=next(h for h in heads if h.req.rid==rid)
            a,b=original.req,choice.req
            queue,host,replica,freq,last=self.state
            steps=min(64-len(r.output_ids) for r in live)
            running=[r for r in live if 64-len(r.output_ids)>steps]+[b]
            unlocked={r.sid for r in live if 64-len(r.output_ids)==steps}
            locked={r.sid for r in running}
            future=now+.03001+steps*.01201
            # Only reprice the delayed Commit. Keep other visible queue entries
            # for the same victim policy, exclude the serviced query.
            pending=[r for r in queue if r is not b]
            sim=Joint248.copy(self.p)
            sim.quotes={}
            for r in pending:
                if r.sid in self.gpu:continue
                victim=next((s for s in self.gpu if s not in locked),None) if len(self.gpu)==4 else None
                sim.quotes[r.rid]=dict(victim=victim,blocked=len(self.gpu)==4 and victim is None,seconds=0.)
            bridge=Joint248.Bridge(True)
            bridge.previous={k:dict(v) for k,v in self.previous.items()}
            freq=freq.copy();freq[b.sid]+=1
            bridge.quote(sim,future,pending,running,self.gpu,host,replica,freq,dict(last,**{b.sid:now+.00001}))
            q=sim.quotes.get(rid,{})
            assert not q.get('victim') or q['victim'] not in locked
            # The serial replay has a fixed compute table. Quote migration once.
            service=Joint248.Service(.03 if a.n<=64 else .06, publish=.02,
                            transfer=q.get('seconds',0.), decision=.00001)
            cost=service.total
            kv=self.limits.kv-sum(Joint248.size(r) for r in running)
            slots=self.limits.mamba-len(running)
            free=Joint248.Free(4-len(self.gpu),slots,kv,int(not getattr(self,'candidate',None)),
                      self.limits.host-len(host)-len(replica))
            need=Joint248.Need(a.sid not in self.gpu,True,Joint248.size(a),16,True)
            result=Joint248.project(free,need,service,remaining=self.p.params.gap_ms/1000,
                           following=.01201,victim=q.get('victim'),write=q.get('write',False),
                           unavailable=q.get('blocked',False) or
                           (a.sid not in self.gpu and 'seconds' not in q))
            reason={"blocked":"capacity","late":"gap"}.get(result.reason,result.reason)
            accept=self.arm=='observe' or reason=='fit'
            self.detail.writerow([self.scene,rid,b.rid,steps,round(1000*(future-now),3),len(unlocked),
                self.p.quotes.get(rid,{}).get('write',False),q.get('write',False),round(cost*1000,3),
                round(1000*(cost+.01201),3),kv,Joint248.size(a),reason,int(accept)])
            self.used['joint_'+reason]+=1
            if accept:
                self.waiting_moves[rid]={'start':now}
                return choice
            self.moved.remove(rid)
            self.used['changed']-=1
            return original

        def finish(self,now,replica):
            assert not self.waiting_moves
            super().finish(now,replica)


if __name__=='__main__':
    root=Path(os.environ['V'])
    base.Retained=Joint
    for arm in ('observe','joint'):
        with (root/(arm+'.cases')).open('x') as f,(root/(arm+'.csv')).open('x') as g,(root/(arm+'.receipts')).open('x') as h:
            Joint.writer=csv.writer(f)
            Joint.writer.writerow('scene time original protected commit live free head gap local peak due reason proposed slack_ms cost_ms remaining commit_ms window forecast'.split())
            Joint.detail=csv.writer(g)
            Joint.detail.writerow('scene commit query steps earliest_ms released old_write new_write commit_ms combined_ms kv_available kv_need reason accepted'.split())
            Joint.receipts=csv.writer(h)
            Joint.receipts.writerow('scene commit eligible_ms chosen_ms write transfer_s'.split())
            for scene in ('return','day','skew'):
                Joint.scene=scene
                base.run(root,Path(os.environ['PLAN'])/scene,arm)
                if arm=='observe':
                    assert (root/arm/(scene+'.csv')).read_bytes()==(root.parent/'vdq247/bounded'/(scene+'.csv')).read_bytes()

