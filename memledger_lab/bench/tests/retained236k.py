"""CPU-only incremental-state experiment. Keep logical n for SLO and forecasts."""
from closed230 import Closed230
Closed = Closed230.Closed
CONFIG = Closed230.CONFIG
Trace = Closed230.Trace
replay = Closed230.replay
size = Closed230.size
pages = Closed230.pages
from collections import Counter
import csv,json,os,sys
from pathlib import Path

class Retained236k:
    Closed230 = Closed230
    CONFIG = CONFIG
    Closed = Closed
    Counter = Counter
    Path = Path
    Trace = Trace
    csv = csv
    json = json
    os = os
    pages = pages
    replay = replay
    size = size
    sys = sys

    class Retained(Closed):
        def __init__(self,mode,log):
            super().__init__(Retained236k.CONFIG['mamba'][0])
            self.mode=mode
            self.idle_state={}
            self.logical={}
            self.victims={}
            self.log=log
            self.stamp=0
            self.dropped=set()
            self.used=Retained236k.Counter()

        def check(self):
            a=len(self.held)+len(self.idle_state)
            k=sum(self.held.values())+sum(Retained236k.pages(x[1]) for x in self.idle_state.values())
            assert a<=self.limits.mamba and k<=self.limits.kv
            self.peaks['total_slots']=max(a,self.peaks['total_slots'])
            self.peaks['total_tokens']=max(k,self.peaks['total_tokens'])
            return a,k

        def quote(self,p,now,queue,live,gpu,host,replica,freq,last):
            super().quote(p,now,queue,live,gpu,host,replica,freq,last)
            assert not set(self.idle_state).intersection(x.sid for x in live)
            a,k=self.check()
            self.victims={}
            self.waiting={r.sid for r in queue}
            # Only known requests: pending publication consumes no old query prefix.
            rank={x.sid:(0 if x.commit else 2) for x in queue} if self.mode=='prefer' else {}
            for r in queue:
                if r.rid in self.reasons:continue
                own=self.idle_state.get(r.sid) if not r.commit else None
                slots=a+int(own is None)
                tokens=k+Retained236k.size(r)-(Retained236k.pages(own[1]) if own else 0)
                chosen=[]
                if slots>self.limits.mamba or tokens>self.limits.kv:
                    for sid,(v,n,t) in sorted(self.idle_state.items(),key=lambda z:(rank.get(z[0],1),z[1][2])):
                        if sid==r.sid:continue
                        chosen.append(sid)
                        slots-=1;tokens-=Retained236k.pages(n)
                        if slots<=self.limits.mamba and tokens<=self.limits.kv:break
                if slots>self.limits.mamba or tokens>self.limits.kv or (chosen and live and self.mode=='wait'):
                    self.reasons[r.rid]='retained'
                    p.quotes[r.rid]=dict(p.quotes.get(r.rid,{}),blocked=True)
                else:self.victims[r.rid]=chosen

        def reserve(self,r,q,gpu,host,replica):
            victims=self.victims[r.rid]
            for s in victims:
                v,n,t=self.idle_state.pop(s)
                assert self.logical[s]==(v,n) and s not in self.dropped
                self.dropped.add(s)
                self.used['reclaim']+=1
                self.used['queued_victim']+=int(s in self.waiting)
                self.used['freed_tokens']+=Retained236k.pages(n)
                self.log.writerow([r.rid,'reclaim',s,v,n,Retained236k.pages(n),1])
            if not r.commit:
                v,n=self.logical.get(r.sid,(r.version,0))
                assert v==r.version and 0<=n<r.n
                state=self.idle_state.pop(r.sid,None)
                if state:
                    assert state[:2]==(v,n) and r.sid not in self.dropped
                    self.used['hit']+=1;self.used['saved_tokens']+=n
                    r.replay_extend_tokens=r.n-n
                    self.log.writerow([r.rid,'reuse',r.sid,v,n,0,0])
                elif n:
                    assert r.sid in self.dropped
                    self.dropped.remove(r.sid)
                    self.used['rebuild']+=1;self.used['rebuilt_tokens']+=n
                    self.log.writerow([r.rid,'rebuild',r.sid,v,n,0,0])
                else:self.used['first']+=1
            super().reserve(r,q,gpu,host,replica)
            self.check()

        def release(self,r):
            super().release(r)
            self.stamp+=1
            if r.commit:
                assert self.logical.pop(r.sid)[0]==r.version
                if r.sid in self.dropped:
                    self.dropped.remove(r.sid);self.used['dropped_before_publish']+=1
                else:
                    assert self.idle_state.pop(r.sid)[0]==r.version
                    self.used['published_free']+=1
            else:
                assert len(r.output_ids)==64 and r.sid not in self.idle_state
                self.logical[r.sid]=(r.version,r.n+64)
                self.idle_state[r.sid]=(r.version,r.n+64,self.stamp)
            self.check()

        def finish(self,now,replica):
            super().finish(now,replica)
            assert not self.idle_state and not self.logical and not self.dropped
            assert self.used['hit']+self.used['rebuild']==2168
            assert self.used['first']==1416
            assert self.used['reclaim']==self.used['rebuild']+self.used['dropped_before_publish']


    @staticmethod
    def run(base,folder,mode):
        path=base/mode/folder.name
        path.parent.mkdir(exist_ok=True)
        total=0
        for line in (folder/'plan.jsonl').read_text().splitlines():
            n=0
            for e in Retained236k.json.loads(line)['events']:
                if e['op']=='commit':n=0;continue
                assert e['prefix_tokens']==n and e['tokens']==n+e['prompt_tokens']
                total+=n;n=e['tokens']+64
            assert not n
        with path.with_suffix('.actions').open('x',newline='') as f:
            log=Retained236k.csv.writer(f);log.writerow('trigger action session version prefix freed_tokens freed_slots'.split())
            b=Retained236k.Retained(mode,log)
            trace=Retained236k.Trace(path)
            stats,m=Retained236k.replay(folder,'slack_fit',10.,profile='length',gap_ms=120.,trace=trace,placement=b)
            trace.save(path,stats,m)
            assert b.used['saved_tokens']+b.used['rebuilt_tokens']==total
            assert b.count['reserved']==b.count['released']==5000
            result=dict(b.used,peak=dict(b.peaks),good=len(stats)-m['observed_bad'],total_prefix=total)
            path.with_suffix('.verified').write_text(Retained236k.json.dumps(result,indent=2))
            print(mode,folder.name,result,flush=True)

if __name__=='__main__':
    for mode in (sys.argv[1:] or ('eager','wait','prefer')):
        for s in ('day','skew','return'):
            Retained236k.run(Path(os.environ['K']),Path(os.environ['PLAN'])/s,mode)
