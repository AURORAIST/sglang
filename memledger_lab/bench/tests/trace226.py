"""Optional CPU observer. Durations in seconds, final query metrics in ms."""
import csv,gzip,json,sys
from pathlib import Path
from replay_service223 import ReplayService223
replay = ReplayService223.replay

class Trace226:
    ReplayService223 = ReplayService223
    Path = Path
    csv = csv
    gzip = gzip
    json = json
    replay = replay
    sys = sys

    class Trace:
        def __init__(self,path):
            self.rows={}
            self.file=Trace226.gzip.open(str(path)+'.steps.gz','wt',compresslevel=1)
            self.log=Trace226.csv.writer(self.file)
            self.log.writerow('time action batch live resident blocked eligible cpu_ns'.split())
        def arrive(self,r,e,t,pub,hit):
            self.rows[r.rid]=dict(id=r.rid,n=r.n,commit=int(r.commit),version=r.version,
                plan=e['at_ms']/1000,publish=pub,release=r.arrival,seen=t,hit=int(hit),
                legal=None,resident=None,capacity=0.,ready=0.,placement=0.,bypass=0,
                decode_wait=0.,commit_wait=0.,prefill_wait=0.,victim='',admit=None,start=None,first=None,end=None)
        def step(self,t,q,live,batch,quotes,gpu,cpu):
            self.t=t
            blocked=[];eligible=[]
            action=('commit' if batch[0].commit else 'prefill') if batch else 'decode'
            for r in q:
                x=self.rows[r.rid]
                self.settle(x,t)
                price=quotes.get(r.rid,{})
                if price.get('blocked'):
                    blocked.append(r.rid)
                    state='capacity'
                else:
                    eligible.append(r.rid)
                    if x['legal'] is None:x['legal']=t
                    state='ready' if r.sid in gpu else 'placement'
                    if state=='ready' and x['resident'] is None:x['resident']=t
                if batch and r is batch[0]:
                    x['victim']=price.get('victim','')
                    continue
                # Accumulate actual elapsed time at the next decision.
                x['_pending']=(state,action,t)
                if state!='capacity':x['bypass']+=1
            ids=lambda a:' '.join(r.rid for r in a)
            self.log.writerow([t,action,ids(batch or live),ids(live),' '.join(gpu),' '.join(blocked),' '.join(eligible),cpu])
        def settle(self,x,t):
            if '_pending' in x:
                state,action,prev=x.pop('_pending')
                x[state]+=t-prev
                x[action+'_wait']+=t-prev
        def admit(self,r,t):self.rows[r.rid].update(admit=t,decision=t-self.t)
        def start(self,r,t):
            x=self.rows[r.rid];x['start']=t
            if x['resident'] is None:x['resident']=t
        def first(self,r,t):self.rows[r.rid]['first']=t
        def done(self,r,t):self.rows[r.rid]['end']=t
        def save(self,path,stats,meta):
            self.file.close()
            with path.with_suffix('.csv').open('x',newline='') as f:
                w=Trace226.csv.writer(f);w.writerow(['tenant','id','ttft_ms','max_gap_ms']);w.writerows(stats)
            path.with_suffix('.json').write_text(Trace226.json.dumps(meta,indent=2))
            with path.with_suffix('.events').open('x',newline='') as f:
                w=Trace226.csv.DictWriter(f,fieldnames=next(iter(self.rows.values())).keys());w.writeheader()
                for x in self.rows.values():
                    assert abs(x['admit']-x['seen']-sum(x[k] for k in ('capacity','ready','placement'))-x['decision'])<1e-7
                    w.writerow(x)


if __name__=='__main__':
    plan,dest,us,*methods=sys.argv[1:]
    Path(dest).mkdir(exist_ok=False)
    for scene in ('day','skew','return'):
        for method in methods[::-1] if scene=='skew' else methods:
            path=Path(dest)/(scene+'-'+method)
            tr=Trace226.Trace(path)
            stats,m=replay(Path(plan)/scene,method,None if us=='cpu' else float(us),
                           profile='length',gap_ms=120.,trace=tr)
            tr.save(path,stats,m)
            print(scene,method,len(stats)-m['observed_bad'],flush=True)
