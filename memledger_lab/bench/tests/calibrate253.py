"""Cost estimates from completed, isolated matrix commits only. Read-only CPU."""
from collections import Counter,defaultdict
from bisect import bisect_left,bisect_right
from functools import partial
import math,os,csv,json
from statistics import median
from evidence252 import Evidence252
ROOT = Evidence252.ROOT
DAY = Evidence252.DAY
load = Evidence252.load
evidence = Evidence252.evidence
save = Evidence252.save
CUT = Evidence252.CUT
percentile = Evidence252.percentile
from replay_stream252 import ReplayStream252
replay = ReplayStream252.replay
report = ReplayStream252.report
guard_factory = ReplayStream252.guard_factory
pair = ReplayStream252.pair
from replay_window253 import ReplayWindow253
OUT = ReplayWindow253.OUT
from action253 import Action253
Head = Action253.Head
Running = Action253.Running
Plan = Action253.Plan
decide = Action253.decide
from tile253 import Tile253
pick = Tile253.pick
from pressure252 import Pressure252
pressure = Pressure252.pressure
from finish252 import Finish252
Progress = Finish252.Progress
Offer = Finish252.Offer

class Calibrate253:
    Action253 = Action253
    Evidence252 = Evidence252
    Finish252 = Finish252
    Pressure252 = Pressure252
    ReplayStream252 = ReplayStream252
    ReplayWindow253 = ReplayWindow253
    Tile253 = Tile253
    CUT = CUT
    Counter = Counter
    DAY = DAY
    Head = Head
    OUT = OUT
    Offer = Offer
    Plan = Plan
    Progress = Progress
    ROOT = ROOT
    Running = Running
    bisect_left = bisect_left
    bisect_right = bisect_right
    csv = csv
    decide = decide
    defaultdict = defaultdict
    evidence = evidence
    guard_factory = guard_factory
    json = json
    load = load
    math = math
    median = median
    os = os
    pair = pair
    partial = partial
    percentile = percentile
    pick = pick
    pressure = pressure
    replay = replay
    report = report
    save = save

    @staticmethod
    def calibrate():
        fit={}
        for k in (128,256,512):
            root=Calibrate253.ROOT.parent/f'experiment-runs/prefill-graph-tile-matrix/g0-t{k}/arrival'
            rows=[Calibrate253.json.loads(x) for x in (root/'events.jsonl').read_text().splitlines()]
            starts=sorted(x['start_ms'] for x in rows)
            ends=sorted(x['end_ms'] for x in rows)
            isolated=[(x['end_ms']-x['start_ms'])/Calibrate253.math.ceil(x['input_tokens']/k) for x in rows
                      if x['op']=='commit' and Calibrate253.bisect_left(starts,x['end_ms'])-Calibrate253.bisect_right(ends,x['start_ms'])==1]
            assert len(isolated)>=3
            fit[k]=Calibrate253.median(isolated)
            print('matrix-fit',k,len(isolated),round(fit[k],4))
        def quote(c,n):
            if n<=128:return c
            if n<=256:return c*fit[256]/fit[128]
            if n<=512:return c*fit[512]/fit[128]
            raise ValueError('No estimate beyond supported tile')
        return quote


    @staticmethod
    def summarize(live):
        return [Calibrate253.Running(j.last,j.viable(),64-len(j.output_ids)) for j in live]


    @staticmethod
    def select(t,job,live,pending,p,c,d,*,pred):
        a=Calibrate253.pick(t,job.size,(128,256,512),Calibrate253.partial(pred,c),d,Calibrate253.summarize(live),
               [(p,j.start+120.) for j in pending if j.query])
        return a.limit if a is not None else None


    @staticmethod
    def before(t,live,batch,pending,chunk,p,c,d,tile,*,pred,mode):
        if chunk is not None:return Calibrate253.Plan()
        def head(j):return Calibrate253.Head(j.ready,j.start+120 if j.query else None,j.rem)
        pack=[head(j) for j in batch]
        rest=[head(j) for j in pending if j not in batch]
        cost=pred(c,next((min(j.unwritten,tile) for j in batch if not j.query),tile))
        running=Calibrate253.summarize(live)
        if mode.endswith('old'):
            e=max(p if j.query else cost for j in batch)
            z=Calibrate253.pressure(t,[Calibrate253.Progress(s.last,s.clean,s.remaining) for s in running],
                       [Calibrate253.Offer(h.ready,h.due) for h in pack],e,d,480.,
                       open_commits=sum(not j.query for j in pending),candidate_slots=2)
            return Calibrate253.Plan('decode' if z.decode else 'native',z.reason)
        return Calibrate253.decide(t,running,(pack,rest),d=d,p=p,c=cost,budget=480.,
                      split=not mode.endswith('pack'),protect_tail=not mode.endswith('quiet'),
                      reserve=not mode.endswith('free'))


    @staticmethod
    def audit(a,b):
        loss=Calibrate253.Counter()
        tenants=Calibrate253.Counter()
        for k,j in b.items():
            if not j.query:continue
            tenants[j.tenant]+=int(j.viable())-int(a[k].viable())
            if not j.viable() and a[k].viable():
                loss[('T' if j.first-j.start>120 else '')+('G' if j.worst>55 else '')]+=1
        return [sum(x<0 for x in tenants.values()),sum(x>0 for x in tenants.values()),loss['T'],loss['G'],loss['TG']]


    @staticmethod
    def main():
        assert Calibrate253.os.environ.get('CUDA_VISIBLE_DEVICES')==''
        assert Calibrate253.json.loads((Calibrate253.DAY/'run.json').read_text())['parameters']['output_tokens']==64
        rows,chains=Calibrate253.load()
        obs=Calibrate253.evidence(rows,Calibrate253.OUT)
        costs=Calibrate253.median(x for x,n in obs['query']),Calibrate253.median(x/Calibrate253.math.ceil(n/128) for x,n in obs['commit']),Calibrate253.median(x for x,n in obs['decode'])
        g=Calibrate253.guard_factory()
        pred=Calibrate253.calibrate()
        print('unit prices',*[round(pred(costs[1],n),4) for n in (128,256,512)])
        result=[]
        for case,opts in [('main',{}),('slow',dict(scale=1.15)),('batch',dict(extra=12.)),('narrow',dict(width=2)),('drift',dict(dscale=1.15))]:
            for mode in (['128base','128old','256base','512base','512old','512new','autoBase','autoOld','autoNew','autoPack','autoFree','autoQuiet'] if case=='main' else ['128old','512base','512old','autoBase','autoNew']):
                mode=mode.lower()
                tile=128 if mode.startswith('auto') else int(mode[:3])
                cand=None if mode.endswith('base') else Calibrate253.partial(Calibrate253.before,pred=pred,mode=mode)
                picker=Calibrate253.partial(Calibrate253.select,pred=pred) if mode.startswith('auto') else None
                jobs,ct=Calibrate253.replay(chains,g,costs,0,'base',tile=tile,price253=pred,candidate253=cand,slice_picker=picker,**opts)
                if mode=='128old':old=jobs
                if mode=='512base':wide=jobs
                if mode=='autobase':sizes=jobs
                ref=jobs if mode=='128base' else old
                for split in ('all','late','early'):
                    s=Calibrate253.report(case,mode,0 if not cand else 480,jobs,ct,ref,split)
                    x=Calibrate253.report(case,mode,0,jobs,ct,sizes if picker else jobs,split)
                    y=Calibrate253.report(case,mode,0,jobs,ct,wide if tile==512 or picker else jobs,split)
                    s.update(size_won=x['won'],size_lost=x['lost'],wide_won=y['won'],wide_lost=y['lost'])
                    s.update({k:ct[k] if split=='all' else '' for k in ('limit128','limit256','limit512','members','separate','complete','interrupt')})
                    result.append(s)
                    if split=='all' or (split=='late' and case=='main'):
                        print('trial',case,mode,split,*[s[k] for k in ('ok','won','lost','first_ok','ttft99','gap99','commit99','plan99','plan_1s','zero','bad_gaps','goodput','size_won','size_lost','wide_won','wide_lost','limit128','limit256','limit512','members')],flush=True)
                if case=='main':
                    Calibrate253.save(Calibrate253.OUT/f'cost_{mode}.csv',[dict(session=j.session,turn=j.rid[1],tenant=j.tenant,at=j.at,**Calibrate253.pair(j)) for j in jobs.values() if j.query])
                    if picker:
                        print('audit',mode,'vsold',Calibrate253.audit(old,jobs),'vssize',Calibrate253.audit(sizes,jobs),'vswide',Calibrate253.audit(wide,jobs))
        Calibrate253.save(Calibrate253.OUT/'cost.csv',result)
        print('OK calibrated',len(result))

if __name__=='__main__':Calibrate253.main()
