"""Cost estimates from completed, isolated matrix commits only. Read-only CPU."""
from collections import Counter,defaultdict
from bisect import bisect_left,bisect_right
from functools import partial
import math,os,csv,json
from statistics import median
from evidence252 import ROOT,DAY,load,evidence,save,CUT,percentile
from replay_stream252 import replay,report,guard_factory,pair
from replay_window253 import OUT
from action253 import Head,Running,Plan,decide
from tile253 import pick
from pressure252 import pressure
from finish252 import Progress,Offer

def calibrate():
    fit={}
    for k in (128,256,512):
        root=ROOT.parent/f'experiment-runs/prefill-graph-tile-matrix/g0-t{k}/arrival'
        rows=[json.loads(x) for x in (root/'events.jsonl').read_text().splitlines()]
        starts=sorted(x['start_ms'] for x in rows)
        ends=sorted(x['end_ms'] for x in rows)
        isolated=[(x['end_ms']-x['start_ms'])/math.ceil(x['input_tokens']/k) for x in rows
                  if x['op']=='commit' and bisect_left(starts,x['end_ms'])-bisect_right(ends,x['start_ms'])==1]
        assert len(isolated)>=3
        fit[k]=median(isolated)
        print('matrix-fit',k,len(isolated),round(fit[k],4))
    def quote(c,n):
        if n<=128:return c
        if n<=256:return c*fit[256]/fit[128]
        if n<=512:return c*fit[512]/fit[128]
        raise ValueError('No estimate beyond supported tile')
    return quote

def summarize(live):
    return [Running(j.last,j.viable(),64-len(j.output_ids)) for j in live]

def select(t,job,live,pending,p,c,d,*,pred):
    a=pick(t,job.size,(128,256,512),partial(pred,c),d,summarize(live),
           [(p,j.start+120.) for j in pending if j.query])
    return a.limit if a is not None else None

def before(t,live,batch,pending,chunk,p,c,d,tile,*,pred,mode):
    if chunk is not None:return Plan()
    def head(j):return Head(j.ready,j.start+120 if j.query else None,j.rem)
    pack=[head(j) for j in batch]
    rest=[head(j) for j in pending if j not in batch]
    cost=pred(c,next((min(j.unwritten,tile) for j in batch if not j.query),tile))
    running=summarize(live)
    if mode.endswith('old'):
        e=max(p if j.query else cost for j in batch)
        z=pressure(t,[Progress(s.last,s.clean,s.remaining) for s in running],
                   [Offer(h.ready,h.due) for h in pack],e,d,480.,
                   open_commits=sum(not j.query for j in pending),candidate_slots=2)
        return Plan('decode' if z.decode else 'native',z.reason)
    return decide(t,running,(pack,rest),d=d,p=p,c=cost,budget=480.,
                  split=not mode.endswith('pack'),protect_tail=not mode.endswith('quiet'),
                  reserve=not mode.endswith('free'))

def audit(a,b):
    loss=Counter()
    tenants=Counter()
    for k,j in b.items():
        if not j.query:continue
        tenants[j.tenant]+=int(j.viable())-int(a[k].viable())
        if not j.viable() and a[k].viable():
            loss[('T' if j.first-j.start>120 else '')+('G' if j.worst>55 else '')]+=1
    return [sum(x<0 for x in tenants.values()),sum(x>0 for x in tenants.values()),loss['T'],loss['G'],loss['TG']]

def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert json.loads((DAY/'run.json').read_text())['parameters']['output_tokens']==64
    rows,chains=load()
    obs=evidence(rows,OUT)
    costs=median(x for x,n in obs['query']),median(x/math.ceil(n/128) for x,n in obs['commit']),median(x for x,n in obs['decode'])
    g=guard_factory()
    pred=calibrate()
    print('unit prices',*[round(pred(costs[1],n),4) for n in (128,256,512)])
    result=[]
    for case,opts in [('main',{}),('slow',dict(scale=1.15)),('batch',dict(extra=12.)),('narrow',dict(width=2)),('drift',dict(dscale=1.15))]:
        for mode in (['128base','128old','256base','512base','512old','512new','autoBase','autoOld','autoNew','autoPack','autoFree','autoQuiet'] if case=='main' else ['128old','512base','512old','autoBase','autoNew']):
            mode=mode.lower()
            tile=128 if mode.startswith('auto') else int(mode[:3])
            cand=None if mode.endswith('base') else partial(before,pred=pred,mode=mode)
            picker=partial(select,pred=pred) if mode.startswith('auto') else None
            jobs,ct=replay(chains,g,costs,0,'base',tile=tile,price253=pred,candidate253=cand,slice_picker=picker,**opts)
            if mode=='128old':old=jobs
            if mode=='512base':wide=jobs
            if mode=='autobase':sizes=jobs
            ref=jobs if mode=='128base' else old
            for split in ('all','late','early'):
                s=report(case,mode,0 if not cand else 480,jobs,ct,ref,split)
                x=report(case,mode,0,jobs,ct,sizes if picker else jobs,split)
                y=report(case,mode,0,jobs,ct,wide if tile==512 or picker else jobs,split)
                s.update(size_won=x['won'],size_lost=x['lost'],wide_won=y['won'],wide_lost=y['lost'])
                s.update({k:ct[k] if split=='all' else '' for k in ('limit128','limit256','limit512','members','separate','complete','interrupt')})
                result.append(s)
                if split=='all' or (split=='late' and case=='main'):
                    print('trial',case,mode,split,*[s[k] for k in ('ok','won','lost','first_ok','ttft99','gap99','commit99','plan99','plan_1s','zero','bad_gaps','goodput','size_won','size_lost','wide_won','wide_lost','limit128','limit256','limit512','members')],flush=True)
            if case=='main':
                save(OUT/f'cost_{mode}.csv',[dict(session=j.session,turn=j.rid[1],tenant=j.tenant,at=j.at,**pair(j)) for j in jobs.values() if j.query])
                if picker:
                    print('audit',mode,'vsold',audit(old,jobs),'vssize',audit(sizes,jobs),'vswide',audit(wide,jobs))
    save(OUT/'cost.csv',result)
    print('OK calibrated',len(result))
if __name__=='__main__':main()
