"""Matched replay. Only aggregate clocks and counts leave this project."""
import csv,os,json,math
from collections import Counter
from statistics import median
from functools import partial
from evidence252 import ROOT,DAY,load,evidence,save,CUT
from replay_stream252 import replay,report,guard_factory,pair
from action253 import Head,Running,decide

OUT=ROOT/'memledger_lab/results/window253'
def price(c,n,*,ratio=1.25):
    # Scenario curve, never a measured GPU kernel time. Anchor at 128.
    return c*(1+(ratio-1)*max(0,n-128)/384)

def gate(t,live,batch,pending,chunk,p,c,d,tile,*,variant='joint',ratio=1.25,cap=480.):
    def head(j):
        return Head(j.ready,j.start+120 if j.query else None,j.rem)
    actual=[Running(j.last,j.viable(),64-len(j.output_ids)) for j in live]
    pack=[head(j) for j in batch]
    rest=[head(j) for j in pending if j not in batch]
    n=max((min(j.unwritten,tile) for j in batch if not j.query),default=tile)
    return decide(t,actual,(pack,rest),d=d,p=p,c=price(c,n,ratio=ratio),
                  budget=cap,continuation=chunk is not None,
                  split=variant!='pack',reserve=variant!='noreserve',
                  protect_tail=variant!='nointerrupt',all_due=variant!='head')

def run():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert json.loads((DAY/'run.json').read_text())['parameters']['output_tokens']==64
    OUT.mkdir(exist_ok=True,parents=True)
    rows,chains=load()
    obs=evidence(rows,OUT)
    costs=(median(x for x,n in obs['query']),median(x/math.ceil(n/128) for x,n in obs['commit']),
           median(x for x,n in obs['decode']))
    guard=guard_factory()
    table=[]
    prior=list(csv.DictReader((ROOT/'memledger_lab/results/stream252/sensitivity.csv').open(encoding='utf-8-sig')))
    cases=[('t128',128,1,{}),('t256',256,1.25,{}),('t512',512,1.25,{}),
           ('flat',512,1.,{}),('expensive',512,1.75,{}),('linear',512,4.,{}),
           ('narrow',128,1,dict(width=2)),('slow',128,1,dict(scale=1.15)),
           ('fast',128,1,dict(scale=.85)),('overhead',128,1,dict(extra=12.)),
           ('decode',128,1,dict(dscale=1.15))]
    print('case policy ok win loss first first99 maxgap99 publish99 plan99 over1s zero bad netdown netup members split protected interrupted goodput',flush=True)
    for name,tile,ratio,opts in cases:
        for mode in (['base','pressure','joint','pack','noreserve','nointerrupt','head'] if name in ('t128','t512') else ['base','pressure','joint']):
            cand=None if mode in ('base','pressure') else partial(gate,variant=mode,ratio=1 if tile==128 else 1.25)
            jobs,ct=replay(chains,guard,costs,480 if mode!='base' else 0,mode,
                           candidate253=cand,tile=tile,price253=partial(price,ratio=ratio),**opts)
            if mode=='base':
                ref=jobs
            for split in ('early','late','all'):
                s=report(name,mode,480 if mode!='base' else 0,jobs,ct,ref,split)
                if name=='t128' and mode in ('base','pressure'):
                    old=next(x for x in prior if x['scenario']=='central' and x['mode']==mode and x['split']==split)
                    assert all(str(s[k])==old[k] for k in old if k!='scenario')
                table.append(s)
            margins=Counter()
            for j in jobs.values():
                if j.query:
                    margins[j.tenant]+=int(j.viable())-int(ref[j.rid].viable())
            if name in ('t128','t512') and mode in ('joint','pressure'):
                save(OUT/f'{name}_{mode}_pairs.csv',[dict(session=j.session,turn=j.rid[1],tenant=j.tenant,at=j.at,
                     **{'base_'+k:v for k,v in pair(ref[j.rid]).items()},**pair(j))
                     for j in jobs.values() if j.query])
            print(name,mode,*[s[k] for k in ('ok','won','lost','first_ok','ttft99','gap99','commit99','plan99','plan_1s','zero','bad_gaps')],
                  sum(v<0 for v in margins.values()),sum(v>0 for v in margins.values()),ct['members'],ct['separate'],ct['complete'],ct['interrupt'],s['goodput'],flush=True)
    save(OUT/'ablation.csv',table)
    print('MATCH baseline & pressure, 6 rows. DONE',len(table))
if __name__=='__main__':run()
