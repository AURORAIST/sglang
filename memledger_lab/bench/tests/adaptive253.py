"""Commit limits chosen from executable native sizes before first dispatch."""
import os,math,csv
from collections import Counter
from functools import partial
from statistics import median
from evidence252 import ROOT,load,evidence,save,CUT
from replay_stream252 import replay,report,guard_factory,pair
from replay_window253 import price,gate,Running,OUT
from tile253 import pick

def select(t,job,live,pending,p,c,d,*,estimate,limits):
    currents=[Running(j.last,j.viable(),64-len(j.output_ids)) for j in live]
    waits=[(p,j.start+120.) for j in pending if j.query]
    proposal=pick(t,job.size,limits,partial(price,c,ratio=estimate),d,currents,waits)
    return None if proposal is None else proposal.limit

def run():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    rows,chains=load()
    obs=evidence(rows,OUT)
    costs=median(x for x,n in obs['query']),median(x/math.ceil(n/128) for x,n in obs['commit']),median(x for x,n in obs['decode'])
    guard=guard_factory()
    output=[]
    prior=list(csv.DictReader((OUT/'ablation.csv').open(encoding='utf-8-sig')))
    for case,factor,estimate,opts in [('main',1.25,1.25,{}),('lower',1.,1.25,{}),
                ('higher',1.75,1.25,{}),('linear',4.,1.25,{}),('priced',4.,4.,{}),
                ('width2',1.25,1.25,dict(width=2)),('packed',1.25,1.25,dict(extra=12.)),
                ('decode',1.25,1.25,dict(dscale=1.15))]:
        for mode in ['fixed','previous','size','unified','bounded']+(['nosplit','none'] if case=='main' else []):
            # If a calibrated 512 is no cheaper per token, retain native 128.
            limits=(128,) if estimate>=4 else (128,256,512)
            varying=mode not in ('fixed','previous')
            picker=partial(select,estimate=estimate,limits=limits) if varying else None
            selector=None
            if mode not in ('fixed','size','previous'):
                selector=partial(gate,variant={'none':'noreserve','nosplit':'pack'}.get(mode,'joint'),
                                 ratio=estimate,cap=480. if mode!='bounded' else 360.)
            policy='pressure' if mode=='previous' else 'base'
            jobs,ct=replay(chains,guard,costs,480 if mode=='previous' else 0,policy,tile=128,
                           candidate253=selector,slice_picker=picker,price253=partial(price,ratio=factor),**opts)
            if mode=='fixed': ref=jobs
            if mode=='size': sizes=jobs
            if mode=='previous': prev=jobs
            for split in ('all','late','early'):
                s=report(case,mode,0 if mode in ('fixed','size') else 360 if mode=='bounded' else 480,jobs,ct,ref,split)
                if case=='main' and mode in ('fixed','previous'):
                    old=next(x for x in prior if x['scenario']=='t128' and x['mode']==policy and x['split']==split)
                    assert all(str(s[k])==old[k] for k in old if k not in ('scenario','mode'))
                if mode not in ('fixed','previous'):
                    vs=report(case,mode,0,jobs,ct,sizes,split)
                    oldvs=report(case,mode,0,jobs,ct,prev,split)
                    s.update(vs_size_won=vs['won'],vs_size_lost=vs['lost'],vs_prev_won=oldvs['won'],vs_prev_lost=oldvs['lost'])
                else:
                    s.update(vs_size_won='',vs_size_lost='',vs_prev_won='',vs_prev_lost='')
                s.update({key:ct[key] if split=='all' else '' for key in ('limit128','limit256','limit512','members','complete','interrupt','separate')})
                output.append(s)
                if split=='all' or (case=='main' and split=='late'):
                    print('decision',case,mode,split,*[s[k] for k in ('ok','won','lost','first_ok','ttft99','gap99','commit99','plan99','plan_1s','zero','bad_gaps','goodput','vs_size_won','vs_size_lost','vs_prev_won','vs_prev_lost','limit128','limit256','limit512','members')],flush=True)
            if case=='main':
                save(OUT/f'adaptive_{mode}.csv',[dict(session=j.session,turn=j.rid[1],tenant=j.tenant,at=j.at,**pair(j)) for j in jobs.values() if j.query])
    save(OUT/'adaptive.csv',output)
    print('CHECK OK',len(output))
if __name__=='__main__':run()
