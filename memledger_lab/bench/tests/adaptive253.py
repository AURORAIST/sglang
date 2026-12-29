"""Commit limits chosen from executable native sizes before first dispatch."""
import os,math,csv
from collections import Counter
from functools import partial
from statistics import median
from evidence252 import Evidence252
ROOT = Evidence252.ROOT
load = Evidence252.load
evidence = Evidence252.evidence
save = Evidence252.save
CUT = Evidence252.CUT
from replay_stream252 import ReplayStream252
replay = ReplayStream252.replay
report = ReplayStream252.report
guard_factory = ReplayStream252.guard_factory
pair = ReplayStream252.pair
from replay_window253 import ReplayWindow253
price = ReplayWindow253.price
gate = ReplayWindow253.gate
Running = ReplayWindow253.Running
OUT = ReplayWindow253.OUT
from tile253 import Tile253
pick = Tile253.pick

class Adaptive253:
    Evidence252 = Evidence252
    ReplayStream252 = ReplayStream252
    ReplayWindow253 = ReplayWindow253
    Tile253 = Tile253
    CUT = CUT
    Counter = Counter
    OUT = OUT
    ROOT = ROOT
    Running = Running
    csv = csv
    evidence = evidence
    gate = gate
    guard_factory = guard_factory
    load = load
    math = math
    median = median
    os = os
    pair = pair
    partial = partial
    pick = pick
    price = price
    replay = replay
    report = report
    save = save

    @staticmethod
    def select(t,job,live,pending,p,c,d,*,estimate,limits):
        currents=[Adaptive253.Running(j.last,j.viable(),64-len(j.output_ids)) for j in live]
        waits=[(p,j.start+120.) for j in pending if j.query]
        proposal=Adaptive253.pick(t,job.size,limits,Adaptive253.partial(Adaptive253.price,c,ratio=estimate),d,currents,waits)
        return None if proposal is None else proposal.limit


    @staticmethod
    def run():
        assert Adaptive253.os.environ.get('CUDA_VISIBLE_DEVICES')==''
        rows,chains=Adaptive253.load()
        obs=Adaptive253.evidence(rows,Adaptive253.OUT)
        costs=Adaptive253.median(x for x,n in obs['query']),Adaptive253.median(x/Adaptive253.math.ceil(n/128) for x,n in obs['commit']),Adaptive253.median(x for x,n in obs['decode'])
        guard=Adaptive253.guard_factory()
        output=[]
        prior=list(Adaptive253.csv.DictReader((Adaptive253.OUT/'ablation.csv').open(encoding='utf-8-sig')))
        for case,factor,estimate,opts in [('main',1.25,1.25,{}),('lower',1.,1.25,{}),
                    ('higher',1.75,1.25,{}),('linear',4.,1.25,{}),('priced',4.,4.,{}),
                    ('width2',1.25,1.25,dict(width=2)),('packed',1.25,1.25,dict(extra=12.)),
                    ('decode',1.25,1.25,dict(dscale=1.15))]:
            for mode in ['fixed','previous','size','unified','bounded']+(['nosplit','none'] if case=='main' else []):
                # If a calibrated 512 is no cheaper per token, retain native 128.
                limits=(128,) if estimate>=4 else (128,256,512)
                varying=mode not in ('fixed','previous')
                picker=Adaptive253.partial(Adaptive253.select,estimate=estimate,limits=limits) if varying else None
                selector=None
                if mode not in ('fixed','size','previous'):
                    selector=Adaptive253.partial(Adaptive253.gate,variant={'none':'noreserve','nosplit':'pack'}.get(mode,'joint'),
                                     ratio=estimate,cap=480. if mode!='bounded' else 360.)
                policy='pressure' if mode=='previous' else 'base'
                jobs,ct=Adaptive253.replay(chains,guard,costs,480 if mode=='previous' else 0,policy,tile=128,
                               candidate253=selector,slice_picker=picker,price253=Adaptive253.partial(Adaptive253.price,ratio=factor),**opts)
                if mode=='fixed': ref=jobs
                if mode=='size': sizes=jobs
                if mode=='previous': prev=jobs
                for split in ('all','late','early'):
                    s=Adaptive253.report(case,mode,0 if mode in ('fixed','size') else 360 if mode=='bounded' else 480,jobs,ct,ref,split)
                    if case=='main' and mode in ('fixed','previous'):
                        old=next(x for x in prior if x['scenario']=='t128' and x['mode']==policy and x['split']==split)
                        assert all(str(s[k])==old[k] for k in old if k not in ('scenario','mode'))
                    if mode not in ('fixed','previous'):
                        vs=Adaptive253.report(case,mode,0,jobs,ct,sizes,split)
                        oldvs=Adaptive253.report(case,mode,0,jobs,ct,prev,split)
                        s.update(vs_size_won=vs['won'],vs_size_lost=vs['lost'],vs_prev_won=oldvs['won'],vs_prev_lost=oldvs['lost'])
                    else:
                        s.update(vs_size_won='',vs_size_lost='',vs_prev_won='',vs_prev_lost='')
                    s.update({key:ct[key] if split=='all' else '' for key in ('limit128','limit256','limit512','members','complete','interrupt','separate')})
                    output.append(s)
                    if split=='all' or (case=='main' and split=='late'):
                        print('decision',case,mode,split,*[s[k] for k in ('ok','won','lost','first_ok','ttft99','gap99','commit99','plan99','plan_1s','zero','bad_gaps','goodput','vs_size_won','vs_size_lost','vs_prev_won','vs_prev_lost','limit128','limit256','limit512','members')],flush=True)
                if case=='main':
                    Adaptive253.save(Adaptive253.OUT/f'adaptive_{mode}.csv',[dict(session=j.session,turn=j.rid[1],tenant=j.tenant,at=j.at,**Adaptive253.pair(j)) for j in jobs.values() if j.query])
        Adaptive253.save(Adaptive253.OUT/'adaptive.csv',output)
        print('CHECK OK',len(output))

if __name__=='__main__':Adaptive253.run()
