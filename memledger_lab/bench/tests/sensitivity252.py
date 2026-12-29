"""Additional sensitivity and pressure ablation. Never loads model weights."""
import os, sys, csv, json
from pathlib import Path
from statistics import median
from functools import partial
from evidence252 import Evidence252
load = Evidence252.load
evidence = Evidence252.evidence
save = Evidence252.save
ROOT = Evidence252.ROOT
DAY = Evidence252.DAY
from pressure252 import Pressure252
pressure = Pressure252.pressure
from replay_stream252 import ReplayStream252 as replay

class Sensitivity252:
    Evidence252 = Evidence252
    Pressure252 = Pressure252
    DAY = DAY
    Path = Path
    ROOT = ROOT
    csv = csv
    evidence = evidence
    json = json
    load = load
    median = median
    os = os
    partial = partial
    pressure = pressure
    replay = replay
    save = save
    sys = sys

    @staticmethod
    def main():
        assert Sensitivity252.os.environ.get('CUDA_VISIBLE_DEVICES')==''
        out=Sensitivity252.ROOT/'memledger_lab/results/stream252'
        rows,chains=Sensitivity252.load()
        obs=Sensitivity252.evidence(rows,out)
        costs=(Sensitivity252.median(x for x,n in obs['query']),Sensitivity252.median(x/((n+127)//128) for x,n in obs['commit']),
               Sensitivity252.median(x for x,n in obs['decode']))
        g=Sensitivity252.replay.guard_factory()
        summary=[]
        for case,inputs in [('central',{}),('fast',dict(scale=.85)),('slow',dict(scale=1.15)),
                       ('packed_cost',dict(extra=12.)),('width2',dict(width=2)),
                       ('handoff',dict(handoff=16.)),('clock',dict(dscale=1.15))]:
            for mode,budget in [('base',0),('finish',480),('pressure',480)]:
                jobs,counts=Sensitivity252.replay.replay(chains,g,costs,budget,mode,**inputs)
                if not budget:
                    ref=jobs
                for split in ('early','late','all'):
                    s=Sensitivity252.replay.report(case,mode,budget,jobs,counts,ref,split)
                    summary.append(s)
                margins={}
                for j in jobs.values():
                    if j.query:
                        margins[j.tenant]=margins.get(j.tenant,0)+int(j.viable())-int(ref[j.rid].viable())
                print('run',case,mode,*[s[k] for k in ('ok','won','lost','first_ok','ttft99','gap99','plan99','plan_1s','commit99','zero','bad_gaps','goodput')],sum(v<0 for v in margins.values()),sum(v>0 for v in margins.values()),flush=True)
                if case=='central' and mode=='pressure':
                    Sensitivity252.save(out/'pair_pressure_480.csv',[dict(session=j.session,turn=j.rid[1],tenant=j.tenant,at=j.at,
                                **{'base_'+k:v for k,v in Sensitivity252.replay.pair(ref[j.rid]).items()},**Sensitivity252.replay.pair(j))
                           for j in jobs.values() if j.query])
                    print('late',summary[-2])
        Sensitivity252.save(out/'sensitivity.csv',summary)
        with (out/'summary.csv').open(encoding='utf-8-sig') as f: prior=list(Sensitivity252.csv.DictReader(f))
        for old in prior:
            if old['mode']=='base' or (old['mode']=='finish' and old['budget']=='480'):
                assert {k:str(v) for k,v in next(r for r in summary if all(str(r[k])==old[k] for k in ('scenario','mode','split'))).items()}==old
        print('MATCH prior 30 rows')

if __name__=='__main__':Sensitivity252.main()
