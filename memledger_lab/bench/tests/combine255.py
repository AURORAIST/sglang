"""One added Decode only after checking both orders. Preserve the previous window."""
from study255 import Study255
OUT = Study255.OUT
load = Study255.load
evidence = Study255.evidence
guard_factory = Study255.guard_factory
metered = Study255.metered
compare = Study255.compare
summarize = Study255.summarize
save = Study255.save
percentile = Study255.percentile
from replay_stream252 import ReplayStream252
replay = ReplayStream252.replay
from calibrate253 import Calibrate253
before = Calibrate253.before
from guard255 import Guard255
plan = Guard255.plan
Plan = Guard255.Plan
from statistics import median
from functools import partial
from math import ceil
import csv,os

class Combine255:
    Calibrate253 = Calibrate253
    Guard255 = Guard255
    ReplayStream252 = ReplayStream252
    Study255 = Study255
    OUT = OUT
    Plan = Plan
    before = before
    ceil = ceil
    compare = compare
    csv = csv
    evidence = evidence
    guard_factory = guard_factory
    load = load
    median = median
    metered = metered
    os = os
    partial = partial
    percentile = percentile
    plan = plan
    replay = replay
    save = save
    summarize = summarize

    @staticmethod
    def select(t,live,batch,pending,chunk,p,c,d,tile,*,quote,mode):
        args=t,live,batch,pending,chunk,p,c,d,tile
        if mode=='joint':return Combine255.plan(*args,quote=quote,mode='joint')
        old=Combine255.before(*args,pred=quote,mode='old')
        if mode=='old' or chunk is not None:return old
        # Do not add a Decode which alone loses an otherwise achievable first token.
        # All marks are based on the visible, proposed batch, prior to native admission.
        e=max(p if j.query else quote(c,min(j.unwritten,tile)) for j in batch)
        if old.action=='decode':
            if any(j.query and t+e<=j.start+500<t+e+d for j in batch):
                return Combine255.Plan('native','first_veto')
            return old
        gate=Combine255.plan(*args,quote=quote,mode='joint')
        if gate.action=='decode':
            if any(j.query and t+e<=j.start+120<t+e+d for j in batch):
                return Combine255.Plan('native','keep_first')
            return gate
        if gate.action=='query':return gate
        return old


    @staticmethod
    def run():
        assert __debug__ and Combine255.os.environ.get('CUDA_VISIBLE_DEVICES')==''
        rows,chains=Combine255.load()
        obs=Combine255.evidence(rows,Combine255.OUT)
        costs=Combine255.median(x for x,n in obs['query']),Combine255.median(x/Combine255.ceil(n/128) for x,n in obs['commit']),Combine255.median(x for x,n in obs['decode'])
        def quote(c,n):
            assert 0<n<=512
            return c if n<=128 else 110.851 if n<=256 else 115.8853
        fac=Combine255.metered(Combine255.guard_factory())
        results=[]
        with (Combine255.OUT/'paired.csv').open(encoding='utf-8-sig') as f:
            prev={r['policy']:r for r in Combine255.csv.DictReader(f) if r['tile']=='512'}
        for scene,opts in [('main',{}),('extend15',dict(scale=1.15)),('pack12',dict(extra=12.)),('width2',dict(width=2)),('decode15',dict(dscale=1.15))]:
            for mode in ('base','old','joint','hybrid'):
                f=None if mode=='base' else Combine255.partial(Combine255.select,quote=quote,mode=mode)
                jobs,ct=Combine255.replay(chains,fac,costs,0,'base',tile=512,price253=quote,candidate253=f,**opts)
                stat,by=Combine255.summarize(jobs,*costs,quote)
                if mode=='base':base=jobs;orig=by
                if mode=='old':old=jobs;oldby=by
                ref=old if mode=='hybrid' else base
                rel=oldby if mode=='hybrid' else orig
                a=Combine255.compare(jobs,ref,120,55)
                b=Combine255.compare(jobs,ref,500,350)
                if scene=='main' and mode!='hybrid':
                    r=prev['previous' if mode=='old' else mode]
                    assert a['n']==int(r['h_n']) and b['n']==int(r['d_n'])
                s=dict(case=scene,mode=mode,reference='old' if mode=='hybrid' else 'base',
                    h=a['n'],hw=a['won'],hl=a['lost'],d=b['n'],dw=b['won'],dl=b['lost'],
                    tt=Combine255.percentile([j.first-j.start for j in jobs.values() if j.query]),
                    gap=Combine255.percentile([j.worst for j in jobs.values() if j.query]),
                    commit=Combine255.percentile([j.end-j.start for j in jobs.values() if not j.query]),
                    mean=round(stat['mean_slow'],6),worst=round(stat['worst'],6),jain=round(stat['jain'],7),
                    improved=sum(by[k]<rel[k]-1e-8 for k in by),regressed=sum(by[k]>rel[k]+1e-8 for k in by),
                    rescues=ct['rescue'],vetoes=ct['first_veto'],keep=ct['keep_first'],split=ct['split'])
                if not results:print('fields',*s)
                print('arm',*s.values(),flush=True)
                results.append(s)
        Combine255.save(Combine255.OUT/'stress.csv',results)
        print('checked',len(results))

if __name__=='__main__':Combine255.run()
