"""One added Decode only after checking both orders. Preserve the previous window."""
from study255 import OUT,load,evidence,guard_factory,metered,compare,summarize,save,percentile
from replay_stream252 import replay
from calibrate253 import before
from guard255 import plan,Plan
from statistics import median
from functools import partial
from math import ceil
import csv,os

def select(t,live,batch,pending,chunk,p,c,d,tile,*,quote,mode):
    args=t,live,batch,pending,chunk,p,c,d,tile
    if mode=='joint':return plan(*args,quote=quote,mode='joint')
    old=before(*args,pred=quote,mode='old')
    if mode=='old' or chunk is not None:return old
    # Do not add a Decode which alone loses an otherwise achievable first token.
    # All marks are based on the visible, proposed batch, prior to native admission.
    e=max(p if j.query else quote(c,min(j.unwritten,tile)) for j in batch)
    if old.action=='decode':
        if any(j.query and t+e<=j.start+500<t+e+d for j in batch):
            return Plan('native','first_veto')
        return old
    gate=plan(*args,quote=quote,mode='joint')
    if gate.action=='decode':
        if any(j.query and t+e<=j.start+120<t+e+d for j in batch):
            return Plan('native','keep_first')
        return gate
    if gate.action=='query':return gate
    return old

def run():
    assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    rows,chains=load()
    obs=evidence(rows,OUT)
    costs=median(x for x,n in obs['query']),median(x/ceil(n/128) for x,n in obs['commit']),median(x for x,n in obs['decode'])
    def quote(c,n):
        assert 0<n<=512
        return c if n<=128 else 110.851 if n<=256 else 115.8853
    fac=metered(guard_factory())
    results=[]
    with (OUT/'paired.csv').open(encoding='utf-8-sig') as f:
        prev={r['policy']:r for r in csv.DictReader(f) if r['tile']=='512'}
    for scene,opts in [('main',{}),('extend15',dict(scale=1.15)),('pack12',dict(extra=12.)),('width2',dict(width=2)),('decode15',dict(dscale=1.15))]:
        for mode in ('base','old','joint','hybrid'):
            f=None if mode=='base' else partial(select,quote=quote,mode=mode)
            jobs,ct=replay(chains,fac,costs,0,'base',tile=512,price253=quote,candidate253=f,**opts)
            stat,by=summarize(jobs,*costs,quote)
            if mode=='base':base=jobs;orig=by
            if mode=='old':old=jobs;oldby=by
            ref=old if mode=='hybrid' else base
            rel=oldby if mode=='hybrid' else orig
            a=compare(jobs,ref,120,55)
            b=compare(jobs,ref,500,350)
            if scene=='main' and mode!='hybrid':
                r=prev['previous' if mode=='old' else mode]
                assert a['n']==int(r['h_n']) and b['n']==int(r['d_n'])
            s=dict(case=scene,mode=mode,reference='old' if mode=='hybrid' else 'base',
                h=a['n'],hw=a['won'],hl=a['lost'],d=b['n'],dw=b['won'],dl=b['lost'],
                tt=percentile([j.first-j.start for j in jobs.values() if j.query]),
                gap=percentile([j.worst for j in jobs.values() if j.query]),
                commit=percentile([j.end-j.start for j in jobs.values() if not j.query]),
                mean=round(stat['mean_slow'],6),worst=round(stat['worst'],6),jain=round(stat['jain'],7),
                improved=sum(by[k]<rel[k]-1e-8 for k in by),regressed=sum(by[k]>rel[k]+1e-8 for k in by),
                rescues=ct['rescue'],vetoes=ct['first_veto'],keep=ct['keep_first'],split=ct['split'])
            if not results:print('fields',*s)
            print('arm',*s.values(),flush=True)
            results.append(s)
    save(OUT/'stress.csv',results)
    print('checked',len(results))
if __name__=='__main__':run()
