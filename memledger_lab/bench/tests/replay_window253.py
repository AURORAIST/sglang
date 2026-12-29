"""Matched replay. Only aggregate clocks and counts leave this project."""
import csv,os,json,math
from collections import Counter
from statistics import median
from functools import partial
from evidence252 import Evidence252
ROOT = Evidence252.ROOT
DAY = Evidence252.DAY
load = Evidence252.load
evidence = Evidence252.evidence
save = Evidence252.save
CUT = Evidence252.CUT
from replay_stream252 import ReplayStream252
replay = ReplayStream252.replay
report = ReplayStream252.report
guard_factory = ReplayStream252.guard_factory
pair = ReplayStream252.pair
from action253 import Action253
Head = Action253.Head
Running = Action253.Running
decide = Action253.decide

OUT=ROOT/'memledger_lab/results/window253'
class ReplayWindow253:
    Action253 = Action253
    Evidence252 = Evidence252
    ReplayStream252 = ReplayStream252
    CUT = CUT
    Counter = Counter
    DAY = DAY
    Head = Head
    OUT = OUT
    ROOT = ROOT
    Running = Running
    csv = csv
    decide = decide
    evidence = evidence
    guard_factory = guard_factory
    json = json
    load = load
    math = math
    median = median
    os = os
    pair = pair
    partial = partial
    replay = replay
    report = report
    save = save

    @staticmethod
    def price(c,n,*,ratio=1.25):
        # Scenario curve, never a measured GPU kernel time. Anchor at 128.
        return c*(1+(ratio-1)*max(0,n-128)/384)


    @staticmethod
    def gate(t,live,batch,pending,chunk,p,c,d,tile,*,variant='joint',ratio=1.25,cap=480.):
        def head(j):
            return ReplayWindow253.Head(j.ready,j.start+120 if j.query else None,j.rem)
        actual=[ReplayWindow253.Running(j.last,j.viable(),64-len(j.output_ids)) for j in live]
        pack=[head(j) for j in batch]
        rest=[head(j) for j in pending if j not in batch]
        n=max((min(j.unwritten,tile) for j in batch if not j.query),default=tile)
        return ReplayWindow253.decide(t,actual,(pack,rest),d=d,p=p,c=ReplayWindow253.price(c,n,ratio=ratio),
                      budget=cap,continuation=chunk is not None,
                      split=variant!='pack',reserve=variant!='noreserve',
                      protect_tail=variant!='nointerrupt',all_due=variant!='head')


    @staticmethod
    def run():
        assert ReplayWindow253.os.environ.get('CUDA_VISIBLE_DEVICES')==''
        assert ReplayWindow253.json.loads((ReplayWindow253.DAY/'run.json').read_text())['parameters']['output_tokens']==64
        ReplayWindow253.OUT.mkdir(exist_ok=True,parents=True)
        rows,chains=ReplayWindow253.load()
        obs=ReplayWindow253.evidence(rows,ReplayWindow253.OUT)
        costs=(ReplayWindow253.median(x for x,n in obs['query']),ReplayWindow253.median(x/ReplayWindow253.math.ceil(n/128) for x,n in obs['commit']),
               ReplayWindow253.median(x for x,n in obs['decode']))
        guard=ReplayWindow253.guard_factory()
        table=[]
        prior=list(ReplayWindow253.csv.DictReader((ReplayWindow253.ROOT/'memledger_lab/results/stream252/sensitivity.csv').open(encoding='utf-8-sig')))
        cases=[('t128',128,1,{}),('t256',256,1.25,{}),('t512',512,1.25,{}),
               ('flat',512,1.,{}),('expensive',512,1.75,{}),('linear',512,4.,{}),
               ('narrow',128,1,dict(width=2)),('slow',128,1,dict(scale=1.15)),
               ('fast',128,1,dict(scale=.85)),('overhead',128,1,dict(extra=12.)),
               ('decode',128,1,dict(dscale=1.15))]
        print('case policy ok win loss first first99 maxgap99 publish99 plan99 over1s zero bad netdown netup members split protected interrupted goodput',flush=True)
        for name,tile,ratio,opts in cases:
            for mode in (['base','pressure','joint','pack','noreserve','nointerrupt','head'] if name in ('t128','t512') else ['base','pressure','joint']):
                cand=None if mode in ('base','pressure') else ReplayWindow253.partial(ReplayWindow253.gate,variant=mode,ratio=1 if tile==128 else 1.25)
                jobs,ct=ReplayWindow253.replay(chains,guard,costs,480 if mode!='base' else 0,mode,
                               candidate253=cand,tile=tile,price253=ReplayWindow253.partial(ReplayWindow253.price,ratio=ratio),**opts)
                if mode=='base':
                    ref=jobs
                for split in ('early','late','all'):
                    s=ReplayWindow253.report(name,mode,480 if mode!='base' else 0,jobs,ct,ref,split)
                    if name=='t128' and mode in ('base','pressure'):
                        old=next(x for x in prior if x['scenario']=='central' and x['mode']==mode and x['split']==split)
                        assert all(str(s[k])==old[k] for k in old if k!='scenario')
                    table.append(s)
                margins=ReplayWindow253.Counter()
                for j in jobs.values():
                    if j.query:
                        margins[j.tenant]+=int(j.viable())-int(ref[j.rid].viable())
                if name in ('t128','t512') and mode in ('joint','pressure'):
                    ReplayWindow253.save(ReplayWindow253.OUT/f'{name}_{mode}_pairs.csv',[dict(session=j.session,turn=j.rid[1],tenant=j.tenant,at=j.at,
                         **{'base_'+k:v for k,v in ReplayWindow253.pair(ref[j.rid]).items()},**ReplayWindow253.pair(j))
                         for j in jobs.values() if j.query])
                print(name,mode,*[s[k] for k in ('ok','won','lost','first_ok','ttft99','gap99','commit99','plan99','plan_1s','zero','bad_gaps')],
                      sum(v<0 for v in margins.values()),sum(v>0 for v in margins.values()),ct['members'],ct['separate'],ct['complete'],ct['interrupt'],s['goodput'],flush=True)
        ReplayWindow253.save(ReplayWindow253.OUT/'ablation.csv',table)
        print('MATCH baseline & pressure, 6 rows. DONE',len(table))

if __name__=='__main__':ReplayWindow253.run()
