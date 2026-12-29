"""Test an observable terminal-queue risk signal without changing dispatch."""
import argparse, fcntl, json, os
from collections import Counter, defaultdict
from pathlib import Path
from real273 import Real273
ROOT = Real273.ROOT
require = Real273.require
sha = Real273.sha
rd = Real273.rd
save = Real273.save
halves = Real273.halves
from evidence290 import Evidence290
SPEC = Evidence290.SPEC
T = Evidence290.T
REPEATS = Evidence290.REPEATS
evidence = Evidence290.evidence
e = Evidence290.e
M = Evidence290.M
RECEIPTS = Evidence290.OUT
from joint_gate280 import JointGate280
verify_legacy = JointGate280.verify
from window278 import Window278
link = Window278.link
from risk294 import Risk294
PackedModel = Risk294.PackedModel
credit = Risk294.credit
RISK = Risk294.OUT

OUT=ROOT/'docs/research/295-terminal-queue'
PIN='c50a56f6d6e19870c2e755fdb8784caeffe4f8b43c3ceebcc2a75d96a69f16fd'


class Queue295:
    Evidence290 = Evidence290
    JointGate280 = JointGate280
    Real273 = Real273
    Risk294 = Risk294
    Window278 = Window278
    Counter = Counter
    M = M
    OUT = OUT
    PIN = PIN
    PackedModel = PackedModel
    Path = Path
    RECEIPTS = RECEIPTS
    REPEATS = REPEATS
    RISK = RISK
    ROOT = ROOT
    SPEC = SPEC
    T = T
    argparse = argparse
    credit = credit
    defaultdict = defaultdict
    e = e
    evidence = evidence
    fcntl = fcntl
    halves = halves
    json = json
    link = link
    os = os
    rd = rd
    require = require
    save = save
    sha = sha
    verify_legacy = verify_legacy

    @staticmethod
    def signal(live,limit,attempt):
        # Called before reading the current outcome. An absent snapshot cannot signal waiting work.
        return bool(live and all(n+1==limit for n,_,_ in live.values()) and attempt is not None
                    and attempt[3] is None and attempt[4])



    @staticmethod
    def arm(root,mode,tag,model,train=False,protection=None):
        rows,met,bs,pr,heads,pieces,outputs,cmap,choice,c,fs,z=Queue295.e.receipts(root,mode)
        scope=Queue295.rd(root/mode/'run.json')['parameters']
        cap=scope['output_tokens']
        Queue295.require(cap==64 and not met['query_steps'] and z.get('handoff280',{}).get('treatment') is protection,
                'configuration or treatment mismatch')
        linked=Queue295.link(rows,c,fs);obs=z['window274'];attempts=Queue295.defaultdict(list)
        Queue295.require(not obs['overflow'] and not obs['errors'],'truncated observations')
        for event in obs['attempt']:
            t,i,seq,slot,queued=event
            if i==len(bs):continue
            Queue295.require(0<=i<len(bs) and (not i or bs[i-1][5]<=t) and t<=bs[i][0],'queue observation not preselection')
            attempts[i].append(event)
        result=Queue295.defaultdict(Queue295.Counter);live={};visited=0
        for i,entry,exit,seq,slot,members in obs['batch']:
            if not bs[i][8]:
                Queue295.require(set(live)=={p[0] for p in members} and len(members)==len(live)>0,'decode membership')
                now=bs[i][0];width=len(live)
                prev=attempts[i][-1] if attempts[i] else None
                hit=Queue295.signal(live,cap,prev)
                due=min(t+55*Queue295.M for _,t,_ in live.values())
                if not train:
                    estimate=model.quote((),width,'next')
                    base='unknown' if estimate is None else ('flag' if now+estimate.p95_ns>due else 'clear')
                    candidate='flag' if hit and base=='clear' else base
                # All labels are joined after the preselection signal has been evaluated.
                bad=set();isolated=set();spans=[]
                for h,(n,t,j) in live.items():
                    r,times,f=linked[h]
                    Queue295.require(n<len(times) and outputs[h][n]==i and j<i and t<=now,'noncausal output index')
                    spans.append(times[n]-now)
                    if r['gaps_ms'][n-1]>55:
                        bad.add(h)
                        if Queue295.halves(r)[0] and n+1==len(times) and max(r['gaps_ms'][:-1],default=0)<=55:
                            isolated.add(h)
                visited+=width
                if train:model.add((tag,mode,i),(),width,'next',max(spans))
                else:
                    Queue295.credit(result['baseline'],base,bool(bad));Queue295.credit(result['candidate'],candidate,bool(bad))
                    change=result['change']
                    change['late_to_flag']+=int(base=='clear' and candidate=='flag' and bool(bad))
                    change['ok_to_flag']+=int(base=='clear' and candidate=='flag' and not bad)
                    change['trigger']+=int(hit);change['trigger_late']+=int(hit and bool(bad))
                    change['trigger_isolated']+=len(isolated) if hit else 0
                    change['isolated']+=len(isolated)
                    change['incremental_isolated']+=len(isolated) if base=='clear' and candidate=='flag' else 0
                    change['multiple_attempts']+=int(len(attempts[i])>1)
                    change['unobserved_queue']+=int(prev is None)
                    change['cap_no_trigger']+=int(not hit and all(n+1==cap for n,_,_ in live.values()))
                    change['irreversible_at_entry']+=int(hit and now>due)
                    change['trigger_late_counted_before']+=int(hit and base=='flag' and bool(bad))
                    change['trigger_width_over_one']+=int(hit and width>1)
            for h,k,_,lo,hi,full,lim,n0,n1,done in members:
                if k=='C':continue
                Queue295.require(n1==n0+1 and ((k=='Q' and n0==0 and h not in live) or
                        (k=='D' and live[h][0]==n0)),'output delta')
                if done:live.pop(h,None)
                else:live[h]=(n1,bs[i][4],i)
        Queue295.require(not live and visited==sum(len(r['gaps_ms']) for r in rows if r['op']=='query'),'decode coverage')
        if not train:
            a,b,x=result['baseline'],result['candidate'],result['change']
            Queue295.require(a['n']==b['n'] and a['late']==b['late'] and a['unknown']==b['unknown'] and
                a['clear_late']-b['clear_late']==x['late_to_flag'] and b['flag_ok']-a['flag_ok']==x['ok_to_flag'],
                'risk transitions')
        return {k:dict(v) for k,v in result.items()}



    @staticmethod
    def run(out=OUT):
        Queue295.require(__debug__ and Queue295.os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU-only checked audit')
        cfg=Queue295.rd(Queue295.SPEC/'spec.json')
        Queue295.require(Queue295.sha(Queue295.OUT/'protocol.json')==Queue295.PIN and Queue295.sha(Queue295.SPEC/'joint_pins.json')==cfg['native_evidence']['pin_sha256'],
                'protocol or historical manifest mismatch')
        Queue295.verify_legacy(Queue295.rd(Queue295.SPEC/'joint_pins.json'))
        _,ident=Queue295.evidence()
        Queue295.require(ident['raw_pin_sha256']==cfg['current_receipts']['pin_sha256'],'repeat identity')
        model=Queue295.PackedModel(range(8,129),minimum=3)
        for mode in Queue295.REPEATS[:2]:Queue295.arm(Queue295.T,mode,'joint290',model,train=True)
        model.freeze()
        sets=[('joint290_R34',Queue295.T,(2,3),None),('joint277_b',Queue295.e.FOLDER/'b/trial',(0,3),None),
              ('joint277_c_control',Queue295.e.FOLDER/'c/trial',(0,3),False),
              ('joint277_c_handoff',Queue295.e.FOLDER/'c/trial',(1,2),True)]
        groups={};repeats={}
        for name,t,indices,protected in sets:
            totals=Queue295.defaultdict(Queue295.Counter)
            for j in indices:
                mode=Queue295.REPEATS[j];state=Queue295.arm(t,mode,name,model,protection=protected)
                repeats[name+'/'+mode]=state
                for k,v in state.items():totals[k].update(v)
            groups[name]={k:dict(v) for k,v in totals.items()}
        base=Queue295.rd(Queue295.RISK/'summary.json')['metrics']['window/next_decode/baseline291']
        Queue295.require(all(groups['joint290_R34']['baseline'].get(k,0)==base.get(k,0) for k in
                    ('n','late','unknown','clear_late','clear_ok','flag_late','flag_ok')),'291/294 baseline mismatch')
        regression=any(q['candidate'][key]>q['baseline'][key] for q in groups.values()
                 for key in ('clear_late','flag_ok','unknown'))
        result=dict(schema='queue295.result.v1',design=Queue295.rd(Queue295.OUT/'protocol.json'),protocol_sha256=Queue295.PIN,
                    source_sha256=Queue295.sha(Queue295.Path(__file__)),per_group=groups,by_repeat=repeats,pools_combined=False,
                    effect_estimated=False,release=False,online=False,independent_workload=False,
                    passes_non_regression=not regression)
        if out is not None:
            out.mkdir(parents=True,exist_ok=True)
            Queue295.save(out/'summary.pending.json',result)
            Queue295.os.replace(out/'summary.pending.json',out/'summary.json')
        return result



if __name__=='__main__':
    from windows273 import Windows273
    CACHE = Windows273.CACHE
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strict',action='store_true')
    args=parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=''
    CACHE.mkdir(exist_ok=True,parents=True)
    with (CACHE/'audit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=Queue295.run()
    for group,values in result['per_group'].items():
        print(group,[tuple(v.get(f,0) for f in ('n','late','clear_late','flag_ok','unknown'))
                     for v in (values['baseline'],values['candidate'])],values['change'])
    if args.strict and not result['passes_non_regression']:raise SystemExit(2)
