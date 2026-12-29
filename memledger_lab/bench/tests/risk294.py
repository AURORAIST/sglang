"""Paired diagnostics for next-delivery risk. Existing real batches only, CPU only.
The two groups use one prior visible fact, proximity to the configured output cap.
The futures of EOS, controls, and other choices enter labels only.
"""
from collections import Counter, defaultdict
import argparse, json, os, fcntl
from pathlib import Path
from real273 import Real273
ROOT = Real273.ROOT
require = Real273.require
rd = Real273.rd
save = Real273.save
sha = Real273.sha
from evidence290 import Evidence290
T = Evidence290.T
REPEATS = Evidence290.REPEATS
SPEC = Evidence290.SPEC
e = Evidence290.e
M = Evidence290.M
evidence = Evidence290.evidence
REPEATS_OUT = Evidence290.OUT
from window278 import Window278
link = Window278.link
from packed288 import Packed288
PackedModel = Packed288.PackedModel
from batch287 import Batch287
Step = Batch287.Step
from window291 import Window291
REFERENCE = Window291.OUT

OUT=ROOT/'docs/research/294-delivery-risk'
PROTOCOL='0990b8df6677c1cb6ca828fd88c8925cceb904ce8f2085209df11f71983af644'
ARMS=('baseline291','cap_split')
CLASSES=('next_decode','next_after_extend')


class Risk294:
    Batch287 = Batch287
    Evidence290 = Evidence290
    Packed288 = Packed288
    Real273 = Real273
    Window278 = Window278
    Window291 = Window291
    ARMS = ARMS
    CLASSES = CLASSES
    Counter = Counter
    M = M
    OUT = OUT
    PROTOCOL = PROTOCOL
    PackedModel = PackedModel
    Path = Path
    REFERENCE = REFERENCE
    REPEATS = REPEATS
    REPEATS_OUT = REPEATS_OUT
    ROOT = ROOT
    SPEC = SPEC
    Step = Step
    T = T
    argparse = argparse
    defaultdict = defaultdict
    e = e
    evidence = evidence
    fcntl = fcntl
    json = json
    link = link
    os = os
    rd = rd
    require = require
    save = save
    sha = sha

    @staticmethod
    def credit(bucket,verdict,late):
        bucket['n']+=1
        bucket[verdict+('_late' if late else '_ok')]+=1
        bucket['late']+=int(late)
        bucket['unknown']+=int(verdict=='unknown')



    @staticmethod
    def quote(table,steps,width,now,groups):
        # No observed outcome, output length or timestamp after the start in this interface.
        costs={g:table[g].quote(steps,width,'next') for g in groups}
        if any(v is None for v in costs.values()):out='unknown'
        elif any(now+costs[g].p95_ns>min(groups[g]) for g in costs):out='flag'
        else:out='clear'
        return out,costs



    @staticmethod
    def evaluate(mode,label,train,tables):
        rows,metrics,bs,pr,heads,pieces,outputs,cmap,choice,c,fs,z=Risk294.e.receipts(Risk294.T,mode)
        linked=Risk294.link(rows,c,fs)
        cap=Risk294.rd(Risk294.T/mode/'run.json')['parameters']['output_tokens']
        Risk294.require(cap==64,'configured output limit')
        part=Risk294.defaultdict(Risk294.Counter);active={};seen_c=set();charged=set();nonterm=Risk294.Counter()
        for i,entry,exit,seq,slot,members in z['window274']['batch']:
            now=bs[i][0];w=len(active);actions=[]
            # Realized membership/extent is for fixed-schedule diagnosis only.
            for h,k,_,lo,hi,full,limit,n0,n1,done in members:
                if k=='Q':actions.append(Risk294.Step.query(hi-lo))
                elif k=='C':
                    actions.append(Risk294.Step.commit(hi-lo,first=h not in seen_c,more=hi<full))
                    seen_c.add(h)
            steps=tuple(actions)
            branch='next_after_extend' if steps else 'next_decode'
            if not steps:Risk294.require(set(active)=={r[0] for r in members} and len(members)==w,'live membership')
            if w:
                groups={'all':[]};group={};ddl={}
                for h,(n,last) in active.items():
                    Risk294.require(n<cap and last<i and bs[last][4]<=now,'visible previous result')
                    group[h]='cap' if n+1==cap else 'other'
                    ddl[h]=bs[last][4]+55*Risk294.M
                    groups.setdefault(group[h],[]).append(ddl[h])
                    groups['all'].append(ddl[h])
                if not train:
                    pred={Risk294.ARMS[0]:Risk294.quote(tables,steps,w,now,{'all':groups['all']}),
                          Risk294.ARMS[1]:Risk294.quote(tables,steps,w,now,{k:v for k,v in groups.items() if k!='all'})}
                # Only after prediction, join the next recorded client delivery and SLO.
                labels=Risk294.defaultdict(list);bad=set();terminal=set();capped=set()
                for h,(n,last) in active.items():
                    r,times,f=linked[h]
                    Risk294.require(n<len(times) and outputs[h][n-1]==last and outputs[h][n]>=i,'missing future receipt')
                    delay=times[n]-now
                    Risk294.require(delay>0,'invalid label')
                    labels['all'].append(delay);labels[group[h]].append(delay)
                    if r['gaps_ms'][n-1]>55:bad.add(h)
                    if n+1==len(times):terminal.add(h)
                    if n+1==cap:
                        Risk294.require(n+1==len(times),'generation beyond limit')
                        capped.add(h)
                if train:
                    for k,v in labels.items():tables[k].add((label,i),steps,w,'next',max(v))
                else:
                    for variant,(state,costs) in pred.items():
                        count=part['window',branch,variant]
                        Risk294.credit(count,state,bool(bad))
                        if state=='clear' and bad:
                            count['miss_with_cap']+=int(bool(bad & capped))
                            count['miss_with_early_end']+=int(bool((bad & terminal)-capped))
                            count['miss_with_nonterminal']+=int(bool(bad-terminal))
                        count['with_cap']+=int(bool(capped))
                        count['unknown_with_cap']+=int(state=='unknown' and bool(capped))
                    left=pred[Risk294.ARMS[0]][0];right=pred[Risk294.ARMS[1]][0]
                    part['transition',branch,'paired'][left+'_to_'+right+('_late' if bad else '_ok')]+=1
                    for h,(n,last) in active.items():
                        if last+1!=i:continue
                        Risk294.require((h,n) not in charged,'duplicate first opportunity')
                        charged.add((h,n))
                        for variant,(_,costs) in pred.items():
                            cost=costs['all' if variant==Risk294.ARMS[0] else group[h]]
                            state='unknown' if cost is None else ('flag' if now+cost.p95_ns>ddl[h] else 'clear')
                            gap=part['first_opportunity',branch,variant]
                            Risk294.credit(gap,state,h in bad)
                            subtype='cap' if h in capped else 'early_end' if h in terminal else 'nonterminal'
                            Risk294.credit(part['gap_role',subtype,variant],state,h in bad)
            for h,k,_,lo,hi,full,limit,n0,n1,done in members:
                if k=='C':continue
                Risk294.require((k=='Q' and h not in active and n0==0) or
                        (k=='D' and h in active and active[h][0]==n0),'prior generated count')
                Risk294.require(n1==n0+1,'multi-token assumption')
                if done:active.pop(h,None)
                else:active[h]=(n1,i)
        Risk294.require(not active,'unfinished stream')
        if not train:
            Risk294.require(len(charged)==sum(len(r['gaps_ms']) for r in rows if r['op']=='query'),'gap coverage')
            for name in Risk294.ARMS:
                for field,total in [('n',len(charged)),('late',sum(g>55 for r in rows if r['op']=='query' for g in r['gaps_ms']))]:
                    Risk294.require(sum(part['first_opportunity',cls,name][field] for cls in Risk294.CLASSES)==total and
                      sum(part['gap_role',kind,name][field] for kind in ('cap','early_end','nonterminal'))==total,
                      'incomplete gap classification')
        return part



    @staticmethod
    def run(out=OUT):
        Risk294.require(__debug__ and Risk294.os.environ.get('CUDA_VISIBLE_DEVICES')=='','checked CPU process required')
        Risk294.require(Risk294.sha(Risk294.OUT/'protocol.json')==Risk294.PROTOCOL,'risk protocol drift')
        cfg=Risk294.rd(Risk294.OUT/'protocol.json')
        _,ident=Risk294.evidence()
        Risk294.require(ident['raw_pin_sha256']==Risk294.rd(Risk294.SPEC/'spec.json')['current_receipts']['pin_sha256'] and
                cfg['slo_ms']==[120,55] and tuple(cfg['experiments'])==Risk294.ARMS and
                cfg['train']==['R1','R2'] and cfg['check']==['R3','R4'],'frozen design')
        gate=Risk294.rd(Risk294.REFERENCE/'gate.json')
        Risk294.require(Risk294.sha(Risk294.REFERENCE/'window.json')==gate['check_files']['docs/research/291-window-correction/window.json'],
                'invalid 291 comparison')
        ref=Risk294.rd(Risk294.REFERENCE/'window.json')['groups']['r34']
        tables={k:Risk294.PackedModel(range(8,129),minimum=cfg['minimum']) for k in ('all','cap','other')}
        scores=Risk294.defaultdict(Risk294.Counter);per_run={}
        for j,mode in enumerate(Risk294.REPEATS):
            if j==2:
                for t in tables.values():t.freeze()
            tag='R'+str(j+1)
            arm=Risk294.evaluate(mode,tag,j<2,tables)
            if j>=2:
                per_run[tag]={'/'.join(k):dict(v) for k,v in arm.items()}
                for k,v in arm.items():scores[k].update(v)
        worsened=[]
        for kind in Risk294.CLASSES:
            refrow=ref['forecast'][kind]
            old=scores['window',kind,Risk294.ARMS[0]]
            for k in ('flag_late','clear_late','flag_ok','clear_ok','unknown'):
                Risk294.require(old[k]==refrow.get(k,0),'291 baseline changed '+kind+' '+k)
            Risk294.require(old['n']==refrow['total'] and old['unknown_late']==refrow.get('unknown_with_late',0),
                    '291 denominator changed')
            for unit in ('window','first_opportunity'):
                a,b=[scores[unit,kind,name] for name in Risk294.ARMS]
                Risk294.require(a['n']==b['n'] and a['late']==b['late'],'paired scope changed')
                for k in ('clear_late','flag_ok','unknown'):
                    if b[k]>a[k]:worsened.append(dict(unit=unit,kind=kind,metric=k,before=a[k],after=b[k]))
        for key,v in scores.items():
            if key[0]=='transition':continue
            Risk294.require(v['n']==sum(v[x+'_'+y] for x in ('flag','clear','unknown') for y in ('late','ok')) and
                    v['unknown']==v['unknown_late']+v['unknown_ok'],'unreported category')
        metrics={'/'.join(k):dict(v) for k,v in scores.items()}
        result=dict(schema='delivery294.result.v1',design=cfg,protocol_sha256=Risk294.PROTOCOL,
             source_sha256=Risk294.sha(Risk294.Path(__file__)),baseline291_sha256=Risk294.sha(Risk294.REFERENCE/'window.json'),
             raw_pin_sha256=ident['raw_pin_sha256'],metrics=metrics,by_repeat=per_run,worsened=worsened,
             passes_non_regression=not worsened,independent_verification=False,release=False,
             runtime_side_effects=False,online_enabled=False,claim_slo_improvement=False)
        if out is not None:
            out.mkdir(parents=True,exist_ok=True)
            Risk294.save(out/'summary.pending.json',result)
            Risk294.os.replace(out/'summary.pending.json',out/'summary.json')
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
        result=Risk294.run()
    for k,v in result['metrics'].items():
        if not k.startswith('transition'):
            print(k,[v.get(f,0) for f in ('n','late','clear_late','flag_ok','unknown','unknown_late')])
    if args.strict and not result['passes_non_regression']:raise SystemExit(2)
