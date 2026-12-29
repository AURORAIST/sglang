"""Use raw TP1 batches to recover logical request membership for archived fragmented runs.
Never impute unobserved per-request offsets. Counter totals are not acknowledgements.
"""
import json
from collections import Counter,defaultdict,deque
from real273 import Real273
LAB = Real273.LAB
ROOT = Real273.ROOT
save = Real273.save
rd = Real273.rd
require = Real273.require
halves = Real273.halves
checked_events = Real273.checked_events
records = Real273.records
index = Real273.index
sha = Real273.sha
from ledger265 import Ledger265
MODES = Ledger265.MODES
fetch = Ledger265.fetch
by = Ledger265.by
timelines = Ledger265.timelines
group = Ledger265.group
key = Ledger265.key
ident = Ledger265.ident
from fair265 import Fair265
ARMS = Fair265.ARMS
from windows273 import Windows273
PLAN = Windows273.PLAN
OUT=ROOT/'docs/research/274-continuation'


class Continuation274:
    Fair265 = Fair265
    Ledger265 = Ledger265
    Real273 = Real273
    Windows273 = Windows273
    ARMS = ARMS
    Counter = Counter
    LAB = LAB
    MODES = MODES
    OUT = OUT
    PLAN = PLAN
    ROOT = ROOT
    by = by
    checked_events = checked_events
    defaultdict = defaultdict
    deque = deque
    fetch = fetch
    group = group
    halves = halves
    ident = ident
    index = index
    json = json
    key = key
    rd = rd
    records = records
    require = require
    save = save
    sha = sha
    timelines = timelines

    @staticmethod
    def solve(total,subjects):
        # Bipartite incidence matrix. Recover a contribution only when the row has a unique unknown.
        rem=total.copy();edges=Continuation274.defaultdict(set);ends={}
        for j,items in subjects.items():
            for k,src in enumerate(items):
                ends[j,k]=(('B',j),src)
                for v in ends[j,k]:edges[v].add((j,k))
        Continuation274.require(total.keys()==edges.keys(),'missing native membership')
        q=Continuation274.deque(v for v in edges if len(edges[v])==1);value={}
        while q:
            v=q.popleft()
            if not edges[v]:continue
            Continuation274.require(len(edges[v])==1,'degree')
            e=next(iter(edges[v]));n=rem[v]
            Continuation274.require(type(n) is int and n>0,'non-positive residual')
            value[e]=n
            for u in ends[e]:
                edges[u].remove(e);rem[u]-=n
                Continuation274.require(rem[u]>=len(edges[u]),'unsatisfied batch/owner total')
                if len(edges[u])==1:q.append(u)
        Continuation274.require(all((rem[v]==0)==(not es) for v,es in edges.items()),'residual disagreement')
        return value,len(ends)-len(value)



    @staticmethod
    def armrun(section,d,m,arm):
        z,c,f,ret=[Continuation274.rd(d/(m+'.'+n+'.json')) for n in ('batch','client','fences','retire')]
        items=Continuation274.fetch(d/m)
        Continuation274.require(Continuation274.sha(d/m/'plan.jsonl')==Continuation274.PLAN and Continuation274.checked_events(d/m,Continuation274.index(Continuation274.records(d/m/'plan.jsonl')))==items,'plan')
        axis,_=Continuation274.timelines(z);b=z['batches'];p={x['i']:x for x in z['profile']}
        Continuation274.require(len(p)==len(z['profile'])==sum(x[6]=='EXTEND' for x in b),'profile coverage')
        lanes=Continuation274.defaultdict(list);subjects={};total={};edges=Continuation274.defaultdict(list)
        for j,v in p.items():
            Continuation274.require(b[j][8]==v['roles'] and b[j][7]==len(v['roles']),'role count')
            total['B',j]=b[j][9];subjects[j]=[None]*len(v['roles'])
            for k,(role,l,tx) in enumerate(zip(v['roles'],v['lanes'],v['owners'],strict=True)):
                if role=='Q':
                    Continuation274.require(tx is None,'query marked as commit');lanes[l].append((j,k))
                else:
                    Continuation274.require(role=='C' and z['tx'][tx]['lane']==l,'commit owner')
                    subjects[j][k]=('C',tx);edges['C',tx].append((j,k))
        for t,tx in z['tx'].items():
            total['C',t]=tx['tokens']
            seq=edges['C',t]
            Continuation274.require(tx['retired'] and tx['enqueue'][1]<=b[seq[0][0]][2] and b[seq[-1][0]][3]<=tx['publish'][0],'commit timeline')
        q=Continuation274.by(items);ids={};joins={};ends=Continuation274.defaultdict(list);observed={}
        for lane,rows in Continuation274.group(q.values(),lambda r:key(r['session'])).items():
            cand=lanes[lane];pos=0;prior=-1
            for r,h in zip(sorted(rows,key=lambda r:r['start_ms']),c['lanes'][lane],strict=True):
                ts=c['times'][h];uid=Continuation274.ident(r);nxt=pos
                Continuation274.require(len(ts)==r['output_tokens'] and ts[-2:]==c['records'][h][:2] and ret[h][3],'stream')
                while nxt<len(cand) and b[cand[nxt][0]][4]<=ts[0]:nxt+=1
                vv=cand[pos:nxt];pos=nxt
                Continuation274.require(vv and b[vv[0][0]][2]>prior and uid not in ids,'lane lifetime')
                prior=f[h]['trace'][-1][1];ids[uid]=r;joins[uid]=h
                total['Q',uid]=r['input_tokens']-r['cached_tokens'];edges['Q',uid]=vv
                for j,k in vv:subjects[j][k]=('Q',uid)
                ends[vv[-1][0]].append(uid)
            Continuation274.require(pos==len(cand),'unassigned extension')
        Continuation274.require(len(ids)==164 and len(z['tx'])==64 and set(joins.values())==set(c['times'])==set(ret)==set(f),'scope')
        values,unknown=Continuation274.solve(total,subjects)
        # Match every intervening decode width to streams that already produced their first token.
        live={};active=[];decode_prefix=[0];decoder=0;unfinished=set();peak=0
        counts=Continuation274.Counter()
        for j,row in enumerate(b):
            active.append(len(live))
            if row[6]=='EXTEND':
                for k,(kind,rid) in enumerate(subjects[j]):
                    if kind=='Q':
                        if j!=edges[kind,rid][-1][0]:unfinished.add(rid)
                        else:unfinished.discard(rid)
                peak=max(peak,len(unfinished))
                for uid in ends[j]:live[uid]=(1,j)
            else:
                Continuation274.require(row[6]=='DECODE' and len(live)==row[7]>0,'decode count mismatch')
                decoder+=1
                for uid,(n,i) in list(live.items()):
                    h=joins[uid];ts=c['times'][h];rec=f[h]['trace'][-1]
                    Continuation274.require(ts[n]>=row[4],'delivery before decode')
                    if n+1==len(ts):
                        Continuation274.require(b[i][4]<=rec[0]<=b[i][5] and row[4]<=rec[1]<=row[5] and rec[2]==len(ts),'end fence')
                        del live[uid];counts['fenced']+=1
                    else:live[uid]=(n+1,j)
            decode_prefix.append(decoder)
        Continuation274.require(not live and not unfinished and counts['fenced']==164 and peak<=1,'ambiguous continuation ownership')
        table=[]
        for uid,r in ids.items():
            steps=edges['Q',uid];ii=[j for j,k in steps]
            multi=len(ii)>1;residual=sum(e not in values for e in steps)
            between=[decode_prefix[y]-decode_prefix[x+1] for x,y in zip(ii,ii[1:])]
            demand=[active[x]+len(ends[x])>0 for x in ii[:-1]]
            waits=sum(demand)
            signals=sum(n>0 and wanted for n,wanted in zip(between,demand,strict=True))
            if multi:
                counts['fragmented']+=1;counts['inter_slice']+=len(ii)-1
                counts['decode_due']+=waits;counts['decode_between_when_due']+=signals
            zero=[values[e] for e in steps if e in values]
            counts['q_pieces']+=len(ii);counts['q_unknown']+=residual
            counts['q_inferred_over64']+=sum(n>64 for n in zero)
            counts['strict']+=all(Continuation274.halves(r))
            table.append(dict(section=section,arm=arm,id=uid,slices=len(ii),unresolved_slices=residual,
                    effective_tokens=total['Q',uid],first_idx=ii[0],final_idx=ii[-1],
                    first_active=active[ii[0]],observed_tx_continuing=int(any(seq[0][0]<ii[0]<=seq[-1][0] for (k,_),seq in edges.items() if k=='C')),
                    inferred_lengths='|'.join(str(values.get(e,'?')) for e in steps),
                    between_ms=round((b[ii[-1]][5]-b[ii[0]][2])/1e6,5),decode_due=waits,
                    intervals_with_decode=signals,strict=int(all(Continuation274.halves(r)))))
        result=dict(section=section,arm=arm,**counts,peak_incomplete_Q=peak,query_tokens=sum(total['Q',u] for u in ids),
                    commit_tokens=sum(total['C',u] for u in z['tx']),commit_pieces=sum(len(edges['C',u]) for u in z['tx']),
                    commit_graph_batches=sum(1 for v in p.values() if set(v['roles'])=={'C'} and v['gear']),
                    all_unknown_edges=unknown,raw_candidates=len(z['choices']),query_native_offsets_observed=False,
                    raw_events_sha256=Continuation274.sha(d/m/'events.jsonl'),batch_sha256=Continuation274.sha(d/(m+'.batch.json')))
        return result,table,ids



    @staticmethod
    def run():
        Continuation274.require(__debug__,'assertions required')
        details=[];arms=[];pairs=[];seen={};all_ids={};routes={}
        for section,name in [('268','wakeup268'),('271','chunk271e')]:
            for m,a in zip(Continuation274.MODES,Continuation274.ARMS,strict=True):
                r,table,ids=Continuation274.armrun(section,Continuation274.LAB/'results'/name/'trial',m,a)
                arms.append(r);details.extend(table)
                all_ids[section,a]=ids;routes[section,a]={t['id']:t['slices'] for t in table}
                if section=='268':seen[a]=ids;continue
                base=seen[a];Continuation274.require(base.keys()==ids.keys(),'paired keys')
                same=[k for k in base if base[k]['prompt_sha256']==ids[k]['prompt_sha256']]
                changed=[k for k in same if base[k]['output_sha256']!=ids[k]['output_sha256']]
                pairs.append(dict(arm=a,n=len(ids),equal_prompt=len(same),equal_both=len(same)-len(changed),
                    same_prompt_output_diff=len(changed),changed_first_turn=sum(ids[k]['turn']==0 for k in changed),
                    first_turn_n=sum(x['turn']==0 for x in ids.values()),
                    same_prompt_cache_delta=sum(ids[k]['cached_tokens']-base[k]['cached_tokens'] for k in same)))
        repeat=[]
        tests=[((s,x),(s,y)) for s in ('268','271') for x,y in [('A1','A2'),('B1','B2')]]
        tests.extend([(('268',a),('271',a)) for a in Continuation274.ARMS])
        for l,r in tests:
            x=all_ids[l];y=all_ids[r];Continuation274.require(x.keys()==y.keys(),'repeat matching')
            for scope in ('first','all'):
                eq=[k for k in x if (scope!='first' or x[k]['turn']==0) and x[k]['prompt_sha256']==y[k]['prompt_sha256']]
                if scope=='first':Continuation274.require(len(eq)==40,'first prompt drift')
                for mode in ('all','neither_split','either_split','both_split'):
                    def include(k):
                        a,b=routes[l][k]>1,routes[r][k]>1
                        return {'all':True,'neither_split':not a and not b,'either_split':a or b,'both_split':a and b}[mode]
                    sub=[k for k in eq if include(k)]
                    if not sub:continue
                    diff=[k for k in sub if x[k]['output_sha256']!=y[k]['output_sha256']]
                    repeat.append(dict(left='/'.join(l),right='/'.join(r),scope=scope,subset=mode,equal_prompt=len(sub),
                            different_output=len(diff),equal_output=len(sub)-len(diff),different_length=sum(x[k]['output_tokens']!=y[k]['output_tokens'] for k in diff)))
        Continuation274.save(Continuation274.OUT/'repeatability.csv',repeat)
        result=dict(arms=arms,pairs=pairs,causal_comparison=False,
                    first_repeat=[v for v in repeat if v['left'][:3]==v['right'][:3] and v['scope']=='first' and v['subset']=='all'],
                    scope='TP1 lane membership + aggregate conservation, no direct native per-slice offsets')
        Continuation274.save(Continuation274.OUT/'reconstruction.json',result);Continuation274.save(Continuation274.OUT/'request_pieces.csv',details);Continuation274.save(Continuation274.OUT/'equivalence.csv',pairs)
        return result


if __name__=='__main__':
    r=Continuation274.run()
    for a in r['arms']:print({k:v for k,v in a.items() if 'sha256' not in k})
    print(r['pairs'])
