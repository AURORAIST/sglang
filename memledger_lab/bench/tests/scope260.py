"""Disjoint failure sets and per-chain timing from real arrivals. No GPU predictions."""
from pathlib import Path
from statistics import median,mean
from collections import Counter,defaultdict
from evidence252 import load,ROOT
from joined257 import fetch
from analyze260 import q,save,by
from study260 import MODES
import sys
lab=ROOT/'memledger_lab'
out=ROOT/'docs/research'
def analyze(label,rows,ft,gt):
    r=[x for x in rows if x['op']=='query']
    tests=Counter()
    distances=[]
    excess=[];tail=[]
    for x in r:
        assert not x['coalesced'] and x['output_tokens']==len(x['gaps_ms'])+1
        gaps=x['gaps_ms']
        first=x['first_token_ms']-x['start_ms']
        f=first>ft
        n=sum(g>gt for g in gaps[:-1]);last=bool(gaps and gaps[-1]>gt)
        tests['first_bad']+=f
        tests['joint']+=not(f or n or last)
        tests['first_only']+=f and not(n or last)
        tests['first_and_gap']+=f and (n>0 or last)
        tests['mid_any']+=n>0
        tests['last_only_gap']+=last and not n
        tests['last_only_rescue']+=last and not n and not f
        tests['mid_and_first_ok']+=n>0 and not f
        tests['only_one_bad']+=(n+int(last)==1) and not f
        tests['first_ok_multi_mid']+=n>=2 and not f
        tests['only_post_rescue']+=0
        if not f and (n or last):
            distances.append(n+int(last))
        excess.extend(max(g-gt,0) for g in gaps[:-1])
        tail.append(max(gaps[-1]-gt,0) if gaps else 0)
    assert sum(tests[k] for k in ['joint','first_only','first_and_gap','last_only_rescue','mid_and_first_ok'])==len(r)
    return dict(arm=label,ft=ft,gap=gt,n=len(r),**tests,mid_excess_ms=sum(excess),tail_excess_ms=sum(tail),
            violations_median=median(distances) if distances else None)
def chains(label,rows):
    """Only one adjacent dependency, hold later service times fixed. No scheduler feedback."""
    groups=defaultdict(list)
    for x in rows:groups[x['session_key']].append(x)
    opp=[];allq=[];qnext=[];cnext=[];blocks=[]
    for group in groups.values():
        group.sort(key=lambda x:x['start_ms'])
        for i,x in enumerate(group):
            if x['op']!='query':continue
            start=x['first_token_ms']+sum(x['gaps_ms'])
            post=x['end_ms']-start
            assert post>=-0.05
            allq.append(post)
            if i+1==len(group):continue
            y=group[i+1]
            assert y['start_ms']>=x['end_ms']-.1
            # A revisit timer starts when the predecessor ends; ordinary absolute due times do not.
            due=y['at_ms'];rv=y.get('revisit_ms') or 0
            waiting=max(x['end_ms']+rv-due,0)
            candidate=min(waiting,max(post,0))
            opp.append(candidate)
            (qnext if y['op']=='query' else cnext).append(candidate)
            if candidate>0:blocks.append(post)
    return dict(arm=label,n=len(allq),with_successor=len(opp),post_sum_ms=sum(allq),post_p99=q(allq),
        can_advance=sum(v>0 for v in opp),can_advance80=sum(v>80 for v in opp),
        next_query=len(qnext),query_advance=sum(v>0 for v in qnext),query_upper_sum_ms=sum(qnext),
        next_commit=len(cnext),commit_advance=sum(v>0 for v in cnext),commit_upper_sum_ms=sum(cnext),
        opportunity_sum_ms=sum(opp),opportunity_p99=q(opp))
def main():
    day,_=load();d=lab/'results/target259/trial';p=lab/'results/release260/paired/trial'
    sets={'day_tp2':day}
    for m in ('natural_poll','natural_target'):sets[m]=fetch(d/m)
    for m in MODES:
        if (p/(m+'.warnings')).exists():sets[m]=fetch(p/m)
    dest=out/'260-lease-fence';dest.mkdir(parents=True,exist_ok=True)
    a=[analyze(k,r,t,g) for k,r in sets.items() for t,g in [(120,55),(500,350)]]
    b=[chains(k,r) for k,r in sets.items()]
    save(dest/'coverage.csv',a)
    save(dest/'chains.csv',b)
    for z in a[:2]:print(z)
    print(b[0])
    print('arms',list(sets))
if __name__=='__main__':main()
