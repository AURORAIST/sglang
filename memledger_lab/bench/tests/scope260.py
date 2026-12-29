"""Disjoint failure sets and per-chain timing from real arrivals. No GPU predictions."""
from pathlib import Path
from statistics import median,mean
from collections import Counter,defaultdict
from evidence252 import Evidence252
load = Evidence252.load
ROOT = Evidence252.ROOT
from joined257 import Joined257
fetch = Joined257.fetch
from analyze260 import Analyze260
q = Analyze260.q
save = Analyze260.save
by = Analyze260.by
from study260 import Study260
MODES = Study260.MODES
import sys
lab=ROOT/'memledger_lab'
out=ROOT/'docs/research'
class Scope260:
    Analyze260 = Analyze260
    Evidence252 = Evidence252
    Joined257 = Joined257
    Study260 = Study260
    Counter = Counter
    MODES = MODES
    Path = Path
    ROOT = ROOT
    by = by
    defaultdict = defaultdict
    fetch = fetch
    lab = lab
    load = load
    mean = mean
    median = median
    out = out
    q = q
    save = save
    sys = sys

    @staticmethod
    def analyze(label,rows,ft,gt):
        r=[x for x in rows if x['op']=='query']
        tests=Scope260.Counter()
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
                violations_median=Scope260.median(distances) if distances else None)

    @staticmethod
    def chains(label,rows):
        """Only one adjacent dependency, hold later service times fixed. No scheduler feedback."""
        groups=Scope260.defaultdict(list)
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
        return dict(arm=label,n=len(allq),with_successor=len(opp),post_sum_ms=sum(allq),post_p99=Scope260.q(allq),
            can_advance=sum(v>0 for v in opp),can_advance80=sum(v>80 for v in opp),
            next_query=len(qnext),query_advance=sum(v>0 for v in qnext),query_upper_sum_ms=sum(qnext),
            next_commit=len(cnext),commit_advance=sum(v>0 for v in cnext),commit_upper_sum_ms=sum(cnext),
            opportunity_sum_ms=sum(opp),opportunity_p99=Scope260.q(opp))

    @staticmethod
    def main():
        day,_=Scope260.load();d=Scope260.lab/'results/target259/trial';p=Scope260.lab/'results/release260/paired/trial'
        sets={'day_tp2':day}
        for m in ('natural_poll','natural_target'):sets[m]=Scope260.fetch(d/m)
        for m in Scope260.MODES:
            if (p/(m+'.warnings')).exists():sets[m]=Scope260.fetch(p/m)
        dest=Scope260.out/'260-lease-fence';dest.mkdir(parents=True,exist_ok=True)
        a=[Scope260.analyze(k,r,t,g) for k,r in sets.items() for t,g in [(120,55),(500,350)]]
        b=[Scope260.chains(k,r) for k,r in sets.items()]
        Scope260.save(dest/'coverage.csv',a)
        Scope260.save(dest/'chains.csv',b)
        for z in a[:2]:print(z)
        print(b[0])
        print('arms',list(sets))

if __name__=='__main__':Scope260.main()
