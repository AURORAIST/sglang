"""Read-only release matching. Use recorded receipts, never count an opening beyond the next refill."""
from split267 import Split267
K = Split267.K
PHASES = Split267.PHASES
analyze = Split267.analyze
attach_rows = Split267.attach_rows
intersect = Split267.intersect
occupancy = Split267.occupancy
partition = Split267.partition
q = Split267.q
class Front267:
    K = K
    PHASES = PHASES
    Split267 = Split267
    analyze = analyze
    attach_rows = attach_rows
    intersect = intersect
    occupancy = occupancy
    partition = partition
    q = q

    @staticmethod
    def at_opening(t,dual):
        for a,b in dual:
            if a<=t<b:return t
            if a>t:return a
        return None

    @staticmethod
    def replay(windows,notices,dual):
        # Re-arm only on another observed 429. At most one match per receipt and retry interval.
        out=[];used=set()
        for clock,k in sorted(notices):
            open_until=Front267.at_opening(clock,dual)
            if open_until==clock:continue
            valid=[(a,r,i,b) for r,i,a,b in windows if r!=k and a<clock<b and (r,i) not in used]
            if not valid:continue
            a,r,i,b=min(valid)
            used.add((r,i))
            stop=min(b,open_until) if open_until is not None else b
            assert a<clock<stop<=b
            out.append((k,r,i,a,clock,b,stop,len(valid)))
        return out

    @staticmethod
    def evaluate(tag,out,arms):
        d,_=loc(tag);cases=[];totals=[]
        for mode,a in zip(MODES,ARMS):
            if a not in arms:continue
            z=rd(d/(mode+'.batch.json'));c=rd(d/(mode+'.client.json'))
            rows=Front267.attach_rows(fetch(d/mode),z);dual=Front267.occupancy(z)
            windows=[]
            for k in rows:
                acts=[(l,h,status) for t,act,l,h,status in c['attempts'] if t==k and act=='begin']
                assert acts[-1][2]==200
                for i,((_,lo,s),(hi,_,_)) in enumerate(zip(acts,acts[1:]),1):
                    assert s==429 and lo<hi
                    windows.append((k,i,lo,hi))
            for scope in ('worker','client'):
                notices=[]
                for k,x in z['tx'].items():
                    server=x['publish'][1];client=c['tx'][k]['publish'][1]
                    assert server<=client and x['retired']
                    notices.append((server if scope=='worker' else client,k))
                chosen=Front267.replay(windows,notices,dual)
                for k,r,i,start,ts,end,stop,n in chosen:
                    cases.append(dict(section=tag,arm=a,signal=scope,id=ident(rows[r]),tenant=rows[r]['tenant'],turn=rows[r]['turn'],retry=i,
                        source=ident(rows[k]),source_tenant=rows[k]['tenant'],waiting=n,ack_delay=(c['tx'][k]['publish'][1]-z['tx'][k]['publish'][1])/1e6,
                        until_retry=(end-ts)/1e6,continuous_open=(stop-ts)/1e6,refilled_early=int(stop<end)))
                totals.append(dict(section=tag,arm=a,signal=scope,retries=len(windows),matches=len(chosen),
                   unique_transactions=len({r[1] for r in chosen}),refilled=sum(r[6]<r[5] for r in chosen),open_ms=sum(r[6]-r[4] for r in chosen)/1e6))
                print('shadow',tag,a,scope,len(chosen),round(totals[-1]['open_ms'],2))
        return cases,totals

    @staticmethod
    def main():
        _,o=loc('267');rs=[];ss=[]
        for tag,arms in [('266',ARMS),('267',('A1','A2'))]:
            r,s=Front267.evaluate(tag,o,arms);rs+=r;ss+=s
        save(o/'release_cases.csv',rs);save(o/'release_totals.csv',ss)

if __name__=='__main__':Front267.main()
