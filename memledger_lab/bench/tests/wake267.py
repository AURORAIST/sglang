"""Observed recovery opportunities on fixed recordings. This is a shadow notification, not an SLO prediction."""
from split267 import Split267
K = Split267.K
PHASES = Split267.PHASES
analyze = Split267.analyze
attach_rows = Split267.attach_rows
intersect = Split267.intersect
occupancy = Split267.occupancy
partition = Split267.partition
q = Split267.q
class Wake267:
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
    def wake_plan(windows,notices):
        active={};selected=set();log=[]
        events=[(lo,1,k,i,hi) for k,i,lo,hi in windows]+[(hi,0,k,i,hi) for k,i,lo,hi in windows]
        events.extend((tm,2,k,0,tm) for tm,k in notices)
        for t,kind,k,i,end in sorted(events):
            if kind==0:active.pop((k,i),None)
            elif kind==1:
                assert end>t
                if k not in selected:active[k,i]=(t,end)
            else:
                choices=[(u,r,m,v) for (r,m),(u,v) in active.items() if r!=k and r not in selected and u<t<v]
                if not choices:continue
                start,target,index,until=min(choices)
                selected.add(target)
                log.append((k,target,index,start,t,until,len(choices)))
                active.pop((target,index))
        return log

    @staticmethod
    def study(tag,out,arms):
        d,_=loc(tag);cases=[];totals=[]
        for mode,a in zip(MODES,ARMS):
            if a not in arms:continue
            z=rd(d/(mode+'.batch.json'));c=rd(d/(mode+'.client.json'));xs=Wake267.attach_rows(fetch(d/mode),z)
            dual=Wake267.occupancy(z)
            windows=[];notices=[];retry=0;rejected=set();all_gap=0;notfull=0
            for k,x in z['tx'].items():
                y=c['tx'][k]
                assert x['retired'] and x['publish'][1]<=y['publish'][1]
                notices.append((y['publish'][1],k))
                attempts=[(s,h,v) for t,act,s,h,v in c['attempts'] if t==k and act=='begin']
                assert attempts[-1][2]==200
                for i,((lo,hi,code),(nxt,_,_)) in enumerate(zip(attempts,attempts[1:]),1):
                    assert code==429 and hi<=nxt
                    retry+=1;rejected.add(k);all_gap+=nxt-hi
                    notfull+=nxt-hi-sum(Wake267.intersect(hi,nxt,u,v) for u,v in dual)
                    if hi<nxt:windows.append((k,i,hi,nxt))
            matches=Wake267.wake_plan(windows,notices);lost=0;open_time=0
            for holder,k,idx,start,when,end,cnt in matches:
                open_ns=end-when-sum(Wake267.intersect(when,end,u,v) for u,v in dual)
                assert 0<=open_ns<=end-when
                lost+=end-when;open_time+=open_ns
                cases.append(dict(section=tag,arm=a,id=ident(xs[k]),tenant=xs[k]['tenant'],turn=xs[k]['turn'],rejection=idx,
                      published_by=ident(xs[holder]),other_tenant=xs[holder]['tenant'],waiting=cnt,receipt_after_429=(when-start)/1e6,
                      to_next_attempt=(end-when)/1e6,open_part=open_ns/1e6))
            totals.append(dict(section=tag,arm=a,rejected=len(rejected),retries=retry,retry_windows_ms=all_gap/1e6,open_ms=notfull/1e6,
                wake_count=len(matches),to_next_attempt=lost/1e6,open_part=open_time/1e6))
            print(tag,a,*(round(w,2) if isinstance(w,float) else w for w in list(totals[-1].values())[2:]))
        return cases,totals

    @staticmethod
    def main():
        _,o=loc('267');cases=[];totals=[]
        for tag,arms in [('266',ARMS),('267',('A1','A2'))]:
            x,y=Wake267.study(tag,o,arms);cases+=x;totals+=y
        save(o/'retry_wakes.csv',cases);save(o/'retry_wake_summary.csv',totals)

if __name__=='__main__':Wake267.main()
