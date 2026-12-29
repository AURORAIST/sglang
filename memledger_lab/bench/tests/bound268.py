"""Feasibility screen conditional on unchanged stream lifetimes and no buffered replies."""
from constraints268 import Constraints268
bucket = Constraints268.bucket
quadrant = Constraints268.quadrant
records = Constraints268.records
severity = Constraints268.severity
study = Constraints268.study
from bisect import bisect_right
class Bound268:
    Constraints268 = Constraints268
    bucket = bucket
    quadrant = quadrant
    records = records
    severity = severity
    study = study
    bisect_right = bisect_right

    @staticmethod
    def joint_window(release,due,run,stream_begin,stream_end,uncertainty=0):
        # Optimistic: zero result overhead and immediate execution at the sender's call.
        if due-release+2*uncertainty<run:return 'self_overrun'
        if run<=55_000_000:return 'fits_one_gap'
        if stream_begin<=release-uncertainty and stream_end>=due+uncertainty:return 'covers_budget'
        return 'unresolved'

    @staticmethod
    def main():
        d,o=loc('268');impacts=[];batches=[];summary=[]
        focus={a:{t['id'] for t in tab(o,'long_queries') if t['section']=='268' and t['arm']==a and t['only_long']=='1'} for a in ARMS}
        for mode,a in zip(MODES,ARMS):
            z=rd(d/(mode+'.batch.json'));c=rd(d/(mode+'.client.json'));rows=fetch(d/mode);qs=by(rows)
            axis,br=timelines(z);pro={v['i']:v for v in z['profile']}
            lns=defaultdict(list);offsets=[];actors={};long={}
            for j,p in pro.items():
                for k,l in zip(p['roles'],p['lanes']):
                    if k=='Q':lns[l].append(j)
            for l,rs in group(qs.values(),lambda r:key(r['session'])).items():
                for r,rid,j in zip(sorted(rs,key=lambda v:v['start_ms']),c['lanes'][l],lns[l],strict=True):
                    ts=c['times'][rid];offsets.append(ts[0]/1e6-r['first_token_ms']);actors[ident(r)]=(ts,r)
                    if pro[j]['roles']=='Q' and br[j]['tokens']>128:
                        assert j not in long and not pro[j]['gear'] and valid_length(r)==br[j]['tokens']
                        long[j]=r
            base=median(offsets);err=round(max(abs(x-base) for x in offsets)*1e6)+2
            ns=lambda t:round((t+base)*1e6)
            for j,r in long.items():
                s,e=z['batches'][j][2:4];run=e-s;release=ns(r['query_call_ms']);due=ns(r['start_ms']+120)
                assert s>=release and e<=actors[ident(r)][0][0]+err
                ev=[]
                for h,(times,v) in actors.items():
                    if h==ident(r) or times[-1]<=s or times[0]>=e:continue
                    cls=Bound268.joint_window(release,due,run,times[0],times[-1],err)
                    intervals=[(max(0,min(e,y)-max(s,x)),g,x,y) for x,y,g in zip(times[:-1],times[1:],v['gaps_ms'],strict=True) if x<e and y>s]
                    if not intervals:continue
                    n,g,t0,t1=max(intervals)
                    entire=(t0<=s and t1>=e)
                    if n>55_000_000:assert g>55-.05
                    ev.append(dict(arm=a,idx=j,owner=ident(r),peer=h,owner_tenant=r['tenant'],peer_tenant=v['tenant'],live=br[j]['tokens'],peer_turn=v['turn'],
                       run=run/1e6,slack=(due-release-run)/1e6,classify=cls,peer_prior=(release-times[0])/1e6,peer_tail=(times[-1]-due)/1e6,
                       gap=g,intersection=n/1e6,entire=int(entire),severe=int(n>55_000_000 and g>55),sole=int(h in focus[a]),
                       first_valid=int(tt(v)<=120),other=int(r['tenant']!=v['tenant'])))
                impacts.extend(ev)
                covered=[u for u in ev if u['classify']=='covers_budget' and u['other']]
                batches.append(dict(arm=a,idx=j,owner=ident(r),tenant=r['tenant'],turn=r['turn'],live=br[j]['tokens'],run=run/1e6,
                         self_overrun=int(run>due-release+2*err),deadline_slack=(due-release-run)/1e6,
                         ttft=tt(r),blocked=sum(u['severe'] and u['other'] for u in ev),covered=len(covered),
                         confirmed=sum(u['severe'] for u in covered),sole_confirmed=sum(u['severe'] and u['sole'] for u in covered)))
            bs=[v for v in batches if v['arm']==a];ii=[u for u in impacts if u['arm']==a]
            risk=[u for u in ii if u['severe'] and u['other']];both=[u for u in risk if u['classify']=='covers_budget']
            row=dict(arm=a,long=len(bs),run_above55=sum(b['run']>55 for b in bs),run_median=median(b['run'] for b in bs),
               self_overrun=sum(b['self_overrun'] for b in bs),active_peer=sum(b['covered']>0 for b in bs),
               blocked_batches=sum(b['blocked']>0 for b in bs),blocked_peers=len({u['peer'] for u in risk}),
               confirmed_batches=sum(b['confirmed']>0 for b in bs),confirmed_peers=len({u['peer'] for u in both}),
               sole_total=len(focus[a]),sole_severe=len({u['peer'] for u in risk if u['sole']}),sole_confirmed=len({u['peer'] for u in both if u['sole']}),
               entire=sum(u['entire'] for u in both),pairs=len(both))
            print('bounds',row);summary.append(row)
        save(o/'execution_windows.csv',impacts);save(o/'execution_batches.csv',batches);save(o/'execution_bounds.csv',summary)

if __name__=='__main__':Bound268.main()
