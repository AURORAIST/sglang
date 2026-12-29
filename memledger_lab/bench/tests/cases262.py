"""Invocation-matched failures. Aligned commit windows are observations, not causal costs."""
from collections import Counter,defaultdict
from statistics import median
from analyze262 import Analyze262
d = Analyze262.d
dest = Analyze262.dest
names = Analyze262.names
save = Analyze262.save
rd = Analyze262.rd
fetch = Analyze262.fetch
by = Analyze262.by
key = Analyze262.key
rate = Analyze262.rate
joint = Analyze262.joint
timelines = Analyze262.timelines
one = Analyze262.one
class Cases262:
    Analyze262 = Analyze262
    Counter = Counter
    by = by
    d = d
    defaultdict = defaultdict
    dest = dest
    fetch = fetch
    joint = joint
    key = key
    median = median
    names = names
    one = one
    rate = rate
    rd = rd
    save = save
    timelines = timelines

    @staticmethod
    def audit(name):
        data=Cases262.rd(Cases262.d/(name+'.batch.json'))
        client=Cases262.rd(Cases262.d/(name+'.client.json'))
        rows=Cases262.fetch(Cases262.d/name)
        axis,batch=Cases262.timelines(data)
        q=Cases262.by(rows);paired={};offsets=[]
        lanes=Cases262.defaultdict(list)
        for r in q.values():lanes[Cases262.key(r['session'])].append(r)
        for lane,rs in lanes.items():
            for rid,r in zip(client['lanes'][lane],sorted(rs,key=lambda r:r['start_ms']),strict=True):
                paired[r['session_key'],r['turn']]=rid
                offsets.append(client['times'][rid][0]/1e6-r['first_token_ms'])
        offset=Cases262.median(offsets)
        assert max(abs(x-offset) for x in offsets)<2
        def abs_ns(x):return round((offset+x)*1e6)
        yes=[i for i,w,n,k,c,f in data['choices'] if f]
        assert len(set(yes))==len(yes)
        extra=sum(batch[i]['total_ms'] for i in yes)
        print(name,'n',len(yes),'yield service ms',round(extra,4),'offset err',max(abs(x-offset) for x in offsets))
        queries={}
        for k,r in q.items():
            ts=client['times'][paired[k]]
            bad=[i for i,v in enumerate(r['gaps_ms']) if v>55]
            loc='none'
            if bad:
                i=bad[0]
                loc=Cases262.one(axis,ts[i],ts[i+1])[2]
            f=r['first_token_ms']-r['start_ms']
            g=max(r['gaps_ms'])
            queries[k]=dict(ttft=f,maxgap=g,last=r['gaps_ms'][-1],duration=r['duration_ms'],gap55=len(bad),first_bad=loc,
               strict=Cases262.rate(r),diagnostic=Cases262.joint(r),strict_reason='both' if f>120 and g>55 else 'first' if f>120 else 'gap' if g>55 else 'pass')
        commits={}
        for r in rows:
            if r['op']!='commit':continue
            k=(r['session_key'],r['turn'])
            u,v=abs_ns(r['start_ms']),abs_ns(r['end_ms'])
            t=Cases262.Counter();counts=Cases262.Counter()
            for a,b,op,i in axis.cut(u,v):
                t[op]+=(b-a)/1e6
                if op in ('query','mixed','commit','decode'):counts[op]+=1
                if i in yes and op=='decode':t['yield_decode']+=(b-a)/1e6
            x=dict(duration=r['duration_ms'],start=r['start_ms'],length=r['input_tokens'],prefills=r['prefills'])
            for field in ('commit','query','mixed','decode','yield_decode','input','select'):
                x[field+'_ms']=t[field]
            for field in ('commit','query','mixed','decode'):x[field+'_batches']=counts[field]
            commits[k]=x
        return q,queries,commits

    @staticmethod
    def group(x,k):return Cases262.key(k[0]+'#'+str(k[1]))[:12]

    @staticmethod
    def main():
        x,a,u=Cases262.audit(Cases262.names[0]);y,b,v=Cases262.audit(Cases262.names[1]);assert x.keys()==y.keys() and u.keys()==v.keys()
        events=[]
        for k in x:
            if all(a[k][m]==b[k][m] for m in ['strict','diagnostic']):continue
            for m,h in [('reference',a),('interleave',b)]:
                events.append(dict(lane=Cases262.group(x,k),tenant=x[k]['tenant'],turn=k[1],arm=m,
                    same_content=all(x[k][s]==y[k][s] for s in ('prompt_sha256','output_sha256')),**h[k]))
        if events:Cases262.save(Cases262.dest/'changed.csv',events)
        for r in events:print(r)
        commits=[]; order=sorted(u)
        scores={}
        for tag,vals in [('reference',u),('interleave',v)]:
            ids=sorted(order,key=lambda k:vals[k]['duration'],reverse=True)
            scores[tag]={k:i+1 for i,k in enumerate(ids)}
        for k in order:
            for tag,vals in [('reference',u),('interleave',v)]:
                rec=dict(lane=Cases262.group(x,k),arm=tag,rank=scores[tag][k],**vals[k])
                if min(scores[m][k] for m in scores)==1:print('P99',rec)
                commits.append(rec)
        Cases262.save(Cases262.dest/'commits.csv',commits)
        diffs=[v[k]['duration']-u[k]['duration'] for k in u]
        print('commit greedy change',len(u),sum(x<0 for x in diffs),sum(x>0 for x in diffs),round(Cases262.median(diffs),3),round(sum(diffs),3))

if __name__=='__main__':Cases262.main()
