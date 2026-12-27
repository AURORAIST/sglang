"""Attribute two-slot pressure to the exact pair of active transactions. No tenant charges."""
from fair265 import *
from itertools import combinations
def overlap(a,b,c,d):return max(0,min(b,d)-max(a,c))
def slices(lo,hi,x):
    start=x['ready'];q=x['queue'];jobs=x['jobs'];stop=x['publish']
    assert start<=lo<hi<=stop and start<=q<=jobs[0][0] and jobs[-1][1]<=stop
    wait=overlap(lo,hi,q,jobs[0][0]);compute=sum(overlap(lo,hi,s,t) for s,t in jobs)
    phase=dict(prepare=overlap(lo,hi,start,q),wait=wait,run=compute,
               between=overlap(lo,hi,jobs[0][0],jobs[-1][1])-compute,
               publish=overlap(lo,hi,jobs[-1][1],stop))
    assert min(phase.values())>=0 and sum(phase.values())==hi-lo
    return {k:t/1e6 for k,t in phase.items()}
def joint(lo,hi,a,b):
    lo=max(lo,a['ready'],b['ready']);hi=min(hi,a['publish'],b['publish'])
    if lo>=hi:return None
    return lo,hi,slices(lo,hi,a),slices(lo,hi,b)
def main(tag):
    d,o=loc(tag);rows=[];audit=[];actual=tab(o,'commits')
    for mode,arm in zip(MODES,ARMS):
        z=rd(d/(mode+'.batch.json'));c=rd(d/(mode+'.client.json'));events=fetch(d/mode)
        gs=group([v for v in events if v['op']=='commit'],lambda r:key(r['session']))
        ts=group(z['tx'].items(),lambda t:t[1]['lane'])
        assert gs.keys()==ts.keys()
        runs=defaultdict(list)
        for p in z['profile']:
            for k in p['owners']:
                if k:runs[k].append(tuple(z['batches'][p['i']][2:4]))
        spans=[]
        for lane,rs in gs.items():
            for r,(k,x) in zip(sorted(rs,key=lambda r:r['start_ms']),sorted(ts[lane],key=lambda t:t[1]['begin'][0]),strict=True):
                assert r['input_tokens']==x['tokens'] and x['retired'] and c['tx'][k]['lane']==lane
                spans.append(dict(tenant=r['tenant'],turn=r['turn'],id=ident(r),tokens=x['tokens'],requested=c['tx'][k]['begin'][0],
                    admitted=x['begin'][0],ready=x['begin'][1],queue=x['enqueue'][1],publish=x['publish'][1],jobs=sorted(runs[k])))
        refs={u['id']:u for u in actual if u['arm']==arm}
        for v in spans:
            seen=0
            for a,b in combinations(spans,2):
                if v is a or v is b:continue
                hit=joint(v['requested'],v['admitted'],a,b)
                if not hit:continue
                l,h,p1,p2=hit
                x=dict(arm=arm,id=v['id'],tenant=v['tenant'],turn=v['turn'],overlap=(h-l)/1e6,
                       entry=(l-v['requested'])/1e6,exit=(h-v['requested'])/1e6)
                for k,r,parts in [('a',a,p1),('b',b,p2)]:
                    for f in ('tenant','turn','id','tokens'):x[k+'_'+f]=r[f]
                    for f,dt in parts.items():x[k+'_'+f]=dt
                rows.append(x);seen+=h-l
            assert abs(seen/1e6-float(refs[v['id']]['full']))<.000011
            audit.append(dict(arm=arm,id=v['id'],tenant=v['tenant'],turn=v['turn'],to_admit=(v['admitted']-v['requested'])/1e6,
                  double=seen/1e6,residual=(v['admitted']-v['requested']-seen)/1e6,
                  tries_429=refs[v['id']]['begin_429']))
        sub=[x for x in rows if x['arm']==arm]
        print(arm,'windows',len(sub),'total',round(sum(x['overlap'] for x in sub),2),'blocked',len(set(x['id'] for x in sub)))
        for w in sorted(sub,key=lambda r:-r['overlap'])[:4]:
            print(w['tenant'],w['turn'],round(w['overlap'],2),*(str(w[k+'_tenant'])+' '+str(w[k+'_turn'])+' '+str([round(w[k+'_'+f]) for f in ('prepare','wait','run','between','publish')]) for k in ('a','b')))
    save(o/'slot_pairs.csv',rows);save(o/'slot_wait.csv',audit)
if __name__=='__main__':
    for tag in sys.argv[1:]:main(tag)
