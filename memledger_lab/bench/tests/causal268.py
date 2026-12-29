"""Negative control, trace-level endpoints and cross-request attribution for release notices."""
from split267 import Split267
K = Split267.K
PHASES = Split267.PHASES
analyze = Split267.analyze
attach_rows = Split267.attach_rows
intersect = Split267.intersect
occupancy = Split267.occupancy
partition = Split267.partition
q = Split267.q
class Causal268:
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
    def classify(cut,left,right):
        if cut is None:return 'no_delivery'
        if max(left['end_ms'],right['end_ms'])<cut:return 'completed_before'
        if min(left['start_ms'],right['start_ms'])>=cut:return 'started_after'
        return 'overlap'

    @staticmethod
    def stages_by_signal(d,m):
        z=rd(d/(m+'.batch.json'));c=rd(d/(m+'.client.json'));n=rd(d/(m+'.notice.json'))
        records=fetch(d/m);query=by(records);cmap=Causal268.attach_rows(records,z)
        offsets=[]
        for lane,rs in group(query.values(),lambda v:key(v['session'])).items():
            for r,k in zip(sorted(rs,key=lambda v:v['start_ms']),c['lanes'][lane],strict=True):
                offsets.append(c['times'][k][0]/1e6-r['first_token_ms'])
        dt=median(offsets);err=max(abs(t-dt) for t in offsets)
        assert err<2
        wakes=[x for x in n['waits'] if x['woke']]
        trigger=min((x['received']/1e6-dt for x in wakes),default=None)
        return {(r['op'][0],ident(r)):r for r in records},trigger,err,{ident(cmap[x['tx']]) for x in wakes}

    @staticmethod
    def study():
        d,o=loc('268');data={a:Causal268.stages_by_signal(d,m) for a,m in zip(ARMS,MODES)}
        timing=[];changes=[];elig=[];negative=[]
        for pair,i,j in PAIRS:
            l,_,ea,_=data[i];r,cut,eb,w=data[j]
            assert l.keys()==r.keys() and len(r)==228
            for k in sorted(l):
                op,h=k;x=l[k];y=r[k];a=x['duration_ms'];b=y['duration_ms']
                assert x['at_ms']==y['at_ms']
                status=Causal268.classify(cut,x,y) if cut is None or min(abs(x['end_ms']-cut),abs(y['end_ms']-cut),abs(x['start_ms']-cut),abs(y['start_ms']-cut))>ea+eb else 'near_cut'
                same=all(x[f]==y[f] for f in (('prompt_sha256','output_sha256') if op=='q' else ('payload_sha256','published_version')))
                r0=dict(pair=pair,op=op,id=h,tenant=y['tenant'],turn=y['turn'],woken=int(h in w and op=='c'),
                    when=status,first_signal=cut,start_a=x['start_ms'],end_a=x['end_ms'],start_b=y['start_ms'],end_b=y['end_ms'],
                    delta=b-a,planned_delta=behind(y)-behind(x),same=int(same),old=int(rate(x)) if op=='q' else None,new=int(rate(y)) if op=='q' else None)
                timing.append(r0)
                if op=='q' and rate(x)!=rate(y):changes.append(r0)
            for (op,phase),sample in sorted(group([v for v in timing if v['pair']==pair],lambda x:(x['op'],x['when'])).items()):
                negative.append(dict(pair=pair,op=op,phase=phase,n=len(sample),exact=sum(v['same'] for v in sample),
                     gained=sum(v['old']==0 and v['new']==1 for v in sample),lost=sum(v['old']==1 and v['new']==0 for v in sample),
                     mean_delta=mean(v['delta'] for v in sample),plan_mean_delta=mean(v['planned_delta'] for v in sample)))
            print(pair,'first signal',cut,'woken',len(w))
            for v in negative:
                if v['pair']==pair and v['op']=='q':print(v['phase'],v['n'],v['gained'],v['lost'],round(v['mean_delta'],2))
        for x in timing:
            if x['woken']:print('observed',x['pair'],x['tenant'],x['turn'],round(x['delta'],2),round(x['planned_delta'],2))
        for n,rs in [('cutoffs',timing),('negative_control',negative),('changes_by_time',changes)]:
            if rs:save(o/(n+'.csv'),rs)

if __name__=='__main__':Causal268.study()
