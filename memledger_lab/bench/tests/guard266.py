"""Offline Pareto screen for agenda changes. No inference against unobserved alternatives."""
from fair265 import *
from math import isfinite
def direction(ref,candidate):
    if not ref or not candidate or any(type(v) not in (int,float) or not isfinite(v) or v<0 for v in (*ref,*candidate)):
        return 'unknown'
    if min(candidate)>max(ref):return 'worse'
    if max(candidate)<min(ref):return 'better'
    return 'overlap'
def screen(labels):
    if not all(k in labels for k in ('own','planned','prior')) or any(v not in ('worse','better','overlap') for v in labels.values()):
        return 'unverified'
    if labels['own']=='better' and labels['planned']=='worse':
        return 'inherited_reversal' if labels['prior']=='worse' else 'other_reversal'
    if any(v=='worse' for v in labels.values()):return 'hold'
    return 'no_separation'
def audit(tag):
    _,o=loc(tag);rows=tab(o,'chains');closures=[];summary=[]
    exact={(r['op'],r['id']):int(r['exact']) for r in tab(o,'envelopes') if r['metric']=='finish'}
    ss={(r['arm'],r['id']):r for r in tab(o,'queries')}
    cc={(r['arm'],r['id']):r for r in tab(o,'commits')}
    for (op,h),rs in sorted(group(rows,lambda r:(r['op'],r['id'])).items()):
        assert len(rs)==4 and set(r['arm'] for r in rs)==set(ARMS)
        data={}
        for r in rs:
            a=r['arm'];d=data[a]={k:float(r[k]) for k in ['own','prior','planned']}
            if op=='q':
                x=ss[a,h]
                d.update(first=float(x['ttft']),gap=float(x['maxgap']),violation=int(x['strict'] not in ('True','1')))
                assert d['violation']==int(d['first']>120 or d['gap']>55)
            else:
                x=cc[a,h]
                d.update(first_wait=float(x['first_wait']),full=float(x['full']),held=float(x['held']))
        for pair,ref,alt in [('AB',['A1'],['B1']),('BA',['A2'],['B2']),('ranges',['A1','A2'],['B1','B2'])]:
            def values(arms,k):return [data[a][k] for a in arms]
            labels={k:direction(values(ref,k),values(alt,k)) for k in data['A1']}
            row=dict(scope=pair,op=op,id=h,tenant=rs[0]['tenant'],turn=rs[0]['turn'],exact=exact[op,h],
                verdict=screen(labels),worse='|'.join(k for k,v in labels.items() if v=='worse'),own=labels['own'],prior=labels['prior'],planned=labels['planned'])
            for k in ('own','prior','planned'):
                row[k+'_min_delta']=min(values(alt,k))-max(values(ref,k))
                row[k+'_max_delta']=max(values(alt,k))-min(values(ref,k))
            closures.append(row)
    for (scope,op),rs in sorted(group(closures,lambda x:(x['scope'],x['op'])).items()):
        assert len(rs)==(164 if op=='q' else 64)
        reversals=[r for r in rs if r['verdict']=='inherited_reversal']
        summary.append(dict(scope=scope,op=op,n=len(rs),prior_up=sum(x['prior']=='worse' for x in rs),
            own_down=sum(x['own']=='better' for x in rs),planned_up=sum(x['planned']=='worse' for x in rs),
            inherited_reversal=len(reversals),same_content_reversal=sum(x['exact'] for x in reversals),
            other_reversal=sum(x['verdict']=='other_reversal' for x in rs),unverified=sum(x['verdict']=='unverified' for x in rs)))
        print(summary[-1])
        if scope=='ranges':
            for r in reversals:print(op,r['tenant'],r['turn'],r['exact'],round(r['own_max_delta'],1),round(r['prior_min_delta'],1),round(r['planned_min_delta'],1))
    save(o/'chain_review.csv',closures);save(o/'chain_summary.csv',summary)
if __name__=='__main__':
    for tag in sys.argv[1:]:audit(tag)
