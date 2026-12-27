"""Validate each serial session and separate delay already present at arrival from local work."""
from fair265 import *
from ledger265 import q
def parts(plan,start,end,prev_end):
    assert plan<=start+.03 and start<=end and (prev_end is None or prev_end<=start+.03)
    carry=0 if prev_end is None else max(prev_end-plan,0)
    return carry,start-plan-carry,end-start
def main(tag):
    d,o=loc(tag);all_rows=[];front=[];raw={}
    for mode,a in zip(MODES,ARMS):
        tab0=fetch(d/mode);raw[a]={}
        cs={x['id']:x for x in tab(o,'commits') if x['arm']==a}
        qs={x['id']:x for x in tab(o,'paths') if x['arm']==a and x['section']==tag}
        for sess,rs in sorted(group(tab0,lambda r:r['session_key']).items()):
            last=None
            for r in sorted(rs,key=lambda r:(r['turn'],r['op']=='commit')):
                code=r['op'][0];h=ident(r)
                prior,dispatch,work=parts(r['at_ms'],r['start_ms'],r['end_ms'],last['end_ms'] if last else None)
                assert abs(behind(r)-prior-dispatch-work)<1e-4 and abs(r['duration_ms']-work)<.01
                src=qs[h] if code=='q' else cs[h]
                x=dict(arm=a,op=code,id=h,tenant=r['tenant'],turn=r['turn'],at=r['at_ms'],start=r['start_ms'],end=r['end_ms'],
                    previous=ident(last) if last else '',previous_op=last['op'][0] if last else '',prior=prior,dispatch=dispatch,
                    own=work,planned=behind(r),tokens=src['live' if code=='q' else 'tokens'],gear=src.get('gear',''),
                    wait=src['waiting' if code=='q' else 'first_wait'],run=src['forward' if code=='q' else 'own_run'],
                    begin=src.get('begin',''),segments=src.get('segments',''),in_full=src.get('full',''),
                    foreign=src.get('foreign_commit',''),between=src.get('between',''),other_query=src.get('other_query',''),
                    decode=src.get('decode',''),out=src.get('out',''),batch=src.get('batch',''))
                assert (code,h) not in raw[a]
                raw[a][code,h]=x;all_rows.append(x);last=r
        assert len(raw[a])==228
        for code in ('q','c'):
            for k in ('own','planned'):
                top=sorted([r for r in raw[a].values() if r['op']==code],key=lambda r:r[k],reverse=True)
                for frac in ([.99] if code=='q' else [.95,.99]):
                    point=q([r[k] for r in top],frac)
                    x=next(r for r in top if r[k]==point)
                    front.append(dict(view=k,pct=round(frac*100),**x))
                    print(a,code,k,round(frac*100),x['tenant'],x['turn'],'prior own plan',*(round(x[f],1) for f in ('prior','own','planned')))
    save(o/'chains.csv',all_rows);save(o/'tail_points.csv',front)
    for pair,i,j in PAIRS:
        assert raw[i].keys()==raw[j].keys()
        for k,x in raw[i].items():
            y=raw[j][k]
            assert (x['at'],x['previous'],x['previous_op'])==(y['at'],y['previous'],y['previous_op'])
            dt=lambda f:y[f]-x[f]
            assert abs(dt('planned')-dt('prior')-dt('own')-dt('dispatch'))<1e-4
    for code in ('q','c'):
        frontier=sorted([k for k in raw['A1'] if k[0]==code],key=lambda k:min(raw[a][k]['planned'] for a in ('B1','B2'))-max(raw[a][k]['planned'] for a in ('A1','A2')),reverse=True)
        for k in frontier[:3]:
            print(code,'repeat penalty',k[1],raw['A1'][k]['tenant'],raw['A1'][k]['turn'],[(a,round(raw[a][k]['prior']),round(raw[a][k]['own']),round(raw[a][k]['planned'])) for a in ARMS])
if __name__=='__main__':
    for tag in sys.argv[1:]:main(tag)
