"""Session-level priorities on the shared trace. Per-run eligible counts are observations, not predicted rescues."""
from constraints268 import Constraints268
bucket = Constraints268.bucket
quadrant = Constraints268.quadrant
records = Constraints268.records
severity = Constraints268.severity
study = Constraints268.study
class Synth268:
    Constraints268 = Constraints268
    bucket = bucket
    quadrant = quadrant
    records = records
    severity = severity
    study = study

    @staticmethod
    def scope_table():
        _,o=loc('268');req=tab(o,'constraints_queries');x=tab(o,'constraints_stability');profiles=tab(o,'constraints_profiles')
        cross=tab(o,'long_cross');detail=tab(o,'long_queries');hist=tab(o,'long_summary')
        tt=tab(o,'constraints_tenants');stable={r['tenant'] for r in tt if int(r['zero_all'])}
        anchors={r['id'] for r in cross if int(r['always_long_only'])}
        qp={(r['arm'],r['id']):r for r in detail if r['section']=='268'}
        ps=tab(o,'notify_comparison');r8={r['id']:r for r in cross}
        assert len(r8)==len(x)==164 and len(req)==656
        half=[];review=[];blocks=[]
        for arm in ARMS:
            for scope,subset in [('all',req),('zero_all',[r for r in req if r['tenant'] in stable])]:
                rows=[r for r in subset if r['arm']==arm]
                pure=[r for r in rows if r['quadrant']=='gap_only' and r['all_gaps']=='query_single_long']
                assert all((r['arm'],r['id']) in qp for r in pure)
                first=[r for r in rows if r['quadrant']=='first_only']
                joint=[r for r in rows if r['quadrant']=='both']
                overlap=sum('query_single_long' in r['patterns'] for r in rows)
                res=dict(arm=arm,cohort=scope,n=len(rows),tenants=len({r['tenant'] for r in rows}),pass_n=sum(r['quadrant']=='pass' for r in rows),
                   first_only=len(first),both=len(joint),any_gap=sum(float(r['peak'])>55 for r in rows),
                   long_any=overlap,only_long=len(pure),long_tenants=len({r['tenant'] for r in pure}),only_commit=sum(r['quadrant']=='gap_only' and r['all_gaps']=='commit_graph' for r in rows),
                   at_most_256=sum(float(qp[arm,r['id']]['max_tokens'])<=256 for r in pure))
                assert res['pass_n']+len(first)+res['any_gap']==len(rows)
                half.append(res)
                print('cohort',arm,scope,*list(res.values())[2:])
        for r in x:
            h=r['id'];u=r8[h];k=r['tenant'];p=[z for z in req if z['id']==h]
            assert len(p)==4
            if h in anchors:issue='long_query'
            elif int(r['first_all']) and int(r['gap_all']):issue='joint'
            elif int(r['gap_all']):issue='other_gap'
            elif int(r['first_all']):issue='first'
            elif r['passed']=='4':issue='keep_pass'
            else:issue='variable'
            review.append(dict(id=h,tenant=k,turn=r['turn'],no_pass_tenant=int(k in stable),section268=issue,all8_long=int(h in anchors),
               same8=int(u['same_content']),max8_tokens=u['max_tokens'],first_min=min(float(q['first']) for q in p),first_max=max(float(q['first']) for q in p),
               gap_min=min(float(q['peak']) for q in p),gap_max=max(float(q['peak']) for q in p),pass_268=int(r['passed'])))
        for issue,rs in sorted(group(review,lambda r:r['section268']).items()):
            v=dict(issue=issue,n=len(rs),tenants=len({r['tenant'] for r in rs}),zero_n=sum(r['no_pass_tenant'] for r in rs),
              zero_tenants=len({r['tenant'] for r in rs if r['no_pass_tenant']}),same8=sum(r['same8'] for r in rs))
            blocks.append(v);print('priority',v)
        print('stable long',len(anchors),Counter(int(r8[h]['max_tokens']) for h in anchors))
        print('triggered',[(r['pair'],r['tenant'],r['turn'],r['a_retries'],r['b_retries'],r['delta_to_admit'],r['delta_own'],r['delta_planned']) for r in ps if int(r['wakes'])])
        for n,v in [('cohorts',half),('priorities',review),('priority_summary',blocks)]:save(o/(n+'.csv'),v)

if __name__=='__main__':Synth268.scope_table()
