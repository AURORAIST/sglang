"""Compare the two SLO constraints without dropping TTFT failures from gap accounting."""
from flow266 import Flow266
EXT = Flow266.EXT
gap_label = Flow266.gap_label
measure = Flow266.measure
one = Flow266.one
q = Flow266.q
state = Flow266.state
timelines = Flow266.timelines
class Constraints268:
    EXT = EXT
    Flow266 = Flow266
    gap_label = gap_label
    measure = measure
    one = one
    q = q
    state = state
    timelines = timelines

    @staticmethod
    def quadrant(f,g):
        if f>120:return 'both' if g>55 else 'first_only'
        return 'gap_only' if g>55 else 'pass'

    @staticmethod
    def severity(first,gaps):
        return (max(0,first-120),max(0,max(gaps)-55),sum(x>55 for x in gaps))

    @staticmethod
    def bucket(label,profile):
        if label=='query_eager':
            if profile['roles']!='Q':return 'query_batch'
            return 'query_single_long' if profile['tokens']>128 else 'query_single_short'
        if label=='query_graph':return 'query_graph'
        if label=='commit_graph':return 'commit_graph'
        if label=='commit_eager':return 'commit_eager'
        return label

    @staticmethod
    def records(tag,mode,a):
        d,_=loc(tag);rows=fetch(d/mode);z=rd(d/(mode+'.batch.json'));c=rd(d/(mode+'.client.json'))
        axis,br=Constraints268.timelines(z);p={x['i']:dict(**x,tokens=br[x['i']]['tokens']) for x in z['profile']}
        matched=by(rows);out=[];path=[];load=[];batches=defaultdict(list)
        for lane,rs in group(matched.values(),lambda v:key(v['session'])).items():
            for r,rid in zip(sorted(rs,key=lambda v:v['start_ms']),c['lanes'][lane],strict=True):
                steps=c['times'][rid];gaps=r['gaps_ms'];h=ident(r);first=tt(r);categ=Constraints268.quadrant(first,max(gaps))
                fex,gex,breaches=Constraints268.severity(first,gaps)
                assert rate(r)==(categ=='pass')
                bad=Counter();peaks=Counter();seen=Counter();largest=None
                for idx,(s,t,g) in enumerate(zip(steps[:-1],steps[1:],gaps,strict=True)):
                    if g<=55:continue
                    label,work,dec,rest=Constraints268.gap_label(axis,s,t,p,br)
                    v,ext,_,_=Constraints268.one(axis,s,t)
                    pieces=[i for i,ns in ext.items() if ns>=1000000]
                    k=pieces[0] if len(pieces)==1 else None
                    lab=Constraints268.bucket(label,p.get(k));bad[lab]+=1;peaks[lab]=max(peaks[lab],g-55)
                    if largest is None or g>largest[0]:largest=(g,lab)
                    if k is not None:
                        batches[k].append((h,r['tenant'],g,ext[k]/1e6,first<=120,lab))
                    if lab not in seen:seen[lab]=idx+1
                why=next(iter(bad)) if len(bad)==1 else 'multiple' if bad else 'none'
                out.append(dict(section=tag,arm=a,id=h,tenant=r['tenant'],turn=r['turn'],first=first,peak=max(gaps),
                   first_excess=fex,peak_excess=gex,breaches=breaches,quadrant=categ,all_gaps=why,peak_type=largest[1] if largest else 'none',
                   patterns='|'.join(sorted(bad)),out=r['output_tokens'],origin=behind(r),planned_first=r['planned_ttft_ms']))
                for lab,n in bad.items():
                    path.append(dict(section=tag,arm=a,id=h,tenant=r['tenant'],turn=r['turn'],quadrant=categ,role=lab,windows=n,peak_excess=peaks[lab],
                     first_at=seen[lab],sole=int(len(bad)==1)))
        for k,x in sorted(batches.items()):
            assert len({z[5] for z in x})==1
            load.append(dict(section=tag,arm=a,idx=k,kind=x[0][5],tokens=p[k]['tokens'],size=len(p[k]['roles']),wall=br[k]['total_ms'],
                  windows=len(x),queries=len({z[0] for z in x}),tenants=len({z[1] for z in x}),first_valid=len({z[0] for z in x if z[4]}),
                  max_gap=max(z[2] for z in x),peak_overlap=max(z[3] for z in x)))
        assert len(out)==164 and len({r['id'] for r in out})==164
        return out,path,load

    @staticmethod
    def study(tag):
        _,o=loc(tag);o.mkdir(exist_ok=True,parents=True)
        allq=[];stage=[];work=[];sums=[];types=[];stability=[];tenants=[]
        for mode,a in zip(MODES,ARMS):
            qs,ss,ww=Constraints268.records(tag,mode,a);allq+=qs;stage+=ss;work+=ww
            x=Counter(t['quadrant'] for t in qs)
            sums.append(dict(section=tag,arm=a,**{m:x[m] for m in ('pass','first_only','gap_only','both')},
                 fail=164-x['pass'],late_gap=x['gap_only']+x['both'],plan_pass=sum(r['planned_first']<=120 and r['peak']<=55 for r in qs),
                 one_gap=sum(r['breaches']==1 and r['quadrant']=='gap_only' for r in qs),
                 repeated_gap=sum(r['breaches']>1 and r['quadrant']=='gap_only' for r in qs)))
            print('quadrants',sums[-1])
            for k,rs in sorted(group(ss,lambda r:r['role']).items()):
                bs=[r for r in ww if r['kind']==k]
                types.append(dict(section=tag,arm=a,role=k,windows=sum(r['windows'] for r in rs),touched=len(rs),
                    after_first=sum(r['quadrant']=='gap_only' for r in rs),
                    sole_gap_only=sum(r['sole'] for r in rs if r['quadrant']=='gap_only'),
                    peak_gap_only=sum(r['peak_type']==k and r['quadrant']=='gap_only' for r in qs),
                    n_batches=len(bs) if bs else None,multi_tenant=sum(r['tenants']>1 for r in bs) if bs else None,
                    p50_ms=median(b['wall'] for b in bs) if bs else None))
        for h,rs in sorted(group(allq,lambda r:r['id']).items()):
            assert len(rs)==4
            cats={r['quadrant'] for r in rs};sole={r['all_gaps'] for r in rs};ever=set().union(*(set(r['patterns'].split('|')) for r in rs))
            always=set.intersection(*(set(r['patterns'].split('|')) for r in rs))
            stability.append(dict(id=h,tenant=rs[0]['tenant'],turn=rs[0]['turn'],passed=sum(r['quadrant']=='pass' for r in rs),
                    same=next(iter(cats)) if len(cats)==1 else 'varies',sole=next(iter(sole)) if len(sole)==1 else 'varies',
                    always='|'.join(sorted(always)),ever='|'.join(sorted(ever-{''})),first_all=int(min(r['first'] for r in rs)>120),
                    gap_all=int(min(r['peak'] for r in rs)>55),max_gap_floor=min(r['peak'] for r in rs)))
        for tenant,qs in sorted(group(allq,lambda r:r['tenant']).items()):
            trials=[r for r in stability if r['tenant']==tenant]
            n=len(trials);assert len(qs)==4*n
            counts=[sum(r['arm']==a and r['quadrant']=='pass' for r in qs) for a in ARMS]
            tenants.append(dict(tenant=tenant,n=n,**dict(zip(ARMS,counts)),zero_all=int(max(counts)==0),
              first_only=sum(r['quadrant']=='first_only' for r in qs),gap_only=sum(r['quadrant']=='gap_only' for r in qs),
              both=sum(r['quadrant']=='both' for r in qs),never_pass=sum(r['passed']==0 for r in trials),
              gap_all=sum(r['gap_all'] for r in trials),first_all=sum(r['first_all'] for r in trials)))
        assert len(tenants)==40
        print('stability',Counter(r['passed'] for r in stability),Counter(r['same'] for r in stability),'always first/gap',sum(r['first_all'] for r in stability),sum(r['gap_all'] for r in stability))
        zeros=[r for r in tenants if r['zero_all']]
        print('zero all',len(zeros),'n, first only, gap only, both, all fail gap, all fail first',*[sum(r[k] for r in zeros) for k in ['n','first_only','gap_only','both','gap_all','first_all']])
        for k,rs in sorted(group(types,lambda r:r['role']).items()):
            print('roles',k,[(r['windows'],r['after_first'],r['sole_gap_only'],r['peak_gap_only']) for r in rs])
        for n,rs in [('queries',allq),('roles',stage),('batches',work),('counts',sums),('profiles',types),('stability',stability),('tenants',tenants)]:
            if tag=='268':save(o/('constraints_'+n+'.csv'),rs)

if __name__=='__main__':Constraints268.study(sys.argv[1])
