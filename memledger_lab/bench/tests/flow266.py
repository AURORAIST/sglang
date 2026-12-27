"""Disjoint visible windows and a held-out accounting of the paths affecting concurrent streams."""
from fair265 import *
from ledger265 import timelines,one,EXT,q
def state(v):
    return 'pass' if rate(v) else 'late_first' if tt(v)>120 else 'late_gap'
def gap_label(axis,start,end,profiles,br):
    v,ext,where,_=one(axis,start,end)
    ids=[i for i,x in ext.items() if x>=1_000_000]
    if len(ids)==1:
        p=profiles[ids[0]]
        label=br[ids[0]]['op']+('_graph' if p['gear'] else '_eager')
    else:label='several' if ids else 'no_extend'
    t=(end-start)/1e6;work=sum(ext.values())/1e6;dec=v['decode']/1e6
    assert t>=work+dec-1e-6
    return label,work,dec,t-work-dec
def measure(tag):
    d,o=loc(tag);transitions=[];flows=[];gaprows=[];content={};paths=[]
    for mode,arm in zip(MODES,ARMS):
        rows=fetch(d/mode);z=rd(d/(mode+'.batch.json'));c=rd(d/(mode+'.client.json'))
        axis,br=timelines(z);p={x['i']:x for x in z['profile']}
        qrows=content[arm]=by(rows)
        for lane,rs in group(qrows.values(),lambda v:key(v['session'])).items():
            for r,rid in zip(sorted(rs,key=lambda v:v['start_ms']),c['lanes'][lane],strict=True):
                times=c['times'][rid];st=Counter();first=True
                for idx,(s,t,g) in enumerate(zip(times[:-1],times[1:],r['gaps_ms'],strict=True)):
                    path,work,dec,rest=gap_label(axis,s,t,p,br)
                    assert abs((t-s)/1e6-g)<2
                    st['decode']+=dec;st['ext']+=work;st['rest']+=rest;st[path]+=1
                    lost=bool(g>55 and first and tt(r)<=120)
                    if g>55:first=False
                    gaprows.append(dict(arm=arm,role=path,last=int(idx+2==len(times)),gap=g,ext=work,decode=dec,other=rest,
                        over=g>55,compound=(g>55 and work<=55 and path=='commit_graph'),lost=lost))
                done=r['duration_ms']-tt(r)-sum(r['gaps_ms'])
                flows.append(dict(arm=arm,id=ident(r),tenant=r['tenant'],turn=r['turn'],status=state(r),output=r['output_tokens'],
                    first=tt(r),duration=r['duration_ms'],decode=st['decode'],extend=st['ext'],other=st['rest'],close=done,
                    **{k:st[k] for k in ('query_eager','query_graph','commit_eager','commit_graph','mixed_eager','several','no_extend')}))
    for (arm,k,last),rs in sorted(group(gaprows,lambda r:(r['arm'],r['role'],r['last'])).items()):
        g=[r['gap'] for r in rs]
        paths.append(dict(arm=arm,role=k,last=last,n=len(rs),over55=sum(r['over'] for r in rs),over120=sum(t>120 for t in g),
                         compound=sum(r['compound'] for r in rs),lost=sum(r['lost'] for r in rs),
                         p50=median(g),p95=q(g,.95),max=max(g),mean_over55=mean(max(0,t-55) for t in g),
                         **{u+'_mean':mean(r[u] for r in rs) for u in ['ext','decode','other']}))
    save(o/'flow.csv',flows);save(o/'gap_denominators.csv',paths)
    for pair,i,j in PAIRS:
        xx,yy=content[i],content[j]
        for scope in ['all','same_content','same_effective_length']:
            keys=sorted(xx)
            if scope=='same_content':
                keys=[k for k in keys if all(xx[k][s]==yy[k][s] for s in ('prompt_sha256','output_sha256'))]
            if scope=='same_effective_length':
                keys=[k for k in keys if valid_length(xx[k])==valid_length(yy[k])]
            ctr=Counter((state(xx[k]),state(yy[k])) for k in keys)
            for old in ('pass','late_first','late_gap'):
                for new in ('pass','late_first','late_gap'):
                    transitions.append(dict(pair=pair,scope=scope,n=len(keys),before=old,after=new,count=ctr[old,new]))
            if scope=='all':print(tag,pair,'transitions',dict(ctr))
    save(o/'slo_paths.csv',transitions)
    for r in paths:
        if r['role']=='commit_graph' and not r['last']:print('graph C',r['arm'],r['n'],r['over55'],r['compound'],r['lost'],round(r['p50'],2))
    for arm in ARMS:
        sub=[x for x in flows if x['arm']==arm]
        assert sum(x['lost'] for x in paths if x['arm']==arm)==sum(x['status']=='late_gap' for x in sub)
if __name__=='__main__':
    for tag in sys.argv[1:]:measure(tag)
