"""ABBA comparisons and correctness gate on the same frozen plan, independent of launch."""
from ledger265 import *
from trace263 import CHECK,verify_states
import csv
def fixture(d,out):
    a,b=[rd(d/(m+'.batch.json')) for m in CHECK]
    x,y=[rd(d/(m+'.fixture.json')) for m in CHECK]
    deltas=verify_states(a,b);proof=rd(d/'proof.json')
    assert deltas==proof['state_differences']
    assert [i for i,(u,v) in enumerate(zip(x,y,strict=True)) if u!=v]==proof['output_differences']
    assert all(u.keys()==v.keys() and all(u[k]==v[k] for k in u if k!='out') for u,v in zip(x,y))
    def batches(z):
        return [p for p in z['profile'] if p['roles']=='Q']
    assert len(batches(a))==len(batches(b))==len(x)
    tab=[];tx=list(b['tx'])
    for i,(u,v,r) in enumerate(zip(x,y,batches(b),strict=True)):
        w=i<len(tx)
        pp=[s for s in b['profile'] if w and tx[i] in s['owners']]
        signed=lambda n:','.join(str(z) for z in n)
        tab.append(dict(index=i,case='corpus' if 'payload' in u else 'boundary' if w else 'length',
            tokens=u['tokens'],version=u['version'],parts=u.get('segments',1 if w else 0),layers=b['states'][i][0] if w else None,
            state_bytes=b['states'][i][1] if w else None,state_equal=int(i not in deltas) if w else None,
            tiles=signed(b['batches'][p['i']][9] for p in pp),gears=signed(p['gear'] for p in pp),
            q_tokens=b['batches'][r['i']][9],q_gear=r['gear'],out_equal=int(u==v)))
    save(out/'proof.csv',tab)
    print('isolated',len(tx),len(tab),proof,'gated write',(d/'write.ok').is_file(),'query',(d/'query.ok').is_file())
def compare_set(rows,stats,qr,cr,tables):
    for name,a,b in [('AB','A1','B1'),('BA','A2','B2'),('AA','A1','A2'),('BB','B1','B2')]:
        if a not in rows or b not in rows:continue
        tables['content'].append(compare(rows[a],rows[b],name))
        x=by(rows[a]);y=by(rows[b]);s=stats[a];t=stats[b]
        if name in ('AB','BA'):
            qc={arm:{r['id']:r for r in qr if r['arm']==arm} for arm in (a,b)}
            cc={arm:{r['id']:r for r in cr if r['arm']==arm} for arm in (a,b)}
            assert len(cc[a])==len(cc[b])==64 and cc[a].keys()==cc[b].keys()
            for k in sorted(cc[a]):
                l,r=cc[a][k],cc[b][k]
                if max(l['duration'],r['duration'])<max(s['commit_p95'],t['commit_p95']) and abs(l['duration']-r['duration'])<500:continue
                for v in [l,r]:tables['tail_commits'].append(dict(pair=name,**v))
            for g in gates(s,t):tables['gates'].append(dict(pair=name,**g))
            for k in sorted(x):
                if rate(x[k])==rate(y[k]) and joint(x[k])==joint(y[k]):continue
                for r,arm in [(x[k],a),(y[k],b)]:
                    tables['changes'].append(dict(pair=name,same_prompt=x[k]['prompt_sha256']==y[k]['prompt_sha256'],
                        same_output=x[k]['output_sha256']==y[k]['output_sha256'],joint500=joint(r),**qc[arm][ident(r)]))
        for scope,cols in [('all',()),('fixed_input_len',('prompt_sha256','output_tokens')),('exact',('prompt_sha256','output_sha256'))]:
            ids=[k for k in x if all(x[k][m]==y[k][m] for m in cols)]
            for test,fn in [('strict',rate),('loose',joint),('first',lambda r:tt(r)<=120),('gap',lambda r:max(r['gaps_ms'])<=55),('mid120',lambda r:not qlong(r))]:
                tables['switches'].append(dict(pair=name,scope=scope,metric=test,**transitions(x,y,ids,fn)))
            tenants=group(ids,lambda k:x[k]['tenant'])
            ratios=[];worse=[];new=[]
            for tenant,ii in sorted(tenants.items()):
                r=mean(y[k]['duration_ms']/x[k]['duration_ms'] for k in ii);ratios.append(r)
                faster=sum(y[k]['duration_ms']<x[k]['duration_ms'] for k in ii)
                reg=sum(rate(x[k]) and not rate(y[k]) for k in ii);win=sum(rate(y[k]) and not rate(x[k]) for k in ii)
                worse.append(reg>win);new.append(reg>0)
                tables['tenants'].append(dict(pair=name,scope=scope,tenant=tenant,n=len(ii),mean_ratio=r,faster=faster,
                   old_strict=sum(rate(x[k]) for k in ii),new_strict=sum(rate(y[k]) for k in ii),won=win,lost=reg,
                   first_delta=mean(tt(y[k])-tt(x[k]) for k in ii),
                   lag_delta=mean(behind(y[k])-behind(x[k]) for k in ii)))
            row=dict(pair=name,scope=scope,n=len(ids),tenants=len(tenants),faster=sum(r<1 for r in ratios),
                     worst_ratio=max(ratios),lost_net=sum(worse),any_new=sum(new))
            for col,fn in [('ttft',tt),('end',lambda r:r['duration_ms']),('maxgap',lambda r:max(r['gaps_ms'])),('from_plan',behind)]:
                row[col+'_a']=q([fn(x[k]) for k in ids]);row[col+'_b']=q([fn(y[k]) for k in ids])
                row[col+'_worse']=sum(fn(y[k])>fn(x[k]) for k in ids)
            tables['matched'].append(row)
def analyze(tag):
    d,out=loc(tag);out.mkdir(exist_ok=True,parents=True)
    fixture(d,out);tables=defaultdict(list);stats={};rows={}
    for name,arm in zip(MODES,['A1','B1','B2','A2']):
        if not (d/(name+'.warnings')).is_file():continue
        assert int((d/(name+'.warnings')).read_text())==0
        z=rd(d/(name+'.batch.json'));c=rd(d/(name+'.client.json'));r=rows[arm]=fetch(d/name)
        a,b,tx,lanes=profile(z,arm,tables['batches'],tables['profiles'])
        qs=[];cs=[];err=stages_by_owner(d,name,arm,r,z,c,tx,lanes,a,b,qs,cs)
        assert len(qs)==164 and len(cs)==64 and not z['overflow']
        tables['queries'].extend(qs);tables['commits'].extend(cs)
        f=stages(d,name,r,True);m=metrics(r,arm);s=query_metrics(r,arm)
        wall=max(x['end_ms'] for x in r)/1000;mid=[t for x in by(r).values() for t in x['gaps_ms'][:-1]]
        s.update(wall_s=wall,goodput120=s['joint120']/wall,commit_p99=m['commit_p99'],commit_p95=q([x['duration'] for x in cs],.95),
                 commit_ms=sum(x['duration'] for x in cs),query_ms=sum(x['finish'] for x in qs),planned_first_p99=q([x['planned'] for x in qs]),
                 planned_end_p99=q([behind(x) for x in r if x['op']=='query']),planned_commit_p99=q([x['planned'] for x in cs]),
                 release_p99=q([x['release'] for x in f]),mid55=sum(t>55 for t in mid),mid120=sum(t>120 for t in mid),
                 mid_n=len(mid),mid_p99=q(mid),mid120_queries=sum(x['mid120'] for x in qs),
                 late_first=sum(x['ttft']>120 for x in qs),lost_gap=sum(x['ttft']<=120 and x['maxgap']>55 for x in qs),
                 out_tokens=sum(x['output_tokens'] for x in by(r).values()),begin429=sum(x['begin_429'] for x in cs),
                 full_ms=sum(x['full'] for x in cs),hold_ms=sum(x['held'] for x in cs),
                 query_replays=sum(p['gear']>0 and 'Q' in p['roles'] for p in z['profile']),
                 commit_replays=sum(p['gear']>0 and 'C' in p['roles'] for p in z['profile']),
                 worst_clock_err=err)
        assert s['joint120']+s['late_first']+s['lost_gap']==164
        if tag in ('264','265','266','267'):
            assert all(not p['gear'] or p['roles'] in ('Q','C') and p['gear']==b[p['i']]['tokens'] for p in z['profile'])
        for op,rr,keys in [('Q',qs,['pre','waiting','execute','first_reply','pre_commit','pre_query','pre_decode','ttft','finish','planned','maxgap','last']),
                   ('C',cs,['to_begin','begin','segments','to_queue','first_wait','own_run','between','after_run','settle','ack','post','held','full','alloc','promote','foreign_commit','other_query','decode','duration','planned'])]:
            for k in keys:
                vv=[x[k] for x in rr]
                tables['stages'].append(dict(arm=arm,op=op,stage=k,n=len(vv),total=sum(vv),p50=median(vv),p95=q(vv,.95),p99=q(vv),maximum=max(vv)))
        for (cross,path),part in sorted(group([x for x in qs if x['late55'] and x['ttft']<=120],lambda x:(x['cross'],x['cross_path'])).items()):
            tables['losses'].append(dict(arm=arm,role=cross,path=path,failed=len(part),multiple=sum(x['n_ext']>1 for x in part)))
        stats[arm]=s;tables['metrics'].append(s);print(arm,*(str(k)+'='+str(round(s[k],3)) for k in ['joint120','mid55','mid120','first_p99','duration_p99','commit_p99','commit_p95','query_replays','commit_replays','full_ms']))
    if rows:compare_set(rows,stats,tables['queries'],tables['commits'],tables)
    for k,v in tables.items():
        if v:save(out/(k+'.csv'),v)
    print('fails',[(x['pair'],x['metric']) for x in tables['gates'] if not x['passed']])
    print('strict',[(r['pair'],r['scope'],r['old'],r['new'],r['recovered'],r['regressed']) for r in tables['switches'] if r['metric']=='strict'])
if __name__=='__main__':
    for tag in sys.argv[1:]:analyze(tag)
