"""Historical audit only. Compare per-tenant paired outcomes before pooling repeats."""
import csv
import sys
from collections import Counter,defaultdict
from statistics import mean,median
from ledger265 import loc,rd,fetch,MODES,ident,group,save,rate,tt,behind,key,by
from evidence252 import load

ARMS=('A1','B1','B2','A2')
PAIRS=(('AB','A1','B1'),('BA','A2','B2'))
def tab(o,n):
    with (o/(n+'.csv')).open() as f:return list(csv.DictReader(f))
def valid_length(r):
    n,c=r['input_tokens'],r['cached_tokens']
    if type(n)!=int or type(c)!=int or not 0<=c<n:raise ValueError((n,c))
    return n-c
def band(n):
    if n<8:return 'below8'
    if n<=64 or n==128:return 'original'
    if n<=127:return 'additional'
    return 'above128'
def cost(qs,cs):
    assert qs
    gs=[t for r in qs for t in r['gaps_ms']]
    return dict(queries=len(qs),commits=len(cs),strict=sum(map(rate,qs)),first=mean(map(tt,qs)),
        first_excess=mean(max(0,tt(r)-120) for r in qs),gap_excess=mean(max(0,x-55) for x in gs),
        q_finish=mean(r['duration_ms'] for r in qs),from_plan=mean(map(behind,qs)),
        c_finish=mean(float(r['duration']) for r in cs) if cs else None,
        c_plan=mean(float(r['planned']) for r in cs) if cs else None,
        wait=sum(float(r['first_wait']) for r in cs),held=sum(float(r['held']) for r in cs),
        full=sum(float(r['full']) for r in cs),max_gap=max(gs))
def classify(row):
    if row['new_violations']:return 'lost_pass'
    if row['delta_first_excess']>0:return 'first_excess'
    if row['delta_gap_excess']>0:return 'gap_excess'
    if row['delta_from_plan']>0:return 'planned_finish'
    return 'clear'
def read_run(tag):
    d,o=loc(tag);r={};clocks=tab(o,'commits');query=tab(o,'queries')
    proof=rd(d/'proof.json')
    assert not proof['state_differences'] and not proof['output_differences']
    assert (d/'write.ok').is_file() and (d/'query.ok').is_file()
    assert len(tab(o,'metrics'))==4
    raw=[];shapes=[]
    for m,a in zip(MODES,ARMS):
        rows=fetch(d/m);z=rd(d/(m+'.batch.json'));assert not z['overflow']
        data=r[a]=dict(q=by(rows),c={ident(x):x for x in rows if x['op']=='commit'},
                       clock={x['id']:x for x in clocks if x['arm']==a},
                       stage={x['id']:x for x in query if x['arm']==a})
        assert data['clock'].keys()==data['c'].keys() and len(data['stage'])==164
        seen=defaultdict(list);counts=Counter()
        for p in z['profile']:
            n=z['batches'][p['i']][9]
            if p['gear']:
                assert p['gear']==n and p['roles'] in ('Q','C')
                if p['roles']=='C':assert n==128
                if p['roles']=='Q':
                    assert band(n)=='original' or (band(n)=='additional' and (tag=='267' or (tag=='266' and a[0]=='B')))
                assert a[0]=='B' or tag in ('266','267')
            for kind,l in zip(p['roles'],p['lanes']):
                if kind=='Q':seen[l].append((p,n))
        for lane,rr in group(data['q'].values(),lambda v:key(v['session'])).items():
            for x,(p,n) in zip(sorted(rr,key=lambda r:r['start_ms']),seen[lane],strict=True):
                live=valid_length(x);solo=p['roles']=='Q'
                if solo:assert n==live
                x['solo']=solo;x['gear']=p['gear'];x['batch_tokens']=n
                counts[band(live),solo,bool(p['gear'])]+=1
                st=data['stage'][ident(x)]
                raw.append(dict(section=tag,arm=a,id=ident(x),tenant=x['tenant'],turn=x['turn'],
                    input_tokens=x['input_tokens'],cached=x['cached_tokens'],live=live,band=band(live),
                    batch=p['roles'],gear=p['gear'],start_lag=x['start_ms']-x['at_ms'],ttft=tt(x),
                    plan_first=x['planned_ttft_ms'],max_gap=max(x['gaps_ms']),query_finish=x['duration_ms'],
                    plan_finish=behind(x),waiting=float(st['waiting']),pre_query=float(st['pre_query']),
                    pre_commit=float(st['pre_commit']),forward=float(st['execute']),out=x['output_tokens'],strict=int(rate(x))))
        for (span,solo,graph),n in sorted(counts.items()):
            shapes.append(dict(section=tag,arm=a,span=span,solo=int(solo),graph=int(graph),queries=n))
    return r,raw,shapes
def compare_tenants(tag,r):
    out=[];pairs=[]
    for pair,i,j in PAIRS:
        x,y=r[i],r[j]
        assert x['q'].keys()==y['q'].keys() and x['c'].keys()==y['c'].keys()
        for tenant,ii in sorted(group(x['q'],lambda k:x['q'][k]['tenant']).items()):
            cc=[k for k,t in x['clock'].items() if t['tenant']==tenant]
            a,b=(cost([u['q'][k] for k in ii],[u['clock'][k] for k in cc]) for u in (x,y))
            assert a['queries']==b['queries'] and a['commits']==b['commits']
            lost=[k for k in ii if rate(x['q'][k]) and not rate(y['q'][k])]
            gained=[k for k in ii if not rate(x['q'][k]) and rate(y['q'][k])]
            row=dict(section=tag,pair=pair,tenant=tenant,n=len(ii),nc=len(cc),old=a['strict'],new=b['strict'],
                new_violations=len(lost),rescued=len(gained),
                avg_query_ratio=mean(y['q'][k]['duration_ms']/x['q'][k]['duration_ms'] for k in ii))
            for m in a:
                if m in ('queries','commits','strict'):continue
                row['a_'+m]=a[m];row['b_'+m]=b[m];row['delta_'+m]=b[m]-a[m] if cc or a[m] is not None else None
            row['first_block']=classify(row);out.append(row)
        rr=[u for u in out if u['pair']==pair];assert len(rr)==40
        assert sum(u['n'] for u in rr)==164 and sum(u['nc'] for u in rr)==64
        current=dict(section=tag,pair=pair,new=sum(u['new_violations'] for u in rr),
            rescued=sum(u['rescued'] for u in rr),lost_tenants=sum(u['old']>u['new'] for u in rr),
            zero_a=sum(not u['old'] for u in rr),zero_b=sum(not u['new'] for u in rr),
            max_ratio=max(u['avg_query_ratio'] for u in rr))
        for m in ('first','first_excess','gap_excess','q_finish','from_plan','c_finish','c_plan','wait','held','full','max_gap'):
            v=[u['delta_'+m] for u in rr if u['delta_'+m] is not None]
            current[m+'_worse']=sum(z>0 for z in v)
            current[m+'_worst_delta']=max(v)
        current['eligible']=int(not any(u['first_block']!='clear' for u in rr)
            and not any(current[k+'_worse'] for k in ('q_finish','c_finish','wait','held','full')))
        pairs.append(current)
    return out,pairs
def day(o):
    rows,_=load();qs=[r for r in rows if r['op']=='query'];assert len(qs)==3584
    tab=[]
    for scope,part in [('all',qs)]+sorted(group(qs,lambda r:r['tenant']).items()):
        for buck,f in sorted(group(part,lambda r:band(valid_length(r))).items()):
            tab.append(dict(tenant=scope,band=buck,n=len(f),prefix_hit=sum(r['cached_tokens']>0 for r in f),
                first_miss=sum(tt(r)>120 for r in f),strict=sum(map(rate,f)),mid_gap_miss=sum(tt(r)<=120 and max(r['gaps_ms'][:-1],default=0)>55 for r in f)))
    print('day',[(r['band'],r['n'],r['first_miss']) for r in tab if r['tenant']=='all'])
    save(o/'day_shapes.csv',tab)
def sustained(trials,o):
    base=trials[0];persist=[];queries=[];records=[]
    for role in ('q','c'):
        for k,x in sorted(base['A1'][role].items()):
            rr=[(t[a][role][k],t[b][role][k]) for t in trials for _,a,b in PAIRS]
            h=ident(x);tenant=x['tenant']
            exact=all(len({w[f] for z in rr for w in z})==1 for f in (['prompt_sha256','output_sha256'] if role=='q' else ['payload_sha256','published_version']))
            metrics=[('finish',lambda u:u['duration_ms']),('planned_finish',behind)]
            if role=='q':
                metrics.extend([('first',tt),('planned_first',lambda u:u['planned_ttft_ms']),('gap',lambda u:max(u['gaps_ms'])),('strict_loss',lambda u:1-int(rate(u)))])
            for m,fn in metrics:
                a=[fn(x) for x,y in rr];b=[fn(y) for x,y in rr]
                records.append(dict(op=role,id=h,tenant=tenant,exact=int(exact),metric=m,ref_min=min(a),ref_max=max(a),cand_min=min(b),cand_max=max(b),
                         worse=sum(t>s for s,t in zip(a,b)),better=sum(t<s for s,t in zip(a,b)),worse_all=int(min(b)>max(a)),better_all=int(max(b)<min(a))))
    for (op,m),v in sorted(group(records,lambda r:(r['op'],r['metric'])).items()):
        for scope,part in [('all',v),('identical',[r for r in v if r['exact']])]:
            if op=='c' and scope=='identical':continue
            persist.append(dict(op=op,metric=m,scope=scope,n=len(part),worse_all=sum(r['worse_all'] for r in part),better_all=sum(r['better_all'] for r in part),
                ever_worse=sum(r['worse']>0 for r in part),all_pairs_worse=sum(r['worse']==2*len(trials) for r in part)))
    save(o/'robustness.csv',persist);save(o/'envelopes.csv',records)
    print('stable',[(x['op'],x['metric'],x['scope'],x['n'],x['worse_all'],x['better_all']) for x in persist])
def report(tags):
    _,o=loc(tags[-1]);ten=[];pairs=[];raw=[];shapes=[];trials=[];verdict=[]
    for tag in tags:
        r,z,buckets=read_run(tag);trials.append(r);raw.extend(z);shapes.extend(buckets)
        a,b=compare_tenants(tag,r);ten.extend(a);pairs.extend(b)
        _,folder=loc(tag)
        for v in b:
            g=[u['metric'] for u in tab(folder,'gates') if u['pair']==v['pair'] and u['passed']!='1']
            f=[u['metric'] for u in tab(folder,'transfer') if u['pair']==v['pair'] and u['non_regression']!='1']
            decision='hold' if g or f or not v['eligible'] else 'eligible_for_review'
            verdict.append(dict(section=tag,pair=v['pair'],failed_global='|'.join(g),failed_transfer='|'.join(f),tenant_check=v['eligible'],decision=decision))
            print('tenant',tag,v['pair'],*(str(k)+'='+str(v[k]) for k in ['new','rescued','zero_a','zero_b','first_excess_worse','gap_excess_worse','from_plan_worse','c_finish_worse','wait_worse','held_worse','full_worse']),decision)
    save(o/'tenant_costs.csv',ten);save(o/'tenant_summary.csv',pairs);save(o/'review.csv',verdict)
    save(o/'paths.csv',raw);save(o/'shape_counts.csv',shapes)
    sustained(trials,o)
    if tags[-1]=='265':day(o)
if __name__=='__main__':
    report(sys.argv[1:] if len(sys.argv)>1 else ['264','265'])
