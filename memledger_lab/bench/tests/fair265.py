"""Historical audit only. Compare per-tenant paired outcomes before pooling repeats."""
import csv
import sys
from collections import Counter,defaultdict
from statistics import mean,median
from ledger265 import Ledger265
loc = Ledger265.loc
rd = Ledger265.rd
fetch = Ledger265.fetch
MODES = Ledger265.MODES
ident = Ledger265.ident
group = Ledger265.group
save = Ledger265.save
rate = Ledger265.rate
tt = Ledger265.tt
behind = Ledger265.behind
key = Ledger265.key
by = Ledger265.by
from evidence252 import Evidence252
load = Evidence252.load

ARMS=('A1','B1','B2','A2')
PAIRS=(('AB','A1','B1'),('BA','A2','B2'))
class Fair265:
    Evidence252 = Evidence252
    Ledger265 = Ledger265
    ARMS = ARMS
    Counter = Counter
    MODES = MODES
    PAIRS = PAIRS
    behind = behind
    by = by
    csv = csv
    defaultdict = defaultdict
    fetch = fetch
    group = group
    ident = ident
    key = key
    load = load
    loc = loc
    mean = mean
    median = median
    rate = rate
    rd = rd
    save = save
    sys = sys
    tt = tt

    @staticmethod
    def tab(o,n):
        with (o/(n+'.csv')).open() as f:return list(Fair265.csv.DictReader(f))

    @staticmethod
    def valid_length(r):
        n,c=r['input_tokens'],r['cached_tokens']
        if type(n)!=int or type(c)!=int or not 0<=c<n:raise ValueError((n,c))
        return n-c

    @staticmethod
    def band(n):
        if n<8:return 'below8'
        if n<=64 or n==128:return 'original'
        if n<=127:return 'additional'
        return 'above128'

    @staticmethod
    def cost(qs,cs):
        assert qs
        gs=[t for r in qs for t in r['gaps_ms']]
        return dict(queries=len(qs),commits=len(cs),strict=sum(map(Fair265.rate,qs)),first=Fair265.mean(map(Fair265.tt,qs)),
            first_excess=Fair265.mean(max(0,Fair265.tt(r)-120) for r in qs),gap_excess=Fair265.mean(max(0,x-55) for x in gs),
            q_finish=Fair265.mean(r['duration_ms'] for r in qs),from_plan=Fair265.mean(map(Fair265.behind,qs)),
            c_finish=Fair265.mean(float(r['duration']) for r in cs) if cs else None,
            c_plan=Fair265.mean(float(r['planned']) for r in cs) if cs else None,
            wait=sum(float(r['first_wait']) for r in cs),held=sum(float(r['held']) for r in cs),
            full=sum(float(r['full']) for r in cs),max_gap=max(gs))

    @staticmethod
    def classify(row):
        if row['new_violations']:return 'lost_pass'
        if row['delta_first_excess']>0:return 'first_excess'
        if row['delta_gap_excess']>0:return 'gap_excess'
        if row['delta_from_plan']>0:return 'planned_finish'
        return 'clear'

    @staticmethod
    def read_run(tag):
        d,o=Fair265.loc(tag);r={};clocks=Fair265.tab(o,'commits');query=Fair265.tab(o,'queries')
        proof=Fair265.rd(d/'proof.json')
        assert not proof['state_differences'] and not proof['output_differences']
        assert (d/'write.ok').is_file() and (d/'query.ok').is_file()
        assert len(Fair265.tab(o,'metrics'))==4
        raw=[];shapes=[]
        for m,a in zip(Fair265.MODES,Fair265.ARMS):
            rows=Fair265.fetch(d/m);z=Fair265.rd(d/(m+'.batch.json'));assert not z['overflow']
            data=r[a]=dict(q=Fair265.by(rows),c={Fair265.ident(x):x for x in rows if x['op']=='commit'},
                           clock={x['id']:x for x in clocks if x['arm']==a},
                           stage={x['id']:x for x in query if x['arm']==a})
            assert data['clock'].keys()==data['c'].keys() and len(data['stage'])==164
            seen=Fair265.defaultdict(list);counts=Fair265.Counter()
            for p in z['profile']:
                n=z['batches'][p['i']][9]
                if p['gear']:
                    assert p['gear']==n and p['roles'] in ('Q','C')
                    if p['roles']=='C':assert n==128
                    if p['roles']=='Q':
                        assert Fair265.band(n)=='original' or (Fair265.band(n)=='additional' and (tag in ('267','268') or (tag=='266' and a[0]=='B')))
                    assert a[0]=='B' or tag in ('266','267','268')
                for kind,l in zip(p['roles'],p['lanes']):
                    if kind=='Q':seen[l].append((p,n))
            for lane,rr in Fair265.group(data['q'].values(),lambda v:key(v['session'])).items():
                for x,(p,n) in zip(sorted(rr,key=lambda r:r['start_ms']),seen[lane],strict=True):
                    live=Fair265.valid_length(x);solo=p['roles']=='Q'
                    if solo:assert n==live
                    x['solo']=solo;x['gear']=p['gear'];x['batch_tokens']=n
                    counts[Fair265.band(live),solo,bool(p['gear'])]+=1
                    st=data['stage'][Fair265.ident(x)]
                    raw.append(dict(section=tag,arm=a,id=Fair265.ident(x),tenant=x['tenant'],turn=x['turn'],
                        input_tokens=x['input_tokens'],cached=x['cached_tokens'],live=live,band=Fair265.band(live),
                        batch=p['roles'],gear=p['gear'],start_lag=x['start_ms']-x['at_ms'],ttft=Fair265.tt(x),
                        plan_first=x['planned_ttft_ms'],max_gap=max(x['gaps_ms']),query_finish=x['duration_ms'],
                        plan_finish=Fair265.behind(x),waiting=float(st['waiting']),pre_query=float(st['pre_query']),
                        pre_commit=float(st['pre_commit']),forward=float(st['execute']),out=x['output_tokens'],strict=int(Fair265.rate(x))))
            for (span,solo,graph),n in sorted(counts.items()):
                shapes.append(dict(section=tag,arm=a,span=span,solo=int(solo),graph=int(graph),queries=n))
        return r,raw,shapes

    @staticmethod
    def compare_tenants(tag,r):
        out=[];pairs=[]
        for pair,i,j in Fair265.PAIRS:
            x,y=r[i],r[j]
            assert x['q'].keys()==y['q'].keys() and x['c'].keys()==y['c'].keys()
            for tenant,ii in sorted(Fair265.group(x['q'],lambda k:x['q'][k]['tenant']).items()):
                cc=[k for k,t in x['clock'].items() if t['tenant']==tenant]
                a,b=(Fair265.cost([u['q'][k] for k in ii],[u['clock'][k] for k in cc]) for u in (x,y))
                assert a['queries']==b['queries'] and a['commits']==b['commits']
                lost=[k for k in ii if Fair265.rate(x['q'][k]) and not Fair265.rate(y['q'][k])]
                gained=[k for k in ii if not Fair265.rate(x['q'][k]) and Fair265.rate(y['q'][k])]
                row=dict(section=tag,pair=pair,tenant=tenant,n=len(ii),nc=len(cc),old=a['strict'],new=b['strict'],
                    new_violations=len(lost),rescued=len(gained),
                    avg_query_ratio=Fair265.mean(y['q'][k]['duration_ms']/x['q'][k]['duration_ms'] for k in ii))
                for m in a:
                    if m in ('queries','commits','strict'):continue
                    row['a_'+m]=a[m];row['b_'+m]=b[m];row['delta_'+m]=b[m]-a[m] if cc or a[m] is not None else None
                row['first_block']=Fair265.classify(row);out.append(row)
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

    @staticmethod
    def day(o):
        rows,_=Fair265.load();qs=[r for r in rows if r['op']=='query'];assert len(qs)==3584
        tab=[]
        for scope,part in [('all',qs)]+sorted(Fair265.group(qs,lambda r:r['tenant']).items()):
            for buck,f in sorted(Fair265.group(part,lambda r:band(valid_length(r))).items()):
                tab.append(dict(tenant=scope,band=buck,n=len(f),prefix_hit=sum(r['cached_tokens']>0 for r in f),
                    first_miss=sum(Fair265.tt(r)>120 for r in f),strict=sum(map(Fair265.rate,f)),mid_gap_miss=sum(Fair265.tt(r)<=120 and max(r['gaps_ms'][:-1],default=0)>55 for r in f)))
        print('day',[(r['band'],r['n'],r['first_miss']) for r in tab if r['tenant']=='all'])
        Fair265.save(o/'day_shapes.csv',tab)

    @staticmethod
    def sustained(trials,o):
        base=trials[0];persist=[];queries=[];records=[]
        for role in ('q','c'):
            for k,x in sorted(base['A1'][role].items()):
                rr=[(t[a][role][k],t[b][role][k]) for t in trials for _,a,b in Fair265.PAIRS]
                h=Fair265.ident(x);tenant=x['tenant']
                exact=all(len({w[f] for z in rr for w in z})==1 for f in (['prompt_sha256','output_sha256'] if role=='q' else ['payload_sha256','published_version']))
                metrics=[('finish',lambda u:u['duration_ms']),('planned_finish',Fair265.behind)]
                if role=='q':
                    metrics.extend([('first',Fair265.tt),('planned_first',lambda u:u['planned_ttft_ms']),('gap',lambda u:max(u['gaps_ms'])),('strict_loss',lambda u:1-int(rate(u)))])
                for m,fn in metrics:
                    a=[fn(x) for x,y in rr];b=[fn(y) for x,y in rr]
                    records.append(dict(op=role,id=h,tenant=tenant,exact=int(exact),metric=m,ref_min=min(a),ref_max=max(a),cand_min=min(b),cand_max=max(b),
                             worse=sum(t>s for s,t in zip(a,b)),better=sum(t<s for s,t in zip(a,b)),worse_all=int(min(b)>max(a)),better_all=int(max(b)<min(a))))
        for (op,m),v in sorted(Fair265.group(records,lambda r:(r['op'],r['metric'])).items()):
            for scope,part in [('all',v),('identical',[r for r in v if r['exact']])]:
                if op=='c' and scope=='identical':continue
                persist.append(dict(op=op,metric=m,scope=scope,n=len(part),worse_all=sum(r['worse_all'] for r in part),better_all=sum(r['better_all'] for r in part),
                    ever_worse=sum(r['worse']>0 for r in part),all_pairs_worse=sum(r['worse']==2*len(trials) for r in part)))
        Fair265.save(o/'robustness.csv',persist);Fair265.save(o/'envelopes.csv',records)
        print('stable',[(x['op'],x['metric'],x['scope'],x['n'],x['worse_all'],x['better_all']) for x in persist])

    @staticmethod
    def report(tags):
        _,o=Fair265.loc(tags[-1]);ten=[];pairs=[];raw=[];shapes=[];trials=[];verdict=[]
        for tag in tags:
            r,z,buckets=Fair265.read_run(tag);trials.append(r);raw.extend(z);shapes.extend(buckets)
            a,b=Fair265.compare_tenants(tag,r);ten.extend(a);pairs.extend(b)
            _,folder=Fair265.loc(tag)
            for v in b:
                g=[u['metric'] for u in Fair265.tab(folder,'gates') if u['pair']==v['pair'] and u['passed']!='1']
                f=[u['metric'] for u in Fair265.tab(folder,'transfer') if u['pair']==v['pair'] and u['non_regression']!='1']
                decision='hold' if g or f or not v['eligible'] else 'eligible_for_review'
                verdict.append(dict(section=tag,pair=v['pair'],failed_global='|'.join(g),failed_transfer='|'.join(f),tenant_check=v['eligible'],decision=decision))
                print('tenant',tag,v['pair'],*(str(k)+'='+str(v[k]) for k in ['new','rescued','zero_a','zero_b','first_excess_worse','gap_excess_worse','from_plan_worse','c_finish_worse','wait_worse','held_worse','full_worse']),decision)
        Fair265.save(o/'tenant_costs.csv',ten);Fair265.save(o/'tenant_summary.csv',pairs);Fair265.save(o/'review.csv',verdict)
        Fair265.save(o/'paths.csv',raw);Fair265.save(o/'shape_counts.csv',shapes)
        Fair265.sustained(trials,o)
        if tags[-1]=='265':Fair265.day(o)

if __name__=='__main__':
    Fair265.report(sys.argv[1:] if len(sys.argv)>1 else ['264','265'])
