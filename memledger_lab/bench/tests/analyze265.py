"""ABBA comparisons and correctness gate on the same frozen plan, independent of launch."""
from ledger265 import Ledger265
Counter = Ledger265.Counter
EXT = Ledger265.EXT
Ledger265 = Ledger265.Ledger265
MODES = Ledger265.MODES
Path = Ledger265.Path
ROOT = Ledger265.ROOT
behind = Ledger265.behind
by = Ledger265.by
compare = Ledger265.compare
defaultdict = Ledger265.defaultdict
fetch = Ledger265.fetch
gates = Ledger265.gates
group = Ledger265.group
ident = Ledger265.ident
intersect = Ledger265.intersect
joint = Ledger265.joint
json = Ledger265.json
key = Ledger265.key
loc = Ledger265.loc
mean = Ledger265.mean
median = Ledger265.median
metrics = Ledger265.metrics
occupancy = Ledger265.occupancy
one = Ledger265.one
profile = Ledger265.profile
q = Ledger265.q
qlong = Ledger265.qlong
query_metrics = Ledger265.query_metrics
rate = Ledger265.rate
rd = Ledger265.rd
save = Ledger265.save
sets = Ledger265.sets
splitrun = Ledger265.splitrun
stages = Ledger265.stages
stages_by_owner = Ledger265.stages_by_owner
sys = Ledger265.sys
timelines = Ledger265.timelines
transitions = Ledger265.transitions
tt = Ledger265.tt
from trace263 import Trace263
CHECK = Trace263.CHECK
verify_states = Trace263.verify_states
import csv
class Analyze265:
    Counter = Counter
    EXT = EXT
    Ledger265 = Ledger265
    MODES = MODES
    Path = Path
    ROOT = ROOT
    Trace263 = Trace263
    behind = behind
    by = by
    compare = compare
    defaultdict = defaultdict
    fetch = fetch
    gates = gates
    group = group
    ident = ident
    intersect = intersect
    joint = joint
    json = json
    key = key
    loc = loc
    mean = mean
    median = median
    metrics = metrics
    occupancy = occupancy
    one = one
    profile = profile
    q = q
    qlong = qlong
    query_metrics = query_metrics
    rate = rate
    rd = rd
    save = save
    sets = sets
    splitrun = splitrun
    stages = stages
    stages_by_owner = stages_by_owner
    sys = sys
    timelines = timelines
    transitions = transitions
    tt = tt
    CHECK = CHECK
    csv = csv
    verify_states = verify_states

    @staticmethod
    def fixture(d,out):
        a,b=[Analyze265.rd(d/(m+'.batch.json')) for m in Analyze265.CHECK]
        x,y=[Analyze265.rd(d/(m+'.fixture.json')) for m in Analyze265.CHECK]
        deltas=Analyze265.verify_states(a,b);proof=Analyze265.rd(d/'proof.json')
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
        Analyze265.save(out/'proof.csv',tab)
        print('isolated',len(tx),len(tab),proof,'gated write',(d/'write.ok').is_file(),'query',(d/'query.ok').is_file())

    @staticmethod
    def compare_set(rows,stats,qr,cr,tables):
        for name,a,b in [('AB','A1','B1'),('BA','A2','B2'),('AA','A1','A2'),('BB','B1','B2')]:
            if a not in rows or b not in rows:continue
            tables['content'].append(Analyze265.compare(rows[a],rows[b],name))
            x=Analyze265.by(rows[a]);y=Analyze265.by(rows[b]);s=stats[a];t=stats[b]
            if name in ('AB','BA'):
                qc={arm:{r['id']:r for r in qr if r['arm']==arm} for arm in (a,b)}
                cc={arm:{r['id']:r for r in cr if r['arm']==arm} for arm in (a,b)}
                assert len(cc[a])==len(cc[b])==64 and cc[a].keys()==cc[b].keys()
                for k in sorted(cc[a]):
                    l,r=cc[a][k],cc[b][k]
                    if max(l['duration'],r['duration'])<max(s['commit_p95'],t['commit_p95']) and abs(l['duration']-r['duration'])<500:continue
                    for v in [l,r]:tables['tail_commits'].append(dict(pair=name,**v))
                for g in Analyze265.gates(s,t):tables['gates'].append(dict(pair=name,**g))
                for k in sorted(x):
                    if Analyze265.rate(x[k])==Analyze265.rate(y[k]) and Analyze265.joint(x[k])==Analyze265.joint(y[k]):continue
                    for r,arm in [(x[k],a),(y[k],b)]:
                        tables['changes'].append(dict(pair=name,same_prompt=x[k]['prompt_sha256']==y[k]['prompt_sha256'],
                            same_output=x[k]['output_sha256']==y[k]['output_sha256'],joint500=Analyze265.joint(r),**qc[arm][Analyze265.ident(r)]))
            for scope,cols in [('all',()),('fixed_input_len',('prompt_sha256','output_tokens')),('exact',('prompt_sha256','output_sha256'))]:
                ids=[k for k in x if all(x[k][m]==y[k][m] for m in cols)]
                for test,fn in [('strict',Analyze265.rate),('loose',Analyze265.joint),('first',lambda r:tt(r)<=120),('gap',lambda r:max(r['gaps_ms'])<=55),('mid120',lambda r:not qlong(r))]:
                    tables['switches'].append(dict(pair=name,scope=scope,metric=test,**Analyze265.transitions(x,y,ids,fn)))
                tenants=Analyze265.group(ids,lambda k:x[k]['tenant'])
                ratios=[];worse=[];new=[]
                for tenant,ii in sorted(tenants.items()):
                    r=Analyze265.mean(y[k]['duration_ms']/x[k]['duration_ms'] for k in ii);ratios.append(r)
                    faster=sum(y[k]['duration_ms']<x[k]['duration_ms'] for k in ii)
                    reg=sum(Analyze265.rate(x[k]) and not Analyze265.rate(y[k]) for k in ii);win=sum(Analyze265.rate(y[k]) and not Analyze265.rate(x[k]) for k in ii)
                    worse.append(reg>win);new.append(reg>0)
                    tables['tenants'].append(dict(pair=name,scope=scope,tenant=tenant,n=len(ii),mean_ratio=r,faster=faster,
                       old_strict=sum(Analyze265.rate(x[k]) for k in ii),new_strict=sum(Analyze265.rate(y[k]) for k in ii),won=win,lost=reg,
                       first_delta=Analyze265.mean(Analyze265.tt(y[k])-Analyze265.tt(x[k]) for k in ii),
                       lag_delta=Analyze265.mean(Analyze265.behind(y[k])-Analyze265.behind(x[k]) for k in ii)))
                row=dict(pair=name,scope=scope,n=len(ids),tenants=len(tenants),faster=sum(r<1 for r in ratios),
                         worst_ratio=max(ratios),lost_net=sum(worse),any_new=sum(new))
                for col,fn in [('ttft',Analyze265.tt),('end',lambda r:r['duration_ms']),('maxgap',lambda r:max(r['gaps_ms'])),('from_plan',Analyze265.behind)]:
                    row[col+'_a']=Analyze265.q([fn(x[k]) for k in ids]);row[col+'_b']=Analyze265.q([fn(y[k]) for k in ids])
                    row[col+'_worse']=sum(fn(y[k])>fn(x[k]) for k in ids)
                tables['matched'].append(row)

    @staticmethod
    def analyze(tag):
        d,out=Analyze265.loc(tag);out.mkdir(exist_ok=True,parents=True)
        Analyze265.fixture(d,out);tables=Analyze265.defaultdict(list);stats={};rows={}
        for name,arm in zip(Analyze265.MODES,['A1','B1','B2','A2']):
            if not (d/(name+'.warnings')).is_file():continue
            assert int((d/(name+'.warnings')).read_text())==0
            z=Analyze265.rd(d/(name+'.batch.json'));c=Analyze265.rd(d/(name+'.client.json'));r=rows[arm]=Analyze265.fetch(d/name)
            a,b,tx,lanes=Analyze265.profile(z,arm,tables['batches'],tables['profiles'])
            qs=[];cs=[];err=Analyze265.stages_by_owner(d,name,arm,r,z,c,tx,lanes,a,b,qs,cs)
            assert len(qs)==164 and len(cs)==64 and not z['overflow']
            tables['queries'].extend(qs);tables['commits'].extend(cs)
            f=Analyze265.stages(d,name,r,True);m=Analyze265.metrics(r,arm);s=Analyze265.query_metrics(r,arm)
            wall=max(x['end_ms'] for x in r)/1000;mid=[t for x in Analyze265.by(r).values() for t in x['gaps_ms'][:-1]]
            s.update(wall_s=wall,goodput120=s['joint120']/wall,commit_p99=m['commit_p99'],commit_p95=Analyze265.q([x['duration'] for x in cs],.95),
                     commit_ms=sum(x['duration'] for x in cs),query_ms=sum(x['finish'] for x in qs),planned_first_p99=Analyze265.q([x['planned'] for x in qs]),
                     planned_end_p99=Analyze265.q([Analyze265.behind(x) for x in r if x['op']=='query']),planned_commit_p99=Analyze265.q([x['planned'] for x in cs]),
                     release_p99=Analyze265.q([x['release'] for x in f]),mid55=sum(t>55 for t in mid),mid120=sum(t>120 for t in mid),
                     mid_n=len(mid),mid_p99=Analyze265.q(mid),mid120_queries=sum(x['mid120'] for x in qs),
                     late_first=sum(x['ttft']>120 for x in qs),lost_gap=sum(x['ttft']<=120 and x['maxgap']>55 for x in qs),
                     out_tokens=sum(x['output_tokens'] for x in Analyze265.by(r).values()),begin429=sum(x['begin_429'] for x in cs),
                     full_ms=sum(x['full'] for x in cs),hold_ms=sum(x['held'] for x in cs),
                     query_replays=sum(p['gear']>0 and 'Q' in p['roles'] for p in z['profile']),
                     commit_replays=sum(p['gear']>0 and 'C' in p['roles'] for p in z['profile']),
                     worst_clock_err=err)
            assert s['joint120']+s['late_first']+s['lost_gap']==164
            if tag in ('264','265','266','267','268'):
                assert all(not p['gear'] or p['roles'] in ('Q','C') and p['gear']==b[p['i']]['tokens'] for p in z['profile'])
            for op,rr,keys in [('Q',qs,['pre','waiting','execute','first_reply','pre_commit','pre_query','pre_decode','ttft','finish','planned','maxgap','last']),
                       ('C',cs,['to_begin','begin','segments','to_queue','first_wait','own_run','between','after_run','settle','ack','post','held','full','alloc','promote','foreign_commit','other_query','decode','duration','planned'])]:
                for k in keys:
                    vv=[x[k] for x in rr]
                    tables['stages'].append(dict(arm=arm,op=op,stage=k,n=len(vv),total=sum(vv),p50=Analyze265.median(vv),p95=Analyze265.q(vv,.95),p99=Analyze265.q(vv),maximum=max(vv)))
            for (cross,path),part in sorted(Analyze265.group([x for x in qs if x['late55'] and x['ttft']<=120],lambda x:(x['cross'],x['cross_path'])).items()):
                tables['losses'].append(dict(arm=arm,role=cross,path=path,failed=len(part),multiple=sum(x['n_ext']>1 for x in part)))
            stats[arm]=s;tables['metrics'].append(s);print(arm,*(str(k)+'='+str(round(s[k],3)) for k in ['joint120','mid55','mid120','first_p99','duration_p99','commit_p99','commit_p95','query_replays','commit_replays','full_ms']))
        if rows:Analyze265.compare_set(rows,stats,tables['queries'],tables['commits'],tables)
        for k,v in tables.items():
            if v:Analyze265.save(out/(k+'.csv'),v)
        print('fails',[(x['pair'],x['metric']) for x in tables['gates'] if not x['passed']])
        print('strict',[(r['pair'],r['scope'],r['old'],r['new'],r['recovered'],r['regressed']) for r in tables['switches'] if r['metric']=='strict'])

if __name__=='__main__':
    for tag in sys.argv[1:]:Analyze265.analyze(tag)
