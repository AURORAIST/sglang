"""Locate each visible stall, count each affected gap once, and keep paired outcomes across repeats."""
from ledger263 import Ledger263
Counter = Ledger263.Counter
EXT = Ledger263.EXT
MODES = Ledger263.MODES
Path = Ledger263.Path
ROOT = Ledger263.ROOT
behind = Ledger263.behind
by = Ledger263.by
compare = Ledger263.compare
defaultdict = Ledger263.defaultdict
fetch = Ledger263.fetch
gates = Ledger263.gates
group = Ledger263.group
ident = Ledger263.ident
intersect = Ledger263.intersect
joint = Ledger263.joint
json = Ledger263.json
key = Ledger263.key
loc = Ledger263.loc
mean = Ledger263.mean
median = Ledger263.median
metrics = Ledger263.metrics
occupancy = Ledger263.occupancy
one = Ledger263.one
profile = Ledger263.profile
q = Ledger263.q
qlong = Ledger263.qlong
query_metrics = Ledger263.query_metrics
rate = Ledger263.rate
rd = Ledger263.rd
save = Ledger263.save
sets = Ledger263.sets
splitrun = Ledger263.splitrun
stages = Ledger263.stages
stages_by_owner = Ledger263.stages_by_owner
sys = Ledger263.sys
timelines = Ledger263.timelines
transitions = Ledger263.transitions
tt = Ledger263.tt
from math import isclose
class Sources263:
    Counter = Counter
    EXT = EXT
    Ledger263 = Ledger263
    MODES = MODES
    Path = Path
    ROOT = ROOT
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
    isclose = isclose

    @staticmethod
    def label(spans,records):
        # Ignore overlaps below one millisecond for naming only. Never discard their time.
        significant=[(n,i) for n,i in spans if n>=1_000_000]
        if not significant:return 'no_ext','none'
        if len(significant)>1:return 'multi','multiple'
        n,i=significant[0]
        return ('blocking' if n>55e6 else 'combined'),records[i]

    @staticmethod
    def audit(tag):
        d,out=Sources263.loc(tag);allq=[];gaps=[];failures=[];debt=[];queues=[];match={};stable=[];ids=[];cross=[];matchedcommits={}
        for name,arm in zip(Sources263.MODES,['A1','B1','B2','A2']):
            if not (d/(name+'.warnings')).exists():continue
            raw=Sources263.fetch(d/name);rows=match[arm]=Sources263.by(raw);c=Sources263.rd(d/(name+'.client.json'));z=Sources263.rd(d/(name+'.batch.json'))
            matchedcommits[arm]={(r['session_key'],r['turn']):r for r in raw if r['op']=='commit'}
            a,b=Sources263.timelines(z);tags={p['i']:b[p['i']]['op']+('_graph' if p['gear'] else '_eager') for p in z['profile']}
            lanes=Sources263.defaultdict(list)
            for p in z['profile']:
                for x,l in zip(p['roles'],p['lanes']):
                    if x=='Q':lanes[l].append(p['i'])
            nbad=0;ok=0
            for lane,rr in Sources263.group(rows.values(),lambda r:key(r['session'])).items():
                for v,r,idx in zip(c['lanes'][lane],sorted(rr,key=lambda r:r['start_ms']),lanes[lane],strict=True):
                    ts=c['times'][v];deadline=ts[0]-round((Sources263.tt(r)-120)*1e6);first=True
                    if Sources263.tt(r)>120:
                        at='outside'
                        if deadline>=z['batches'][idx][3]:at='reply'
                        elif deadline>=z['batches'][idx][2]:at='own_'+tags[idx]
                        elif deadline<ts[0]-round((r['first_token_ms']-r['query_call_ms'])*1e6):at='pre_call'
                        else:
                            for _,_,mode,k in a.cut(deadline,deadline+1):
                                at='waiting_'+(tags[k] if mode in Sources263.EXT else mode)
                        queues.append(dict(arm=arm,id=Sources263.ident(r),where=at,ms=Sources263.tt(r)))
                    for j,(u,w,t) in enumerate(zip(ts[:-1],ts[1:],r['gaps_ms'],strict=True)):
                        if t<=55:continue
                        nbad+=1
                        counts,ext,kind,at=Sources263.one(a,u,w)
                        category,role=Sources263.label([(dt,i) for i,dt in ext.items()],tags)
                        lost=int(first and Sources263.tt(r)<=120)
                        first=False;last=int(j==len(ts)-2)
                        typ='last' if last else 'mid'
                        gaps.append(dict(arm=arm,section=typ,category=category,role=role,gap=t,lost=lost,
                             ext=sum(ext.values())/1e6,decode=counts['decode']/1e6,other=(w-u-sum(ext.values())-counts['decode'])/1e6))
                        ok+=lost
            assert nbad==sum(t>55 for r in rows.values() for t in r['gaps_ms'])
            assert ok==sum(Sources263.tt(r)<=120 and not Sources263.rate(r) for r in rows.values())
        for (arm,sec,cls,role),rr in sorted(Sources263.group(gaps,lambda r:(r['arm'],r['section'],r['category'],r['role'])).items()):
            failures.append(dict(arm=arm,section=sec,category=cls,role=role,n=len(rr),over120=sum(r['gap']>120 for r in rr),lost=sum(r['lost'] for r in rr),
                p50_ms=Sources263.median(r['gap'] for r in rr),max_ms=max(r['gap'] for r in rr),
                **{k+'_mean':Sources263.mean(r[k] for r in rr) for k in ('gap','ext','decode','other')}))
        Sources263.save(out/'gap_sources.csv',failures)
        Sources263.save(out/'first_sources.csv',[dict(arm=a,where=k,n=len(rr),median=Sources263.median(v['ms'] for v in rr),max=max(v['ms'] for v in rr)) for (a,k),rr in sorted(Sources263.group(queues,lambda r:(r['arm'],r['where'])).items())])
        if len(match)<4:return
        for domain,rs,funcs in [('Q',match,[('ttft',Sources263.tt),('completion',lambda r:r['duration_ms']),('planned',Sources263.behind),('maxgap',lambda r:max(r['gaps_ms'])),('strict_loss',lambda r:int(not rate(r)))]),
                              ('C',matchedcommits,[('completion',lambda r:r['duration_ms']),('planned',Sources263.behind)])]:
            first=rs['A1']
            for scope in ['all','same_all_four']:
                valid=[k for k in first if scope=='all' or all(len({r[k][attr] for r in rs.values()})==1 for attr in (['prompt_sha256','output_sha256'] if domain=='Q' else ['payload_sha256','published_version']))]
                if domain=='C' and scope=='same_all_four':continue
                for name,fn in funcs:
                    worse=better=unclear=strict_worse=strict_better=0
                    for k in sorted(valid):
                        a,b,u,v=[fn(rs[h][k]) for h in ['A1','A2','B1','B2']]
                        if u>a and v>b:worse+=1
                        elif u<a and v<b:better+=1
                        else:unclear+=1
                        if min(u,v)>max(a,b):strict_worse+=1
                        if max(u,v)<min(a,b):strict_better+=1
                        if min(u,v)>max(a,b):
                            ids.append(dict(op=domain,scope=scope,metric=name,id=Sources263.ident(first[k]),tenant=first[k]['tenant'],a1=a,b1=u,b2=v,a2=b,margin=min(u,v)-max(a,b)))
                    stable.append(dict(op=domain,scope=scope,metric=name,n=len(valid),worse_both=worse,better_both=better,other=unclear,
                           disjoint_worse=strict_worse,disjoint_better=strict_better))
        Sources263.save(out/'repeat.csv',stable)
        if ids:Sources263.save(out/'repeat_worse.csv',ids)
        for r in stable:
            if r['scope']=='all':print(r['op'],r['metric'],r['n'],r['worse_both'],r['disjoint_worse'],r['disjoint_better'])

if __name__=='__main__':
    for tag in sys.argv[1:]:Sources263.audit(tag)
