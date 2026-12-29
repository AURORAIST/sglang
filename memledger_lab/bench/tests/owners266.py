"""Attribute two-slot pressure to the exact pair of active transactions. No tenant charges."""
from fair265 import Fair265
ARMS = Fair265.ARMS
Counter = Fair265.Counter
MODES = Fair265.MODES
PAIRS = Fair265.PAIRS
band = Fair265.band
behind = Fair265.behind
by = Fair265.by
classify = Fair265.classify
compare_tenants = Fair265.compare_tenants
cost = Fair265.cost
csv = Fair265.csv
day = Fair265.day
defaultdict = Fair265.defaultdict
fetch = Fair265.fetch
group = Fair265.group
ident = Fair265.ident
key = Fair265.key
load = Fair265.load
loc = Fair265.loc
mean = Fair265.mean
median = Fair265.median
rate = Fair265.rate
rd = Fair265.rd
read_run = Fair265.read_run
report = Fair265.report
save = Fair265.save
sustained = Fair265.sustained
sys = Fair265.sys
tab = Fair265.tab
tt = Fair265.tt
valid_length = Fair265.valid_length
from itertools import combinations
class Owners266:
    ARMS = ARMS
    Counter = Counter
    Fair265 = Fair265
    MODES = MODES
    PAIRS = PAIRS
    band = band
    behind = behind
    by = by
    classify = classify
    compare_tenants = compare_tenants
    cost = cost
    csv = csv
    day = day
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
    read_run = read_run
    report = report
    save = save
    sustained = sustained
    sys = sys
    tab = tab
    tt = tt
    valid_length = valid_length
    combinations = combinations

    @staticmethod
    def overlap(a,b,c,d):return max(0,min(b,d)-max(a,c))

    @staticmethod
    def slices(lo,hi,x):
        start=x['ready'];q=x['queue'];jobs=x['jobs'];stop=x['publish']
        assert start<=lo<hi<=stop and start<=q<=jobs[0][0] and jobs[-1][1]<=stop
        wait=Owners266.overlap(lo,hi,q,jobs[0][0]);compute=sum(Owners266.overlap(lo,hi,s,t) for s,t in jobs)
        phase=dict(prepare=Owners266.overlap(lo,hi,start,q),wait=wait,run=compute,
                   between=Owners266.overlap(lo,hi,jobs[0][0],jobs[-1][1])-compute,
                   publish=Owners266.overlap(lo,hi,jobs[-1][1],stop))
        assert min(phase.values())>=0 and sum(phase.values())==hi-lo
        return {k:t/1e6 for k,t in phase.items()}

    @staticmethod
    def joint(lo,hi,a,b):
        lo=max(lo,a['ready'],b['ready']);hi=min(hi,a['publish'],b['publish'])
        if lo>=hi:return None
        return lo,hi,Owners266.slices(lo,hi,a),Owners266.slices(lo,hi,b)

    @staticmethod
    def main(tag):
        d,o=Owners266.loc(tag);rows=[];audit=[];actual=Owners266.tab(o,'commits')
        for mode,arm in zip(Owners266.MODES,Owners266.ARMS):
            z=Owners266.rd(d/(mode+'.batch.json'));c=Owners266.rd(d/(mode+'.client.json'));events=Owners266.fetch(d/mode)
            gs=Owners266.group([v for v in events if v['op']=='commit'],lambda r:key(r['session']))
            ts=Owners266.group(z['tx'].items(),lambda t:t[1]['lane'])
            assert gs.keys()==ts.keys()
            runs=Owners266.defaultdict(list)
            for p in z['profile']:
                for k in p['owners']:
                    if k:runs[k].append(tuple(z['batches'][p['i']][2:4]))
            spans=[]
            for lane,rs in gs.items():
                for r,(k,x) in zip(sorted(rs,key=lambda r:r['start_ms']),sorted(ts[lane],key=lambda t:t[1]['begin'][0]),strict=True):
                    assert r['input_tokens']==x['tokens'] and x['retired'] and c['tx'][k]['lane']==lane
                    spans.append(dict(tenant=r['tenant'],turn=r['turn'],id=Owners266.ident(r),tokens=x['tokens'],requested=c['tx'][k]['begin'][0],
                        admitted=x['begin'][0],ready=x['begin'][1],queue=x['enqueue'][1],publish=x['publish'][1],jobs=sorted(runs[k])))
            refs={u['id']:u for u in actual if u['arm']==arm}
            for v in spans:
                seen=0
                for a,b in Owners266.combinations(spans,2):
                    if v is a or v is b:continue
                    hit=Owners266.joint(v['requested'],v['admitted'],a,b)
                    if not hit:continue
                    l,h,p1,p2=hit
                    x=dict(arm=arm,id=v['id'],tenant=v['tenant'],turn=v['turn'],overlap=(h-l)/1e6,
                           entry=(l-v['requested'])/1e6,exit=(h-v['requested'])/1e6)
                    for k,r,parts in [('a',a,p1),('b',b,p2)]:
                        for f in ('tenant','turn','id','tokens'):x[k+'_'+f]=r[f]
                        for f,dt in parts.items():x[k+'_'+f]=dt
                    rows.append(x);seen+=h-l
                assert abs(seen/1e6-float(refs[v['id']]['full']))<.000011
                audit.append(dict(arm=arm,id=v['id'],tenant=v['tenant'],turn=v['turn'],to_admit=(v['admitted']-v['requested'])/1e6,
                      double=seen/1e6,residual=(v['admitted']-v['requested']-seen)/1e6,
                      tries_429=refs[v['id']]['begin_429']))
            sub=[x for x in rows if x['arm']==arm]
            print(arm,'windows',len(sub),'total',round(sum(x['overlap'] for x in sub),2),'blocked',len(set(x['id'] for x in sub)))
            for w in sorted(sub,key=lambda r:-r['overlap'])[:4]:
                print(w['tenant'],w['turn'],round(w['overlap'],2),*(str(w[k+'_tenant'])+' '+str(w[k+'_turn'])+' '+str([round(w[k+'_'+f]) for f in ('prepare','wait','run','between','publish')]) for k in ('a','b')))
        Owners266.save(o/'slot_pairs.csv',rows);Owners266.save(o/'slot_wait.csv',audit)

if __name__=='__main__':
    for tag in sys.argv[1:]:Owners266.main(tag)
