"""Validate each serial session and separate delay already present at arrival from local work."""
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
from ledger265 import Ledger265
q = Ledger265.q
class Chain266:
    ARMS = ARMS
    Counter = Counter
    Fair265 = Fair265
    Ledger265 = Ledger265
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
    q = q

    @staticmethod
    def parts(plan,start,end,prev_end):
        assert plan<=start+.03 and start<=end and (prev_end is None or prev_end<=start+.03)
        carry=0 if prev_end is None else max(prev_end-plan,0)
        return carry,start-plan-carry,end-start

    @staticmethod
    def main(tag):
        d,o=Chain266.loc(tag);all_rows=[];front=[];raw={}
        for mode,a in zip(Chain266.MODES,Chain266.ARMS):
            tab0=Chain266.fetch(d/mode);raw[a]={}
            cs={x['id']:x for x in Chain266.tab(o,'commits') if x['arm']==a}
            qs={x['id']:x for x in Chain266.tab(o,'paths') if x['arm']==a and x['section']==tag}
            for sess,rs in sorted(Chain266.group(tab0,lambda r:r['session_key']).items()):
                last=None
                for r in sorted(rs,key=lambda r:(r['turn'],r['op']=='commit')):
                    code=r['op'][0];h=Chain266.ident(r)
                    prior,dispatch,work=Chain266.parts(r['at_ms'],r['start_ms'],r['end_ms'],last['end_ms'] if last else None)
                    assert abs(Chain266.behind(r)-prior-dispatch-work)<1e-4 and abs(r['duration_ms']-work)<.01
                    src=qs[h] if code=='q' else cs[h]
                    x=dict(arm=a,op=code,id=h,tenant=r['tenant'],turn=r['turn'],at=r['at_ms'],start=r['start_ms'],end=r['end_ms'],
                        previous=Chain266.ident(last) if last else '',previous_op=last['op'][0] if last else '',prior=prior,dispatch=dispatch,
                        own=work,planned=Chain266.behind(r),tokens=src['live' if code=='q' else 'tokens'],gear=src.get('gear',''),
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
                        point=Chain266.q([r[k] for r in top],frac)
                        x=next(r for r in top if r[k]==point)
                        front.append(dict(view=k,pct=round(frac*100),**x))
                        print(a,code,k,round(frac*100),x['tenant'],x['turn'],'prior own plan',*(round(x[f],1) for f in ('prior','own','planned')))
        Chain266.save(o/'chains.csv',all_rows);Chain266.save(o/'tail_points.csv',front)
        for pair,i,j in Chain266.PAIRS:
            assert raw[i].keys()==raw[j].keys()
            for k,x in raw[i].items():
                y=raw[j][k]
                assert (x['at'],x['previous'],x['previous_op'])==(y['at'],y['previous'],y['previous_op'])
                dt=lambda f:y[f]-x[f]
                assert abs(dt('planned')-dt('prior')-dt('own')-dt('dispatch'))<1e-4
        for code in ('q','c'):
            frontier=sorted([k for k in raw['A1'] if k[0]==code],key=lambda k:min(raw[a][k]['planned'] for a in ('B1','B2'))-max(raw[a][k]['planned'] for a in ('A1','A2')),reverse=True)
            for k in frontier[:3]:
                print(code,'repeat penalty',k[1],raw['A1'][k]['tenant'],raw['A1'][k]['turn'],[(a,round(raw[a][k]['prior']),round(raw[a][k]['own']),round(raw[a][k]['planned'])) for a in Chain266.ARMS])

if __name__=='__main__':
    for tag in sys.argv[1:]:Chain266.main(tag)
