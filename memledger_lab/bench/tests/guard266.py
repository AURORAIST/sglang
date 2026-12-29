"""Offline Pareto screen for agenda changes. No inference against unobserved alternatives."""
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
from math import isfinite
class Guard266:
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
    isfinite = isfinite

    @staticmethod
    def direction(ref,candidate):
        if not ref or not candidate or any(type(v) not in (int,float) or not Guard266.isfinite(v) or v<0 for v in (*ref,*candidate)):
            return 'unknown'
        if min(candidate)>max(ref):return 'worse'
        if max(candidate)<min(ref):return 'better'
        return 'overlap'

    @staticmethod
    def screen(labels):
        if not all(k in labels for k in ('own','planned','prior')) or any(v not in ('worse','better','overlap') for v in labels.values()):
            return 'unverified'
        if labels['own']=='better' and labels['planned']=='worse':
            return 'inherited_reversal' if labels['prior']=='worse' else 'other_reversal'
        if any(v=='worse' for v in labels.values()):return 'hold'
        return 'no_separation'

    @staticmethod
    def audit(tag):
        _,o=Guard266.loc(tag);rows=Guard266.tab(o,'chains');closures=[];summary=[]
        exact={(r['op'],r['id']):int(r['exact']) for r in Guard266.tab(o,'envelopes') if r['metric']=='finish'}
        ss={(r['arm'],r['id']):r for r in Guard266.tab(o,'queries')}
        cc={(r['arm'],r['id']):r for r in Guard266.tab(o,'commits')}
        for (op,h),rs in sorted(Guard266.group(rows,lambda r:(r['op'],r['id'])).items()):
            assert len(rs)==4 and set(r['arm'] for r in rs)==set(Guard266.ARMS)
            data={}
            for r in rs:
                a=r['arm'];d=data[a]={k:float(r[k]) for k in ['own','prior','planned']}
                if op=='q':
                    x=ss[a,h]
                    d.update(first=float(x['ttft']),gap=float(x['maxgap']),violation=int(x['strict'] not in ('True','1')))
                    assert d['violation']==int(d['first']>120 or d['gap']>55)
                else:
                    x=cc[a,h]
                    d.update(first_wait=float(x['first_wait']),full=float(x['full']),held=float(x['held']))
            for pair,ref,alt in [('AB',['A1'],['B1']),('BA',['A2'],['B2']),('ranges',['A1','A2'],['B1','B2'])]:
                def values(arms,k):return [data[a][k] for a in arms]
                labels={k:Guard266.direction(values(ref,k),values(alt,k)) for k in data['A1']}
                row=dict(scope=pair,op=op,id=h,tenant=rs[0]['tenant'],turn=rs[0]['turn'],exact=exact[op,h],
                    verdict=Guard266.screen(labels),worse='|'.join(k for k,v in labels.items() if v=='worse'),own=labels['own'],prior=labels['prior'],planned=labels['planned'])
                for k in ('own','prior','planned'):
                    row[k+'_min_delta']=min(values(alt,k))-max(values(ref,k))
                    row[k+'_max_delta']=max(values(alt,k))-min(values(ref,k))
                closures.append(row)
        for (scope,op),rs in sorted(Guard266.group(closures,lambda x:(x['scope'],x['op'])).items()):
            assert len(rs)==(164 if op=='q' else 64)
            reversals=[r for r in rs if r['verdict']=='inherited_reversal']
            summary.append(dict(scope=scope,op=op,n=len(rs),prior_up=sum(x['prior']=='worse' for x in rs),
                own_down=sum(x['own']=='better' for x in rs),planned_up=sum(x['planned']=='worse' for x in rs),
                inherited_reversal=len(reversals),same_content_reversal=sum(x['exact'] for x in reversals),
                other_reversal=sum(x['verdict']=='other_reversal' for x in rs),unverified=sum(x['verdict']=='unverified' for x in rs)))
            print(summary[-1])
            if scope=='ranges':
                for r in reversals:print(op,r['tenant'],r['turn'],r['exact'],round(r['own_max_delta'],1),round(r['prior_min_delta'],1),round(r['planned_min_delta'],1))
        Guard266.save(o/'chain_review.csv',closures);Guard266.save(o/'chain_summary.csv',summary)

if __name__=='__main__':
    for tag in sys.argv[1:]:Guard266.audit(tag)
