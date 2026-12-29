"""Disjoint visible windows and a held-out accounting of the paths affecting concurrent streams."""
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
timelines = Ledger265.timelines
one = Ledger265.one
EXT = Ledger265.EXT
q = Ledger265.q
class Flow266:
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
    EXT = EXT
    one = one
    q = q
    timelines = timelines

    @staticmethod
    def state(v):
        return 'pass' if Flow266.rate(v) else 'late_first' if Flow266.tt(v)>120 else 'late_gap'

    @staticmethod
    def gap_label(axis,start,end,profiles,br):
        v,ext,where,_=Flow266.one(axis,start,end)
        ids=[i for i,x in ext.items() if x>=1_000_000]
        if len(ids)==1:
            p=profiles[ids[0]]
            label=br[ids[0]]['op']+('_graph' if p['gear'] else '_eager')
        else:label='several' if ids else 'no_extend'
        t=(end-start)/1e6;work=sum(ext.values())/1e6;dec=v['decode']/1e6
        assert t>=work+dec-1e-6
        return label,work,dec,t-work-dec

    @staticmethod
    def measure(tag):
        d,o=Flow266.loc(tag);transitions=[];flows=[];gaprows=[];content={};paths=[]
        for mode,arm in zip(Flow266.MODES,Flow266.ARMS):
            rows=Flow266.fetch(d/mode);z=Flow266.rd(d/(mode+'.batch.json'));c=Flow266.rd(d/(mode+'.client.json'))
            axis,br=Flow266.timelines(z);p={x['i']:x for x in z['profile']}
            qrows=content[arm]=Flow266.by(rows)
            for lane,rs in Flow266.group(qrows.values(),lambda v:key(v['session'])).items():
                for r,rid in zip(sorted(rs,key=lambda v:v['start_ms']),c['lanes'][lane],strict=True):
                    times=c['times'][rid];st=Flow266.Counter();first=True
                    for idx,(s,t,g) in enumerate(zip(times[:-1],times[1:],r['gaps_ms'],strict=True)):
                        path,work,dec,rest=Flow266.gap_label(axis,s,t,p,br)
                        assert abs((t-s)/1e6-g)<2
                        st['decode']+=dec;st['ext']+=work;st['rest']+=rest;st[path]+=1
                        lost=bool(g>55 and first and Flow266.tt(r)<=120)
                        if g>55:first=False
                        gaprows.append(dict(arm=arm,role=path,last=int(idx+2==len(times)),gap=g,ext=work,decode=dec,other=rest,
                            over=g>55,compound=(g>55 and work<=55 and path=='commit_graph'),lost=lost))
                    done=r['duration_ms']-Flow266.tt(r)-sum(r['gaps_ms'])
                    flows.append(dict(arm=arm,id=Flow266.ident(r),tenant=r['tenant'],turn=r['turn'],status=Flow266.state(r),output=r['output_tokens'],
                        first=Flow266.tt(r),duration=r['duration_ms'],decode=st['decode'],extend=st['ext'],other=st['rest'],close=done,
                        **{k:st[k] for k in ('query_eager','query_graph','commit_eager','commit_graph','mixed_eager','several','no_extend')}))
        for (arm,k,last),rs in sorted(Flow266.group(gaprows,lambda r:(r['arm'],r['role'],r['last'])).items()):
            g=[r['gap'] for r in rs]
            paths.append(dict(arm=arm,role=k,last=last,n=len(rs),over55=sum(r['over'] for r in rs),over120=sum(t>120 for t in g),
                             compound=sum(r['compound'] for r in rs),lost=sum(r['lost'] for r in rs),
                             p50=Flow266.median(g),p95=Flow266.q(g,.95),max=max(g),mean_over55=Flow266.mean(max(0,t-55) for t in g),
                             **{u+'_mean':Flow266.mean(r[u] for r in rs) for u in ['ext','decode','other']}))
        Flow266.save(o/'flow.csv',flows);Flow266.save(o/'gap_denominators.csv',paths)
        for pair,i,j in Flow266.PAIRS:
            xx,yy=content[i],content[j]
            for scope in ['all','same_content','same_effective_length']:
                keys=sorted(xx)
                if scope=='same_content':
                    keys=[k for k in keys if all(xx[k][s]==yy[k][s] for s in ('prompt_sha256','output_sha256'))]
                if scope=='same_effective_length':
                    keys=[k for k in keys if Flow266.valid_length(xx[k])==Flow266.valid_length(yy[k])]
                ctr=Flow266.Counter((Flow266.state(xx[k]),Flow266.state(yy[k])) for k in keys)
                for old in ('pass','late_first','late_gap'):
                    for new in ('pass','late_first','late_gap'):
                        transitions.append(dict(pair=pair,scope=scope,n=len(keys),before=old,after=new,count=ctr[old,new]))
                if scope=='all':print(tag,pair,'transitions',dict(ctr))
        Flow266.save(o/'slo_paths.csv',transitions)
        for r in paths:
            if r['role']=='commit_graph' and not r['last']:print('graph C',r['arm'],r['n'],r['over55'],r['compound'],r['lost'],round(r['p50'],2))
        for arm in Flow266.ARMS:
            sub=[x for x in flows if x['arm']==arm]
            assert sum(x['lost'] for x in paths if x['arm']==arm)==sum(x['status']=='late_gap' for x in sub)

if __name__=='__main__':
    for tag in sys.argv[1:]:Flow266.measure(tag)
