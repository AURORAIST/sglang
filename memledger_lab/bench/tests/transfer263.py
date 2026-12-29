"""Apply the same non-compensating requirements to stage delays and paired tenant outcomes."""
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
import csv
class Transfer263:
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
    csv = csv

    @staticmethod
    def table(o,name):
        with (o/(name+'.csv')).open() as f:return list(Transfer263.csv.DictReader(f))

    @staticmethod
    def report(tag):
        d,o=Transfer263.loc(tag)
        rows=Transfer263.table(o,'metrics')
        stats={r['arm']:r for r in rows}
        qr=Transfer263.table(o,'queries');cr=Transfer263.table(o,'commits')
        m=Transfer263.table(o,'matched')
        tests=[];delays=[];debts=[]
        def gate(pair,metric,a,b):
            tests.append(dict(pair=pair,metric=metric,reference=a,candidate=b,delta=b-a,non_regression=int(b<=a)))
        for label,i,j in [('AB','A1','B1'),('BA','A2','B2')]:
            if i not in stats or j not in stats:continue
            a,b=stats[i],stats[j]
            for name in ('planned_end_p99','planned_commit_p99','hold_ms','full_ms','commit_ms','query_ms','late_first','lost_gap'):
                gate(label,name,float(a[name]),float(b[name]))
            for scope in ('all','exact'):
                r=next(r for r in m if r['scope']==scope and r['pair']==label)
                gate(label,scope+'_tenants_net_loss',0,int(r['lost_net']))
                gate(label,scope+'_worst_mean_ratio',1.,float(r['worst_ratio']))
                gate(label,scope+'_end_p99',float(r['end_a']),float(r['end_b']))
                r=next(t for t in Transfer263.table(o,'switches') if t['pair']==label and t['scope']==scope and t['metric']=='strict')
                gate(label,scope+'_new_violation',0,int(r['regressed']))
            for code,rs,components in [('Q',qr,['pre','waiting','execute','first_reply']),('C',cr,['to_begin','begin','segments','to_queue','first_wait','own_run','between','after_run','settle','ack','post'])]:
                left={x['id']:x for x in rs if x['arm']==i};right={x['id']:x for x in rs if x['arm']==j}
                assert left.keys()==right.keys()
                total='ttft' if code=='Q' else 'duration'
                for k in sorted(left):
                    l,r=left[k],right[k];delta={c:float(r[c])-float(l[c]) for c in components}
                    top=max(delta,key=delta.get);cost=float(r[total])-float(l[total])
                    assert abs(cost-sum(delta.values()))<4e-2
                    delays.append(dict(pair=label,op=code,id=k,tenant=l['tenant'],ref=float(l[total]),trial=float(r[total]),delta=cost,
                        main_increase=top if cost>0 else '',stage_increase=delta[top] if cost>0 else 0))
                for c in components:
                    x=[float(r[c]) for r in left.values()];y=[float(r[c]) for r in right.values()]
                    debts.append(dict(pair=label,op=code,component=c,ref_sum=sum(x),cand_sum=sum(y),change=sum(y)-sum(x),ref95=Transfer263.q(x,.95),cand95=Transfer263.q(y,.95),
                        ref99=Transfer263.q(x),cand99=Transfer263.q(y),slower=sum(float(right[k][c])>float(left[k][c]) for k in left)))
        if tests:
            Transfer263.save(o/'transfer.csv',tests);Transfer263.save(o/'delays.csv',delays);Transfer263.save(o/'component.csv',debts)
            for pair in ['AB','BA']:
                print(pair,'additional checks failed',[(r['metric'],round(r['reference'],2),round(r['candidate'],2)) for r in tests if r['pair']==pair and not r['non_regression']])
                print(pair,'slower by stage',Transfer263.Counter((x['op'],x['main_increase']) for x in delays if x['pair']==pair and x['delta']>0))

if __name__=='__main__':
    for tag in sys.argv[1:]:Transfer263.report(tag)
