"""Natural backpressure on archived Commit transactions. Explicitly excludes injected workloads."""
from collections import defaultdict,Counter
import json
from real273 import Real273
LAB = Real273.LAB
EXPERIMENTS = Real273.EXPERIMENTS
rd = Real273.rd
sha = Real273.sha
require = Real273.require
save = Real273.save
records = Real273.records
quant = Real273.quant
PIN = Real273.PIN
from ledger265 import Ledger265
MODES = Ledger265.MODES
fetch = Ledger265.fetch
key = Ledger265.key
group = Ledger265.group
occupancy = Ledger265.occupancy
intersect = Ledger265.intersect
from fair265 import Fair265
ARMS = Fair265.ARMS
from transfer275 import Transfer275
OUT = Transfer275.OUT
M=1_000_000


class Recovery275:
    Fair265 = Fair265
    Ledger265 = Ledger265
    Real273 = Real273
    Transfer275 = Transfer275
    ARMS = ARMS
    Counter = Counter
    EXPERIMENTS = EXPERIMENTS
    LAB = LAB
    M = M
    MODES = MODES
    OUT = OUT
    PIN = PIN
    defaultdict = defaultdict
    fetch = fetch
    group = group
    intersect = intersect
    json = json
    key = key
    occupancy = occupancy
    quant = quant
    rd = rd
    records = records
    require = require
    save = save
    sha = sha

    @staticmethod
    def receipts(section,d,m,arm):
        z=Recovery275.rd(d/(m+'.batch.json'));c=Recovery275.rd(d/(m+'.client.json'))
        occupied=Recovery275.occupancy(z)
        events=Recovery275.fetch(d/m)
        tried=Recovery275.group(c['attempts'],lambda x:x[0])
        Recovery275.require(set(z['tx'])==set(c['tx'])==set(tried) and len(tried)==64,'transaction id coverage')
        by_lane=Recovery275.group([(t,v) for t,v in z['tx'].items()],lambda x:x[1]['lane'])
        ops=Recovery275.group(events,lambda r:key(r['session']))
        Recovery275.require(by_lane.keys()==ops.keys(),'session/tx coverage')
        table=[]
        for lane,rs in ops.items():
            ordered=sorted(rs,key=lambda x:x['start_ms'])
            cs=[(i,r) for i,r in enumerate(ordered) if r['op']=='commit']
            for version,((i,e),(tx,srv)) in enumerate(zip(cs,sorted(by_lane[lane],key=lambda x:x[1]['begin'][0]),strict=True),1):
                x=c['tx'][tx];tries=sorted(tried[tx],key=lambda v:v[2])
                Recovery275.require([(a[1],a[-1]) for a in tries]==[('begin',429)]*(len(tries)-2)+[('begin',200),('publish',200)],
                        'ambiguous begin or publish')
                Recovery275.require(e['published_version']==version and srv['retired'] and x['lane']==lane and e['input_tokens']==srv['tokens'],'commit identity')
                stamps=[x['begin'][0],tries[-2][2],*srv['begin'],tries[-2][3],x['begin'][1],x['publish'][0],tries[-1][2],
                        *srv['enqueue'],srv['settle'][0],*srv['publish'],srv['settle'][1],tries[-1][3],x['publish'][1]]
                Recovery275.require(stamps==sorted(stamps) and all(a[2]<a[3]<=b[2] for a,b in zip(tries,tries[1:])),'commit clock')
                rejected=tries[:-2]
                coverage=[sum(Recovery275.intersect(a[2],a[3],l,r) for l,r in occupied) for a in rejected]
                Recovery275.require(all(0<=us<=a[3]-a[2] for a,us in zip(rejected,coverage)),'double charge')
                nxt=ordered[i+1] if i+1<len(ordered) else None
                if nxt:
                    Recovery275.require(nxt['op']=='query' and nxt['start_ms']>=e['end_ms'],'successor order')
                table.append(dict(section=section,arm=arm,tx=tx,version=version,rejected=len(rejected),
                    overlap_full=sum(n>0 for n in coverage),covered_full=sum(n==a[3]-a[2] for a,n in zip(rejected,coverage)),
                    retry_wall_ms=(tries[-2][2]-tries[0][2])/Recovery275.M,rejected_http_ms=sum(a[3]-a[2] for a in rejected)/Recovery275.M,
                    begin_ms=(x['begin'][1]-x['begin'][0])/Recovery275.M,held_until_publish_ms=(srv['publish'][1]-srv['begin'][1])/Recovery275.M,
                    duration_ms=e['duration_ms'],next_query=int(bool(nxt)),
                    next_due_before_commit_end=int(bool(nxt) and nxt['at_ms']<e['end_ms']),
                    prior_finish_lag_ms=max(0,e['end_ms']-nxt['at_ms']) if nxt else None))
        Recovery275.require(len(table)==64,'commit count')
        return table



    @staticmethod
    def run():
        Recovery275.require(__debug__,'assertions required')
        rows=[];summary=[]
        for s,folder in [('268','wakeup268'),('271','chunk271e')]:
            selected=[]
            for m,a in zip(Recovery275.MODES,Recovery275.ARMS,strict=True):
                selected.extend(Recovery275.receipts(s,Recovery275.LAB/'results'/folder/'trial',m,a))
            rows.extend(selected)
            retry=[t for t in selected if t['rejected']]
            summary.append(dict(section=s,transactions=len(selected),eventual_published=len(selected),
                observed_rejections=sum(t['rejected'] for t in selected),affected_transactions=len(retry),
                overlap_two_active=sum(t['overlap_full'] for t in selected),fully_inside_two_active=sum(t['covered_full'] for t in selected),
                retries_max=max(t['rejected'] for t in selected),retry_wall_p99_ms=Recovery275.quant(t['retry_wall_ms'] for t in retry),
                begin_p99_ms=Recovery275.quant(t['begin_ms'] for t in selected),hold_p99_ms=Recovery275.quant(t['held_until_publish_ms'] for t in selected),
                commit_p99_ms=Recovery275.quant(t['duration_ms'] for t in selected),successors=sum(t['next_query'] for t in selected),
                successor_already_due=sum(t['next_due_before_commit_end'] for t in selected),
                successor_budget_elapsed=sum((t['prior_finish_lag_ms'] or 0)>120 for t in selected)))
        partial=Recovery275.EXPERIMENTS/'wildchat-merged-tiered8-restoreq'
        d=partial/'arrival';log=partial/'server.log'
        Recovery275.require(Recovery275.sha(d/'plan.jsonl')==Recovery275.PIN and Recovery275.sha(d/'events.jsonl')=='af82f18b73c1ed28d9bc65ef623799ee907cd96a0d8eee218742336a70e81cf8'
            and Recovery275.sha(log)=='9f91ff13feb893239a38e48a470fd59226ee2ca1632bce7c4bf235f0b0eb3947' and
            not Recovery275.rd(d/'run.json')['complete'] and not (d/'after.json').exists(),'incomplete archive identity')
        rs=Recovery275.records(d/'events.jsonl')
        Recovery275.require(all(t['ok'] for t in rs) and 'SIGTERM received' in log.read_text(errors='replace'),'shutdown evidence')
        info=dict(archives=summary,partial=dict(completed_events=len(rs),operations=dict(Recovery275.Counter(r['op'] for r in rs)),
                  final_snapshot=False,sigterm_observed=True,sender_unknown=True,no_latency_credit=True),
                  actual_recovery_proven=False,scope='HTTP begin 429 -> same transaction accepted -> contiguous publish only')
        Recovery275.save(Recovery275.OUT/'recovery.json',info);Recovery275.save(Recovery275.OUT/'transactions.csv',rows)
        return info



if __name__=='__main__':print(json.dumps(Recovery275.run(),indent=2))
