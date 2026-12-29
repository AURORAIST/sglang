"""Bound time at the transaction limit using only original client/worker receipts.
A worker has not necessarily acquired a candidate slot when a client begins waiting.
No winner or speedup is inferred for an unobserved order.
"""
from collections import Counter,defaultdict
from real273 import Real273
ROOT = Real273.ROOT
LAB = Real273.LAB
sha = Real273.sha
require = Real273.require
rd = Real273.rd
save = Real273.save
quant = Real273.quant
from recovery275 import Recovery275
prior_receipts = Recovery275.receipts
from ledger265 import Ledger265
MODES = Ledger265.MODES
group = Ledger265.group
from trial280 import Trial280
LABELS = Trial280.LABELS
from windows273 import Windows273
PLAN = Windows273.PLAN
M=1_000_000
OUT=ROOT/'docs/research/283-admission-order'
PIN=ROOT/'docs/research/272-spec-goals/admission_pins.json'
RUNS={'268':'wakeup268','271':'chunk271e','281':'joint277/e'}


class Retry283:
    Ledger265 = Ledger265
    Real273 = Real273
    Recovery275 = Recovery275
    Trial280 = Trial280
    Windows273 = Windows273
    Counter = Counter
    LAB = LAB
    LABELS = LABELS
    M = M
    MODES = MODES
    OUT = OUT
    PIN = PIN
    PLAN = PLAN
    ROOT = ROOT
    RUNS = RUNS
    defaultdict = defaultdict
    group = group
    prior_receipts = prior_receipts
    quant = quant
    rd = rd
    require = require
    save = save
    sha = sha

    @staticmethod
    def verify():
        files=Retry283.rd(Retry283.PIN);expected=set()
        for sec,folder in Retry283.RUNS.items():
            t=Retry283.LAB/'results'/folder/'trial'
            expected.add(t/'config.json')
            for mode in Retry283.MODES:
                kinds=['client','batch']+(['notice'] if sec!='281' else [])
                expected.update(t/(mode+'.'+k+'.json') for k in kinds)
                expected.update(t/mode/k for k in ('events.jsonl','plan.jsonl','run.json','before.json','after.json'))
        base=Retry283.LAB/'results'
        Retry283.require(set(files)=={str(f.relative_to(base)) for f in expected} and len(files)==95,'admission file set')
        for f in expected:
            Retry283.require(f.resolve().is_relative_to(base.resolve()) and not f.is_symlink() and Retry283.sha(f)==files[str(f.relative_to(base))],
                    'changed admission input '+str(f.relative_to(base)))
            if f.name=='plan.jsonl':Retry283.require(Retry283.sha(f)==Retry283.PLAN,'wrong workload')
        return Retry283.sha(Retry283.PIN)



    @staticmethod
    def observe(d,m,c,z,sec,arm):
        # The old wakeup trial has exact delay boundaries. The newer clock trial does not.
        from observe283 import Observe283
        validate = Observe283.validate
        note=Retry283.rd(d/(m+'.notice.json'))
        schema=validate(c['tx'],z['tx'],c['attempts'],note['waits'])
        Retry283.require(schema['refusals']==len(note['waits']),'clock validator mismatch')
        by={r['tx']:r for r in Retry283.prior_receipts(sec,d,m,arm)}
        replies=Retry283.group([x for x in c['attempts'] if x[1]=='begin'],lambda x:x[0])
        ns={n[0]:n for n in note['notes']}
        Retry283.require(set(ns)==set(by)==set(z['tx'])==set(replies) and len(note['notes'])==64 and
                note['enabled']==arm.startswith('B'),'notice/receipt coverage')
        for h,t,at,busy,n,who in note['notes']:
            Retry283.require(z['tx'][h]['publish'][1]<=t<=at and busy in (0,1) and
                busy==sum(v['begin'][1]<=t<v['publish'][1] for v in z['tx'].values()),'bad publication signal')
        sleeps=Retry283.defaultdict(list);used=set();total=Retry283.Counter()
        for w in note['waits']:
            tx=w['tx'];j=w['index'];l,r=w['start'],w['end']
            rs=replies[tx];k=len(sleeps[tx])
            Retry283.require(w['eligible'] and j==k+1 and j<len(rs) and rs[k][4]==429 and
                    rs[k][3]<=l<=r<=rs[j][2] and w['deadline']==l+round(w['delay']*1e9),'unmatched timer')
            h=w['source']
            if w['woke']:
                Retry283.require(note['enabled'] and h and h not in used and ns[h][5]==tx and
                    ns[h][1:3]==[w['signal'],w['received']] and l<w['signal']<=w['received']<=r and
                    w['received']<w['deadline'],'bad correlated wake')
                used.add(h);total['woken']+=1
                total['refused_again_after_wake']+=int(rs[j][4]==429)
            else:Retry283.require(not h,'uncorrelated release')
            sleeps[tx].append((l,r))
            total['sleep_ns']+=r-l
            total['rejected_http_ns']+=rs[k][3]-rs[k][2]
            total['returns_during_sleep']+=sum(l<v['publish'][1]<r for v in z['tx'].values())
        for h,row in by.items():
            Retry283.require(len(sleeps[h])==row['rejected']==len(replies[h])-1,'attempt count')
            Retry283.require(c['tx'][h]['begin'][0]<=replies[h][0][2] and replies[h][-1][2]<=z['tx'][h]['begin'][0],
                    'HTTP outside client begin')
        total['http429']=sum(map(len,sleeps.values()))
        total['retried_tx']=sum(bool(v) for v in sleeps.values())
        return dict(sleeps),{h:v[0][3] for h,v in replies.items() if len(v)>1},total



    @staticmethod
    def analyze(sec,folder,m,arm,*,clock_source=None):
        d=Retry283.LAB/'results'/folder/'trial'
        Retry283.require(Retry283.rd(d/'config.json')['MEMT_MAX_INFLIGHT_COMMITS']=='2','limit changed')
        c=Retry283.rd(d/(m+'.client.json'));z=Retry283.rd(d/(m+'.batch.json'))
        worker=z['tx'];client=c['tx']
        Retry283.require(not z['overflow'] and set(worker)==set(client) and len(worker)==64,'transaction scope')
        detailed=sec!='281' or clock_source is not None
        if clock_source is not None:sleeps,first,counts=clock_source(d,m,c,z,sec,arm)
        elif detailed:sleeps,first,counts=Retry283.observe(d,m,c,z,sec,arm)
        else:
            Retry283.require('attempts' not in c and not (d/(m+'.notice.json')).exists(),'unexpected archive coverage')
            sleeps={};first={};counts=Retry283.Counter()
        # The same client control boundary is used for all arms, independent of the HTTP logger.
        call={h:r['begin'][0] for h,r in client.items()}
        enter={h:r['begin'][0] for h,r in worker.items()}
        end={h:r['begin'][1] for h,r in worker.items()}
        pub={h:r['publish'] for h,r in worker.items()}
        for h,v in worker.items():
            Retry283.require(v['retired'] and v['lane']==client[h]['lane'] and call[h]<=enter[h]<=end[h]<=client[h]['begin'][1]
                <=client[h]['publish'][0]<=pub[h][0]<=pub[h][1]<=client[h]['publish'][1],'unclosed lifetime')
            Retry283.require(v['busy']==sum(end[x]<=enter[h]<pub[x][1] for x in worker if x!=h) and v['busy'] in (0,1),
                    'worker transaction counter mismatch')
        # Exact physical transition is inside the begin/publish calls. Bound it on both sides.
        changes=Retry283.defaultdict(list)
        for h in worker:
            for kind,a,b in [('waiting',call[h],enter[h]),('certain',end[h],pub[h][0]),('possible',enter[h],pub[h][1])]:
                if a<b:changes[a].append((kind,h,True));changes[b].append((kind,h,False))
            for x,y in sleeps.get(h,()):
                if x<y:changes[x].append(('asleep',h,True));changes[y].append(('asleep',h,False))
        active=Retry283.defaultdict(set);wall=Retry283.Counter();acc=Retry283.defaultdict(Retry283.Counter);last=min(changes)
        for t,items in sorted(changes.items()):
            certain=active['certain'];possible=active['possible'];waiting=active['waiting'];asleep=active['asleep']
            Retry283.require(certain<=possible and len(possible)<=2 and asleep<=waiting and not waiting&possible,'nonserial occupancy')
            phase='full' if len(certain)==2 else ('below' if len(possible)<2 else 'boundary')
            dt=t-last
            if waiting:
                wall[phase]+=dt
                if detailed and waiting==asleep:wall[phase+'_all_asleep']+=dt
                for h in waiting:acc[h][phase]+=dt
            for h in asleep:acc[h]['sleep_'+phase]+=dt
            for k,h,add in items:
                if add:active[k].add(h)
                else:active[k].remove(h)
            last=t
        Retry283.require(not any(active.values()),'open sweep interval')
        details=[];winners=set();losers=set();pairs=Retry283.Counter()
        for i,h in enumerate(sorted(worker,key=enter.get),1):
            a=acc[h];dur=enter[h]-call[h]
            Retry283.require(sum(a[k] for k in ('full','below','boundary'))==dur,'begin partition')
            younger=[x for x in worker if call[h]<call[x] and end[x]<enter[h]]
            # A strict inversion needs both client order and a later worker success before the older attempt.
            winners.update(younger)
            if younger:losers.add(h)
            pairs['inversions']+=len(younger)
            after=[x for x in younger if h in first and first[h]<call[x]]
            during=[x for x in after if any(l<=enter[x] and end[x]<=r for l,r in sleeps[h])]
            pairs['later_after_refusal']+=len(after)
            pairs['accepted_during_sleep']+=len(during)
            pairs['fresh_during_sleep']+=sum(not sleeps[x] for x in during)
            details.append(dict(section=sec,arm=arm,accepted_order=i,input_tokens=worker[h]['tokens'],
                begin_wait_ms=round(dur/Retry283.M,6),full_ms=round(a['full']/Retry283.M,6),below_ms=round(a['below']/Retry283.M,6),
                boundary_ms=round(a['boundary']/Retry283.M,6),later_accepted_first=len(younger),
                attempts_429=len(sleeps[h]) if detailed else None,later_after_refusal=len(after) if detailed else None,
                later_accepted_in_sleep=len(during) if detailed else None,
                sleep_full_ms=round(a['sleep_full']/Retry283.M,6) if detailed else None,
                sleep_below_ms=round(a['sleep_below']/Retry283.M,6) if detailed else None,
                sleep_boundary_ms=round(a['sleep_boundary']/Retry283.M,6) if detailed else None))
        Retry283.require(not detailed or sum(sum(v['sleep_'+k] for k in ('full','below','boundary')) for v in acc.values())
                ==counts['sleep_ns'],'timer duration conservation')
        by_phase={k:sum(v[k] for v in acc.values()) for k in ('full','below','boundary','sleep_full','sleep_below','sleep_boundary')}
        Retry283.require(all(by_phase[k]>=wall[k] for k in ('full','below','boundary')),'wall clock duplication')
        obs=dict(section=sec,arm=arm,transactions=64,attempt_clocks=detailed,affected_older=len(losers),
                distinct_later=len(winners),inversions=pairs['inversions'],max_later=max(v['later_accepted_first'] for v in details),
                wait_ms=round(sum(enter[h]-call[h] for h in worker)/Retry283.M,6),
                **{k+'_ms':round(by_phase[k]/Retry283.M,6) for k in ('full','below','boundary')},
                **{'wall_'+k+'_ms':round(wall[k]/Retry283.M,6) for k in ('full','below','boundary')},
                **{k:counts[k] if detailed else None for k in ('http429','retried_tx','woken','refused_again_after_wake','returns_during_sleep')},
                **{k:pairs[k] if detailed else None for k in ('later_after_refusal','accepted_during_sleep','fresh_during_sleep')},
                **{k+'_ms':round(by_phase[k]/Retry283.M,6) if detailed else None for k in ('sleep_full','sleep_below','sleep_boundary')},
                rejected_http_ms=round(counts['rejected_http_ns']/Retry283.M,6) if detailed else None,
                sleep_ms=round(counts['sleep_ns']/Retry283.M,6) if detailed else None,
                wall_below_all_asleep_ms=round(wall['below_all_asleep']/Retry283.M,6) if detailed else None)
        return obs,details



    @staticmethod
    def run(out=OUT):
        from observe283 import Observe283
        dry_attach = Observe283.dry_attach
        from gate282 import Gate282
        verify_clock = Gate282.verify
        Retry283.require(dry_attach() and verify_clock(Retry283.rd(Retry283.PIN.parent/'arrival_pins.json')),'clock manifest or observer')
        pin=Retry283.verify();summary=[];table=[]
        for sec,folder in Retry283.RUNS.items():
            for mode,arm in zip(Retry283.MODES,Retry283.LABELS,strict=True):
                info,data=Retry283.analyze(sec,folder,mode,arm);summary.append(info);table.extend(data)
        Retry283.require(len(summary)==12 and len(table)==768 and sum(r['http429'] or 0 for r in summary)==754,'coverage')
        totals=[]
        for sec in Retry283.RUNS:
            arms=[r for r in summary if r['section']==sec]
            item=dict(section=sec)
            for k in arms[0]:
                if k in ('section','arm','attempt_clocks'):continue
                vals=[r[k] for r in arms]
                item[k]=None if any(x is None for x in vals) else (max(vals) if k=='max_later' else round(sum(vals),6))
            totals.append(item)
        from pressure283 import Pressure283
        activities = Pressure283.run
        pressure=activities(summary,out)
        result=dict(pressure=pressure,pins_sha256=pin,sections=totals,transactions=len(table),audited_429=sum(r['http429'] or 0 for r in summary),
                    live_recorder_validated=False,coverage_281='no attempt timing',admission_feasible_unknown=True,benefit_claim=False)
        if out is not None:
            Retry283.save(out/'arms.csv',summary);Retry283.save(out/'orders.csv',table);Retry283.save(out/'summary.json',result)
        return result


if __name__=='__main__':
    import json
    print(json.dumps(Retry283.run(),indent=2))
