"""Audit early-arrival clocks from real VDQ, worker, SessionService and benchmark records."""
from collections import Counter,defaultdict
from bisect import bisect_left,bisect_right
from real273 import Real273
rd = Real273.rd
records = Real273.records
save = Real273.save
require = Real273.require
quant = Real273.quant
halves = Real273.halves
ttft = Real273.ttft
from evidence277 import Evidence277
receipts = Evidence277.receipts
FOLDER = Evidence277.FOLDER
ROOT = Evidence277.ROOT
M = Evidence277.M
MODES = Evidence277.MODES
from window278 import Window278
link = Window278.link
from ledger265 import Ledger265
key = Ledger265.key
ident = Ledger265.ident
OUT=ROOT/'docs/research/281-arrival-clock'
ARMS=['A1','B1','B2','A2']


class Verify281:
    Evidence277 = Evidence277
    Ledger265 = Ledger265
    Real273 = Real273
    Window278 = Window278
    ARMS = ARMS
    Counter = Counter
    FOLDER = FOLDER
    M = M
    MODES = MODES
    OUT = OUT
    ROOT = ROOT
    bisect_left = bisect_left
    bisect_right = bisect_right
    defaultdict = defaultdict
    halves = halves
    ident = ident
    key = key
    link = link
    quant = quant
    rd = rd
    receipts = receipts
    records = records
    require = require
    save = save
    ttft = ttft

    @staticmethod
    def overlap(lo,hi,bs,starts,ends):
        out=Verify281.Counter()
        Verify281.require(lo<=hi,'backwards interval')
        for i in range(Verify281.bisect_right(ends,lo),Verify281.bisect_left(starts,hi)):
            kind=''.join(sorted(set(bs[i][8]))) or 'D'
            out[kind]+=max(0,min(hi,ends[i])-max(lo,starts[i]))
        Verify281.require(sum(out.values())<=hi-lo,'overlap charged twice')
        return out



    @staticmethod
    def observe(t,m,*,early):
        rows,met,bs,pr,heads,pieces,outputs,cmap,choice,c,fs,z=Verify281.receipts(t,m)
        obs=z['arrival281']
        Verify281.require(obs['mode']==m and obs['earlier']==early and c['clock281']['clock']==obs['clock'],'clock identity')
        base=c['clock281']['origin']
        Verify281.require(type(base) is int and base>0 and set(c['clock281']['lanes'])==set(c['lanes']),'benchmark origin')
        Verify281.require(set(obs['receipts'])==set(outputs)==set(obs['queued'])==set(obs['settled']),'missing successful prepare')
        Verify281.require(z['handoff280']['treatment'] is True and z['handoff280']['cap_ms']==4,'terminal window drift')
        w=z['window274']
        lookup={r[0]:r for r in w['search']};details={r[0]:r for r in z['decisions278']}
        instances={};counters=Verify281.Counter();data={};records0=[]
        starts=[b[2] for b in bs];ends=[b[5] for b in bs]
        commits=Verify281.defaultdict(list)
        for r in rows:
            if r['op']!='query':commits[Verify281.key(r['session'])].append((r['end_ms'],r['published_version']))
        for h,(r,ts,f) in Verify281.link(rows,c,fs).items():
            a=obs['receipts'][h]
            lane=a['lane']
            Verify281.require(lane==f['lane'] and a['instance']==f['instance']==instances.setdefault(lane,a['instance']),'instance identity')
            expected=max([v for end,v in commits.get(lane,[]) if end<=r['start_ms']]+[0])
            Verify281.require(expected==a['version'],'unauthorized pre-publish read')
            start=base+round(r['start_ms']*Verify281.M)
            query=base+round(r['query_call_ms']*Verify281.M)
            arrivals=[a[k] for k in ('arrived','started','sent','entry','prepared','returned')]
            service,after_restore,sent,entry,prepared,returned=arrivals
            Verify281.require(f['clock281'][:2]==[service,after_restore] and len(obs['queued'][h])==1,'service observation')
            admitted=f['clock281'][2];queued=obs['queued'][h][0]
            planner,guard,sample=obs['settled'][h]
            proposal=service if early else prepared
            Verify281.require(planner==guard and abs(planner-proposal)<=1 and all(abs(x[2]-proposal)<=1 for x in heads[h]),'arrival not applied')
            seq,now,arrival,fee,live,selected,ok,due=next(x for x in heads[h] if x[0]==choice[h])
            eligible=heads[h][0][1];i=outputs[h][0]
            result=bs[i][4]
            chain=[start,query,*arrivals,admitted,queued,sample,eligible,now,bs[i][2],result,ts[0]]
            Verify281.require(all(x<=y for x,y in zip(chain,chain[1:])),'clock order '+str([j for j,(x,y) in enumerate(zip(chain,chain[1:])) if x>y]))
            Verify281.require(abs(due-proposal-120*Verify281.M)<=2 and lookup[seq][-1]==h,'effective budget')
            target=base+round(r['first_token_ms']*Verify281.M)
            callback_error=(target-ts[0])/Verify281.M
            first,stream=Verify281.halves(r)
            Verify281.require(abs((target-start)/Verify281.M-Verify281.ttft(r))<.00001,'official clock changed')
            wait=Verify281.overlap(sent,entry,bs,starts,ends)
            late=entry>start+120*Verify281.M
            present=lookup[seq][4]
            continuing=any(x in cmap and pieces[x][0][0]<i for x in present)
            zero=details[seq][1]['best_loss']==0
            durations=[(b-a)/Verify281.M for a,b in zip(chain,chain[1:])]
            names=['lease_and_setup','request_to_service','before_started','to_enqueue','control_wait','dispatch_to_prepare',
                   'worker_prepare','reply_to_admission','admitted_to_native','queued_to_sample','sample_to_head',
                   'eligible_to_choice','choice_to_run','run_to_result','result_to_callback']
            Verify281.require(len(durations)==len(names) and abs(sum(durations)+callback_error-Verify281.ttft(r))<.00001,'unassigned duration')
            values=dict(zip(names,durations,strict=True))
            values.update(ttft=Verify281.ttft(r),pre_planner=(proposal-start)/Verify281.M,
                  pre_worker=(prepared-start)/Verify281.M,callback_error=callback_error,
                  control_D=wait['D']/Verify281.M,control_C=wait['C']/Verify281.M,control_Q=wait['Q']/Verify281.M,
                  control_CQ=wait['CQ']/Verify281.M,control_other=(entry-sent-sum(wait.values()))/Verify281.M,
                  control_busy=sum(wait.values())/Verify281.M,local_budget_left=(due-now)/Verify281.M,
                  client_budget_left=(start+120*Verify281.M-now)/Verify281.M)
            flags=dict(crossed_before_worker=prepared>start+120*Verify281.M,first_miss=not first,stream_miss=not stream,
                       strict=first and stream,overdue_by_choice=now>due,new_arrival=early,
                       late_but_local_ok=not first and ts[0]<=due,
                       after_clock_only=not first and ts[0]<=service+120*Verify281.M,
                       prepared_clock_only=not first and ts[0]<=prepared+120*Verify281.M,
                       risky_wait=entry-sent>40*Verify281.M,has_continuation=continuing,
                       has_commit='C' in bs[i][8],zero_loss=zero,
                       fresh_zero=zero and now<=due,
                       fresh_zero_wrong_clock=zero and now<=due and not first and ts[0]<=due,
                       fresh_zero_cross_local=zero and now<=due<ts[0],
                       official_callback_flip=first!=(ts[0]<=start+120*Verify281.M))
            record=dict(arm=Verify281.ARMS[Verify281.MODES.index(m)],**flags,**{k:round(v,6) for k,v in values.items()})
            data[Verify281.ident(r)]=record;records0.append(record)
            counters.update({k:int(v) for k,v in flags.items()})
            counters['overlap_dominates_long_wait']+=int(flags['risky_wait'] and 2*sum(wait.values())>entry-sent)
        Verify281.require(len(instances)==40 and len(set(instances.values()))==40 and len(data)==len(outputs)==164,'clock cardinality')
        brief=dict(arm=Verify281.ARMS[Verify281.MODES.index(m)],n=len(data),**counters)
        for k in values:
            vals=[v[k] for v in records0]
            brief.update({k+'_p50':Verify281.quant(vals,.5),k+'_p99':Verify281.quant(vals,.99)})
        brief['callback_abs_max']=max(abs(x['callback_error']) for x in records0)
        brief['control_total_ms']=round(sum(x['control_wait'] for x in records0),4)
        brief['control_busy_ms']=round(sum(x['control_busy'] for x in records0),4)
        return brief,data

