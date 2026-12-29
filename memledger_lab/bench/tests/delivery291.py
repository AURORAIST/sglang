"""Join generation end, control confirmations and final client delivery on joint290.
No policy or timing changes. Only the first native scheduling attempt while confirmation
is still outstanding is classified. The RPC end is an offline proxy, not a worker receipt.
"""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import json
from evidence290 import Evidence290
T = Evidence290.T
REPEATS = Evidence290.REPEATS
M = Evidence290.M
evidence = Evidence290.evidence
e = Evidence290.e
ROOT = Evidence290.ROOT
require = Evidence290.require
save = Evidence290.save
ident = Evidence290.ident
halves = Evidence290.halves
ttft = Evidence290.ttft
quant = Evidence290.quant
from window278 import Window278
link = Window278.link
from verify281 import Verify281
overlap = Verify281.overlap
from boundary279 import Boundary279
role_at = Boundary279.role_at

OUT=ROOT/'docs/research/291-window-correction'
HOLD_NS=4*M  # Existing 280 diagnostic. No new cutoff chosen from outcomes.


class Delivery291:
    Boundary279 = Boundary279
    Evidence290 = Evidence290
    Verify281 = Verify281
    Window278 = Window278
    Counter = Counter
    HOLD_NS = HOLD_NS
    M = M
    OUT = OUT
    REPEATS = REPEATS
    ROOT = ROOT
    T = T
    bisect_left = bisect_left
    bisect_right = bisect_right
    defaultdict = defaultdict
    e = e
    evidence = evidence
    halves = halves
    ident = ident
    json = json
    link = link
    overlap = overlap
    quant = quant
    require = require
    role_at = role_at
    save = save
    ttft = ttft

    @staticmethod
    def scan(m):
        rows,a,bs,pr,heads,pieces,outputs,cmap,choice,c,fs,z=Delivery291.e.receipts(Delivery291.T,m)
        joined=Delivery291.link(rows,c,fs);w=z['window274']
        starts=[b[2] for b in bs];ends=[b[5] for b in bs]
        attempts=w['attempt'];dates=[x[0] for x in attempts]
        Delivery291.require(dates==sorted(dates),'attempt clocks')
        active=set();before=[];done={}
        for i,entry,exit,seq,slot,members in w['batch']:
            before.append(frozenset(active))
            for h,k,*_,finished in members:
                if k=='C':continue
                if k=='Q':active.add(h)
                if finished:active.remove(h);done[h]=exit
        before.append(frozenset(active))
        Delivery291.require(len(done)==164 and not active,'retirement trace')
        results=[]
        for h,(r,times,f) in joined.items():
            Delivery291.require(len(times)>=2 and len(times)==len(outputs[h]),'unmeasured terminal')
            prev,i=outputs[h][-2:]
            enter,exit=bs[i][4:6]
            Delivery291.require(enter<=exit==done[h]<=f['start']<=f['end']<=times[-1] and
                    times[-2]<=times[-1] and Delivery291.role_at(exit,done[h])=='no_more_decode','terminal ordering')
            controls=f['controls']
            Delivery291.require([x[0] for x in controls]==['fence','status'] and controls[-1][4] is False and
                    all(x[3] and x[5]==f['lane'] for x in controls),'terminal confirmation')
            fence,status=controls
            Delivery291.require(f['start']<=fence[1]<=fence[2]<=status[1]<=status[2]<=f['end'],'RPC order')
            due=times[-2]+55*Delivery291.M
            conservative=bs[prev][4]+55*Delivery291.M
            gap=r['gaps_ms'][-1]
            terminal_late=gap>55
            first,stream=Delivery291.halves(r)
            isolated=first and terminal_late and all(g<=55 for g in r['gaps_ms'][:-1])
            j=Delivery291.bisect_left(dates,exit)
            occupied=Delivery291.overlap(f['start'],f['end'],bs,starts,ends)
            span=f['end']-f['start']
            # Only count simultaneous wall time once per affected query. Never add overlaps to the RPC span.
            busy=sum(occupied.values())
            hit='no_attempt';match=False;priority='none';candidate=None;at_risk_heads=0;due_heads=0
            if j<len(attempts) and dates[j]<f['end']:
                t,k,seq,slot,queued=attempts[j]
                Delivery291.require(i<k<=len(bs) and t>=exit and (k==len(bs) or t<=bs[k][2]),'lookahead in attempt')
                candidate=j
                if slot is not None:hit='occupied_slot'
                elif before[k]:hit='active_decode'
                elif not queued:hit='empty_queue'
                elif t>=min(conservative,exit+Delivery291.HOLD_NS):hit='beyond_window'
                else:
                    hit='within_existing_window';match=True
                    # Queued IDs are known, but the actual head snapshots below are later.
                    # Used only for ex-post contention diagnostics, never in the match predicate.
                    prior=[hd for uid in queued if uid in joined for hd in heads[uid][:1]]
                    at_risk_heads=sum(hd[-1] is not None and t<hd[-1]<=t+Delivery291.HOLD_NS for hd in prior)
                    due_heads=sum(hd[-1] is not None and hd[-1]<=t for hd in prior)
                    priority=''.join(sorted(set('C' if u in cmap else 'Q' if u in joined else '?' for u in queued)))
            late_at='ok'
            if terminal_late:
                late_at=next((name for name,stamp in [('native_result',enter),('result_processing',exit),
                    ('before_finish',f['start']),('fence',fence[2]),('before_status',status[1]),('status',status[2]),
                    ('finish',f['end']),('post_finish',times[-1])] if stamp>due),'clock_difference')
            results.append(dict(run=m,turn_key=Delivery291.ident(r),n_tokens=len(times),first_ok=int(first),gap_ok=int(stream),
                final_gap_ms=gap,late=int(terminal_late),sole_failure=int(isolated),deadline_stage=late_at,
                crossed_before_end=int(exit>due),crossed_by_finish=int(f['end']>due),
                gap_clock_disagreement=int((times[-1]>due)!=terminal_late),remaining_at_exit_ms=(due-exit)/Delivery291.M,
                result_to_visible_ms=(times[-1]-enter)/Delivery291.M,fence_ms=(fence[2]-fence[1])/Delivery291.M,
                status_ms=(status[2]-status[1])/Delivery291.M,confirm_ms=span/Delivery291.M,busy_ms=busy/Delivery291.M,overlap_majority=int(2*busy>span),
                commit_overlap_ms=(occupied['C']+occupied['CQ'])/Delivery291.M,query_only_overlap_ms=occupied['Q']/Delivery291.M,
                decode_overlap_ms=occupied['D']/Delivery291.M,any_extend=int(occupied['C']+occupied['CQ']+occupied['Q']>0),
                trigger=hit,matched=int(match),attempt=candidate,queue_kind=priority,
                queued_past_due=due_heads,queued_deadline_within_4ms=at_risk_heads))
        return results



    @staticmethod
    def summary(rows):
        matched=[x for x in rows if x['matched']]
        isolated=[x for x in rows if x['sole_failure']]
        late=[x for x in rows if x['late']]
        return dict(queries=len(rows),late=len(late),isolated=len(isolated),triggered=len(matched),
            distinct_attempts=len({(x['run'],x['attempt']) for x in matched}),
            triggered_late=sum(x['late'] for x in matched),triggered_on_time=sum(1-x['late'] for x in matched),
            isolated_triggered=sum(x['matched'] for x in isolated),isolated_early_stop=sum(x['n_tokens']<64 for x in isolated),
            isolated_covered_by_length=sum(x['n_tokens']==64 for x in isolated),
            matched_queue_kinds=dict(Delivery291.Counter(x['queue_kind'] for x in matched)),
            matched_with_queued_expired=sum(x['queued_past_due']>0 for x in matched),
            matched_with_queued_near=sum(x['queued_deadline_within_4ms']>0 for x in matched),
            isolated_trigger_reasons=dict(Delivery291.Counter(x['trigger'] for x in isolated)),
            isolated_late_stages=dict(Delivery291.Counter(x['deadline_stage'] for x in isolated)),
            isolated_already_expired=sum(x['crossed_before_end'] for x in isolated),
            isolated_expired_by_confirm=sum(x['crossed_by_finish'] for x in isolated),
            isolated_major_overlap=sum(x['overlap_majority'] for x in isolated),
            isolated_any_extend=sum(x['any_extend'] for x in isolated),
            isolated_confirm_p50_ms=Delivery291.quant((x['confirm_ms'] for x in isolated),.5),
            isolated_remaining_p50_ms=Delivery291.quant((x['remaining_at_exit_ms'] for x in isolated),.5),
            isolated_confirm_p99_ms=Delivery291.quant(x['confirm_ms'] for x in isolated),
            other_on_time_overlapping_extension=sum(x['any_extend'] and not x['late'] for x in rows),
            gap_clock_disagreements=sum(x['gap_clock_disagreement'] for x in rows))



    @staticmethod
    def run(out=OUT):
        Delivery291.evidence()
        data=[r for m in Delivery291.REPEATS for r in Delivery291.scan(m)]
        s=dict(schema='terminal291.v1',all=Delivery291.summary(data),by_run=[Delivery291.summary([r for r in data if r['run']==m]) for m in Delivery291.REPEATS],
            wait_ns_from_previous_section=Delivery291.HOLD_NS,service_finish_pending_proxy=True,dispatch_permission=False,
            capacity_credit=False,causal_benefit=False,changed_policy=False)
        Delivery291.require(s['all']['queries']==656 and s['all']['gap_clock_disagreements']==0,'clock/denominator')
        if out is not None:
            Delivery291.save(out/'terminal_windows.csv',data);Delivery291.save(out/'terminal.json',s)
        return s



if __name__=='__main__':print(json.dumps(Delivery291.run()['all'],ensure_ascii=False,indent=2))

