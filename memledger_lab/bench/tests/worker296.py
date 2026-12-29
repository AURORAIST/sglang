"""Join pre-generation exposure, worker opportunity, fence/status and client receipt.
No fabricated work, no intervention, no inference of a counterfactual benefit."""
from collections import Counter, defaultdict
from bisect import bisect_left
from pathlib import Path
import os, json, fcntl
from real273 import Real273
ROOT = Real273.ROOT
require = Real273.require
sha = Real273.sha
rd = Real273.rd
save = Real273.save
halves = Real273.halves
quant = Real273.quant
from evidence290 import Evidence290
e = Evidence290.e
M = Evidence290.M
SPEC = Evidence290.SPEC
REPEATS = Evidence290.REPEATS
from window278 import Window278
link = Window278.link
from window291 import Window291
check_inputs = Window291.check_inputs
from verify281 import Verify281
overlap = Verify281.overlap
from queue295 import Queue295
signal = Queue295.signal
verify_legacy = Queue295.verify_legacy
PRIOR = Queue295.OUT

OUT=ROOT/'docs/research/296-worker-receipts'


class Worker296:
    Evidence290 = Evidence290
    Queue295 = Queue295
    Real273 = Real273
    Verify281 = Verify281
    Window278 = Window278
    Window291 = Window291
    Counter = Counter
    M = M
    OUT = OUT
    PRIOR = PRIOR
    Path = Path
    REPEATS = REPEATS
    ROOT = ROOT
    SPEC = SPEC
    bisect_left = bisect_left
    check_inputs = check_inputs
    defaultdict = defaultdict
    e = e
    fcntl = fcntl
    halves = halves
    json = json
    link = link
    os = os
    overlap = overlap
    quant = quant
    rd = rd
    require = require
    save = save
    sha = sha
    signal = signal
    verify_legacy = verify_legacy

    @staticmethod
    def scan(tag,index,treated):
        mode=Worker296.REPEATS[index];t=Worker296.e.FOLDER/tag/'trial'
        rows,met,bs,pr,heads,pieces,outputs,cmap,choice,c,fs,z=Worker296.e.receipts(t,mode)
        h=z['handoff280'];info={x['uid']:x for x in h['terminal']}
        Worker296.require(h['treatment'] is treated and h['cap_ms']==4 and set(info)==set(outputs) and
                len(info)==len(h['terminal'])==164,'protocol or terminal coverage')
        cap=Worker296.rd(t/mode/'run.json')['parameters']['output_tokens']
        Worker296.require(cap==64 and met['query_steps']==0,'generation scope')
        w=z['window274'];attempts=Worker296.defaultdict(list);active={};predicted={};widths={};selection=[b[0] for b in bs]
        for a in w['attempt']:
            i=a[1]
            if i<len(bs):
                Worker296.require((i==0 or bs[i-1][5]<=a[0]) and a[0]<=bs[i][0],'late queue signal')
                attempts[i].append(a)
        for i,entry,exit,seq,slot,members in w['batch']:
            widths[i]=len(active)
            if not bs[i][8]:
                Worker296.require(set(active)=={row[0] for row in members} and len(members)==len(active),'live set')
                attempt=attempts[i][-1] if attempts[i] else None
                exposed=Worker296.signal(active,cap,attempt)
                for uid,(n,_,_) in active.items():
                    predicted[uid,n]=(exposed,bool(attempt and attempt[4]),
                        bool(attempt and attempt[3] is not None),all(v[0]+1==cap for v in active.values()))
            for uid,k,_,a,b,full,lim,n0,n1,done in members:
                if k=='C':continue
                Worker296.require(n1==n0+1 and ((k=='Q' and n0==0 and uid not in active) or
                        (k=='D' and active[uid][0]==n0)),'terminal progress')
                if done:active.pop(uid,None)
                else:active[uid]=(n1,bs[i][4],i)
        Worker296.require(not active and len(predicted)==sum(len(v)-1 for v in outputs.values()),'interval coverage')
        Worker296.require(all(not hit or n+1==len(outputs[uid]) for (uid,n),(hit,_,_,_) in predicted.items()),'early exposure')
        result=[];starts=[b[2] for b in bs];ends=[b[5] for b in bs]
        for uid,(r,times,f) in Worker296.link(rows,c,fs).items():
            item=info[uid];prev,i=outputs[uid][-2:];n=len(times)-1
            hit,queued,occupied,all_end=predicted[uid,n]
            deadline=times[-2]+55*Worker296.M;late=r['gaps_ms'][-1]>55
            Worker296.require(item['entry']==bs[i][4] and item['terminal']==bs[i][5] and
                    item['last']==bs[prev][4] and item['expires']==min(item['terminal']+4*Worker296.M,item['last']+55*Worker296.M),
                    'expiry receipt')
            Worker296.require([a[0] for a in f['controls']]==['fence','status'] and f['controls'][-1][4] is False,
                    'confirmation sequence')
            for op,lo,hi,ok,_,lane in f['controls']:
                Worker296.require(ok and lane==f['lane'] and lo<=item[op]<=hi,'mismatched control/worker stamps')
            fence,status=f['controls']
            Worker296.require(item['terminal']<=f['start']<=fence[1]<=item['fence']<=fence[2]<=status[1]<=
                    item['status']<=status[2]<=f['end']<=times[-1],'clock order')
            opp=item['opportunity'] is not None
            if opp:Worker296.require(item['terminal']<=item['opportunity']<item['expires'] and
                           item['opportunity']<=item['status'],'invalid opportunity')
            acted=bool(item['yields'])
            Worker296.require(acted==(opp and treated),'wrong handoff action')
            if acted:Worker296.require(item['opportunity']==item['first_yield']<=item['last_yield']<
                             min(item['expires'],item['status']),'late release')
            # Disjoint segments. The worker stamp is taken after dispatch returns.
            path=[('generation',item['terminal']),('to_fence_call',fence[1]),('to_worker_fence',item['fence']),
                  ('fence_reply',fence[2]),('to_status_call',status[1]),('to_worker_status',item['status']),
                  ('status_reply',status[2]),('to_visible',times[-1])]
            crossed=next((k for k,ts in path if ts>deadline),'on_time')
            ctl_span=item['status']-fence[1];work=Worker296.overlap(fence[1],item['status'],bs,starts,ends)
            Worker296.require(ctl_span>=sum(work.values()) and (crossed!='on_time')==late,'gap or overlap mismatch')
            reason=('exposed' if hit else 'early_eos' if n+1<cap else 'other_live' if not all_end else
                    'continuation' if occupied else 'no_prior_queue' if not queued else 'unexplained')
            # Model two distinct events. The cap ends the permitted yield, but does not settle a receipt.
            # At each later decision only a worker acknowledgment can clear the outstanding obligation.
            pending=[];expired_actions=[]
            until=Worker296.bisect_left(selection,item['status'],lo=i+1)
            for j in range(i+1,until):
                current=bs[j];t=current[0];kind=current[8] or 'D'
                Worker296.require(item['terminal']<=t<item['status'],'stale outstanding status')
                stage='waiting_status' if item['fence']<=t else 'waiting_fence'
                expired=t>=item['expires']
                pending.append((mode,j,kind,stage,expired,t>=deadline,current[5]>deadline))
                if acted and expired and kind!='D':
                    offset=lambda ts:round((ts-item['terminal'])/M,4)
                    expired_actions.append(dict(roles=kind,step_tokens=current[9],active_decode=widths[j],
                        first_yield_ms=offset(item['first_yield']),last_yield_ms=offset(item['last_yield']),
                        cap_ms=offset(item['expires']),fence_ms=offset(item['fence']),status_ms=offset(item['status']),
                        next_selection_ms=offset(t),run_begin_ms=offset(current[2]),result_entry_ms=offset(current[4]),
                        result_exit_ms=offset(current[5]),conservative_deadline_ms=offset(item['last']+55*Worker296.M),
                        true_deadline_ms=offset(deadline),visible_ms=offset(times[-1]),num_yields=item['yields'],
                        true_gap_ms=round(r['gaps_ms'][-1],4),late=late,remaining_at_select_ms=round((deadline-t)/Worker296.M,4),
                        conservative_remaining_ms=round((item['last']+55*Worker296.M-t)/Worker296.M,4),
                        prior_gap_max_ms=round(max(r['gaps_ms'][:-1],default=0),4),first_ok=Worker296.halves(r)[0]))
            result.append(dict(producer=(mode,i),pending=pending,expired_actions=expired_actions,predict=hit,opportunity=opp,acted=acted,late=late,
                    only_final=bool(late and Worker296.halves(r)[0] and max(r['gaps_ms'][:-1],default=0)<=55),
                    reason=reason,crossed=crossed,cap_ack=item['status']<=item['expires'],
                    fence_to_worker_ms=(item['fence']-fence[1])/Worker296.M,
                    status_to_worker_ms=(item['status']-status[1])/Worker296.M,
                    ack_ms=ctl_span/Worker296.M,overlap_ms=sum(work.values())/Worker296.M,
                    extensions_ms=sum(work[k] for k in ('C','CQ','Q'))/Worker296.M,
                    visible_ms=(times[-1]-item['status'])/Worker296.M))
        Worker296.require(len(result)==164 and all(r['reason']!='unexplained' for r in result),'unexplained feature')
        return result



    @staticmethod
    def summary(rows):
        signaled=[r for r in rows if r['predict']]
        actual=[r for r in rows if r['opportunity']]
        missed=[r for r in actual if not r['predict']]
        joined=[r for r in signaled if r['opportunity']]
        counts=lambda field,items:sum(int(v[field]) for v in items)
        spans={k:dict(median_ms=Worker296.quant([r[k] for r in actual],.5),p99_ms=Worker296.quant([r[k] for r in actual]))
               for k in ('fence_to_worker_ms','status_to_worker_ms','ack_ms','visible_ms')}
        overlap_ns=sum(r['overlap_ms'] for r in actual)
        ack=sum(r['ack_ms'] for r in actual)
        events=[entry for r in rows for entry in r['pending']]
        after=[q for q in events if q[4]]
        starts={q[:2] for q in events};expired={q[:2] for q in after}
        spans_pending=dict(request_batch_pairs=len(events),distinct_physical_batches=len(starts),
            expired_pairs=len(after),expired_physical_batches=len(expired),
            expired_extension_pairs=sum(e[2]!='D' for e in after),
            after_fence_pairs=sum(e[3]=='waiting_status' for e in events),
            expired_extension_after_fence=sum(e[2]!='D' and e[3]=='waiting_status' for e in after),
            crossed_while_in_batch=sum(not e[5] and e[6] for e in events),
            protected_then_expired_extensions=[v for r in rows for v in r['expired_actions']])
        return dict(pending=spans_pending,queries=len(rows),late=counts('late',rows),only_final=counts('only_final',rows),
            exposure=len(signaled),exposed_final_late=counts('late',signaled),actual_opportunity=len(actual),
            both=len(joined),signal_without_opportunity=len(signaled)-len(joined),opportunity_without_signal=len(missed),
            missed_reasons=dict(Worker296.Counter(r['reason'] for r in missed)),worker_action=counts('acted',actual),
            status_by_cap=counts('cap_ack',actual),opportunity_late=counts('late',actual),
            opportunity_only_final=counts('only_final',actual),stages=dict(Worker296.Counter(r['crossed'] for r in actual)),
            stages_for_all_late=dict(Worker296.Counter(r['crossed'] for r in rows if r['late'])),
            overlap_share_during_confirmation=round(overlap_ns/ack,6) if ack else None,
            extension_share_during_confirmation=round(sum(r['extensions_ms'] for r in actual)/ack,6) if ack else None,
            spans_at_opportunity=spans)



    @staticmethod
    def run(out=OUT):
        Worker296.require(__debug__ and Worker296.os.environ.get('CUDA_VISIBLE_DEVICES')=='','checked CPU process required')
        Worker296.require(Worker296.sha(Worker296.SPEC/'joint_pins.json')==Worker296.rd(Worker296.SPEC/'spec.json')['native_evidence']['pin_sha256'],'c receipt pins')
        Worker296.verify_legacy(Worker296.rd(Worker296.SPEC/'joint_pins.json'))
        Worker296.check_inputs()
        prior=Worker296.rd(Worker296.PRIOR/'summary.json')
        g=Worker296.rd(Worker296.PRIOR/'gate.json')
        Worker296.require(g['summaries']['docs/research/295-terminal-queue/summary.json']==Worker296.sha(Worker296.PRIOR/'summary.json') and
                Worker296.sha(Worker296.PRIOR/'protocol.json')==prior['protocol_sha256'],'invalid prior audit')
        groups={};per_run={}
        for name,tag,indices,on in [('c_control','c',(0,3),False),('c_handoff','c',(1,2),True),
                   ('e_clock','e',(0,1,2,3),True),('f_retry','f',(0,1,2,3),True),('g_preview','g',(0,1),True)]:
            joined=[]
            for i in indices:
                items=Worker296.scan(tag,i,on)
                joined.extend(items);per_run[name+'/'+Worker296.REPEATS[i]]=Worker296.summary(items)
            r=groups[name]=Worker296.summary(joined)
            if tag=='c':
                old=prior['per_group']['joint277_'+name]['change']
                # Count the actual triggering physical batches as well as their separate terminal streams.
                Worker296.require(len({v['producer'] for v in joined if v['predict']})==old['trigger'],
                        'window vs request coverage')
            Worker296.require(r['both']+r['opportunity_without_signal']==r['actual_opportunity'] and
                    r['both']+r['signal_without_opportunity']==r['exposure'] and
                    r['worker_action']==(r['actual_opportunity'] if on else 0),'state closure')
        doc=dict(schema='worker296.v1',source_sha256=Worker296.sha(Worker296.Path(__file__)),groups=groups,by_repeat=per_run,
            protocol='match prior cap+waiting signal to an actual worker opportunity, then status and client receipt',
            provision_only_after_receipt=True,prior_signal_is_action=False,worker_timestamp_after_dispatch=True,
            historical_only=True,joint290_worker_observed=False,policy_changed=False,promotion=False,
            performance_claim=False,independent_workload=False)
        if out is not None:
            out.mkdir(exist_ok=True,parents=True)
            Worker296.save(out/'summary.pending.json',doc);Worker296.os.replace(out/'summary.pending.json',out/'summary.json')
        return doc



if __name__=='__main__':
    from windows273 import Windows273
    CACHE = Windows273.CACHE
    os.environ['CUDA_VISIBLE_DEVICES']=''
    CACHE.mkdir(exist_ok=True,parents=True)
    with (CACHE/'audit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        doc=Worker296.run()
    for k,v in doc['groups'].items():
        print(k,v['pending'])
        if k.startswith('c_'):print(v['spans_at_opportunity'])
