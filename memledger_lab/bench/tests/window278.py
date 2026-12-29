"""Enumerate actual planner options and join chosen actions to real receipts only."""
from bisect import bisect_right
from collections import Counter,defaultdict
from pathlib import Path
from statistics import median
import argparse,csv,gzip,json,os,tempfile
from real273 import Real273
ROOT = Real273.ROOT
LAB = Real273.LAB
rd = Real273.rd
records = Real273.records
require = Real273.require
save = Real273.save
sha = Real273.sha
quant = Real273.quant
ttft = Real273.ttft
from evidence277 import Evidence277
FOLDER = Evidence277.FOLDER
OUT = Evidence277.OUT
receipts = Evidence277.receipts
MODES = Evidence277.MODES
M = Evidence277.M
audit = Evidence277.audit
analyze = Evidence277.analyze
from ledger265 import Ledger265
key = Ledger265.key
group = Ledger265.group
ident = Ledger265.ident
import re

DETAIL=ROOT/'docs/research/278-window-receipts'
CACHE=LAB/'results/audit278'


class Window278:
    Evidence277 = Evidence277
    Ledger265 = Ledger265
    Real273 = Real273
    CACHE = CACHE
    Counter = Counter
    DETAIL = DETAIL
    FOLDER = FOLDER
    LAB = LAB
    M = M
    MODES = MODES
    OUT = OUT
    Path = Path
    ROOT = ROOT
    analyze = analyze
    argparse = argparse
    audit = audit
    bisect_right = bisect_right
    csv = csv
    defaultdict = defaultdict
    group = group
    gzip = gzip
    ident = ident
    json = json
    key = key
    median = median
    os = os
    quant = quant
    rd = rd
    re = re
    receipts = receipts
    records = records
    require = require
    save = save
    sha = sha
    tempfile = tempfile
    ttft = ttft

    @staticmethod
    def link(rows,c,fs,*,expected=164):
        result={}
        for lane,arr in Window278.group([r for r in rows if r['op']=='query'],lambda u:key(u['session'])).items():
            for r,k in zip(sorted(arr,key=lambda u:u['start_ms']),c['lanes'][lane],strict=True):
                result[fs[k]['native']]=(r,c['times'][k],fs[k])
        Window278.require(len(result)==len(fs)==expected and set(result)=={f['native'] for f in fs.values()},'ambiguous rows')
        return result



    @staticmethod
    def decompose(m,bs,pr,outputs,joined):
        groups=Window278.defaultdict(list)
        tails=Window278.Counter();calls=Window278.Counter();actual=Window278.Counter()
        for h,ix in outputs.items():
            r,ts,f=joined[h]
            direct=f.get('controls')
            if direct is not None:
                Window278.require(direct and direct[0][0]=='fence' and direct[-1][0]=='status' and direct[-1][4] is False,
                        'no authoritative retirement condition')
                prev=f['start']
                for kind,u,v,ok,still,sid in direct:
                    Window278.require(ok and sid==f['lane'] and prev<=u<=v<=f['end'],'control order')
                    Window278.require(kind in ('fence','status'),'untracked finish work')
                    calls[kind]+=1
                    if still:calls['inflight']+=1
                    prev=v
            for a,b,u,v,g in zip(ix,ix[1:],ts,ts[1:],r['gaps_ms']):
                ext=[j for j in range(a+1,b) if bs[j][8]]
                label=''.join(sorted(set(''.join(bs[i][8] for i in ext)))) or ('terminal' if b==ix[-1] else 'decode')
                if len(ext)==1 and len(bs[ext[0]][8])==1:
                    label+='-graph' if pr[ext[0]]['gear'] else '-eager'
                a0=bs[a][5]-bs[a][4]
                dispatch=sum(bs[i][2]-bs[i-1][5] for i in range(a+1,b+1))
                advance=sum(bs[i][5]-bs[i][2] for i in range(a+1,b))
                decode=bs[b][4]-bs[b][2]
                arrival=v-bs[b][4]
                delta=arrival-(u-bs[a][4])
                Window278.require(a0+dispatch+advance+decode+delta==v-u,'non-unique time')
                item=[g,a0/Window278.M,dispatch/Window278.M,advance/Window278.M,decode/Window278.M,delta/Window278.M,arrival/Window278.M]
                if not ext and g>55:
                    tails[label]+=1
                    if b==ix[-1]:
                        Window278.require(bs[b][4]<=f['start']<=f['end']<=v,'terminal fence outside delivery')
                        span=f['end']-f['start']
                        wait=sum(y-x for i,x,y,*_ in direct if i=='fence') if direct else None
                        status=sum(y-x for i,x,y,*_ in direct if i=='status') if direct else None
                        detail=[] if not direct else [wait/Window278.M,status/Window278.M,(span-wait-status)/Window278.M]
                        groups['late-terminal-confirm'].append([(f['start']-bs[b][4])/Window278.M,span/Window278.M,(v-f['end'])/Window278.M,*detail])
                        if direct:actual['fence' if wait>=status else 'status']+=1
                groups[label].append(item)
        table=[]
        names=['gap','previous_result','dispatch','intervening','decode','delivery_difference','next_delivery']
        for k,vs in sorted(groups.items()):
            if k=='late-terminal-confirm':continue
            x=dict(run=m,kind=k,n=len(vs),late=sum(v[0]>55 for v in vs))
            for name,values in zip(names,zip(*vs),strict=True):
                x[name+'_p50']=Window278.quant(values,.5);x[name+'_p99']=Window278.quant(values)
            table.append(x)
        a=groups['late-terminal-confirm']
        tail=dict(run=m,n=len(a),late_without_extend_non_terminal=tails['decode'],control_totals=dict(calls),longer_control=dict(actual))
        for name,values in zip(('before','finish','after','fence','status','other'),zip(*a)):
            tail[name+'_p50']=Window278.quant(values,.5);tail[name+'_p99']=Window278.quant(values)
        return table,tail



    @staticmethod
    def enumerate_options(t,m,run,dest):
        rows,met,bs,pr,heads,pieces,outputs,cmap,exec_choice,c,fs,z=Window278.receipts(t,m)
        joined=Window278.link(rows,c,fs)
        table,tail=Window278.decompose(m,bs,pr,outputs,joined)
        w=z['window274']
        nextbatch={};prev=w['search'][0][0]-1
        for i,en,ex,seq,slot,parts in w['batch']:
            for n in range(prev+1,seq+1):nextbatch[n]=i
            prev=seq
        clocks={h:[bs[i][4] for i in ix] for h,ix in outputs.items()}
        details={x[0]:x[1:] for x in z.get('decisions278',[])}
        adder={x[0]:x for x in z.get('adder278',[])}
        before,after=[Window278.rd(t/m/(a+'.json'))['/memt/vdq']['service_plan']['counters'] for a in ('before','after')]
        expected=after.get('actions_evaluated',0)-before.get('actions_evaluated',0)
        counters=Window278.Counter();modes=Window278.Counter();why=Window278.Counter();deadlines=Window278.Counter();tokens=Window278.Counter()
        if details:
            Window278.require(len(details)==len(w['search'])==len(z['decisions278']),'score coverage')
            Window278.require(len(adder)==len(z['adder278']),'ambiguous native decision')
            Window278.require({r[0] for r in z['internal278']}==set(cmap),'bad routing suppression')
        logical={h:i for i,h in enumerate(pieces,1)}
        def ref(h):return logical[h] if h is not None else None
        with Window278.gzip.open(dest,'wt',encoding='utf8',compresslevel=3) as handle:
            for seq,stamp,allow,live,selected,hs,chosen in w['search']:
                options=[(h,'C' if k else 'Q',arr,deadline,fee) for h,k,arr,deadline,fee in hs]
                if (live and allow) or selected:options.append((None,'seal' if selected else 'decode',None,None,None))
                Window278.require(seq in nextbatch and chosen in {x[0] for x in options},'unresolved choice')
                nxt=nextbatch[seq]
                Window278.require(stamp<=bs[nxt][2],'choice after execution')
                active=[];score=None;prevs={};decode_cost=None
                if details:
                    score,last,extra,decode_cost=details[seq];prevs={x[0]:x[1:] for x in last}
                    Window278.require(score['choices']==len(options) and [x[0] for x in last]==live and
                            [x[0] for x in extra]==[x[0] for x in hs],'alternative identity mismatch')
                done_members=0
                for h in live:
                    r,ts,f=joined[h];i=Window278.bisect_right(clocks[h],stamp)
                    Window278.require(0<i<=len(ts) and clocks[h][i-1]<=ts[i-1],'active progress')
                    if i==len(ts):
                        end=outputs[h][-1]
                        terminal=next(row for row in w['batch'][end][-1] if row[0]==h)
                        Window278.require(terminal[9] and bs[end][5]<=stamp,'unverified terminal in active set')
                        done_members+=1;deadlines['already_finished']+=1
                        deadlines['finished_still_delivering']+=int(stamp<ts[-1])
                        if prevs.get(h) is not None and prevs[h][:2]==[None,None]:
                            deadlines['finished_planner_forgotten']+=1
                        active.append([ref(h),i,clocks[h][-1],None,ts[-1] if ts[-1]<=stamp else None,None,None,prevs.get(h)])
                        continue
                    late=r['gaps_ms'][i-1]>55
                    anchor=clocks[h][i-1];due=anchor+55*Window278.M
                    delivered=ts[i-1] if ts[i-1]<=stamp else None
                    service_due=ts[i-1]+55*Window278.M
                    deadlines['occurrences']+=1;deadlines['unseen_previous']+=int(delivered is None)
                    deadlines['past_conservative']+=int(stamp>due)
                    deadlines['past_delivery_due']+=int(stamp>service_due)
                    last=prevs.get(h)
                    if last:
                        if last[0] is not None:deadlines['planner_anchor']+=1
                        deadlines['failed_in_planner']+=int(last[2])
                    # Client callback time is for audit only. Never use a future callback as an action input.
                    active.append([ref(h),i,anchor,due,delivered,ts[i],late,last])
                if done_members:
                    deadlines['search_with_terminal']+=1
                    if len(live)==done_members:
                        deadlines['terminal_only']+=1
                        deadlines['terminal_only_defer']+=int(chosen is None and not selected)
                for h,kind,arr,deadline,fee in options:
                    picked=h==chosen
                    issued=False;reason='unselected'
                    if picked:
                        if h is not None:
                            issued=exec_choice[h]==seq
                            reason='head_started' if issued else 'no_first_dispatch'
                            if details:
                                add=adder.get(seq)
                                if add is None:reason='before_adder'
                                else:
                                    Window278.require(add[1]==h,'adder choice')
                                    reason='admitted' if add[9] else 'rejected_'+add[8]
                                    Window278.require(bool(add[9])==issued,'native acceptance vs dispatch')
                                    if not issued:
                                        if add[2] or add[3] is not None:tokens['busy_slot']+=1
                                        if add[6] is not None and add[5]-add[4]>add[6]:tokens['needs_continuation']+=1
                        else:
                            issued=(not bs[nxt][8]) if kind=='decode' else all(any(v[0]==h0 for v in w['batch'][nxt][-1]) for h0 in selected)
                            reason=kind if issued else 'not_seen_'+kind
                        why[reason]+=1
                    modes[kind]+=1;counters['options']+=1;counters['chosen']+=picked;counters['issued']+=issued
                    if picked and issued and h is not None:
                        Window278.require(pieces[h][0][0]==nxt,'physical start receipt')
                    status=('observed' if issued else 'no_execution')
                    # An observed outcome is not a certificate for a future scheduling choice.
                    item=[seq,stamp,ref(h),kind,arr,deadline,fee,[ref(r) for r in selected],
                          active,picked,reason,nxt if issued else None,status,'unknown',score,decode_cost]
                    handle.write(Window278.json.dumps(item,separators=(',',':'))+'\n')
            Window278.require(counters['options']==expected and counters['chosen']==len(w['search']),'missing evaluated alternatives')
        return dict(run=m,actions=expected,counts=dict(counters),kinds=dict(modes),choices=dict(why),
                    active=dict(deadlines),native_rejection_flags=dict(tokens),terminal=tail),table


    @staticmethod
    def run(tag='a',out=None):
        t=Window278.FOLDER/tag/'trial'
        out=out or (Window278.OUT if tag=='a' else Window278.DETAIL)
        summary=Window278.audit(tag,out)
        arms=[];table=[];cache=Window278.CACHE/tag
        cache.mkdir(parents=True,exist_ok=True)
        for m in (Window278.MODES[0],Window278.MODES[3]):
            target=cache/(m+'.jsonl.gz')
            tmp=target.with_suffix('.'+str(Window278.os.getpid())+'.tmp')
            try:
                a,rows=Window278.enumerate_options(t,m,tag,tmp)
                # Stable identity over decompressed, deterministic candidate records.
                import hashlib
                with Window278.gzip.open(tmp,'rb') as f:content=hashlib.file_digest(f,'sha256').hexdigest()
                a['rows_sha256']=content
                if target.is_file():
                    with Window278.gzip.open(target,'rb') as f:prior=hashlib.file_digest(f,'sha256').hexdigest()
                    if content==prior:tmp.unlink()
                    else:Window278.os.replace(tmp,target)
                else:Window278.os.replace(tmp,target)
            finally:
                if tmp.exists():tmp.unlink()
            arms.append(a);table+=rows
        x=dict(arms=arms,run=tag,observed_only=True,hard_certificates=0,options=sum(a['actions'] for a in arms),
            fields=['search','clock_ns','local_member','role','arrival_ns','deadline_ns','head_charge_ns','prefix',
                    'active','selected','reason','first_batch_or_null','dispatch_evidence','hard_feasibility','search_summary','decode_price_ns'],
            active_fields=['local_member','outputs_produced','previous_entry_ns','conservative_due_ns','previous_callback_if_observed_ns',
                     'observed_next_callback_ns_offline_only','official_missed_offline_only','planner_last_arrival_failed'],
            unresolved=['unexecuted alternatives','conservative duration bound','future delivery and interruption',
                        'physical release and recovery proof','numerical output differences'])
        Window278.save(out/'paths.csv',table);Window278.save(out/'candidates.json',x)
        return x



if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--run',choices=('a','b','c'),default='a')
    args=a.parse_args()
    result=Window278.run(args.run)
    print(json.dumps(result['arms']))
