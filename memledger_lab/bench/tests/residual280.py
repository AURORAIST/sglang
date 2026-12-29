"""Locate all short-window regressions and residual SLO violations from paired raw receipts."""
from bisect import bisect_right,bisect_left
from collections import Counter,defaultdict
from real273 import Real273
rd = Real273.rd
records = Real273.records
require = Real273.require
save = Real273.save
halves = Real273.halves
quant = Real273.quant
ttft = Real273.ttft
from evidence277 import Evidence277
FOLDER = Evidence277.FOLDER
MODES = Evidence277.MODES
M = Evidence277.M
receipts = Evidence277.receipts
from trial280 import Trial280
LABELS = Trial280.LABELS
OUT = Trial280.OUT
from window278 import Window278
link = Window278.link
from ledger265 import Ledger265
ident = Ledger265.ident
key = Ledger265.key


class Residual280:
    Evidence277 = Evidence277
    Ledger265 = Ledger265
    Real273 = Real273
    Trial280 = Trial280
    Window278 = Window278
    Counter = Counter
    FOLDER = FOLDER
    LABELS = LABELS
    M = M
    MODES = MODES
    OUT = OUT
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
    def one(t,m):
        rows,met,bs,pr,heads,pieces,outputs,cmap,exec_choice,c,fs,z=Residual280.receipts(t,m)
        data={}
        result_end=[b[5] for b in bs];start=[b[2] for b in bs]
        holds=[(p['first_yield'],min(p['status'],p['expires'])) for p in z['handoff280']['terminal'] if p['yields']]
        for h,(r,ts,f) in Residual280.link(rows,c,fs).items():
            seq,now,arr,fee,live,selected,ok,due=next(v for v in heads[h] if v[0]==exec_choice[h])
            ix=outputs[h];prefill=bs[ix[0]];eligible=heads[h][0][1]
            prefix=Residual280.ttft(r)-(ts[0]-arr)/Residual280.M
            parts=[prefix,(eligible-arr)/Residual280.M,(now-eligible)/Residual280.M,(prefill[4]-now)/Residual280.M,(ts[0]-prefill[4])/Residual280.M]
            Residual280.require(abs(sum(parts)-Residual280.ttft(r))<1e-6,'TTFT identity')
            active=Residual280.Counter();waiting=Residual280.Counter()
            for i in range(Residual280.bisect_right(result_end,arr),Residual280.bisect_left(start,now)):
                tag=''.join(sorted(set(bs[i][8]))) or 'D'
                active[tag]+=max(0,min(now,bs[i][5])-max(arr,bs[i][2]))
                waiting[tag]+=1
            Residual280.require(sum(active.values())<=now-arr,'overlapping scheduler charges')
            bad=None;worst=None;bad_n=0
            for i,(a,b,g) in enumerate(zip(ix,ix[1:],r['gaps_ms'])):
                if g<=55:continue
                tag=''.join(sorted(set(''.join(bs[j][8] for j in range(a+1,b))))) or 'none'
                role=('final_' if b==ix[-1] else 'early_')+tag
                bad_n+=1
                if not bad:bad=role
                if not worst or worst[0]<g:worst=(g,role)
            first,gap=Residual280.halves(r)
            category='ok' if first else ('pre_scheduler_budget' if prefix>=120 else 'before_eligible' if eligible>due else
                         'eligible_queue' if now>due else 'prefill_to_result' if prefill[4]>due else
                         'delivery' if ts[0]>due else 'different_clock_start')
            fields=['client_residual','scheduler_to_eligible','eligible_to_choice','choice_to_result','delivery']
            data[Residual280.ident(r)]=dict(tenant=Residual280.key(str(r['tenant']))[:12],strict=first and gap,first=first,gap=gap,first_miss_stage=category,
                first_ms=round(Residual280.ttft(r),4),**{k:round(v,4) for k,v in zip(fields,parts,strict=True)},
                queue_D_ms=round(active['D']/Residual280.M,4),queue_Q_ms=round(active['Q']/Residual280.M,4),queue_C_ms=round(active['C']/Residual280.M,4),
                queue_CQ_ms=round(active['CQ']/Residual280.M,4),unallocated_queue_ms=round((now-arr-sum(active.values()))/Residual280.M,4),
                hold_envelope_ms=round(sum(max(0,min(now,b)-max(arr,a)) for a,b in holds)/Residual280.M,4),
                eligible_evaluations=len(heads[h]),live_members=live,packed=prefill[8],max_gap_ms=round(max(r['gaps_ms'],default=0),4),
                first_bad_gap=bad or 'none',worst_gap=worst[1] if worst else 'none',bad_gaps=bad_n,
                prompt=r['prompt_sha256'],output=r['output_sha256'])
        Residual280.require(len(data)==164,'query pair support')
        return data



    @staticmethod
    def run(tag='c',out=OUT):
        xs=[Residual280.one(Residual280.FOLDER/tag/'trial',m) for m in Residual280.MODES]
        Residual280.require(all(x.keys()==xs[0].keys() for x in xs),'workload changed')
        lost=[];pairs=[];arms=[]
        for name,x in zip(Residual280.LABELS,xs):
            zero=set(v['tenant'] for v in x.values())-{v['tenant'] for v in x.values() if v['strict']}
            a=list(x.values());failed=[v for v in a if not v['strict']]
            arms.append(dict(arm=name,zero=sorted(zero),failed=len(failed),
                missed_first=dict(Residual280.Counter(v['first_miss_stage'] for v in failed if not v['first'])),
                missed_gap=dict(Residual280.Counter(v['first_bad_gap'] for v in failed if not v['gap'])),
                only_gap=dict(Residual280.Counter(v['first_bad_gap'] for v in failed if v['first'])),
                zero_tenant_queries=sum(v['tenant'] in zero for v in a),
                zero_tenant_first_miss=sum(v['tenant'] in zero and not v['first'] for v in a),
                zero_tenant_gap_miss=sum(v['tenant'] in zero and not v['gap'] for v in a)))
        for i,j in ((0,1),(3,2)):
            name=Residual280.LABELS[i]+'-'+Residual280.LABELS[j];count=Residual280.Counter()
            for k,x in xs[i].items():
                y=xs[j][k]
                a=x['strict'];b=y['strict']
                count['changed_input']+=x['prompt']!=y['prompt']
                if a==b:continue
                same=x['prompt']==y['prompt'] and x['output']==y['output']
                count['lost' if a else 'recovered']+=1
                count['same_io_lost' if a else 'same_io_recovered']+=same
                if not a:continue
                for idx in (i,j):
                    z=xs[idx][k]
                    lost.append(dict(pair=name,arm=Residual280.LABELS[idx],same_io=same,
                               **{k:v for k,v in z.items() if k not in ('prompt','output')}))
            pairs.append(dict(pair=name,**count))
        stable=[k for k in xs[0] if not xs[1][k]['strict'] and not xs[2][k]['strict']]
        same_zero=set(arms[1]['zero'])&set(arms[2]['zero'])
        both_bad=Residual280.Counter((not xs[1][k]['first'] and not xs[2][k]['first'],
                          not xs[1][k]['gap'] and not xs[2][k]['gap']) for k in stable)
        summary=dict(arms=arms,changes=pairs,repeat_failed=len(stable),
                     persistent_first=sum(v for (a,b),v in both_bad.items() if a),
                     persistent_gap=sum(v for (a,b),v in both_bad.items() if b),persistent_both=both_bad[True,True],
                     same_zero_tenants=len(same_zero),repeat_zero_queries=sum(x['tenant'] in same_zero for x in xs[1].values()),
                     same_io_all_arms=sum(len({(x[k]['prompt'],x[k]['output']) for x in xs})==1 for k in xs[0]))
        if out:
            Residual280.save(out/'regressions.csv',lost);Residual280.save(out/'remaining.json',summary)
        return summary


if __name__=='__main__':print(Residual280.run())
