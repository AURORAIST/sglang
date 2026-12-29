"""Separate changed batching, earlier queue work and direct handoff overlap. No simulation."""
from collections import Counter,defaultdict
from real273 import Real273
save = Real273.save
require = Real273.require
quant = Real273.quant
rd = Real273.rd
from evidence277 import Evidence277
FOLDER = Evidence277.FOLDER
MODES = Evidence277.MODES
M = Evidence277.M
receipts = Evidence277.receipts
from trial280 import Trial280
LABELS = Trial280.LABELS
OUT = Trial280.OUT
from residual280 import Residual280
one = Residual280.one
from window278 import Window278
link = Window278.link
from ledger265 import Ledger265
ident = Ledger265.ident


class Mixture280:
    Evidence277 = Evidence277
    Ledger265 = Ledger265
    Real273 = Real273
    Residual280 = Residual280
    Trial280 = Trial280
    Window278 = Window278
    Counter = Counter
    FOLDER = FOLDER
    LABELS = LABELS
    M = M
    MODES = MODES
    OUT = OUT
    defaultdict = defaultdict
    ident = ident
    link = link
    one = one
    quant = quant
    rd = rd
    receipts = receipts
    require = require
    save = save

    @staticmethod
    def run(tag='c',out=OUT):
        t=Mixture280.FOLDER/tag/'trial'
        all_data=[];arms=[];modes=[]
        for label,m in zip(Mixture280.LABELS,Mixture280.MODES):
            parts=Mixture280.one(t,m)
            rows,metrics,bs,pr,heads,pieces,outputs,cmap,exec_choice,c,fs,z=Mixture280.receipts(t,m)
            joined=Mixture280.link(rows,c,fs)
            searches={x[0]:x for x in z['window274']['search']}
            summary={};groups=Mixture280.defaultdict(list)
            for h,ix in outputs.items():
                r,ts,f=joined[h]
                uid=Mixture280.ident(r);d=parts[uid];i=ix[0]
                seq,now,allow,live,selected,hs,pick=searches[exec_choice[h]]
                Mixture280.require(pick==h,'choice identity')
                batch=z['window274']['batch'][i][-1]
                peers=[x for x in batch if x[1]=='C']
                continuing=[x for x in peers if pieces[x[0]][0][0]<i]
                if not peers:shape='query_graph' if pr[i]['gear'] else 'query_eager'
                elif continuing:shape='with_continuing_commit'
                else:shape='with_new_commit'
                p=d['scheduler_to_eligible']+d['eligible_to_choice']
                first_ns=next(x[2] for x in hs if x[0]==h);due=next(x[3] for x in hs if x[0]==h)
                Mixture280.require(abs((now-first_ns)/Mixture280.M-p)<.001,'wait split')
                placed=[x for x in peers if x[0] in selected]
                q=dict(shape=shape,ok=d['strict'],first_ok=d['first'],gap_ok=d['gap'],at_start_overdue=now>due,
                       prefilled_ms=d['choice_to_result'],eligible_wait=p,ttft=d['first_ms'],peer_selected=len(placed),
                       continuing=len(continuing),client_residual=d['client_residual'],prior_commit_ms=d['queue_C_ms'],
                       hold_ms=d['hold_envelope_ms'],only_early_C=d['first'] and not d['gap'] and d['first_bad_gap']=='early_C')
                groups[shape].append(q);summary[uid]=q
            for shape,vs in sorted(groups.items()):
                modes.append(dict(arm=label,shape=shape,queries=len(vs),passed=sum(v['ok'] for v in vs),
                     first_missed=sum(not v['first_ok'] for v in vs),gap_missed=sum(not v['gap_ok'] for v in vs),
                     already_late=sum(v['at_start_overdue'] for v in vs),
                     earlier_C_in_queue=sum(v['prior_commit_ms']>0 for v in vs),
                     c_already_selected=sum(v['peer_selected']>0 for v in vs),
                     ttft_p50=Mixture280.quant((v['ttft'] for v in vs),.5),ttft_p99=Mixture280.quant(v['ttft'] for v in vs),
                     choice_to_result_p50=Mixture280.quant((v['prefilled_ms'] for v in vs),.5),
                     choice_to_result_p99=Mixture280.quant(v['prefilled_ms'] for v in vs)))
            all_data.append(summary)
        regressions=[];switch=[]
        for i,j in ((0,1),(3,2)):
            groups=Mixture280.defaultdict(list)
            for k,a in all_data[i].items():
                b=all_data[j][k]
                groups[a['shape'],b['shape']].append((a,b))
                if a['ok'] and not b['ok']:
                    regressions.append(dict(arm=Mixture280.LABELS[j],before=a['shape'],after=b['shape'],
                         commit_prior=b['prior_commit_ms'],commit_in_prefix=b['peer_selected'],
                         continuing=b['continuing'],hold_overlap=b['hold_ms'],first_overdue_on_choice=b['at_start_overdue']))
            for (x,y),vs in sorted(groups.items()):
                switch.append(dict(pair=Mixture280.LABELS[i]+'-'+Mixture280.LABELS[j],before=x,after=y,n=len(vs),
                    lost=sum(a['ok'] and not b['ok'] for a,b in vs),
                    regained=sum(not a['ok'] and b['ok'] for a,b in vs),
                    both_failed=sum(not a['ok'] and not b['ok'] for a,b in vs)))
        Mixture280.require(sum(x['n'] for x in switch)==328 and sum(x['queries'] for x in modes)==656,'missing shape')
        if out:
            Mixture280.save(out/'shapes.csv',modes);Mixture280.save(out/'shape_changes.csv',switch)
            Mixture280.save(out/'regression_paths.json',dict(regressions=regressions,causal_effect_estimated=False))
        return regressions


if __name__=='__main__':print(Mixture280.run())
