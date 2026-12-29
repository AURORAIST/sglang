"""Verify which apparent loss discrepancies survive a shared start clock, on actual receipts only."""
from collections import Counter
from real273 import Real273
save = Real273.save
require = Real273.require
halves = Real273.halves
quant = Real273.quant
ttft = Real273.ttft
from evidence277 import Evidence277
FOLDER = Evidence277.FOLDER
MODES = Evidence277.MODES
M = Evidence277.M
receipts = Evidence277.receipts
from window278 import Window278
link = Window278.link
from trial280 import Trial280
OUT = Trial280.OUT
LABELS = Trial280.LABELS


class Clock280:
    Evidence277 = Evidence277
    Real273 = Real273
    Trial280 = Trial280
    Window278 = Window278
    Counter = Counter
    FOLDER = FOLDER
    LABELS = LABELS
    M = M
    MODES = MODES
    OUT = OUT
    halves = halves
    link = link
    quant = quant
    receipts = receipts
    require = require
    save = save
    ttft = ttft

    @staticmethod
    def run(out=OUT):
        table=[]
        for tag in ('b','c'):
            t=Clock280.FOLDER/tag/'trial'
            for j,m in enumerate(Clock280.MODES):
                if tag=='b' and j in (1,2):continue
                rows,met,bs,pr,heads,pieces,outputs,cmap,exec_choice,c,fs,z=Clock280.receipts(t,m)
                joins=Clock280.link(rows,c,fs)
                mapping={v[0]:v for v in z['decisions278']}
                lookup={v[0]:v for v in z['window274']['search']}
                totals=Clock280.Counter();slack=[];time_after=[];resid=[]
                for h,ix in outputs.items():
                    r,ts,f=joins[h]
                    seq,now,allow,live,selected,hs,win=lookup[exec_choice[h]]
                    if not any(u in cmap and pieces[u][0][0]<ix[0] for u in selected):continue
                    score=mapping[seq][1]
                    _,_,arr,ddl,price=next(x for x in hs if x[0]==h)
                    call=bs[ix[0]][4]
                    Clock280.require(win==h and score['selected']=='prefill' and score['choices']>=2 and
                            arr<=now<=call<=ts[0],'clock coverage')
                    zero=score['best_loss']==0
                    fresh=now<=ddl
                    missed=not Clock280.halves(r)[0]
                    # The planner only counts *new* violations. A score of 0 is not a promise of success.
                    totals['queries']+=1;totals['expired']+=not fresh;totals['predicted_zero_new_loss']+=zero
                    totals['fresh_zero']+=zero and fresh
                    totals['fresh_zero_native_late']+=zero and fresh and call>ddl
                    totals['fresh_zero_client_late']+=zero and fresh and missed
                    totals['fresh_zero_callback_late']+=zero and fresh and ts[0]>ddl
                    totals['fresh_zero_start_mismatch']+=zero and fresh and ts[0]<=ddl and missed
                    totals['fresh_positive_loss']+=fresh and not zero
                    totals['fresh_positive_native_late']+=fresh and not zero and call>ddl
                    totals['fresh_positive_client_late']+=fresh and not zero and missed
                    totals['expired_zero']+=zero and not fresh
                    totals['late_at_client']+=missed
                    totals['no_other_head']+=len(hs)==1
                    slack.append((ddl-now)/Clock280.M);time_after.append((call-now)/Clock280.M)
                    resid.append(Clock280.ttft(r)-(ts[0]-arr)/Clock280.M)
                Clock280.require(totals['queries']==totals['expired']+totals['fresh_zero']+totals['fresh_positive_loss'],'partition')
                table.append(dict(group=tag,arm=Clock280.LABELS[j],**totals,local_remaining_p50=Clock280.quant(slack,.5),
                    choice_to_result_p50=Clock280.quant(time_after,.5),client_residual_p50=Clock280.quant(resid,.5)))
        if out:Clock280.save(out/'decision_clocks.csv',table)
        return table


if __name__=='__main__':Clock280.run()
