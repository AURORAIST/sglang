"""Request-local exposure audit. No alternative is run here or assigned a rescued query.
Eligibility sees only historical, visible receipt fields. Future results are labels only.
"""
from bisect import bisect_right
from collections import Counter,defaultdict
from real273 import Real273
require = Real273.require
quant = Real273.quant
save = Real273.save
halves = Real273.halves
ttft = Real273.ttft
from evidence277 import Evidence277
FOLDER = Evidence277.FOLDER
MODES = Evidence277.MODES
M = Evidence277.M
receipts = Evidence277.receipts
from window278 import Window278
link = Window278.link
from trial280 import Trial280
LABELS = Trial280.LABELS
from work282 import Work282
OUT = Work282.OUT


class Exposure282:
    Evidence277 = Evidence277
    Real273 = Real273
    Trial280 = Trial280
    Window278 = Window278
    Work282 = Work282
    Counter = Counter
    FOLDER = FOLDER
    LABELS = LABELS
    M = M
    MODES = MODES
    OUT = OUT
    bisect_right = bisect_right
    defaultdict = defaultdict
    halves = halves
    link = link
    quant = quant
    receipts = receipts
    require = require
    save = save
    ttft = ttft

    @staticmethod
    def scan(tag,m):
        t=Exposure282.FOLDER/tag/'trial';label=Exposure282.LABELS[Exposure282.MODES.index(m)]
        rows,met,bs,pr,heads,pieces,outputs,cmap,choice,c,fs,z=Exposure282.receipts(t,m)
        w=z['window274'];lookup={x[0]:x for x in w['search']};extra={x[0]:x for x in z['decisions278']}
        linked=Exposure282.link(rows,c,fs);adder={x[0]:x for x in z['adder278']}
        final={};produced=Exposure282.defaultdict(list)
        for i,a,b,n,slot,rs in w['batch']:
            for uid,k,_,_,_,_,_,start,end,done in rs:
                if k!='C' and end==start+1:produced[uid].append(a)
                if k!='C' and done:final[uid]=b
        counts=Exposure282.Counter();events=[];unique=Exposure282.defaultdict(set);on_time=Exposure282.Counter()
        earlier=[]
        for h,ix in outputs.items():
            seq=choice[h]
            n,stamp,allow,live,selected,hs,winner=lookup[seq]
            local=next(v for v in hs if v[0]==h)
            opt=extra[seq]
            a=adder[seq]
            Exposure282.require(a[1]==winner==h and a[9] and a[7]==len(selected),'join admission')
            remaining=a[5]-a[4]
            Exposure282.require(a[6] is None and remaining==pieces[h][0][1],'query was already limited or host-loaded')
            prior=len(selected);busy=bool(a[2] or a[3]);live0=0;viable=0;slots=[]
            Exposure282.require(all(row[0] in outputs for row in opt[2]),'unknown live request')
            for uid,last,arr,failed in opt[2]:
                if final.get(uid,10**30)<=stamp:continue
                k=Exposure282.bisect_right(produced[uid],stamp)
                Exposure282.require(k>0 and last is not None and produced[uid][k-1]<=stamp,'missing active token anchor')
                live0+=1
                if failed or stamp>=last+55*Exposure282.M:continue
                viable+=1
                slots.append((uid,k,last+55*Exposure282.M-stamp))
            # A first-opportunity audit, associated with measured lengths only after the fact.
            # The prefix of an unselected candidate is unavailable to the online selector.
            if remaining>128:
                viable_epochs=[]
                for v in heads[h]:
                    num,tick,arr,fee,n_live,n_prev,picked,deadline=v
                    if num>=seq or n_prev or not n_live:continue
                    prior_search=lookup[num]
                    if not prior_search[2]:continue
                    healthy=[uid for uid,last,arr0,failed in extra[num][2] if not failed and last is not None and
                             tick<last+55*Exposure282.M and final.get(uid,10**30)>tick]
                    if not healthy:continue
                    viable_epochs.append((num,tick,deadline,len(healthy),prior_search[-1]))
                if viable_epochs:
                    num,tick,deadline,nok,pick=viable_epochs[0]
                    counts['earlier_healthy_head']+=1
                    counts['earlier_before_due']+=tick<deadline
                    counts['earlier_decode']+=pick is None
                    counts['earlier_other_choice']+=pick is not None
                    counts['expired_by_selection']+=tick<deadline<=stamp
                    counts['earlier_actual_late']+=not Exposure282.halves(linked[h][0])[0]
                    earlier.append((stamp-tick)/Exposure282.M)
            # No filtering by future graph outcome, realized batch duration or output success.
            counts['queries']+=1
            if remaining<=128:continue
            counts['above_128']+=1
            if busy:counts['slot_busy']+=1
            if prior:counts['has_prefix']+=1
            if not live0:counts['no_real_decode']+=1
            if live0 and not viable:counts['no_preserved_decode']+=1
            if prior or busy or not live0:continue
            counts['free_first_with_decode']+=1
            for uid,last,arr,failed in opt[2]:
                if final.get(uid,10**30)<=stamp:continue
                r,ts,f=linked[uid];k=Exposure282.bisect_right(produced[uid],stamp)
                Exposure282.require(0<k<len(ts) and outputs[uid][k-1]<ix[0]<outputs[uid][k],'direct exposure mismatch')
                previous_ok=Exposure282.halves(r)[0] and max(r['gaps_ms'][:k-1],default=0)<=55
                counts['all_exposures']+=1;counts['planner_already_failed']+=int(failed)
                counts['previous_client_failure']+=int(not previous_ok)
                counts['late_observed_exposures']+=int(r['gaps_ms'][k-1]>55)
                counts['new_client_failures']+=int(previous_ok and r['gaps_ms'][k-1]>55)
                unique['direct'].add(uid)
            if not viable:continue
            counts['with_healthy_decode']+=1
            slack=(local[3]-stamp)/Exposure282.M
            counts['unexpired_q']+=slack>0
            counts['decoded_slot_count']+=viable
            # Inspect only the real path after selection. This does not prove a split would fit.
            i=ix[0];outcomes=Exposure282.Counter();affected=set()
            for uid,k,remaining_ns in slots:
                r,ts,f=linked[uid];y=outputs[uid]
                Exposure282.require(y[k-1]<i<y[k],'selection and extension order')
                earlier=Exposure282.halves(r)[0] and max(r['gaps_ms'][:k-1],default=0)<=55
                missed=r['gaps_ms'][k-1]>55
                later=max(r['gaps_ms'][k:],default=0)>55
                only=(earlier and missed and not later)
                for name,yes in [('actual_missed',missed),('first_violation',earlier and missed),
                                 ('sole_violation',only),('earlier_compromised',not earlier)]:
                    if yes:
                        outcomes[name]+=1;unique[name].add(uid)
                if missed:affected.add(uid)
            qr=linked[h][0]
            counts['own_first_missed']+=int(not Exposure282.halves(qr)[0])
            counts['with_sole_violation']+=int(bool(outcomes['sole_violation']))
            events.append(dict(run=tag,arm=label,remaining=remaining,live=live0,healthy=viable,
                 residual_ms=round(slack,4),min_active_slack_ms=round(min(s[2] for s in slots)/Exposure282.M,4),
                 actual_selected_roles=bs[i][8],actual_choice_to_result_ms=round((bs[i][4]-stamp)/Exposure282.M,4),
                 actual_own_first_ms=round(Exposure282.ttft(qr),4),actual_own_strict=all(Exposure282.halves(qr)),
                 affected_missed=len(affected),affected_first_violation=outcomes['first_violation'],affected_only=outcomes['sole_violation']))
        names=['queries','above_128','slot_busy','has_prefix','no_real_decode','no_preserved_decode',
               'free_first_with_decode','with_healthy_decode','unexpired_q','decoded_slot_count','own_first_missed','with_sole_violation','all_exposures','planner_already_failed','previous_client_failure',
            'late_observed_exposures','new_client_failures','earlier_healthy_head','earlier_before_due','earlier_decode',
            'earlier_other_choice','expired_by_selection','earlier_actual_late']
        keys=['direct','actual_missed','first_violation','sole_violation','earlier_compromised']
        summary=dict(run=tag,arm=label,**{k:counts[k] for k in names},**{'unique_'+k:len(unique[k]) for k in keys},
                     earlier_to_choice_p50=Exposure282.quant(earlier,.5),earlier_to_choice_p99=Exposure282.quant(earlier),
                     step_ms_p50=Exposure282.quant([x['actual_choice_to_result_ms'] for x in events],.5),
                     active_ms_p50=Exposure282.quant([x['min_active_slack_ms'] for x in events],.5),hard_certificates=0)
        Exposure282.require(len(events)==counts['with_healthy_decode'] and counts['queries']==164,'exposure coverage')
        return summary,events



    @staticmethod
    def run(tags=('c','e'),out=OUT):
        sums=[];events=[]
        for tag in tags:
            for m in Exposure282.MODES:
                a,b=Exposure282.scan(tag,m)
                sums.append(a);events+=b
        if out:
            Exposure282.save(out/'exposure.csv',sums)
            if events:Exposure282.save(out/'exposed_actions.csv',events)
        return sums


if __name__=='__main__':Exposure282.run()
