"""Transport a frozen A1 score to other archival regimes. No refitting, no policy claims."""
from collections import Counter,defaultdict
import json
from real273 import Real273
ROOT = Real273.ROOT
require = Real273.require
save = Real273.save
sha = Real273.sha
rd = Real273.rd
from ledger265 import Ledger265
MODES = Ledger265.MODES
loc = Ledger265.loc
fetch = Ledger265.fetch
ident = Ledger265.ident
by = Ledger265.by
from fair265 import Fair265
ARMS = Fair265.ARMS
from windows273 import Windows273
reconstruct = Windows273.reconstruct
stats = Windows273.stats
G = Windows273.G
OUT=ROOT/'docs/research/275-model-check'


class Transfer275:
    Fair265 = Fair265
    Ledger265 = Ledger265
    Real273 = Real273
    Windows273 = Windows273
    ARMS = ARMS
    Counter = Counter
    G = G
    MODES = MODES
    OUT = OUT
    ROOT = ROOT
    by = by
    defaultdict = defaultdict
    fetch = fetch
    ident = ident
    json = json
    loc = loc
    rd = rd
    reconstruct = reconstruct
    require = require
    save = save
    sha = sha
    stats = stats

    @staticmethod
    def evaluate(section,model):
        d,_=Transfer275.loc(section);arms=[];allrows=[];paired=[];summary=[];denoms=0
        cfg=Transfer275.rd(d/'config.json')
        Transfer275.require(cfg['MEMT_PREFILL_TILE']=='128' and cfg['TP_SIZE']=='1' and cfg.get('CHUNKED_PREFILL_SIZE','-1')=='-1','configuration')
        for m,arm in zip(Transfer275.MODES,Transfer275.ARMS,strict=True):
            if section=='268' and arm=='A1':continue
            a,actual,rows,_=Transfer275.reconstruct(m,arm,model,None,section)
            Transfer275.require(a['route']=='guard_only' and len(actual)==164,'archive scope')
            denoms+=a['denominator_groups']
            x=Transfer275.defaultdict(list)
            for r in rows:x[r['id']].append(r)
            Transfer275.require(len(x)==len(actual),'query linkage')
            for uid,records in x.items():
                bad=[r for r in records if r['official_ms']>55]
                alert=[r for r in records if r['rolling'] is not None and r['rolling']>Transfer275.G]
                unknown=[r for r in records if r['ext_count'] and r['rolling'] is None]
                flagged=sum(r['rolling'] is not None and r['rolling']>Transfer275.G for r in bad)
                paired.append(dict(section=section,arm=arm,id=uid,
                        query_gap_failed=int(bool(bad)),maxgap_ms=round(max(r['official_ms'] for r in records),4),
                        late_gaps=len(bad),alerts=len(alert),late_flagged=flagged,
                        late_unknown=sum(r['rolling'] is None and r['ext_count']>0 for r in bad),
                        late_without_extension=sum(not r['ext_count'] for r in bad),
                        all_late_flagged=int(bool(bad) and flagged==len(bad)),unknown=len(unknown),
                        first_failed=int(actual[uid][0] in ('both','first_only'))))
            allrows.extend(rows)
            arms.append(dict(section=section,arm=arm,route=a['route'],event_sha=Transfer275.sha(d/m/'events.jsonl'),
                        batch_sha=Transfer275.sha(d/(m+'.batch.json')),gaps=len(rows),alerts=a['alarm_batches'],active=a['active_ext_batches']))
        touched=[r for r in allrows if r['ext_count']]
        missed=[r for r in allrows if r['official_ms']>55]
        cover=Transfer275.stats(touched)
        for r in ('extend_only','window','rolling'):
            a=cover[r]
            summary.append(dict(section=section,rule=r,all_gaps=len(allrows),late=len(missed),
                                no_ext_late=sum(not t['ext_count'] for t in missed),evaluated=len(touched),
                                **a,uncovered_late=len(missed)-a['tp'],query_rounds=len(paired),
                                gap_failed=sum(t['query_gap_failed'] for t in paired)))
        return dict(section=section,query_rounds=len(paired),gaps=len(allrows),late=len(missed),
                no_ext_late=sum(not r['ext_count'] for r in missed),sampled=cover,
                denominator_groups=denoms,active_batches=sum(a['active'] for a in arms),
                alarm_batches=sum(a['alerts'] for a in arms),
                gap_failed=sum(t['query_gap_failed'] for t in paired),
                all_breaches_identified=sum(t['all_late_flagged'] for t in paired),
                warned_but_gap_pass=sum(t['alerts']>0 and not t['query_gap_failed'] for t in paired),
                failed_no_alert=sum(t['alerts']==0 and t['query_gap_failed'] for t in paired)),paired,arms,summary



    @staticmethod
    def run():
        Transfer275.require(__debug__,'assertions disabled')
        *_,model=Transfer275.reconstruct(Transfer275.MODES[0],Transfer275.ARMS[0],None,None)
        data=[];qs=[];arms=[];metrics=[]
        for section in ('268','265','266','267'):
            x,y,z,s=Transfer275.evaluate(section,model);data.append(x);qs.extend(y);arms.extend(z);metrics.extend(s)
        r=dict(calibration='268/A1 only',repeated_plan=True,independent_workload=False,causal_effects=False,sections=data)
        Transfer275.save(Transfer275.OUT/'transfer.json',r);Transfer275.save(Transfer275.OUT/'query_coverage.csv',qs);Transfer275.save(Transfer275.OUT/'arms.csv',arms);Transfer275.save(Transfer275.OUT/'metrics.csv',metrics)
        return r


if __name__=='__main__':
    for s in Transfer275.run()['sections']:
        print(s['section'],s['sampled']['rolling'],{k:v for k,v in s.items() if k not in ('sampled','denominator_groups')})
