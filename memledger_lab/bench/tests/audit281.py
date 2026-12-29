"""Compare two real service anchors. The earlier deadline has no privileged client input."""
from collections import Counter,defaultdict
from real273 import Real273
require = Real273.require
sha = Real273.sha
save = Real273.save
rd = Real273.rd
records = Real273.records
quant = Real273.quant
from verify281 import Verify281
observe = Verify281.observe
OUT = Verify281.OUT
ARMS = Verify281.ARMS
from evidence277 import Evidence277
FOLDER = Evidence277.FOLDER
MODES = Evidence277.MODES
PLAN = Evidence277.PLAN
CORPUS = Evidence277.CORPUS
from trial280 import Trial280
pair = Trial280.check
from residual280 import Residual280
remaining = Residual280.run
from mixture280 import Mixture280
shape = Mixture280.run


class Audit281:
    Evidence277 = Evidence277
    Mixture280 = Mixture280
    Real273 = Real273
    Residual280 = Residual280
    Trial280 = Trial280
    Verify281 = Verify281
    ARMS = ARMS
    CORPUS = CORPUS
    Counter = Counter
    FOLDER = FOLDER
    MODES = MODES
    OUT = OUT
    PLAN = PLAN
    defaultdict = defaultdict
    observe = observe
    pair = pair
    quant = quant
    rd = rd
    records = records
    remaining = remaining
    require = require
    save = save
    sha = sha
    shape = shape

    @staticmethod
    def interval(arm,v):
        # Use the already-scored event's start for offline attribution only.
        stage_names=['lease_and_setup','request_to_service','before_started','to_enqueue','control_wait','dispatch_to_prepare',
                      'worker_prepare','reply_to_admission','admitted_to_native','queued_to_sample','sample_to_head',
                      'eligible_to_choice','choice_to_run','run_to_result','result_to_callback','callback_error']
        by_step=Audit281.Counter()
        for x in v:
            if not x['first_miss']:continue
            total=0
            for name in stage_names:
                total+=x[name]
                if total>120:
                    by_step[name]+=1;break
            else:raise ValueError('late request has no crossing')
        Audit281.require(sum(by_step.values())==sum(x['first_miss'] for x in v),'unclosed stage ledger')
        cells=[]
        for k in stage_names:
            values=[x[k] for x in v]
            cells.append(dict(arm=arm,stage=k,n=len(values),p50=Audit281.quant(values,.5),p95=Audit281.quant(values,.95),p99=Audit281.quant(values,.99),
                              total_ms=round(sum(values),3),first_crossed_120=by_step[k]))
        return cells



    @staticmethod
    def run(tag='e',out=OUT):
        h=Audit281.FOLDER/tag;t=h/'trial'
        plan=Audit281.rd(h/'clock281.json')
        Audit281.require(plan['order']==['A','B','B','A'] and plan['earlier']==list(Audit281.MODES[1:3]) and
              plan['anchor_A']=='worker_prepared' and plan['anchor_B']=='trusted_service_pre_recovery'
              and plan['terminal_cap_ms']==4 and plan['fixed']==[120,55] and plan['handoff_all'] and
              plan['client_observation_only'] and plan['plan']==Audit281.PLAN and plan['corpus']==Audit281.CORPUS,'unregistered anchor comparison')
        summary=Audit281.pair(tag,out,all_terminal=True)
        Audit281.require(summary['terminal_in_all_arms'] and all(x['protected']>0 for x in summary['arms']),'terminal coverage')
        logs=[r for r in Audit281.records(h/'progress.jsonl') if r['phase']=='clock_evidence']
        Audit281.require([x['arm'] for x in logs]==Audit281.ARMS,'clock completion')
        allq=[];brief=[];stages=[];groups=[];allrows=[]
        for i,m in enumerate(Audit281.MODES):
            x,rows=Audit281.observe(t,m,early=i in (1,2));v=list(rows.values())
            Audit281.require(x['n']==164 and x['strict']==summary['arms'][i]['passed']==logs[i]['strict'] and
                    not x['official_callback_flip'] and abs(x['callback_abs_max'])<1,'official score discrepancy')
            stages+=Audit281.interval(x['arm'],v)
            for group,subset in [('all',v),('first_miss',[p for p in v if p['first_miss']]),
                ('continuing',[p for p in v if p['has_continuation']]),('waiting_over_40ms',[p for p in v if p['risky_wait']])]:
                totals={k:sum(p[k] for p in subset) for k in ('control_D','control_C','control_Q','control_CQ','control_other','control_wait')}
                groups.append(dict(arm=Audit281.ARMS[i],group=group,n=len(subset),
                    first_late=sum(p['first_miss'] for p in subset),end_to_end_only=sum(p['late_but_local_ok'] for p in subset),
                    new_losses_zero_and_fresh=sum(p['fresh_zero'] for p in subset),
                    zero_and_fresh_late_in_client_only=sum(p['fresh_zero_wrong_clock'] for p in subset),
                    estimated_zero_local_miss=sum(p['fresh_zero_cross_local'] for p in subset),
                    client_start_before_service_p50=Audit281.quant([p['lease_and_setup']+p['request_to_service'] for p in subset],.5),
                    **{k:round(a,4) for k,a in totals.items()}))
            allq.append(rows);brief.append(x);allrows.extend(v)
        Audit281.require(all(x.keys()==allq[0].keys() for x in allq),'logical match')
        paired=[];cases=[]
        for i,j in ((0,1),(3,2)):
            name=Audit281.ARMS[i]+'-'+Audit281.ARMS[j]
            changes=Audit281.Counter()
            for k,x in allq[i].items():
                y=allq[j][k]
                if x['first_miss'] and not y['first_miss']:changes['first_recovered']+=1
                if y['first_miss'] and not x['first_miss']:changes['first_lost']+=1
                if x['stream_miss'] and not y['stream_miss']:changes['stream_recovered']+=1
                if y['stream_miss'] and not x['stream_miss']:changes['stream_lost']+=1
                if x['strict']==y['strict']:continue
                lost=x['strict']
                changes['lost' if lost else 'recovered']+=1
                cases.append(dict(pair=name,transition='lost' if lost else 'recovered',original_first_ms=x['ttft'],candidate_first_ms=y['ttft'],
                    original_wait=x['control_wait'],candidate_wait=y['control_wait'],original_commit=x['has_commit'],
                    candidate_commit=y['has_commit'],original_stream_miss=x['stream_miss'],candidate_stream_miss=y['stream_miss']))
            original=next(p for p in summary['pairs'] if p['pair']==name)
            Audit281.require((changes['lost'],changes['recovered'])==(original['new_miss'],original['recovered']),'transition counts')
            paired.append(dict(pair=name,**{k:changes[k] for k in ('first_recovered','first_lost','stream_recovered','stream_lost','lost','recovered')}))
        remain=Audit281.remaining(tag,out);mix=Audit281.shape(tag,out)
        Audit281.require(len(mix)==sum(x['lost'] for x in paired),'missing lost path')
        report=dict(run=tag,clock=brief,changes=paired,repeated_failures=remain['repeat_failed'],lost=len(mix),
                    anchors=[plan['anchor_A'],plan['anchor_B']],changed_only_arrival=True,no_hard_guarantee=True,
                    plan=Audit281.PLAN,queries=len(allrows),slo=[120,55],online=False,full_day=False,ready=False)
        if out:
            Audit281.save(out/'clocks.csv',brief);Audit281.save(out/'stages.csv',stages);Audit281.save(out/'waits.csv',groups)
            if cases:Audit281.save(out/'transitions.csv',cases)
            Audit281.save(out/'first_gap_pairs.csv',paired);Audit281.save(out/'receipt_summary.json',report)
        return report,summary


if __name__=='__main__':
    result,summary=Audit281.run()
    for v in result['clock']:
        print({k:v[k] for k in ('arm','n','strict','late_but_local_ok','prepared_clock_only','after_clock_only','control_wait_p99','pre_planner_p99')})
    print(result['changes'])
