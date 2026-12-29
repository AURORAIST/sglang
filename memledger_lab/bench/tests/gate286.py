"""Reproduce observed retry clocks, unit calibration and pre-selection lengths on the canonical machine."""
from real273 import Real273
rd = Real273.rd
sha = Real273.sha
require = Real273.require
ROOT = Real273.ROOT
from attempt284 import Attempt284
attempts = Attempt284.run
SPEC = Attempt284.SPEC
from pricing285 import Pricing285
prices = Pricing285.run
from audit286 import Audit286
preview = Audit286.run


class Gate286:
    Attempt284 = Attempt284
    Audit286 = Audit286
    Pricing285 = Pricing285
    Real273 = Real273
    ROOT = ROOT
    SPEC = SPEC
    attempts = attempts
    preview = preview
    prices = prices
    rd = rd
    require = require
    sha = sha

    @staticmethod
    def verify_attempts(contract):
        Gate286.require(contract['online_enabled'] is False and contract['performance_credit'] is False and
            contract['attempts_trial']=='f' and contract['preview_trial']=='g' and contract['training_trial']=='e'
            and contract['freeze_slo']==[120,55] and contract['max_commits']==2,'diagnostic contract')
        for name,digest in contract['hashes'].items():
            Gate286.require(name in ('attempt_pins.json','preview_pins.json') and Gate286.sha(Gate286.SPEC/name)==digest,'new receipt drift')
        Gate286.require(set(contract['hashes'])=={'attempt_pins.json','preview_pins.json'},'both raw manifests required')
        a=Gate286.attempts()
        Gate286.require(a['total_queries']==656 and a['commits']==256 and not a['admission_intervention'] and not a['causal_gain']
                 and a['original_loop'] and a['actual_completion'] and not a['full_day'],'HTTP evidence')
        rows=a['arm_stats']
        Gate286.require([x['arm'] for x in rows]==['A1','B1','B2','A2'] and len(rows)==4,'trial order')
        return a



    @staticmethod
    def run(contract):
        return Gate286._after_attempts(contract,Gate286.verify_attempts(contract))



    @staticmethod
    def _after_attempts(contract,a):
        rows=a['arm_stats']
        b=Gate286.prices()
        Gate286.require(b['native_source']==contract['planner_sha256'] and b['calibration']=='e' and b['check']=='f' and
                b['estimator_only'] and b['same_plan'] and not b['online_performance_claim'] and
                [i['n'] for i in b['initial_members']]==[1312,512],'pricing identity')
        c=Gate286.preview()
        items=c['observations']
        Gate286.require(len(items)==2 and [v['arm'] for v in items]==['A1','B1'] and c['preview_confirmed'] and
                all(v['selected']==228 and v['confirmed']==228 and v['contradiction']==v['selected_unknown']==0
                    and v['candidate_members']==v['known']+v['unknown'] and v['decisions']>0 for v in items)
                and not c['performance_comparison'] and not c['hard_guarantee'] and not c['online_enabled'],'preview coverage')
        return dict(http429=a['http429'],retried=sum(x['retried_tx'] for x in rows),strict=[x['strict'] for x in rows],
            first_refusal_order_pairs=a['first_refusal_order_pairs'],accepted_during_sleep=sum(x['ticket_sleep'] for x in rows),
            physical_all_sleep_ms=round(sum(x['wall_below_all_asleep_ms'] for x in rows),6),
            pricing_members=b['initial_members'],calibration_n=b['single_first_checked'],
            list_counts=[x['candidate_members'] for x in items],confirmed=sum(x['confirmed'] for x in items),
            observed_before_choice=sum(x['prior_known'] for x in items),
            previous_values_changed=sum(x['prior_changed_by_admission'] for x in items),
            early_unexpired=sum(x['early_query_still_on_time'] for x in items),
            late_at_choice=sum(x['early_still_on_time_then_late'] for x in items),
            estimated_saves=None,read_only=True,online=False,full_day=False,release=False)

