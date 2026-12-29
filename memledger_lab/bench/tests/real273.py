"""Read archived MemT runs. Never open a server connection or manufacture requests."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from math import ceil, isclose, isfinite
from pathlib import Path
from statistics import median, mean
import sys

ROOT = Path(__file__).resolve().parents[3]
LAB = ROOT / 'memledger_lab'
OUT = ROOT / 'docs/research/273-real-windows'
EXPERIMENTS = ROOT.parent / 'experiment-runs'
WILD = ROOT.parent / 'dataset/traces/wildchat_0615_merged'
PLAN = EXPERIMENTS / 'wildchat-real-merged-plan'
TARGET = 'tiered24-adaptive8-v7-fifo-vdq'
PIN = '0c1044567d93588855f5e9ddbd18243a488576f602e924bc7e93a54372166465'
CORPUS = 'fca53dd1999b4a7349d950f99bc38f082bb1b8758b46895f9b9464040ebcf6d6'
sys.path.insert(0, str(LAB / 'bench/python'))
from workload import Objective
halves = Objective.halves
ttft = Objective.ttft


class Real273:
    CORPUS = CORPUS
    Counter = Counter
    EXPERIMENTS = EXPERIMENTS
    LAB = LAB
    OUT = OUT
    Objective = Objective
    PIN = PIN
    PLAN = PLAN
    Path = Path
    ROOT = ROOT
    TARGET = TARGET
    WILD = WILD
    ceil = ceil
    csv = csv
    defaultdict = defaultdict
    halves = halves
    hashlib = hashlib
    isclose = isclose
    isfinite = isfinite
    json = json
    mean = mean
    median = median
    sys = sys
    ttft = ttft

    @staticmethod
    def require(condition, what):
        if not condition:
            raise ValueError(what)



    @staticmethod
    def rd(p):
        return Real273.json.loads(p.read_text(encoding='utf8'))



    @staticmethod
    def records(p):
        with p.open(encoding='utf8') as f:
            return [Real273.json.loads(line) for line in f]



    @staticmethod
    def sha(p):
        with p.open('rb') as f:
            return Real273.hashlib.file_digest(f,'sha256').hexdigest()



    @staticmethod
    def save(p, data):
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix=='.json':
            p.write_text(Real273.json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        else:
            Real273.require(data, 'empty table '+p.name)
            with p.open('w', newline='', encoding='utf8') as f:
                w=Real273.csv.DictWriter(f,fieldnames=list(data[0]))
                w.writeheader()
                w.writerows(data)



    @staticmethod
    def quant(vals,p=.99):
        v=sorted(vals)
        return round(v[max(0,Real273.ceil(len(v)*p)-1)],4) if v else None



    @staticmethod
    def classify(s):
        if not isinstance(s,dict) or not s.get('enabled'):
            return 'off_or_missing'
        if {'policy','decode_width','admitted','service_plan'} <= s.keys():
            return 'planner_snapshot'
        if set(s)=={'enabled','fair_guard'} and s['fair_guard'].get('enabled'):
            return 'guard_only'
        return 'unverified'



    @staticmethod
    def policy(d,expected_tp):
        reports=[Real273.rd(d/f) for f in ('before.json','after.json')]
        for r in reports:
            Real273.require(r['/memt/stats']['tp_size']==expected_tp, 'TP mismatch')
        vs=[r['/memt/vdq'] for r in reports]
        Real273.require(Real273.classify(vs[0])==Real273.classify(vs[1]), 'policy identity drift')
        for v in vs:
            g=v.get('fair_guard',{})
            if g:
                Real273.require((g['ttft_ms'],g['gap_ms'])==(120,55),'guard SLO')
        return dict(route=Real273.classify(vs[1]),policy=vs[1].get('policy',''),
                    guard_delta=vs[1].get('fair_guard',{}).get('admitted',0)-vs[0].get('fair_guard',{}).get('admitted',0),
                    planner_delta=vs[1]['admitted']-vs[0]['admitted'] if 'admitted' in vs[0] and 'admitted' in vs[1] else None)



    @staticmethod
    def check_contract(x,plan_hash,corpus_hash,*,tail=False):
        c=x['slo_contract']
        Real273.require(x['complete'] and x['failures']==0 and x['seconds']>0,'incomplete')
        Real273.require(x['plan']['sha256']==plan_hash and x['hashes']['corpus.jsonl']==corpus_hash,'input identity')
        Real273.require((c['evaluation_profile'],c['evaluation_base_ms'],c['evaluation_gap_ms'],c['mismatch'])==
                (('off',None,None,False) if tail else ('fixed',120,55,False)),'contract drift')



    @staticmethod
    def index(plan):
        return {(s['session_key'],e['turn'],e['op']):(s,e) for s in plan for e in s['events']}



    @staticmethod
    def fingerprint(row):
        return (row['session_key'],row['turn'],row['op'])



    @staticmethod
    def checked_events(d,planned,*,tail=False):
        rows=Real273.records(d/'events.jsonl')
        Real273.require(len(rows)==len(planned) and {Real273.fingerprint(r) for r in rows}==planned.keys(),'event coverage')
        for r in rows:
            s,e=planned[Real273.fingerprint(r)]
            Real273.require(r['ok'] and all(r[k]==s[k] for k in ('tenant','source','weight','arrival_ms')) and
                    all(r[k]==e[k] for k in ('at_ms','op','tokens')), 'plan/event identity')
            if r['op']=='query':
                Real273.require(r['ttft_budget_ms']==(None if tail else 120) and r['output_tokens']>0 and not r['coalesced'] and
                        len(r['gaps_ms'])==r['output_tokens']-1 and all(Real273.isfinite(g) and g>=0 for g in r['gaps_ms']), 'invalid stream')
                Real273.require(abs(r['first_token_ms']-r['at_ms']-r['planned_ttft_ms'])<1e-5, 'planned TTFT clock')
        return rows



    @staticmethod
    def partition(start,end,prior_session,prior_event,due):
        # Each barrier is charged once. Open/close, dispatch and wakeups remain residual.
        Real273.require(due<=start+0.001 and start<=end and max(prior_session,prior_event)<=start+.001,'timeline not serial')
        a=max(due,prior_session)
        b=max(a,prior_event)
        return a-due,b-a,start-b



    @staticmethod
    def lag_ledger(rows):
        by_lane=Real273.defaultdict(list)
        for r in rows:
            by_lane[r['tenant'],r['session_key']].append(r)
        prev_end=Real273.defaultdict(float)
        output=[]
        for (tenant,sid),rs in sorted(by_lane.items(),key=lambda p:min(r['start_ms'] for r in p[1])):
            old=prev_end[tenant]
            last=0.
            before='open'
            version=0
            for r in sorted(rs,key=lambda r:r['start_ms']):
                a,b,c=Real273.partition(r['start_ms'],r['end_ms'],old,last,r['at_ms'])
                Real273.require(abs(r['at_ms']-r['eligible_ms'])<.001 and abs(a+b+c-r['lag_ms'])<.001,'due clock')
                if r['op']=='query':
                    t=Real273.ttft(r)
                    g=max(r['gaps_ms'],default=0)
                    f_ok,g_ok=Real273.halves(r)
                    planned_ok=r['planned_ttft_ms']<=120
                    Real273.require(Real273.isclose(a+b+c+t,r['planned_ttft_ms'],abs_tol=.001),'clock sum')
                    output.append(dict(key=Real273.fingerprint(r),tenant=tenant,turn=r['turn'],before=before,
                        other_session=a,same_session=b,residual=c,lag=a+b+c,service=t,planned=r['planned_ttft_ms'],
                        first=f_ok,gap=g,gap_ok=g_ok,passed=f_ok and g_ok,planned_pass=planned_ok and g_ok,
                        output=r['output_tokens'],prompt_hash=r['prompt_sha256'],output_hash=r['output_sha256'],
                        calls=r['query_call_ms']-r['start_ms'],net_admission=r['admission_wait_ms']))
                else:
                    version+=1
                    Real273.require(r['published_version']==version, 'commit version drift')
                last=r['end_ms']
                before=r['op']
            prev_end[tenant]=last
        return output



    @staticmethod
    def describe(name,qs,seconds):
        n=len(qs)
        count=Real273.Counter((q['first'],q['gap_ok']) for q in qs)
        users=Real273.defaultdict(list)
        for r in qs:users[r['tenant']].append(r)
        rates=[Real273.mean(r['passed'] for r in v) for v in users.values()]
        planned=[Real273.mean(r['planned_pass'] for r in v) for v in users.values()]
        good=count[True,True]
        return dict(run=name,n=n,passed=good,first_only=count[False,True],gap_only=count[True,False],both=count[False,False],
            planned_pass=sum(r['planned_pass'] for r in qs),goodput=round(good/seconds,6),seconds=round(seconds,4),
            tenants=len(rates),zero=sum(x==0 for x in rates),planned_zero=sum(x==0 for x in planned),
            macro=round(Real273.mean(rates),6),minimum=min(rates),macro_planned=round(Real273.mean(planned),6),
            jain=round(sum(rates)**2/(len(rates)*sum(x*x for x in rates)),6) if good else None,
            ttft_p99=Real273.quant(r['service'] for r in qs),planned_p99=Real273.quant(r['planned'] for r in qs),
            lag_p99=Real273.quant(r['lag'] for r in qs),maxgap_p99=Real273.quant(r['gap'] for r in qs),
            expired_before_start=sum(r['lag']>120 for r in qs),cross_session_gt120=sum(r['other_session']>120 for r in qs),
            both_barriers_gt120=sum(r['same_session']+r['other_session']>120 for r in qs),
            missed_due_to_lag=sum(r['passed'] and not r['planned_pass'] for r in qs),
            service_median=round(Real273.median(r['service'] for r in qs),4),lag_median=round(Real273.median(r['lag'] for r in qs),4),
            planned_median=round(Real273.median(r['planned'] for r in qs),4))



    @staticmethod
    def audit_wild(out=OUT):
        manifest=Real273.rd(Real273.WILD/'manifest.json')
        plan=Real273.rd(Real273.PLAN/'plan.json')
        Real273.require(Real273.sha(Real273.PLAN/'plan.jsonl')==Real273.PIN==plan['plan_sha256'],'unexpected wildchat plan')
        Real273.require(Real273.sha(Real273.WILD/'corpus.jsonl')==Real273.CORPUS==manifest['hashes']['corpus.jsonl']==plan['trace']['corpus_sha256'],'unexpected corpus')
        sessions=Real273.records(Real273.PLAN/'plan.jsonl')
        ids={r['id'] for r in Real273.records(Real273.WILD/'corpus.jsonl')}
        Real273.require(len(sessions)==len(ids)==204 and ids=={s['source'] for s in sessions},'corpus coverage')
        planned=Real273.index(sessions)
        Real273.require(len(planned)==1515 and len({s['tenant'] for s in sessions})==139,'wildchat scope')
        report=[]; tables={}; failed=[]; waits=[]; membership=[]
        for d in sorted(Real273.EXPERIMENTS.glob('wildchat-merged-*/arrival')):
            label=d.parent.name.removeprefix('wildchat-merged-')
            x=Real273.rd(d/'run.json')
            if not x.get('complete'):
                failed.append(dict(run=label,reason='incomplete',rows=sum(1 for _ in (d/'events.jsonl').open())))
                continue
            Real273.require(Real273.sha(d/'plan.jsonl')==Real273.PIN,'copied plan drift')
            Real273.check_contract(x,Real273.PIN,Real273.CORPUS)
            Real273.require(x['parameters']['max_lanes']==0 and x['parameters']['speedup']==40, 'replay mismatch')
            rows=Real273.checked_events(d,planned)
            qs=Real273.lag_ledger(rows)
            Real273.require(len(qs)==1087,'query coverage')
            pol=Real273.policy(d,2)
            cap=x['capabilities']
            pools=cap['pools']
            eff=cap['capacity']['effective']
            summary=Real273.describe(label,qs,x['seconds'])
            report.append(dict(**summary,tp=2,retain=x['parameters']['retain'],declared=pools['resident_slots'],
                physical=eff['resident_slots'],candidate=pools['candidate_slots'],host=pools['host_slots'],
                **pol,event_sha256=Real273.sha(d/'events.jsonl'),run_sha256=Real273.sha(d/'run.json')))
            tables[label]={q['key']:q for q in qs}
            if label==Real273.TARGET:
                for k in ('other_session','same_session','residual','calls','net_admission','service','lag','planned','gap'):
                    vals=[q[k] for q in qs]
                    waits.append(dict(field=k,positive=sum(v>0 for v in vals),gt120=sum(v>120 for v in vals),
                                 total_ms=round(sum(vals),4),median=round(Real273.median(vals),4),p99=Real273.quant(vals),peak=round(max(vals),4)))
                for before in ['open','query','commit']:
                    part=[r for r in qs if r['before']==before]
                    membership.append(dict(predecessor=before,queries=len(part),arrived_late=sum(r['lag']>120 for r in part),
                        previous_event_gt120=sum(r['same_session']>120 for r in part),previous_session_gt120=sum(r['other_session']>120 for r in part),
                        start_pass=sum(r['passed'] for r in part),planned_pass=sum(r['planned_pass'] for r in part),
                        lag_p99=Real273.quant(r['lag'] for r in part)))
        Real273.require(Real273.TARGET in tables and len(tables)>1, 'target unavailable')
        keys=tables[Real273.TARGET].keys()
        Real273.require(all(t.keys()==keys for t in tables.values()),'query set drift')
        stable=Real273.Counter()
        for k in keys:
            run=[t[k] for t in tables.values()]
            stable['always_gap_failure']+=all(not r['gap_ok'] for r in run)
            stable['always_first_failure']+=all(not r['first'] for r in run)
            stable['always_pass']+=all(r['passed'] for r in run)
            stable['never_pass']+=not any(r['passed'] for r in run)
            stable['always_expired_before_start']+=all(r['lag']>120 for r in run)
            stable['identical_prompt_and_output']+=len({(r['prompt_hash'],r['output_hash']) for r in run})==1
        result=dict(corpus=Real273.CORPUS,plan=Real273.PIN,conversations=len(sessions),tenants=139,queries=1087,commits=428,
            speedup=40,window_hours=2.5,complete=len(report),excluded=failed,
            routes=dict(Real273.Counter(r['route'] for r in report)),stable=dict(stable),
            # No causal comparison: these archives deliberately span different settings.
            target=next(r for r in report if r['run']==Real273.TARGET),target_waits=waits,by_predecessor=membership,
            effects_estimated=False)
        Real273.save(out/'wildchat_archives.csv',report)
        Real273.save(out/'wildchat_timing.csv',waits)
        Real273.save(out/'wildchat_predecessors.csv',membership)
        Real273.save(out/'wildchat.json',result)
        return result



if __name__=='__main__':
    print(json.dumps(Real273.audit_wild(),indent=2))
