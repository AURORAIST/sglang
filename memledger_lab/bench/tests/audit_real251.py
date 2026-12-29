"""Audit measured client receipts; identical contract in all GPU arms."""
from pathlib import Path
import math,json,csv,collections,sys
from collections import Counter,defaultdict
class AuditReal251:
    Counter = Counter
    Path = Path
    collections = collections
    csv = csv
    defaultdict = defaultdict
    json = json
    math = math
    sys = sys

    @staticmethod
    def pct(v,q=.99):
        return round(sorted(v)[AuditReal251.math.ceil(len(v)*q)-1],4) if v else None

    @staticmethod
    def read(p):return AuditReal251.json.loads(p.read_text())

    @staticmethod
    def csvout(p,rows):
        with p.open('w',newline='',encoding='utf-8-sig') as f:
            w=AuditReal251.csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

    @staticmethod
    def analyze(path,name,threshold):
        run=AuditReal251.read(path/'run.json')
        assert run['complete'] and run['parameters']['slo_profile']=='fixed'
        assert (run['parameters']['slo_ttft_ms'],run['parameters']['slo_gap_ms'])==(120,55)
        before=AuditReal251.read(path/'before.json')
        after=AuditReal251.read(path/'after.json')
        summary=AuditReal251.read(path/'summary.json')
        s=summary['rows'][0];assert s['scope']=='all'
        events=[AuditReal251.json.loads(line) for line in (path/'events.jsonl').read_text().splitlines()]
        bys=AuditReal251.defaultdict(list); seen=set()
        for r in events:
            bys[r['session_key']].append(r)
        result=[];c=[];v=[];resume=0;src=AuditReal251.Counter()
        for key,ev in bys.items():
            last=0.;version=0
            src[ev[0]['dataset_source']]+=1
            for r in sorted(ev,key=lambda y:y['start_ms']):
                assert r.get('ok') and r['start_ms']>=last-.05
                release=max(last,r['eligible_ms'])
                assert release<=r['start_ms']+.1
                last=r['end_ms']
                if r['op']=='commit':
                    version+=1;assert version==r['published_version']
                    c.append(r['duration_ms']);continue
                if r.get('resume_version') is not None:
                    assert r['resume_version']==version
                    resume+=1
                assert (key,r['turn']) not in seen
                seen.add((key,r['turn']))
                tt=r['first_token_ms']-r['start_ms']
                assert abs(r['first_token_ms']-r['query_call_ms']-r['ttft_ms']-r.get('admission_wait_ms',0))<.01
                gaps=r.get('gaps_ms',[])
                valid=not r['coalesced'] and len(gaps)==r['output_tokens']-1 and all(AuditReal251.math.isfinite(x) and x>=0 for x in gaps)
                gap=max(gaps,default=0)
                first=tt<=120;cont=valid and gap<=55
                t=r['first_token_ms']-release
                good=int(first and cont)
                if threshold is not None:
                    assert good==int(threshold(r,120.,55.,'fixed'))
                result.append(dict(scene=name,tenant=r['tenant'],session=key,turn=r['turn'],dataset=r['dataset_source'],
                    input_tokens=r['input_tokens'],output_tokens=r['output_tokens'],ttft_ms=round(tt,5),maxgap_ms=round(gap,5),
                    release_ttft_ms=round(t,5),fixed_good=good,fixed_first=int(first),fixed_gap=int(cont),
                    release_good=int(t<=120 and cont),strict_gaps=int(valid),admission_wait_ms=r['admission_wait_ms'],
                    resumed=int(r.get('resume_version') is not None),recovered=int(r.get('recovered',False))))
        assert len(c)==run['plan']['commit'] and len(result)==run['plan']['query'] and len(bys)==run['plan']['sessions']
        good=sum(x['fixed_good'] for x in result)
        assert good==s['slo_attaining_queries']
        def delta(k):return sum(v.get(k,0) for v in after['/memt/stats']['tenants'].values())-sum(v.get(k,0) for v in before['/memt/stats']['tenants'].values())
        assert delta('transactions_published')==len(c)
        v=AuditReal251.Counter((x['fixed_first'],x['fixed_gap']) for x in result)
        return dict(scene=name,seconds=round(summary['seconds'],5),sessions=len(bys),queries=len(result),commits=len(c),resumes=resume,
            good=good,goodput=round(good/summary['seconds'],6),good_pct=round(100*good/len(result),4),miss_gap_only=v[1,0],miss_ttft_only=v[0,1],miss_both=v[0,0],
            ttft_p99_ms=AuditReal251.pct([x['ttft_ms'] for x in result]),gap_p99_ms=AuditReal251.pct([x['maxgap_ms'] for x in result]),commit_p99_ms=AuditReal251.pct(c),
            release_ttft_p99_ms=AuditReal251.pct([x['release_ttft_ms'] for x in result]),release_good=sum(x['release_good'] for x in result),
            under64=sum(x['output_tokens']<64 for x in result),over120=sum(x['maxgap_ms']>120 for x in result),
            query_gap_unobserved=sum(1-x['strict_gaps'] for x in result),kv_resets=delta('kv_resets'),migrations=delta('migrations'),
            mem_transfers=after['/memt/stats']['transfer']['transfers']-before['/memt/stats']['transfer']['transfers'],
            failures=run['failures'],plan_sha256=run['plan']['sha256'],sources=str(dict(src)),vdq_service_plan=int('service_plan' in after['/memt/vdq'])),result

if __name__=='__main__':
    root=Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(root/'bench/python'))
    from workload import Objective
    good = Objective.good
    base=root/'results/real251'
    names={'short_day':base/'gpuB/day','short_return':base/'gpuB/return','day':base/'keep251/day'}
    ms=[];qs=[]
    for n,d in names.items():
        if (d/'summary.json').is_file():
            x,rows=AuditReal251.analyze(d,n,good)
            print(json.dumps(x,ensure_ascii=False));ms.append(x);qs.extend(rows)
    out=base/('complete' if len(ms)==3 else 'pilot')
    out.mkdir(exist_ok=True)
    AuditReal251.csvout(out/'metrics.csv',ms)
    AuditReal251.csvout(out/'queries.csv',qs)

