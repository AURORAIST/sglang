"""Query-matched outcomes on the two ABBA pairs, with no SLO-based fairness labels."""
import csv,json,statistics as st
from collections import Counter,defaultdict
from evidence252 import ROOT
from joined257 import fetch
from analyze260 import save,q,key,by,rate
from study260 import MODES
p=ROOT/'memledger_lab/results/release260/paired/trial'
out=ROOT/'docs/research/260-lease-fence'
def main():
    rows={m:by(fetch(p/m)) for m in MODES}
    arm=defaultdict(dict)
    for r in csv.DictReader((out/'requests.csv').open()):
        a=r.pop('arm');k=r.pop('lane');arm[a][k]={x:float(v) for x,v in r.items() if x!='tenant' and v}
    assert all(len(arm[x])==164 for x in MODES)
    results=[];deltas=[];failures=[];groups=[]; tenants=[]
    for base,guard in [(MODES[0],MODES[1]),(MODES[3],MODES[2])]:
        assert rows[base].keys()==rows[guard].keys()
        pair=base+'/'+guard
        for subset in ('all','exact'):
            selected=[]
            owners=defaultdict(list)
            for i,r in rows[base].items():
                y=rows[guard][i];k=key(i[0]+'#'+str(i[1]))[:12]
                exact=all(r[f]==y[f] for f in ('prompt_sha256','output_sha256'))
                if subset=='exact' and not exact:continue
                a=arm[base][k];b=arm[guard][k]
                selected.append((a,b))
                owners[r['tenant']].append((a,b))
                if subset=='all' and (rate(r)!=rate(y) or a['release']>80 or b['release']>80 or b['duration']-a['duration']>500):
                    failures.append(dict(pair=pair,lane=k,tenant=r['tenant'],exact=int(exact),base_ok=int(rate(r)),guard_ok=int(rate(y)),
                        release_a=a['release'],release_b=b['release'],ttft_a=a['ttft'],ttft_b=b['ttft'],
                        maxgap_a=a['maxgap'],maxgap_b=b['maxgap'],duration_a=a['duration'],duration_b=b['duration'],
                        mid_a=a['mid'],mid_b=b['mid'],last_a=a['last'],last_b=b['last']))
            for metric in ('release','duration','ttft','mid','last','maxgap','post','first_queue'):
                v=[b[metric]-a[metric] for a,b in selected]
                deltas.append(dict(pair=pair,scope=subset,n=len(selected),metric=metric,better=sum(t<0 for t in v),
                  worse=sum(t>0 for t in v),p50_delta=st.median(v),p95_delta=q(v,.95),sum_delta=sum(v)))
            ratios=[]
            for tenant,vs in sorted(owners.items()):
                rv=st.mean(b['duration']/a['duration'] for a,b in vs)
                ratios.append(rv)
                tenants.append(dict(pair=pair,scope=subset,tenant=tenant,n=len(vs),duration_ratio=rv,
                mean_delta=st.mean(b['duration']-a['duration'] for a,b in vs),
                release_delta=st.mean(b['release']-a['release'] for a,b in vs)))
            groups.append(dict(pair=pair,scope=subset,represented=len(ratios),n=len(selected),
                improved=sum(r<1 for r in ratios),worse=sum(r>1 for r in ratios),median=st.median(ratios),worst=max(ratios)))
    for group,names in [('control',[MODES[0],MODES[3]]),('guard',[MODES[1],MODES[2]])]:
        allrows=[r for m in names for r in arm[m].values()]
        for scope,sub in [('all',allrows),('release80',[r for r in allrows if r['release']>80]),('miss',[r for r in allrows if r['window'] and not r['hit']])]:
            if not sub:continue
            v=dict(group=group,scope=scope,n=len(sub),p50_release=st.median(r['release'] for r in sub),p99_release=q([r['release'] for r in sub]),
                max_release=max(r['release'] for r in sub),first80=sum(r['first_queue']>80 for r in sub),
                guard_hit=sum(r['hit'] for r in sub),windows=sum(r['window'] for r in sub),
                gt80=sum(r['release']>80 for r in sub),max_abs_residual=max(abs(r['op_tail']) for r in sub))
            for field in ('release','queue','work','extend','decode','first_queue','mid','duration','post','last'):
                v[field+'_sum_ms']=sum(r[field] for r in sub)
            results.append(v)
    for name,table in [('pooled',results),('paired_delta',deltas),('regressions',failures),('tenant_pairs',tenants),('tenant_summary',groups)]:
        save(out/(name+'.csv'),table)
    for v in results:print(v['group'],v['scope'],v['n'],round(v['p99_release'],3),v['gt80'])
if __name__=='__main__':main()
