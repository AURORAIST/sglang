"""Reconcile two replay arms by request. No paired outcomes feed scheduling."""
import csv,json,os,statistics
from pathlib import Path
from collections import Counter
from sglang.srt.memory.ledger.service_path import Service,Wait,query_loss
from sglang.srt.memory.ledger.impact import Impact
from sglang.srt.memory.slo import ttft_budget_ms
root=Path(os.environ['V'])
names='unseen blocked nonresident ready decision transfer compute'.split()
rows=[];summary=[]
rows=[];summary=[]
lost=[r for r in rows if r['result']=='lost']
old={(x['scene'],x['id']) for x in csv.DictReader((root.parent/'vdq248/changes.csv').open()) if x['arm']=='joint' and x['before']=='ok'}
class Audit249:
    Counter = Counter
    Impact = Impact
    Path = Path
    Service = Service
    Wait = Wait
    csv = csv
    json = json
    lost = lost
    names = names
    old = old
    os = os
    query_loss = query_loss
    root = root
    rows = rows
    statistics = statistics
    summary = summary
    ttft_budget_ms = ttft_budget_ms

    @staticmethod
    def load(path):
        with path.open() as f:
            rows=list(Audit249.csv.DictReader(f))
        items={x['id']:x for x in rows}
        assert len(items)==len(rows)
        return items


    @staticmethod
    def save(name,rows):
        with (Audit249.root/name).open('w') as f:
            w=Audit249.csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


    @staticmethod
    def paths(folder,sc):
        p=folder/sc
        events=Audit249.load(p.with_suffix('.events'))
        observed=Audit249.load(p.with_suffix('.csv'))
        assert len(events)==5000 and len(observed)==3584
        result={}
        actions={}
        for a in Audit249.csv.DictReader(p.with_suffix('.actions').open()):
            if a['action'] not in ('reuse','rebuild'): continue
            rid=a['trigger']
            assert rid not in actions and int(a['version'])==int(events[rid]['version'])
            assert a['session']==rid.rsplit('@',1)[0]
            actions[rid]=a
        for rid,e in events.items():
            get=lambda k: float(e[k])
            commit=int(e['commit'])
            unseen=get('seen')-get('release')
            # Match the replay arrival boundary, never clamp a real time reversal.
            assert unseen >= -1e-10
            wait=Audit249.Wait(max(0.,unseen),get('capacity'),get('placement'),get('ready'))
            finish=get('end' if commit else 'first')
            publish=.020 if commit else 0.
            service=Audit249.Service(finish-get('start')-publish,publish,get('start')-get('admit'),get('decision'))
            busy=sum(get(k) for k in ('decode_wait','commit_wait','prefill_wait'))
            wait.reconcile(service,finish-get('release'),busy)
            a=actions.get(rid,{})
            effective=int(e['n'])-(int(a['prefix']) if a.get('action')=='reuse' else 0)
            assert abs(service.compute-(.03 if effective<=64 else .06))<1e-7
            if commit: continue
            o=observed[rid]
            budget=Audit249.ttft_budget_ms(int(e['n']),120,'length')
            assert abs((finish-get('release'))*1000-float(o['ttft_ms']))<1e-5
            parts=[wait.unseen,wait.blocked,wait.nonresident,wait.ready,service.decision,service.transfer,service.compute]
            result[rid]=dict(tenant=o['tenant'],budget=budget,ttft=float(o['ttft_ms']),gap=float(o['max_gap_ms']),
                loss=Audit249.query_loss(float(o['ttft_ms']),float(o['max_gap_ms']),budget,120),
                lifecycle=a.get('action','first'),parts=parts,release=get('release'))
        return result


for sc in ('day','skew','return'):
    base,alt=[Audit249.paths(root/arm,sc) for arm in ('control','joint')]
    assert base.keys()==alt.keys()
    impact=Impact('joint_miss','control')
    for rid,a in base.items():
        b=alt[rid]
        assert (a['tenant'],a['budget'])==(b['tenant'],b['budget'])
        impact.add(b['loss'],a['loss'])
        delta=[round((y-x)*1000,6) for x,y in zip(a['parts'],b['parts'])]
        assert abs(sum(delta)-(b['ttft']-a['ttft']))<1e-4
        if a['loss']==b['loss']:continue
        rows.append(dict(scene=sc,id=rid,tenant=a['tenant'],result='lost' if b['loss'] else 'saved',
            budget_ms=a['budget'],base_ms=a['ttft'],joint_ms=b['ttft'],base_gap=a['gap'],joint_gap=b['gap'],
            base_path=a['lifecycle'],joint_path=b['lifecycle'],release_shift_ms=round(1000*(b['release']-a['release']),6),
            **dict(zip((n+'_delta_ms' for n in names),delta))))
    summary.append(dict(scene=sc,**impact.snapshot()))
assert {(r['scene'],r['id']) for r in lost}==old
Audit249.save('changes.csv',rows);Audit249.save('lost.csv',lost);Audit249.save('summary.csv',summary)
print('reconciled',30000,'events',21504,'query paths',len(lost),'lost')
print('lifecycle',Counter((r['base_path'],r['joint_path']) for r in lost))
for n in names:
    v=[x[n+'_delta_ms'] for x in lost]
    print(n,'positive',sum(t>0 for t in v),'median',statistics.median(v),'total',round(sum(v),4))
print('largest',Counter(max(names,key=lambda n:r[n+'_delta_ms']) for r in lost))

