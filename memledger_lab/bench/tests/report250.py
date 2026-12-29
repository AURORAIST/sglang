from pathlib import Path
import csv, os,json
from collections import defaultdict,Counter
root=Path(os.environ["V"])
traces=defaultdict(list)
summary=[];detail=[]
summary=[];detail=[]
class Report250:
    Counter = Counter
    Path = Path
    csv = csv
    defaultdict = defaultdict
    detail = detail
    json = json
    os = os
    root = root
    summary = summary
    traces = traces

    @staticmethod
    def rows(p):
        with p.open() as f:return list(Report250.csv.DictReader(f))

    @staticmethod
    def save(name,items):
        with (Report250.root/name).open('w') as f:
            w=Report250.csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)

allrows=Report250.rows(root/'all.csv')
assert len(allrows)==30000
focus={(r['scene'],r['id']):r for r in Report250.rows(root.parent/'vdq249/lost.csv')}
for r in Report250.rows(root/'timeline.csv'):traces[r['arm'],r['scene'],r['id']].append(r)
for arm in ['control','joint']:
 for sc in ['day','return','skew']:
    p=root/arm/sc
    events={r['id']:r for r in Report250.rows(p.with_suffix('.events'))}
    meta=json.loads(p.with_suffix('.json').read_text())
    data=[r for r in allrows if r['arm']==arm and r['scene']==sc]
    assert len(data)==len(events)==len(set(x['id'] for x in data))==5000
    sums=Counter()
    for r in data:
        rid=r['id'];e=events[rid]
        value=lambda k:float(r[k])
        sums.update({k:value(k) for k in r if k not in ('id','arm','scene','mem_slots','cold_slots','replicas','resident_at_start')})
        assert abs(value('blocked_ms')-1000*float(e['capacity']))<1e-4
        assert abs(value('queue_ms')-1000*(float(e['capacity'])+float(e['placement'])+float(e['ready'])))<1e-4
        actual=round(1000*(float(e['start'])-float(e['admit'])),5)
        assert actual==20*(value('restore')+value('write'))
        if (sc,rid) not in focus:continue
        f=focus[sc,rid]
        ts=traces[arm,sc,rid]
        blocked=[x for x in ts if x['reason']!='pass']
        bounds=[(float(x['time'])-float(e['release']))*1000+12.01*int(x['next_completion_steps'])+30.01 for x in blocked if int(x['mamba_active'])==3]
        first=ts[0] if ts else None
        at_first=bool(first and first['mamba_active']=='3')
        bound=round(bounds[0],4) if bounds else None
        earliest=round((float(blocked[0]['time'])-float(e['release']))*1000,4) if blocked else None
        detail.append(dict(arm=arm,scene=sc,id=rid,budget=float(f['budget_ms']),ttft=f['base_ms' if arm=='control' else 'joint_ms'],
            first_decision_full=int(at_first),first_block_ms=earliest,optimistic_ttft_at_first_full_ms=bound,
            already_late=int(bound is not None and bound>float(f['budget_ms'])+1e-6),
            first_location=first['location'] if first else 'immediate',actual_transfer_ms=actual,**{k:r[k] for k in r if k not in ('id','arm','scene')}))
    assert sums['restore']==meta['reads'] and sums['write']==meta['writes']
    summary.append(dict(arm=arm,scene=sc,**{k:round(v,4) for k,v in sums.items()}))
Report250.save('summary.csv',summary);Report250.save('detail.csv',detail)
for arm in ['control','joint']:
 d=[r for r in detail if r['arm']==arm]
 assert len(d)==17
 print(arm,'first_full,late_bound,both',sum(r['first_decision_full'] for r in d),sum(r['already_late'] for r in d),sum(r['already_late']*r['first_decision_full'] for r in d))
 for k in ['blocked_ms','reason_mamba_ms','blocked_mem_full_ms','blocked_mem_denied_ms','blocked_resident_ms','blocked_cold_ms','blocked_new_ms','blocked_victim_available_ms','blocked_write_quote_ms','blocked_host_full_ms','restore','write','reuse_replica','actual_transfer_ms']:
    print(k,round(sum(float(r[k]) for r in d),3),sum(float(r[k])>0 for r in d))
 print('all',[(k,round(sum(r[k] for r in summary if r['arm']==arm),3)) for k in ['restore','write','reuse_replica','blocked_mem_denied_ms','blocked_ms','reason_mamba_ms']])

Report250.allrows = allrows
Report250.focus = focus
