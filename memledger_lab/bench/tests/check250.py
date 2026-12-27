from pathlib import Path
import os,csv,collections
root=Path(os.environ['V'])
def read(p):return list(csv.DictReader(p.open()))
def save(file,data):
    with (root/file).open('w') as f:
        w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
history=collections.defaultdict(list)
for r in read(root/'timeline.csv'):
    if r['arm']=='joint':history[r['scene'],r['id']].append(r)
allrows=read(root/'all.csv')
out=[];counts=[]
for sc in ['day','skew','return']:
    for arm in ['control','joint']:
        p=root/arm/sc
        e={r['id']:r for r in read(p.with_suffix('.events'))}
        extra=[r for r in allrows if r['arm']==arm and r['scene']==sc and float(r['blocked_ms'])>float(r['reason_mamba_ms'])+.00001]
        assert all(e[r['id']]['commit']=='1' for r in extra)
        counts.append(dict(scene=sc,arm=arm,retained_commits=len(extra),retained_ms=round(sum(float(r['blocked_ms'])-float(r['reason_mamba_ms']) for r in extra),4)))
    for row in read(root/'detail.csv'):
        if row['arm']!='joint' or row['scene']!=sc:continue
        rid=row['id'];seq=history[sc,rid];first=seq[0]
        assert all(r['reason'] in ('pass','mamba') for r in seq)
        assert first['reason']=='mamba' or first['reason']=='pass'
        pre=[]
        for x in seq:
            if x['reason']!='pass': break
            pre.append(x)
        if pre:
            sel=pre[-1]['selected']
            assert sel!='decode' and e[sel]['commit']=='0'
            assert int(pre[-1]['mamba_active'])==2
        else:sel=''
        group=('full_late' if not pre else 'before_full_late') if int(row['already_late']) else 'not_proven_late'
        out.append(dict(scene=sc,id=rid,group=group,unblocked_steps=len(pre),closing_query=sel,first_location=first['location'],initial_mem_slots=first['mem_slots'],initial_mamba_active=first['mamba_active'],budget_ms=row['budget'],first_full_bound_ms=row['optimistic_ttft_at_first_full_ms'],actual_ttft_ms=row['ttft']))
save('opportunities.csv',out);save('commits.csv',counts)
print(collections.Counter(r['group'] for r in out),len(set(r['closing_query'] for r in out if r['closing_query'])))
print(counts)
