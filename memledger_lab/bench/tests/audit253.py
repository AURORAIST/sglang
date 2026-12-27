"""Aggregate fixed-work pairs. Keep all identifiers local to the project."""
from pathlib import Path
from collections import Counter,defaultdict
from evidence252 import save,ROOT
import csv
from statistics import median
D=ROOT/'memledger_lab/results/window253'
def read(name):
    with (D/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def data(s):
    x=read('cost_'+s+'.csv')
    by={(r['session'],r['turn']):r for r in x}
    assert len(by)==len(x)==3584
    return by
def main():
    results=[]
    for a,b in [('128old','512old'),('512base','512old'),('512old','512new'),('512old','autonew'),('128old','autonew'),('128base','512base')]:
        x,y=data(a),data(b)
        assert x.keys()==y.keys()
        stats=Counter()
        diff=Counter()
        rates=defaultdict(list)
        for k,r in y.items():
            u=x[k]
            assert r['tenant']==u['tenant'] and r['at']==u['at']
            change=int(r['ok'])-int(u['ok'])
            diff[r['tenant']]+=change
            rates[r['tenant']].append(int(r['ok']))
            if change:
                old=u if change>0 else r
                state=('T' if float(old['ttft'])>120 else '')+('G' if float(old['gap'])>55 else '')
                assert state
                stats[('gain' if change>0 else 'loss')+state]+=1
        z=dict(before=a,after=b,**{p+s:stats[p+s] for p in ('gain','loss') for s in ('T','G','TG')},up=sum(v>0 for v in diff.values()),down=sum(v<0 for v in diff.values()),worst=round(min(sum(v)/len(v) for v in rates.values()),6))
        assert len(diff)==40
        print('changes',*z.values())
        results.append(z)
    save(D/'changes.csv',results)
    for name,count in [('adaptive.csv',126),('ablation.csv',123),('cost.csv',96)]:
        l=read(name)
        assert len(l)==count
        for r in l:
            if r['split']!='all':continue
            sub=[i for i in l if (i['scenario'],i['mode'],i['budget'])==(r['scenario'],r['mode'],r['budget']) and i['split']!='all']
            assert len(sub)==2
            for key in ('n','ok','won','lost','first_ok','bad_gaps','plan_1s'):
                assert int(r[key])==sum(int(i[key]) for i in sub)
        print('verified',name,count)
if __name__=='__main__':main()
