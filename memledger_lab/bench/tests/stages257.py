from pathlib import Path
import json,statistics as st
from evidence252 import Evidence252
class Stages257:
    @staticmethod
    def main():
        save = Evidence252.save
        ROOT = Evidence252.ROOT
        p=ROOT/'memledger_lab/results/receipt257/fence'
        client=json.loads((p/'fix.client.json').read_text())['records']
        server=json.loads((p/'fix.server.json').read_text())['records']
        mapping=json.loads((p/'finish.json').read_text())
        stages=[]
        for k,(rid,a,b,ops) in mapping.items():
            t0,t1,n=client[k]
            p0,begin,p1,m=server[rid]
            assert [o[0] for o in ops]==['fence','status']
            (_,f0,f1),(_,s0,s1)=ops
            assert n==m and a<=f0<=f1<=s0<=s1<=b<=t1
            stages.append([(t1-t0)/1e6,(p1-p0)/1e6,(f1-f0)/1e6,(s1-s0)/1e6,((b-a)-(f1-f0)-(s1-s0))/1e6])
        print('counts',len(stages))
        out=[]
        for k,z in [('all',stages),('over120',[x for x in stages if x[0]>120]),('within120',[x for x in stages if x[0]<=120]),('over120_fence_le80',[x for x in stages if x[0]>120 and x[2]<=80])]:
            if not z:continue
            row=dict(scope=k,n=len(z),sender_gt80=sum(x[1]>80 for x in z),fence_gt80=sum(x[2]>80 for x in z),status_gt80=sum(x[3]>80 for x in z),sender_and_fence_gt80=sum(min(x[1],x[2])>80 for x in z))
            for i,name in enumerate(['client','sender','fence','status','remaining_finish']):
                row[name+'_median_ms']=round(st.median(x[i] for x in z),3)
                row[name+'_sum_ms']=round(sum(x[i] for x in z),3)
            out.append(row)
        save(p.parent/'stages257.csv',out)


Stages257.main()
