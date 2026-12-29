from pathlib import Path
import json,math,csv
from collections import defaultdict
class EvaluateFair254:
    @staticmethod
    def main():
        ROOT=Path('/home/lxy/infra/1211/memt-sglang');DAY=ROOT/'memledger_lab/results/real251/keep251/day';OUT=ROOT/'memledger_lab/results/fair254';OUT.mkdir(exist_ok=True)
        ROOT=Path('/home/lxy/infra/1211/memt-sglang');DAY=ROOT/'memledger_lab/results/real251/keep251/day';OUT=ROOT/'memledger_lab/results/fair254';OUT.mkdir(exist_ok=True)
        ROOT=Path('/home/lxy/infra/1211/memt-sglang');DAY=ROOT/'memledger_lab/results/real251/keep251/day';OUT=ROOT/'memledger_lab/results/fair254';OUT.mkdir(exist_ok=True)
        ROOT=Path('/home/lxy/infra/1211/memt-sglang');DAY=ROOT/'memledger_lab/results/real251/keep251/day';OUT=ROOT/'memledger_lab/results/fair254';OUT.mkdir(exist_ok=True)
        rows=[json.loads(x) for x in (DAY/'events.jsonl').read_text().splitlines() if '"op":"query"' in x]
        out=[]
        for name,t,g in [('history',120,55),('fair',500,350)]:
         by=defaultdict(list)
         for r in rows: by[r['tenant']].append(r['first_token_ms']-r['start_ms']<=t and max(r['gaps_ms'],default=0)<=g)
         rates=[sum(v)/len(v) for v in by.values()]
         out.append(dict(slo=name,ttft_ms=t,gap_ms=g,queries=len(rows),dual=sum(sum(v) for v in by.values()),rate=sum(sum(v) for v in by.values())/len(rows),min_tenant=min(rates),max_tenant=max(rates),spread=max(rates)-min(rates),floor85=sum(x>=.85 for x in rates)))
        with (OUT/'summary.csv').open('w',newline='') as f:
         w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
        print(out)


EvaluateFair254.main()
