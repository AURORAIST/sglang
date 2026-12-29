"""Post-hoc evaluation only. No realized EOS passed to the selector."""
from collections import Counter,defaultdict
from statistics import median
from evidence252 import Evidence252
load = Evidence252.load
save = Evidence252.save
ROOT = Evidence252.ROOT
DAY = Evidence252.DAY
TTFT = Evidence252.TTFT
GAP = Evidence252.GAP
evidence = Evidence252.evidence
import csv,json,math
class AuditStream252:
    Evidence252 = Evidence252
    Counter = Counter
    DAY = DAY
    GAP = GAP
    ROOT = ROOT
    TTFT = TTFT
    csv = csv
    defaultdict = defaultdict
    evidence = evidence
    json = json
    load = load
    math = math
    median = median
    save = save

    @staticmethod
    def reach(rows,decode):
        count=AuditStream252.Counter()
        for r in rows:
            if r['op']!='query' or r['first_token_ms']-r['start_ms']>AuditStream252.TTFT:
                continue
            i=next((i for i,g in enumerate(r['gaps_ms'],1) if g>AuditStream252.GAP),None)
            if i is None:
                continue
            for ms in (55,120,240,480,720):
                count[ms,'cap']+=((64-i)*decode<=ms)
                count[ms,'eos']+=((r['output_tokens']-i)*decode<=ms)
        return [dict(ms=ms,visible=count[ms,'cap'],oracle=count[ms,'eos']) for ms in (55,120,240,480,720)]


    @staticmethod
    def main():
        out=AuditStream252.ROOT/'memledger_lab/results/stream252'
        rows,_=AuditStream252.load()
        obs=AuditStream252.evidence(rows,out)
        AuditStream252.save(out/'reach.csv',AuditStream252.reach(rows,AuditStream252.median(x for x,_ in obs['decode'])))
        def read(name):
            with (out/name).open(encoding='utf-8-sig') as f:return list(AuditStream252.csv.DictReader(f))
        sums=read('summary.csv')
        tenant=[]
        flips=[]
        for mode,ms in [('joint',240),('joint',480),('finish',120),('finish',240),('finish',480)]:
            rows=read(f'pair_{mode}_{ms}.csv')
            result=next(x for x in sums if x['scenario']=='central' and x['mode']==mode and x['budget']==str(ms) and x['split']=='all')
            assert len(rows)==len({(x['session'],x['turn']) for x in rows})==3584
            win=lost=0
            by=AuditStream252.defaultdict(AuditStream252.Counter)
            for x in rows:
                a,b=int(x['base_ok']),int(x['ok'])
                y=by[x['tenant']]
                y.update(n=1,base=a,after=b,won=int(a<b),lost=int(a>b))
                win+=a<b
                lost+=a>b
                if a!=b:
                    flips.append(dict(mode=mode,budget=ms,change='won' if a<b else 'lost',**x))
            assert int(result['won'])==win and int(result['lost'])==lost
            assert len(by)==40
            for name,y in sorted(by.items()):
                tenant.append(dict(mode=mode,budget=ms,tenant=name,**y))
        AuditStream252.save(out/'tenants.csv',tenant)
        AuditStream252.save(out/'flips.csv',flips)
        print('verified',len(tenant),len(flips))

if __name__=='__main__':AuditStream252.main()
