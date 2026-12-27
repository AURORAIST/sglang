"""Post-hoc evaluation only. No realized EOS passed to the selector."""
from collections import Counter,defaultdict
from statistics import median
from evidence252 import load,save,ROOT,DAY,TTFT,GAP,evidence
import csv,json,math
def reach(rows,decode):
    count=Counter()
    for r in rows:
        if r['op']!='query' or r['first_token_ms']-r['start_ms']>TTFT:
            continue
        i=next((i for i,g in enumerate(r['gaps_ms'],1) if g>GAP),None)
        if i is None:
            continue
        for ms in (55,120,240,480,720):
            count[ms,'cap']+=((64-i)*decode<=ms)
            count[ms,'eos']+=((r['output_tokens']-i)*decode<=ms)
    return [dict(ms=ms,visible=count[ms,'cap'],oracle=count[ms,'eos']) for ms in (55,120,240,480,720)]

def main():
    out=ROOT/'memledger_lab/results/stream252'
    rows,_=load()
    obs=evidence(rows,out)
    save(out/'reach.csv',reach(rows,median(x for x,_ in obs['decode'])))
    def read(name):
        with (out/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
    sums=read('summary.csv')
    tenant=[]
    flips=[]
    for mode,ms in [('joint',240),('joint',480),('finish',120),('finish',240),('finish',480)]:
        rows=read(f'pair_{mode}_{ms}.csv')
        result=next(x for x in sums if x['scenario']=='central' and x['mode']==mode and x['budget']==str(ms) and x['split']=='all')
        assert len(rows)==len({(x['session'],x['turn']) for x in rows})==3584
        win=lost=0
        by=defaultdict(Counter)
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
    save(out/'tenants.csv',tenant)
    save(out/'flips.csv',flips)
    print('verified',len(tenant),len(flips))
if __name__=='__main__':main()
