"""Inspect the same slow requests across arms. No IDs in aggregate output."""
from analyze258 import Analyze258
d = Analyze258.d
fetch = Analyze258.fetch
modes = Analyze258.modes
save = Analyze258.save
from math import ceil
p=d/'trial'
out=[];picked={}
out=[];picked={}
class Slow258:
    Analyze258 = Analyze258
    ceil = ceil
    d = d
    fetch = fetch
    modes = modes
    out = out
    p = p
    picked = picked
    save = save

    @staticmethod
    def idx(xs):return {(x['session_key'],x['turn']):x for x in xs if x['op']=='query'}

    @staticmethod
    def elapsed(x):return x['end_ms']-x['start_ms']

items={k:Slow258.idx(fetch(p/k)) for k in modes}
order={k:sorted(v,key=lambda i:-elapsed(v[i])) for k,v in items.items()}
for label in ('base','poll','joined'):
    for idx0,i in enumerate(order[label][:3]):
        if i in picked:continue
        ref=items['base'][i];picked[i]=len(picked)+1
        for k in modes:
            x=items[k][i]
            out.append(dict(sample=picked[i],arm=k,slow_rank=order[k].index(i)+1,
              elapsed=round(Slow258.elapsed(x),3),first=round(x['first_token_ms']-x['start_ms'],3),
              interior=round(sum(x['gaps_ms'][:-1]),3),last=round(x['gaps_ms'][-1],3),
              after_last=round(x['end_ms']-x['first_token_ms']-sum(x['gaps_ms']),3),
              generated=x['output_tokens'],same_prompt=int(x['prompt_sha256']==ref['prompt_sha256']),
              same_output=int(x['output_sha256']==ref['output_sha256'])))
save(p/'slow.csv',out)
Slow258.items = items
Slow258.order = order
