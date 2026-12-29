"""Read-only aggregate audit for an identical-work subgroup. No content export."""
from pathlib import Path
import json, math, csv, hashlib
from evidence252 import Evidence252
ROOT = Evidence252.ROOT
save = Evidence252.save
percentile = Evidence252.percentile
class Matched253:
    Evidence252 = Evidence252
    Path = Path
    ROOT = ROOT
    csv = csv
    hashlib = hashlib
    json = json
    math = math
    percentile = percentile
    save = save

    @staticmethod
    def main():
        root=Matched253.ROOT.parent/'experiment-runs/prefill-graph-tile-matrix'
        out=Matched253.ROOT/'memledger_lab/results/window253'
        results={}
        with (out/'matrix.csv').open(encoding='utf-8-sig') as f:
            names=[x['run'] for x in Matched253.csv.DictReader(f)]
        for n in names:
            d=root/n/'arrival'
            assert Matched253.hashlib.sha256((d/'plan.jsonl').read_bytes()).hexdigest()=='cf341e61b242d0db3d21309594b926db3fa1c80378bb9b3a813434c737651f05'
            results[n]={(r['session_key'],r['turn'],r['op']):r for r in map(Matched253.json.loads,(d/'events.jsonl').open())}
        ref=results['g0-t128']
        assert len(results)==11 and all(set(r)==set(ref) for r in results.values())
        q=[k for k in ref if k[2]=='query']
        c=[k for k in ref if k[2]=='commit']
        def same(k,fields):
            return all(ref[k][f] and all(tab[k][f]==ref[k][f] for tab in results.values()) for f in fields)
        assert all(same(k,('payload_sha256','input_tokens')) for k in c)
        prompt=[k for k in q if same(k,('prompt_sha256','input_tokens'))]
        fixed=[k for k in prompt if same(k,('output_sha256','output_tokens'))]
        print('all groups',len(q),len(c),'prompt',len(prompt),'fixed',len(fixed))
        summary=[]
        for n,r in results.items():
            tile=int(n.split('-')[1][1:])
            def perf(group):
                a=[r[k] for k in group]
                return (sum(x['first_token_ms']-x['start_ms']<=120 and max(x['gaps_ms'],default=0)<=55 for x in a),
                        sum(g>55 for x in a for g in x['gaps_ms']),sum(len(x['gaps_ms']) for x in a))
            z=dict(config=n,slices=sum(Matched253.math.ceil(r[k]['input_tokens']/tile) for k in c),diff_prompt=sum(ref[k]['prompt_sha256']!=r[k]['prompt_sha256'] for k in q),diff_out=sum(ref[k]['output_sha256']!=r[k]['output_sha256'] for k in q),
              diff_len=sum(ref[k]['output_tokens']!=r[k]['output_tokens'] for k in q),fixed_dual=perf(fixed)[0],fixed_bad=perf(fixed)[1],fixed_n=perf(fixed)[2],prompt_dual=perf(prompt)[0],prompt_bad=perf(prompt)[1],prompt_n=perf(prompt)[2])
            print(*z.values())
            summary.append(z)
        Matched253.save(out/'matching.csv',summary)

if __name__=='__main__':Matched253.main()
