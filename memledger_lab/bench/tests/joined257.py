"""Cross-check measured runs; write only bounded aggregate evidence."""
import json,csv,collections,hashlib,math,statistics
from pathlib import Path
from excess257 import metrics,audit
from evidence252 import load,save,ROOT
d=ROOT/'memledger_lab/results/receipt257'
pair=d/'pair'
def fetch(p):
    assert json.loads((p/'run.json').read_text())['complete']
    assert hashlib.sha256((p/'plan.jsonl').read_bytes()).hexdigest()=='cf341e61b242d0db3d21309594b926db3fa1c80378bb9b3a813434c737651f05'
    items=[json.loads(l) for l in (p/'events.jsonl').read_text().splitlines()]
    assert len(items)==228 and all(e['ok'] for e in items)
    assert sum(x['op']=='query' for x in items)==164
    assert json.loads((p/'after.json').read_text())['/memt/stats']['ledger']['failures']==0
    return items
def compare(a,b,label):
    def by(rows):
        z={(x['tenant'],x['session_key'],x['turn'],x['op']):x for x in rows}
        assert len(z)==len(rows)
        return z
    A,B=by(a),by(b)
    assert A.keys()==B.keys() and all(A[k]['at_ms']==B[k]['at_ms'] for k in A)
    q=[k for k in A if k[3]=='query']
    c=[k for k in A if k[3]=='commit']
    for name in ('payload_sha256','published_version','input_tokens','prefills'):
        assert all(A[k][name]==B[k][name] for k in c)
    prompt=[k for k in q if A[k]['prompt_sha256']==B[k]['prompt_sha256']]
    output=[k for k in q if A[k]['output_sha256']==B[k]['output_sha256']]
    both=set(prompt)&set(output)
    changed_first=sum(k[2]==0 and k not in output for k in q)
    return dict(comparison=label,queries=len(q),commit_same=len(c),prompt_diff=len(q)-len(prompt),
        output_diff=len(q)-len(output),same_prompt_changed_output=len(prompt)-len(both),
        both_same=len(both),first_turn_output_diff=changed_first,
        output_length_diff=sum(A[k]['output_tokens']!=B[k]['output_tokens'] for k in q))
def distribution(label):
    # Unpaired aggregate distributions only. The middleware remaps query identifiers.
    p=pair
    s=json.loads((p/(label+'.server.json')).read_text())
    c=json.loads((p/(label+'.client.json')).read_text())
    assert len(s['records'])==len(c['records'])==164 and c['counts']['segments']==164
    a=[(x[2]-x[0])/1e6 for x in s['records'].values()]
    b=[(x[1]-x[0])/1e6 for x in c['records'].values()]
    warnings=int((p/(label+'.warnings')).read_text())
    assert (label=='base' and warnings==65) or (label=='fix' and warnings==0)
    assert not set(s['records']).intersection(c['records'])
    return dict(arm=label,segments=c['counts']['segments'],stream_candidates_removed=s['counts']['filtered'],
          warnings=warnings,client_n=len(b),sender_n=len(a),
          client_end_gt120=sum(x>120 for x in b),sender_end_gt120=sum(x>120 for x in a),
          client_median=round(statistics.median(b),3),sender_median=round(statistics.median(a),3))
def fenced(p):
    s=json.loads((p/'fix.server.json').read_text())['records']
    c=json.loads((p/'fix.client.json').read_text())['records']
    link=json.loads((p/'finish.json').read_text())
    assert set(c)==set(link) and {v[0] for v in link.values()}==set(s) and len(c)==len(s)==164
    samples=[]
    actions=collections.Counter()
    for k,(internal,a,b,steps) in link.items():
        t0,t1,n=c[k]
        p0,begin,p1,m=s[internal]
        assert n==m and t0<t1 and p0<=begin<=p1 and a<=b<=t1
        assert all(a<=x<=y<=b for _,x,y in steps)
        assert all(t[2]<=u[1] for t,u in zip(steps,steps[1:]))
        actions.update(name for name,_,_ in steps)
        ff=sum(y-x for name,x,y in steps if name=='fence')
        assert sum(name=='fence' for name,x,y in steps)==1
        # The two clocks use the same kernel monotonic time source.
        z=[(t1-t0),(p1-p0),a-p1,ff,b-a-ff,t1-b,t0-p0]
        assert z[0]==sum(z[1:6])-z[6]
        samples.append([x/1e6 for x in z])
    print('CALLS',dict(actions))
    out=[]
    names=['client','sender','to_finish','fence','other_finish','after_finish','previous_delivery']
    for name,subset in [('all',samples),('over120',[r for r in samples if r[0]>120]),('within120',[r for r in samples if r[0]<=120])]:
        if not subset:continue
        rec=dict(scope=name,n=len(subset),fence_gt80=sum(r[3]>80 for r in subset),sender_gt120=sum(r[1]>120 for r in subset),
                 fence_largest=sum(r[3]>max(r[1],r[2],r[4],r[5]) for r in subset))
        for j,k in enumerate(names):
            rec[k+'_median_ms']=round(statistics.median(x[j] for x in subset),3)
            rec[k+'_sum_ms']=round(sum(x[j] for x in subset),3)
        out.append(rec)
    return out
def main():
    data={'day':load()[0],'original':fetch(d.parent/'pause256/observe86/short'),'repeat':fetch(d/'repeat'),'merged':fetch(d/'merged')}
    comp=[compare(data['original'],data[k],'original-'+k) for k in ['repeat','merged']]
    for k in ['base','fix']:data[k]=fetch(pair/k)
    comp.append(compare(data['base'],data['fix'],'base-fix'))
    save(d/'routing257.csv',[distribution(k) for k in ('base','fix')])
    p=d/'fence'
    if (p/'finish.json').is_file():
        data['fence']=fetch(p/'fix')
        assert int((p/'fix.warnings').read_text())==0
        save(d/'timing257.csv',fenced(p))
    save(d/'comparison257.csv',comp)
    save(d/'metrics257.csv',[metrics(xs,k) for k,xs in data.items()])
    save(d/'excess257.csv',[audit(xs,k,t) for k,xs in data.items() for t in (55,120,250,350)])
if __name__=='__main__':main()
