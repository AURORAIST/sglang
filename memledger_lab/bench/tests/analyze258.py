"""Bounded join of HTTP, control and scheduler measurements on the same Linux host."""
import collections,json,math,statistics as st,sys
from pathlib import Path
from evidence252 import Evidence252
ROOT = Evidence252.ROOT
save = Evidence252.save
from joined257 import Joined257
fetch = Joined257.fetch
compare = Joined257.compare
from excess257 import Excess257
metrics = Excess257.metrics
audit = Excess257.audit
d=ROOT/'memledger_lab/results/fence258'
modes=('base','joined','poll')
class Analyze258:
    Evidence252 = Evidence252
    Excess257 = Excess257
    Joined257 = Joined257
    Path = Path
    ROOT = ROOT
    audit = audit
    collections = collections
    compare = compare
    d = d
    fetch = fetch
    json = json
    math = math
    metrics = metrics
    modes = modes
    save = save
    st = st
    sys = sys

    @staticmethod
    def quant(xs,p=.99):
        return round(sorted(xs)[Analyze258.math.ceil(p*len(xs))-1],3) if xs else None

    @staticmethod
    def read(p):return Analyze258.json.loads(p.read_text())

    @staticmethod
    def measure(path,label,rows):
        f=Analyze258.read(path/(label+'.fences.json'))
        data=Analyze258.read(path/(label+'.client.json'));c=data['records']
        assert set(f)==set(c) and len(c)==164 and data['counts']['segments']==164
        assert int((path/(label+'.warnings')).read_text())==0
        records=[]
        for k,x in f.items():
            t0,t1,n=c[k]
            enq,at,done,finish,spans,out=x['trace']
            p0,p1,m,wa,wb=out
            calls=x['calls']
            assert [z[0] for z in calls]==(['fence'] if x['used'] else ['fence','status'])
            a,b=x['a'],x['b']
            assert n==m and p0<=p1 and a<=enq<=at<=done<=finish<=calls[0][2]<=b<=t1
            assert t0<t1 and wb>=wa
            overlap=Analyze258.collections.Counter()
            for start,end,op,bs in spans:
                assert start<=end
                overlap[op]+=max(0,min(end,at)-max(enq,start))
            q=at-enq
            assert sum(overlap.values())<=q
            status=sum(y-x for name,x,y in calls if name=='status')
            delta=dict(client=t1-t0,sender=p1-p0,queue=q,work=done-at,extra=finish-done,
                       back=calls[0][2]-finish,status=status,post=t1-b,prev=t0-p0,
                       total=b-a,arrival=a-p1,other=b-a-(calls[0][2]-enq)-status,
                       poll=wb-wa,overlap=sum(overlap.values()),
                       extend=sum(v for u,v in overlap.items() if 'EXTEND' in u or 'MIXED' in u),
                       decode=overlap['DECODE'])
            assert delta['client']==sum(delta[z] for z in ['sender','arrival','queue','work','extra','back','status','other','post'])-delta['prev']
            r={u:v/1e6 for u,v in delta.items()}
            r.update(used=x['used'],ops=tuple(overlap),window=(wa,wb))
            records.append(r)
        gaps=[r['gaps_ms'][-1] for r in rows if r['op']=='query']
        error=max(abs(x-y) for x,y in zip(sorted(gaps),sorted(r['client'] for r in records)))
        print('match',label,len(records),'sorted_gap_max_diff_ms',round(error,3),'spans',Analyze258.collections.Counter(o for r in records for o in r['ops']))
        out=[]
        for scope,part in [('all',records),('over120',[r for r in records if r['client']>120]),('queue80',[r for r in records if r['queue']>80])]:
            z=dict(arm=label,scope=scope,n=len(part),merged=sum(r['used'] for r in part),
                   queue_over80=sum(r['queue']>80 for r in part),extend_over80=sum(r['extend']>80 for r in part),
                   poll_unique_ms=round(sum((b-a)/1e6 for a,b in set(r['window'] for r in part)),3))
            for name in ('client','sender','queue','work','extra','back','status','total','overlap','extend','decode','post','arrival'):
                v=[r[name] for r in part]
                for suffix,value in [('sum',round(sum(v),3)),('p50',round(Analyze258.st.median(v),3) if v else None),('p99',Analyze258.quant(v))]:
                    z[name+'_'+suffix]=value
            out.append(z)
        return out


    @staticmethod
    def query_metrics(rows,arm):
        q=[r for r in rows if r['op']=='query']
        end=[r['gaps_ms'][-1] for r in q]
        def slowdown(r):return r['end_ms']-r['start_ms']
        first=[r['first_token_ms']-r['start_ms'] for r in q]
        maximum=[max(r['gaps_ms'],default=0) for r in q]
        dflt=[x<=120 and y<=55 for x,y in zip(first,maximum)]
        tenant=Analyze258.collections.defaultdict(list)
        for r,t in zip(q,dflt):tenant[r['tenant']].append(int(t))
        return dict(arm=arm,n=len(q),last_gt120=sum(g>120 for g in end),last_p50=round(Analyze258.st.median(end),3),
          last_p99=Analyze258.quant(end),first_p99=Analyze258.quant(first),maxgap_p99=Analyze258.quant(maximum),duration_p99=Analyze258.quant(list(map(slowdown,q))),
          per_tenant_min120=round(min(map(Analyze258.st.mean,tenant.values())),4),joint120=sum(dflt),
          joint500=sum(x<=500 and y<=350 for x,y in zip(first,maximum)),
          sum_last=round(sum(end),3),sum_gap_excess55=round(sum(max(0,g-55) for r in q for g in r['gaps_ms']),3),
          per_tenant_worst55=Analyze258.audit(q,arm,55)['worst_ms_per_gap'])

    @staticmethod
    def main(path):
        rows={k:Analyze258.fetch(path/k) for k in Analyze258.modes if (path/(k+'.warnings')).exists()}
        assert rows
        print('arms',list(rows))
        for label,xs in rows.items():
            Analyze258.metrics(xs,label)
            print('arm',Analyze258.query_metrics(xs,label))
        Analyze258.save(path/'stages.csv',[z for k,xs in rows.items() for z in Analyze258.measure(path,k,xs)])
        Analyze258.save(path/'metrics.csv',[dict(**Analyze258.query_metrics(xs,k),commit_p99=Analyze258.metrics(xs,k)['commit_p99'],
           wall_s=round(max(r['end_ms'] for r in xs)/1000,3)) for k,xs in rows.items()])
        if len(rows)>1:
            pairs=[Analyze258.compare(rows['base'],rows[k],'base-'+k) for k in rows if k!='base']
            Analyze258.save(path/'content.csv',pairs)
            def by(xs):return {(r['session_key'],r['turn']):r for r in xs if r['op']=='query'}
            q={k:by(xs) for k,xs in rows.items()}
            cohort=[i for i in q['base'] if len({(v[i]['prompt_sha256'],v[i]['output_tokens']) for v in q.values()})==1]
            exact=[i for i in cohort if len({v[i]['output_sha256'] for v in q.values()})==1]
            Analyze258.save(path/'paired.csv',[dict(scope=name,**Analyze258.query_metrics([v[i] for i in chosen],k)) for name,chosen in [('same_input_length',cohort),('same_content',exact)] for k,v in q.items()])
            print('comparable',len(cohort),len(exact))

if __name__=='__main__':Analyze258.main(d/(sys.argv[1] if len(sys.argv)>1 else 'trial'))
