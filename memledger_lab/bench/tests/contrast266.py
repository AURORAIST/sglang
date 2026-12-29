"""Link earlier exceptions to the next trial and count physical batches only once."""
from flow266 import Flow266
EXT = Flow266.EXT
gap_label = Flow266.gap_label
measure = Flow266.measure
one = Flow266.one
q = Flow266.q
state = Flow266.state
timelines = Flow266.timelines
class Contrast266:
    EXT = EXT
    Flow266 = Flow266
    gap_label = gap_label
    measure = measure
    one = one
    q = q
    state = state
    timelines = timelines

    @staticmethod
    def cases():
        _,old=loc('265');_,o=loc('266')
        watch={(r['op'],r['id']):r['metric'] for r in tab(old,'envelopes')
               if (r['metric']=='strict_loss' and int(r['worse'])) or (r['metric']=='finish' and int(r['worse_all']))}
        for r in tab(o,'envelopes'):
            if r['metric']=='strict_loss' and int(r['worse']):watch.setdefault(('q',r['id']),'new_loss')
        out=[]
        for op,name in [('q','paths'),('c','commits')]:
            for r in tab(o,name):
                a,i=r['arm'],r['id']
                if (op,i) not in watch:continue
                sel=op=='q'
                out.append(dict(op=op,id=i,tenant=r['tenant'],arm=a,reason=watch[op,i],tokens=r['live' if sel else 'tokens'],
                    batch=r.get('batch',''),gear=r.get('gear',''),ttft=r.get('ttft',''),plan_first=r.get('plan_first',''),
                    wait=r['waiting' if sel else 'first_wait'],run=r['forward' if sel else 'own_run'],maxgap=r.get('max_gap',''),
                    strict=r.get('strict',''),finish=r['query_finish' if sel else 'duration'],planned=r['plan_finish' if sel else 'planned']))
        assert len(out)==4*len(watch)
        save(o/'followup.csv',sorted(out,key=lambda x:(x['op'],x['id'],x['arm'])))
        for i,rs in group(out,lambda v:(v['reason'],v['op'],v['id'])).items():
            print('review',i,[(r['arm'],r['tokens'],r['gear'],round(float(r['ttft'] or 0),1),r['strict'],round(float(r['finish']),1)) for r in rs])

    @staticmethod
    def accounting(tag):
        d,o=loc(tag);rows=[];classes=[];totals=[]
        for mode,a in zip(MODES,ARMS):
            z=rd(d/(mode+'.batch.json'));c=rd(d/(mode+'.client.json'))
            axis,br=Contrast266.timelines(z);p={x['i']:x for x in z['profile']};exp=defaultdict(list)
            qs=by(fetch(d/mode))
            for lane,rs in group(qs.values(),lambda v:key(v['session'])).items():
                for r,rid in zip(sorted(rs,key=lambda v:v['start_ms']),c['lanes'][lane],strict=True):
                    times=c['times'][rid];reasons=Counter();losses=[]
                    for s,t,g in zip(times[:-1],times[1:],r['gaps_ms'],strict=True):
                        label,work,dec,other=Contrast266.gap_label(axis,s,t,p,br)
                        if label=='commit_graph':
                            v,ext,_,_=Contrast266.one(axis,s,t)
                            i,ns=max(ext.items(),key=lambda z:z[1])
                            assert br[i]['op']=='commit' and p[i]['gear']==128
                            exp[i].append((r['tenant'],ident(r),g,g-ns/1e6))
                        if g>55:
                            reasons[label]+=1;losses.append(g-55)
                    if tt(r)>120:continue
                    kinds=set(reasons)
                    cls='pass' if not kinds else next(iter(kinds)) if len(kinds)==1 else 'multiple_paths'
                    classes.append(dict(arm=a,id=ident(r),tenant=r['tenant'],cause=cls,breaches=sum(reasons.values()),
                            types='|'.join(sorted(kinds)),peak_excess=max(losses,default=0)))
            batch=[]
            for i,ls in sorted(exp.items()):
                excess=max(0,max(x[2] for x in ls)-55)
                batch.append(dict(arm=a,batch=i,streams=len({x[1] for x in ls}),tenants=len({x[0] for x in ls}),windows=len(ls),
                    late=sum(x[2]>55 for x in ls),wall=br[i]['total_ms'],max_gap=max(x[2] for x in ls),max_excess=excess,
                    available=min(55-x[3] for x in ls)))
            if not batch:continue
            rows.extend(batch)
            vals=[r['max_excess'] for r in batch];head=[r['available'] for r in batch]
            totals.append(dict(arm=a,executed=sum(x['gear']==128 and x['roles']=='C' for x in p.values()),seen=len(batch),
                    multi_tenant=sum(r['tenants']>1 for r in batch),late_batches=sum(v>0 for v in vals),
                    n_windows=sum(r['windows'] for r in batch),n_late=sum(r['late'] for r in batch),
                    available_p50=median(head),excess_p50=median(vals),excess_p95=Contrast266.q(vals,.95)))
            print(tag,'joint',totals[-1])
        save(o/'joint_batches.csv',rows);save(o/'joint_summary.csv',totals);save(o/'stream_constraints.csv',classes)
        for a,rs in group(classes,lambda r:r['arm']).items():
            r=Counter(x['cause'] for x in rs)
            met=next(x for x in tab(o,'metrics') if x['arm']==a)
            assert r['pass']==int(met['joint120']) and len(rs)==164-int(met['late_first'])
            print(tag,'full stream',a,dict(r))

if __name__=='__main__':
    for tag in sys.argv[1:]:
        Contrast266.accounting(tag)
        if tag=='266':Contrast266.cases()
