"""Attribute every nanosecond between commit intent and worker admission, independently of slot exposure."""
from fair265 import *
from ledger265 import occupancy,intersect,q
from permit267 import K
PHASES=('gate','setup','rejected','retry_gap','accepted')
def partition(intent,sent,admitted,tries,dual):
    assert intent<=sent<=admitted and tries and tries[-1][2]==200
    assert all(x[2]==429 for x in tries[:-1])
    assert all(a<b for a,b in dual) and all(x[1]<=y[0] for x,y in zip(dual,dual[1:]))
    spans=[]
    def add(name,start,end,i):
        assert intent<=start<=end<=admitted
        exposed=sum(intersect(start,end,a,b) for a,b in dual)
        assert 0<=exposed<=end-start
        spans.append((name,start,end,exposed,i))
    add('gate',intent,sent,0)
    tail=sent
    for i,(lo,hi,status) in enumerate(tries,1):
        assert lo<=hi and tail<=lo
        add('setup' if i==1 else 'retry_gap',tail,lo,i)
        if status==429:add('rejected',lo,hi,i)
        else:
            assert lo<=admitted<=hi
            add('accepted',lo,admitted,i)
        tail=hi
    assert sum(b-a for _,a,b,_,_ in spans)==admitted-intent
    assert all(x[2]==y[1] for x,y in zip(spans,spans[1:]))
    return spans
def attach_rows(events,z):
    gs=group([r for r in events if r['op']=='commit'],lambda r:key(r['session']))
    ts=group(z['tx'].items(),lambda t:t[1]['lane'])
    assert gs.keys()==ts.keys()
    out={}
    for lane,rs in gs.items():
        for r,(k,x) in zip(sorted(rs,key=lambda r:r['start_ms']),sorted(ts[lane],key=lambda t:t[1]['begin'][0]),strict=True):
            assert r['input_tokens']==x['tokens'] and x['retired']
            out[k]=r
    assert len(out)==len(z['tx'])==64
    return out
def analyze(tag,out,partial=False):
    d,base=loc(tag);records=[];windows=[];totals=[];progress=[]
    for mode,a in zip(MODES,ARMS):
        if partial and not (d/(mode+'.warnings')).exists():continue
        assert (d/(mode+'.warnings')).read_text()=='0'
        z=rd(d/(mode+'.batch.json'));c=rd(d/(mode+'.client.json'))
        notice=rd(d/(mode+'.notice.json')) if tag=='267' else {}
        rows=attach_rows(fetch(d/mode),z)
        dual=occupancy(z);batches=defaultdict(list);hints=defaultdict(list)
        for p in z['profile']:
            for k in p['owners']:
                if k:batches[k].append(z['batches'][p['i']])
        for k,left,ts,arr in notice.get('hints',[]):
            assert k in rows and ts<=arr and 0<=left<=z['tx'][k]['tokens']
            hints[k].append((left,ts,arr))
        per=[];timing=[]
        for k,r in rows.items():
            x=z['tx'][k];y=c['tx'][k];h=ident(r);assert x['lane']==y['lane']
            start=y['begin'][0];ad,ready=x['begin']
            tries=[(lo,hi,cod) for tx,act,lo,hi,cod in c['attempts'] if tx==k and act=='begin']
            rec=notice['records'][k] if notice else None
            sent=rec['sent'] if rec else start
            if rec:
                assert start<=rec['intent']<=sent and rec['done']>=y['publish'][1]
                if rec['cause']=='ready':
                    assert len(rec['ahead'])<2 and all(n<=K for t,n in rec['ahead'])
                if rec['cause']=='native_timeout':assert sent-rec['intent']>=1_000_000_000
            v=dict(section=tag,arm=a,id=h,tenant=r['tenant'],turn=r['turn'],tokens=x['tokens'])
            seg=partition(start,sent,ad,tries,dual)
            for name,lo,hi,busy,idx in seg:
                windows.append(dict(**v,stage=name,attempt=idx,offset=(lo-start)/1e6,ms=(hi-lo)/1e6,double=busy/1e6,open_ms=(hi-lo-busy)/1e6))
            dt={};bo={}
            for name in PHASES:
                dt[name]=sum(b-u for t,u,b,f,i in seg if t==name)/1e6
                bo[name+'_open']=sum(b-u-f for t,u,b,f,i in seg if t==name)/1e6
            series=batches[k];selected=series[0][1];first=series[0][2]
            enqueue=x['enqueue'][1];published=x['publish'][1]
            assert ready<=enqueue<=selected<=first<=published
            assert all(l[0]>rr[0] and l[1]<=rr[1] for l,rr in zip(hints[k],hints[k][1:]))
            for idx,(left,ts,arr) in enumerate(hints[k]):
                timing.append((arr-ts)/1e6)
                progress.append(dict(**v,step=idx+1,remaining=left,after_intent=(ts-start)/1e6,delivery=(arr-ts)/1e6))
            n_steps=len(series);covered=len(hints[k])
            exact_steps=int(bool(covered) and n_steps==covered and hints[k][-1][0]==0 and
                     all(b[2]<=e[1]<=b[5] for e,b in zip(hints[k],series)))
            full=sum(u[3] for u in seg)/1e6
            row=dict(**v,policy=rec['cause'] if rec else 'legacy',blocked=int(bool(rec and rec['steps'])),retries=len(tries)-1,
              reasons='|'.join(w[0] for w in rec['steps']) if rec else '',**dt,**bo,to_admit=(ad-start)/1e6,full=full,
              outside=(ad-start)/1e6-full,alloc=(ready-ad)/1e6,prepare=(enqueue-ready)/1e6,
              queue=(selected-enqueue)/1e6,dispatch=(first-selected)/1e6,pre_run=(first-ready)/1e6,
              intent_to_first=(first-start)/1e6,held=(published-ready)/1e6,own=r['duration_ms'],planned=behind(r),
              stages=n_steps,hints=covered,all_hints=exact_steps)
            assert abs(sum(dt.values())-row['to_admit'])<1e-5
            assert abs(sum(bo.values())-row['outside'])<1e-5
            assert abs(row['intent_to_first']-row['to_admit']-row['alloc']-row['pre_run'])<1e-5
            records.append(row);per.append(row)
        if not partial:
            original={r['id']:r for r in tab(base,'commits') if r['arm']==a}
            assert len(original)==len(per)==64
            for r in per:
                ref=original[r['id']]
                assert abs(r['full']-float(ref['full']))<.00002 and abs(r['held']-float(ref['held']))<.00002
                assert abs(r['queue']+r['dispatch']-float(ref['first_wait']))<.00002
        total=dict(section=tag,arm=a,blocked=sum(v['blocked'] for v in per),retried=sum(v['retries']>0 for v in per),
             attempts_429=sum(v['retries'] for v in per),timeouts=sum(v['policy']=='native_timeout' for v in per),
             steps=sum(v['stages'] for v in per),hints=len(timing),all_hints=sum(v['all_hints'] for v in per),
             delivery_p99=q(timing) if timing else None)
        for name in (*PHASES,*(k+'_open' for k in PHASES),'to_admit','full','outside','prepare','queue','pre_run','intent_to_first','held','own','planned'):
            vals=[r[name] for r in per]
            total[name+'_sum']=sum(vals)
            total[name+'_p95']=q(vals,.95)
            total[name+'_max']=max(vals)
        totals.append(total)
        print(tag,a,'blocked 429 timeout steps hints matched',*[total[j] for j in ('blocked','attempts_429','timeouts','steps','hints','all_hints')],
          'front double residual retryOpen prerun first held',*[round(total[j+'_sum'],1) for j in ('gate','full','outside','retry_gap_open','pre_run','intent_to_first','held')])
        for r in per:
            if r['retries'] or r['blocked']:
                print(r['tenant'],r['turn'],r['tokens'],r['policy'],r['reasons'],*[round(r[j],2) for j in ['to_admit','gate','full','outside','retry_gap_open','queue','intent_to_first']])
    if not partial:
        for n,rs in [('intents',records),('windows',windows),('summary',totals),('progress',progress)]:
            if rs:save(out/('admission_'+tag+'_'+n+'.csv'),rs)
    return records,totals
if __name__=='__main__':
    _,o=loc('267');o.mkdir(exist_ok=True,parents=True)
    for tag in sys.argv[1:]:analyze(tag.rstrip('+'),o,tag.endswith('+'))
