"""Verify retries against transport and worker clocks. Timers are not completion receipts."""
from split267 import Split267
K = Split267.K
PHASES = Split267.PHASES
analyze = Split267.analyze
attach_rows = Split267.attach_rows
intersect = Split267.intersect
occupancy = Split267.occupancy
partition = Split267.partition
q = Split267.q
import json,hashlib,zipfile
from pathlib import Path
class NotifyAudit268:
    K = K
    PHASES = PHASES
    Split267 = Split267
    analyze = analyze
    attach_rows = attach_rows
    intersect = intersect
    occupancy = occupancy
    partition = partition
    q = q
    Path = Path
    hashlib = hashlib
    json = json
    zipfile = zipfile

    @staticmethod
    def version_audit(d,o):
        inventory=rd(d.parent/'record.json')
        root=NotifyAudit268.Path(__file__).resolve().parents[3];rows=[];files=defaultdict(list)
        for p in sorted(d.glob('imports.*.jsonl')):
            for e in map(NotifyAudit268.json.loads,p.read_text().splitlines()):
                assert e['digest']==inventory['runtime'][e['file']]
                files[e['file']].append(p.name.split('.')[1])
        pid=(d/'pid').read_text().strip();rank=(d/'rank.ready').read_text().strip()
        assert set(files)==set(inventory['runtime']) and pid in files['service.py'] and rank in files['worker_sessions.py']
        with NotifyAudit268.zipfile.ZipFile(d.parent/'runtime.zip') as arc:
            for f,digest in sorted(inventory['runtime'].items()):
                assert digest==NotifyAudit268.hashlib.sha256(arc.read(f)).hexdigest()
                now=NotifyAudit268.hashlib.sha256((root.parent/'sglang-0.5.16/python/sglang/srt/memory/runtime'/f).read_bytes()).hexdigest()
                rows.append(dict(path=f,at_launch=digest,checked=now,still_same=int(now==digest),loaded_by='|'.join(sorted(files[f]))))
        for f,digest in sorted(inventory['sha'].items()):
            now=NotifyAudit268.hashlib.sha256((root/f).read_bytes()).hexdigest()
            rows.append(dict(path=f,at_launch=digest,checked=now,still_same=int(now==digest),loaded_by=''))
        print('snapshot',len(files),'disk changed',[x['path'] for x in rows if not x['still_same']])
        save(o/'snapshot.csv',rows)

    @staticmethod
    def joined(partial=False):
        d,o=loc('268');o.mkdir(exist_ok=True,parents=True)
        if not partial:NotifyAudit268.version_audit(d,o)
        events=[];totals=[];txs=[];pairs=[];arms={};notes=[]
        for mode,a in zip(MODES,ARMS):
            if not (d/(mode+'.warnings')).exists():
                if partial:continue
                raise ValueError('incomplete')
            assert (d/(mode+'.warnings')).read_text()=='0'
            z=rd(d/(mode+'.batch.json'));c=rd(d/(mode+'.client.json'));m=rd(d/(mode+'.notice.json'))
            assert m['enabled']==(a[0]=='B')
            src=fetch(d/mode);db=NotifyAudit268.attach_rows(src,z)
            open_slots=NotifyAudit268.occupancy(z)
            assert not z['overflow'] and all(v['retired'] for v in z['tx'].values())
            notifications={t[0]:t for t in m['notes']};assert len(notifications)==len(m['notes'])
            for k,ts,at,busy,n,head in m['notes']:
                assert k in db and z['tx'][k]['publish'][1]<=ts<=at and busy in (0,1)
                assert not head or (head in db and head!=k)
                assert busy==sum(v['begin'][1]<=ts<v['publish'][1] for v in z['tx'].values())
                notes.append(dict(arm=a,source=ident(db[k]),source_tenant=db[k]['tenant'],busy=busy,
                              delivery=(at-ts)/1e6,eligible=n,head=ident(db[head]) if head else ''))
            matched=set();wake=set();backoff={}
            for w in m['waits']:
                tx=w['tx'];idx=w['index'];r=db[tx]
                acts=[(l,h,s) for t,act,l,h,s in c['attempts'] if t==tx and act=='begin']
                lo,hi,st=acts[idx-1];nxt,resp,res=acts[idx]
                assert st==429 and hi<=w['start']<=w['end']<=nxt and (tx,idx) not in matched
                assert w['deadline']==w['start']+round(w['delay']*1e9)
                matched.add((tx,idx));backoff[ident(r),idx]=w['delay']
                holder=w['source'];after=None
                if w['woke']:
                    assert a[0]=='B' and w['eligible'] and holder in notifications and holder not in wake
                    wake.add(holder)
                    owner,ts,rx,_,_,chosen=notifications[holder]
                    assert chosen==tx and ts==w['signal'] and rx==w['received'] and w['start']<ts<=rx<w['deadline'] and rx<=w['end']
                    after=(nxt-ts)/1e6
                else:assert not holder
                lost=sum(NotifyAudit268.intersect(hi,nxt,u,v) for u,v in open_slots)
                events.append(dict(arm=a,id=ident(r),tenant=r['tenant'],turn=r['turn'],index=idx,
                    eligible=int(w['eligible']),waited=(nxt-hi)/1e6,backoff=w['delay']*1e3,
                    woke=int(w['woke']),origin=ident(db[holder]) if holder else '',signal_to_request=after,
                    before_timer=(w['deadline']-nxt)/1e6 if holder else None,unfilled=(nxt-hi-lost)/1e6,
                    status=res,request_to_reply=(resp-nxt)/1e6))
            assert len(matched)==sum(a1=='begin' and status==429 for k,a1,l,h,status in c['attempts'])
            if m['enabled']:assert len(wake)==sum(bool(v[-1]) for v in m['notes'])
            sub=[x for x in events if x['arm']==a];ws=[x for x in sub if x['woke']]
            qs=list(by(src).values())
            for k,r in db.items():
                rr=[x for x in sub if x['id']==ident(r)]
                txs.append(dict(arm=a,id=ident(r),tenant=r['tenant'],turn=r['turn'],attempts=1+len(rr),wake=sum(x['woke'] for x in rr),
                  to_admit=(z['tx'][k]['begin'][0]-c['tx'][k]['begin'][0])/1e6,own=r['duration_ms'],planned=behind(r)))
            sums=dict(arm=a,commits=len(db),notices=len(notifications),rejected=len({x['id'] for x in sub}),retries=len(sub),eligible=sum(x['eligible'] for x in sub),
               signals_to_waiter=sum(bool(n[-1]) for n in m['notes']),woke=len(ws),accepted_after_wake=sum(x['status']==200 for x in ws),
               timer_advance=sum(x['before_timer'] for x in ws),retry_durations=sum(x['waited'] for x in sub),open=sum(x['unfilled'] for x in sub),
               strict=sum(map(rate,qs)),ttft_p99=NotifyAudit268.q([tt(r) for r in qs]),query_p99=NotifyAudit268.q([behind(r) for r in qs]),commit_p95=NotifyAudit268.q([r['duration_ms'] for r in db.values()],.95))
            totals.append(sums);arms[a]=backoff
            print('audit',a,[(k,round(v,2)) for k,v in sums.items() if k not in ['arm','commits']])
            for x in ws:print('wake',a,x['tenant'],x['turn'],x['status'],round(x['signal_to_request'],2),round(x['before_timer'],2))
        for side,i,j in PAIRS:
            if i not in arms or j not in arms:continue
            overlap=set(arms[i])&set(arms[j])
            assert all(arms[i][k]==arms[j][k] for k in overlap)
            print('matched backoffs',side,len(overlap))
            for k in sorted({r['id'] for r in txs}):
                x,y=[next(r for r in txs if r['id']==k and r['arm']==a) for a in [i,j]]
                pairs.append(dict(pair=side,id=k,tenant=x['tenant'],turn=x['turn'],a_retries=x['attempts']-1,b_retries=y['attempts']-1,
                   wakes=y['wake'],matched=sum(h==k for h,b in overlap),delta_to_admit=y['to_admit']-x['to_admit'],
                   delta_own=y['own']-x['own'],delta_planned=y['planned']-x['planned']))
        if not partial:
            for suffix,rows in [('trials',totals),('timetable',events),('releases',notes),('commits',txs),('comparison',pairs)]:
                if rows:save(o/('notify_'+suffix+'.csv'),rows)

if __name__=='__main__':NotifyAudit268.joined('--partial' in sys.argv)
