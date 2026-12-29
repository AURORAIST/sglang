"""G2 passive HTTP attempt clocks. Correlate only matched real client and worker receipts."""
from collections import Counter,defaultdict
from pathlib import Path
from real273 import Real273
ROOT = Real273.ROOT
LAB = Real273.LAB
require = Real273.require
rd = Real273.rd
records = Real273.records
save = Real273.save
sha = Real273.sha
quant = Real273.quant
from evidence277 import Evidence277
MODES = Evidence277.MODES
FOLDER = Evidence277.FOLDER
M = Evidence277.M
receipts = Evidence277.receipts
from ledger265 import Ledger265
key = Ledger265.key
ident = Ledger265.ident
group = Ledger265.group
from trial280 import Trial280
LABELS = Trial280.LABELS
from observe283 import Observe283
validate = Observe283.validate
check_live = Observe283.check_live
from retry283 import Retry283
analyze = Retry283.analyze
from pressure283 import Pressure283
scan = Pressure283.scan
from commitwait282 import Commitwait282
commits = Commitwait282.run
from audit281 import Audit281
clocks = Audit281.run

OUT=ROOT/'docs/research/284-attempt-clock'
PATH=FOLDER/'f'
TRIAL=PATH/'trial'
SPEC=ROOT/'docs/research/272-spec-goals'


class Attempt284:
    Audit281 = Audit281
    Commitwait282 = Commitwait282
    Evidence277 = Evidence277
    Ledger265 = Ledger265
    Observe283 = Observe283
    Pressure283 = Pressure283
    Real273 = Real273
    Retry283 = Retry283
    Trial280 = Trial280
    Counter = Counter
    FOLDER = FOLDER
    LAB = LAB
    LABELS = LABELS
    M = M
    MODES = MODES
    OUT = OUT
    PATH = PATH
    Path = Path
    ROOT = ROOT
    SPEC = SPEC
    TRIAL = TRIAL
    analyze = analyze
    check_live = check_live
    clocks = clocks
    commits = commits
    defaultdict = defaultdict
    group = group
    ident = ident
    key = key
    quant = quant
    rd = rd
    receipts = receipts
    records = records
    require = require
    save = save
    scan = scan
    sha = sha
    validate = validate

    @staticmethod
    def real_timers(d,m,c,z,sec,arm):
        data=c['attempt283']
        raw=data['attempts']
        Attempt284.require(data['errors']==0,'incomplete observer')
        check=Attempt284.check_live(d,m)
        Attempt284.require(check==Attempt284.validate(c['tx'],z['tx'],raw,data['waits']),'stale attempt ledger')
        attempts=Attempt284.group([a for a in raw if a[1]=='begin'],lambda r:r[0])
        sleeps={h:[] for h in attempts};counts=Attempt284.Counter()
        for w in data['waits']:
            h=w['tx']
            a,b=w['start'],w['end']
            Attempt284.require(w['index']==len(sleeps[h])+1 and attempts[h][w['index']-1][-1]==429,'timer order mismatch')
            sleeps[h].append((a,b));counts['sleep_ns']+=b-a
            counts['returns_during_sleep']+=sum(a<v['publish'][1]<b for v in z['tx'].values())
        counts['rejected_http_ns']=sum(b-a for h,act,a,b,status in raw if act=='begin' and status==429)
        counts['http429']=check['refusals'];counts['retried_tx']=sum(bool(v) for v in sleeps.values())
        first={h:rs[0][3] for h,rs in attempts.items() if len(rs)>1}
        return sleeps,first,counts



    @staticmethod
    def captured(m):
        label=Attempt284.LABELS[Attempt284.MODES.index(m)]
        x,orders=Attempt284.analyze('284','joint277/f',m,label,clock_source=Attempt284.real_timers)
        x.pop('woken');x.pop('refused_again_after_wake')
        row,cells=Attempt284.scan(m,label,x,tag='f')
        rows,_,bs,pr,heads,pieces,outputs,cmap,choice,c,fs,z=Attempt284.receipts(Attempt284.TRIAL,m)
        data=c['attempt283']
        attempts=Attempt284.group([a for a in data['attempts'] if a[1]=='begin'],lambda r:r[0])
        delays=Attempt284.group(data['waits'],lambda r:r['tx'])
        tx=z['tx'];u=c['tx']
        enter={k:v['begin'][0] for k,v in tx.items()}
        done={k:v['begin'][1] for k,v in tx.items()}
        pub={k:v['publish'][1] for k,v in tx.items()}
        sent={k:v['begin'][0] for k,v in u.items()}
        ticket={h:a[0]['start'] for h,a in delays.items()}
        rank={h:i for i,h in enumerate(sorted(tx,key=enter.get),1)}
        order={h:orders[j-1] for h,j in rank.items()}
        Attempt284.require(len(set(enter.values()))==len(set(sent.values()))==64,'ambiguous control order')
        attempts_out=[];inversions=[];releases=[];pieces_ns=Attempt284.Counter()
        logical={};source=Attempt284.group(rows,lambda r:key(r['session']));by_lane=Attempt284.group(tx,lambda h:tx[h]['lane'])
        origin=c['clock281']['origin']
        for lane,rs in source.items():
            seq=sorted(rs,key=lambda v:v['start_ms'])
            actions=[(i,r) for i,r in enumerate(seq) if r['op']=='commit']
            for version,((i,event),h) in enumerate(zip(actions,sorted(by_lane[lane],key=enter.get),strict=True),1):
                Attempt284.require(event['published_version']==version and event['input_tokens']==tx[h]['tokens'],'version or input drift')
                nxt=seq[i+1] if i+1<len(seq) else None
                if nxt:Attempt284.require(nxt['op']=='query' and nxt['start_ms']>=event['end_ms'],'broken session order')
                d=order[h];d.update(commit=Attempt284.ident(event),version=version,duration_ms=round(event['duration_ms'],6),
                        successor=int(nxt is not None),successor_due_stage=None,retried=False)
                if nxt:
                    deadline=origin+round((nxt['at_ms']+120)*Attempt284.M)
                    start=origin+round(event['start_ms']*Attempt284.M)
                    end=origin+round(event['end_ms']*Attempt284.M)
                    Attempt284.require(start<=sent[h]<=enter[h]<pub[h]<=end+1000,'client and worker clock mismatch')
                    stage=('before_commit' if deadline<start else 'before_begin' if deadline<sent[h] else
                           'waiting_begin' if deadline<enter[h] else 'held_or_publishing' if deadline<pub[h] else
                           'after_publish' if deadline<end else 'not_expired_at_commit_end')
                    d['successor_due_stage']=stage
                logical[h]=Attempt284.ident(event)
        Attempt284.require(len(set(logical.values()))==len(logical)==64,'commit join')
        for h,steps in attempts.items():
            reject=steps[:-1];timers=delays.get(h,[])
            v=order[h];v['retried']=bool(reject)
            parts=Attempt284.Counter(setup=steps[0][2]-sent[h],success_path=enter[h]-steps[-1][2])
            for j,(a,w) in enumerate(zip(reject,timers,strict=True),1):
                response=a[3];nxt=steps[j][2];l=w['start'];r=w['end']
                parts['rejected_http']+=response-a[2]
                parts['parse_and_schedule']+=l-response
                parts['sleep']+=r-l
                parts['resume_to_send']+=nxt-r
                attempts_out.append(dict(arm=label,commit=logical[h],attempt=j,reply_ms=round((response-a[2])/Attempt284.M,6),
                    reply_to_sleep_ms=round((l-response)/Attempt284.M,6),requested_ms=round((w['deadline']-l)/Attempt284.M,6),
                    actual_ms=round((r-l)/Attempt284.M,6),timer_error_ms=round((r-w['deadline'])/Attempt284.M,6),
                    resume_to_send_ms=round((nxt-r)/Attempt284.M,6),next_code=steps[j][-1],
                    publish_returns=sum(l<q<r for q in pub.values()),
                    peer_admits=sum(l<=enter[k] and done[k]<=r for k in tx if k!=h)))
            Attempt284.require(min(parts.values())>=0 and sum(parts.values())==enter[h]-sent[h],'begin clock did not close')
            Attempt284.require(abs(parts['sleep']/Attempt284.M-sum(v[k] for k in ('sleep_full_ms','sleep_below_ms','sleep_boundary_ms')))<.00001,'sleep partition')
            v.update({k+'_ms':round(parts[k]/Attempt284.M,6) for k in ('setup','rejected_http','parse_and_schedule','sleep','resume_to_send','success_path')})
            pieces_ns.update(parts)
            for p in tx:
                if not (sent[h]<sent[p] and done[p]<enter[h]):continue
                at=next((w for w in timers if w['start']<=enter[p] and done[p]<=w['end']),None)
                inversions.append(dict(arm=label,older=logical[h],later=logical[p],later_had_429=int(p in ticket),
                     older_had_429_before_later_call=int(h in ticket and ticket[h]<sent[p]),
                     both_known_before_later_success=int(h in ticket and p in ticket and max(ticket[h],ticket[p])<enter[p]),
                     later_begin_inside_sleep=int(at is not None),
                     wait_after_later_success_ms=round((enter[h]-done[p])/Attempt284.M,6)))
        Attempt284.require(len(inversions)==x['inversions'] and len(attempts_out)==x['http429'],'coverage drift')
        # A later first observed refusal that advances before an earlier first refusal.
        # The server has no such ticket queue in these runs; order is measured, not imposed.
        bypass=[(h,p) for h in ticket for p in ticket if ticket[h]<ticket[p] and done[p]<enter[h]]
        asleep=lambda h,a,b:any(w['start']<=a and b<=w['end'] for w in delays.get(h,()))
        for h,q in sorted(pub.items(),key=lambda kv:kv[1]):
            waiting=[p for p in ticket if ticket[p]<q<enter[p]]
            if not waiting:continue
            waiting.sort(key=ticket.get)
            first=waiting[0]
            win=min((p for p in tx if enter[p]>q),key=enter.get)
            stop=min([enter[win]]+[v['publish'][0] for v in tx.values() if v['publish'][0]>q])
            Attempt284.require(q<=stop<=enter[win],'release window reversal')
            shadows=sum(asleep(p,q,q) for p in waiting)
            releases.append(dict(arm=label,source=logical[h],n_waiting=len(waiting),n_asleep=shadows,
              all_asleep=int(shadows==len(waiting)),first_waiter_age_ms=round((q-ticket[first])/Attempt284.M,6),
              until_next_event_ms=round((stop-q)/Attempt284.M,6),next_event='begin' if stop==enter[win] else 'publish',
              next_success=logical[win],winner=('oldest' if win==first else 'other_waiter' if win in waiting else
                        'later_caller' if sent[win]>q else 'other_inflight'),
              oldest_sleep_through_success=int(asleep(first,q,done[win]))))
        x.update({k+'_ms':round(pieces_ns[k]/Attempt284.M,6) for k in ('setup','parse_and_schedule','resume_to_send','success_path')})
        x.update(ticket_inversions=len(bypass),ticket_sleep=sum(asleep(h,enter[p],done[p]) for h,p in bypass),
              known_at_publish=len(releases),all_asleep_at_publish=sum(r['all_asleep'] for r in releases),
              next_is_begin=sum(r['next_event']=='begin' for r in releases),
              first_waiter_next=sum(r['winner']=='oldest' and r['next_event']=='begin' for r in releases),
              someone_else_next=sum(r['winner']!='oldest' and r['next_event']=='begin' for r in releases),
              first_asleep_through_next=sum(r['oldest_sleep_through_success'] and r['next_event']=='begin' for r in releases),
              retried_again=sum(r['next_code']==429 for r in attempts_out),max_attempts_429=max(len(a)-1 for a in attempts.values()),
              delayed_over_1s=sum(r['begin_wait_ms']>1000 for r in orders),
              successor_already_late=sum(r['successor_due_stage']=='before_commit' for r in orders),
              successor_cross_begin=sum(r['successor_due_stage']=='waiting_begin' for r in orders),
              successor_cross_held=sum(r['successor_due_stage']=='held_or_publishing' for r in orders),
              successor_count=sum(r['successor'] for r in orders),
              successor_due_by_end=sum(r['successor'] and r['successor_due_stage']!='not_expired_at_commit_end' for r in orders))
        Attempt284.require(x['next_is_begin']==x['first_waiter_next']+x['someone_else_next'] and
                x['http429']==x['retried_again']+x['retried_tx'],'winner or retry sum')
        return x,dict(orders=orders,attempts=attempts_out,reversals=inversions,releases=releases,pressure=[row],activities=cells)



    @staticmethod
    def identity():
        m=Attempt284.rd(Attempt284.PATH/'manifest.json');base=Attempt284.FOLDER/'e'
        earlier=Attempt284.rd(base/'manifest.json')
        Attempt284.require(m['shards_size_mtime']==earlier['shards_size_mtime'] and m['model']==earlier['model'],'model metadata drift')
        a,b=[Attempt284.rd(p/'trial/config.json') for p in (base,Attempt284.PATH)]
        Attempt284.require({k for k in set(a)|set(b) if a.get(k)!=b.get(k)}=={'MEMT_STATE_DIRECTORY','MEMT_LAB_277'},'non-observer config drift')
        Attempt284.require(b['MEMT_LAB_277']==str(Attempt284.TRIAL) and b['MEMT_STATE_DIRECTORY']==str(Attempt284.TRIAL/'state') and
                tuple(b[x] for x in ('MEMT_RESIDENT_SLOTS','MEMT_CANDIDATE_SLOTS','MEMT_HOST_SLOTS',
                  'MEMT_MAX_INFLIGHT_COMMITS','CUDA_VISIBLE_DEVICES','TP_SIZE'))==('21','2','21','2','4','1'),'ownership, pool or cap')
        Attempt284.require(Attempt284.rd(Attempt284.PATH/'clock281.json')==Attempt284.rd(base/'clock281.json'),'different clock design')
        Attempt284.require(Attempt284.rd(Attempt284.PATH/'observe283.json')==dict(attempts='begin and publish',read_original_body=True,timer='original asyncio.sleep',
            admission_change=False,no_new_policy=True,aggregate_crosscheck=True),'not the approved neutral observer')
        change={Attempt284.Path(k).name for k in set(m['sources'])|set(earlier['sources']) if m['sources'].get(k)!=earlier['sources'].get(k)}
        Attempt284.require(change=={'controller277.py','client277.py','observe283.py'},'unreported runtime difference')
        Attempt284.require(Attempt284.rd(Attempt284.TRIAL/'loaded.json')['modules']==Attempt284.rd(base/'trial/loaded.json')['modules'],'different runtime import')
        q=Attempt284.records(Attempt284.PATH/'progress.jsonl')
        logs=[x for x in q if x['phase']=='begin_receipts']
        Attempt284.require([v['arm'] for v in logs]==list(Attempt284.MODES) and len(logs)==4,'missing arm')
        for m,v in zip(Attempt284.MODES,logs,strict=True):
            r=Attempt284.check_live(Attempt284.TRIAL,m)
            Attempt284.require(all(v[k]==a for k,a in r.items()),'client receipt changed')
        Attempt284.require(Attempt284.records(Attempt284.PATH/'progress.jsonl')[-1]['phase']=='finished','controller incomplete')
        return sorted(change)



    @staticmethod
    def pinned():
        files=Attempt284.rd(Attempt284.SPEC/'attempt_pins.json')
        Attempt284.require(set(files)=={'f'} and len(files['f'])==41,'f source count')
        for name,digest in files['f'].items():
            p=Attempt284.PATH/name
            Attempt284.require(p.resolve().is_relative_to(Attempt284.PATH.resolve()) and not p.is_symlink() and Attempt284.sha(p)==digest,'f receipt changed '+name)
        return files['f']



    @staticmethod
    def match(orders):
        panels={label:{x['commit']:x for x in orders if x['arm']==label} for label in Attempt284.LABELS}
        Attempt284.require(all(len(p)==64 and p.keys()==panels['A1'].keys() for p in panels.values()),'unmatched payload')
        out=[]
        for a,b in [('A1','B1'),('A2','B2')]:
            for h,x in panels[a].items():
                y=panels[b][h]
                Attempt284.require(all(x[k]==y[k] for k in ('input_tokens','version','successor')),'commit join failed')
                r=dict(pair=a+'-'+b,commit=h,input_tokens=x['input_tokens'],version=x['version'])
                for k in ('duration_ms','begin_wait_ms','full_ms','below_ms','sleep_ms','sleep_below_ms','rejected_http_ms',
                          'success_path_ms','attempts_429','later_accepted_first'):
                    r['a_'+k]=x[k];r['b_'+k]=y[k];r['delta_'+k]=round(y[k]-x[k],6)
                r['a_successor']=x['successor_due_stage'];r['b_successor']=y['successor_due_stage']
                out.append(r)
        return out



    @staticmethod
    def run(out=OUT,*,locked=True):
        if locked:known=Attempt284.pinned()
        runtime=Attempt284.identity()
        report,summary=Attempt284.clocks('f',out)
        files=dict(summary['sha256'])
        for name in ['settings.json','observe283.json']:files[name]=Attempt284.sha(Attempt284.PATH/name)
        Attempt284.require(len(files)==41 and (not locked or files==known),'raw file coverage')
        spans=Attempt284.commits('f',out)
        combined=Attempt284.defaultdict(list);arms=[]
        for m,stats,metrics in zip(Attempt284.MODES,spans['arms'],summary['arms'],strict=True):
            a,tables=Attempt284.captured(m)
            Attempt284.require(a['arm']==stats['arm']==metrics['arm'] and abs(a['wait_ms']-stats['begin_wait_total'])<.01 and
                   a['http429']==stats['transaction_capacity'] and a['successor_count']==24,'commit boundary drift')
            a.update(strict=metrics['passed'],goodput=metrics['goodput'],ttft_p99=metrics['ttft_p99'],
                     planned_p99=metrics['planned_p99'],maxgap_p99=metrics['maxgap_p99'],commit_p99=metrics['commit_p99'],
                     zero=metrics['zero'],macro=metrics['macro'],minimum=metrics['minimum'])
            arms.append(a)
            for name,table in tables.items():combined[name]+=table
        combined['commit_pairs']=Attempt284.match(combined['orders'])
        worst=[max((r for r in combined['commit_pairs'] if r['pair']==label),key=lambda v:v['delta_duration_ms'])
               for label in ('A1-B1','A2-B2')]
        Attempt284.require(len(combined['attempts'])==sum(v['http429'] for v in arms) and len(combined['orders'])==256 and
                len(combined['commit_pairs'])==128 and report['queries']==656,'missing attempt measurements')
        result=dict(arm_stats=arms,observer_only_sources=runtime,raw_files=files,clock_changes=report['changes'],
               total_queries=report['queries'],commits=len(combined['orders']),http429=len(combined['attempts']),
               inversion_pairs=len(combined['reversals']),first_refusal_order_pairs=sum(x['ticket_inversions'] for x in arms),
               releases_with_confirmed_waiter=len(combined['releases']),worst_increase=worst,
               original_loop=True,actual_completion=True,one_hour_compressed=True,full_day=False,policy_changed=False,
               admission_intervention=False,causal_gain=False,release_ready=False)
        if out is not None:
            for name,table in combined.items():
                if table:Attempt284.save(out/(name+'.csv'),table)
            Attempt284.save(out/'admission.csv',arms)
            Attempt284.save(out/'attempt_summary.json',result)
        return result



if __name__=='__main__':
    r=Attempt284.run()
    print({k:r[k] for k in ('total_queries','commits','http429','inversion_pairs','first_refusal_order_pairs')})
