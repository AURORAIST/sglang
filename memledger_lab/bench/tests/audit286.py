"""Check the real candidate preview before and after native admission. No new scheduling decisions."""
from collections import Counter,defaultdict
from statistics import median,mean
from pathlib import Path
from real273 import Real273
ROOT = Real273.ROOT
require = Real273.require
rd = Real273.rd
records = Real273.records
sha = Real273.sha
save = Real273.save
quant = Real273.quant
from evidence277 import Evidence277
FOLDER = Evidence277.FOLDER
MODES = Evidence277.MODES
receipts = Evidence277.receipts
M = Evidence277.M
PIN = Evidence277.PIN
from trial280 import Trial280
LABELS = Trial280.LABELS
from observe283 import Observe283
check_live = Observe283.check_live
from verify281 import Verify281
observe = Verify281.observe
from window278 import Window278
link = Window278.link
from ledger265 import Ledger265
ident = Ledger265.ident
group = Ledger265.group
from pricing285 import Pricing285
native = Pricing285.native
raw = Pricing285.raw
from shape266 import Shape266
allowed = Shape266.allowed

OUT=ROOT/'docs/research/286-native-preview'
BASE=FOLDER/'g'
T=BASE/'trial'
SPEC=ROOT/'docs/research/272-spec-goals'
LABEL=MODES[:2]


class Audit286:
    Evidence277 = Evidence277
    Ledger265 = Ledger265
    Observe283 = Observe283
    Pricing285 = Pricing285
    Real273 = Real273
    Shape266 = Shape266
    Trial280 = Trial280
    Verify281 = Verify281
    Window278 = Window278
    BASE = BASE
    Counter = Counter
    FOLDER = FOLDER
    LABEL = LABEL
    LABELS = LABELS
    M = M
    MODES = MODES
    OUT = OUT
    PIN = PIN
    Path = Path
    ROOT = ROOT
    SPEC = SPEC
    T = T
    allowed = allowed
    check_live = check_live
    defaultdict = defaultdict
    group = group
    ident = ident
    link = link
    mean = mean
    median = median
    native = native
    observe = observe
    quant = quant
    raw = raw
    rd = rd
    receipts = receipts
    records = records
    require = require
    save = save
    sha = sha

    @staticmethod
    def table285():
        # Calibration set e only, without using any g positions or future g observations.
        Planner,_=Audit286.native()
        index=Audit286.defaultdict(list)
        for m in Audit286.MODES:
            rows,_=Audit286.raw('e',m,Planner)
            for r in rows:
                index[r['role'],r['tokens'].bit_length(),r['eligible'],r['first']].append(r['duration_ms'])
        return {k:(len(v),Audit286.median(v),Audit286.quant(v,.95)) for k,v in index.items() if len(v)>=3}



    @staticmethod
    def scan(m,calibration=None):
        label=Audit286.LABELS[Audit286.MODES.index(m)]
        if calibration is None:calibration=Audit286.table285()
        rows,_,bs,pr,heads,pieces,outputs,cmap,choice,c,fs,z=Audit286.receipts(Audit286.T,m)
        Audit286.check_live(Audit286.T,m)
        q=Audit286.link(rows,c,fs)
        a=z['preview_info286'];w=z['window274']
        Audit286.require(a['radix_off'] and a['supported'] and a['session']=='StreamingSession'
            and a['page_size']==1 and not a['forced_miss'] and len(a['hashes'])==6,'unsupported runtime')
        for k,dig in a['hashes'].items():
            path=Audit286.ROOT.parent/'sglang-0.5.16/python'/Audit286.Path(*k.split('.')).with_suffix('.py')
            Audit286.require(Audit286.sha(path)==dig,'runtime drift '+k)
        ad={x[0]:x for x in z['adder278']}
        decisions={x[0]:x for x in z['decisions278']}
        preview=z['preview286']
        outcome={};detail=[];counts=Audit286.Counter();overhead=[];errors=[];earlier=Audit286.defaultdict(list)
        for h,seq in choice.items():
            k,pos,n=pieces[h][0]
            a0=ad[seq]
            Audit286.require(a0[9] and a0[1]==h and a0[6]==n,'native admission identity')
            outcome[h]=(seq,k,pos,a0)
        final={h:stop for i,start,stop,seq,slot,rs in w['batch'] for h,k,_,_,_,_,_,_,_,done in rs if k!='C' and done}
        gears=set(map(int,Audit286.rd(Audit286.T/'config.json')['MEMT_PREFILL_GRAPH_BS'].split()))
        Audit286.require(gears==set(range(8,129)) and len(preview)==len(w['search']),'clock scope')
        for p,s in zip(preview,w['search'],strict=True):
            seq,start,end,slot,options=p
            n,stamp,decode,live,prefix,candidates,winner=s
            Audit286.require(n==seq and stamp<=start<=end and [r[0] for r in options]==[r[0] for r in candidates],
                    'unsynchronized candidate snapshot')
            overhead.append((end-start)/1000)
            dec=decisions[n]
            fresh=[last+55*Audit286.M-stamp for uid,last,arr,failed in dec[2] if not failed and last is not None
                   and stamp<last+55*Audit286.M and final[uid]>stamp]
            for item,head in zip(options,candidates,strict=True):
                h,lane,full,limit,kind,matched,step,version,held,count,cost,nstep,step_price,inst=item
                role='C' if head[1] else 'Q'
                seq1,idx,tokens,verified=outcome[h]
                Audit286.require((h in cmap)==bool(head[1]) and h==head[0] and inst and lane,'alias or missing instance')
                if role=='Q':
                    r=z['arrival281']['receipts'][h]
                    Audit286.require((r['lane'],r['instance'],r['version'])==(lane,inst,version),'stale query identity')
                else:Audit286.require(lane==z['tx'][cmap[h]]['lane'],'commit lane')
                counts['candidate_members']+=1;counts[kind]+=1
                known=step is not None
                if known:
                    Audit286.require(0<=matched<full and 0<step<=full-matched and (role=='Q' or step<=128),'invalid step')
                    if kind=='resident_prefix':Audit286.require(held==version,'stale memory')
                    counts['known']+=1
                    if full.bit_length()!=step.bit_length():counts['different_key']+=1
                    if count<3<=nstep:counts['newly_supported']+=1
                    if count>=3>nstep:counts['lost_support']+=1
                else:counts['unknown']+=1
                if n<seq1:
                    counts['prior_options']+=1
                    if known:
                        counts['prior_known']+=1
                        if matched!=verified[4] or step!=tokens:counts['prior_changed_by_admission']+=1
                    earlier[h].append((n,stamp,head[3],matched,step,not prefix and slot is None and bool(fresh)
                                         and decode,winner,dec[4]))
                if n!=seq1:continue
                # Only the last actual choice can be checked against this native admission.
                exact=known and (full,limit,matched,step)==(verified[5],verified[6],verified[4],tokens)
                counts['selected']+=1;counts['confirmed']+=int(exact)
                counts['contradiction']+=int(known and not exact)
                counts['selected_unknown']+=int(not known)
                single=len(bs[idx][8])==1
                measured=(bs[idx][4]-bs[idx][2])/Audit286.M
                pred=None;gear=None
                if known and single:
                    gear=Audit286.allowed(role,step,step,gears,True,True)
                    pred=calibration.get((role,step.bit_length(),gear,True))
                    if pred and exact:errors.append(abs(measured-pred[1]))
                before=earlier[h]
                candidates0=[u for u in before if role=='Q' and u[5] and u[4] is not None and u[4]>128]
                first0=candidates0[0] if candidates0 else None
                if first0:
                    counts['early_known_long_live']+=1
                    counts['early_query_still_on_time']+=int(first0[1]<first0[2])
                    counts['early_still_on_time_then_late']+=int(first0[1]<first0[2] and stamp>head[3])
                detail.append(dict(arm=label,role=role,choice=n,source=kind,full=full,limit=limit,
                     preview_prefix=matched,native_prefix=verified[4],preview_step=step,native_step=tokens,
                     checked=exact,version=version,prior_appearances=len(before),prior_viable_long=len(candidates0),
                     earliest_healthy_headroom_ms=round((first0[2]-first0[1])/Audit286.M,6) if first0 else None,
                     choice_headroom_ms=round((head[3]-stamp)/Audit286.M,6) if head[3] is not None else None,
                     effective_key_changed=full.bit_length()!=step.bit_length() if known else None,
                     historical_full_n=count,historical_step_n=nstep,
                     full_lookup_ms=round(cost*1000,6) if count>=3 else None,
                     step_lookup_ms=round(step_price*1000,6) if nstep is not None and nstep>=3 else None,
                     singleton=single,graph_possible=gear,actual_graph=bool(pr[idx]['gear']),
                     calibrated_median=round(pred[1],6) if pred else None,observed_ms=round(measured,6) if single else None))
        Audit286.require(counts['selected']==len(detail)==len(outcome)==228 and counts['known']+counts['unknown']==counts['candidate_members'],
                'preview accounting')
        Audit286.require(all(x['prior_appearances']>=0 for x in detail),'invalid chronology')
        met,official=Audit286.observe(Audit286.T,m,early=m==Audit286.MODES[1])
        fields=('candidate_members','known','unknown','different_key','newly_supported','lost_support','prior_options',
                'prior_known','prior_changed_by_admission','selected','confirmed','contradiction','selected_unknown',
                'early_known_long_live','early_query_still_on_time','early_still_on_time_then_late')
        row=dict(arm=label,decisions=len(preview),**{k:counts[k] for k in fields},strict=met['strict'],
                 selected_resident=sum(r['source']=='resident_prefix' for r in detail),
                 overhead_us_p50=Audit286.quant(overhead,.5),overhead_us_p99=Audit286.quant(overhead),
                 observed_preview_cpu_wall_ms=round(sum(overhead)/1000,6),singletons=sum(r['singleton'] for r in detail),
                 supported_singletons=len(errors),mae_ms=round(Audit286.mean(errors),6) if errors else None,
                 absolute_p95_ms=Audit286.quant(errors,.95))
        return row,detail,dict(counts),a



    @staticmethod
    def files():
        raw=[Audit286.BASE/n for n in ('progress.jsonl','manifest.json','g2_design.json','clock281.json','settings.json','observe283.json',
                              'preview286.json','trial/config.json','trial/loaded.json','trial/server.log')]
        for m in Audit286.LABEL:
            raw.extend(Audit286.T/m/k for k in ('run.json','events.jsonl','before.json','after.json','plan.jsonl'))
            raw.extend(Audit286.T/(m+'.'+k) for k in ('batch.json','client.json','finish.jsonl'))
        Audit286.require(len(raw)==26 and all(p.resolve().is_relative_to(Audit286.BASE.resolve()) and not p.is_symlink() for p in raw),
                'preview input set')
        return {str(p.relative_to(Audit286.BASE)):Audit286.sha(p) for p in raw}



    @staticmethod
    def verify():
        from attempt284 import Attempt284
        pinned = Attempt284.pinned
        from gate282 import Gate282
        verify_previous = Gate282.verify
        pinned();verify_previous(Audit286.rd(Audit286.SPEC/'arrival_pins.json'))
        stamp=Audit286.rd(Audit286.BASE/'preview286.json')
        Audit286.require(stamp['order']==list(Audit286.LABEL) and stamp['instrument_only'] and stamp['query_cap'] is None and
                stamp['no_reservation'] and not stamp['claim'],'preview plan')
        phases=Audit286.records(Audit286.BASE/'progress.jsonl')
        Audit286.require([x['phase'] for x in phases[-2:]]==['restored','finished'] and phases[-2]['config_sha256']==Audit286.PIN and
            not any(x['phase']=='failure' for x in phases),'experimental controller did not restore')
        Audit286.require([x['mode'] for x in phases if x['phase']=='recorded']==list(Audit286.LABEL) and
                [x['arm'] for x in phases if x['phase']=='preview']==list(Audit286.LABEL),'preview completion')
        origin=Audit286.FOLDER/'f'
        a,b=[Audit286.rd(x/'trial/config.json') for x in (origin,Audit286.BASE)]
        Audit286.require({k for k in set(a)|set(b) if a.get(k)!=b.get(k)}=={'MEMT_STATE_DIRECTORY','MEMT_LAB_277'} and
                b['MEMT_LAB_277']==str(Audit286.T) and b['MEMT_STATE_DIRECTORY']==str(Audit286.T/'state'),'preview runtime drift')
        for name in ('clock281.json','observe283.json','g2_design.json'):
            Audit286.require(Audit286.rd(Audit286.BASE/name)==Audit286.rd(origin/name),'treatment changed')
        m,n=[Audit286.rd(x/'manifest.json') for x in (origin,Audit286.BASE)]
        changed={Audit286.Path(k).name for k in set(m['sources'])|set(n['sources']) if m['sources'].get(k)!=n['sources'].get(k)}
        Audit286.require(changed=={'preview286.py','controller277.py','wire277.py'} and m['model']==n['model'] and
                m['shards_size_mtime']==n['shards_size_mtime'] and Audit286.rd(Audit286.T/'loaded.json')['modules']==Audit286.rd(origin/'trial/loaded.json')['modules'],
                'preview runtime or source change')



    @staticmethod
    def run(out=OUT,*,locked=True):
        hashes=Audit286.files()
        if locked:Audit286.require(Audit286.rd(Audit286.SPEC/'preview_pins.json')=={'g':hashes},'preview receipt changed')
        Audit286.verify()
        data=[];summary=[];reasons=[];calibration=Audit286.table285()
        runtime=None
        for m in Audit286.LABEL:
            a,d,why,meta=Audit286.scan(m,calibration)
            Audit286.require(runtime is None or runtime==meta,'mixed preview path')
            runtime=meta
            data+=d;summary.append(a);reasons.append(why)
        groups=[]
        for role in ('Q','C'):
            options=[r for r in data if r['role']==role]
            for label,sel in [('all',options),('solo',[r for r in options if r['singleton']]),
                        ('multi',[r for r in options if not r['singleton']]),
                        ('changed_solo',[r for r in options if r['singleton'] and r['effective_key_changed']]),
                        ('common_solo',[r for r in options if r['singleton'] and r['checked'] and
                         all(r[k] is not None for k in ('full_lookup_ms','step_lookup_ms','calibrated_median'))]),
                        ('step_common',[r for r in options if r['singleton'] and r['checked'] and
                         all(r[k] is not None for k in ('step_lookup_ms','calibrated_median'))])]:
                known=[r for r in sel if r['checked']]
                charts=[]
                for k in ('full_lookup_ms','step_lookup_ms','calibrated_median'):
                    v=[abs(r[k]-r['observed_ms']) for r in known if r['singleton'] and r[k] is not None]
                    charts.append(dict(role=role,scope=label,estimate=k,total=len(sel),preview_confirmed=len(known),
                        changed=sum(r['effective_key_changed'] for r in known),
                        n=len(v),missing=len(sel)-len(v),mae_ms=round(Audit286.mean(v),6) if v else None,p95_abs_ms=Audit286.quant(v,.95)))
                groups+=charts
        result=dict(raw_files=hashes,observations=summary,counts=reasons,runtime=runtime,calibration_from='e',
                lookup_evidence=groups,global_query_chunk=False,no_early_match=True,performance_comparison=False,
                hard_guarantee=False,online_enabled=False,preview_confirmed=all(x['confirmed']==228 for x in summary))
        if out:
            Audit286.save(out/'summary.json',result);Audit286.save(out/'coverage.csv',summary);Audit286.save(out/'selected.csv',data);Audit286.save(out/'lookup.csv',groups)
        return result



if __name__=='__main__':
    result=Audit286.run()
    print(result['observations'])
