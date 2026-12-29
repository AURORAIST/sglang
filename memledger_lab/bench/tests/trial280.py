"""TP1 G2 single-variable terminal handoff validation. No service mutation."""
import argparse,json,re,hashlib,gzip
from collections import Counter,defaultdict
from statistics import mean
from pathlib import Path
from real273 import Real273
LAB = Real273.LAB
ROOT = Real273.ROOT
rd = Real273.rd
save = Real273.save
records = Real273.records
require = Real273.require
sha = Real273.sha
quant = Real273.quant
halves = Real273.halves
lag_ledger = Real273.lag_ledger
ttft = Real273.ttft
check_contract = Real273.check_contract
from evidence277 import Evidence277
FOLDER = Evidence277.FOLDER
MODES = Evidence277.MODES
PLAN = Evidence277.PLAN
CORPUS = Evidence277.CORPUS
PIN = Evidence277.PIN
analyze = Evidence277.analyze
receipts = Evidence277.receipts
compare = Evidence277.compare
M = Evidence277.M
from window278 import Window278
enumerate_options = Window278.enumerate_options
link = Window278.link
CACHE = Window278.CACHE
from boundary279 import Boundary279
audit_one = Boundary279.audit_one
from terminal280 import Terminal280
calibration = Terminal280.calibration
from ledger265 import Ledger265
group = Ledger265.group
ident = Ledger265.ident
key = Ledger265.key
OUT=ROOT/'docs/research/280-terminal-window'
LABELS=('A1','B1','B2','A2')


class Trial280:
    Boundary279 = Boundary279
    Evidence277 = Evidence277
    Ledger265 = Ledger265
    Real273 = Real273
    Terminal280 = Terminal280
    Window278 = Window278
    CACHE = CACHE
    CORPUS = CORPUS
    Counter = Counter
    FOLDER = FOLDER
    LAB = LAB
    LABELS = LABELS
    M = M
    MODES = MODES
    OUT = OUT
    PIN = PIN
    PLAN = PLAN
    Path = Path
    ROOT = ROOT
    analyze = analyze
    argparse = argparse
    audit_one = audit_one
    calibration = calibration
    check_contract = check_contract
    compare = compare
    defaultdict = defaultdict
    enumerate_options = enumerate_options
    group = group
    gzip = gzip
    halves = halves
    hashlib = hashlib
    ident = ident
    json = json
    key = key
    lag_ledger = lag_ledger
    link = link
    mean = mean
    quant = quant
    rd = rd
    re = re
    receipts = receipts
    records = records
    require = require
    save = save
    sha = sha
    ttft = ttft

    @staticmethod
    def arm(t,idx,*,all_terminal=False):
        m=Trial280.MODES[idx];name=Trial280.LABELS[idx]
        ev=Trial280.analyze(t,m);met=ev['metrics']
        rows,met0,bs,pr,heads,pieces,outputs,cmap,exec_choice,c,fs,z=Trial280.receipts(t,m)
        joined=Trial280.link(rows,c,fs)
        ctrl=z['handoff280'];items=ctrl['terminal']
        Trial280.require(ctrl['treatment']==(all_terminal or idx in (1,2)) and ctrl['cap_ms']==4,'arm identity')
        seen={x['uid']:x for x in items}
        Trial280.require(len(items)==len(seen) and set(seen)=={h for h,v in outputs.items() if len(v)>1},'missing terminal observations')
        occ=Trial280.Counter();wait=[];overrun=[];samples=[];confirm=[];lease=[];query=[];lasts=[];all_q=[]
        for uid,(r,ts,f) in joined.items():
            a=seen.get(uid)
            first,gap=Trial280.halves(r)
            gs=r['gaps_ms']
            early=max(gs[:-1],default=0)<=55
            late=bool(gs and gs[-1]>55)
            occ['early_late']+=not early;occ['only_last']+=int(first and early and late)
            occ['last_late']+=int(late);occ['last_first_breach']+=int(late and early)
            occ['first_late']+=int(not first)
            if gs:lasts.append(gs[-1])
            confirm.append((f['end']-f['start'])/Trial280.M)
            lease.append((c['release'][f['public']][2]-c['release'][f['public']][1])/Trial280.M)
            query.append(r['duration_ms'])
            if a is not None:
                i=outputs[uid][-1];prev=outputs[uid][-2]
                Trial280.require(a['terminal']==bs[i][5] and a['entry']==bs[i][4] and a['last']==bs[prev][4] and
                        a['expires']==min(bs[i][5]+4*Trial280.M,bs[prev][4]+55*Trial280.M),'invalid handoff clock')
                Trial280.require([x[0] for x in f['controls']]==['fence','status'] and not f['controls'][-1][4],'retirement path')
                for k,lo,hi,ok,inflight,sid in f['controls']:
                    Trial280.require(sid==f['lane'] and ok and lo<=a[k]<=hi,'unmatched worker response')
                Trial280.require(a['terminal']<=a['fence']<=a['status']<=f['end']<=ts[-1],'terminal ordering')
                scheduled=a['opportunity'] is not None
                protected=bool(a['yields'])
                Trial280.require(protected==(scheduled and ctrl['treatment']),'treatment leakage')
                if scheduled:
                    Trial280.require(a['terminal']<=a['opportunity']<a['expires'] and a['opportunity']<=a['status'],'invalid opportunity')
                    occ['opportunities']+=1
                if protected:
                    Trial280.require(a['opportunity']==a['first_yield']<=a['last_yield']<min(a['expires'],a['status']),'unbounded wait')
                    occ['protected']+=1
                    occ['status_within_cap']+=a['status']<=a['expires']
                    occ['protected_last_late']+=late
                    wait.append((a['last_yield']-a['first_yield'])/Trial280.M)
                    overrun.append(max(0,a['status']-a['expires'])/Trial280.M)
            q=dict(tenant=Trial280.key(str(r['tenant']))[:12],ok=first and gap,early_miss=not early,terminal_miss=late,first_miss=not first,
                   service=Trial280.ttft(r),planned=r['planned_ttft_ms'],maxgap=max(gs,default=0),id=Trial280.ident(r))
            all_q.append(q)
        rates=[]
        for tenant,qs in Trial280.group(all_q,lambda x:x['tenant']).items():
            rates.append(dict(arm=name,tenant=tenant,n=len(qs),passed=sum(x['ok'] for x in qs),rate=round(Trial280.mean(x['ok'] for x in qs),6),
                  first_miss=sum(x['first_miss'] for x in qs),early_miss=sum(x['early_miss'] for x in qs),
                  terminal_miss=sum(x['terminal_miss'] for x in qs),ttft_p99=Trial280.quant(x['service'] for x in qs),
                  planned_p99=Trial280.quant(x['planned'] for x in qs),maxgap_p99=Trial280.quant(x['maxgap'] for x in qs)))
        Trial280.require(len(rates)==40 and sum(x['n'] for x in rates)==164,'tenant accounting')
        commit=[r for r in rows if r['op']!='query']
        Trial280.require(len(commit)==64 and len(z['retired278'])==228 and {x[0] for x in z['retired278'] if x[3]}==set(pieces),'retire coverage')
        Trial280.require({x[0] for x in z['internal278'] if x[2]}==set(cmap),'commit routing')
        Trial280.require(len(z['decisions278'])==met['planner_searches'],'decision loss')
        met.update(arm=name,opportunities=occ['opportunities'],protected=occ['protected'],within_cap=occ['status_within_cap'],
                   protected_late=occ['protected_last_late'],last_late=occ['last_late'],only_final=occ['only_last'],
                   early_gap_missed=occ['early_late'],missed_first=occ['first_late'],query_p99=Trial280.quant(query),
                   commit_p99=Trial280.quant(x['duration_ms'] for x in commit),retire_p99=Trial280.quant(confirm),
                   lease_return_p99=Trial280.quant(lease),terminal_gap_p99=Trial280.quant(lasts),yield_span_p99=Trial280.quant(wait),
                   waiting_past_cap_p99=Trial280.quant(overrun),no_synthetic_credit=True)
        return ev,rates,{x['id']:x for x in all_q}


    @staticmethod
    def check(tag='c',out=OUT,*,all_terminal=False):
        h=Trial280.FOLDER/tag;t=h/'trial'
        phases=Trial280.records(h/'progress.jsonl')
        Trial280.require([x['phase'] for x in phases[-2:]]==['restored','finished'] and phases[-2]['config_sha256']==Trial280.PIN and
            not any(x['phase']=='failure' for x in phases),'unfinished or failed trial')
        Trial280.require([x['mode'] for x in phases if x['phase']=='recorded']==list(Trial280.MODES),'incomplete ABBA')
        config=Trial280.rd(t/'config.json')
        Trial280.require(config==dict(Trial280.rd(h/'settings.json'),MEMT_STATE_DIRECTORY=str(t/'state')) and config['MEMT_LAB_280']=='terminal'
            and config['MEMT_LAB_278']=='receipt' and 'MEMT_TENANT_WEIGHTS' not in config,'configuration changed')
        Trial280.require((config.get('MEMT_LAB_281')=='arrival')==all_terminal and (not all_terminal or
                 (out!=Trial280.OUT and (h/'clock281.json').is_file())),'clock experiment requires separate evidence directory')
        Trial280.require(Trial280.rd(h/'g2_design.json')==Trial280.calibration(),'design drift')
        loaded=Trial280.rd(t/'loaded.json');manifest=Trial280.rd(h/'manifest.json')
        Trial280.require(len(loaded['modules'])==15 and loaded['tp']==1 and not loaded['weighted'] and loaded['chunk'] in (-1,None) and
                len(manifest['shards_size_mtime'])==27 and len(manifest['sources'])>=13,'run provenance')
        Trial280.require(loaded['modules']==Trial280.rd(Trial280.FOLDER/'b/trial/loaded.json')['modules'],'runtime hash drift')
        warns=Trial280.re.findall("rid='([^']+)' but the state was deleted",(t/'server.log').read_text(errors='replace'))
        Trial280.require(not [r for r in warns if not r.startswith('memt|warmup-')],'business routing alert')
        evs=[];rates=[];queries=[];table=[];options=[];files=[h/'progress.jsonl',h/'manifest.json',h/'g2_design.json',
            t/'config.json',t/'loaded.json',t/'server.log']
        folder=Trial280.CACHE/tag;folder.mkdir(exist_ok=True,parents=True)
        for i,m in enumerate(Trial280.MODES):
            ev,tenants,q=Trial280.arm(t,i,all_terminal=all_terminal)
            evs.append(ev);rates+=tenants;queries.append(q)
            dst=folder/(m+'.jsonl.gz')
            temp=dst.with_suffix('.new')
            try:
                ca,stages=Trial280.enumerate_options(t,m,tag,temp)
                with Trial280.gzip.open(temp,'rb') as f:ca['rows_sha256']=Trial280.hashlib.file_digest(f,'sha256').hexdigest()
                temp.replace(dst)
            finally:
                if temp.is_file():temp.unlink()
            ca['boundary']=Trial280.audit_one(tag,m)[0]
            table+=stages;options.append(ca)
            files+=[t/m/(f+'.json') for f in ('run','before','after')]+[t/m/'events.jsonl',t/m/'plan.jsonl']
            files+=[t/(m+'.'+f) for f in ('batch.json','client.json','finish.jsonl')]
        pairs=[];changes=[];diff=[]
        rates_by={(r['arm'],r['tenant']):r for r in rates}
        for i,j in ((0,3),(1,2),(0,1),(3,2)):
            a,b=Trial280.LABELS[i],Trial280.LABELS[j];name=a+'-'+b
            pair,div=Trial280.compare(evs[i],evs[j],name)
            stats=Trial280.Counter()
            for k,x in queries[i].items():
                y=queries[j][k]
                Trial280.require(x['tenant']==y['tenant'],'tenant changed')
                if x['ok']==y['ok']:continue
                direction='lost' if x['ok'] else 'recovered'
                miss=x if y['ok'] else y
                why=('+'.join(l for l,v in [('first',miss['first_miss']),('stream',miss['early_miss']),('terminal',miss['terminal_miss'])] if v))
                stats[direction+'_'+why]+=1
                changes.append(dict(pair=name,tenant=x['tenant'],change=direction,failure=why,
                    first_A_ms=round(x['service'],4),first_B_ms=round(y['service'],4),
                    maxgap_A_ms=round(x['maxgap'],4),maxgap_B_ms=round(y['maxgap'],4),
                    same_prompt=evs[i]['info'][k]['prompt']==evs[j]['info'][k]['prompt'],
                    same_output=evs[i]['info'][k]['output']==evs[j]['info'][k]['output']))
            rr=[(r,rates_by[b,r['tenant']]) for r in rates if r['arm']==a]
            pair.update(tenants_better=sum(y['rate']>x['rate'] for x,y in rr),tenants_worse=sum(y['rate']<x['rate'] for x,y in rr),
                        tenants_lost_all=sum(y['rate']==0 and x['rate']>0 for x,y in rr),gained_only_final=stats['recovered_terminal'],
                        lost_only_final=stats['lost_terminal'],lost_early_or_first=pair['new_miss']-stats['lost_terminal'])
            pairs.append(pair);diff+=div
        metrics=[ev['metrics'] for ev in evs]
        compare_keys=['passed','goodput','ttft_p99','planned_p99','maxgap_p99','zero','macro','lease_return_p99',
                      'commit_p99','publish_p99','query_p99','only_final','early_gap_missed','missed_first','last_late']
        delta=[dict(pair=Trial280.LABELS[i]+'-'+Trial280.LABELS[j],**{k:round(metrics[j][k]-metrics[i][k],6) for k in compare_keys})
               for i,j in ((0,1),(3,2))]
        summary=dict(run=tag,plan=Trial280.PLAN,corpus=Trial280.CORPUS,arms=metrics,pairs=pairs,ordered_deltas=delta,observations=options,
                calibration=Trial280.calibration(),route='slack_fit',query_chunked=False,warnings_business=0,
                same_loaded_modules=True,live_config_restored=Trial280.PIN,experimental_only=True,
                authorized_for_promotion=False,full_day=False,paper_ready=False,open_source_ready=False,
                sha256={str(p.relative_to(h)):Trial280.sha(p) for p in files})
        if all_terminal:
            summary['experiment']='trusted_service_arrival'
            summary['sha256']['clock281.json']=Trial280.sha(h/'clock281.json')
            summary['terminal_in_all_arms']=True
        if out:
            Trial280.save(out/'metrics.csv',metrics);Trial280.save(out/'tenants.csv',rates);Trial280.save(out/'pairs.csv',pairs)
            Trial280.save(out/'changes.csv',changes);Trial280.save(out/'differences.csv',diff);Trial280.save(out/'delta.csv',delta)
            Trial280.save(out/'paths.csv',table);Trial280.save(out/'summary.json',summary)
        return summary



if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--run',choices=['c','d','e'],default='c')
    args=a.parse_args()
    result=Trial280.check(args.run)
    print(json.dumps(result['ordered_deltas']))
    print(json.dumps(result['pairs'][2:]))
