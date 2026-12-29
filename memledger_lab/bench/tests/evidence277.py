"""Read actual native observations. Never starts a server or fabricates a missed receipt."""
import argparse,json,re
from collections import Counter,defaultdict
from statistics import median
from real273 import Real273
LAB = Real273.LAB
ROOT = Real273.ROOT
rd = Real273.rd
records = Real273.records
save = Real273.save
sha = Real273.sha
require = Real273.require
index = Real273.index
checked_events = Real273.checked_events
check_contract = Real273.check_contract
lag_ledger = Real273.lag_ledger
describe = Real273.describe
halves = Real273.halves
ttft = Real273.ttft
quant = Real273.quant
from windows273 import Windows273
PLAN = Windows273.PLAN
CORPUS = Windows273.CORPUS
from report import PlannerGate
participation = PlannerGate.participation
from ledger265 import Ledger265
ident = Ledger265.ident
group = Ledger265.group
key = Ledger265.key
MODES = Ledger265.MODES
from preflight276 import Preflight276
protocol = Preflight276.protocol
from native274 import Native274
verify_native = Native274.verify_native
OUT=ROOT/'docs/research/277-joint-native'
FOLDER=LAB/'results/joint277'
PIN='40f7b73c692288e109a7e55387ca97c8ab56399886eaae068ffd4e90b0ed1633'
M=1_000_000


DAY_PLAN='256047168b357434f9afea5ea853b59206d1642db4f4327ac84fe8a06f7b5221'
DAY_METADATA='f387bb60fffcd9909ad4cffdd4c3e6221c94625e016e46f44bb7563d1f69470e'
DAY_ROOT=LAB/'results/real251/keep251/day'


class Evidence277:
    Ledger265 = Ledger265
    Native274 = Native274
    Preflight276 = Preflight276
    Real273 = Real273
    Windows273 = Windows273
    CORPUS = CORPUS
    Counter = Counter
    DAY_METADATA = DAY_METADATA
    DAY_PLAN = DAY_PLAN
    DAY_ROOT = DAY_ROOT
    FOLDER = FOLDER
    LAB = LAB
    M = M
    MODES = MODES
    OUT = OUT
    PIN = PIN
    PLAN = PLAN
    PlannerGate = PlannerGate
    ROOT = ROOT
    argparse = argparse
    check_contract = check_contract
    checked_events = checked_events
    defaultdict = defaultdict
    describe = describe
    group = group
    halves = halves
    ident = ident
    index = index
    json = json
    key = key
    lag_ledger = lag_ledger
    median = median
    participation = participation
    protocol = protocol
    quant = quant
    rd = rd
    re = re
    records = records
    require = require
    save = save
    sha = sha
    ttft = ttft
    verify_native = verify_native

    @staticmethod
    def workload(day=False, trial=None):
        # A pressure arm derives exclusively from the pinned full day.
        if trial is not None:
            from pressure_slice import PressureSlice
            is_pressure = PressureSlice.is_pressure
            description = PressureSlice.description
            if is_pressure(trial):
                Evidence277.require(not day, 'pressure slice is not a day')
                s = description()
                return s['plan'], s['counts']['query'], s['counts']['commit']
        return (Evidence277.DAY_PLAN,3584,1416) if day else (Evidence277.PLAN,164,64)



    @staticmethod
    def validate_day(path):
        from workload import Workload
        load_plan = Workload.load_plan
        Evidence277.require(Evidence277.sha(path/'plan.jsonl')==Evidence277.DAY_PLAN and Evidence277.sha(path/'plan.json')==Evidence277.DAY_METADATA,'full-day plan identity')
        metadata,sessions=load_plan(path,{'hashes':{'corpus.jsonl':Evidence277.CORPUS}})
        params=metadata['parameters']
        Evidence277.require((params['window_hours'],params['speedup'],params['output_tokens'],params['max_lanes'])==(24,50,64,0)
                and len(sessions)==len({u['source'] for u in sessions})==896 and
                len({u['tenant'] for u in sessions})==40 and len(Evidence277.index(sessions))==5000 and
                (metadata['counts']['query'],metadata['counts']['commit'])==Evidence277.workload(True)[1:],'full-day census')
        return metadata['counts']



    @staticmethod
    def valid_controls(row, inline=False):
        calls=row['controls']
        if not calls or any(not v[3] or v[5]!=row['lane'] for v in calls):return False
        if len(calls)==1:
            return inline and calls[0][0]=='fence' and calls[0][4] is False
        return (calls[0][0]=='fence' and calls[0][4] is None
                and all(c[0]=='status' and c[4] is True for c in calls[1:-1])
                and calls[-1][0]=='status' and calls[-1][4] is False)



    @staticmethod
    def receipts(t,m,*,treatment=False,day=False):
        pin,nq,nc=Evidence277.workload(day,t)
        from pressure_slice import PressureSlice
        is_pressure = PressureSlice.is_pressure
        validate = PressureSlice.validate
        if is_pressure(t):validate(t/m)
        if day:Evidence277.validate_day(t/m)
        d=t/m
        r=Evidence277.rd(d/'run.json');tail=r['parameters'].get('slo_profile')=='off'
        Evidence277.check_contract(r,pin,Evidence277.CORPUS,tail=tail)
        Evidence277.require(Evidence277.sha(d/'plan.jsonl')==pin and not Evidence277.protocol(t),'plan/config')
        params=r['parameters']
        Evidence277.require((params['speedup'],params['output_tokens'],params['retain'],params['max_lanes'])==(50,64,True,0)
                and params.get('require_joint_planner') is True,'pipeline mismatch')
        rows=Evidence277.checked_events(d,Evidence277.index(Evidence277.records(d/'plan.jsonl')),tail=tail)
        if is_pressure(t):
            Evidence277.require(tail and not treatment and params['window_hours']==1 and r['seconds']>=71.999 and
                    params['timeline'] and params['slo_ttft_ms'] is None and params['slo_gap_ms'] is None,
                    'pressure playback or objective mismatch')
        if day:
            Evidence277.require(tail and not treatment and params['window_hours']==24 and r['seconds']>=1727.999
                    and params['timeline'] and params['slo_ttft_ms'] is None and params['slo_gap_ms'] is None,
                    'full-day playback or objective mismatch')
        if tail:
            from report import Report
            latency_distribution = Report.latency_distribution
            met=latency_distribution(rows,r['seconds'],planned=nq)
            Evidence277.require(met['valid_queries']==nq and met['committed']==nc,'incomplete stream')
            met['seconds']=r['seconds']
        else:
            q=Evidence277.lag_ledger(rows);met=Evidence277.describe(m,q,r['seconds'])
        start,stop=[Evidence277.rd(d/(k+'.json')) for k in ('before','after')]
        route=Evidence277.participation(start,stop,r['slo_contract'])
        Evidence277.require(route==r['planner_evidence'] and route['objective']==('tail' if tail else 'slack_fit') and route['width']==8,'route')
        delta=route['observed_delta']
        Evidence277.require(delta['admitted']==nq+nc and delta['prefill']==nq and delta['commit']==nc,'admit')
        def counter(k):
            return sum(s*x['/memt/vdq']['service_plan']['counters'].get(k,0) for s,x in ((1,stop),(-1,start)))
        Evidence277.require(not any(x['/memt/stats']['sessions'] for x in (start,stop)),'sessions not empty')
        z=Evidence277.rd(t/(m+'.batch.json'));c=Evidence277.rd(t/(m+'.client.json'));f=Evidence277.records(t/(m+'.finish.jsonl'))
        design=Evidence277.rd(t.parent/'g2_design.json') if is_pressure(t) else {}
        repair=design.get('intervention')=='execution_window'
        is_b=m in ('guard2_target','guard3_target')
        bridge=repair and "ingress" in design
        enabled=repair and (bridge or is_b)
        if bridge:
            repeat="receive_retry" in design
            if repeat:
                Evidence277.require(design["receive_retry"]==[False,True,True,False] and z["receive_retry"] is is_b and
                        all(x["/memt/vdq"]["service_plan"]["runtime_policy"]["receive_retry"] is is_b
                            for x in (start,stop)) and (is_b or not counter("prepared_repolls")),
                        "ambiguous retry treatment")
            flag=repeat or is_b
            Evidence277.require(design["ingress"]==([True]*4 if repeat else [False,True,True,False]) and design["terminal_guard"]==[True]*4
                    and z["ingress"] is flag and (flag or not z["receives"])
                    and all(x["/memt/vdq"]["service_plan"]["runtime_policy"]["prepared_ingress"] is flag
                            for x in (start,stop)), "prepared ingress identity")
        if repair:
            policy=design['quanta'] if enabled else None
            Evidence277.require(z['execution_window']==dict(quanta=policy,guard=enabled,inline_retirement=enabled)
                    and z['retry_slot']['enabled'] and z['handoff280']['treatment']==enabled, 'runtime toggle mismatch')
        conditional=bool(enabled and policy.get("shared_only"))
        if repair and design["quanta"].get("pressure_only"):
            watch=z["kv_pressure"]
            fixed="resource_guard" in design
            if fixed:
                Evidence277.require(design["resource_guard"]==[True]*4 and z["kv_pressure_only"] is True
                        and all(x["/memt/vdq"]["service_plan"]["runtime_policy"]["kv_pressure_only"] is True
                                for x in (start,stop)), "L1 changed during the run")
            Evidence277.require(all(allow==(not (enabled or fixed) or why in ("no_token","request_rows")) and
                        (why!="request_rows" or avail<=0) for stamp,why,allow,live,avail,seq in watch),
                    "reclaim policy mismatch")
            Evidence277.require(all(0<n<=len(watch) and watch[n-1][0]<=stamp and watch[n-1][2] and
                        (n==len(watch) or stamp<=watch[n][0]) and count>=0
                        for stamp,key,count,n in z["kv_release"]),"unproven native release")
        v=Evidence277.verify_native(z,require_query=treatment or (enabled and not conditional))
        result=v.pop('query_outputs')
        Evidence277.require(v['first_heads']==nq+nc and (conditional or bool(v['query_steps'])==(treatment or enabled)) and
                v['planner_searches']==counter('tail_comparisons' if tail else 'slo_comparisons'),'evidence does not close')
        fs={i['public']:i for i in f}
        Evidence277.require(len(f)==len(fs)==len(result)==len(set(i['native'] for i in f))==nq and
            set(fs)==set(c['times'])==set(c['tokens_digest'])==set(c['release']) and
            {i['native'] for i in f}==set(result) and all(i['success'] for i in f),'query identity')
        w=z['window274'];bs=z['batches'];pr={x['i']:x for x in z['profile']}
        Evidence277.require(len(pr)==len(z['profile'])==sum(bool(b[8]) for b in bs),'profile coverage')
        Evidence277.require(all(not b[8] or b[8]==pr[i]['roles'] for i,b in enumerate(bs)),'profile mismatch')
        graphs=Evidence277.Counter()
        for i,p in pr.items():
            if p['gear']:
                Evidence277.require(p['roles'] in ('Q','C') and 8<=p['gear']==bs[i][9]<=128 and
                        (p['roles']!='C' or p['gear']==128),'unexpected graph path')
                graphs[p['roles']]+=1
        Evidence277.require(graphs['C']>0,'missing commit graph')
        Evidence277.require(len(z['tx'])==nc and set(z['tx'])==set(c['tx']),'transaction identity')
        for k,x in z['tx'].items():
            y=c['tx'][k]
            Evidence277.require(x['lane']==y['lane'] and x['retired'] and
                    y['begin'][0]<=x['begin'][0]<=x['begin'][1]<=y['begin'][1]<=y['publish'][0]<=
                    x['enqueue'][0]<=x['enqueue'][1]<=x['settle'][0]<=x['publish'][0]<=x['publish'][1]<=
                    x['settle'][1]<=y['publish'][1],'transaction order or publication')
        heads=Evidence277.defaultdict(list);seqmap={};selected=Evidence277.Counter()
        for n,time,allow,live,prefix,hs,choice in w['search']:
            seqmap[n]=choice
            for h,role,arr,ddl,fee in hs:
                heads[h].append((n,time,arr,fee,len(live),len(prefix),choice==h,ddl))
            if choice:selected[choice]+=1
        first={};pieces=Evidence277.defaultdict(list);outputs=Evidence277.defaultdict(list);cmap={};toks=Evidence277.Counter();exec_choice={}
        limits={}
        prev=min(seqmap)-1
        for i,entry,exit,seq,slot,members in w['batch']:
            b=bs[i]
            Evidence277.require(all(a<=e for a,e in zip(b[:5],b[1:6])) and (i==0 or bs[i-1][5]<=b[0]),'batch overlap')
            steps={seqmap[k]:k for k in range(prev+1,seq+1)}
            prev=seq
            for pos,(h,role,prefix,a,e,full,lim,n0,n1,done) in enumerate(members):
                if role!='D':
                    if h not in first:
                        first[h]=role
                        exec_choice[h]=steps[h]
                    pieces[h].append((i,e-a,lim))
                    if role=='C':
                        tx=pr[i]['owners'][pos]
                        expected=policy["commit"] if enabled and full>256 else 128
                        Evidence277.require(lim==expected and tx in c['tx'] and cmap.setdefault(h,tx)==tx,'commit path')
                        toks[tx]+=e-a
                    elif enabled:
                        if h not in limits:
                            need=full-a
                            chunks=(need+policy['query']-1)//policy['query']
                            active=next(v[4] for v in heads[h] if v[0]==exec_choice[h])
                            split=chunks>1 and (not conditional or active>0)
                            limits[h]=128*((need+128*chunks-1)//(128*chunks)) if split else None
                        Evidence277.require(lim==limits[h], 'query cap not derived from its native remaining span')
                    else:Evidence277.require(lim is None or treatment and lim==128,'unexpected query cap')
                if role!='C' and n1==n0+1:outputs[h].append(i)
        Evidence277.require(set(first)==set(selected) and len(first)==nq+nc and len(cmap)==len(toks)==nc and
                all(0<toks[k]<=x['tokens'] for k,x in z['tx'].items()),'work or transaction coverage')
        Evidence277.require(all(len(a)==result[h] for h,a in outputs.items()) and outputs.keys()==result.keys(),'token producers')
        if repair:
            if design["quanta"].get("prepare_guard"):
                seen=set()
                for i,stamp,h,start,cid,a,e,lim in z["prepare_steps"]:
                    Evidence277.require(enabled and i not in seen and h in outputs and cid in cmap and
                            start<=stamp<heads[h][0][1] and stamp-start<=4000000 and
                            bs[i][0]<=stamp<=bs[i][1] and lim==policy["commit"] and 0<e-a<=128 and
                            any(v[0]==cid and v[1]=="C" and v[3:5]==[a,e] and v[6]==lim
                                for v in w["batch"][i][-1]),"unconfirmed prepare handoff")
                    seen.add(i)
            if conditional:
                Evidence277.require(set(limits)==set(outputs) and
                        all((len(pieces[h])>1)==(bound is not None) for h,bound in limits.items()),
                        'conditional native continuation not exercised as selected')
            Evidence277.require(all(toks[tid]==z['tx'][tid]['tokens'] for tid in cmap.values()) and
                    all(Evidence277.valid_controls(f,enabled) for f in fs.values()),'unconfirmed repair coverage')
        txdates=[(x['publish'][1]-x['publish'][0])/Evidence277.M for x in c['tx'].values()]
        met.update(queries=len(f),commits=len(cmap),searches=delta['searches'],comparisons=len(w['search']),
                   suggestions=sum(selected.values()),unique_heads=len(first),reselected_C=sum(selected[h]>1 for h in cmap),
                   reselected_Q=sum(selected[h]>1 for h in outputs),no_choice=sum(x is None for x in seqmap.values()),
                   commit_graph=graphs['C'],query_graph=graphs['Q'],publish_p99=Evidence277.quant(txdates),
                   commit_steps=sum(len(pieces[h]) for h in cmap),
                   split_queries=sum(len(pieces[h])>1 for h in outputs),**v)
        return (rows,met,bs,pr,heads,pieces,outputs,cmap,exec_choice,c,fs,z)


    @staticmethod
    def analyze(t,m,*,treatment=False):
        rows,met,bs,pr,heads,pieces,outputs,cmap,exec_choice,c,fs,z=Evidence277.receipts(t,m,treatment=treatment)
        lanes=Evidence277.group([r for r in rows if r['op']=='query'],lambda u:key(u['session']))
        Evidence277.require(lanes.keys()==c['lanes'].keys(),'session discrepancy')
        gaps=Evidence277.Counter();bad=Evidence277.Counter();firstbad=Evidence277.Counter();involved=Evidence277.defaultdict(set);stages=Evidence277.Counter()
        groups=Evidence277.defaultdict(list);signals=Evidence277.Counter();info={};residuals=[];skips=Evidence277.Counter()
        for lane,rs in lanes.items():
            for j,(r,pub) in enumerate(zip(sorted(rs,key=lambda u:u['start_ms']),c['lanes'][lane],strict=True)):
                item=fs[pub];h=item['native'];ts=c['times'][pub];ix=outputs[h];dig=c['tokens_digest'][pub]
                Evidence277.require(item['lane']==lane and len(ts)==len(ix)==len(dig)==r['output_tokens'] and
                        item['start']<=item['end']<=c['release'][pub][0]<=c['release'][pub][1]<=c['release'][pub][2]
                        and ts[-1]<=c['release'][pub][0] and all(x>=bs[p][4] for x,p in zip(ts,ix)),'release or delivery')
                fid=Evidence277.ident(r)
                Evidence277.require(fid not in info,'duplicate logical turn')
                fin,gok=Evidence277.halves(r)
                first=pieces[h][0][0]
                chosen=next(x for x in heads[h] if x[0]==exec_choice[h])
                seq,now,arr,fee,live,selected,ok,due=chosen
                Evidence277.require(ok and due is not None and abs(due-arr-120*Evidence277.M)<=1 and arr<=heads[h][0][1]<=now<=bs[first][2]<=bs[ix[0]][4]<=ts[0],'query clock')
                n=sum(k[1] for k in pieces[h])
                stage='active' if live else 'idle'
                code=stage+('_long' if n>128 else '_short')
                e0=heads[h][0][1]
                last=bs[ix[0]][4]
                groups[code].append((n,(e0-arr)/Evidence277.M,(now-e0)/Evidence277.M,(last-now)/Evidence277.M,(ts[0]-last)/Evidence277.M,fee/Evidence277.M,Evidence277.ttft(r)))
                if not fin:
                    category=('before_eligible' if e0>due else 'before_choice' if now>due else
                              'through_result' if last>due else 'delivery' if ts[0]>due else 'earlier_client_clock')
                    stages[category]+=1
                if len(pieces[h])>1:
                    Evidence277.require(live and n>128 and all(lim==128 for _,_,lim in pieces[h]),'unqualified query slice')
                    for (i,_,_),(k,_,_) in zip(pieces[h],pieces[h][1:]):
                        skips['seams']+=1
                        skips['decode']+=int(any(not bs[u][8] for u in range(i+1,k)))
                info[fid]=dict(prompt=r['prompt_sha256'],output=r['output_sha256'],tokens=dig,first=j==0,
                          passed=fin and gok,first_ok=fin,gap_ok=gok,split=len(pieces[h])>1,positions=ix,
                          lengths=[bs[p][7] for p in ix],native=h)
                first_violation=True
                for a,b,u,v,g in zip(ix,ix[1:],ts,ts[1:],r['gaps_ms']):
                    # One exact receipt per output. All intervening scheduler work is shared.
                    between=list(range(a+1,b))
                    kinds=''.join(sorted(set(''.join(bs[i][8] for i in between)))) or 'none'
                    used=sum(bs[i][5]-bs[i][2] for i in between)
                    dispatch=sum(bs[i][2]-bs[i-1][5] for i in range(a+1,b+1))
                    end=(bs[a][5]-bs[a][4])+dispatch+used+(bs[b][4]-bs[b][2])
                    delivery=(v-bs[b][4])-(u-bs[a][4])
                    Evidence277.require(end+delivery==v-u and v>u,'gap conservation')
                    residuals.append(abs(g-(v-u)/Evidence277.M))
                    gaps[kinds]+=1
                    if g>55:
                        bad[kinds]+=1
                        involved[kinds].add(fid)
                        if first_violation:firstbad[kinds]+=1;first_violation=False
                        if kinds=='C':
                            tag='multi' if len(between)!=1 else 'graph' if pr[between[0]]['gear'] else 'eager'
                            signals[tag]+=1
        Evidence277.require(len(info)==164 and sum(firstbad.values())==met['both']+met['gap_only'] and
                sum(stages.values())==met['both']+met['first_only'],'SLO denominator drift')
        met.update(gaps=sum(gaps.values()),bad_gaps=sum(bad.values()),client_gap_delta_max_ms=round(max(residuals),5),
                   query_decode_seams=skips['decode'],query_seams=skips['seams'],tokens=sum(map(len,outputs.values())))
        out=[]
        for k in ('C','CQ','Q','none'):
            out.append(dict(run=m,between=k,gaps=gaps[k],over55=bad[k],first_over55=firstbad[k],
                            affected=len(involved[k]),single_C_graph=signals['graph'] if k=='C' else 0,
                            single_C_eager=signals['eager'] if k=='C' else 0,multiple_C=signals['multi'] if k=='C' else 0))
        table=[]
        names=['tokens','arrival_to_eligible','eligible_to_choice','choice_to_result','delivery','head_charge','service_ttft']
        for k,x in sorted(groups.items()):
            entry=dict(run=m,shape=k,n=len(x))
            for name,vals in zip(names,zip(*x),strict=True):
                entry[name+'_p50']=Evidence277.quant(vals,.5);entry[name+'_p99']=Evidence277.quant(vals)
            table.append(entry)
        return dict(metrics=met,intervals=out,shapes=table,late=dict(stages),info=info,cids=set(cmap),qids=set(outputs))



    @staticmethod
    def compare(a,b,tag):
        left=a['info'];right=b['info']
        Evidence277.require(left.keys()==right.keys(),'unpaired input')
        v=Evidence277.Counter();diff=[]
        for k,x in left.items():
            y=right[k]
            Evidence277.require(x['first']==y['first'],'session identity')
            same=x['prompt']==y['prompt'];match=x['output']==y['output']
            Evidence277.require(match==(x['tokens']==y['tokens']),'output digest inconsistency')
            v['same_input']+=same;v['same_both']+=same and match
            v['same_input_output_diff']+=same and not match
            v['first_same_input']+=x['first'] and same
            v['first_output_diff']+=x['first'] and same and not match
            v['first_length_diff']+=x['first'] and len(x['tokens'])!=len(y['tokens'])
            v['new_miss']+=x['passed'] and not y['passed']
            v['recovered']+=not x['passed'] and y['passed']
            v['both_passed']+=x['passed'] and y['passed']
            v['both_failed']+=not x['passed'] and not y['passed']
            v['length_diff']+=len(x['tokens'])!=len(y['tokens'])
            if same and not match:
                n=next((i for i,(p,q) in enumerate(zip(x['tokens'],y['tokens'])) if p!=q),min(len(x['tokens']),len(y['tokens'])))
                different=n<min(len(x['tokens']),len(y['tokens'])) and x['lengths'][n]!=y['lengths'][n]
                diff.append(dict(pair=tag,initial=x['first'],prefix=n,width_changed=different,
                           split_A=x['split'],split_B=y['split'],length_A=len(x['tokens']),length_B=len(y['tokens'])))
        Evidence277.require(v['first_same_input']==40,'first prompt changed')
        return dict(pair=tag,n=len(left),**v),diff


    @staticmethod
    def audit(run='a',out=OUT,*,abba=False):
        h=Evidence277.FOLDER/run;t=h/'trial'
        seq=Evidence277.records(h/'progress.jsonl')
        Evidence277.require([x['phase'] for x in seq[-2:]]==['restored','finished'] and seq[-2]['config_sha256']==Evidence277.PIN and
                not any(x['phase']=='failure' for x in seq),'restoration or completion')
        cfg=Evidence277.rd(t/'loaded.json')
        Evidence277.require(len(cfg['modules'])==15 and cfg['tp']==1 and not cfg['weighted'] and cfg['chunk'] in (-1,None),'loaded identity')
        Evidence277.require(Evidence277.rd(t/'config.json')==dict(Evidence277.rd(h/'config.json'),MEMT_STATE_DIRECTORY=str(t/'state')),'configuration changed')
        labels=list(Evidence277.MODES) if abba else [Evidence277.MODES[0],Evidence277.MODES[3]]
        Evidence277.require([x['mode'] for x in seq if x['phase']=='recorded']==labels,'arm order')
        arms=[Evidence277.analyze(t,m,treatment=abba and m in Evidence277.MODES[1:3]) for m in labels]
        warns=Evidence277.re.findall("rid='([^']+)' but the state was deleted",(t/'server.log').read_text(errors='replace'))
        warnings=Evidence277.Counter(Evidence277.key(x) for x in warns if not x.startswith('memt|warmup-'))
        detected=Evidence277.Counter()
        for a in arms:
            met=a['metrics']
            met['warnings_C']=sum(warnings[k] for k in a['cids'])
            met['warnings_Q']=sum(warnings[k] for k in a['qids'])
            detected.update({k:warnings[k] for k in a['cids']|a['qids'] if k in warnings})
            Evidence277.require(not met['warnings_Q'],'query warning')
        Evidence277.require(warnings==detected,'unmatched warning')
        pairs=[];diff=[]
        for i,j,name in ([(0,3,'A1-A2'),(1,2,'B1-B2'),(0,1,'A1-B1'),(3,2,'A2-B2')] if abba else [(0,1,'A1-A2')]):
            x,y=Evidence277.compare(arms[i],arms[j],name);pairs.append(x);diff+=y
        files=[h/'progress.jsonl',t/'loaded.json',t/'server.log',t/'config.json']
        for m in labels:
            files+=[t/m/(f+'.json') for f in ('run','before','after')]+[t/m/'events.jsonl',t/m/'plan.jsonl']
            files+=[t/(m+'.'+f) for f in ('batch.json','client.json','finish.jsonl')]
        summary=dict(run=run,plan=Evidence277.PLAN,corpus=Evidence277.CORPUS,restored=Evidence277.PIN,observed=True,route='slack_fit',
           branch='per_request_128' if abba else 'unchanged_query',arms=[a['metrics'] for a in arms],pairs=pairs,
           late=[a['late'] for a in arms],warmup_warnings=len(warns)-sum(warnings.values()),
           hard_bound=False,release_qualified=False,benefit_claim=False,source_sha256={str(f.relative_to(h)):Evidence277.sha(f) for f in files})
        if out is not None:
            for k in ('shapes','intervals'):Evidence277.save(out/(k+'.csv'),[x for a in arms for x in a[k]])
            Evidence277.save(out/'metrics.csv',summary['arms']);Evidence277.save(out/'pairs.csv',pairs)
            if diff:Evidence277.save(out/'differences.csv',diff)
            Evidence277.save(out/'summary.json',summary)
        return summary


if __name__=='__main__':
    x=Evidence277.audit()
    print(json.dumps({k:v for k,v in x.items() if k not in ('source_sha256','arms')}))
