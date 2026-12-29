"""Read joint290/a only. Four repeats, no treatment. No imports of a serving process."""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean
import argparse, json, math, re
from evidence277 import Evidence277 as e
from window278 import Window278
link = Window278.link
decompose = Window278.decompose
from verify281 import Verify281
overlap = Verify281.overlap
from real273 import Real273
ROOT = Real273.ROOT
LAB = Real273.LAB
require = Real273.require
rd = Real273.rd
records = Real273.records
sha = Real273.sha
save = Real273.save
quant = Real273.quant
halves = Real273.halves
ttft = Real273.ttft
from ledger265 import Ledger265
ident = Ledger265.ident
key = Ledger265.key
from preflight276 import Preflight276
protocol = Preflight276.protocol

HERE = Path(__file__).resolve().parent
OUT = ROOT / 'docs/research/290-current-code'
SPEC = ROOT / 'docs/research/272-spec-goals'
H = LAB / 'results/joint290/a'
T = H / 'trial'
M = 1_000_000
PLANNER = 'sglang.srt.memory.scheduler.service_plan'
REPEATS = tuple(e.MODES)
RESIDENT = LAB / 'results/chunk271e/resident'
POOLS = dict(resident_slots=21, candidate_slots=2, host_slots=21, kv_units=3477)


class Evidence290:
    Ledger265 = Ledger265
    Preflight276 = Preflight276
    Real273 = Real273
    Verify281 = Verify281
    Window278 = Window278
    Counter = Counter
    H = H
    HERE = HERE
    LAB = LAB
    M = M
    OUT = OUT
    PLANNER = PLANNER
    POOLS = POOLS
    Path = Path
    REPEATS = REPEATS
    RESIDENT = RESIDENT
    ROOT = ROOT
    SPEC = SPEC
    T = T
    argparse = argparse
    combinations = combinations
    decompose = decompose
    defaultdict = defaultdict
    e = e
    halves = halves
    ident = ident
    json = json
    key = key
    link = link
    math = math
    mean = mean
    overlap = overlap
    protocol = protocol
    quant = quant
    rd = rd
    re = re
    records = records
    require = require
    save = save
    sha = sha
    ttft = ttft

    @staticmethod
    def sources():
        items = [Evidence290.H/n for n in ('config.json','settings.json','progress.jsonl','manifest.json')]
        items += [Evidence290.T/n for n in ('loaded.json','config.json','imports.jsonl','server.log','rank.ready','pid')]
        for m in Evidence290.REPEATS:
            items += [Evidence290.T/m/n for n in ('before.json','after.json','run.json','events.jsonl','plan.jsonl')]
            items += [Evidence290.T/(m+'.'+n) for n in ('batch.json','client.json','finish.jsonl','log')]
        Evidence290.require(all(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(Evidence290.H) for p in items),'input path')
        return {str(f.relative_to(Evidence290.H)):Evidence290.sha(f) for f in items}



    @staticmethod
    def evidence():
        Evidence290.require(__debug__ and len(Evidence290.REPEATS)==4, 'requires checked interpreter')
        pins=Evidence290.rd(Evidence290.OUT/'receipts.sha256.json')
        Evidence290.require(pins['files']==Evidence290.sources() and pins['freeze']==Evidence290.sha(Evidence290.OUT/'freeze.json'),'receipt drift')
        fr=Evidence290.rd(Evidence290.OUT/'freeze.json')
        spec=Evidence290.rd(Evidence290.SPEC/'spec.json')
        Evidence290.require(fr['plan_sha256']==Evidence290.e.PLAN==Evidence290.sha(Evidence290.LAB/'results/pause256/plan/plan.jsonl') and
                fr['corpus_sha256']==Evidence290.e.CORPUS==Evidence290.sha(Evidence290.ROOT.parent/'dataset/mixed_trace_15k/corpus.jsonl'),'input drift')
        Evidence290.require((fr['gpu'],fr['tp'],fr['slo'],fr['chunked_prefill_size'],fr['objective'],fr['policy_change'],
                 fr['queries'],fr['commits'])==('4','1',[120,55],-1,'slack_fit',False,164,64),'freeze')
        seq=Evidence290.records(Evidence290.H/'progress.jsonl')
        phases=['preflight','idle_resident_handoff','trial_starting','trial_ready']+['running','recorded']*4
        Evidence290.require([x['phase'] for x in seq]==phases+['measurement_complete','restoring','restored','finished'] and
                all(a['at']<=b['at'] for a,b in zip(seq,seq[1:])) and seq[0]['plan']==Evidence290.e.PLAN and
                seq[3]['objective']=='slack_fit' and seq[-2]['pid']==seq[-3]['pid'] and
                seq[-2]['config_sha256']==Evidence290.e.PIN==fr['resident_config_sha256']==Evidence290.sha(Evidence290.RESIDENT/'config.json'),'progress')
        for phase in ['running','recorded']:
            Evidence290.require(tuple(x['mode'] for x in seq if x['phase']==phase)==Evidence290.REPEATS,'order '+phase)
        cfg=Evidence290.rd(Evidence290.H/'config.json')
        Evidence290.require(not Evidence290.protocol(Evidence290.T) and not Evidence290.protocol(Evidence290.H) and Evidence290.rd(Evidence290.H/'settings.json')==cfg and
                Evidence290.rd(Evidence290.T/'config.json')==dict(cfg,MEMT_STATE_DIRECTORY=str(Evidence290.T/'state')) and
                cfg.get('MEMT_LAB_278')=='receipt' and cfg.get('MEMT_LAB_277')==str(Evidence290.T) and
                not any(k in cfg for k in ('MEMT_LAB_280','MEMT_LAB_281','MEMT_TENANT_WEIGHTS')),'configuration')
        for name,v in Evidence290.POOLS.items():
            Evidence290.require(cfg['MEMT_'+name.upper()]==str(v),'pool '+name)
        loaded=Evidence290.rd(Evidence290.T/'loaded.json')
        modules=loaded['modules']
        Evidence290.require(seq[2]['pid']==int((Evidence290.T/'pid').read_text()) and seq[3]['rank']==loaded['pid']==int((Evidence290.T/'rank.ready').read_text())
                and len(modules)==15 and loaded['page']==1 and loaded['tp']==1 and
                loaded['weighted'] is False and loaded['chunk']==-1,'rank or loaded configuration')
        Evidence290.require(fr['service_plan_sha256']==fr['overlay_sha256']==modules[Evidence290.PLANNER]==
                spec['planner_identity']['current_server_sha256'],'frozen planner identity')
        imports=Evidence290.records(Evidence290.T/'imports.jsonl')
        Evidence290.require(all(r['sha']==modules[r['name']] for r in imports) and
                {r['name'] for r in imports if r['pid']==loaded['pid']}==
                {'sglang.srt.managers.scheduler','sglang.srt.memory.runtime.admission'},'import observer')
        diffs={}
        for mod,digest in modules.items():
            rel=Evidence290.Path(*mod.split('.')).with_suffix('.py')
            a,b=(Evidence290.sha(parent/rel) for parent in (Evidence290.ROOT/'overlay/python', Evidence290.ROOT.parent/'sglang-0.5.16/python'))
            if a!=digest or b!=digest:
                diffs[mod]={'recorded':digest,'overlay':a,'runtime_tree':b}
        manifest=Evidence290.rd(Evidence290.H/'manifest.json')
        Evidence290.require(all(Evidence290.sha(Evidence290.ROOT/k)==v for k,v in manifest['sources'].items()),'manifested observer source drift')
        model=Evidence290.ROOT.parent/'models/MemT-1.0-Nano'
        Evidence290.require(all(Evidence290.sha(model/k)==v for k,v in manifest['model'].items()),'model metadata')
        Evidence290.require(len(manifest['shards_size_mtime'])==27 and
                {f.name:[f.stat().st_size,f.stat().st_mtime_ns] for f in model.glob('*.safetensors')}==
                manifest['shards_size_mtime'],'model shard metadata')
        warnings=Evidence290.re.findall("rid='([^']+)' but the state was deleted",(Evidence290.T/'server.log').read_text(errors='replace'))
        Evidence290.require(all(k.startswith('memt|warmup-') for k in warnings),'business output warning')
        return seq,dict(recorded_planner=modules[Evidence290.PLANNER],planner_matches_current=Evidence290.PLANNER not in diffs,
            modules_checked=len(modules),differences_vs_disk=diffs,all_recorded_modules_match_disk=not diffs,
            loaded_file_sha256=Evidence290.sha(Evidence290.T/'loaded.json'),raw_files=len(pins['files']),raw_pin_sha256=Evidence290.sha(Evidence290.OUT/'receipts.sha256.json'),
            controller_pinned_before_run='memledger_lab/bench/tests/controller290.py' in manifest['sources'],
            shard_identity='size and mtime only',warmup_warnings=len(warnings),business_deleted_warnings=0,
            config_hash=Evidence290.sha(Evidence290.T/'config.json'),restored_hash=seq[-2]['config_sha256'],trial_rank=loaded['pid'],
            resident_rank_after=seq[-2]['rank'],snapshot_scope='module file hashes at activation, not bytecode attestation')



    @staticmethod
    def arm(m,reference,tenants):
        analyzed=Evidence290.e.analyze(Evidence290.T,m,treatment=False)
        a=analyzed['metrics']
        rows,met,bs,pr,heads,pieces,outputs,cmap,choice,c,fs,z=Evidence290.e.receipts(Evidence290.T,m,treatment=False)
        run=Evidence290.rd(Evidence290.T/m/'run.json')
        pars=run['parameters']
        Evidence290.require(pars['window_hours']==1 and pars['profile']=='multi40' and pars['arrival_seed']==1211 and
                not pars['measure_recovery'] and not pars['arrived_plans'] and run['capabilities']['pools']==Evidence290.POOLS and
                not {'handoff280','arrival281','preview286'}.intersection(z) and a['split_queries']==a['query_steps']==0,
                'unexpected treatment or sample')
        Evidence290.require(a['n']==a['queries']==164 and a['tenants']==40 and a['commits']==64 and
                reference['delta']==run['planner_evidence']['observed_delta'] and reference['delta']['started']==228 and
                reference['batches']==a['batches'] and reference['decisions']==a['comparisons']==len(z['decisions278'])
                and reference['seconds']==run['seconds'],'measurement mismatch')
        raw=(Evidence290.T/(m+'.log')).read_text()
        official=Evidence290.json.loads(raw[raw.index('{'):])
        Evidence290.require(official['slo_queries']==a['n'] and official['slo_attaining_queries']==a['passed'] and
                official['slo_missing_queries']==official['failures']==official['timeouts']==official['skipped']==0 and
                abs(official['slo_goodput_qps']-a['goodput'])<=.000051,'official scoring discrepancy')
        retire=z['retired278']
        Evidence290.require(len(retire)==228 and {i[0] for i in retire}==set(outputs)|set(cmap) and all(x[-1] for x in retire)
                and Evidence290.Counter(x[0] for x in z['internal278'] if x[-1])==Evidence290.Counter(list(cmap)),'missing retirement')
        q=Evidence290.link(rows,c,fs)
        paths,tail=Evidence290.decompose(m,bs,pr,outputs,q)
        starts=[b[2] for b in bs];ends=[b[5] for b in bs]
        details=[]; groups=Evidence290.defaultdict(list)
        for h,(r,times,f) in q.items():
            first,gap=Evidence290.halves(r)
            seq,stamp,arr,fee,live,selected,chosen,due=next(x for x in heads[h] if x[0]==choice[h])
            eligible=heads[h][0][1]; i=outputs[h][0]; b=bs[i]
            Evidence290.require(chosen and b[2]<=b[4]<=times[0] and arr<=eligible<=stamp<=b[2],'query path')
            wait=Evidence290.overlap(eligible,stamp,bs,starts,ends)
            path=[arr,eligible,stamp,b[2],b[4],times[0]]
            start_cost=r['query_call_ms']-r['start_ms']
            t=Evidence290.ttft(r)
            residual=t-(times[0]-arr)/Evidence290.M
            Evidence290.require(abs(start_cost+r['admission_wait_ms']+r['ttft_ms']-t)<1e-5,'client clock')
            Evidence290.require(abs(sum((y-x)/Evidence290.M for x,y in zip(path,path[1:]))+residual-t)<1e-5,'first conservation')
            missed=[]
            for j,(u,v,g) in enumerate(zip(outputs[h],outputs[h][1:],r['gaps_ms'])):
                if g<=55:continue
                kinds=''.join(sorted(set(''.join(bs[p][8] for p in range(u+1,v)))))
                missed.append(kinds or ('terminal' if v==outputs[h][-1] else 'decode'))
            Evidence290.require(bool(missed)!=gap,'gap evidence')
            fid=Evidence290.ident(r)
            sid=tenants[r['tenant']]
            row=dict(run=m,tenant=sid,turn_key=fid,initial=analyzed['info'][fid]['first'],dual=int(first and gap),
                first_ok=int(first),gap_ok=int(gap),planned_dual=int(r['planned_ttft_ms']<=120 and gap),
                ttft_ms=t,maxgap_ms=max(r['gaps_ms'],default=0),planned_ms=r['planned_ttft_ms'],lag_ms=r['lag_ms'],
                startup_ms=start_cost,admission_ms=r['admission_wait_ms'],pre_anchor_plus_clock_residual_ms=residual,
                anchor_to_head_ms=(eligible-arr)/Evidence290.M,head_to_choice_ms=(stamp-eligible)/Evidence290.M,choice_to_run_ms=(b[2]-stamp)/Evidence290.M,
                run_to_result_ms=(b[4]-b[2])/Evidence290.M,delivery_ms=(times[0]-b[4])/Evidence290.M,head_price_ms=fee/Evidence290.M,
                local_expired_at_choice=int(stamp>due),local_callback_ok=int(times[0]<=due),
                first_gap_miss=missed[0] if missed else 'none',terminal_only=int(missed==['terminal']),
                commit_in_gap=int(any('C' in k for k in missed)),batch_roles=b[8],active_at_choice=live,
                work_C_ms=wait['C']/Evidence290.M,work_CQ_ms=wait['CQ']/Evidence290.M,work_Q_ms=wait['Q']/Evidence290.M,work_D_ms=wait['D']/Evidence290.M,
                other_wait_ms=(stamp-eligible-sum(wait.values()))/Evidence290.M)
            details.append(row);groups[sid].append(row)
        users=[]
        for sid,rs in sorted(groups.items()):
            counts={k:sum(x[k] for x in rs) for k in ('dual','first_ok','gap_ok','planned_dual')}
            users.append(dict(run=m,tenant=sid,n=len(rs),attainment=counts['dual']/len(rs),**counts,
                ttft_p99=Evidence290.quant(x['ttft_ms'] for x in rs),maxgap_p99=Evidence290.quant(x['maxgap_ms'] for x in rs)))
        Evidence290.require(sum(u['dual'] for u in users)==a['passed'] and sum(u['dual']==0 for u in users)==a['zero']
                and sum(u['planned_dual'] for u in users)==a['planned_pass'] and sum(x['initial'] for x in details)==40,
                'tenant denominator')
        return analyzed,details,users,paths,tail



    @staticmethod
    def audit(out=OUT):
        seq,identity=Evidence290.evidence()
        tenants=sorted({x['tenant'] for x in Evidence290.records(Evidence290.T/Evidence290.REPEATS[0]/'plan.jsonl')})
        codes={v:f'T{i:02}' for i,v in enumerate(tenants,1)}
        arms=[]; users=[]; details=[]; paths=[]; tails=[]; pairs=[]; diffs=[]
        for m,ref in zip(Evidence290.REPEATS,(x for x in seq if x['phase']=='recorded'),strict=True):
            a,qs,us,ps,tail=Evidence290.arm(m,ref,codes)
            arms.append(a);details+=qs;users+=us;paths+=ps;tails.append(tail)
        for i,j in Evidence290.combinations(range(4),2):
            row,items=Evidence290.e.compare(arms[i],arms[j],f'R{i+1}-R{j+1}')
            row['width_changed_at_first_difference']=sum(v['width_changed'] for v in items)
            row['strict_same_input_output_new_miss']=row['strict_same_input_output_recovered']=0
            for k,x in arms[i]['info'].items():
                y=arms[j]['info'][k]
                if x['prompt']==y['prompt'] and x['output']==y['output']:
                    row['strict_same_input_output_new_miss']+=x['passed'] and not y['passed']
                    row['strict_same_input_output_recovered']+=not x['passed'] and y['passed']
            pairs.append(row);diffs+=items
        metrics=[x['metrics'] for x in arms]
        total=Evidence290.Counter({k:sum(v[k] for v in metrics) for k in
            ('n','passed','planned_pass','both','first_only','gap_only','bad_gaps','gaps','batches','tokens','commits')})
        Evidence290.require(total['n']==total['passed']+total['both']+total['first_only']+total['gap_only']==len(details)==656,
                'aggregate count')
        span=sum(i['seconds'] for i in seq if i['phase']=='recorded')
        gaps=Evidence290.Counter();late=Evidence290.Counter();between=[]
        for a in arms:
            late.update(a['late'])
            for x in a['intervals']:
                gaps[x['between']]+=x['over55'];between.append(x)
        Evidence290.require(sum(gaps.values())==total['bad_gaps'] and sum(late.values())==total['first_only']+total['both'],
                'failure accounting')
        by_id=Evidence290.defaultdict(list);by_usr=Evidence290.defaultdict(list)
        for q in details:by_id[q['turn_key']].append(q)
        for u in users:by_usr[u['tenant']].append(u)
        Evidence290.require(len(by_id)==164 and len(by_usr)==40 and all(len(rs)==4 for rs in [*by_id.values(),*by_usr.values()]),
                'unpaired workload')
        missed=[x for x in details if not x['first_ok']]
        windows={}
        for group,vs in [('all',details),('first_miss',missed),('first_hit',[x for x in details if x['first_ok']]),
                         ('over_1s',[x for x in details if x['ttft_ms']>1000]),
                         ('initial',[x for x in details if x['initial']]),('later',[x for x in details if not x['initial']])]:
            windows[group]=dict(n=len(vs),dual=sum(x['dual'] for x in vs),first_miss=sum(1-x['first_ok'] for x in vs),
                local_late_by_choice=sum(x['local_expired_at_choice'] for x in vs),
                median_ms={k:Evidence290.quant((x[k] for x in vs),.5) for k in details[0] if k.endswith('_ms')},
                sum_ms={k:round(sum(x[k] for x in vs),4) for k in details[0] if k.endswith('_ms')})
        summary=dict(schema='joint290.repeats.v2',source='joint290/a',scope='same one-hour multi40 plan, speedup 50, 4 repeats',
            workload=dict(plan=Evidence290.e.PLAN,corpus=Evidence290.e.CORPUS,unique_queries=len(by_id),tenants=len(tenants),slo=[120,55],pools=Evidence290.POOLS),
            identity=identity,route='slack_fit',treatment_observed=False,query_continuation=False,full_day=False,
            measurement_seconds=span,goodput=total['passed']/span,rate=total['passed']/total['n'],
            pooled_ttft_p99=Evidence290.quant(x['ttft_ms'] for x in details),pooled_gap_p99=Evidence290.quant(x['maxgap_ms'] for x in details),
            total=dict(total),arms=metrics,late_by_planner_clock=dict(late),gap_misses_by_intervening=dict(gaps),
            query_first_gap_miss=dict(Evidence290.Counter(x['first_gap_miss'] for x in details if not x['gap_ok'])),
            only_gap_first_miss=dict(Evidence290.Counter(x['first_gap_miss'] for x in details if not x['gap_ok'] and x['first_ok'])),
            terminal_only_gap=sum(x['terminal_only'] for x in details),
            terminal_only_with_good_first=sum(x['terminal_only']*x['first_ok'] for x in details),
            no_extend_terminal=sum(x['n'] for x in tails),no_extend_nonterminal=sum(x['late_without_extend_non_terminal'] for x in tails),
            zero_all_repeats=sum(not any(x['dual'] for x in us) for us in by_usr.values()),
            passes_per_logical_query=dict(sorted(Evidence290.Counter(sum(x['dual'] for x in rs) for rs in by_id.values()).items())),
            paired_identical_prompt_all=sum(len({a['info'][k]['prompt'] for a in arms})==1 for k in by_id),
            paired_identical_io_all=sum(len({(a['info'][k]['prompt'],a['info'][k]['output']) for a in arms})==1 for k in by_id),
            clients=windows,pairs=pairs,terminal=tails,policy_changed=False,benefit_claim=False,correctness_proven=False,
            paper_ready=False,open_source_ready=False)
        if out is not None:
            for name,rows in [('metrics',metrics),('tenants',users),('intervals',between),('paths',paths),
                              ('pairs',pairs),('output_differences',diffs),('queries',details)]:
                if rows:Evidence290.save(out/(name+'.csv'),rows)
            Evidence290.save(out/'summary.json',summary)
        return summary



    @staticmethod
    def audit_live(folder, *, out=None):
        """Verify a completed same-process baseline or ABBA using its own sealed sources."""
        import hashlib, zipfile
        from proof293 import Proof293
        MODULES = Proof293.MODULES
        from window278 import Window278
        link = Window278.link
        from itertools import combinations
        folder=Evidence290.Path(folder).resolve()
        Evidence290.require(folder.parent==Evidence290.H.parent.resolve() and folder!=Evidence290.H.resolve(),'wrong isolated run')
        trial=folder/'trial';config=Evidence290.rd(folder/'config.json');timeline=Evidence290.records(folder/'progress.jsonl')
        Evidence290.require([r['phase'] for r in timeline[:4]]==['preflight','idle_resident_handoff','trial_starting','trial_ready']
            and [r['phase'] for r in timeline[-4:]]==['measurement_complete','restoring','restored','finished']
            and timeline[-2]['config_sha256']==Evidence290.e.PIN and not any(x['phase']=='failure' for x in timeline)
            and all(a['at']<=b['at'] for a,b in zip(timeline,timeline[1:])), 'incomplete trial or resident restoration')
        start=timeline[0];end=timeline[-4]
        Evidence290.require(start['source_sha256']==end['source_sha256']==Evidence290.sha(folder/'source293.json'),'controller source receipt')
        seal=Evidence290.rd(folder/'source293.json');act=Evidence290.rd(trial/'loaded.json')
        Evidence290.require(seal['manifest_sha256']==Evidence290.sha(folder/'manifest.json') and
              Evidence290.rd(folder/'manifest.json')['sources']==seal['sources'] and
              Evidence290.sha(folder/'config.json')==Evidence290.sha(folder/'settings.json')==seal['trial_config_sha256'] and
              act['modules']==seal['modules'] and set(act['modules'])==set(MODULES) and
              act['pid']==timeline[3]['rank']==int((trial/'rank.ready').read_text()) and
              timeline[2]['pid']==int((trial/'pid').read_text()) and act['tp']==1 and not act['weighted']
              and act['chunk']==-1 and act['page']==1 and seal['controller']=='memledger_lab/bench/tests/controller290.py'
              and seal['controller'] in seal['sources'] and Evidence290.sha(folder/'sources293.zip')==seal['archive_sha256']
              and seal['frozen_ns']<=round(start['at']*1e9),'source identity mismatch')
        archive={'project/'+k:v for k,v in seal['sources'].items()}
        archive.update({'runtime/'+k.replace('.','/')+'.py':v for k,v in seal['modules'].items()})
        with zipfile.ZipFile(folder/'sources293.zip') as z:
            Evidence290.require(len(archive)==len(z.namelist()) and set(archive)==set(z.namelist()) and
                all(z.getinfo(k).file_size<4*1024*1024 and hashlib.sha256(z.read(k)).hexdigest()==v for k,v in archive.items()),
                'source archive drift')
        for path in ('runner.py','client.py','workload.py','report.py'):
            Evidence290.require('memledger_lab/bench/python/'+path in seal['sources'],'missing pipeline source')
        Evidence290.require(not Evidence290.protocol(folder) and not Evidence290.protocol(trial) and start['plan']==Evidence290.e.PLAN and
                Evidence290.rd(trial/'config.json')==dict(config,MEMT_STATE_DIRECTORY=str(trial/'state')),'trial protocol')
        enabled=config.get('MEMT_EXPERIMENT_TERMINAL_HANDOFF')=='1'
        allowed={'MEMT_LAB_277','MEMT_LAB_280','MEMT_EXPERIMENT_TERMINAL_HANDOFF'}
        frozen=Evidence290.rd(Evidence290.H/'config.json')
        Evidence290.require({k:v for k,v in config.items() if k not in allowed}=={k:v for k,v in frozen.items() if k not in allowed}
                and config['MEMT_LAB_277']==str(trial) and enabled==('MEMT_LAB_280' in config)
                and (not enabled or config['MEMT_LAB_280']=='terminal') and 'MEMT_TENANT_WEIGHTS' not in config,
                'uncontrolled policy, observation or resource change')
        done=[x for x in timeline if x['phase']=='recorded']
        Evidence290.require([x['mode'] for x in done]==[x['mode'] for x in timeline if x['phase']=='running']==list(Evidence290.REPEATS),'four repeats')
        Evidence290.require(Evidence290.sha(Evidence290.ROOT.parent/'dataset/mixed_trace_15k/corpus.jsonl')==Evidence290.e.CORPUS,'corpus mismatch')
        Evidence290.require(not [v for v in Evidence290.re.findall("rid='([^']+)' but the state was deleted",
                (trial/'server.log').read_text(errors='replace')) if not v.startswith('memt|warmup-')],'business output warning')
        measured=[];arms=[];stats=[];users=[];results=[];pair_rows=[];cohorts=Evidence290.defaultdict(list)
        for j,m in enumerate(Evidence290.REPEATS):
            obj=Evidence290.e.analyze(trial,m)
            rows,met,bs,pr,heads,pieces,outputs,cmap,choice,c,fs,z=Evidence290.e.receipts(trial,m)
            data=link(rows,c,fs)
            expect=enabled and j in (1,2)
            branch='B' if expect else 'A'
            diagnostic=z.get('handoff280')
            Evidence290.require((diagnostic is not None)==enabled and not met['query_steps'] and met['commit_graph']>0
                    and abs(met['seconds']-done[j]['seconds'])<.001,'graph or intervention drift')
            actual={v['uid']:v for v in diagnostic['terminal']} if enabled else {}
            if enabled:
                Evidence290.require(diagnostic['native'] and diagnostic['treatment']==expect and
                        len(actual)==len(diagnostic['terminal'])==len(data)==164 and actual.keys()==data.keys(),
                        'native treatment coverage')
            unit=Evidence290.Counter();per_user=Evidence290.defaultdict(list);tag=('A1','B1','B2','A2')[j] if enabled else 'R'+str(j+1)
            for h,(r,ts,f) in data.items():
                Evidence290.require([v[0] for v in f['controls']]==['fence','status'] and f['controls'][-1][4] is False and
                        all(v[3] and v[5]==f['lane'] for v in f['controls']) and f['end']<=ts[-1],'unconfirmed query')
                if enabled:
                    x=actual[h];i=outputs[h][-1];prev=outputs[h][-2]
                    Evidence290.require(bs[i][4]<=x['entry']<=x['terminal']<=bs[i][5] and
                            bs[prev][4]<=x['last']<=bs[prev][5] and x['deadline']==x['last']+55*Evidence290.M and
                            x['expires']==min(x['terminal']+4*Evidence290.M,x['deadline']) and
                            x['status_expires']==min(x['deadline'],x['fence']+4*Evidence290.M) and
                            x['terminal']<=x['fence']<=x['status']<=f['end'] and all(
                                a<=x[k]<=b for k,a,b,*_ in f['controls']),'native timestamps')
                    Evidence290.require(bool(x['yields'])==(expect and x['opportunity'] is not None)
                            and x['fence_yields']+x['status_yields']==x['yields'],'unaccounted yield')
                    unit['opportunities']+=x['opportunity'] is not None
                    if x['yields']:
                        Evidence290.require(x['first_yield']==x['opportunity']<=x['last_yield']<min(x['deadline'],x['status'])
                                and x['last_yield']<max(x['expires'],x['status_expires']),'unbounded yield')
                        unit['protected']+=1
                        unit['after_original_cap']+=x['last_yield']>=x['expires']
                        unit['yielded_status']+=bool(x['status_yields'])
                        unit['guarded_late']+=r['gaps_ms'][-1]>55
                first,gap=Evidence290.halves(r)
                unit['isolated_terminal']+=bool(first and r['gaps_ms'][-1]>55 and max(r['gaps_ms'][:-1],default=0)<=55)
                unit['terminal_late']+=r['gaps_ms'][-1]>55
                unit['ttft_over_1s']+=Evidence290.ttft(r)>1000
                key0=Evidence290.ident(r)
                per_user[r['tenant']].append(int(first and gap))
                work=dict(arm=tag,group=branch,key=key0,first=int(first),gap=int(gap),passed=int(first and gap),
                          ttft=Evidence290.ttft(r),maxgap=max(r['gaps_ms'],default=0))
                results.append(work);cohorts[branch].append(work)
            Evidence290.require(bool(unit['protected'])==expect and len(per_user)==40 and sum(map(sum,per_user.values()))==met['passed'],
                    'arm assignment')
            for n,u in enumerate(sorted(per_user),1):
                vals=per_user[u]
                users.append(dict(arm=tag,group=branch,tenant=f'T{n:02}',n=len(vals),passed=sum(vals),rate=sum(vals)/len(vals)))
            item={k:met[k] for k in ('n','passed','first_only','gap_only','both','zero','minimum','macro','jain',
                      'planned_pass','ttft_p99','maxgap_p99','goodput','seconds','commits','batches','commit_graph','query_steps')}
            arms.append(dict(arm=tag,group=branch,**item,**{k:unit[k] for k in ('isolated_terminal','terminal_late',
                        'ttft_over_1s','opportunities','protected','after_original_cap','yielded_status','guarded_late')}))
            measured.append(obj)
        pairs=((0,3),(1,2),(0,1),(3,2)) if enabled else combinations(range(4),2)
        for i,j in pairs:
            base,other=measured[i],measured[j]
            rec,_=Evidence290.e.compare(base,other,arms[i]['arm']+'-'+arms[j]['arm'])
            eligible=[(x,other['info'][fid]) for fid,x in base['info'].items() if
                       all(x[k]==other['info'][fid][k] for k in ('prompt','output'))]
            rec.update(same_io_new_miss=sum(x['passed'] and not y['passed'] for x,y in eligible),
                       same_io_recovered=sum(not x['passed'] and y['passed'] for x,y in eligible))
            pair_rows.append(rec)
        totals={}
        for group,items in cohorts.items():
            sub=[r for r in arms if r['group']==group];successful=sum(x['passed'] for x in items)
            seconds=sum(e0['seconds'] for e0 in sub)
            tenants=Evidence290.defaultdict(Evidence290.Counter)
            for u in users:
                if u['group']==group:tenants[u['tenant']].update(n=u['n'],passed=u['passed'])
            rates=[x['passed']/x['n'] for x in tenants.values()]
            totals[group]=dict(n=len(items),passed=successful,rate=successful/len(items),goodput=successful/seconds,
                 seconds=seconds,ttft_p99=Evidence290.quant(x['ttft'] for x in items),maxgap_p99=Evidence290.quant(x['maxgap'] for x in items),
                 first_miss=sum(1-x['first'] for x in items),gap_miss=sum(1-x['gap'] for x in items),
                 macro=Evidence290.mean(rates),minimum=min(rates),zero=sum(v==0 for v in rates),
                 **{k:sum(x[k] for x in sub) for k in ('terminal_late','isolated_terminal','ttft_over_1s','protected','guarded_late','after_original_cap')})
        report=dict(schema='online-replay.v1',source=str(folder.relative_to(Evidence290.ROOT)),modes='ABBA' if enabled else 'AAAA',
                 plan=Evidence290.e.PLAN,corpus=Evidence290.e.CORPUS,source_receipt=Evidence290.sha(folder/'source293.json'),loaded_sha256=Evidence290.sha(trial/'loaded.json'),
                 module_hashes=act['modules'],config_hash=Evidence290.sha(folder/'config.json'),retired_to=timeline[-2]['config_sha256'],
                 timestamp_start=start['at'],timestamp_end=timeline[-1]['at'],slo_ms=[120,55],single_gpu=4,weights=False,
                 physical_batches=sum(r['batches'] for r in arms),full_day=False,release=False,performance_claim=False,
                 same_process=True,online_scheduler=True,query_chunk=False,totals=totals,arms=arms,pairs=pair_rows)
        archived=[folder/f for f in ('source293.json','sources293.zip','config.json','settings.json','progress.jsonl','manifest.json')]
        archived+=[trial/f for f in ('loaded.json','imports.jsonl','server.log','config.json','rank.ready','pid')]
        for m in Evidence290.REPEATS:
            archived+=[trial/m/f for f in ('run.json','before.json','after.json','plan.jsonl','events.jsonl')]
            archived+=[trial/(m+'.'+name) for name in ('batch.json','client.json','finish.jsonl','log')]
        Evidence290.require(all(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(folder) for p in archived),'receipt paths')
        inputs={str(p.relative_to(folder)):Evidence290.sha(p) for p in archived}
        if out is not None:
            out.mkdir(exist_ok=True,parents=True)
            pin=out/'receipts.sha256.json'
            if pin.exists():Evidence290.require(Evidence290.rd(pin)==inputs,'sealed experiment drift')
            else:Evidence290.save(pin,inputs)
            report['receipt_sha256']=Evidence290.sha(pin)
            for name,v in [('metrics.csv',arms),('pairs.csv',pair_rows),('tenants.csv',users),('queries.csv',results)]:
                Evidence290.save(out/name,v)
            Evidence290.save(out/'summary.json',report)
        return report



if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--strict',action='store_true',help='fail on drift against the current serving tree')
    a=arg.parse_args()
    value=Evidence290.audit()
    print(json.dumps({key:value[key] for key in ('total','rate','goodput','identity','benefit_claim')}))
    if a.strict and not value['identity']['all_recorded_modules_match_disk']:raise SystemExit(2)

