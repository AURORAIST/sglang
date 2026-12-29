"""One isolated experiment on our idle GPU4. No deploy or long-running loop."""
import argparse,fcntl,os,sys,time,json,socket,signal,subprocess as sp,hashlib,traceback
from pathlib import Path
from controller262 import Controller262
root = Controller262.root
lab = Controller262.lab
b = Controller262.b
gpu = Controller262.gpu
verify = Controller262.verify
get = Controller262.get
wait_free = Controller262.wait_free
start = Controller262.start
ready = Controller262.ready
from real273 import Real273
rd = Real273.rd
sha = Real273.sha
require = Real273.require
save = Real273.save
records = Real273.records
checked_events = Real273.checked_events
index = Real273.index
check_contract = Real273.check_contract
from windows273 import Windows273
PLAN = Windows273.PLAN
CORPUS = Windows273.CORPUS
from preflight276 import Preflight276
protocol = Preflight276.protocol
from report import PlannerGate
identity = PlannerGate.identity
participation = PlannerGate.participation
from proof293 import Proof293
seal_sources = Proof293.freeze
verify_sources = Proof293.check

CONTROLLER=Path(__file__).resolve()
ENTRY_HASH=sha(CONTROLLER)


folder=lab/'results/tail'
initial=lab/'results/chunk271e/resident/config.json'
source_home=Path('/home/lxy/infra/1211/memt-sglang/memledger_lab/results/chunk271e/resident')
resident=folder/'resident' if (folder/'resident/ready.json').is_file() else source_home
plan=lab/'results/pause256/plan'
P=31612
PIN='40f7b73c692288e109a7e55387ca97c8ab56399886eaae068ffd4e90b0ed1633'
class Controller290:
    Controller262 = Controller262
    Preflight276 = Preflight276
    Proof293 = Proof293
    Real273 = Real273
    Windows273 = Windows273
    CONTROLLER = CONTROLLER
    CORPUS = CORPUS
    ENTRY_HASH = ENTRY_HASH
    P = P
    PIN = PIN
    PLAN = PLAN
    Path = Path
    PlannerGate = PlannerGate
    argparse = argparse
    b = b
    check_contract = check_contract
    checked_events = checked_events
    fcntl = fcntl
    folder = folder
    get = get
    gpu = gpu
    hashlib = hashlib
    identity = identity
    index = index
    initial = initial
    json = json
    lab = lab
    os = os
    participation = participation
    plan = plan
    protocol = protocol
    rd = rd
    ready = ready
    records = records
    require = require
    resident = resident
    root = root
    save = save
    seal_sources = seal_sources
    sha = sha
    signal = signal
    socket = socket
    source_home = source_home
    sp = sp
    start = start
    sys = sys
    time = time
    traceback = traceback
    verify = verify
    verify_sources = verify_sources
    wait_free = wait_free

    @staticmethod
    def freeze_sources(d,extra,metadata):
        Controller290.require(Controller290.sha(Controller290.CONTROLLER)==Controller290.ENTRY_HASH,'controller changed after import')
        return Controller290.seal_sources(d,Controller290.CONTROLLER,extra,metadata)


    @staticmethod
    def status(d,name,**extra):
        r=dict(at=Controller290.time.time(),phase=name,**extra)
        with (d/'progress.jsonl').open('a') as f:print(Controller290.json.dumps(r),file=f)
        print(name,extra,flush=True)


    @staticmethod
    def idle(home,pid,rank):
        Controller290.verify(home,pid,rank)
        Controller290.require(not Controller290.get(31599,'stats')['sessions'],'resident in use')
        v=Controller290.get(31599,'vdq')
        if home==Controller290.source_home:
            Controller290.require(set(v)=={'enabled','fair_guard'} and v['fair_guard']['enabled'] and
                    Controller290.sha(home/'config.json')==Controller290.PIN,'unexpected original policy')
        else:
            Controller290.identity({'/memt/vdq':v},dict(evaluation_profile='off',evaluation_base_ms=None,
                                         evaluation_gap_ms=None,mismatch=False))
            Controller290.require(v['service_plan']['objective']=='tail','wrong idle objective')
        Controller290.require(not list((home/'state').iterdir()),'resident has persistent state')
        Controller290.require(b'127.0.0.1' in Controller290.Path('/proc/%d/cmdline'%pid).read_bytes(),'resident not private')
        Controller290.verify(home,pid,rank)



    @staticmethod
    def precheck():
        Controller290.require(not {'verify','time'}.intersection(Controller290.execute.__code__.co_varnames),'controller helper shadowed')
        Controller290.require(__debug__ and Controller290.sha(Controller290.initial)==Controller290.PIN and Controller290.root.name=='memt-sglang' and Controller290.root.parent in (Controller290.Path('/home/lxy/infra/1211'),Controller290.Path('/home/lxy/infra/1211/memt-tail')),
                'unexpected workspace')
        cfg=Controller290.rd(Controller290.initial)
        if Controller290.resident!=Controller290.source_home:
            Controller290.require(Controller290.rd(Controller290.resident/'config.json')==Controller290.idle_config(cfg,Controller290.resident),'isolated resident drift')
        Controller290.require(not Controller290.os.environ.get('MEMT_TENANT_WEIGHTS') and not any(k.startswith('MEMT_') for k in Controller290.os.environ),'unclean environment')
        Controller290.require(cfg['CUDA_VISIBLE_DEVICES']=='4' and cfg['MEMT_PORT']=='31599' and cfg['TP_SIZE']=='1','bad device')
        pid,rank=[int((Controller290.resident/f).read_text()) for f in ('pid','rank0.ready')]
        Controller290.idle(Controller290.resident,pid,rank)
        Controller290.require(Controller290.sha(Controller290.plan/'plan.jsonl')==Controller290.PLAN and Controller290.sha(Controller290.root.parent/'dataset/mixed_trace_15k/corpus.jsonl')==Controller290.CORPUS,'workload drift')
        Controller290.require((Controller290.root.parent/'models/MemT-1.0-Nano/config.json').is_file(),'missing model')
        Controller290.require(Controller290.Path(cfg['MEMT_PYTHON']).is_file() and (Controller290.Path(cfg['MEMT_PYTHON']).parent/'sglang').is_file(),'missing executable')
        Controller290.require((Controller290.b/'observe256/sitecustomize.py').is_file(),'missing restoration entry')
        for k in ('trace263.py','native274.py','wire277.py','client277.py','observe277/sitecustomize.py',Controller290.CONTROLLER.name):
            compile((Controller290.b/k).read_bytes(),k,'exec')
        for k in ('MEMT_VDQ','MEMT_TENANT_WEIGHTS','MEMT_VDQ_OBJECTIVE','MEMT_LAB_277'):
            Controller290.require(k not in cfg,'base has experimental setting '+k)
        Controller290.sp.run([Controller290.sys.executable,str(Controller290.root/'tools/sync_overlay.py'),'check','--target',str(Controller290.root.parent/'sglang-0.5.16')],check=True,timeout=30)
        Controller290.require(hasattr(Controller290.os,'pidfd_open') and hasattr(Controller290.signal,'pidfd_send_signal'),'pidfd required')
        with Controller290.socket.socket() as sock:
            sock.setsockopt(Controller290.socket.SOL_SOCKET, Controller290.socket.SO_REUSEADDR, 1)
            sock.bind(('127.0.0.1',Controller290.P))
            sock.listen(1)  # A live listener is still an error. TIME_WAIT alone is harmless.
        return cfg,pid,rank



    @staticmethod
    def launch_cfg(cfg,trial):
        x={k:v for k,v in cfg.items() if k not in ('MEMT_OBSERVE_256','MEMT_STATE_DIRECTORY')}
        x.update(MEMT_LAB_277=str(trial),MEMT_LAB_RECEIPTS_274='1',MEMT_PORT=str(Controller290.P),
                 PYTHONPATH=str(Controller290.b/'observe277')+':'+str(Controller290.b),MEMT_VDQ='1',MEMT_VDQ_OBJECTIVE='tail',
                 MEMT_VDQ_SLO_PROFILE='off',MEMT_EXPERIMENT_TERMINAL_HANDOFF='1',CHUNKED_PREFILL_SIZE='-1',
                 MEMT_PREFILL_GRAPH='1',MEMT_PREFILL_GRAPH_BS=' '.join(map(str,range(8,129))),
                 MEMT_PREFILL_GRAPH_MAX='128',MEMT_EXPERIMENT_COMMIT_PREFILL_GRAPH='1',MEMT_GRAPH_STATS_INTERVAL='0',
                 MEMT_TAIL_EXECUTION_WINDOW='0')
        return x



    @staticmethod
    def wait_marker(trial,name,proc,timeout=20):
        end=Controller290.time.monotonic()+timeout
        while Controller290.time.monotonic()<end:
            if (trial/name).is_file():return
            Controller290.require(proc.poll() is None,'server exited')
            Controller290.get(Controller290.P,'stats')
            Controller290.time.sleep(.25)
        raise TimeoutError(name)



    @staticmethod
    def stop_owned(proc):
        if proc is None or proc.poll() is not None:return
        # Popen handle belongs only to the isolated server spawned in this process.
        proc.terminate()
        proc.wait(timeout=100)



    @staticmethod
    def idle_config(cfg,home):
        return dict(cfg,MEMT_VDQ='1',MEMT_VDQ_OBJECTIVE='tail',MEMT_VDQ_SLO_PROFILE='off',
                    MEMT_STATE_DIRECTORY=str(home/'state'), MEMT_OBSERVE_256=str(home),
                    PYTHONPATH=str(Controller290.b/'observe256')+':'+str(Controller290.b))



    @staticmethod
    def restore(d,cfg,prior_pid,prior_rank):
        for _ in range(200):
            if not Controller290.gpu():break
            if Controller290.gpu()!=[str(prior_rank)]:break
            Controller290.time.sleep(.25)
        if Controller290.gpu()==[str(prior_rank)] and Controller290.Path('/proc/%d'%prior_pid).exists():
            Controller290.idle(Controller290.resident,prior_pid,prior_rank)
            Controller290.status(d,'original_still_present',pid=prior_pid);return
        Controller290.wait_free()
        target=Controller290.folder/'resident'
        target.mkdir(exist_ok=True)
        (target/'state').mkdir(exist_ok=True)
        Controller290.require(not list((target/'state').iterdir()),'state on isolated resident')
        cfg=Controller290.idle_config(cfg,target)
        if (target/'config.json').exists():
            Controller290.require(Controller290.rd(target/'config.json')==cfg,'unexpected isolated resident settings')
        else:Controller290.save(target/'config.json',cfg)
        with (d/'restore.log').open('x') as f:
            proc=Controller290.sp.Popen(['bash',str(Controller290.lab/'bench/scripts/start_nano.sh'),str(Controller290.root.parent/'models/MemT-1.0-Nano'),
                 '--host','127.0.0.1','--log-level','warning'],cwd=target,env=dict(Controller290.os.environ,**cfg),
                 stdin=Controller290.sp.DEVNULL,stdout=f,stderr=Controller290.sp.STDOUT,start_new_session=True)
        (target/'pid').write_text(str(proc.pid))
        Controller290.status(d,'restoring',pid=proc.pid)
        for _ in range(165):
            Controller290.require(proc.poll() is None,'restore startup failed')
            try:
                rank=int((target/'rank0.ready').read_text())
                if rank!=prior_rank and Controller290.get(31599,'capabilities').get('protocol')=='memt-http-v1':break
            except Exception:pass
            Controller290.time.sleep(1)
        else:raise TimeoutError('restoration readiness')
        rank=Controller290.ready(target,proc,31599,'rank0.ready')
        Controller290.idle(target,proc.pid,rank)
        Controller290.save(target/'ready.json',dict(pid=proc.pid,rank=rank,objective='tail',thresholds=None))
        Controller290.status(d,'restored',pid=proc.pid,rank=rank,config_sha256=Controller290.sha(target/'config.json'),objective='tail')



    @staticmethod
    def execute(d,cfg,old,old_rank,rounds,*,day=False,pressure=False,repair=False,p0_capture=False):
        from evidence277 import Evidence277
        DAY_ROOT = Evidence277.DAY_ROOT
        validate_day = Evidence277.validate_day
        workload = Evidence277.workload
        pin,nq,nc=workload(day)
        input_plan=DAY_ROOT if day else Controller290.plan
        if pressure:
            from pressure_slice import PressureSlice
            TRIAL = PressureSlice.TRIAL
            prepare = PressureSlice.prepare
            Controller290.require(not day,'ambiguous trial')
            input_plan=d/'input'
            selected=prepare(input_plan)
            pin,nq,nc=selected['plan'],selected['counts']['query'],selected['counts']['commit']
            Controller290.require((pin,selected['plan_metadata'])==
                    ('fc7998fba7970b33890eb12182aaf0b14d3fb7e532d776685bc99652a4c70190',
                     '1dee9effdbc03868f9b205bdb67336d77c7c3d310762e884ad34436bedf82eda'),
                    'unregistered pressure input')
        if day:
            from shutil import disk_usage
            validate_day(input_plan)
            Controller290.require(disk_usage(d).free>4*1024**3,'insufficient space for day receipts')
        Controller290.require(rounds==(1 if day else 4),'only a single day baseline or four paired slice arms')
        trial=d/'trial'
        tcfg=Controller290.launch_cfg(cfg,trial)
        from terminal280 import Terminal280
        calibration = Terminal280.calibration
        design=calibration()
        design.update(objective='tail',thresholds=None,trial='retry_slot',handoff_all=True,arms=['A','B','B','A'][:rounds],
                      dataset=Controller290.CORPUS,plan=pin,
                      primary=['arrival_ttft','ttft','maxgap'],summary=['p99','worst_1pct_mean','max'],
                      secondary=['nonterminal_max','terminal_gap','completion','commit','tokens_per_s','worst_tenant'],
                      paired_equal_io=True,claim=False)
        if day:
            design.update(trial='day_baseline',handoff_all=False,paired_equal_io=False,claim=False,
                          retry_slot=False,mode='diagnostic',hours=24,speedup=50,queries=nq,commits=nc,
                          reference='single arm, no performance comparison',plan_metadata=Controller290.sha(input_plan/'plan.json'))
        if pressure:
            design.update(trial=TRIAL,handoff_all=False,terminal_all_off=True,price_change=False,
                          speedup=50,hours=1,queries=nq,commits=nc,slot_retry=[False,True,True,False],
                          plan_metadata=selected['plan_metadata'],selection=selected['selection'],
                          counts=selected['counts'])
        if repair:
            Controller290.require(pressure and not day, 'repair requires the pinned slice')
            reg=Controller290.rd(Controller290.root/'docs/research/tail'/(d.name+'.preregister.json'))
            repeat = 'receive_retry' in reg
            if repeat:
                Controller290.require(reg['receive_retry']==[False,True,True,False], 'invalid receive retry order')
                design['receive_retry']=reg['receive_retry']
            Controller290.require(reg['intervention']=='execution_window' and reg['input']==selected and
                    reg['slot_retry']==[True]*4 and reg['terminal_guard']==reg['compound']==[True]*4 and reg['ingress']==([True]*4 if repeat else [False,True,True,False])
                    and reg['diagnostic_price'] is False, 'unregistered window')
            Controller290.require(reg["numerics"]=="strict" and reg["native_default"] is True and
                    reg["alignment"]==int(tcfg["MEMT_PREFILL_TILE"])==128 and reg["resource_guard"]==[True]*4,"missing startup contract")
            tcfg.update(MEMT_NUMERICS="strict", MEMT_TAIL_EXECUTION_WINDOW="1", MEMT_TAIL_PREPARED_INGRESS="1",
                        MEMT_KV_PRESSURE_ONLY="1", MEMT_INLINE_RETIREMENT="1", MEMT_EXPERIMENT_RETRY_SLOT="1")
            design.update(numerics="strict",native_default=True,alignment=reg["alignment"],resource_guard=reg["resource_guard"],intervention='execution_window',slot_retry=[True]*4,terminal_all_off=False,
                          terminal_guard=reg['terminal_guard'],quanta=reg['quanta'],ingress=reg['ingress'],
                          prereg_sha=Controller290.sha(Controller290.root/'docs/research/tail'/(d.name+'.preregister.json')))
        if p0_capture:
            Controller290.require(pressure and not day, 'P0 evidence requires a short registered slice')
            design['p0_capture'] = True
        Controller290.save(d/'g2_design.json',design)
        tcfg.update(MEMT_LAB_280='terminal',MEMT_LAB_278='receipt')
        if day:tcfg.update(MEMT_LAB_REAL_DAY='1')
        else:tcfg.update(MEMT_LAB_SLOT_TEST='1')
        detail=True
        if detail:
            sources=[Controller290.b/name for name in ('detail278.py','wire277.py','client277.py','native274.py','trace263.py',Controller290.CONTROLLER.name,
                     'observe277/sitecustomize.py','route257.py','shape266.py','evidence277.py')]+[Controller290.lab/'pipeline.py',Controller290.lab/'bench/python/client.py']
            sources.extend([Controller290.lab/'tail.py',Controller290.b/'terminal280.py',Controller290.b/'window278.py',Controller290.b/'ledger265.py',
                            Controller290.b/'observe256/sitecustomize.py',Controller290.b/'probe256.py'])
            sources.append(Controller290.b/'pressure_slice.py')
            for path in sources:compile(path.read_bytes(),str(path),'exec')
            model=Controller290.root.parent/'models/MemT-1.0-Nano'
            index0={f.name:[f.stat().st_size,f.stat().st_mtime_ns] for f in model.glob('*.safetensors')}
            Controller290.require(len(index0)==27,'incomplete model shards')
            source_metadata=dict(
                  model={f.name:Controller290.sha(f) for f in model.iterdir() if f.is_file() and f.suffix in ('.json','.py','.txt','.jinja')},
                  shards_size_mtime=index0,workspace_sha256=(Controller290.sha(Controller290.root.parent/'INITIAL.sha256.json') if Controller290.root.parent.name=='memt-tail'
                      else Controller290.sha(Controller290.root/'manifest.json')), workspace_source=('initial' if Controller290.root.parent.name=='memt-tail' else 'main_overlay'),overlay_manifest=Controller290.sha(Controller290.root/'manifest.json'))
        Controller290.save(d/'settings.json',tcfg)
        (d/'config.json').write_text((d/'settings.json').read_text())
        Controller290.require(not Controller290.protocol(d),'experimental launch protocol mismatch')
        source_pin=Controller290.freeze_sources(d,sources,source_metadata)
        Controller290.status(d,'preflight',pid=old,rank=old_rank,plan=pin,source_sha256=source_pin)
        proc=None;sent=False
        fd=Controller290.os.pidfd_open(old)
        try:
            Controller290.idle(Controller290.resident,old,old_rank)
            Controller290.signal.pidfd_send_signal(fd,Controller290.signal.SIGTERM);sent=True
            Controller290.status(d,'idle_resident_handoff')
            for _ in range(400):
                if not Controller290.Path('/proc/%d'%old_rank).exists() and not Controller290.Path('/proc/%d'%old).exists():break
                Controller290.time.sleep(.15)
            else:raise TimeoutError('idle service not stopped')
            Controller290.wait_free()
            Controller290.verify_sources(d,source_pin)
            proc=Controller290.start(trial,tcfg,'rank.ready')
            Controller290.status(d,'trial_starting',pid=proc.pid)
            rank=Controller290.ready(trial,proc,Controller290.P,'rank.ready')
            Controller290.require(not Controller290.protocol(trial),'unverified trial config')
            info=Controller290.rd(trial/'loaded.json')
            if repair:
                live=info["startup_policy"]
                Controller290.require(info["deterministic"] is True and info["backend"]=="triton" and
                        info["alignment"]==design["alignment"] and live["window"]==design["quanta"] and
                        live["prepared_ingress"] and live["kv_pressure_only"] and live["retry_slot"] and live["handoff"] and live["inline"],
                        "default policy or deterministic inference not active")
            Controller290.verify_sources(d,source_pin,info)
            Controller290.require(rank==info['pid'] and not info['weighted'] and len(info['modules'])==16 and info['objective']=='tail' and info['thresholds'] is None,'active experimental identity')
            for mod,h in info['modules'].items():
                rel=Controller290.Path(*mod.split('.')).with_suffix('.py')
                Controller290.require(Controller290.sha(Controller290.root/'overlay/python'/rel)==h,'runtime import drift '+mod)
            v=Controller290.get(Controller290.P,'vdq');co=dict(evaluation_profile='off',evaluation_base_ms=None,evaluation_gap_ms=None,mismatch=False)
            Controller290.identity({'/memt/vdq':v},co)
            Controller290.status(d,'trial_ready',rank=rank,page=info['page'],objective=v['service_plan']['objective'])
            labels=('guard1_target','guard2_target','guard3_target','guard4_target')[:rounds]
            for label in labels:
                Controller290.verify(trial,proc.pid,rank)
                Controller290.require(not Controller290.get(Controller290.P,'stats')['sessions'],'unexpected activity')
                (trial/'mode').write_text(label)
                Controller290.wait_marker(trial,label+'.started',proc)
                Controller290.status(d,'running',mode=label)
                with (trial/(label+'.log')).open('x') as log:
                    try:
                        Controller290.sp.run([Controller290.sys.executable,'-B',str(Controller290.b/'client277.py'),str(trial),label,str(Controller290.P)]+(['--day'] if day else []),
                               timeout=2700 if day else 330,check=True,
                               stdin=Controller290.sp.DEVNULL,stdout=log,stderr=Controller290.sp.STDOUT)
                    finally:
                        if proc.poll() is None:
                            (trial/(label+'.snapshot')).touch()
                            Controller290.wait_marker(trial,label+'.batch.json',proc,timeout=90 if day else 20)
                Controller290.require(not Controller290.get(Controller290.P,'stats')['sessions'],'session not retired')
                r=Controller290.rd(trial/label/'run.json');Controller290.check_contract(r,pin,Controller290.CORPUS,tail=True)
                Controller290.require(Controller290.sha(trial/label/'plan.jsonl')==pin,'plan identity')
                rows=Controller290.checked_events(trial/label,Controller290.index(Controller290.records(input_plan/'plan.jsonl')),tail=True)
                z=Controller290.rd(trial/(label+'.batch.json'));obs=z['window274']
                if p0_capture:
                    evidence=z.get('p0', {})
                    Controller290.require(evidence.get('capture_intact') is True and evidence.get('decision')
                            and evidence.get('lifecycle') and not any(evidence['dropped'].values()),
                            'incomplete P0 capture; exclude this trial')
                Controller290.require(len(rows)==nq+nc and not z['overflow'] and not obs['overflow'] and obs['search'] and
                        len(z['batches'])==len(obs['batch']),'receipt loss')
                checks=Controller290.participation(Controller290.rd(trial/label/'before.json'),Controller290.rd(trial/label/'after.json'),r['slo_contract'])
                Controller290.require(checks==r['planner_evidence'],'planner receipt')
                Controller290.require(len(Controller290.records(trial/(label+'.finish.jsonl')))==nq,'finish receipt')
                from evidence277 import Evidence277
                receipts = Evidence277.receipts
                from window278 import Window278
                link = Window278.link
                rows,met,bs,pr,heads,pieces,outputs,cmap,choice,c,fs,z=receipts(trial,label,day=day)
                joined=link(rows,c,fs,expected=nq)
                Controller290.require(len(z.get('decisions278',[]))==len(obs['search']) and
                        {v[0] for v in z.get('internal278',[])}==set(cmap),'insufficient detail')
                Controller290.require(all(h[3] is None for row in obs['search'] for h in row[5]),'deadline leaked into planner')
                Controller290.require(index0=={f.name:[f.stat().st_size,f.stat().st_mtime_ns] for f in model.glob('*.safetensors')},'model changed')
                from evidence277 import Evidence277
                valid_controls = Evidence277.valid_controls
                treatment=repair and design["terminal_guard"][labels.index(label)]
                Controller290.require(all(x['success'] and valid_controls(x,treatment)
                            and x['controls'][-1][4] is False for x in fs.values()),'unconfirmed stream')
                obs2=z['handoff280']; items=obs2['terminal']
                holds=[x for x in items if x['yields']]
                Controller290.require(obs2['native'] and len(items)==nq and {x['uid'] for x in items}==joined.keys(),'terminal receipt mismatch')
                Controller290.require(all(x['status'] and x['fence'] and x['terminal']<=x['fence']<=x['status']
                            and x['expires']==x['terminal']+4000000 and x['status_expires']==x['fence']+4000000
                            and x['yields']==x['fence_yields']+x['status_yields'] for x in items),'native confirmation mismatch')
                Controller290.require(obs2['treatment']==(treatment or (not day and not pressure)) and (treatment or not pressure or not holds) and z['retry_slot']['enabled']==(repair or label in labels[1:3]),'unexpected intervention')
                def retries(stamp):
                    return Controller290.rd(trial/label/(stamp+'.json'))['/memt/vdq']['service_plan']['counters'].get('retry_slot_conflict',0)
                n=retries('after')-retries('before')
                Controller290.require(n==(len(z['retry_slot']['conflicts']) if z['retry_slot']['enabled'] else 0),'slot accounting')
                Controller290.status(d,'slot_observed',mode=label, enabled=z['retry_slot']['enabled'], conflicts=len(z['retry_slot']['conflicts']), retries=n)
                Controller290.require(all(x['terminal']<=x['first_yield']<=x['last_yield']<min(x['status'],x['status_expires'])
                            for x in holds),'yield outside confirmation window')
                Controller290.require(Controller290.rd(trial/label/'summary.json')['rows'][0]['valid_queries']==len(joined),'report denominator mismatch')
                Controller290.status(d,'terminal_guard',active=obs2['treatment'],terminals=len(items),protected=len(holds),
                       ttft=met['ttft_p99_ms'],arrival_ttft=met['arrival_ttft_p99_ms'],maxgap=met['maxgap_p99_ms'])
                Controller290.verify_sources(d,source_pin,Controller290.rd(trial/'loaded.json'))
                Controller290.status(d,'recorded',mode=label,decisions=len(obs['search']),batches=len(obs['batch']),
                       delta=checks['observed_delta'],seconds=r['seconds'])
            Controller290.verify_sources(d,source_pin,Controller290.rd(trial/'loaded.json'))
            Controller290.status(d,'measurement_complete',source_sha256=source_pin)
        finally:
            Controller290.os.close(fd)
            if sent:
                try:Controller290.stop_owned(proc)
                finally:Controller290.restore(d,cfg,old,old_rank)



    @staticmethod
    def main():
        a=Controller290.argparse.ArgumentParser()
        mode=a.add_mutually_exclusive_group()
        mode.add_argument('--run',help='unique label in results/tail')
        mode.add_argument('--day',help='one complete real TP1 baseline, both interventions disabled')
        mode.add_argument('--pressure',help='single-switch ABBA on frozen full-day slice')
        mode.add_argument('--repair',help='paired native window and correlated retirement, retry held on')
        a.add_argument('--p0-capture',action='store_true',help='record bounded decision and lifecycle receipts on all slice arms')
        args=a.parse_args()
        if args.p0_capture and args.pressure is None and args.repair is None:
            a.error('--p0-capture requires --pressure or --repair')
        repair=args.repair is not None
        if repair:args.pressure=args.repair
        day=args.day is not None
        pressure=args.pressure is not None
        args.run=args.day if day else args.pressure if pressure else args.run
        if args.run is not None and (not args.run.isalnum() or len(args.run)>32 or args.run in ('history','resident')):
            a.error('invalid run name')
        Controller290.folder.mkdir(exist_ok=True)
        shared=Controller290.source_home.parents[1]/'joint290/owner.lock'
        with shared.open('r') as original, (Controller290.folder/'owner.lock').open('a') as f:
            Controller290.fcntl.flock(original,Controller290.fcntl.LOCK_EX|Controller290.fcntl.LOCK_NB)
            Controller290.fcntl.flock(f,Controller290.fcntl.LOCK_EX|Controller290.fcntl.LOCK_NB)
            cfg,pid,rank=Controller290.precheck()
            print('ready for isolated run',pid,rank,flush=True)
            if args.run:
                d=Controller290.folder/args.run;d.mkdir()
                (d/'controller.pid').write_text(str(Controller290.os.getpid()))
                try:Controller290.execute(d,cfg,pid,rank,1 if day else 4,day=day,pressure=pressure,repair=repair,p0_capture=args.p0_capture)
                except BaseException as e:
                    Controller290.status(d,'failure',error=type(e).__name__,detail=str(e)[:360]);raise
                Controller290.status(d,'finished')

if __name__=='__main__':Controller290.main()
