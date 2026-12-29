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

resident=lab/'results/chunk271e/resident'
folder=lab/'results/joint277'
plan=lab/'results/pause256/plan'
P=31612
PIN='40f7b73c692288e109a7e55387ca97c8ab56399886eaae068ffd4e90b0ed1633'
class Controller277:
    Controller262 = Controller262
    Preflight276 = Preflight276
    Real273 = Real273
    Windows273 = Windows273
    CORPUS = CORPUS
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
    sha = sha
    signal = signal
    socket = socket
    sp = sp
    start = start
    sys = sys
    time = time
    traceback = traceback
    verify = verify
    wait_free = wait_free

    @staticmethod
    def status(d,name,**extra):
        r=dict(at=Controller277.time.time(),phase=name,**extra)
        with (d/'progress.jsonl').open('a') as f:print(Controller277.json.dumps(r),file=f)
        print(name,extra,flush=True)


    @staticmethod
    def idle(home,pid,rank):
        Controller277.verify(home,pid,rank)
        Controller277.require(not Controller277.get(31599,'stats')['sessions'],'resident in use')
        v=Controller277.get(31599,'vdq')
        Controller277.require(set(v)=={'enabled','fair_guard'} and v['fair_guard']['enabled'] and
                (v['fair_guard']['ttft_ms'],v['fair_guard']['gap_ms'])==(120,55),'unexpected original policy')
        Controller277.require(not list((home/'state').iterdir()),'resident has persistent state')
        Controller277.require(b'127.0.0.1' in Controller277.Path('/proc/%d/cmdline'%pid).read_bytes(),'resident not private')
        Controller277.verify(home,pid,rank)



    @staticmethod
    def precheck():
        Controller277.require(not {'verify','time'}.intersection(Controller277.execute.__code__.co_varnames),'controller helper shadowed')
        Controller277.require(__debug__ and Controller277.sha(Controller277.resident/'config.json')==Controller277.PIN,'resident configuration mismatch')
        cfg=Controller277.rd(Controller277.resident/'config.json')
        Controller277.require(not Controller277.os.environ.get('MEMT_TENANT_WEIGHTS') and not any(k.startswith('MEMT_') for k in Controller277.os.environ),'unclean environment')
        Controller277.require(cfg['CUDA_VISIBLE_DEVICES']=='4' and cfg['MEMT_PORT']=='31599' and cfg['TP_SIZE']=='1','bad device')
        pid,rank=[int((Controller277.resident/f).read_text()) for f in ('pid','rank0.ready')]
        Controller277.idle(Controller277.resident,pid,rank)
        Controller277.require(Controller277.sha(Controller277.plan/'plan.jsonl')==Controller277.PLAN and Controller277.sha(Controller277.root.parent/'dataset/mixed_trace_15k/corpus.jsonl')==Controller277.CORPUS,'workload drift')
        Controller277.require((Controller277.root.parent/'models/MemT-1.0-Nano/config.json').is_file(),'missing model')
        Controller277.require(Controller277.Path(cfg['MEMT_PYTHON']).is_file() and (Controller277.Path(cfg['MEMT_PYTHON']).parent/'sglang').is_file(),'missing executable')
        Controller277.require((Controller277.b/'observe256/sitecustomize.py').is_file(),'missing restoration entry')
        for k in ('trace263.py','native274.py','wire277.py','client277.py','observe277/sitecustomize.py','controller277.py'):
            compile((Controller277.b/k).read_bytes(),k,'exec')
        for k in ('MEMT_VDQ','MEMT_TENANT_WEIGHTS','MEMT_VDQ_OBJECTIVE','MEMT_LAB_277'):
            Controller277.require(k not in cfg,'base has experimental setting '+k)
        Controller277.sp.run([Controller277.sys.executable,str(Controller277.root/'tools/sync_overlay.py'),'check','--target',str(Controller277.root.parent/'sglang-0.5.16')],check=True,timeout=30)
        Controller277.require(hasattr(Controller277.os,'pidfd_open') and hasattr(Controller277.signal,'pidfd_send_signal'),'pidfd required')
        with Controller277.socket.socket() as sock:sock.bind(('127.0.0.1',Controller277.P))
        return cfg,pid,rank



    @staticmethod
    def launch_cfg(cfg,trial):
        x={k:v for k,v in cfg.items() if k not in ('MEMT_OBSERVE_256','MEMT_STATE_DIRECTORY')}
        x.update(MEMT_LAB_277=str(trial),MEMT_LAB_RECEIPTS_274='1',MEMT_PORT=str(Controller277.P),
                 PYTHONPATH=str(Controller277.b/'observe277')+':'+str(Controller277.b),MEMT_VDQ='1',MEMT_VDQ_OBJECTIVE='slack_fit',
                 MEMT_VDQ_SLO_PROFILE='fixed',MEMT_VDQ_TTFT_MS='120',MEMT_VDQ_GAP_MS='55',CHUNKED_PREFILL_SIZE='-1',
                 MEMT_PREFILL_GRAPH='1',MEMT_PREFILL_GRAPH_BS=' '.join(map(str,range(8,129))),
                 MEMT_PREFILL_GRAPH_MAX='128',MEMT_EXPERIMENT_COMMIT_PREFILL_GRAPH='1',MEMT_GRAPH_STATS_INTERVAL='0')
        return x



    @staticmethod
    def wait_marker(trial,name,proc,timeout=20):
        end=Controller277.time.monotonic()+timeout
        while Controller277.time.monotonic()<end:
            if (trial/name).is_file():return
            Controller277.require(proc.poll() is None,'server exited')
            Controller277.get(Controller277.P,'stats')
            Controller277.time.sleep(.25)
        raise TimeoutError(name)



    @staticmethod
    def stop_owned(proc):
        if proc is None or proc.poll() is not None:return
        # Popen handle belongs only to the isolated server spawned in this process.
        proc.terminate()
        proc.wait(timeout=100)



    @staticmethod
    def restore(d,cfg,prior_pid,prior_rank):
        for _ in range(200):
            if not Controller277.gpu():break
            if Controller277.gpu()!=[str(prior_rank)]:break
            Controller277.time.sleep(.25)
        if Controller277.gpu()==[str(prior_rank)] and Controller277.Path('/proc/%d'%prior_pid).exists():
            Controller277.idle(Controller277.resident,prior_pid,prior_rank)
            Controller277.status(d,'original_still_present',pid=prior_pid);return
        Controller277.wait_free()
        Controller277.require(Controller277.sha(Controller277.resident/'config.json')==Controller277.PIN and Controller277.rd(Controller277.resident/'config.json')==cfg,'restore config changed')
        with (d/'restore.log').open('x') as f:
            proc=Controller277.sp.Popen(['bash',str(Controller277.lab/'bench/scripts/start_nano.sh'),str(Controller277.root.parent/'models/MemT-1.0-Nano'),
                 '--host','127.0.0.1','--log-level','warning'],cwd=Controller277.resident,env=dict(Controller277.os.environ,**cfg),
                 stdin=Controller277.sp.DEVNULL,stdout=f,stderr=Controller277.sp.STDOUT,start_new_session=True)
        (Controller277.resident/'pid').write_text(str(proc.pid))
        Controller277.status(d,'restoring',pid=proc.pid)
        for _ in range(165):
            Controller277.require(proc.poll() is None,'restore startup failed')
            try:
                rank=int((Controller277.resident/'rank0.ready').read_text())
                if rank!=prior_rank and Controller277.get(31599,'capabilities').get('protocol')=='memt-http-v1':break
            except Exception:pass
            Controller277.time.sleep(1)
        else:raise TimeoutError('restoration readiness')
        rank=Controller277.ready(Controller277.resident,proc,31599,'rank0.ready')
        Controller277.idle(Controller277.resident,proc.pid,rank)
        Controller277.status(d,'restored',pid=proc.pid,rank=rank,config_sha256=Controller277.PIN)



    @staticmethod
    def execute(d,cfg,old,old_rank,rounds,detail=False,handoff=False,arrival=False,observe_begin=False,preview=False):
        trial=d/'trial'
        tcfg=Controller277.launch_cfg(cfg,trial)
        if handoff:
            from terminal280 import Terminal280
            calibration = Terminal280.calibration
            from evidence277 import Evidence277
            audit = Evidence277.audit
            validated=audit('b',None)
            Controller277.require(all(a['warnings_Q']==a['warnings_C']==0 for a in validated['arms']),'unresolved routing issue')
            Controller277.save(d/'g2_design.json',calibration())
            tcfg['MEMT_LAB_280']='terminal'
        if arrival:
            from joint_gate280 import JointGate280
            verify_pins = JointGate280.verify
            SPEC = JointGate280.SPEC
            Controller277.require(detail and handoff and verify_pins(Controller277.rd(SPEC/'joint_pins.json')),'missing trial evidence')
            Controller277.require(Controller277.time.get_clock_info('perf_counter').implementation==Controller277.time.get_clock_info('monotonic').implementation,
                    'service/benchmark clocks')
            tcfg['MEMT_LAB_281']='arrival'
            Controller277.save(d/'clock281.json',dict(order=['A','B','B','A'],earlier=['guard2_target','guard3_target'],
              anchor_A='worker_prepared',anchor_B='trusted_service_pre_recovery',client_observation_only=True,
              handoff_all=True,terminal_cap_ms=4,objective='slack_fit',fixed=[120,55],plan=Controller277.PLAN,corpus=Controller277.CORPUS,
              report=['end-to-end TTFT and gap','paired flips','per tenant','commit','working-set and output identity'],
              decisive='no claim without correctness, repeatability, no bottleneck transfer, and full-day gates'))
        if observe_begin:
            from observe283 import Observe283
            dry_attach = Observe283.dry_attach
            Controller277.require(arrival and detail and handoff and dry_attach(),'begin observation preconditions')
            Controller277.save(d/'observe283.json',dict(attempts='begin and publish',read_original_body=True,timer='original asyncio.sleep',
                admission_change=False,no_new_policy=True,aggregate_crosscheck=True))
        if preview:
            Controller277.require(observe_begin and arrival and d.name=='g' and rounds==2,'preview requires two fixed real diagnostic arms')
            from attempt284 import Attempt284
            pinned = Attempt284.pinned
            Controller277.require(len(pinned())==41,'prior run incomplete')
            Controller277.save(d/'preview286.json',dict(instrument_only=True,query_cap=None,no_reservation=True,
                 order=['guard1_target','guard2_target'],verify_after_actual_add=True,
                 target='early lengths, session version and lookup support',claim=False))
        if detail:
            from evidence277 import Evidence277
            audit = Evidence277.audit
            checked=audit('a',None)
            Controller277.require(len(checked['arms'])==2 and checked['observed'],'missing replicated calibration')
            tcfg['MEMT_LAB_278']='receipt'
            sources=[Controller277.b/name for name in ('detail278.py','wire277.py','client277.py','native274.py','trace263.py','controller277.py',
                     'observe277/sitecustomize.py','route257.py','shape266.py','evidence277.py')]+[Controller277.lab/'pipeline.py',Controller277.lab/'bench/python/client.py']
            if preview:sources.append(Controller277.b/'preview286.py')
            if observe_begin:sources.append(Controller277.b/'observe283.py')
            if handoff:sources.append(Controller277.b/'terminal280.py')
            if arrival:sources.extend([Controller277.b/'arrival281.py',Controller277.b/'verify281.py',Controller277.lab/'bench/python/runner.py',Controller277.lab/'bench/python/workload.py'])
            for path in sources:compile(path.read_bytes(),str(path),'exec')
            model=Controller277.root.parent/'models/MemT-1.0-Nano'
            index0={f.name:[f.stat().st_size,f.stat().st_mtime_ns] for f in model.glob('*.safetensors')}
            Controller277.require(len(index0)==27,'incomplete model shards')
            Controller277.save(d/'manifest.json',dict(sources={str(f.relative_to(Controller277.root)):Controller277.sha(f) for f in sources},
                  model={f.name:Controller277.sha(f) for f in model.iterdir() if f.is_file() and f.suffix in ('.json','.py','.txt','.jinja')},
                  shards_size_mtime=index0,derived_from=checked['source_sha256']))
        Controller277.save(d/'settings.json',tcfg)
        (d/'config.json').write_text((d/'settings.json').read_text())
        Controller277.require(not Controller277.protocol(d),'experimental launch protocol mismatch')
        Controller277.status(d,'preflight',pid=old,rank=old_rank,plan=Controller277.PLAN)
        proc=None;sent=False
        fd=Controller277.os.pidfd_open(old)
        try:
            Controller277.idle(Controller277.resident,old,old_rank)
            Controller277.signal.pidfd_send_signal(fd,Controller277.signal.SIGTERM);sent=True
            Controller277.status(d,'idle_resident_handoff')
            for _ in range(400):
                if not Controller277.Path('/proc/%d'%old_rank).exists() and not Controller277.Path('/proc/%d'%old).exists():break
                Controller277.time.sleep(.15)
            else:raise TimeoutError('idle service not stopped')
            Controller277.wait_free()
            proc=Controller277.start(trial,tcfg,'rank.ready')
            Controller277.status(d,'trial_starting',pid=proc.pid)
            rank=Controller277.ready(trial,proc,Controller277.P,'rank.ready')
            Controller277.require(not Controller277.protocol(trial),'unverified trial config')
            info=Controller277.rd(trial/'loaded.json')
            Controller277.require(rank==info['pid'] and not info['weighted'] and len(info['modules'])==15,'active experimental identity')
            for mod,h in info['modules'].items():
                rel=Controller277.Path(*mod.split('.')).with_suffix('.py')
                Controller277.require(Controller277.sha(Controller277.root/'overlay/python'/rel)==h,'runtime import drift '+mod)
            v=Controller277.get(Controller277.P,'vdq');co=dict(evaluation_profile='fixed',evaluation_base_ms=120,evaluation_gap_ms=55,mismatch=False)
            Controller277.identity({'/memt/vdq':v},co)
            Controller277.status(d,'trial_ready',rank=rank,page=info['page'],objective=v['service_plan']['objective'])
            labels=('guard1_target','guard2_target','guard3_target','guard4_target') if handoff else ('guard1_target','guard4_target')[:rounds]
            if preview:labels=labels[:2]
            for label in labels:
                Controller277.verify(trial,proc.pid,rank)
                Controller277.require(not Controller277.get(Controller277.P,'stats')['sessions'],'unexpected activity')
                (trial/'mode').write_text(label)
                Controller277.wait_marker(trial,label+'.started',proc)
                Controller277.status(d,'running',mode=label)
                with (trial/(label+'.log')).open('x') as log:
                    try:
                        Controller277.sp.run([Controller277.sys.executable,'-B',str(Controller277.b/'client277.py'),str(trial),label,str(Controller277.P)],timeout=330,check=True,
                               stdin=Controller277.sp.DEVNULL,stdout=log,stderr=Controller277.sp.STDOUT)
                    finally:
                        if proc.poll() is None:
                            (trial/(label+'.snapshot')).touch()
                            Controller277.wait_marker(trial,label+'.batch.json',proc)
                Controller277.require(not Controller277.get(Controller277.P,'stats')['sessions'],'session not retired')
                r=Controller277.rd(trial/label/'run.json');Controller277.check_contract(r,Controller277.PLAN,Controller277.CORPUS)
                Controller277.require(Controller277.sha(trial/label/'plan.jsonl')==Controller277.PLAN,'plan identity')
                rows=Controller277.checked_events(trial/label,Controller277.index(Controller277.records(Controller277.plan/'plan.jsonl')))
                z=Controller277.rd(trial/(label+'.batch.json'));obs=z['window274']
                Controller277.require(len(rows)==228 and not z['overflow'] and not obs['overflow'] and obs['search'] and
                        len(z['batches'])==len(obs['batch']),'receipt loss')
                checks=Controller277.participation(Controller277.rd(trial/label/'before.json'),Controller277.rd(trial/label/'after.json'),r['slo_contract'])
                Controller277.require(checks==r['planner_evidence'],'planner receipt')
                Controller277.require(len(Controller277.records(trial/(label+'.finish.jsonl')))==164,'finish receipt')
                if detail:
                    from evidence277 import Evidence277
                    analyze = Evidence277.analyze
                    detail_check=analyze(trial,label)
                    Controller277.require(len(z.get('decisions278',[]))==len(obs['search']) and
                            {v[0] for v in z.get('internal278',[])}==detail_check['cids'] and
                            all(x.get('controls') for x in Controller277.records(trial/(label+'.finish.jsonl'))),'insufficient detail')
                    Controller277.require(all(Controller277.sha(Controller277.root/k)==v for k,v in Controller277.rd(d/'manifest.json')['sources'].items()),'lab code changed')
                    Controller277.require(index0=={f.name:[f.stat().st_size,f.stat().st_mtime_ns] for f in model.glob('*.safetensors')},'model changed')
                if handoff:
                    obs2=z['handoff280']
                    items=obs2['terminal']
                    holds=[x for x in items if x['yields']]
                    Controller277.require(len(items)>=150 and len(items)==len({x['uid'] for x in items}),'terminal receipt mismatch')
                    Controller277.require(all(x['status'] and x['fence'] and x['fence']<=x['status'] for x in items),'terminal status not observed')
                    Controller277.require(bool(holds)==obs2['treatment']==(arrival or label in labels[1:3]),'treatment not observed')
                    Controller277.require(all(x['terminal']<=x['first_yield']<=x['last_yield']<x['expires']<=x['terminal']+4000000 for x in holds),'yield outside budget')
                    Controller277.status(d,'terminal_guard',active=obs2['treatment'],terminals=len(items),protected=len(holds))
                if arrival:
                    from verify281 import Verify281
                    observe = Verify281.observe
                    a,data=observe(trial,label,early=label in labels[1:3])
                    Controller277.require(a['official_callback_flip']==0 and a['strict']==detail_check['metrics']['passed'],'first measurement clock mismatch')
                    if label==labels[0]:
                        Controller277.require(a['late_but_local_ok']>0,'clock gap not observed on this baseline')
                    Controller277.status(d,'clock_evidence',arm=a['arm'],n=a['n'],strict=a['strict'],prep_p99=a['pre_worker_p99'],
                           wait_p99=a['control_wait_p99'],local_optimism=a['late_but_local_ok'])
                if observe_begin:
                    from observe283 import Observe283
                    check_live = Observe283.check_live
                    Controller277.status(d,'begin_receipts',arm=label,**check_live(trial,label))
                if preview:
                    Controller277.require(len(z.get('preview286',[]))==len(obs['search']) and 'preview_failure286' not in z,
                         'incomplete preview')
                    info286=z['preview_info286']
                    Controller277.require(info286['radix_off'] and info286['page_size']==1 and not info286['forced_miss'],
                         'native prefix path mismatch')
                    Controller277.status(d,'preview',arm=label,searches=len(z['preview286']),tree=info286['tree'],
                         available=info286['supported'],session=info286['session'])
                Controller277.status(d,'recorded',mode=label,decisions=len(obs['search']),batches=len(obs['batch']),
                       delta=checks['observed_delta'],seconds=r['seconds'])
            Controller277.status(d,'measurement_complete')
        finally:
            Controller277.os.close(fd)
            if sent:
                try:Controller277.stop_owned(proc)
                finally:Controller277.restore(d,cfg,old,old_rank)



    @staticmethod
    def main():
        a=Controller277.argparse.ArgumentParser()
        a.add_argument('--run',choices=['a','b','c','d','e','f','g'])
        a.add_argument('--rounds',type=int,choices=[1,2],default=2)
        a.add_argument('--detail',action='store_true',help='G2 only, record scheduler receipt and terminal control timing')
        a.add_argument('--handoff',action='store_true',help='G2 terminal receipt trial, isolate ABBA, no Query splitting')
        a.add_argument('--arrival',action='store_true',help='G2 real-clock ABBA with the same terminal handoff in all arms')
        a.add_argument('--observe-begin',action='store_true',help='collect original client 429 and actual sleep clocks for all four arms')
        a.add_argument('--preview',action='store_true',help='G2 read-only pre-selection lengths on two real arms')
        args=a.parse_args()
        if ((args.run in ('f','g'))!=args.observe_begin or (args.observe_begin and not args.arrival)
                or (args.run=='g')!=args.preview):
            a.error('run f/g requires --arrival --observe-begin, only g also requires --preview')
        Controller277.folder.mkdir(exist_ok=True)
        with (Controller277.folder/'owner.lock').open('a') as f:
            Controller277.fcntl.flock(f,Controller277.fcntl.LOCK_EX|Controller277.fcntl.LOCK_NB)
            cfg,pid,rank=Controller277.precheck()
            print('ready for isolated run',pid,rank,flush=True)
            if args.run:
                d=Controller277.folder/args.run;d.mkdir()
                (d/'controller.pid').write_text(str(Controller277.os.getpid()))
                try:Controller277.execute(d,cfg,pid,rank,args.rounds,args.detail or args.handoff or args.arrival,args.handoff or args.arrival,args.arrival,args.observe_begin,args.preview)
                except BaseException as e:
                    Controller277.status(d,'failure',error=type(e).__name__,detail=str(e)[:360]);raise
                Controller277.status(d,'finished')

if __name__=='__main__':Controller277.main()
