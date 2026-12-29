"""Verified one-card experiment. Both arms use one captured model, same allocations and chain."""
import subprocess as sp,os,sys,json,signal,time,hashlib,socket,fcntl
from controller262 import Controller262
root = Controller262.root
lab = Controller262.lab
b = Controller262.b
get = Controller262.get
verify = Controller262.verify
wait_free = Controller262.wait_free
start = Controller262.start
ready = Controller262.ready
Path = Controller262.Path
from trace263 import Trace263
MODES = Trace263.MODES
CHECK = Trace263.CHECK
verify_states = Trace263.verify_states
Counter = Trace263.Counter
prior=lab/'results/exact264/resident'
d=lab/'results/exact264/checked'
port=31608
class Controller264:
    Controller262 = Controller262
    Trace263 = Trace263
    CHECK = CHECK
    Counter = Counter
    MODES = MODES
    Path = Path
    b = b
    d = d
    fcntl = fcntl
    get = get
    hashlib = hashlib
    json = json
    lab = lab
    os = os
    port = port
    prior = prior
    ready = ready
    root = root
    signal = signal
    socket = socket
    sp = sp
    start = start
    sys = sys
    time = time
    verify = verify
    verify_states = verify_states
    wait_free = wait_free

    @staticmethod
    def wait(trial,label,ext):
        for i in range(150):
            if (trial/(label+ext)).is_file():return
            if i%10==0:Controller264.get(Controller264.port,'stats')
            Controller264.time.sleep(.1)
        raise TimeoutError(label+ext)


    @staticmethod
    def proof(trial,proc,rank):
        samples=[];qs=[]
        for label in Controller264.CHECK:
            Controller264.verify(trial,proc.pid,rank)
            assert not Controller264.get(Controller264.port,'stats')['sessions']
            (trial/'mode').write_text(label)
            Controller264.wait(trial,label,'.started')
            target=trial/(label+'.fixture.json')
            print('start fixture',label,flush=True)
            Controller264.sp.run([Controller264.sys.executable,'-B',str(Controller264.b/'probe264.py'),str(Controller264.port),str(target)],check=True,timeout=240,stdin=Controller264.sp.DEVNULL)
            assert not Controller264.get(Controller264.port,'stats')['sessions']
            Controller264.time.sleep(.4)
            (trial/(label+'.snapshot')).touch()
            Controller264.wait(trial,label,'.batch.json')
            z=Controller264.json.loads((trial/(label+'.batch.json')).read_text())
            samples.append(z);qs.append(Controller264.json.loads(target.read_text()))
            print('fixture',label,len(z['states']),Controller264.Counter(p['roles'] for p in z['profile'] if p['gear']),flush=True)
        delta=Controller264.verify_states(*samples)
        diffs=[i for i,(x,y) in enumerate(zip(*qs,strict=True)) if x!=y]
        assert len(qs[0])==147 and len(samples[0]['states'])==90
        ptr=Controller264.lab/'results/scope263/trial/guard1_target/events.jsonl'
        src=[Controller264.json.loads(l) for l in ptr.read_text().splitlines()]
        prior=Controller264.Counter((r['payload_sha256'],r['published_version'],r['prefills']) for r in src if r['op']=='commit')
        for sample in qs:
            assert Controller264.Counter((r['payload'],r['version'],r['segments']) for r in sample if r.get('payload'))==prior
        for p in samples[1]['profile']:
            if p['gear']:
                assert p['roles'] in ('Q','C') and p['gear']==samples[1]['batches'][p['i']][9]
                if p['roles']=='C':assert p['gear']==128
        assert not any(p['gear'] for p in samples[0]['profile'])
        hits=[p for p in samples[1]['profile'] if p['gear'] and p['roles']=='C']
        assert any(p['gear'] and p['roles']=='Q' for p in samples[1]['profile'])
        info=dict(state_differences=delta,output_differences=diffs,commit_hits=len(hits),checked=len(qs[0]))
        (trial/'proof.json').write_text(Controller264.json.dumps(info));print('proof',info,flush=True)
        assert not delta and len(hits)>=350, 'insufficient identical write evidence'
        assert all(s[0]==10 and s[1]==41943040 for s in samples[1]['states'])
        if not diffs:
            (trial/'query.ok').touch()
        else:
            print('query graph disabled, output differs in exact isolation',flush=True)
        (trial/'write.ok').touch()

    @staticmethod
    def run():
        cfg=Controller264.json.loads((Controller264.prior/'config.json').read_text())
        assert cfg['MEMT_PORT']=='31599' and cfg['CUDA_VISIBLE_DEVICES']=='4' and cfg['TP_SIZE']=='1'
        prior_pid=int((Controller264.prior/'pid').read_text()); prior_rank=int((Controller264.prior/'rank0.ready').read_text())
        assert (prior_pid,prior_rank)==tuple(map(int,(Controller264.d/'authorized_pids').read_text().split()))
        assert 'restored memt-http-v1' in (Controller264.prior.parent/'controller-2.log').read_text()
        assert all((Controller264.lab/'results/scope263/trial'/(m+'.warnings')).read_text()=='0' for m in Controller264.MODES)
        assert (Controller264.b/'observe264/sitecustomize.py').is_file()
        assert (Controller264.d/'cpu.ok').exists()
        assert Controller264.hashlib.sha256((Controller264.lab/'results/pause256/plan/plan.jsonl').read_bytes()).hexdigest()=='cf341e61b242d0db3d21309594b926db3fa1c80378bb9b3a813434c737651f05'
        with Controller264.socket.socket() as s:s.bind(('127.0.0.1',Controller264.port))
        trial=Controller264.d/'trial';resident=Controller264.d/'resident'
        assert not trial.exists() and not resident.exists()
        Controller264.verify(Controller264.prior,prior_pid,prior_rank)
        assert not Controller264.get(31599,'stats')['sessions']
        tcfg=dict(cfg,MEMT_PORT=str(Controller264.port),MEMT_TRACE264=str(trial),PYTHONPATH=str(Controller264.b/'observe264')+':'+str(Controller264.b))
        tcfg.pop('MEMT_OBSERVE_256',None)
        tcfg.update(MEMT_PREFILL_GRAPH='1',MEMT_PREFILL_GRAPH_BS=' '.join(map(str,[*range(8,65),128])),MEMT_PREFILL_GRAPH_MAX='128',
                    MEMT_EXPERIMENT_COMMIT_PREFILL_GRAPH='1',MEMT_GRAPH_STATS_INTERVAL='0')
        Controller264.verify(Controller264.prior,prior_pid,prior_rank)
        assert not Controller264.get(31599,'stats')['sessions']
        proc=None
        Controller264.os.kill(prior_pid,Controller264.signal.SIGTERM)
        print('stopping idle resident %s on 4' % prior_pid,flush=True)
        try:
            for _ in range(75):
                if not Controller264.Path('/proc/%s'%prior_rank).exists() and not Controller264.Path('/proc/%s'%prior_pid).exists():break
                Controller264.time.sleep(.5)
            assert not Controller264.Path('/proc/%s'%prior_rank).exists() and not Controller264.Path('/proc/%s'%prior_pid).exists()
            Controller264.wait_free()
            proc=Controller264.start(trial,tcfg,'rank.ready')
            rank=Controller264.ready(trial,proc,Controller264.port,'rank.ready')
            assert int((trial/'batch.ready').read_text())==rank
            Controller264.proof(trial,proc,rank)
            for label in Controller264.MODES:
                Controller264.verify(trial,proc.pid,rank)
                assert not Controller264.get(Controller264.port,'stats')['sessions']
                (trial/'mode').write_text(label)
                for _ in range(60):
                    if (trial/(label+'.started')).exists():break
                    if _%10==0:Controller264.get(Controller264.port,'stats')
                    Controller264.time.sleep(.1)
                assert (trial/(label+'.started')).exists()
                z=(trial/'server.log').stat().st_size
                print('begin',Controller264.time.time(),label,flush=True)
                with (trial/(label+'.log')).open('x') as f:
                    r=Controller264.sp.run([Controller264.sys.executable,'-B',str(Controller264.b/'client264.py'),str(trial),label],stdin=Controller264.sp.DEVNULL,stdout=f,stderr=Controller264.sp.STDOUT,timeout=265)
                if r.returncode:raise RuntimeError(label+' failed')
                Controller264.time.sleep(.5)
                with (trial/'server.log').open('rb') as f:
                    f.seek(z);warnings=sum(b'but the state was deleted' in l for l in f)
                fen=Controller264.json.loads((trial/(label+'.fences.json')).read_text())
                client=Controller264.json.loads((trial/(label+'.client.json')).read_text())
                assert len(fen)==len(client['records'])==len(client['release'])==164
                assert all(v['trace'] is not None for v in fen.values())
                assert len(Controller264.get(Controller264.port,'stats')['sessions'])==0
                ret=Controller264.json.loads((trial/(label+'.retire.json')).read_text())
                assert set(ret)==set(fen)==set(client['release'])==set(client['records'])
                assert all(v[3] and len(v[2])==1 and v[2][0][2] for v in ret.values())
                assert warnings==0
                rows=[Controller264.json.loads(l) for l in (trial/label/'events.jsonl').read_text().splitlines()]
                assert len(rows)==228 and all(z['ok'] for z in rows)
                assert sum(z['op']=='commit' for z in rows)==64
                print('retire',label,'guard hits',sum(v[2][0][2][4] for v in ret.values()),'over80',sum((v[1]-v[0])>80e6 for v in ret.values()),flush=True)
                assert set(client['times'])==set(fen)
                assert all(len(client['times'][k])==r[2] and client['times'][k][-2:]==r[:2] for k,r in client['records'].items())
                (trial/(label+'.snapshot')).touch()
                for _ in range(120):
                    if (trial/(label+'.batch.json')).exists():break
                    # Wake inactive schedulers through the normal, read-only control path.
                    if _%10==0:Controller264.get(Controller264.port,'stats')
                    Controller264.time.sleep(.1)
                z= Controller264.json.loads((trial/(label+'.batch.json')).read_text())
                assert len(z['batches'])>100 and not z['overflow']
                assert len(z['tx'])==64 and set(z['tx'])==set(client['tx'])
                assert all(t['retired'] and t['publish'] and t['settle'] for t in z['tx'].values())
                assert all(len([t for t in p['owners'] if t])==p['roles'].count('C') for p in z['profile'])
                replayed=Controller264.Counter(p['roles'] for p in z['profile'] if p['gear'])
                print('actual graph calls',replayed,'profile',len(z['profile']),'tx',len(z['tx']),flush=True)
                if label in (Controller264.MODES[0],Controller264.MODES[-1]):assert not replayed
                else:
                    assert replayed['C']>200 and not (set(replayed)-{'C','Q'})
                    assert bool(replayed['Q'])==(trial/'query.ok').exists()
                    assert all(not p['gear'] or p['gear']==z['batches'][p['i']][9] for p in z['profile'])
                print('missing extension sizes',sum(not r[9] for r in z['batches'] if r[6]=='EXTEND'),flush=True)
                assert z['counters'].get('yield',0)==z['counters'].get('after_yield_DECODE',0)
                print('completed',Controller264.time.time(),label,client['counts'],warnings,len(z['batches']),len(z['controls']),flush=True)
                (trial/(label+'.warnings')).write_text(str(warnings))
        finally:
            if proc and proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=80)
            if Controller264.Path('/proc/%s'%prior_pid).exists():raise RuntimeError('prior service still present')
            Controller264.wait_free()
            newcfg=dict(cfg,MEMT_OBSERVE_256=str(resident))
            new=Controller264.start(resident,newcfg,'rank0.ready')
            Controller264.ready(resident,new,31599,'rank0.ready')
            print('restored',Controller264.get(31599,'capabilities').get('protocol'),flush=True)

if __name__=='__main__':
    d.mkdir(parents=True,exist_ok=True)
    with (d/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        Controller264.run()
