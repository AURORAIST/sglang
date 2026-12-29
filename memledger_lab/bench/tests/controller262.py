"""One GPU only. Guard exact ownership and restore the previously idle configuration."""
from pathlib import Path
import subprocess as sp,os,sys,json,signal,time,urllib.request,urllib.error,hashlib,socket,fcntl
root=Path(__file__).resolve().parents[3]
lab=root/'memledger_lab'
b=lab/'bench/tests'
prior=lab/'results/stream261/resident'
d=lab/'results/cadence262'
port=31605
class Controller262:
    Path = Path
    b = b
    d = d
    fcntl = fcntl
    hashlib = hashlib
    json = json
    lab = lab
    os = os
    port = port
    prior = prior
    root = root
    signal = signal
    socket = socket
    sp = sp
    sys = sys
    time = time
    urllib = urllib

    @staticmethod
    def get(port,endpoint):
        with Controller262.urllib.request.urlopen(f'http://127.0.0.1:{port}/memt/'+endpoint,timeout=4) as f:return Controller262.json.load(f)

    @staticmethod
    def gpu():
        return Controller262.sp.check_output(['nvidia-smi','-i','4','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=8).split()

    @staticmethod
    def wait_free():
        for _ in range(25):
            if not Controller262.gpu():return
            Controller262.time.sleep(1)
        raise RuntimeError('GPU 4 still has a process. No additional launch.')

    @staticmethod
    def verify(home,pid,rank):
        for i in (pid,rank):
            proc=Controller262.Path('/proc')/str(i)
            assert proc.stat().st_uid==Controller262.os.getuid() and (proc/'cwd').resolve()==home.resolve()
            assert (proc/'comm').read_text().startswith('sglang')
        assert int(next(l.split()[1] for l in Controller262.Path('/proc/%s/status'%rank).read_text().splitlines() if l.startswith('PPid:')))==pid
        assert Controller262.gpu()==[str(rank)]

    @staticmethod
    def start(home,cfg,marker):
        assert cfg['CUDA_VISIBLE_DEVICES']=='4' and cfg['TP_SIZE']=='1'
        home.mkdir(exist_ok=False);(home/'state').mkdir()
        cfg=dict(cfg,MEMT_STATE_DIRECTORY=str(home/'state'))
        (home/'config.json').write_text(Controller262.json.dumps(cfg,indent=2))
        assert not Controller262.gpu()
        with (home/'server.log').open('x') as f:
            srv=Controller262.sp.Popen(['bash',str(Controller262.lab/'bench/scripts/start_nano.sh'),str(Controller262.root.parent/'models/MemT-1.0-Nano'),
                '--host','127.0.0.1','--log-level','warning'],cwd=home,env=dict(Controller262.os.environ,**cfg),
                stdin=Controller262.sp.DEVNULL,stdout=f,stderr=Controller262.sp.STDOUT,start_new_session=True)
        (home/'pid').write_text(str(srv.pid))
        print('launch',home.name,srv.pid,flush=True)
        return srv

    @staticmethod
    def ready(home,proc,port,marker):
        end=Controller262.time.monotonic()+160
        while Controller262.time.monotonic()<end:
            if proc.poll() is not None:raise RuntimeError('failed startup: '+home.name)
            if (home/marker).is_file():
                try:
                    if Controller262.get(port,'capabilities'):break
                except Exception:pass
            Controller262.time.sleep(2)
        else:raise TimeoutError('service readiness')
        rank=int((home/marker).read_text())
        Controller262.verify(home,proc.pid,rank)
        # /capabilities can return before the startup query has retired.
        # Require the built-in warmup to have closed and consecutive empty samples.
        quiet=0
        warmup_deadline=Controller262.time.monotonic()+80
        while Controller262.time.monotonic()<warmup_deadline:
            if proc.poll() is not None:raise RuntimeError('server exited during warmup')
            try:
                stats=Controller262.get(port,'stats')
            except (TimeoutError,Controller262.urllib.error.URLError) as exc:
                # A first deterministic kernel compilation can hold the worker for
                # longer than the individual read timeout. Require fresh evidence.
                if isinstance(exc,Controller262.urllib.error.URLError) and not isinstance(exc.reason,TimeoutError):
                    raise
                quiet=0
                Controller262.time.sleep(.5)
                continue
            active=stats['sessions']
            done=any(x.startswith('warmup-') for x in stats.get('retired',{}))
            if active and any(not x.startswith('warmup-') for x in active):
                raise RuntimeError("unexpected non-warmup activity")
            quiet=quiet+1 if done and not active else 0
            if quiet>=3:break
            Controller262.time.sleep(.5)
        else:raise TimeoutError('warmup did not settle')
        print('ready',home.name,rank,'warmup retired',flush=True)
        return rank

    @staticmethod
    def run():
        cfg=Controller262.json.loads((Controller262.prior/'config.json').read_text())
        assert cfg['MEMT_PORT']=='31599' and cfg['CUDA_VISIBLE_DEVICES']=='4' and cfg['TP_SIZE']=='1'
        prior_pid=int((Controller262.prior/'pid').read_text()); prior_rank=int((Controller262.prior/'rank0.ready').read_text())
        assert (prior_pid,prior_rank)==(1711329,1711387)
        assert (Controller262.b/'observe262/sitecustomize.py').is_file()
        assert (Controller262.d/'cpu.ok').exists()
        assert Controller262.hashlib.sha256((Controller262.lab/'results/pause256/plan/plan.jsonl').read_bytes()).hexdigest()=='cf341e61b242d0db3d21309594b926db3fa1c80378bb9b3a813434c737651f05'
        with Controller262.socket.socket() as s:s.bind(('127.0.0.1',Controller262.port))
        trial=Controller262.d/'trial';resident=Controller262.d/'resident'
        assert not trial.exists() and not resident.exists()
        Controller262.verify(Controller262.prior,prior_pid,prior_rank)
        assert not Controller262.get(31599,'stats')['sessions']
        tcfg=dict(cfg,MEMT_PORT=str(Controller262.port),MEMT_TRACE262=str(trial),PYTHONPATH=str(Controller262.b/'observe262')+':'+str(Controller262.b))
        tcfg.pop('MEMT_OBSERVE_256',None)
        Controller262.verify(Controller262.prior,prior_pid,prior_rank)
        assert not Controller262.get(31599,'stats')['sessions']
        proc=None
        Controller262.os.kill(prior_pid,Controller262.signal.SIGTERM)
        print('stopping idle resident %s on 4' % prior_pid,flush=True)
        try:
            for _ in range(75):
                if not Controller262.Path('/proc/%s'%prior_rank).exists() and not Controller262.Path('/proc/%s'%prior_pid).exists():break
                Controller262.time.sleep(.5)
            assert not Controller262.Path('/proc/%s'%prior_rank).exists() and not Controller262.Path('/proc/%s'%prior_pid).exists()
            Controller262.wait_free()
            proc=Controller262.start(trial,tcfg,'rank.ready')
            rank=Controller262.ready(trial,proc,Controller262.port,'rank.ready')
            assert int((trial/'batch.ready').read_text())==rank
            for label in ('guard1_target','guard2_target'):
                Controller262.verify(trial,proc.pid,rank)
                assert not Controller262.get(Controller262.port,'stats')['sessions']
                (trial/'mode').write_text(label)
                for _ in range(60):
                    if (trial/(label+'.started')).exists():break
                    if _%10==0:Controller262.get(Controller262.port,'stats')
                    Controller262.time.sleep(.1)
                assert (trial/(label+'.started')).exists()
                z=(trial/'server.log').stat().st_size
                print('begin',Controller262.time.time(),label,flush=True)
                with (trial/(label+'.log')).open('x') as f:
                    r=Controller262.sp.run([Controller262.sys.executable,'-B',str(Controller262.b/'client261.py'),str(trial),label],stdin=Controller262.sp.DEVNULL,stdout=f,stderr=Controller262.sp.STDOUT,timeout=265)
                if r.returncode:raise RuntimeError(label+' failed')
                Controller262.time.sleep(.5)
                with (trial/'server.log').open('rb') as f:
                    f.seek(z);warnings=sum(b'but the state was deleted' in l for l in f)
                fen=Controller262.json.loads((trial/(label+'.fences.json')).read_text())
                client=Controller262.json.loads((trial/(label+'.client.json')).read_text())
                assert len(fen)==len(client['records'])==len(client['release'])==164
                assert all(v['trace'] is not None for v in fen.values())
                assert len(Controller262.get(Controller262.port,'stats')['sessions'])==0
                ret=Controller262.json.loads((trial/(label+'.retire.json')).read_text())
                assert set(ret)==set(fen)==set(client['release'])==set(client['records'])
                assert all(v[3] and len(v[2])==1 and v[2][0][2] for v in ret.values())
                assert warnings==0
                rows=[Controller262.json.loads(l) for l in (trial/label/'events.jsonl').read_text().splitlines()]
                assert len(rows)==228 and all(z['ok'] for z in rows)
                assert sum(z['op']=='commit' for z in rows)==64
                print('retire',label,'guard hits',sum(v[2][0][2][4] for v in ret.values()),'over80',sum((v[1]-v[0])>80e6 for v in ret.values()),flush=True)
                assert set(client['times'])==set(fen)
                assert all(len(client['times'][k])==r[2] and client['times'][k][-2:]==r[:2] for k,r in client['records'].items())
                (trial/(label+'.snapshot')).touch()
                for _ in range(120):
                    if (trial/(label+'.batch.json')).exists():break
                    # Wake inactive schedulers through the normal, read-only control path.
                    if _%10==0:Controller262.get(Controller262.port,'stats')
                    Controller262.time.sleep(.1)
                z= Controller262.json.loads((trial/(label+'.batch.json')).read_text())
                assert len(z['batches'])>100 and not z['overflow']
                print('choices',z['counters'],flush=True)
                print('missing extension sizes',sum(not r[9] for r in z['batches'] if r[6]=='EXTEND'),flush=True)
                assert z['counters'].get('yield',0)==z['counters'].get('after_yield_DECODE',0)
                print('completed',Controller262.time.time(),label,client['counts'],warnings,len(z['batches']),len(z['controls']),flush=True)
                (trial/(label+'.warnings')).write_text(str(warnings))
        finally:
            if proc and proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=80)
            if Controller262.Path('/proc/%s'%prior_pid).exists():raise RuntimeError('prior service still present')
            Controller262.wait_free()
            newcfg=dict(cfg,MEMT_OBSERVE_256=str(resident))
            new=Controller262.start(resident,newcfg,'rank0.ready')
            Controller262.ready(resident,new,31599,'rank0.ready')
            print('restored',Controller262.get(31599,'capabilities').get('protocol'),flush=True)

if __name__=='__main__':
    d.mkdir(parents=True,exist_ok=True)
    with (d/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        Controller262.run()
