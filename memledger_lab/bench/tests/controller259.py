"""One GPU only. Guard exact ownership and restore the previously idle configuration."""
from pathlib import Path
import subprocess as sp,os,sys,json,signal,time,urllib.request,hashlib,socket,fcntl
root=Path(__file__).resolve().parents[3]
lab=root/'memledger_lab'
b=lab/'bench/tests'
prior=lab/'results/pause256/observe86'
d=lab/'results/target259'
port=31603
class Controller259:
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
        with Controller259.urllib.request.urlopen(f'http://127.0.0.1:{port}/memt/'+endpoint,timeout=4) as f:return Controller259.json.load(f)

    @staticmethod
    def gpu():
        return Controller259.sp.check_output(['nvidia-smi','-i','4','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=8).split()

    @staticmethod
    def wait_free():
        for _ in range(25):
            if not Controller259.gpu():return
            Controller259.time.sleep(1)
        raise RuntimeError('GPU 4 still has a process. No additional launch.')

    @staticmethod
    def verify(home,pid,rank):
        for i in (pid,rank):
            proc=Controller259.Path('/proc')/str(i)
            assert proc.stat().st_uid==Controller259.os.getuid() and (proc/'cwd').resolve()==home.resolve()
            assert (proc/'comm').read_text().startswith('sglang')
        assert int(next(l.split()[1] for l in Controller259.Path('/proc/%s/status'%rank).read_text().splitlines() if l.startswith('PPid:')))==pid
        assert Controller259.gpu()==[str(rank)]

    @staticmethod
    def start(home,cfg,marker):
        assert cfg['CUDA_VISIBLE_DEVICES']=='4' and cfg['TP_SIZE']=='1'
        home.mkdir(exist_ok=False);(home/'state').mkdir()
        cfg=dict(cfg,MEMT_STATE_DIRECTORY=str(home/'state'))
        (home/'config.json').write_text(Controller259.json.dumps(cfg,indent=2))
        assert not Controller259.gpu()
        with (home/'server.log').open('x') as f:
            srv=Controller259.sp.Popen(['bash',str(Controller259.lab/'bench/scripts/start_nano.sh'),str(Controller259.root.parent/'models/MemT-1.0-Nano'),
                '--host','127.0.0.1','--log-level','warning'],cwd=home,env=dict(Controller259.os.environ,**cfg),
                stdin=Controller259.sp.DEVNULL,stdout=f,stderr=Controller259.sp.STDOUT,start_new_session=True)
        (home/'pid').write_text(str(srv.pid))
        print('launch',home.name,srv.pid,flush=True)
        return srv

    @staticmethod
    def ready(home,proc,port,marker):
        end=Controller259.time.monotonic()+335
        while Controller259.time.monotonic()<end:
            if proc.poll() is not None:raise RuntimeError('failed startup: '+home.name)
            if (home/marker).is_file():
                try:
                    if Controller259.get(port,'capabilities'):break
                except Exception:pass
            Controller259.time.sleep(2)
        else:raise TimeoutError('service readiness')
        rank=int((home/marker).read_text())
        Controller259.verify(home,proc.pid,rank)
        print('ready',home.name,rank,flush=True)
        return rank

    @staticmethod
    def run():
        cfg=Controller259.json.loads((Controller259.prior/'config.json').read_text())
        assert cfg['MEMT_PORT']=='31599' and cfg['CUDA_VISIBLE_DEVICES']=='4' and cfg['TP_SIZE']=='1'
        assert int((Controller259.prior/'pid').read_text())==1368244 and int((Controller259.prior/'rank0.ready').read_text())==1368444
        assert Controller259.hashlib.sha256((Controller259.lab/'results/pause256/plan/plan.jsonl').read_bytes()).hexdigest()=='cf341e61b242d0db3d21309594b926db3fa1c80378bb9b3a813434c737651f05'
        with Controller259.socket.socket() as s:s.bind(('127.0.0.1',Controller259.port))
        trial=Controller259.d/'trial';resident=Controller259.d/'resident'
        assert not trial.exists() and not resident.exists()
        Controller259.verify(Controller259.prior,1368244,1368444)
        assert not Controller259.get(31599,'stats')['sessions']
        tcfg=dict(cfg,MEMT_PORT=str(Controller259.port),MEMT_TRACE259=str(trial),PYTHONPATH=str(Controller259.b/'observe259')+':'+str(Controller259.b))
        tcfg.pop('MEMT_OBSERVE_256',None)
        Controller259.verify(Controller259.prior,1368244,1368444)
        assert not Controller259.get(31599,'stats')['sessions']
        proc=None
        Controller259.os.kill(1368244,Controller259.signal.SIGTERM)
        print('stopping idle resident 1368244 on 4',flush=True)
        try:
            for _ in range(75):
                if not Controller259.Path('/proc/1368444').exists() and not Controller259.Path('/proc/1368244').exists():break
                Controller259.time.sleep(.5)
            assert not Controller259.Path('/proc/1368444').exists() and not Controller259.Path('/proc/1368244').exists()
            Controller259.wait_free()
            proc=Controller259.start(trial,tcfg,'rank.ready')
            rank=Controller259.ready(trial,proc,Controller259.port,'rank.ready')
            for label in ('natural_target','natural_poll'):
                Controller259.verify(trial,proc.pid,rank)
                assert not Controller259.get(Controller259.port,'stats')['sessions']
                (trial/'mode').write_text(label)
                z=(trial/'server.log').stat().st_size
                print('begin',Controller259.time.time(),label,flush=True)
                with (trial/(label+'.log')).open('x') as f:
                    r=Controller259.sp.run([Controller259.sys.executable,'-B',str(Controller259.b/'client259.py'),str(trial),label],stdin=Controller259.sp.DEVNULL,stdout=f,stderr=Controller259.sp.STDOUT,timeout=265)
                if r.returncode:raise RuntimeError(label+' failed')
                Controller259.time.sleep(.5)
                with (trial/'server.log').open('rb') as f:
                    f.seek(z);warnings=sum(b'but the state was deleted' in l for l in f)
                fen=Controller259.json.loads((trial/(label+'.fences.json')).read_text())
                client=Controller259.json.loads((trial/(label+'.client.json')).read_text())
                assert len(fen)==len(client['records'])==len(client['release'])==164
                assert all(v['trace'] is not None for v in fen.values())
                assert len(Controller259.get(Controller259.port,'stats')['sessions'])==0
                print('completed',Controller259.time.time(),label,client['counts'],warnings,flush=True)
                (trial/(label+'.warnings')).write_text(str(warnings))
        finally:
            if proc and proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=80)
            if Controller259.Path('/proc/1368244').exists():raise RuntimeError('prior service still present')
            Controller259.wait_free()
            newcfg=dict(cfg,MEMT_OBSERVE_256=str(resident))
            new=Controller259.start(resident,newcfg,'rank0.ready')
            Controller259.ready(resident,new,31599,'rank0.ready')
            print('restored',Controller259.get(31599,'capabilities').get('protocol'),flush=True)

if __name__=='__main__':
    d.mkdir(parents=True,exist_ok=True)
    with (d/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        Controller259.run()
