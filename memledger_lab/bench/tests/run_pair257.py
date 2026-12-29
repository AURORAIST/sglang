"""Temporary isolated test server. Does not signal any pre-existing process."""
from pathlib import Path
import subprocess as sp, os, sys, time, socket, json, urllib.request, hashlib, signal
root=Path(__file__).resolve().parents[3];lab=root/'memledger_lab'
b=lab/'bench/tests'
d=lab/'results/receipt257/pair'
port=31601
class RunPair257:
    Path = Path
    b = b
    d = d
    hashlib = hashlib
    json = json
    lab = lab
    os = os
    port = port
    root = root
    signal = signal
    socket = socket
    sp = sp
    sys = sys
    time = time
    urllib = urllib

    @staticmethod
    def gpu(i,field):
        return RunPair257.sp.check_output(['nvidia-smi','-i',str(i),'--query-'+field,'--format=csv,noheader,nounits'],text=True,timeout=7).strip()

    @staticmethod
    def idle(i):
        return not RunPair257.gpu(i,'compute-apps=pid') and int(RunPair257.gpu(i,'gpu=memory.free'))>93000 and int(RunPair257.gpu(i,'gpu=utilization.gpu'))==0

    @staticmethod
    def get(path):
        with RunPair257.urllib.request.urlopen(f'http://127.0.0.1:{RunPair257.port}'+path,timeout=4) as response:
            return RunPair257.json.load(response)

    @staticmethod
    def leave(*args):raise InterruptedError('operator disconnect')

    @staticmethod
    def run():
        if RunPair257.d.exists(): print('already exists');return
        for sig in (RunPair257.signal.SIGHUP,RunPair257.signal.SIGTERM):RunPair257.signal.signal(sig,RunPair257.leave)
        plan=RunPair257.lab/'results/pause256/plan/plan.jsonl'
        assert RunPair257.hashlib.sha256(plan.read_bytes()).hexdigest()=='cf341e61b242d0db3d21309594b926db3fa1c80378bb9b3a813434c737651f05'
        cfg=RunPair257.json.loads((RunPair257.lab/'results/pause256/observe86/config.json').read_text())
        assert cfg['TP_SIZE']=='1' and cfg['MEM_FRACTION']=='0.86'
        cfg.pop('MEMT_OBSERVE_256',None)
        with RunPair257.socket.socket() as sock:sock.bind(('127.0.0.1',RunPair257.port))
        # Project single-card rule: do not spill onto a second accelerator.
        # The owner must hand off the resident service before this isolated trial.
        card=4 if RunPair257.idle(4) else None
        if card is None:print('no unused test GPU');return
        cfg.update(CUDA_VISIBLE_DEVICES=str(card),MEMT_PORT=str(RunPair257.port),MEMT_STATE_DIRECTORY=str(RunPair257.d/'state'),
                   MEMT_TRACE257=str(RunPair257.d),PYTHONPATH=str(RunPair257.b/'observe257')+':'+str(RunPair257.b))
        if not RunPair257.idle(card):print('allocated elsewhere');return
        RunPair257.d.mkdir();(RunPair257.d/'state').mkdir()
        (RunPair257.d/'config.json').write_text(RunPair257.json.dumps(cfg))
        log=RunPair257.d/'server.log'
        with log.open('x') as f:
            p=RunPair257.sp.Popen(['bash',str(RunPair257.lab/'bench/scripts/start_nano.sh'),str(RunPair257.root.parent/'models/MemT-1.0-Nano'),
                        '--host','127.0.0.1','--log-level','warning'],cwd=RunPair257.d,env=dict(RunPair257.os.environ,**cfg),
                        stdin=RunPair257.sp.DEVNULL,stdout=f,stderr=RunPair257.sp.STDOUT,start_new_session=True)
        try:
            print('isolated child',card,p.pid,flush=True)
            (RunPair257.d/'pid').write_text(str(p.pid))
            limit=RunPair257.time.monotonic()+355
            while RunPair257.time.monotonic()<limit:
                if p.poll() is not None:raise RuntimeError('server exited')
                if (RunPair257.d/'rank.ready').exists():
                    try:
                        if RunPair257.get('/memt/capabilities'):break
                    except Exception:pass
                RunPair257.time.sleep(3)
            else:raise TimeoutError('health')
            rank=int((RunPair257.d/'rank.ready').read_text())
            assert RunPair257.Path(f'/proc/{rank}/cwd').resolve()==RunPair257.d and RunPair257.Path(f'/proc/{p.pid}/cwd').resolve()==RunPair257.d
            for label in ('base','fix'):
                assert p.poll() is None and RunPair257.gpu(card,'compute-apps=pid').split()==[str(rank)]
                assert not RunPair257.get('/memt/stats')['sessions']
                (RunPair257.d/'mode').write_text(label)
                RunPair257.time.sleep(.5)
                start=log.stat().st_size
                print('begin',label,flush=True)
                with (RunPair257.d/(label+'.log')).open('x') as f:
                    RunPair257.sp.run([RunPair257.sys.executable,'-B',str(RunPair257.b/'client_pair257.py'),str(RunPair257.d),label],cwd=RunPair257.root,
                          stdin=RunPair257.sp.DEVNULL,stdout=f,stderr=RunPair257.sp.STDOUT,check=True,timeout=255)
                RunPair257.time.sleep(1)
                assert 0<=log.stat().st_size-start<2000000
                with log.open('rb') as f:
                    f.seek(start);warnings=sum(b'but the state was deleted' in line for line in f)
                (RunPair257.d/(label+'.warnings')).write_text(str(warnings))
                print('completed',label,warnings,flush=True)
        finally:
            if p.poll() is None:
                p.terminate()
                try:p.wait(timeout=30)
                except RunPair257.sp.TimeoutExpired:
                    if p.poll() is None and RunPair257.os.getpgid(p.pid)==p.pid and RunPair257.Path(f'/proc/{p.pid}/cwd').resolve()==RunPair257.d:
                        RunPair257.os.killpg(p.pid,RunPair257.signal.SIGTERM)
                    p.wait(timeout=30)
            print('isolated service exited',p.returncode,flush=True)

if __name__=='__main__':RunPair257.run()
