"""Temporary isolated test server. Does not signal any pre-existing process."""
from pathlib import Path
import subprocess as sp, os, sys, time, socket, json, urllib.request, hashlib, signal
root=Path(__file__).resolve().parents[3];lab=root/'memledger_lab'
b=lab/'bench/tests'
d=lab/'results/receipt257/fence'
port=31601
class TrialFence257:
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
        return TrialFence257.sp.check_output(['nvidia-smi','-i',str(i),'--query-'+field,'--format=csv,noheader,nounits'],text=True,timeout=7).strip()

    @staticmethod
    def idle(i):
        return not TrialFence257.gpu(i,'compute-apps=pid') and int(TrialFence257.gpu(i,'gpu=memory.free'))>93000 and int(TrialFence257.gpu(i,'gpu=utilization.gpu'))==0

    @staticmethod
    def get(path):
        with TrialFence257.urllib.request.urlopen(f'http://127.0.0.1:{TrialFence257.port}'+path,timeout=4) as response:
            return TrialFence257.json.load(response)

    @staticmethod
    def leave(*args):raise InterruptedError('operator disconnect')

    @staticmethod
    def run():
        if TrialFence257.d.exists(): print('already exists');return
        for sig in (TrialFence257.signal.SIGHUP,TrialFence257.signal.SIGTERM):TrialFence257.signal.signal(sig,TrialFence257.leave)
        plan=TrialFence257.lab/'results/pause256/plan/plan.jsonl'
        assert TrialFence257.hashlib.sha256(plan.read_bytes()).hexdigest()=='cf341e61b242d0db3d21309594b926db3fa1c80378bb9b3a813434c737651f05'
        cfg=TrialFence257.json.loads((TrialFence257.lab/'results/pause256/observe86/config.json').read_text())
        assert cfg['TP_SIZE']=='1' and cfg['MEM_FRACTION']=='0.86'
        cfg.pop('MEMT_OBSERVE_256',None)
        with TrialFence257.socket.socket() as sock:sock.bind(('127.0.0.1',TrialFence257.port))
        # Project single-card rule: do not spill onto a second accelerator.
        # The owner must hand off the resident service before this isolated trial.
        card=4 if TrialFence257.idle(4) else None
        if card is None:print('no unused test GPU');return
        cfg.update(CUDA_VISIBLE_DEVICES=str(card),MEMT_PORT=str(TrialFence257.port),MEMT_STATE_DIRECTORY=str(TrialFence257.d/'state'),
                   MEMT_TRACE257=str(TrialFence257.d),PYTHONPATH=str(TrialFence257.b/'fence257')+':'+str(TrialFence257.b))
        if not TrialFence257.idle(card):print('allocated elsewhere');return
        TrialFence257.d.mkdir();(TrialFence257.d/'state').mkdir()
        (TrialFence257.d/'config.json').write_text(TrialFence257.json.dumps(cfg))
        log=TrialFence257.d/'server.log'
        with log.open('x') as f:
            p=TrialFence257.sp.Popen(['bash',str(TrialFence257.lab/'bench/scripts/start_nano.sh'),str(TrialFence257.root.parent/'models/MemT-1.0-Nano'),
                        '--host','127.0.0.1','--log-level','warning'],cwd=TrialFence257.d,env=dict(TrialFence257.os.environ,**cfg),
                        stdin=TrialFence257.sp.DEVNULL,stdout=f,stderr=TrialFence257.sp.STDOUT,start_new_session=True)
        try:
            print('isolated child',card,p.pid,flush=True)
            (TrialFence257.d/'pid').write_text(str(p.pid))
            limit=TrialFence257.time.monotonic()+355
            while TrialFence257.time.monotonic()<limit:
                if p.poll() is not None:raise RuntimeError('server exited')
                if (TrialFence257.d/'rank.ready').exists():
                    try:
                        if TrialFence257.get('/memt/capabilities'):break
                    except Exception:pass
                TrialFence257.time.sleep(3)
            else:raise TimeoutError('health')
            rank=int((TrialFence257.d/'rank.ready').read_text())
            assert TrialFence257.Path(f'/proc/{rank}/cwd').resolve()==TrialFence257.d and TrialFence257.Path(f'/proc/{p.pid}/cwd').resolve()==TrialFence257.d
            for label in ('fix',):
                assert p.poll() is None and TrialFence257.gpu(card,'compute-apps=pid').split()==[str(rank)]
                assert not TrialFence257.get('/memt/stats')['sessions']
                (TrialFence257.d/'mode').write_text(label)
                TrialFence257.time.sleep(.5)
                start=log.stat().st_size
                print('begin',label,flush=True)
                with (TrialFence257.d/(label+'.log')).open('x') as f:
                    TrialFence257.sp.run([TrialFence257.sys.executable,'-B',str(TrialFence257.b/'client_pair257.py'),str(TrialFence257.d),label],cwd=TrialFence257.root,
                          stdin=TrialFence257.sp.DEVNULL,stdout=f,stderr=TrialFence257.sp.STDOUT,check=True,timeout=255)
                TrialFence257.time.sleep(1)
                assert 0<=log.stat().st_size-start<2000000
                with log.open('rb') as f:
                    f.seek(start);warnings=sum(b'but the state was deleted' in line for line in f)
                (TrialFence257.d/(label+'.warnings')).write_text(str(warnings))
                print('completed',label,warnings,flush=True)
        finally:
            if p.poll() is None:
                p.terminate()
                try:p.wait(timeout=30)
                except TrialFence257.sp.TimeoutExpired:
                    if p.poll() is None and TrialFence257.os.getpgid(p.pid)==p.pid and TrialFence257.Path(f'/proc/{p.pid}/cwd').resolve()==TrialFence257.d:
                        TrialFence257.os.killpg(p.pid,TrialFence257.signal.SIGTERM)
                    p.wait(timeout=30)
            print('isolated service exited',p.returncode,flush=True)

if __name__=='__main__':TrialFence257.run()
