"""Temporary isolated test server. Does not signal any pre-existing process."""
from pathlib import Path
import subprocess as sp, os, sys, time, socket, json, urllib.request, hashlib, signal
root=Path(__file__).resolve().parents[3];lab=root/'memledger_lab'
b=lab/'bench/tests'
d=lab/'results/fence258/trial'
port=31602
class Trial258:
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
        return Trial258.sp.check_output(['nvidia-smi','-i',str(i),'--query-'+field,'--format=csv,noheader,nounits'],text=True,timeout=7).strip()

    @staticmethod
    def idle(i):
        return not Trial258.gpu(i,'compute-apps=pid') and int(Trial258.gpu(i,'gpu=memory.free'))>93000 and int(Trial258.gpu(i,'gpu=utilization.gpu'))==0

    @staticmethod
    def get(path):
        with Trial258.urllib.request.urlopen(f'http://127.0.0.1:{Trial258.port}'+path,timeout=4) as response:
            return Trial258.json.load(response)

    @staticmethod
    def leave(*args):raise InterruptedError('operator disconnect')

    @staticmethod
    def run():
        if Trial258.d.exists(): print('already exists');return
        for sig in (Trial258.signal.SIGHUP,Trial258.signal.SIGTERM):Trial258.signal.signal(sig,Trial258.leave)
        plan=Trial258.lab/'results/pause256/plan/plan.jsonl'
        assert Trial258.hashlib.sha256(plan.read_bytes()).hexdigest()=='cf341e61b242d0db3d21309594b926db3fa1c80378bb9b3a813434c737651f05'
        cfg=Trial258.json.loads((Trial258.lab/'results/pause256/observe86/config.json').read_text())
        assert cfg['TP_SIZE']=='1' and cfg['MEM_FRACTION']=='0.86'
        cfg.pop('MEMT_OBSERVE_256',None)
        with Trial258.socket.socket() as sock:sock.bind(('127.0.0.1',Trial258.port))
        # Project single-card rule: do not spill onto a second accelerator.
        # The owner must hand off the resident service before this isolated trial.
        card=4 if Trial258.idle(4) else None
        if card is None:print('no unused test GPU');return
        cfg.update(CUDA_VISIBLE_DEVICES=str(card),MEMT_PORT=str(Trial258.port),MEMT_STATE_DIRECTORY=str(Trial258.d/'state'),
                   MEMT_TRACE258=str(Trial258.d),PYTHONPATH=str(Trial258.b/'observe258')+':'+str(Trial258.b))
        if not Trial258.idle(card):print('allocated elsewhere');return
        Trial258.d.mkdir(parents=True);(Trial258.d/'state').mkdir()
        (Trial258.d/'config.json').write_text(Trial258.json.dumps(cfg))
        log=Trial258.d/'server.log'
        with log.open('x') as f:
            p=Trial258.sp.Popen(['bash',str(Trial258.lab/'bench/scripts/start_nano.sh'),str(Trial258.root.parent/'models/MemT-1.0-Nano'),
                        '--host','127.0.0.1','--log-level','warning'],cwd=Trial258.d,env=dict(Trial258.os.environ,**cfg),
                        stdin=Trial258.sp.DEVNULL,stdout=f,stderr=Trial258.sp.STDOUT,start_new_session=True)
        try:
            print('isolated child',card,p.pid,flush=True)
            (Trial258.d/'pid').write_text(str(p.pid))
            limit=Trial258.time.monotonic()+355
            while Trial258.time.monotonic()<limit:
                if p.poll() is not None:raise RuntimeError('server exited')
                if (Trial258.d/'rank.ready').exists():
                    try:
                        if Trial258.get('/memt/capabilities'):break
                    except Exception:pass
                Trial258.time.sleep(3)
            else:raise TimeoutError('health')
            rank=int((Trial258.d/'rank.ready').read_text())
            assert Trial258.Path(f'/proc/{rank}/cwd').resolve()==Trial258.d and Trial258.Path(f'/proc/{p.pid}/cwd').resolve()==Trial258.d
            for label in ('base','joined','poll'):
                assert p.poll() is None and Trial258.gpu(card,'compute-apps=pid').split()==[str(rank)]
                assert not Trial258.get('/memt/stats')['sessions']
                (Trial258.d/'mode').write_text(label)
                Trial258.time.sleep(.5)
                start=log.stat().st_size
                print('begin',label,flush=True)
                with (Trial258.d/(label+'.log')).open('x') as f:
                    Trial258.sp.run([Trial258.sys.executable,'-B',str(Trial258.b/'client258.py'),str(Trial258.d),label],cwd=Trial258.root,
                          stdin=Trial258.sp.DEVNULL,stdout=f,stderr=Trial258.sp.STDOUT,check=True,timeout=255)
                Trial258.time.sleep(1)
                assert 0<=log.stat().st_size-start<2000000
                with log.open('rb') as f:
                    f.seek(start);warnings=sum(b'but the state was deleted' in line for line in f)
                (Trial258.d/(label+'.warnings')).write_text(str(warnings))
                assert (Trial258.d/(label+'.fences.json')).exists()
                probe=Trial258.json.loads((Trial258.d/(label+'.fences.json')).read_text())
                print('check',len(probe),sum(z['used'] for z in probe.values()),sum(z['trace'] is not None for z in probe.values()),flush=True)
                assert all(z['trace'] is not None for z in probe.values())
                print('completed',label,warnings,flush=True)
        finally:
            if p.poll() is None:
                p.terminate()
                try:p.wait(timeout=30)
                except Trial258.sp.TimeoutExpired:
                    if p.poll() is None and Trial258.os.getpgid(p.pid)==p.pid and Trial258.Path(f'/proc/{p.pid}/cwd').resolve()==Trial258.d:
                        Trial258.os.killpg(p.pid,Trial258.signal.SIGTERM)
                    p.wait(timeout=30)
            print('isolated service exited',p.returncode,flush=True)

if __name__=='__main__':Trial258.run()
