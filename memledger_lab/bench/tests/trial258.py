"""Temporary isolated test server. Does not signal any pre-existing process."""
from pathlib import Path
import subprocess as sp, os, sys, time, socket, json, urllib.request, hashlib, signal
root=Path(__file__).resolve().parents[3];lab=root/'memledger_lab'
b=lab/'bench/tests'
d=lab/'results/fence258/trial'
port=31602
def gpu(i,field):
    return sp.check_output(['nvidia-smi','-i',str(i),'--query-'+field,'--format=csv,noheader,nounits'],text=True,timeout=7).strip()
def idle(i):
    return not gpu(i,'compute-apps=pid') and int(gpu(i,'gpu=memory.free'))>93000 and int(gpu(i,'gpu=utilization.gpu'))==0
def get(path):
    with urllib.request.urlopen(f'http://127.0.0.1:{port}'+path,timeout=4) as response:
        return json.load(response)
def leave(*args):raise InterruptedError('operator disconnect')
def run():
    if d.exists(): print('already exists');return
    for sig in (signal.SIGHUP,signal.SIGTERM):signal.signal(sig,leave)
    plan=lab/'results/pause256/plan/plan.jsonl'
    assert hashlib.sha256(plan.read_bytes()).hexdigest()=='cf341e61b242d0db3d21309594b926db3fa1c80378bb9b3a813434c737651f05'
    cfg=json.loads((lab/'results/pause256/observe86/config.json').read_text())
    assert cfg['TP_SIZE']=='1' and cfg['MEM_FRACTION']=='0.86'
    cfg.pop('MEMT_OBSERVE_256',None)
    with socket.socket() as sock:sock.bind(('127.0.0.1',port))
    # Project single-card rule: do not spill onto a second accelerator.
    # The owner must hand off the resident service before this isolated trial.
    card=4 if idle(4) else None
    if card is None:print('no unused test GPU');return
    cfg.update(CUDA_VISIBLE_DEVICES=str(card),MEMT_PORT=str(port),MEMT_STATE_DIRECTORY=str(d/'state'),
               MEMT_TRACE258=str(d),PYTHONPATH=str(b/'observe258')+':'+str(b))
    if not idle(card):print('allocated elsewhere');return
    d.mkdir(parents=True);(d/'state').mkdir()
    (d/'config.json').write_text(json.dumps(cfg))
    log=d/'server.log'
    with log.open('x') as f:
        p=sp.Popen(['bash',str(lab/'bench/scripts/start_nano.sh'),str(root.parent/'models/MemT-1.0-Nano'),
                    '--host','127.0.0.1','--log-level','warning'],cwd=d,env=dict(os.environ,**cfg),
                    stdin=sp.DEVNULL,stdout=f,stderr=sp.STDOUT,start_new_session=True)
    try:
        print('isolated child',card,p.pid,flush=True)
        (d/'pid').write_text(str(p.pid))
        limit=time.monotonic()+355
        while time.monotonic()<limit:
            if p.poll() is not None:raise RuntimeError('server exited')
            if (d/'rank.ready').exists():
                try:
                    if get('/memt/capabilities'):break
                except Exception:pass
            time.sleep(3)
        else:raise TimeoutError('health')
        rank=int((d/'rank.ready').read_text())
        assert Path(f'/proc/{rank}/cwd').resolve()==d and Path(f'/proc/{p.pid}/cwd').resolve()==d
        for label in ('base','joined','poll'):
            assert p.poll() is None and gpu(card,'compute-apps=pid').split()==[str(rank)]
            assert not get('/memt/stats')['sessions']
            (d/'mode').write_text(label)
            time.sleep(.5)
            start=log.stat().st_size
            print('begin',label,flush=True)
            with (d/(label+'.log')).open('x') as f:
                sp.run([sys.executable,'-B',str(b/'client258.py'),str(d),label],cwd=root,
                      stdin=sp.DEVNULL,stdout=f,stderr=sp.STDOUT,check=True,timeout=255)
            time.sleep(1)
            assert 0<=log.stat().st_size-start<2000000
            with log.open('rb') as f:
                f.seek(start);warnings=sum(b'but the state was deleted' in line for line in f)
            (d/(label+'.warnings')).write_text(str(warnings))
            assert (d/(label+'.fences.json')).exists()
            probe=json.loads((d/(label+'.fences.json')).read_text())
            print('check',len(probe),sum(z['used'] for z in probe.values()),sum(z['trace'] is not None for z in probe.values()),flush=True)
            assert all(z['trace'] is not None for z in probe.values())
            print('completed',label,warnings,flush=True)
    finally:
        if p.poll() is None:
            p.terminate()
            try:p.wait(timeout=30)
            except sp.TimeoutExpired:
                if p.poll() is None and os.getpgid(p.pid)==p.pid and Path(f'/proc/{p.pid}/cwd').resolve()==d:
                    os.killpg(p.pid,signal.SIGTERM)
                p.wait(timeout=30)
        print('isolated service exited',p.returncode,flush=True)
if __name__=='__main__':run()
