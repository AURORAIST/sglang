"""Wait for the one canonical day client; release its own, identity-checked service only."""
import os,sys,time,json,signal,select,hashlib,subprocess as sp
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[3]
d=ROOT/'memledger_lab/results/real251/keep251'
run=d/'day'
pid=int((d/'pid').read_text())
assert __debug__ and pid==1021532
proc=Path('/proc')/str(pid)
def verify():
    assert proc.stat().st_uid==os.getuid()
    assert (proc/'cwd').resolve()==d and (proc/'fd/1').resolve()==d/'server.log'
    a=(proc/'cmdline').read_bytes().decode().split('\0')
    assert a[a.index('--port')+1]=='31588' and a[a.index('--model-path')+1]==str(ROOT.parent/'models/MemT-1.0-Nano')
    assert a[a.index('--tp-size')+1]=='2' and 'serve' in a
    return (proc/'stat').read_text().rsplit(')',1)[1].split()[19]
def note(*args):print(datetime.now(timezone.utc).isoformat(),*args,flush=True)
fd=os.pidfd_open(pid)
token=verify()
poll=select.poll()
poll.register(fd,select.POLLIN)
note('bound to child',pid,token)
while True:
    if poll.poll(0):
        note('server already exited, no signal');sys.exit(2)
    if (d/'client.log').read_text().strip().endswith('DONE') and (run/'summary.json').exists():break
    try:
        q=sp.check_output(['nvidia-smi','-i','0,1','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=5)
        with (d/'allocations.jsonl').open('a') as f:
            print(json.dumps([time.time(),q.splitlines()]),file=f)
    except Exception as exc:note('observation unavailable',type(exc).__name__)
    time.sleep(8)
r=json.loads((run/'run.json').read_text())
s=json.loads((run/'summary.json').read_text())
e=[json.loads(line) for line in (run/'events.jsonl').read_text().splitlines()]
counts=Counter(row['op'] for row in e)
assert r['complete'] and s['complete'] and len(e)==5000 and counts==dict(query=3584,commit=1416)
assert r['plan']['sha256']=='256047168b357434f9afea5ea853b59206d1642db4f4327ac84fe8a06f7b5221'
assert r['capabilities']['epoch']==json.loads((d/'caps.json').read_text())['epoch']
note('COMPLETE',counts,'failures',r['failures'],'seconds',s['seconds'],'events sha256',hashlib.sha256((run/'events.jsonl').read_bytes()).hexdigest())
assert verify()==token
signal.pidfd_send_signal(fd,signal.SIGTERM)
note('TERM sent only to verified service pid',pid)
if not poll.poll(75000):raise RuntimeError('server termination not confirmed')
note('SERVER_EXIT_OK')
time.sleep(3)
print(sp.check_output(['nvidia-smi','-i','0,1','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv'],text=True),flush=True)
sp.run([sys.executable,'-B',str(Path(__file__).with_name('audit_real251.py'))],cwd=ROOT,check=True)
note('AUDITED')

