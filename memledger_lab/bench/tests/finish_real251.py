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
fd=os.pidfd_open(pid)
poll=select.poll()
r=json.loads((run/'run.json').read_text())
s=json.loads((run/'summary.json').read_text())
e=[json.loads(line) for line in (run/'events.jsonl').read_text().splitlines()]
counts=Counter(row['op'] for row in e)
class FinishReal251:
    Counter = Counter
    Path = Path
    ROOT = ROOT
    counts = counts
    d = d
    datetime = datetime
    e = e
    fd = fd
    hashlib = hashlib
    json = json
    os = os
    pid = pid
    poll = poll
    proc = proc
    r = r
    run = run
    s = s
    select = select
    signal = signal
    sp = sp
    sys = sys
    time = time
    timezone = timezone

    @staticmethod
    def verify():
        assert FinishReal251.proc.stat().st_uid==FinishReal251.os.getuid()
        assert (FinishReal251.proc/'cwd').resolve()==FinishReal251.d and (FinishReal251.proc/'fd/1').resolve()==FinishReal251.d/'server.log'
        a=(FinishReal251.proc/'cmdline').read_bytes().decode().split('\0')
        assert a[a.index('--port')+1]=='31588' and a[a.index('--model-path')+1]==str(FinishReal251.ROOT.parent/'models/MemT-1.0-Nano')
        assert a[a.index('--tp-size')+1]=='2' and 'serve' in a
        return (FinishReal251.proc/'stat').read_text().rsplit(')',1)[1].split()[19]

    @staticmethod
    def note(*args):print(FinishReal251.datetime.now(FinishReal251.timezone.utc).isoformat(),*args,flush=True)

token=FinishReal251.verify()
poll.register(fd,select.POLLIN)
FinishReal251.note('bound to child',pid,token)
while True:
    if poll.poll(0):
        FinishReal251.note('server already exited, no signal');sys.exit(2)
    if (d/'client.log').read_text().strip().endswith('DONE') and (run/'summary.json').exists():break
    try:
        q=sp.check_output(['nvidia-smi','-i','0,1','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=5)
        with (d/'allocations.jsonl').open('a') as f:
            print(json.dumps([time.time(),q.splitlines()]),file=f)
    except Exception as exc:FinishReal251.note('observation unavailable',type(exc).__name__)
    time.sleep(8)
assert r['complete'] and s['complete'] and len(e)==5000 and counts==dict(query=3584,commit=1416)
assert r['plan']['sha256']=='256047168b357434f9afea5ea853b59206d1642db4f4327ac84fe8a06f7b5221'
assert r['capabilities']['epoch']==json.loads((d/'caps.json').read_text())['epoch']
FinishReal251.note('COMPLETE',counts,'failures',r['failures'],'seconds',s['seconds'],'events sha256',hashlib.sha256((run/'events.jsonl').read_bytes()).hexdigest())
assert FinishReal251.verify()==token
signal.pidfd_send_signal(fd,signal.SIGTERM)
FinishReal251.note('TERM sent only to verified service pid',pid)
if not poll.poll(75000):raise RuntimeError('server termination not confirmed')
FinishReal251.note('SERVER_EXIT_OK')
time.sleep(3)
print(sp.check_output(['nvidia-smi','-i','0,1','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv'],text=True),flush=True)
sp.run([sys.executable,'-B',str(Path(__file__).with_name('audit_real251.py'))],cwd=ROOT,check=True)
FinishReal251.note('AUDITED')

FinishReal251.token = token
