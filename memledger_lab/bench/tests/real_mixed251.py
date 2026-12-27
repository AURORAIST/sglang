"""One isolated TP2 real-corpus benchmark. Only stop the exact child we created."""
import os,sys,subprocess as sp,socket,time,json,hashlib,urllib.request as u,csv
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[3]
LAB=ROOT/'memledger_lab'
HOME=ROOT.parent
TRACE=HOME/'dataset/mixed_trace_15k'
PY=HOME/'.venvs/memtsglang/bin/python'
PLAN=HOME/'experiment-runs/timeline-graph/plan'
PORT=31587
URL='http://127.0.0.1:'+str(PORT)
OUT=LAB/'results/real251'/sys.argv[1]
assert OUT.parent==LAB/'results/real251' and sys.argv[1].isalnum() and __debug__
OUT.mkdir(exist_ok=False)
def note(*msg):print(datetime.now(timezone.utc).isoformat(),*msg,flush=True)
def memory():
    x=sp.check_output(['nvidia-smi','-i','0,1','--query-gpu=index,memory.free,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=10)
    a=[[int(v) for v in row] for row in csv.reader(x.splitlines())]
    assert [r[0] for r in a]==[0,1]
    return a
def obs():
    a=memory()
    p=sp.check_output(['nvidia-smi','-i','0,1','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=10)
    with (OUT/'gpu.jsonl').open('a') as f:
        print(json.dumps(dict(time=time.time(),cards=a,allocations=p.splitlines())),file=f)
    return a
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(TRACE/'corpus.jsonl')==json.loads((TRACE/'manifest.json').read_text())['hashes']['corpus.jsonl']
assert sha(PLAN/'plan.jsonl')==json.loads((PLAN/'plan.json').read_text())['plan_sha256']
with socket.socket() as sock:sock.bind(('127.0.0.1',PORT))
a=obs();note('free',a)
if min(r[1] for r in a)<50000:raise RuntimeError('Insufficient TP2 memory reserve')
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0,1',MEMT_PORT=str(PORT),TP_SIZE='2',MEMT_PYTHON=str(PY),
         MEMT_MAX_SESSIONS='40',MEMT_RESIDENT_SLOTS='21',MEMT_CANDIDATE_SLOTS='2',MEMT_HOST_SLOTS='21',MEMT_KV_UNITS='3477',
         MEMT_MAX_HOST_STATE_BYTES='4294967296',MEMT_AUTO_EVICT='1',MEMT_SLOT_POLICY='lazy',MEMT_MAX_INFLIGHT_COMMITS='2',
         MEMT_KV_PRESSURE_RECLAIM='1',MEMT_FAIR_GUARD='1',MEMT_VDQ_RAW='1',MEMT_PREFILL_TILE='128',MEMT_PREFILL_GRAPH='0',
         MEMT_DECODE_GRAPH='1',MAX_RUNNING='40',MAX_TOTAL_TOKENS='131072',PREFILL_TOKENS='8192',
         MEMT_STATE_DIRECTORY=str(OUT/'state'),PYTHONDONTWRITEBYTECODE='1')
(OUT/'state').mkdir()
(OUT/'config.json').write_text(json.dumps({k:v for k,v in env.items() if os.environ.get(k)!=v},indent=2))
with (OUT/'server.log').open('x') as f:
    server=sp.Popen(['bash',str(LAB/'bench/scripts/start_nano.sh'),str(HOME/'models/MemT-1.0-Nano'),'--host','127.0.0.1'],cwd=OUT,env=env,stdin=sp.DEVNULL,stdout=f,stderr=sp.STDOUT,start_new_session=True)
note('own server pid',server.pid,'port',PORT)
def execute(name,plan):
    note('START',name,sha(plan/'plan.jsonl'))
    cmd=[str(PY),str(LAB/'pipeline.py'),'run','--url',URL,'--trace',str(TRACE),'--plan',str(plan),'--out',str(OUT/name),'--label',name]
    with (OUT/(name+'.log')).open('x') as f:
        client=sp.Popen(cmd,stdout=f,stderr=sp.STDOUT,cwd=ROOT,stdin=sp.DEVNULL)
        start=time.monotonic()
        try:
            while client.poll() is None:
                obs()
                if server.poll() is not None or time.monotonic()-start>360:raise RuntimeError('server down or benchmark timed out')
                time.sleep(4)
        finally:
            if client.poll() is None:
                client.terminate();client.wait(timeout=15)
    if client.returncode:raise RuntimeError(name+' failed')
    note('END',name,'seconds',round(time.monotonic()-start,2))
try:
    for i in range(135):
        if server.poll() is not None:raise RuntimeError('startup failed')
        if i%3==0:obs()
        if 'server is fired up' in (OUT/'server.log').read_text(errors='replace'):
            with u.urlopen(URL+'/memt/capabilities',timeout=5) as response:d=json.load(response)
            assert d.get('query_stream') and d.get('protocol')=='memt-http-v1'
            (OUT/'capabilities.json').write_text(json.dumps(d,indent=2))
            break
        time.sleep(2)
    else:raise RuntimeError('readiness timeout')
    assert 'gpu_slots=21 resident_cap=21' in (OUT/'server.log').read_text(errors='replace')
    note('READY',obs())
    execute('day',PLAN)
    rp=OUT/'revisitplan'
    with (OUT/'makeplan.log').open('x') as f:
        sp.run([str(PY),str(LAB/'pipeline.py'),'plan','--trace',str(TRACE),'--profile','multi40','--timeline','--window-hours','1','--speedup','50','--sessions-per-day','quiet=16,heavy=32','--turn-interval-ms','3000','--output-tokens','64','--arrival-seed','1211','--revisit-ms','30000','--out',str(rp)],stdout=f,stderr=sp.STDOUT,cwd=ROOT,check=True)
    def shape(p):
        return [(r['tenant'],r['session_key'],r['source'],r['arrival_ms'],[(e['op'],e['tokens']) for e in r['events']]) for r in map(json.loads,(p/'plan.jsonl').read_text().splitlines())]
    assert sorted(shape(PLAN))==sorted(shape(rp))
    execute('return',rp)
    note('DONE')
finally:
    if server.poll() is None:
        note('stopping only own child',server.pid)
        server.terminate()
        server.wait(timeout=75)
    note('SERVER_EXIT',server.returncode)

