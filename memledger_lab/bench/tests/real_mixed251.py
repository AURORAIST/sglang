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
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0,1',MEMT_PORT=str(PORT),TP_SIZE='2',MEMT_PYTHON=str(PY),
         MEMT_MAX_SESSIONS='40',MEMT_RESIDENT_SLOTS='21',MEMT_CANDIDATE_SLOTS='2',MEMT_HOST_SLOTS='21',MEMT_KV_UNITS='3477',
         MEMT_MAX_HOST_STATE_BYTES='4294967296',MEMT_AUTO_EVICT='1',MEMT_SLOT_POLICY='lazy',MEMT_MAX_INFLIGHT_COMMITS='2',
         MEMT_KV_PRESSURE_RECLAIM='1',MEMT_FAIR_GUARD='1',MEMT_VDQ_RAW='1',MEMT_PREFILL_TILE='128',MEMT_PREFILL_GRAPH='0',
         MEMT_DECODE_GRAPH='1',MAX_RUNNING='40',MAX_TOTAL_TOKENS='131072',PREFILL_TOKENS='8192',
         MEMT_STATE_DIRECTORY=str(OUT/'state'),PYTHONDONTWRITEBYTECODE='1')
class RealMixed251:
    HOME = HOME
    LAB = LAB
    OUT = OUT
    PLAN = PLAN
    PORT = PORT
    PY = PY
    Path = Path
    ROOT = ROOT
    TRACE = TRACE
    URL = URL
    csv = csv
    datetime = datetime
    env = env
    hashlib = hashlib
    json = json
    os = os
    socket = socket
    sp = sp
    sys = sys
    time = time
    timezone = timezone
    u = u

    @staticmethod
    def note(*msg):print(RealMixed251.datetime.now(RealMixed251.timezone.utc).isoformat(),*msg,flush=True)

    @staticmethod
    def memory():
        x=RealMixed251.sp.check_output(['nvidia-smi','-i','0,1','--query-gpu=index,memory.free,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=10)
        a=[[int(v) for v in row] for row in RealMixed251.csv.reader(x.splitlines())]
        assert [r[0] for r in a]==[0,1]
        return a

    @staticmethod
    def obs():
        a=RealMixed251.memory()
        p=RealMixed251.sp.check_output(['nvidia-smi','-i','0,1','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=10)
        with (RealMixed251.OUT/'gpu.jsonl').open('a') as f:
            print(RealMixed251.json.dumps(dict(time=RealMixed251.time.time(),cards=a,allocations=p.splitlines())),file=f)
        return a

    @staticmethod
    def sha(p):return RealMixed251.hashlib.sha256(p.read_bytes()).hexdigest()

    @staticmethod
    def execute(name,plan):
        RealMixed251.note('START',name,RealMixed251.sha(plan/'plan.jsonl'))
        cmd=[str(RealMixed251.PY),str(RealMixed251.LAB/'pipeline.py'),'run','--url',RealMixed251.URL,'--trace',str(RealMixed251.TRACE),'--plan',str(plan),'--out',str(RealMixed251.OUT/name),'--label',name]
        with (RealMixed251.OUT/(name+'.log')).open('x') as f:
            client=RealMixed251.sp.Popen(cmd,stdout=f,stderr=RealMixed251.sp.STDOUT,cwd=RealMixed251.ROOT,stdin=RealMixed251.sp.DEVNULL)
            start=RealMixed251.time.monotonic()
            try:
                while client.poll() is None:
                    RealMixed251.obs()
                    if server.poll() is not None or RealMixed251.time.monotonic()-start>360:raise RuntimeError('server down or benchmark timed out')
                    RealMixed251.time.sleep(4)
            finally:
                if client.poll() is None:
                    client.terminate();client.wait(timeout=15)
        if client.returncode:raise RuntimeError(name+' failed')
        RealMixed251.note('END',name,'seconds',round(RealMixed251.time.monotonic()-start,2))

assert RealMixed251.sha(TRACE/'corpus.jsonl')==json.loads((TRACE/'manifest.json').read_text())['hashes']['corpus.jsonl']
assert RealMixed251.sha(PLAN/'plan.jsonl')==json.loads((PLAN/'plan.json').read_text())['plan_sha256']
with socket.socket() as sock:sock.bind(('127.0.0.1',PORT))
a=RealMixed251.obs();RealMixed251.note('free',a)
a=RealMixed251.obs();RealMixed251.note('free',a)
if min(r[1] for r in a)<50000:raise RuntimeError('Insufficient TP2 memory reserve')
(OUT/'state').mkdir()
(OUT/'config.json').write_text(json.dumps({k:v for k,v in env.items() if os.environ.get(k)!=v},indent=2))
with (OUT/'server.log').open('x') as f:
    server=sp.Popen(['bash',str(LAB/'bench/scripts/start_nano.sh'),str(HOME/'models/MemT-1.0-Nano'),'--host','127.0.0.1'],cwd=OUT,env=env,stdin=sp.DEVNULL,stdout=f,stderr=sp.STDOUT,start_new_session=True)
RealMixed251.note('own server pid',server.pid,'port',PORT)
try:
    for i in range(135):
        if server.poll() is not None:raise RuntimeError('startup failed')
        if i%3==0:RealMixed251.obs()
        if 'server is fired up' in (OUT/'server.log').read_text(errors='replace'):
            with u.urlopen(URL+'/memt/capabilities',timeout=5) as response:d=json.load(response)
            assert d.get('query_stream') and d.get('protocol')=='memt-http-v1'
            (OUT/'capabilities.json').write_text(json.dumps(d,indent=2))
            break
        time.sleep(2)
    else:raise RuntimeError('readiness timeout')
    assert 'gpu_slots=21 resident_cap=21' in (OUT/'server.log').read_text(errors='replace')
    RealMixed251.note('READY',RealMixed251.obs())
    RealMixed251.execute('day',PLAN)
    rp=OUT/'revisitplan'
    with (OUT/'makeplan.log').open('x') as f:
        sp.run([str(PY),str(LAB/'pipeline.py'),'plan','--trace',str(TRACE),'--profile','multi40','--timeline','--window-hours','1','--speedup','50','--sessions-per-day','quiet=16,heavy=32','--turn-interval-ms','3000','--output-tokens','64','--arrival-seed','1211','--revisit-ms','30000','--out',str(rp)],stdout=f,stderr=sp.STDOUT,cwd=ROOT,check=True)
    def shape(p):
        return [(r['tenant'],r['session_key'],r['source'],r['arrival_ms'],[(e['op'],e['tokens']) for e in r['events']]) for r in map(json.loads,(p/'plan.jsonl').read_text().splitlines())]
    assert sorted(shape(PLAN))==sorted(shape(rp))
    RealMixed251.execute('return',rp)
    RealMixed251.note('DONE')
finally:
    if server.poll() is None:
        RealMixed251.note('stopping only own child',server.pid)
        server.terminate()
        server.wait(timeout=75)
    RealMixed251.note('SERVER_EXIT',server.returncode)

RealMixed251.a = a
