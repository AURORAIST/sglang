"""Single serial experiment on H20 0+2. Run from memledger_lab. CPU-only until idle."""
from pathlib import Path
import os,sys,time,subprocess as sp,signal,uuid,json,csv,collections,socket,urllib.request,hashlib,math,fcntl,traceback,statistics
root=Path('/home/lxy/infra/1211')
base=root/'experiment-runs/vdq221'
plans=root/'experiment-runs/timeline-real-1798250255054230950'
trace=root/'dataset/mixed_trace_15k'
port=32621
url=f'http://127.0.0.1:{port}'
py=sys.executable
sys.path.insert(0,str(Path(__file__).resolve().parent/'python'))
from workload import Objective
meets = Objective.good
halves = Objective.halves
def save(path,data):
 tmp=path.with_suffix('.tmp')
 tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False));tmp.replace(path)
def state(phase,**kw):
 data=dict(time=time.strftime('%F %T'),phase=phase,**kw)
 save(base/'state.json',data)
 print(json.dumps(data),flush=True)
def get(path):
 with urllib.request.urlopen(url+path,timeout=3) as r:return json.load(r)
def cards():
 return [list(map(int,x.split(','))) for x in sp.check_output(['nvidia-smi','-i','0,2','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],timeout=12,text=True).strip().splitlines()]
def pids():
 return [int(x.strip()) for x in sp.check_output(['nvidia-smi','-i','0,2','--query-compute-apps=pid','--format=csv,noheader,nounits'],timeout=12,text=True).splitlines() if x.strip()]
def idle():
 g=cards()
 return len(g)==2 and {r[0] for r in g}=={0,2} and all(m<50 and u==0 for _,m,u in g) and not pids()
def ours(pid,tag):
 try:return ('VDQ_RUN_TAG='+tag).encode() in Path(f'/proc/{pid}/environ').read_bytes().split(b'\0')
 except FileNotFoundError:return True
 except PermissionError:return False
def stop(p):
 if p and p.poll() is None:
  # Only the isolated process group created by this invocation.
  if os.getpgid(p.pid)!=p.pid:raise RuntimeError('unexpected process group')
  os.killpg(p.pid,signal.SIGTERM)
  try:p.wait(45)
  except sp.TimeoutExpired:
   if p.poll() is None:os.killpg(p.pid,signal.SIGKILL)
   p.wait()
class Interference(Exception):pass
def watch(proc,tag,d):
 if proc.poll() is not None:raise RuntimeError('server exited '+str(proc.returncode))
 if any(not ours(pid,tag) for pid in pids()):raise Interference('unrelated compute job')
 with (d/'gpu.csv').open('a') as f:
  for g in cards():csv.writer(f).writerow([time.time(),*g])
def run_client(server,tag,d,name,flags,limit):
 cmd=[py,'pipeline.py','run','--trace',str(trace),'--out',str(d/name),'--url',url,'--timeout','240','--label',name,*flags]
 save(d/(name+'.cmd.json'),cmd)
 with (d/(name+'.log')).open('w') as log:
  cl=sp.Popen(cmd,stdout=log,stderr=sp.STDOUT,start_new_session=True)
  t=last=time.monotonic();size=-1
  try:
   while cl.poll() is None:
    watch(server,tag,d)
    f=d/name/'events.jsonl'
    n=f.stat().st_size if f.exists() else 0
    if n!=size:last=time.monotonic();size=n
    if time.monotonic()-t>limit or time.monotonic()-last>360:raise TimeoutError(name)
    time.sleep(5)
   if cl.returncode:
    folder=d/name
    if (folder/'summary.json').is_file():
     save(d/(name+'.incomplete.json'),summarize(folder))
    raise RuntimeError(name+' failed '+str(cl.returncode))
  finally:stop(cl)
 return d/name
def read(f):return json.loads(f.read_text())
def summarize(d):
 plan=read(d/'plan.json');run=read(d/'run.json');summary=read(d/'summary.json')['rows'][0]
 events=list(map(json.loads,(d/'events.jsonl').read_text().splitlines()))
 qs=[e for e in events if e['op']=='query' and e['ok']]
 cs=[e for e in events if e['op']=='commit' and e['ok']]
 valid=bool(run['complete'] and not run['failures'] and len(qs)==plan['counts']['query'] and len(cs)==plan['counts']['commit'])
 demand=collections.Counter()
 for row in map(json.loads,(d/'plan.jsonl').read_text().splitlines()):
  demand[row['tenant']]+=sum(e['op']=='query' for e in row['events'])
 assert sum(demand.values())==plan['counts']['query']
 if not run.get('seconds'):raise ValueError("missing measured wall time")
 def pct(a,f=.95):return sorted(a)[math.ceil(len(a)*f)-1] if a else None
 def metric(q,planned):
  t=[e['first_token_ms']-e['start_ms'] for e in q]
  u=[e['planned_ttft_ms'] for e in q]
  gaps=[g for e in q for g in e['gaps_ms']]
  good=sum(meets(e,summary['slo_ttft_target_ms'],summary['slo_gap_target_ms'],summary.get('slo_profile','fixed')) for e in q)
  return dict(n=len(q),ttft50=pct(t,.5),ttft95=pct(t),ttft99=pct(t,.99),planned95=pct(u),late=sum(not halves(e,summary['slo_ttft_target_ms'],summary['slo_gap_target_ms'],summary.get('slo_profile','fixed'))[0] for e in q),gap95=pct(gaps),gap99=pct(gaps,.99),good=good,rate=good/planned if planned else None,planned=planned,unsuccessful=planned-len(q))
 by={t:metric([e for e in qs if e['tenant']==t],n) for t,n in demand.items() if n}
 save(d/'tenants221.json',by)
 m=metric(qs,plan['counts']['query'])
 assert m['good']==summary['slo_attaining_queries']
 m['complete']=valid
 vdq=read(d/'after.json').get('/memt/vdq',{})
 save(d/'vdq221.json',vdq)
 return dict(**m,qps=len(qs)/run['seconds'],goodput=m['good']/run['seconds'],worst_rate=min(t['rate'] for t in by.values()),worst99=max((t['ttft99'] for t in by.values() if t['ttft99'] is not None),default=None),commits=len(cs),commit95=pct([e['duration_ms'] for e in cs]),chains=sum(e.get('chain_rows',0)>1 for e in cs),returns=sum('resume_version' in e for e in qs),plan=plan['plan_sha256'],migration=summary.get('migration_group_bytes'),kv_hit=summary.get('token_hit_rate'))
def experiment(d,arm,scene):
 tag=uuid.uuid4().hex
 d.mkdir(parents=True)
 cfg=dict(VDQ_RUN_TAG=tag,CUDA_VISIBLE_DEVICES='0,2',TP_SIZE='2',MEMT_PYTHON=py,MEMT_PORT=str(port),MEMT_STATE_DIRECTORY=str(d/'state'),MEMT_RESIDENT_SLOTS='4',MEMT_MAX_SESSIONS='40',MEMT_MAX_GPU_PUBLISHED_SLOTS='4',MEMT_HOST_SLOTS='40',MEMT_MAX_HOST_STATE_BYTES='4294967296',MEMT_MAX_INFLIGHT_COMMITS='2',MEMT_CANDIDATE_SLOTS='2',MEMT_AUTO_EVICT='1',MEMT_SLOT_POLICY='lazy',MEMT_KV_PRESSURE_RECLAIM='1',MEMT_PREFILL_TILE='0',MAX_RUNNING='8',MAX_TOTAL_TOKENS='65536',MEM_FRACTION='0.65',MEMT_POLICY='lru' if arm in ('base','no_storage') else 'vdq',MEMT_FAIR_GUARD=str(int(arm not in ('base','no_guard'))),MEMT_VDQ='1',MEMT_VDQ_RAW=str(int(arm not in ('base','no_storage'))),MEMT_VDQ_COST_AWARE='1',MEMT_VDQ_PHYSICAL_KV=str(int(arm not in ('base','no_storage'))),MEMT_VDQ_MULTIVERSION=str(int(arm not in ('base','no_plan'))),HF_HUB_OFFLINE='1')
 save(d/'cfg.json',cfg)
 with socket.socket() as sock:sock.bind(('127.0.0.1',port))
 if not idle():raise Interference('before launch')
 with (d/'server.log').open('w') as log:
  p=sp.Popen(['bash','bench/scripts/start_nano.sh',str(root/'models/MemT-1.0-Nano')],env={**os.environ,**cfg},stdout=log,stderr=sp.STDOUT,start_new_session=True)
  try:
   state('loading',directory=str(d),pid=p.pid)
   for _ in range(180):
    watch(p,tag,d)
    try:
     if get('/memt/capabilities').get('protocol')=='memt-http-v1':break
    except OSError:pass
    time.sleep(5)
   else:raise TimeoutError('loading')
   time.sleep(8)
   active=pids()
   if not active or not all(ours(i,tag) for i in active):raise Interference('device ownership')
   extra=['--arrived-plans'] if cfg['MEMT_VDQ_MULTIVERSION']=='1' else []
   state('warmup',directory=str(d))
   warm=run_client(p,tag,d,'warm',['--profile','contend','--timeline','--speedup','10000000','--turn-interval-ms','1','--commit-every','1','--output-tokens','4','--max-lanes','2','--sessions-per-day','quiet=1,heavy=1',*extra],900)
   m=summarize(warm);save(d/'warm.json',m)
   if not m['complete']:raise RuntimeError('incomplete warmup')
   outs={str((e['session_key'],e['turn'])):e['output_sha256'] for e in map(json.loads,(warm/'events.jsonl').read_text().splitlines()) if e['op']=='query'}
   ref=base/'reference.json'
   if not ref.exists():save(ref,outs)
   if read(ref)!=outs:raise RuntimeError('warm token mismatch')
   if extra and not m['chains']:raise RuntimeError('no arrived plan exercised')
   state('running',directory=str(d),arm=arm,scene=scene)
   f=run_client(p,tag,d,'data',['--plan',str(plans/scene),*extra],14400)
   watch(p,tag,d)
   result=summarize(f)
   assert result['plan']==read(plans/scene/'plan.json')['plan_sha256']
   if not result['complete']:
    save(d/'incomplete.json',result)
    raise RuntimeError('incomplete trial, retained for audit')
   save(d/'result.json',result)
  finally:stop(p)
def main():
 lock=(base/'job.lock').open('w')
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 arms=['base','no_plan','no_storage','no_guard','full']
 scenes=['day','skew','return']
 jobs=[(rep,sc,arm) for rep in range(2) for sc in (scenes if not rep else scenes[::-1]) for arm in (arms if not rep else arms[::-1])]
 save(base/'jobs.json',jobs)
 for rep,sc,arm in jobs:
  prefix=f'{rep}-{sc}-{arm}'
  if list(base.glob(prefix+'-*/result.json')):continue
  while True:
   state('waiting_for_both_idle',next=prefix,devices=cards())
   count=0
   while count<4:
    count=count+1 if idle() else 0
    if count<4:time.sleep(20 if count else 60)
   d=base/(prefix+'-'+str(time.time_ns()))
   try:experiment(d,arm,sc);break
   except Interference as e:save(d/'excluded.json',str(e))
 state('complete',runs=len(jobs))
if __name__=='__main__':
 try:main()
 except Exception as e:
  state('failed',reason=str(e),traceback=traceback.format_exc());raise
