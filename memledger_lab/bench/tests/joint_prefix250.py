"""Section 250. Replay a chronological prefix of release-edge interventions offline."""
import csv, hashlib, json, os, sys, time, io, gzip
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
    raise RuntimeError("CPU isolation and assertions required")
os.chdir(ROOT)
sys.path.insert(0,str(ROOT.parent/'sglang-0.5.16/python'))
import sglang.srt,torch
sglang.srt.__path__=[str(ROOT/'overlay/python/sglang/srt'),*sglang.srt.__path__]
import release_opportunity_g4 as g
ARCH=ROOT/'memledger_lab/results/opportunity249/factorial'
OUT=ROOT/'memledger_lab/results/joint250'
SCENES=('day','skew','return')
def ref(scene):
    p=json.loads((ARCH/'cost'/f'{scene}.json').read_text())
    assert (p['profile'],p['gap_ms'],p['fixed_us'],p['objective'])==('length',120,10,'slack_fit')
    folder=next(f.parent for f in g.ARCH.parent.parent.glob(f'timeline-real-*/{scene}/plan.jsonl')
                if hashlib.sha256(f.read_bytes()).hexdigest()==p['plan_sha256'])
    return p,folder

def chosen(rows):
    return [(float(x['time_ms']),x['original'],x['alternative']) for x in rows if int(x['chosen'])]

class Prefix(g.Opportunity):
    def __init__(self,scene,cap):
        super().__init__(scene,'cost',csv.writer(io.StringIO()))
        self.cap=cap
    def select(self,*args):
        if self.c['changed']>=self.cap:
            return self.prior(*args)
        return super().select(*args)

class Clock:
    def __init__(self): self.events={}
    def arrive(self,r,e,t,pub,hit): self.events[r.rid]=[r.arrival*1000,t*1000]
    def admit(self,r,t): self.events[r.rid].append(t*1000)
    def done(self,r,t): self.events[r.rid].append(t*1000)
    def start(self,*a):pass
    def first(self,*a):pass
    def step(self,*a):pass

def run(scene):
    p,folder=ref(scene)
    with (ARCH/'cost'/f'{scene}.offers').open() as f: pivots=chosen(csv.DictReader(f))
    path=OUT/'prefix'
    path.mkdir(parents=True,exist_ok=True)
    for cap in range(1,len(pivots)):
        dest=path/f'{scene}-{cap:02}.json.gz'
        if dest.exists():
            with gzip.open(dest,'rt') as f:
                assert json.load(f)['pivots']==[list(z) for z in pivots[:cap]]
            continue
        start=time.monotonic()
        obs=Prefix(scene,cap)
        clock=Clock()
        stats,m=g.replay(folder,'slack_fit',10.,profile='length',gap_ms=120.,trace=clock,placement=obs)
        assert chosen(obs.offers)==pivots[:cap]
        assert m['plan_sha256']==p['plan_sha256'] and m['commits']==1416 and len(stats)==3584
        assert len(clock.events)==5000 and all(len(v)==4 for v in clock.events.values())
        for tenant,rid,ttft,gap in stats: clock.events[rid].extend([ttft,gap])
        payload=dict(pivots=pivots[:cap],meta=m,events=clock.events)
        tmp=dest.with_suffix('.part')
        with gzip.open(tmp,'wt',compresslevel=2) as f: json.dump(payload,f,separators=(',',':'))
        tmp.replace(dest)
        print(scene,cap,3584-m['observed_bad'],round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
    assert hashlib.sha256(Path(g.__file__).read_bytes()).hexdigest()=='bad2a7774ac0993c3422434757d1d2ad367d395e467bdce031efd5ba37fb90bc'
    for scene in SCENES: run(scene)

