"""Read-only verification of frozen G4 and G5 CPU replay results, from the project root."""
from joint_prefix250 import JointPrefix250
g = JointPrefix250.g
SCENES = JointPrefix250.SCENES
OUT = JointPrefix250.OUT
ARCH = JointPrefix250.ARCH
torch = JointPrefix250.torch
import csv,gzip,json,math
from collections import Counter

class VerifyJoint250:
    JointPrefix250 = JointPrefix250
    ARCH = ARCH
    Counter = Counter
    OUT = OUT
    SCENES = SCENES
    csv = csv
    g = g
    gzip = gzip
    json = json
    math = math
    torch = torch

    @staticmethod
    def rows(path):
        with path.open() as f:return list(VerifyJoint250.csv.DictReader(f))

    @staticmethod
    def pct(seq):
        return round(sorted(seq)[VerifyJoint250.math.ceil(len(seq)*.99)-1],5)


    @staticmethod
    def check():
        counts=VerifyJoint250.Counter()
        for scene in VerifyJoint250.SCENES:
            years={}
            for arm in ('base','cost','shadow','progress','joint','cohort'):
                stem=(VerifyJoint250.ARCH if arm in ('base','cost') else VerifyJoint250.OUT)/arm/scene
                meta=VerifyJoint250.json.loads(stem.with_suffix('.json').read_text())
                assert (meta['profile'],meta['fixed_us'],meta['gap_ms'],meta['objective'])==('length',10.,120.,'slack_fit')
                events=VerifyJoint250.g.table(stem.with_suffix('.events'))
                q=VerifyJoint250.g.table(stem.with_suffix('.csv'))
                assert len(q)==3584 and len(events)==5000 and meta['commits']==1416
                if arm=='base':
                    plan=meta['plan_sha256']
                    limits={r:VerifyJoint250.g.ttft_budget_ms(int(events[r]['n']),120,'length') for r in q}
                assert plan==meta['plan_sha256'] and limits.keys()==q.keys()
                y={r:int(float(x['ttft_ms'])<=limits[r] and float(x['max_gap_ms'])<=120.) for r,x in q.items()}
                assert sum(y.values())==3584-meta['observed_bad']
                years[arm]=y
                print(arm,scene,sum(y.values()),VerifyJoint250.pct([float(x['ttft_ms']) for x in q.values()]),VerifyJoint250.pct([(float(x['end'])-float(x['release']))*1000 for x in events.values() if x['commit']=='1']))
                counts[arm]+=sum(y.values())
                if arm in ('base','cost'):
                    for suffix in ('.events','.actions','.csv'):
                        src=(VerifyJoint250.g.ARCH/scene if arm=='base' else VerifyJoint250.OUT/'shadow'/scene).with_suffix(suffix)
                        assert stem.with_suffix(suffix).read_bytes()==src.read_bytes()
                if arm=='cost':last={i:[float(e[s])*1000 for s in ('release','seen','admit','end')] for i,e in events.items()}
            windows=VerifyJoint250.rows((VerifyJoint250.OUT/'shadow'/scene).with_suffix('.windows'))
            people=VerifyJoint250.rows((VerifyJoint250.OUT/'shadow'/scene).with_suffix('.people'))
            prev=years['base']
            for j,w in enumerate(windows,1):
                t=float(w['time_ms'])
                if j==len(windows):
                    events=last
                    y=years['cost']
                else:
                    with VerifyJoint250.gzip.open(VerifyJoint250.OUT/'prefix'/f'{scene}-{j:02}.json.gz','rt') as f:data=VerifyJoint250.json.load(f)
                    assert data['meta']['plan_sha256']==plan
                    assert data['pivots']==[[float(k['time_ms']),k['original'],k['alternative']] for k in windows[:j]]
                    events=data['events']
                    y={r:int(events[r][4]<=limits[r] and events[r][5]<=120.) for r in limits}
                    assert sum(y.values())==3584-data['meta']['observed_bad']
                if j==1:
                    initial=VerifyJoint250.g.table((VerifyJoint250.ARCH/'base'/scene).with_suffix('.events'))
                    past={i:[float(e[s])*1000 for s in ('release','seen','admit','end')] for i,e in initial.items()}
                assert set(past)==set(events)
                def following(ev,tag):
                    order=sorted((e[2],i) for i,e in ev.items() if e[2]>t+1e-5)
                    assert order[0][1]==w['original' if tag=='A' else 'alternative']
                    free=min(ev[i][3] for i in w['active'].split()+[order[0][1]])
                    assert abs(free-float(w['open_'+tag+'_ms']))<1e-4
                    return order[1][1]
                x,z=following(past,'A'),following(events,'B')
                counts['different_next']+=int(x!=z)
                counts['commit_query']+=int(x not in limits and z in limits)
                for p in people:
                    if int(p['k'])!=j or p['commit']!='1':continue
                    idx=p['id']
                    late=events[idx][3]>past[idx][3]+1e-5
                    counts['commit_seen']+=1
                    counts['delay']+=int(late)
                    counts['caught']+=int(late and float(p['delta_ms'])>0)
                for rid in y:
                    diff=y[rid]-prev[rid]
                    if diff==-1:
                        counts['loss']+=1
                        assert events[rid][0]>t
                    if diff==1: counts['saved']+=1
                assert y[w['alternative']]-prev[w['alternative']]==1
                prev=y
                past=events
        print(dict(counts))
        assert [counts[k] for k in 'base cost shadow progress joint cohort different_next commit_query commit_seen delay caught loss saved'.split()]==[6995,7014,7014,7008,6997,7005,21,8,81,41,2,112,131]
        assert not VerifyJoint250.torch.cuda.is_initialized()
        print('PASS frozen archives, 37 prefixes, 40 adjacent contrasts, 3 ablations, CPU only')

if __name__=='__main__':VerifyJoint250.check()
