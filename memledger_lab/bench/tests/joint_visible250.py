"""Offline G5: project both legal last-slot admissions for the entire visible set.
No trace lookahead. All times internal to this module are milliseconds.
"""
from dataclasses import dataclass
import csv, io, json, sys, hashlib
from collections import Counter
from joint_prefix250 import JointPrefix250
ARCH = JointPrefix250.ARCH
OUT = JointPrefix250.OUT
SCENES = JointPrefix250.SCENES
ref = JointPrefix250.ref
g = JointPrefix250.g
from pathlib import Path
TOL=1e-6
ROUND=12.01

class JointVisible250:
    JointPrefix250 = JointPrefix250
    ARCH = ARCH
    Counter = Counter
    OUT = OUT
    Path = Path
    ROUND = ROUND
    SCENES = SCENES
    TOL = TOL
    csv = csv
    dataclass = dataclass
    g = g
    hashlib = hashlib
    io = io
    json = json
    ref = ref
    sys = sys

    @dataclass(frozen=True)
    class Work:
        resident:bool
        read:int
        rebuild:int
        extend:float
        publish:float
        mandatory_write:int

        @property
        def floor(self):
            # A write forced in the next position cannot be charged to everyone.
            return self.extend+self.publish+.01+20*self.read
        @property
        def first(self):
            return self.floor+20*self.mandatory_write


    @staticmethod
    def project(r,device,host,clean,held,idle):
        s=r.sid
        prefix=idle.get(s) if not r.commit else None
        if prefix: assert prefix[0]==r.version and 0<prefix[1]<r.n
        n=r.n-(prefix[1] if prefix else 0)
        write=int(s not in device and len(device)==4 and not (clean-held))
        return JointVisible250.Work(s in device,int(s in host),int(n>64),30. if n<=64 else 60.,
                    20. if r.commit else 0.,write)


    @staticmethod
    def transition(j,victim,reclaim,device,host,clean,idle):
        d,h,c,x=set(device),set(host),set(clean),dict(idle)
        assert not (d&h) and c<=d
        if victim is not None:
            assert j.sid not in d and victim in d and len(d)==4
            d.remove(victim)
            c.discard(victim)
            h.add(victim)
        if j.sid in h:
            h.remove(j.sid)
            c.add(j.sid)
        d.add(j.sid)
        for s in reclaim: x.pop(s)
        x.pop(j.sid,None)
        assert len(d)<=4 and not d&h and c<=d and len(h)+len(c)<=40
        return d,h,c,x


    @staticmethod
    def decision(mode,x):
        if mode=='shadow':return 'pass'
        if mode not in ('progress','joint'):raise ValueError(mode)
        if x['new_late']:return 'query'
        if x['lost_gap_option']:return 'decode'
        if x['commit_slower']:return 'commit'
        if mode=='joint' and x['third'] and x['rest_B_ms']>x['rest_A_ms']+JointVisible250.TOL:
            return 'backlog'
        return 'pass'


    class Joint(g.Opportunity):
        def __init__(self,scene,mode,log):
            super().__init__(scene,'cost',log)
            self.mode250=mode
            self.windows=[]
            self.people=[]
        def quote(self,p,now,queue,live,gpu,host,replica,freq,last):
            super().quote(p,now,queue,live,gpu,host,replica,freq,last)
            self.snap=(queue,gpu,host,replica)
        def select(self,heads,live,selected,now,allow_decode):
            start=len(self.offers)
            pick=super().select(heads,live,selected,now,allow_decode)
            if self.waiting_for_accept is None:return pick
            (row,)=[r for r in self.offers[start:] if r['chosen']]
            a=next(h for h in heads if h.req.rid==row['original'])
            assert self.waiting_for_accept==pick.req.rid==row['alternative']
            window,people=self.inspect(a.req,pick.req,row,live,now)
            code=JointVisible250.decision(self.mode250,window)
            window['decision']=code
            self.windows.append(window)
            self.people.extend(people)
            if code=='pass':return pick
            # G4 has logged an offer but neither dispatch nor reserve has happened.
            self.c['changed']-=1
            self.changed.remove(pick.req.rid)
            row['chosen']=0
            self.waiting_for_accept=None
            return a

        def inspect(self,a,b,row,live,now):
            queue,gpu,host,replica=self.snap
            assert len(live)==2 and len({r.sid for r in queue})==len(queue)
            assert not {r.sid for r in queue}&{r.sid for r in live}
            assert all(gpu[s]==v for s,v in replica.items())
            rest=[y for y in queue if y is not a and y is not b]
            assert len(rest)+2==len(queue)
            m=row['rounds']
            t=now*1000
            key=dict(scene=self.scene,arm=self.mode250,k=len(self.windows)+1,time_ms=round(t,6),
                     original=a.rid,alternative=b.rid)
            w=dict(**key,third=len(rest),commits=sum(r.commit for r in rest),
                   active=' '.join(x.rid for x in live),rounds=m)
            branch={}
            for tag,j,z,cost in [('A',a,b,row['original_ms']),('B',b,a,row['alt_ms'])]:
                q=self.p.quotes.get(j.rid,{})
                v=q.get('victim')
                d,h,c,x=JointVisible250.transition(j,v,self.victims[j.rid],gpu,host,replica,self.idle_state)
                held={r.sid for r in live if 64-len(r.output_ids)>m}
                if m<63: held.add(j.sid)
                assert held<=d
                at=t+cost+m*JointVisible250.ROUND
                after={r.rid:JointVisible250.project(r,d,h,c,held,x) for r in [*rest,z]}
                branch[tag]=(at,after)
                w['victim_'+tag]=v or ''
                w['open_'+tag+'_ms']=round(at,6)
                w['first_'+tag+'_ms']=cost
                w['rest_'+tag+'_ms']=round(sum(o.floor for o in after.values()),6)
                w['reads_'+tag]=sum(o.read for o in after.values())
                w['pending_'+tag+'_ms']=round(after[z.rid].floor,6)
                w['pending_read_'+tag]=after[z.rid].read
                w['nextgap_'+tag+'_ms']=round(max(t+cost+JointVisible250.ROUND-r.last*1000 for r in live),6)
                w['active_unsafe_'+tag]=int(w['nextgap_'+tag+'_ms']>120+JointVisible250.TOL)
            assert not w['active_unsafe_B'] and w['open_B_ms']<=w['open_A_ms']+JointVisible250.TOL
            people=[]
            for y in rest:
                due=None if y.commit else 1000*y.arrival+self.p.params.first_ms(y)
                e=dict(**key,id=y.rid,commit=int(y.commit),deadline_ms='' if y.commit else round(due,6))
                for tag,(at,after) in branch.items():
                    o=after[y.rid]
                    e['read_'+tag]=o.read
                    e['write_'+tag]=o.mandatory_write
                    e['service_'+tag+'_ms']=round(o.first,6)
                    e['finish_'+tag+'_ms']=round(at+o.first,6)
                    e['fit_'+tag]=int(due is not None and at+o.first<=due+JointVisible250.TOL)
                    e['gap_fit_'+tag]=int(o.first+JointVisible250.ROUND<=120+JointVisible250.TOL)
                    e['victim_'+tag]=int(w['victim_'+tag]==y.sid)
                e['delta_ms']=round(e['finish_B_ms']-e['finish_A_ms'],6)
                people.append(e)
            w['new_late']=sum(e['fit_A']>e['fit_B'] for e in people)
            w['lost_gap_option']=sum(e['gap_fit_A']>e['gap_fit_B'] for e in people)
            w['commit_slower']=sum(e['commit'] and e['delta_ms']>JointVisible250.TOL for e in people)
            w['total_delta_ms']=round(w['first_B_ms']+w['rest_B_ms']-w['first_A_ms']-w['rest_A_ms'],6)
            return w,people


    @staticmethod
    def run(mode,scene):
        prev,folder=JointVisible250.ref(scene)
        path=JointVisible250.OUT/mode/scene
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.with_suffix('.actions').open('x',newline='') as f:
            writer=JointVisible250.csv.writer(f)
            writer.writerow('trigger action session version prefix freed_tokens freed_slots'.split())
            obs=JointVisible250.Joint(scene,mode,writer)
            trace=JointVisible250.g.Trace(path)
            stats,m=JointVisible250.g.replay(folder,'slack_fit',10.,profile='length',gap_ms=120.,trace=trace,placement=obs)
            trace.save(path,stats,m)
        assert (obs.limits.mamba,obs.limits.kv,obs.limits.host)==(3,65536,40)
        assert m['plan_sha256']==prev['plan_sha256'] and m['commits']==1416 and len(stats)==3584
        events=JointVisible250.g.table(path.with_suffix('.events'))
        assert len(events)==5000
        for w in obs.windows:
            tag='B' if w['decision']=='pass' else 'A'
            rid=w['alternative' if tag=='B' else 'original']
            assert abs(1000*float(events[rid]['admit'])-w['time_ms']-.01)<1e-5
            active=[rid]+w['active'].split()
            end=min(float(events[x]['end'])*1000 for x in active)
            assert abs(end-w['open_'+tag+'_ms'])<1e-5
            nxt=min((float(e['admit'])*1000,i) for i,e in events.items() if float(e['admit'])*1000>w['time_ms']+.02)
            assert nxt[0]+JointVisible250.TOL>=end+.01
            w['next_id']=nxt[1]
            w['next_commit']=int(events[nxt[1]]['commit'])
            w['next_seen']=int(float(events[nxt[1]]['seen'])*1000<=w['time_ms']+JointVisible250.TOL)
            w['next_delay_ms']=round(nxt[0]-end-.01,6)
        if mode=='shadow':
            for ext in ('.csv','.events','.actions'):
                assert path.with_suffix(ext).read_bytes()==(JointVisible250.ARCH/'cost'/scene).with_suffix(ext).read_bytes(),ext
        JointVisible250.g.write(path.with_suffix('.windows'),obs.windows)
        JointVisible250.g.write(path.with_suffix('.people'),obs.people)
        print(mode,scene,3584-m['observed_bad'],obs.c['changed'],JointVisible250.Counter(w['decision'] for w in obs.windows),
            'progress',JointVisible250.Counter(JointVisible250.decision('progress',w) for w in obs.windows),
            'joint',JointVisible250.Counter(JointVisible250.decision('joint',w) for w in obs.windows),flush=True)


if __name__=='__main__':
    for mode in sys.argv[1:]:
        assert mode in ('shadow','joint','progress')
        for scene in SCENES:JointVisible250.run(mode,scene)

