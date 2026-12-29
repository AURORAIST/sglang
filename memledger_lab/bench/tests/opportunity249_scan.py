"""Chapter 249 diagnostic. Count re-entry opportunities without changing choice."""
import csv, json, os, io, hashlib
from collections import Counter
from pathlib import Path
from retained236 import Retained236
Retained = Retained236.Retained
replay = Retained236.replay
Trace = Retained236.Trace

class Opportunity249Scan:
    Retained236 = Retained236
    Counter = Counter
    Path = Path
    Retained = Retained
    Trace = Trace
    csv = csv
    hashlib = hashlib
    io = io
    json = json
    os = os
    replay = replay

    class Scan(Retained):
        def __init__(self, scene, log):
            super().__init__('control', log)
            self.scene=scene
            self.prev_blocked=set()
            self.blocked_waves=Opportunity249Scan.Counter()
            self.transition=set()
            self.stats=Opportunity249Scan.Counter()
            self.rows=[]
            self.original=None

        def quote(self,p,now,queue,live,gpu,host,replica,freq,last):
            before=set(self.prev_blocked)
            super().quote(p,now,queue,live,gpu,host,replica,freq,last)
            current={r.rid for r in queue if not r.commit and r.rid in self.reasons}
            arrived=current-before
            for rid in arrived:
                self.blocked_waves[rid]+=1
            self.transition=(before-current) & {r.rid for r in queue if not r.commit}
            self.prev_blocked=current
            self.stats['blocked_to_fits'] += len(self.transition)
            self.stats['blocked_waves_started'] += len(arrived)
            if self.original is None:
                self.original=p.planner._select
                p.planner._select=self.select

        def select(self,heads,live,selected,now,allow_decode):
            h=self.original(heads,live,selected,now,allow_decode)
            back=[x for x in heads if x.req.rid in self.transition]
            self.stats["heads"]+=len(back)
            if back:
                self.stats["live_"+str(len(live))]+=len(back)
                self.stats["orig_"+("decode" if h is None else "commit" if h.commit else "read")]+=len(back)
                self.stats["chosen"]+=sum(x is h for x in back)
                self.stats["time_left"]+=sum(x.deadline>=now+.03001-1e-9 for x in back)
                self.stats["viable"]+=sum(x.deadline>=now+x.charge-1e-9 for x in back)
                if h is not None and not h.commit and len(live)==2:
                    self.stats["lost_final"]+=sum(x is not h for x in back)
                    self.stats["lost_final_viable"]+=sum(x is not h and x.deadline>=now+x.charge-1e-9 for x in back)
            if selected or len(live)!=2 or not self.transition or h is None:
                return h
            candidates=[x for x in heads if x.req.rid in self.transition and
                        not x.commit and x.deadline-now-x.charge>0]
            candidates=[x for x in candidates if x.req.rid != h.req.rid]
            self.stats['reentry_head_visible'] += len(candidates)
            if not candidates:
                return h
            self.stats['reentry_compared'] += 1
            for x in candidates:
                self.rows.append(dict(scene=self.scene,time=now,rid=x.req.rid,
                                      waves=self.blocked_waves[x.req.rid],live=len(live),
                                      original=h.req.rid,
                                      original_deadline_ms=round(1000*(h.deadline-now),6),
                                      alt_deadline_ms=round(1000*(x.deadline-now),6),
                                      alt_slack_ms=round(1000*(x.deadline-now-x.charge),6)))
            return h



    @staticmethod
    def main():
        root=Opportunity249Scan.Path('../experiment-runs/vdq249/control')
        for scene in ('day','skew','return'):
            ref=root/scene
            meta=Opportunity249Scan.json.loads(ref.with_suffix('.json').read_text())
            plan=next(p.parent for p in root.parent.parent.glob(f'timeline-real-*/{scene}/plan.jsonl')
                      if Opportunity249Scan.hashlib.sha256(p.read_bytes()).hexdigest()==meta['plan_sha256'])
            log=Opportunity249Scan.io.StringIO(newline='')
            w=Opportunity249Scan.csv.writer(log)
            w.writerow('trigger action session version prefix freed_tokens freed_slots'.split())
            s=Opportunity249Scan.Scan(scene,w)
            stats,m=Opportunity249Scan.replay(plan,'slack_fit',10.,profile='length',gap_ms=120.,placement=s)
            q=Opportunity249Scan.io.StringIO(newline='')
            w=Opportunity249Scan.csv.writer(q)
            w.writerow(['tenant','id','ttft_ms','max_gap_ms'])
            w.writerows(stats)
            assert q.getvalue().encode()==ref.with_suffix('.csv').read_bytes()
            assert log.getvalue().encode()==ref.with_suffix('.actions').read_bytes()
            assert m['seconds']==meta['seconds']
            print(scene, Opportunity249Scan.json.dumps(dict(s.stats,unique=len(s.blocked_waves),reblocked=sum(v>1 for v in s.blocked_waves.values())),sort_keys=True),flush=True)

