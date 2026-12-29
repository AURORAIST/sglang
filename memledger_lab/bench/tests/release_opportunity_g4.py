"""Offline only: one release-edge admission decision. Never imported by serving code."""
from pathlib import Path
from collections import Counter
import csv, gzip, hashlib, io, json, math, os, sys

ROOT = Path(__file__).resolve().parents[3]
TEST = Path(__file__).resolve().parent
if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    os.chdir(ROOT)
    os.environ.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    sys.dont_write_bytecode = True
    sys.path.insert(0,str(ROOT.parent/"sglang-0.5.16"/"python"))
    import sglang.srt,torch
    sglang.srt.__path__=[str(ROOT/"overlay/python/sglang/srt"),*sglang.srt.__path__]

from retained236 import Retained236
Retained = Retained236.Retained
Trace = Retained236.Trace
replay = Retained236.replay
from sglang.srt.memory.slo import ttft_budget_ms

EPS=1e-9
STEP=.01201
MIN=.03001
ARCH=ROOT.parent/"experiment-runs/vdq249/control"


class ReleaseOpportunityG4:
    Retained236 = Retained236
    ARCH = ARCH
    Counter = Counter
    EPS = EPS
    MIN = MIN
    Path = Path
    ROOT = ROOT
    Retained = Retained
    STEP = STEP
    TEST = TEST
    Trace = Trace
    csv = csv
    gzip = gzip
    hashlib = hashlib
    io = io
    json = json
    math = math
    os = os
    replay = replay
    sys = sys
    ttft_budget_ms = ttft_budget_ms

    @staticmethod
    def cost(h, idle, quotes):
        """Only the currently visible prefix and the executor's frozen cost table."""
        r=h.req
        prefix=idle.get(h.session)
        n=r.n-(prefix[1] if prefix and not h.commit else 0)
        return (.03 if n<=64 else .06)+.00001+quotes.get(r.rid,{}).get('seconds',0.)



    @staticmethod
    def watched_select(choose, planner, args):
        """Observe actual ranking keys in this single-threaded replay, without rescoring."""
        fn=planner._slo_first.__func__.__code__
        if ReleaseOpportunityG4.sys.getprofile() is not None:
            raise RuntimeError("Profile hook already in use")
        scored=[]
        def trace(frame, event, result):
            if frame.f_code is fn and event=="return":
                scored.extend(frame.f_locals['scored'])
        try:
            ReleaseOpportunityG4.sys.setprofile(trace)
            base=choose(*args)
        finally:
            ReleaseOpportunityG4.sys.setprofile(None)
        assert min(scored,key=lambda x:x[0])[1] is base
        return base,{id(h):key for key,h in scored}



    @staticmethod
    def qualify(a,b,*,same,protected,safe,wait,overdue,deadline,service,now):
        """A is original. B has just regained eligibility at the last-slot boundary."""
        if a or b: return 'commit'
        if not same:return 'score'
        if protected or not safe:return 'decode'
        if now+service > deadline+ReleaseOpportunityG4.EPS:return 'too_late'
        if now+wait+ReleaseOpportunityG4.MIN <= deadline+ReleaseOpportunityG4.EPS:return 'can_wait'
        if not overdue:return 'swap_risk'
        return 'switch'



    @staticmethod
    def guard(arm, original_waves, original_cost, challenger_cost):
        """Two predeclared safety checks. No future queue events or end times."""
        if arm not in ("base","rescue","protect","cost","joint"):
            raise ValueError(arm)
        if arm in ("protect","joint") and original_waves >= 2:
            return "repeat_protected"
        if arm in ("cost","joint") and challenger_cost > original_cost+ReleaseOpportunityG4.EPS:
            return "cost_increase"
        return "switch"



    class Opportunity(Retained):
        def __init__(self,scene,arm,log):
            super().__init__('control',log)
            self.scene=scene
            self.arm=arm
            self.waves=ReleaseOpportunityG4.Counter()
            self.prev=set()
            self.edge=set()
            self.c=ReleaseOpportunityG4.Counter()
            self.offers=[]
            self.waiting_for_accept=None
            self.edgelog=[]
            self.changed=set()
            self.prior=None

        def quote(self,p,now,queue,live,gpu,host,replica,freq,last):
            assert self.waiting_for_accept is None
            super().quote(p,now,queue,live,gpu,host,replica,freq,last)
            ids={r.rid for r in queue if not r.commit}
            cur=ids & self.reasons.keys()
            if cur:
                assert len(live)==3
                assert all(self.reasons[i]=='mamba' for i in cur)
            self.waves.update(cur-self.prev)
            self.edge=(self.prev-cur)&ids
            assert not (self.prev-ids)
            self.c['reopen']+=len(self.edge)
            self.prev=cur
            self.p=p
            if self.prior is None:
                self.prior=p.planner._select
                p.planner._select=self.select

        def select(self,heads,live,selected,now,allow_decode):
            args=(heads,live,selected,now,allow_decode)
            assert not selected and allow_decode
            back=[x for x in heads if x.req.rid in self.edge]
            if not back:
                return self.prior(*args)
            self.c['heads_at_reopen']+=len(back)
            keys={}
            if len(live)==2 and len(heads)>1:
                h,keys=ReleaseOpportunityG4.watched_select(self.prior,self.p.planner,args)
            else:
                h=self.prior(*args)
            pick=h
            viable=[]
            for x in back:
                rid=x.req.rid
                self.c['live'+str(len(live))]+=1
                if x is h:
                    what='accepted'
                elif h is None:
                    what='decode'
                elif h.commit:
                    what='commit'
                elif len(live)!=2:
                    what='capacity_left'
                else:
                    what='lost_last'
                self.c[what]+=1
                self.edgelog.append((round(now*1000,5),rid,self.waves[rid],len(live),
                                     what,h.req.rid if h else '',round((x.deadline-now-x.charge)*1000,6)))
                if what!='lost_last':continue
                assert keys and not h.commit and not x.commit
                ca,cb=ReleaseOpportunityG4.cost(h,self.idle_state,self.p.quotes),ReleaseOpportunityG4.cost(x,self.idle_state,self.p.quotes)
                k0,k1=keys[id(h)],keys[id(x)]
                rounds=min(63,*(64-len(r.output_ids) for r in live))
                assert rounds>=1
                safe=all(now+cb+ReleaseOpportunityG4.STEP<=r.last+.120+ReleaseOpportunityG4.EPS for r in live)
                self.c['quoted_positive']+=int(now+x.charge<=x.deadline+ReleaseOpportunityG4.EPS)
                self.c['immediate_fit']+=int(now+cb<=x.deadline+ReleaseOpportunityG4.EPS)
                same=k0[:4]==k1[:4]
                code=ReleaseOpportunityG4.qualify(h.commit,x.commit,same=same,protected=k1[3],safe=safe,
                            wait=ca+rounds*ReleaseOpportunityG4.STEP,overdue=now+ReleaseOpportunityG4.MIN>h.deadline+ReleaseOpportunityG4.EPS,
                            deadline=x.deadline,service=cb,now=now)
                if now+x.charge>x.deadline+ReleaseOpportunityG4.EPS and code=='switch':
                    code='quote_late'
                if code=='switch':
                    code=ReleaseOpportunityG4.guard(self.arm,self.waves[h.req.rid],ca,cb)
                self.c['gate_'+code]+=1
                self.c['both_late']+=int(now+ReleaseOpportunityG4.MIN>max(h.deadline,x.deadline)+ReleaseOpportunityG4.EPS)
                row=dict(time_ms=round(now*1000,6),original=h.req.rid,alternative=rid,
                         waves=self.waves[rid],original_waves=self.waves[h.req.rid],
                         original_left_ms=round((h.deadline-now)*1000,6),
                         alt_left_ms=round((x.deadline-now)*1000,6),
                         original_ms=round(ca*1000,6),alt_ms=round(cb*1000,6),
                         quote_ms=round(x.charge*1000,6),rounds=rounds,
                         earliest_if_skipped_ms=round((ca+ReleaseOpportunityG4.STEP*rounds+ReleaseOpportunityG4.MIN)*1000,6),
                         same_score=int(same),gap_safe=int(safe and not k1[3]),
                         gate=code,chosen=0,alt_score=str(k1[:4]),base_score=str(k0[:4]))
                self.offers.append(row)
                if code=='switch':
                    viable.append((k1,x,row))
            if viable:
                self.c['switch_points']+=1
                choice=min(viable,key=lambda y:y[0])
                if self.arm!='base':
                    _,pick,row=choice
                    row['chosen']=1
                    self.c['changed']+=1
                    self.changed.add(pick.req.rid)
                    self.waiting_for_accept=pick.req.rid
            return pick

        def reserve(self,r,q,gpu,host,replica):
            if self.waiting_for_accept is not None:
                assert self.waiting_for_accept==r.rid
                self.c['accepted_switch']+=1
                self.waiting_for_accept=None
            super().reserve(r,q,gpu,host,replica)

        def finish(self,now,replica):
            super().finish(now,replica)
            assert self.waiting_for_accept is None and not self.prev
            assert self.c['reopen']==sum(self.waves.values())
            assert self.c['changed']==self.c['accepted_switch']



    @staticmethod
    def pct(xs):
        return round(sorted(xs)[ReleaseOpportunityG4.math.ceil(.99*len(xs))-1],6)



    @staticmethod
    def table(path):
        with path.open() as f:return {r['id']:r for r in ReleaseOpportunityG4.csv.DictReader(f)}



    @staticmethod
    def write(path,rows):
        with path.open('x',newline='') as f:
            w=ReleaseOpportunityG4.csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)



    @staticmethod
    def run(root,scene,arm):
        ref=ReleaseOpportunityG4.ARCH/scene
        previous=ReleaseOpportunityG4.json.loads(ref.with_suffix('.json').read_text())
        assert previous['profile']=='length' and previous['gap_ms']==120 and previous['fixed_us']==10
        folder=next(p.parent for p in ReleaseOpportunityG4.ARCH.parent.parent.glob(f'timeline-real-*/{scene}/plan.jsonl')
                    if ReleaseOpportunityG4.hashlib.sha256(p.read_bytes()).hexdigest()==previous['plan_sha256'])
        out=root/arm/scene
        out.parent.mkdir(exist_ok=True)
        with out.with_suffix('.actions').open('x',newline='') as f:
            w=ReleaseOpportunityG4.csv.writer(f)
            w.writerow('trigger action session version prefix freed_tokens freed_slots'.split())
            obs=ReleaseOpportunityG4.Opportunity(scene,arm,w)
            trace=ReleaseOpportunityG4.Trace(out)
            stats,m=ReleaseOpportunityG4.replay(folder,'slack_fit',10.,profile='length',gap_ms=120.,trace=trace,placement=obs)
            trace.save(out,stats,m)
        assert (obs.limits.mamba,obs.limits.kv,obs.limits.host)==(3,65536,40)
        assert m['plan_sha256']==previous['plan_sha256'] and m['commits']==1416 and len(stats)==3584
        if arm=='base':
            for ext in ('.csv','.actions','.events'):
                assert out.with_suffix(ext).read_bytes()==ref.with_suffix(ext).read_bytes(),ext
            assert previous['seconds']==m['seconds']
        events=ReleaseOpportunityG4.table(out.with_suffix('.events'))
        assert len(events)==5000
        decisions={}
        counts=ReleaseOpportunityG4.Counter()
        tenant=ReleaseOpportunityG4.Counter()
        good=ReleaseOpportunityG4.Counter()
        for name,rid,ttft,gap in stats:
            e=events[rid]
            limit=ReleaseOpportunityG4.ttft_budget_ms(int(e['n']),120,'length')
            first=ttft>limit
            stalled=gap>120
            ok=int(not(first or stalled))
            counts['ttft_bad']+=int(first)
            counts['gap_bad']+=int(stalled)
            counts['good']+=ok
            tenant[name]+=1
            good[name]+=ok
            assert abs(ttft-1000*(float(e['first'])-float(e['release'])))<1e-5
            decisions[rid]=[name,limit,ok,ttft,gap,round(float(e['release'])*1e3,6),
                            obs.waves[rid],round(float(e['capacity'])*1000,6),int(rid in obs.changed)]
        assert counts['good']==len(stats)-m['observed_bad']
        commit=[(float(e['end'])-float(e['release']))*1000 for e in events.values() if int(e['commit'])]
        worst=min(tenant,key=lambda t:(good[t]/tenant[t],t))
        # Verify that a lost last-slot opportunity really produces a new blocked interval.
        edge=ReleaseOpportunityG4.Counter()
        for _,rid,waves,_,what,orig,_ in obs.edgelog:
            if what=='lost_last':
                edge['new_block' if obs.waves[rid]>waves else 'no_new_block']+=1
        ReleaseOpportunityG4.write(out.with_suffix('.offers'),obs.offers)
        with out.with_suffix('.edges').open('x',newline='') as f:
            w=ReleaseOpportunityG4.csv.writer(f)
            w.writerow('time_ms rid wave live outcome baseline quote_slack_ms'.split())
            w.writerows(obs.edgelog)
        summary=dict(scene=scene,arm=arm,**counts,goodput=counts['good']/m['seconds'],seconds=m['seconds'],
                     p99_ms=ReleaseOpportunityG4.pct([r[2] for r in stats]),commit_p99_ms=ReleaseOpportunityG4.pct(commit),
                     worst_tenant=worst,worst_rate=good[worst]/tenant[worst],worst_n=tenant[worst],
                     worst_good=good[worst],blocked=sum(bool(v) for v in obs.waves.values()),
                     reblocked=sum(v>=2 for v in obs.waves.values()),reads=m['reads'],writes=m['writes'],
                     rebuild=obs.used['rebuild'],**edge,**obs.c)
        print('SUMMARY',ReleaseOpportunityG4.json.dumps(summary,sort_keys=True),flush=True)
        return decisions,summary



    @staticmethod
    def main():
        target=ReleaseOpportunityG4.Path(ReleaseOpportunityG4.sys.argv[1])
        assert target.resolve().is_relative_to(ReleaseOpportunityG4.ROOT/'memledger_lab/results/opportunity249')
        target.mkdir(parents=True,exist_ok=False)
        # A dedicated experiment directory; archive and runtime tree are always read-only.
        print("CODE",ReleaseOpportunityG4.hashlib.sha256(ReleaseOpportunityG4.Path(__file__).read_bytes()).hexdigest(),flush=True)
        variants=ReleaseOpportunityG4.sys.argv[2:] or ['rescue','protect','cost','joint']
        if not set(variants)<={'rescue','protect','cost','joint'} or len(set(variants))!=len(variants):
            raise ValueError(variants)
        summaries=[]
        pairs=[]
        for scene in ('day','skew','return'):
            base,s=ReleaseOpportunityG4.run(target,scene,'base')
            summaries.append(s)
            for variant in variants:
                other,o=ReleaseOpportunityG4.run(target,scene,variant)
                summaries.append(o)
                assert base.keys()==other.keys()
                fields='good ttft_ms gap_ms release_ms waves capacity_ms selected'.split()
                c=ReleaseOpportunityG4.Counter()
                for rid in sorted(base):
                    a,b=base[rid],other[rid]
                    assert a[:2]==b[:2]
                    group={(1,0):'lost',(0,1):'saved',(0,0):'both_missed',(1,1):'both_met'}[a[2],b[2]]
                    c[group]+=1
                    c['shift']+=int(a[5]!=b[5])
                    c['direct_saved']+=int(group=='saved' and b[-1])
                    c['direct_lost']+=int(group=='lost' and b[-1])
                    pairs.append(dict(scene=scene,arm=variant,id=rid,tenant=a[0],budget_ms=a[1],group=group,
                                      **{'base_'+k:v for k,v in zip(fields,a[2:])},
                                      **{'rescue_'+k:v for k,v in zip(fields,b[2:])}))
                assert c['saved']-c['lost']==o['good']-s['good']
                print('PAIRED',scene,variant,ReleaseOpportunityG4.json.dumps(c,sort_keys=True),flush=True)
        fields=sorted(set().union(*(s.keys() for s in summaries)))
        ReleaseOpportunityG4.write(target/'summary.csv',[{k:r.get(k,0) for k in fields} for r in summaries])
        ReleaseOpportunityG4.write(target/'pairs.csv',pairs)
        ReleaseOpportunityG4.write(target/'changes.csv',[r for r in pairs if r['group'] in ('lost','saved')] or [dict(none=1)])
        assert len(pairs)==10752*len(variants)
        print('COMPLETE',len(pairs),'cuda_initialized',torch.cuda.is_initialized(),flush=True)
        assert not torch.cuda.is_initialized()



if __name__=='__main__':
    ReleaseOpportunityG4.main()
