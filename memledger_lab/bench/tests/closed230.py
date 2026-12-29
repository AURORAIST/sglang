"""Finite, serial CPU executor. No GPU or native allocation side effects."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import csv
import json
from pathlib import Path
import sys

from pools229 import Pools229
Bridge = Pools229.Bridge
Trace = Pools229.Trace
replay = Pools229.replay
check_steps = Pools229.check_steps
Free = Pools229.Free
Need = Pools229.Need
assess = Pools229.assess
from sglang.srt.memory.slo import ttft_budget_ms


class Closed230:
    Pools229 = Pools229
    Bridge = Bridge
    Counter = Counter
    Free = Free
    Need = Need
    Path = Path
    Trace = Trace
    assess = assess
    check_steps = check_steps
    csv = csv
    dataclass = dataclass
    defaultdict = defaultdict
    json = json
    replay = replay
    sys = sys
    ttft_budget_ms = ttft_budget_ms

    @staticmethod
    def pages(n):
        return -(-n//16)*16



    @staticmethod
    def size(r):
        return Closed230.pages(r.n + (0 if r.commit else 64))



    @dataclass(frozen=True)
    class Limits:
        mamba: int
        kv: int
        host: int

        def __post_init__(self):
            if min(self.mamba,self.kv,self.host)<1 or self.kv%16:
                raise ValueError("positive capacities and page-aligned KV required")



    @staticmethod
    def preflight(folder, limits):
        count=Closed230.Counter()
        peak=0
        for line in (folder/"plan.jsonl").read_text().splitlines():
            for e in Closed230.json.loads(line)["events"]:
                need=Closed230.pages(e["tokens"]+(64 if e["op"]=="query" else 0))
                peak=max(peak,need)
                if need>limits.kv:
                    count[e["op"]]+=1
        return dict(peak=peak,impossible=dict(count))



    class Closed(Bridge):
        """Hold one recurrent slot and whole-query KV until completion.
        Commit uses one transient candidate through atomic publish.
        """
        def __init__(self, limits, project=False):
            super().__init__(True)
            self.capacity=self
            self.limits=limits
            self.project=project
            self.held={}
            self.count=Closed230.Counter()
            self.peaks=Closed230.Counter()
            self.wait=Closed230.defaultdict(Closed230.Counter)
            self.pending={}
            self.idle=0

        def host_peak(self,host,replica):
            assert not host.keys() & replica.keys()
            n=len(host)+len(replica)
            assert n<=self.limits.host
            self.peaks["host"]=max(self.peaks["host"],n)

        def settle(self,now):
            for rid,(t,why) in self.pending.items():
                assert now>=t
                self.wait[rid][why]+=now-t
            self.pending.clear()

        def quote(self,p,now,queue,live,gpu,host,replica,freq,last):
            self.settle(now)
            assert self.held=={r.rid:Closed230.size(r) for r in live}
            assert len(gpu)<=4 and not gpu.keys() & host.keys()
            assert all(gpu.get(s)==v for s,v in replica.items())
            self.host_peak(host,replica)
            super().quote(p,now,queue,live,gpu,host,replica,freq,last)
            # Never mutate the previous runtime quote cache.
            p.quotes={k:dict(v) for k,v in p.quotes.items()}
            cap=self.limits
            free=Closed230.Free(4-len(gpu), cap.mamba-len(live), cap.kv-sum(self.held.values()),
                      1,cap.host-len(host)-len(replica),len(replica))
            self.reasons={}
            self.now=now
            blocked=[]
            for r in queue:
                q=p.quotes.get(r.rid,{})
                result=Closed230.assess(free,Closed230.Need(r.sid not in gpu,True,Closed230.size(r),16,r.commit),
                              victim=q.get("victim"),write=q.get("write",False))
                assert not result.unknown and (not q.get("blocked") or "mem" in result.blocked)
                reasons=list(result.blocked)
                # Keep one scratch slot for write-before-restore, even when the
                # current transaction could cheaply convert an existing replica.
                if r.sid not in gpu and r.sid not in host and len(gpu)+len(host)>=4+cap.host-1:
                    reasons.append("scratch")
                if reasons:
                    self.reasons[r.rid]="+".join(reasons)
                    p.quotes[r.rid]=dict(q,blocked=True,seconds=q.get("seconds",0.))
                    if not r.commit:
                        blocked.append(r)
            p.planner.affected_projection=None
            if self.project and blocked:
                p.planner.affected_projection=self.projection(p,now,blocked,live,host)

        def projection(self,p,now,blocked,live,host):
            # Optimistic completion if all existing streams make uninterrupted
            # decode progress. 64 is the frozen output contract, not a future trace.
            profile=[(64-len(x.output_ids),Closed230.size(x)) for x in live]
            cap=self.limits
            watch=[]
            d=p.planner.decode(len(live)) if live else 0.
            for r in blocked:
                due=r.arrival+p.params.first_ms(r)/1000.
                own=p.predict_cost_s(r)
                if now+own>due+1e-9:
                    continue
                watch.append((r,Closed230.size(r),own,due))
            if not watch:
                return None
            self.count["windows"]+=1
            def affected(h,boundary):
                extra=[] if h is None or h.commit else [(63,Closed230.size(h.req))]
                streams=profile+extra
                for r,need,own,due in watch:
                    # A Decode action itself advances all current streams once.
                    required=0
                    for n in sorted({0,*(x[0] for x in streams)}):
                        active=[v for k,v in streams if k>n]
                        if len(active)<min(4,cap.mamba) and sum(active)+need<=cap.kv:
                            required=n
                            break
                    # For Host stalls the next owner release is unknown. Do not
                    # invent an arrival. Only count the immediate occupied interval.
                    finish=boundary+max(0,required-int(h is None))*d+own
                    self.count["projections"]+=1
                    if finish>due+1e-9:
                        self.count["projected_late"]+=1
                    yield r.rid,r.tenant,finish,due
            return affected

        def account(self,queue,batch,clock):
            for r in queue:
                if r.rid in self.reasons:
                    assert not batch or batch[0] is not r
                    self.pending[r.rid]=(self.now,self.reasons[r.rid])

        def can_wait(self,queue):
            return all("scratch" in self.reasons.get(r.rid,"") for r in queue)

        def reserve(self,r,q,gpu,host,replica):
            assert not q.get("blocked") and r.rid not in self.held
            assert not r.commit or not getattr(self,"candidate",None)
            if r.commit:
                self.candidate=r.rid
            self.held[r.rid]=Closed230.size(r)
            self.count["reserved"]+=1
            for k,n,limit in (("mamba",len(self.held),self.limits.mamba),
                              ("kv",sum(self.held.values()),self.limits.kv),
                              ("candidate",int(r.commit),1)):
                assert n<=limit
                self.peaks[k]=max(self.peaks[k],n)
            if q.get("write") and len(host)+len(replica)>=self.limits.host:
                assert len(host)<self.limits.host and replica
                self.count["discarded_replicas"]+=len(replica)
                replica.clear()

        def release(self,r):
            assert self.held.pop(r.rid)==Closed230.size(r)
            if r.commit:
                assert self.candidate==r.rid
                self.candidate=None
            self.count["released"]+=1

        def finish(self,now,replica):
            assert not self.held and not self.pending and not replica
            assert self.count["reserved"]==self.count["released"]
            assert getattr(self,"candidate",None) is None





    @staticmethod
    def study(plan,archive,dest,mode,arm,scene):
        limits,project=CONFIG[mode]
        path=dest/mode/(scene+"-"+arm)
        path.parent.mkdir(parents=True,exist_ok=True)
        assert not path.with_suffix(".steps.gz").exists()
        old=archive/"study"/"preview"/arm/path.name
        check=Closed230.preflight(plan/scene,limits)
        if check["impossible"]:
            raise ValueError(check)
        bridge=Closed230.Closed(limits,project)
        observer=Closed230.Trace(path)
        stats,meta=Closed230.replay(plan/scene,arm,10.,profile="length",gap_ms=120.,
                          trace=observer,placement=bridge)
        observer.save(path,stats,meta)
        assert meta["plan_sha256"]==Closed230.json.loads(old.with_suffix(".json").read_text())["plan_sha256"]
        if mode=="wide":
            assert Closed230.check_steps(old,path)==meta["decisions"]
            for ext in (".csv",".events"):
                assert old.with_suffix(ext).read_bytes()==path.with_suffix(ext).read_bytes()
        totals=Closed230.Counter()
        with path.with_suffix(".wait").open("x",newline="") as f:
            w=Closed230.csv.writer(f)
            w.writerow(["id","reason","seconds"])
            for rid,x in observer.rows.items():
                parts=bridge.wait.get(rid,{})
                assert abs(sum(parts.values())-x["capacity"])<1e-7,(rid,parts,x)
                for why,dt in parts.items():
                    totals[why]+=dt
                    w.writerow([rid,why,dt])
        result=dict(mode=mode,arm=arm,scene=scene,limits=vars(limits),
            preflight=check,peak=dict(bridge.peaks),counts=dict(bridge.count),
            idle_jumps=bridge.idle,wait_s=dict(totals),steps=meta["decisions"],
            good=len(stats)-meta["observed_bad"])
        path.with_suffix(".verified").write_text(Closed230.json.dumps(result,indent=2))
        print(mode,scene,arm,result["good"],result["peak"],bridge.idle,flush=True)

CONFIG={"wide":(Closed230.Limits(4,65536,40),False),"finite":(Closed230.Limits(3,7056,8),False),
        "affected":(Closed230.Limits(3,7056,8),True),
        "mamba":(Closed230.Limits(3,65536,40),False),"host":(Closed230.Limits(4,65536,8),False),
        "kv":(Closed230.Limits(4,7056,40),False)}


if __name__=="__main__":
    plan,archive,dest=map(Path,sys.argv[1:4])
    scenes=("day","skew","return")
    dest.mkdir(exist_ok=True)
    (dest/"infeasible.json").write_text(json.dumps(
        {s:Closed230.preflight(plan/s,Closed230.Limits(3,2048,8)) for s in scenes},indent=2))
    for mode in sys.argv[4:]:
        for scene in scenes:
            for arm in ("slack_fit","slot_fit"):
                Closed230.study(plan,archive,dest,mode,arm,scene)
Closed230.CONFIG = CONFIG
