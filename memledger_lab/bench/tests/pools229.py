"""Compare the legacy replay quote with the production VDQ local preview.
No TP votes, DMA, model, or knowledge of future arrivals. Times in seconds.
"""
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as N
import json
import sys

from audit228 import Audit228
check_steps = Audit228.check_steps
from trace226 import Trace226
Trace = Trace226.Trace
from replay_service223 import ReplayService223
replay = ReplayService223.replay
from sglang.srt.memory.system import price_queue
from sglang.srt.memory.mem.eviction import EvictionCoordinator
from sglang.srt.memory.mem.residency import ResidencyManager
from sglang.srt.memory.memkv.victims import VdqVictimPolicy, reuse_weight
from sglang.srt.memory.resource.admission import Free, Need, assess


class Pools229:
    Audit228 = Audit228
    ReplayService223 = ReplayService223
    Trace226 = Trace226
    Counter = Counter
    EvictionCoordinator = EvictionCoordinator
    Free = Free
    N = N
    Need = Need
    Path = Path
    ResidencyManager = ResidencyManager
    Trace = Trace
    VdqVictimPolicy = VdqVictimPolicy
    assess = assess
    check_steps = check_steps
    json = json
    price_queue = price_queue
    replace = replace
    replay = replay
    reuse_weight = reuse_weight
    sys = sys

    class ReplayTier:
        eviction_candidates = ResidencyManager.eviction_candidates

        def state(self, sid):
            return ("gpu_resident" if sid in self.versions else
                    "dram_resident" if sid in self.cold else "unallocated")



    class Bridge:
        def __init__(self, apply=False):
            self.apply = apply
            self.stats = Pools229.Counter()
            self.examples = []
            self.known = set()

        def quote(self, p, now, queue, live, gpu, host, replica, freq, last):
            legacy = p.quotes
            # Match the runtime's previous-sample semantics; never price with the
            # current legacy victims. Restore the policy even if a quote fails.
            if not hasattr(self,"previous"):
                self.previous = {}
            locked = {r.sid for r in live}
            m = Pools229.ReplayTier()
            m.active, m.pending_close = set(), set()
            m.versions, m.cold = gpu, host
            m.replicas = {k:(None,v) for k,v in replica.items()}
            m.sessions = Pools229.N(instances={r.sid:0 for r in queue},require=lambda s,i:None,
                evictable_published_sessions=lambda:((s,0) for s in gpu if s not in locked))
            m.gpu = Pools229.N(has_published_capacity=lambda:len(gpu)<4, max_published=4,
                      max_commits=1, nbytes=0)
            policy = Pools229.VdqVictimPolicy(m,p.transfers,tenant_of=p._tenant_of)
            policy.raw = False
            # Replace the wall clock by simulated access time; no caller mutates it.
            policy._weight = lambda sid:reuse_weight(freq[sid],now-last.get(sid,0.))
            for sid in sorted(gpu,key=lambda s:(last.get(s,0.),s)):
                policy.recent[sid] = None
            m.eviction = Pools229.EvictionCoordinator(m,policy)
            scheduler = Pools229.N(vdq=p,waiting_queue=queue,running_batch=Pools229.N(reqs=live),
                memory=Pools229.N(runtime=Pools229.N(worker_sessions=Pools229.N(residency=m)),
                         can_evict=lambda s:s not in locked,get_published_version=gpu.get))
            saved = p.params
            try:
                p.params = Pools229.replace(saved,policy="vdq")
                p.quotes = self.previous
                current = Pools229.price_queue(scheduler)
            finally:
                p.params = saved
                p.quotes = legacy
            self.previous = current
            # The historical plan supplies no KV, Mamba or host size. Record
            # unknowns; never silently turn a missing capacity into a denial.
            for r in queue:
                a = legacy.get(r.rid,{})
                b = current.get(r.rid,{})
                victim = b.get("victim")
                assert victim is None or victim in gpu and victim not in locked
                result = Pools229.assess(Pools229.Free(4-len(gpu),None,None,1,None,len(replica)),
                                Pools229.Need(r.sid not in gpu,True,r.n,16,r.commit),
                                victim=victim,write=b.get("write",False))
                self.stats["heads"] += 1
                self.stats["mem_blocked"] += int("mem" in result.blocked)
                for reason in result.unknown:
                    self.stats["unknown_"+reason] += 1
                assert bool(result.blocked)==bool(b.get("blocked"))
                assert bool(a.get("blocked"))==bool(b.get("blocked"))
                if victim is not None:
                    self.stats["eviction_quotes"] += 1
                    assert b["write"]==(replica.get(victim)!=gpu[victim])
                    if victim!=a["victim"]:
                        self.stats["different_victim"] += 1
                        self.known.add(r.rid)
                        if len(self.examples)<4:
                            self.examples.append([now,r.rid,a["victim"],victim,a["seconds"],b["seconds"]])
                if abs(a.get("seconds",0)-b.get("seconds",0))>1e-9:
                    self.stats["different_time"] += 1
            if self.apply:
                p.quotes=current



    @staticmethod
    def study(plan, archive, dest, arm, mode):
        dest.mkdir(exist_ok=False,parents=True)
        for scene in ("day","skew","return"):
            f=dest/(scene+"-"+arm)
            old=archive/("base" if arm=="slack_fit" else "fixed")/f.name
            observer=Pools229.Trace(f)
            bridge=Pools229.Bridge(mode=="preview")
            stats,meta=Pools229.replay(plan/scene,arm,10.,profile="length",gap_ms=120.,
                              trace=observer,placement=bridge)
            observer.save(f,stats,meta)
            ref=Pools229.json.loads(old.with_suffix(".json").read_text())
            assert meta["plan_sha256"]==ref["plan_sha256"]
            if mode=="shadow":
                assert Pools229.check_steps(old,f)==meta["decisions"]
                for ext in (".csv",".events"):
                    assert old.with_suffix(ext).read_bytes()==f.with_suffix(ext).read_bytes()
            result=dict(scene=scene,mode=mode,arm=arm,**bridge.stats,
                        changed_requests=len(bridge.known),examples=bridge.examples,
                        good=len(stats)-meta["observed_bad"],steps=meta["decisions"],
                        writes=meta["writes"],reads=meta["reads"])
            f.with_suffix(".comparison").write_text(Pools229.json.dumps(result,indent=2))
            print(scene,mode,arm,result["good"],result.get("different_victim",0),flush=True)



if __name__=="__main__":
    plan,archive,dest=map(Path,sys.argv[1:4])
    for mode in ("shadow","preview"):
        for arm in ("slack_fit","slot_fit"):
            Pools229.study(plan,archive,dest/mode/arm,arm,mode)
