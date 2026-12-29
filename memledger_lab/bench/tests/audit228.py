"""Fixed-clock noninterference check against archived VDQ226 traces."""
import csv
import gzip
import json
import sys
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

from trace226 import Trace226
Trace = Trace226.Trace
from replay_service223 import ReplayService223
replay = ReplayService223.replay
from sglang.srt.memory.ledger.impact import Impact, Relation
from sglang.srt.memory.slo import ttft_budget_ms


class Audit228:
    ReplayService223 = ReplayService223
    Trace226 = Trace226
    Counter = Counter
    Impact = Impact
    Path = Path
    Relation = Relation
    Trace = Trace
    csv = csv
    defaultdict = defaultdict
    gzip = gzip
    json = json
    replay = replay
    sys = sys
    ttft_budget_ms = ttft_budget_ms
    zip_longest = zip_longest

    class Audit:
        """One physical record per step/phase. Decode membership never multiplies duration."""
        def __init__(self, path, weight=None):
            self.name = path.parent.name + "/" + path.name
            self.file = Audit228.gzip.open(str(path)+".actions.csv.gz", "xt", compresslevel=1)
            self.log = Audit228.csv.writer(self.file)
            self.log.writerow("scope step action start_ns end_ns requests session version next_version requester".split())
            self.counts = Audit228.Counter()
            self.durations = Audit228.Counter()
            self.last = self.step = self.releases = 0
            self.weight = weight
            self.published = Audit228.Counter()
            self.decoded = Audit228.Counter()

        def begin(self, step, now):
            stamp = round(now*1e9)
            assert step == self.step+1 and stamp >= self.last
            self.step, self.last = step, stamp
            self.phases = set()

        def emit(self, kind, now, ids, session, version, next_version, requester=""):
            end = round(now*1e9)
            assert end > self.last and kind not in self.phases
            self.phases.add(kind)
            self.log.writerow((self.name, self.step, kind, self.last, end, ids,
                               session, version, next_version, requester))
            self.counts[kind] += 1
            self.durations[kind] += end-self.last
            self.last = end

        def release(self, req, victim, version, dirty, now):
            assert self.published[victim] == version
            self.releases += 1
            if dirty:
                self.emit("writeback", now, req.rid, victim, version, version, req.sid)
            else:
                assert self.last == round(now*1e9)
            # Reusing a clean replica changes placement without a physical copy.
            edge = Audit228.Relation(f"{self.name}/{self.step}/release", req.rid, "takes_slot",
                            "request", self.weight)
            self.log.writerow((self.name, self.step, "release", self.last, self.last,
                               edge.subject_id, victim, version, version, req.sid))

        def action(self, kind, reqs, now):
            for r in reqs:
                assert self.published[r.sid] == r.version
                if kind == "decode":
                    self.decoded[r.rid] += 1
                if kind == "publish":
                    assert "commit" in self.phases
                    self.published[r.sid] += 1
            join = lambda values: " ".join(map(str, values))
            self.emit(kind, now, join(r.rid for r in reqs), join(r.sid for r in reqs),
                      join(r.version for r in reqs), join(self.published[r.sid] for r in reqs))

        def finish(self, stats, meta):
            self.file.close()
            c = self.counts
            assert c["prefill"] == len(stats) and c["commit"] == c["publish"] == meta["commits"]
            assert c["writeback"] == meta["writes"] and c["restore"] == meta["reads"]
            assert self.step == meta["decisions"] == c["decode"]+c["prefill"]+c["commit"]
            assert self.decoded == Audit228.Counter({rid:63 for _,rid,_,_ in stats})
            assert self.last == round(meta["seconds"]*1e9)
            return dict(actions=dict(c), durations_ns=dict(self.durations),
                        releases=self.releases, clean=self.releases-c["writeback"])



    @staticmethod
    def check_steps(old, new):
        with Audit228.gzip.open(str(old)+".steps.gz","rt") as a, Audit228.gzip.open(str(new)+".steps.gz","rt") as b:
            for i, (x,y) in enumerate(Audit228.zip_longest(Audit228.csv.reader(a), Audit228.csv.reader(b))):
                # Only the sampled host wall time changes with system load.
                assert x and y and len(x)==len(y)==8 and x[:-1]==y[:-1], (i,x,y)
            return i



    @staticmethod
    def run(plan, archive, dest):
        dest.mkdir(exist_ok=False)
        summary = []
        for scene in ("day","skew","return"):
            scores = {}
            for arm, folder in (("slack_fit","base"),("slot_fit","fixed")):
                old = archive/folder/(scene+"-"+arm)
                path = dest/old.name
                observer = Audit228.Trace(path)
                audit = Audit228.Audit(path)
                stats,meta = Audit228.replay(plan/scene,arm,10.,profile="length",gap_ms=120.,
                                    trace=observer,audit=audit)
                observer.save(path,stats,meta)
                details = audit.finish(stats,meta)
                for ext in (".csv",".events"):
                    assert old.with_suffix(ext).read_bytes()==path.with_suffix(ext).read_bytes(), (scene,arm,ext)
                prev = Audit228.json.loads(old.with_suffix(".json").read_text())
                for k in ("plan_sha256","fixed_us","gap_ms","objective","profile","seconds","decisions"):
                    assert prev[k]==meta[k], k
                n = Audit228.check_steps(old,path)
                assert n == meta["decisions"]
                scores[arm] = {(tenant,rid):int(ttft>Audit228.ttft_budget_ms(observer.rows[rid]["n"],120,"length")
                                              or gap>120) for tenant,rid,ttft,gap in stats}
                assert sum(scores[arm].values()) == meta["observed_bad"]
                row = dict(scene=scene,arm=arm,steps=n,requests=len(stats),good=len(stats)-meta["observed_bad"],
                           plan_sha256=meta["plan_sha256"],**details)
                print(Audit228.json.dumps(row),flush=True)
                summary.append(row)
            a,b = scores.values()
            assert a.keys()==b.keys()
            impacts = Audit228.defaultdict(lambda:Impact("joint_slo_miss","slack_fit"))
            for tenant,rid in a:
                impacts[tenant].add(b[tenant,rid],a[tenant,rid])
            (dest/(scene+".impact.json")).write_text(Audit228.json.dumps({k:v.snapshot() for k,v in impacts.items()},indent=2))
        (dest/"verified.json").write_text(Audit228.json.dumps(summary,indent=2))



if __name__=="__main__":
    Audit228.run(*map(Path,sys.argv[1:]))
