"""Fixed-clock noninterference check against archived VDQ226 traces."""
import csv
import gzip
import json
import sys
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

from trace226 import Trace
from replay_service223 import replay
from sglang.srt.memory.ledger.impact import Impact, Relation
from sglang.srt.memory.slo import ttft_budget_ms


class Audit:
    """One physical record per step/phase. Decode membership never multiplies duration."""
    def __init__(self, path, weight=None):
        self.name = path.parent.name + "/" + path.name
        self.file = gzip.open(str(path)+".actions.csv.gz", "xt", compresslevel=1)
        self.log = csv.writer(self.file)
        self.log.writerow("scope step action start_ns end_ns requests session version next_version requester".split())
        self.counts = Counter()
        self.durations = Counter()
        self.last = self.step = self.releases = 0
        self.weight = weight
        self.published = Counter()
        self.decoded = Counter()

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
        edge = Relation(f"{self.name}/{self.step}/release", req.rid, "takes_slot",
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
        assert self.decoded == Counter({rid:63 for _,rid,_,_ in stats})
        assert self.last == round(meta["seconds"]*1e9)
        return dict(actions=dict(c), durations_ns=dict(self.durations),
                    releases=self.releases, clean=self.releases-c["writeback"])


def check_steps(old, new):
    with gzip.open(str(old)+".steps.gz","rt") as a, gzip.open(str(new)+".steps.gz","rt") as b:
        for i, (x,y) in enumerate(zip_longest(csv.reader(a), csv.reader(b))):
            # Only the sampled host wall time changes with system load.
            assert x and y and len(x)==len(y)==8 and x[:-1]==y[:-1], (i,x,y)
        return i


def run(plan, archive, dest):
    dest.mkdir(exist_ok=False)
    summary = []
    for scene in ("day","skew","return"):
        scores = {}
        for arm, folder in (("slack_fit","base"),("slot_fit","fixed")):
            old = archive/folder/(scene+"-"+arm)
            path = dest/old.name
            observer = Trace(path)
            audit = Audit(path)
            stats,meta = replay(plan/scene,arm,10.,profile="length",gap_ms=120.,
                                trace=observer,audit=audit)
            observer.save(path,stats,meta)
            details = audit.finish(stats,meta)
            for ext in (".csv",".events"):
                assert old.with_suffix(ext).read_bytes()==path.with_suffix(ext).read_bytes(), (scene,arm,ext)
            prev = json.loads(old.with_suffix(".json").read_text())
            for k in ("plan_sha256","fixed_us","gap_ms","objective","profile","seconds","decisions"):
                assert prev[k]==meta[k], k
            n = check_steps(old,path)
            assert n == meta["decisions"]
            scores[arm] = {(tenant,rid):int(ttft>ttft_budget_ms(observer.rows[rid]["n"],120,"length")
                                          or gap>120) for tenant,rid,ttft,gap in stats}
            assert sum(scores[arm].values()) == meta["observed_bad"]
            row = dict(scene=scene,arm=arm,steps=n,requests=len(stats),good=len(stats)-meta["observed_bad"],
                       plan_sha256=meta["plan_sha256"],**details)
            print(json.dumps(row),flush=True)
            summary.append(row)
        a,b = scores.values()
        assert a.keys()==b.keys()
        impacts = defaultdict(lambda:Impact("joint_slo_miss","slack_fit"))
        for tenant,rid in a:
            impacts[tenant].add(b[tenant,rid],a[tenant,rid])
        (dest/(scene+".impact.json")).write_text(json.dumps({k:v.snapshot() for k,v in impacts.items()},indent=2))
    (dest/"verified.json").write_text(json.dumps(summary,indent=2))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
