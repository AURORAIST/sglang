"""Derive one complete-session pressure slice using only the sealed input timeline."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json

from real273 import Real273
require = Real273.require
rd = Real273.rd
records = Real273.records
sha = Real273.sha
index = Real273.index
from windows273 import Windows273
CORPUS = Windows273.CORPUS

HOUR = 72_000
VIRTUAL = 3_600_000
TRIAL = "pressure_retry"


class PressureSlice:
    Real273 = Real273
    Windows273 = Windows273
    CORPUS = CORPUS
    Counter = Counter
    HOUR = HOUR
    TRIAL = TRIAL
    VIRTUAL = VIRTUAL
    index = index
    json = json
    lru_cache = lru_cache
    rd = rd
    records = records
    require = require
    sha = sha
    sha256 = sha256

    @staticmethod
    def is_pressure(trial):
        if trial is None:
            return False
        path = trial.parent / "g2_design.json"
        return path.is_file() and PressureSlice.rd(path).get("trial") == PressureSlice.TRIAL



    @staticmethod
    def score(sessions):
        commits = [(s["session_key"], e["at_ms"], e["tokens"]) for s in sessions
                   for e in s["events"] if e["op"] == "commit"]
        overlap = tokens = 0
        for s in sessions:
            for e in s["events"]:
                if e["op"] != "query":
                    continue
                prior = [(k, n) for k, a, n in commits if k != s["session_key"]
                         and 0 <= e["at_ms"] - a < 1000]
                overlap += len({k for k, _ in prior}) >= 2
                tokens += sum(n for _, n in prior)
        return overlap, tokens



    @staticmethod
    @lru_cache(maxsize=1)
    def derive():
        from evidence277 import Evidence277
        DAY_ROOT = Evidence277.DAY_ROOT
        DAY_PLAN = Evidence277.DAY_PLAN
        DAY_METADATA = Evidence277.DAY_METADATA
        validate_day = Evidence277.validate_day
        validate_day(DAY_ROOT)
        meta = PressureSlice.rd(DAY_ROOT / "plan.json")
        source = PressureSlice.records(DAY_ROOT / "plan.jsonl")
        blocks = [[s for s in source if s["arrival_ms"] // PressureSlice.HOUR == h] for h in range(24)]
        PressureSlice.require(sum(map(len, blocks)) == len(source), "uncovered source sessions")
        scores = [PressureSlice.score(x) for x in blocks]
        hour = max(range(len(blocks)), key=lambda h: (*scores[h], -h))
        selected = blocks[hour]
        counts, tenants = PressureSlice.Counter(), PressureSlice.Counter()
        for s in selected:
            s["arrival_ms"] -= hour * PressureSlice.HOUR
            s["virtual_arrival_ms"] -= hour * PressureSlice.VIRTUAL
            tenants[s["tenant"]] += 1
            for e in s["events"]:
                e["at_ms"] -= hour * PressureSlice.HOUR
                e["virtual_at_ms"] -= hour * PressureSlice.VIRTUAL
                counts[e["op"]] += 1
                PressureSlice.require(e["at_ms"] >= s["arrival_ms"] >= 0 and
                        e["virtual_at_ms"] >= s["virtual_arrival_ms"] >= 0, "negative arrival")
        PressureSlice.require(set(counts) == {"query", "commit"} and len(PressureSlice.index(selected)) == sum(counts.values())
                and len({s["source"] for s in selected}) == len(selected), "invalid session slice")
        rows = "".join(PressureSlice.json.dumps(s, separators=(",", ":")) + "\n" for s in selected).encode()
        meta["parameters"]["window_hours"] = 1
        meta["counts"] = dict(tenants=len(tenants), sessions=len(selected), **counts,
                              session_arrivals_ms=max(s["arrival_ms"] for s in selected))
        meta["timeline"].update(window_ms=PressureSlice.HOUR, virtual_window_ms=PressureSlice.VIRTUAL,
                                tenant_sessions=dict(sorted(tenants.items())))
        meta["plan_sha256"] = PressureSlice.sha256(rows).hexdigest()
        meta["selection"] = dict(parent=DAY_PLAN, parent_metadata=DAY_METADATA, virtual_hour=hour,
            rule="whole sessions by arrival hour; maximize queries with commits from >=2 distinct other sessions in (t-1000ms,t]; break ties by prior commit tokens then earliest hour",
            interval="0 <= t - commit_ms < 1000", scores=[list(x) for x in scores], drain=True)
        metadata = (PressureSlice.json.dumps(meta, indent=2) + "\n").encode()
        return rows, metadata



    @staticmethod
    def description():
        _, metadata = PressureSlice.derive()
        m = PressureSlice.json.loads(metadata)
        return dict(plan=m["plan_sha256"], plan_metadata=PressureSlice.sha256(metadata).hexdigest(),
                    selection=m["selection"], counts=m["counts"])



    @staticmethod
    def validate(path):
        from workload import Workload
        load_plan = Workload.load_plan
        seal = PressureSlice.description()
        PressureSlice.require(PressureSlice.sha(path / "plan.jsonl") == seal["plan"] and PressureSlice.sha(path / "plan.json") == seal["plan_metadata"],
                "pressure plan drift")
        m, sessions = load_plan(path, {"hashes": {"corpus.jsonl": PressureSlice.CORPUS}})
        PressureSlice.require(m["counts"] == seal["counts"] and m["selection"] == seal["selection"] and
                len(PressureSlice.index(sessions)) == m["counts"]["query"] + m["counts"]["commit"], "slice coverage")
        return seal



    @staticmethod
    def prepare(path):
        rows, metadata = PressureSlice.derive()
        path.mkdir(exist_ok=False)
        for name, data in (("plan.jsonl", rows), ("plan.json", metadata)):
            with (path / name).open("xb") as f:
                f.write(data)
        return PressureSlice.validate(path)



if __name__ == "__main__":
    print(json.dumps(PressureSlice.description()))
