"""CPU-only checks of the unpublished contract against sealed daybase receipts.

Run from the isolated repository root. Returns 1 on a contract mismatch and
2 on missing/invalid evidence. Never submits work or writes original receipts.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from zipfile import ZipFile

from unified_tail_model import UnifiedTailModel as model
from unified_tail_model import UnifiedTailModel
ModelViolation = UnifiedTailModel.ModelViolation
PoolLedger = UnifiedTailModel.PoolLedger
R = UnifiedTailModel.RequestPhase
from unified_tail_model import UnifiedTailModel
RequestRecord = UnifiedTailModel.RequestRecord
S = UnifiedTailModel.SessionPhase
SessionRecord = UnifiedTailModel.SessionRecord

REPORT = Path("docs/research/tail/daybase")
ROOT = Path("memledger_lab/results/tail/daybase")
PLANNER = Path("overlay/python/sglang/srt/memory/scheduler/service_plan.py")


class VerifyUnifiedTail:
    UnifiedTailModel = UnifiedTailModel
    Counter = Counter
    ModelViolation = ModelViolation
    PLANNER = PLANNER
    Path = Path
    PoolLedger = PoolLedger
    R = R
    REPORT = REPORT
    ROOT = ROOT
    RequestRecord = RequestRecord
    S = S
    SessionRecord = SessionRecord
    SimpleNamespace = SimpleNamespace
    ZipFile = ZipFile
    defaultdict = defaultdict
    json = json
    math = math
    model = model
    sha256 = sha256
    sys = sys

    @staticmethod
    def require(ok, why):
        if not ok:
            raise ValueError(why)



    @staticmethod
    def digest(path):
        with path.open("rb") as stream:
            h = VerifyUnifiedTail.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()



    @staticmethod
    def read(path):
        return VerifyUnifiedTail.json.loads(path.read_bytes())



    @staticmethod
    def rejected(operation):
        try:
            operation()
        except VerifyUnifiedTail.ModelViolation:
            return True
        return False



    @staticmethod
    def pending(row):
        # The terminal stream does not supply a version. Zero is an unused field
        # in this transition check. No admission or publication is inferred here.
        q = VerifyUnifiedTail.RequestRecord(row["public"], row["lane"], 0)
        for step in (VerifyUnifiedTail.R.ELIGIBLE, VerifyUnifiedTail.R.ADMITTED, VerifyUnifiedTail.R.RUNNING, VerifyUnifiedTail.R.STREAMING, VerifyUnifiedTail.R.TERMINAL_PENDING):
            q.transition(step)
        return q



    @staticmethod
    def terminals(path):
        seen = set()
        with path.open() as stream:
            for line in stream:
                row = VerifyUnifiedTail.json.loads(line)
                VerifyUnifiedTail.require(row["success"] and row["public"] not in seen, "bad stream receipt")
                seen.add(row["public"])
                ctrls = row["controls"]
                VerifyUnifiedTail.require(ctrls[0][0] == "fence" and ctrls[-1][0] == "status"
                        and ctrls[-1][4] is False, "bad controls")
                prev = row["start"]
                for name, start, end, ok, _, lane in ctrls:
                    VerifyUnifiedTail.require(name in ("status", "fence") and ok and lane == row["lane"]
                            and prev <= start <= end <= row["end"], "wrong control owner/order")
                    prev = end
                q = VerifyUnifiedTail.pending(row)
                q.confirm(ctrls[0][2], ctrls[-1][2], inflight=ctrls[-1][4])
                q.transition(VerifyUnifiedTail.R.RELEASED)
                VerifyUnifiedTail.require(q.phase == VerifyUnifiedTail.R.RELEASED, "missing release transition")
        return len(seen)



    @staticmethod
    def guards(finish, events, quote):
        # Protocol boundary tests only. No measured latency or failure frequency
        # is derived from these deliberate invalid transitions.
        with finish.open() as stream:
            row = VerifyUnifiedTail.json.loads(next(stream))
        with events.open() as stream:
            event = next(r for r in map(VerifyUnifiedTail.json.loads, stream) if r["op"] == "query")
        ledger = VerifyUnifiedTail.PoolLedger()
        s = VerifyUnifiedTail.SessionRecord(event["session"], event["session_key"], event["tenant"])
        q = VerifyUnifiedTail.RequestRecord(row["public"], s.session_id, s.version)
        q.transition(VerifyUnifiedTail.R.ELIGIBLE)

        def admit():
            return VerifyUnifiedTail.model.can_admit(s, q, ledger, dependency_ready=True)

        checks = {"created_denied": not admit()}
        s.transition(VerifyUnifiedTail.S.READY)
        checks["ready_allowed"] = admit()
        checks["dependency_denied"] = not VerifyUnifiedTail.model.can_admit(s, q, ledger, dependency_ready=False)
        q.version += 1
        checks["wrong_version_denied"] = not admit()
        q.version -= 1
        for name in ("gpu_published", "gpu_candidate", "host"):
            capacity = ledger.free(name)
            for _ in range(capacity):
                ledger.reserve(name)
            checks[name + "_capacity"] = VerifyUnifiedTail.rejected(lambda: ledger.reserve(name))
            if name == "gpu_candidate":
                checks["full_candidate_denied"] = not admit()
            ledger.mark_uncertain(name)
            checks[name + "_quarantine"] = ledger.free(name) == 0 and VerifyUnifiedTail.rejected(lambda: ledger.reserve(name))
            ledger.recover(name)
            for _ in range(capacity - 1):
                ledger.release(name)
            checks[name + "_balanced"] = ledger.free(name) == capacity and VerifyUnifiedTail.rejected(lambda: ledger.release(name))
        for phase in (VerifyUnifiedTail.S.BUSY, VerifyUnifiedTail.S.PUBLISHING, VerifyUnifiedTail.S.UNCERTAIN, VerifyUnifiedTail.S.ISOLATED):
            s.transition(phase)
            checks[phase.value + "_denied"] = not admit()
        a, b = row["controls"][0][2], row["controls"][-1][2]
        VerifyUnifiedTail.require(a < b, "need distinct confirmation times")
        checks["early_confirm_denied"] = VerifyUnifiedTail.rejected(lambda: q.confirm(a, b, inflight=False))
        checks["out_of_order_denied"] = VerifyUnifiedTail.rejected(lambda: pending(row).confirm(b, a, inflight=False))
        checks["early_release_denied"] = VerifyUnifiedTail.rejected(lambda: pending(row).transition(R.RELEASED))
        test = VerifyUnifiedTail.pending(row)
        checks["missing_receipt_denied"] = VerifyUnifiedTail.rejected(lambda: test.transition(R.CONFIRMED))
        if not checks["missing_receipt_denied"]:
            test.transition(VerifyUnifiedTail.R.RELEASED)
            VerifyUnifiedTail.require(test.fence_ns is None and test.status_ns is None, "unexpected implicit receipt")
        w, ages, p, d = quote
        for name, value in (("nan", VerifyUnifiedTail.math.nan), ("infinite", VerifyUnifiedTail.math.inf)):
            checks[name + "_cost_denied"] = VerifyUnifiedTail.rejected(
                lambda: model.choose_window(model.compare_window(w, ages, 0, value, d)))
        checks["negative_cost_denied"] = VerifyUnifiedTail.rejected(lambda: model.compare_window(w, ages, 0, p, -d))
        return checks



    @staticmethod
    def planner_order(planner, scan, active, score, ages):
        """Exercise the real planner with the recorded quote, not a fitted cost.

        This isolates the ordering step after head selection. It does not predict
        how an alternative order would run or re-evaluate physical admission.
        """
        _, _, allow, _, prefix, heads, winner = scan
        VerifyUnifiedTail.require(allow and not prefix, "nonempty comparison")
        uid, commit, *_ = min(heads, key=lambda h: h[2])
        if winner is not None:
            uid, commit, *_ = next(h for h in heads if h[0] == winner)
        head = VerifyUnifiedTail.SimpleNamespace(req=VerifyUnifiedTail.SimpleNamespace(rid=uid), commit=bool(commit),
                               arrival=-score["head_wait_ms"] / 1000., service=0., charge=0.)
        live = [VerifyUnifiedTail.SimpleNamespace(rid=item[0]) for item in active]
        planner.p.last_token = {r.rid: -g / 1000. for r, g in zip(live, ages, strict=True)}
        planner.packed = lambda batch: score["extend_ms"] / 1000.
        planner.decode = lambda width: score["decode_ms"] / 1000.
        picked = planner._tail([head], live, [], 0., allow)
        current = planner.last_score
        VerifyUnifiedTail.require(current["order"] in ("extend_first", "decode_first"), "invalid planner order")
        VerifyUnifiedTail.require((picked is head) == (current["order"] == "extend_first"), "planner output mismatch")
        return current



    @staticmethod
    def compare(batch):
        # Use every real discretionary empty-adder score, including repeat scans.
        # A second denominator follows the evidence reader's physical-batch join.
        z = VerifyUnifiedTail.read(batch)
        win, bs = z["window274"], z["batches"]
        scans = {s[0]: s for s in win["search"]}
        details = {s[0]: s for s in z["decisions278"]}
        VerifyUnifiedTail.require(not (z["overflow"] or win["overflow"] or win["errors"]), "trace not complete")
        VerifyUnifiedTail.require(len(scans) == len(win["search"]) == len(z["decisions278"])
                and scans.keys() == details.keys(), "scan identity mismatch")
        by_order = VerifyUnifiedTail.Counter()
        checks, joined = {}, VerifyUnifiedTail.defaultdict(list)
        last_output = {}
        for i, _, _, _, _, members in win["batch"]:
            for uid, role, *rest in members:
                if role != "C" and rest[-2] == rest[-3] + 1:
                    last_output[uid] = i
        example = None
        policy = VerifyUnifiedTail.SimpleNamespace(arrival={}, is_commit=lambda r: False)
        current = VerifyUnifiedTail.model.planner.ServicePlanner(policy)
        planner_differences = 0
        score_differences = 0
        fallback = set()
        for seq, (_, score, active, _, _) in details.items():
            order = score["order"]
            by_order[order] += 1
            if order not in ("extend_first", "decode_first"):
                continue
            _, t, allow, live, prefix, _, winner = scans[seq]
            VerifyUnifiedTail.require(allow and not prefix and live and [r[0] for r in active] == live,
                    "not a valid empty-adder competition")
            # Same last-token -> arrival -> now rule as the sealed service_plan.
            # Report a strict complete-clock subset, without using this fallback.
            ages = []
            for _, last, arrived, _ in active:
                timestamp = last if last is not None else arrived
                if timestamp is None:
                    fallback.add(seq)
                    timestamp = t
                ages.append(max(0., (t - timestamp) / 1e6))
            w, p, d = (score[k] for k in ("head_wait_ms", "extend_ms", "decode_ms"))
            VerifyUnifiedTail.require(all(VerifyUnifiedTail.math.isfinite(x) and x >= 0 for x in (w, p, d, *ages)), "invalid quote")
            # Independent anchor: the deployed score itself, not a completion estimate.
            pref = [w + p] + [g + p + d for g in ages]
            dec = [w + d + p] + [g + d for g in ages]
            def loss(v):
                return max(v), VerifyUnifiedTail.math.fsum(a*a for a in v)
            recorded = "decode_first" if loss(dec) < loss(pref) else "extend_first"
            VerifyUnifiedTail.require(recorded == order, "cannot recover deployed selection")
            peak, sq = loss(dec if order == "decode_first" else pref)
            # Both monotonic timestamps are rounded to nanoseconds by the recorder.
            eps = 2e-6
            VerifyUnifiedTail.require(abs(peak - score["peak_ms"]) <= eps
                    and abs(sq - score["squared_ms2"]) <= len(pref)*eps*(2*peak+eps),
                    "cannot recover deployed score")
            pair = VerifyUnifiedTail.model.compare_window(w, ages, 0., p, d)
            choice = {"continue_extend": "extend_first", "close_extend": "decode_first"}[
                VerifyUnifiedTail.model.choose_window(pair)]
            current_score = VerifyUnifiedTail.planner_order(current, scans[seq], active, score, ages)
            planner_differences += current_score["order"] != order
            score_differences += (abs(current_score["peak_ms"] - score["peak_ms"]) > eps or
                                  abs(current_score["squared_ms2"] - score["squared_ms2"]) >
                                  len(pref)*eps*(2*peak+eps))
            for proposal, vector in zip(pair, (pref, dec), strict=True):
                VerifyUnifiedTail.require(all(VerifyUnifiedTail.math.isclose(x, y, abs_tol=eps, rel_tol=0.)
                            for x, y in zip((proposal.head_completion_ms, *proposal.active_wait_ms),
                                            vector, strict=True)), "candidate completion mismatch")
            checks[seq] = (order, choice)
            if example is None:
                example = (w, ages, p, d)
        prev = min(scans) - 1
        for i, _, _, end, _, members in win["batch"]:
            for seq in range(prev + 1, end + 1):
                if seq not in checks:
                    continue
                _, now, _, live, _, _, winner = scans[seq]
                if not bs[i][0] <= now <= bs[i][1]:
                    continue
                if winner is None and bs[i][8]:
                    continue
                if winner is not None and winner not in {m[0] for m in members}:
                    continue
                if any(last_output.get(uid, -1) < i for uid in live):
                    continue
                joined[i].append((seq, winner, tuple(sorted(live)), checks[seq][0]))
            prev = end
        unique = [group[-1][0] for group in joined.values() if len({x[1:] for x in group}) == 1]
        def counts(pairs):
            return {"n": len(pairs), "different": sum(a != b for a, b in pairs),
                    "order_pairs": dict(VerifyUnifiedTail.Counter(a + "->" + b for a, b in pairs))}
        VerifyUnifiedTail.require(example is not None and unique, "no comparisons")
        return {"all_orders": dict(by_order), "discretionary_scans": counts(list(checks.values())),
                "planner_order_differences": planner_differences,
                "planner_score_differences": score_differences,
                "scans_using_clock_fallback": len(fallback),
                "complete_clock_scans": counts([v for k, v in checks.items() if k not in fallback]),
                "unique_joined_batches": counts([checks[k] for k in unique]),
                "complete_clock_batches": counts([checks[k] for k in unique if k not in fallback])}, example



    @staticmethod
    def main():
        files = VerifyUnifiedTail.read(VerifyUnifiedTail.REPORT / "files.sha256.json")
        meta = VerifyUnifiedTail.read(VerifyUnifiedTail.REPORT / "summary.json")
        VerifyUnifiedTail.require(VerifyUnifiedTail.digest(VerifyUnifiedTail.REPORT / "files.sha256.json") == meta["receipts"], "wrong manifest")
        # The live source is allowed to evolve. Verify the original authority in
        # its sealed archive and the candidate independently in both source trees.
        expected = meta["modules"]["sglang.srt.memory.scheduler.service_plan"]
        archive = VerifyUnifiedTail.ROOT / "sources293.zip"
        VerifyUnifiedTail.require(VerifyUnifiedTail.digest(archive) == files["sources293.zip"], "measured source archive drift")
        with VerifyUnifiedTail.ZipFile(archive) as z:
            original = z.read("runtime/sglang/srt/memory/scheduler/service_plan.py")
            VerifyUnifiedTail.require(VerifyUnifiedTail.sha256(original).hexdigest() == expected, "measured planner differs from archive")
        relative = VerifyUnifiedTail.PLANNER.relative_to("overlay")
        runtime = VerifyUnifiedTail.Path("../sglang-0.5.16") / relative
        VerifyUnifiedTail.require(VerifyUnifiedTail.digest(VerifyUnifiedTail.PLANNER) == VerifyUnifiedTail.digest(runtime) == VerifyUnifiedTail.digest(VerifyUnifiedTail.Path(VerifyUnifiedTail.model.planner.__file__))
                == VerifyUnifiedTail.read(VerifyUnifiedTail.Path("manifest.json"))["files"][relative.as_posix()], "current planner drift")
        VerifyUnifiedTail.require(meta["objective"] == "tail" and meta["thresholds"] is None
                and meta["weights"] is False, "config mismatch")
        paths = []
        for key in ("trial/guard1_target.batch.json", "trial/guard1_target.finish.jsonl",
                    "trial/guard1_target/events.jsonl"):
            VerifyUnifiedTail.require(VerifyUnifiedTail.digest(VerifyUnifiedTail.ROOT / key) == files[key], "receipt mismatch: " + key)
            paths.append(VerifyUnifiedTail.ROOT / key)
        batch, finish, events = paths
        count = VerifyUnifiedTail.terminals(finish)
        VerifyUnifiedTail.require(count == VerifyUnifiedTail.read(VerifyUnifiedTail.REPORT / "evidence/checks.json")["verified"]["A1"]["all_streams"],
                "missing streams")
        windows, quote = VerifyUnifiedTail.compare(batch)
        cases = VerifyUnifiedTail.guards(finish, events, quote)
        failed = [name for name, passed in cases.items() if not passed]
        result = {"recording": meta["run"], "model_sha256": VerifyUnifiedTail.digest(VerifyUnifiedTail.Path(VerifyUnifiedTail.model.__file__)),
                  "measured_planner_sha256": expected, "verifier_sha256": VerifyUnifiedTail.digest(VerifyUnifiedTail.Path(__file__)),
                  "planner_sha256": VerifyUnifiedTail.digest(VerifyUnifiedTail.PLANNER), "manifest_sha256": meta["receipts"],
                  "terminal_receipts_checked": count, "guard_cases": len(cases),
                  "failed_guards": failed, "guards": cases, **windows,
                  "performance_claim": False, "intervention": False}
        result["passed"] = (not failed and windows["discretionary_scans"]["different"] == 0
                            and windows["planner_order_differences"] == windows["planner_score_differences"] == 0)
        print(VerifyUnifiedTail.json.dumps(result, indent=2))
        return 0 if result["passed"] else 1



if __name__ == "__main__":
    try:
        sys.exit(VerifyUnifiedTail.main())
    except Exception as error:
        print("Evidence check failed:", repr(error), file=sys.stderr)
        sys.exit(2)
