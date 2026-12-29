"""CPU upper-bound simulation for chunking long prefill around decode windows."""
from __future__ import annotations
import csv, math, statistics
from pathlib import Path

BASE = Path("docs/research/268-release-notify")
OUT = Path("docs/research/270-chunk-sim")
ARMS = ("A1", "B1", "B2", "A2")
TARGETS = (32, 40, 48, 52)
OVERHEADS = (0, 1, 2, 4, 6, 7, 8)

class Chunk270:
    ARMS = ARMS
    BASE = BASE
    OUT = OUT
    OVERHEADS = OVERHEADS
    Path = Path
    TARGETS = TARGETS
    csv = csv
    math = math
    statistics = statistics

    @staticmethod
    def read_csv(name):
        with (Chunk270.BASE / name).open(newline="", encoding="utf-8") as f:
            return list(Chunk270.csv.DictReader(f))


    @staticmethod
    def write_csv(name, rows):
        Chunk270.OUT.mkdir(parents=True, exist_ok=True)
        if not rows:
            raise AssertionError(name)
        with (Chunk270.OUT / name).open("w", newline="", encoding="utf-8") as f:
            w = Chunk270.csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


    @staticmethod
    def band(n):
        n = int(float(n))
        if n <= 192: return "129_192"
        if n <= 256: return "193_256"
        if n <= 384: return "257_384"
        return "above384"


    @staticmethod
    def q(v):
        return round(float(v), 5)


    @staticmethod
    def simulate(rows, target, overhead, mode):
        selected = []
        for r in rows:
            # The policy input is a currently observed active decode candidate in
            # this offline replay. It is deliberately reported as an upper bound.
            active = int(r["blocked"]) > 0
            confirmed = int(r["confirmed"]) > 0
            use = mode == "all" or (mode == "active" and active) or (
                mode == "confirmed" and confirmed)
            if use:
                d = float(r["run"])
                chunks = max(1, Chunk270.math.ceil(d / target))
                cuts = chunks - 1
                extra = cuts * overhead
            else:
                chunks, cuts, extra = 1, 0, 0.0
            selected.append(dict(
                arm=r["arm"], idx=r["idx"], tenant=r["tenant"], band=Chunk270.band(r["live"]),
                run_ms=Chunk270.q(r["run"]), target_ms=target, overhead_ms=overhead,
                use=int(use), chunks=chunks, cuts=cuts, added_ms=Chunk270.q(extra),
                segment_bound_ms=Chunk270.q(target + overhead if cuts else d if use else float(r["run"])),
                deadline_slack_ms=Chunk270.q(float(r["deadline_slack"])),
                slack_after_ms=Chunk270.q(float(r["deadline_slack"]) - extra),
                blocked=int(r["blocked"]), confirmed=int(r["confirmed"]),
                candidate_safe=int(use and target + overhead <= 55 and
                                   float(r["deadline_slack"]) - extra >= 0),
                self_overrun_after=int(use and
                                      float(r["deadline_slack"]) - extra < 0),
                potential_windows=int(r["confirmed"]) if use and
                                    target + overhead <= 55 else 0))
        return selected


    @staticmethod
    def main():
        batches = Chunk270.read_csv("execution_batches.csv")
        assert len(batches) == 197
        assert sum(int(r["live"]) > 128 for r in batches) == 197
        detail = []
        summary = []
        for mode in ("native", "all", "active", "confirmed"):
            for target in Chunk270.TARGETS:
                for overhead in Chunk270.OVERHEADS:
                    if mode == "native":
                        rows = [dict(
                            arm=r["arm"], idx=r["idx"], tenant=r["tenant"], band=Chunk270.band(r["live"]),
                            run_ms=Chunk270.q(r["run"]), target_ms=target, overhead_ms=overhead,
                            use=0, chunks=1, cuts=0, added_ms=0.0,
                            segment_bound_ms=Chunk270.q(r["run"]),
                            deadline_slack_ms=Chunk270.q(float(r["deadline_slack"])),
                            slack_after_ms=Chunk270.q(float(r["deadline_slack"])),
                            blocked=int(r["blocked"]), confirmed=int(r["confirmed"]),
                            candidate_safe=0, self_overrun_after=int(r["self_overrun"]),
                            potential_windows=0) for r in batches]
                    else:
                        rows = Chunk270.simulate(batches, target, overhead, mode)
                    safe_parameter = int(target + overhead <= 55)
                    eligible = [r for r in rows if r["use"] and safe_parameter]
                    summary.append(dict(
                        mode=mode, target_ms=target, overhead_ms=overhead,
                        safe_parameter=safe_parameter, batches=len(rows),
                        selected=sum(r["use"] for r in rows),
                        cuts=sum(r["cuts"] for r in rows),
                        added_ms=Chunk270.q(sum(float(r["added_ms"]) for r in rows)),
                        selected_blocked=sum(int(r["blocked"]) > 0 for r in rows if r["use"]),
                        candidate_safe=sum(r["candidate_safe"] for r in rows),
                        self_overrun_after=sum(r["self_overrun_after"] for r in rows),
                        potential_windows=sum(r["potential_windows"] for r in rows),
                        residual_confirmed=sum(int(r["confirmed"]) for r in rows)
                                          - sum(r["potential_windows"] for r in rows),
                        max_segment_bound=Chunk270.q(max(float(r["segment_bound_ms"]) for r in rows)),
                    ))
                    if mode != "native":
                        detail.extend(rows)
        Chunk270.write_csv("strategy_summary.csv", summary)
        Chunk270.write_csv("strategy_cases.csv", detail)
        print("summary")
        for r in summary:
            if r["mode"] in ("active", "confirmed") and r["target_ms"] in (40, 48):
                print(r)


if __name__ == "__main__":
    Chunk270.main()
