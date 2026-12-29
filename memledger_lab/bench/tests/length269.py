"""CPU evidence replay for the exact effective-length boundary."""
from __future__ import annotations
import csv, math, statistics
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path("docs/research/268-release-notify")
OUT = Path("docs/research/269-length-cpu")
ARMS = ("A1", "B1", "B2", "A2")
BANDS = ((129, 192, "129_192"), (193, 256, "193_256"),
         (257, 384, "257_384"), (385, 10**9, "above384"))

class Length269:
    ARMS = ARMS
    BANDS = BANDS
    BASE = BASE
    Counter = Counter
    OUT = OUT
    Path = Path
    csv = csv
    defaultdict = defaultdict
    math = math
    statistics = statistics

    @staticmethod
    def read_csv(name):
        with (Length269.BASE / name).open(newline="", encoding="utf-8") as f:
            return list(Length269.csv.DictReader(f))


    @staticmethod
    def write_csv(name, rows):
        Length269.OUT.mkdir(parents=True, exist_ok=True)
        if not rows:
            raise AssertionError(name)
        keys = list(rows[0])
        with (Length269.OUT / name).open("w", newline="", encoding="utf-8") as f:
            w = Length269.csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)


    @staticmethod
    def qband(n):
        n = int(float(n))
        for lo, hi, name in Length269.BANDS:
            if lo <= n <= hi:
                return name
        raise AssertionError(n)


    @staticmethod
    def percentile(values, p):
        xs = sorted(float(x) for x in values)
        if not xs:
            return 0.0
        if len(xs) == 1:
            return xs[0]
        k = (len(xs) - 1) * p
        a, b = Length269.math.floor(k), Length269.math.ceil(k)
        return xs[a] + (xs[b] - xs[a]) * (k - a)


    @staticmethod
    def median(values):
        return Length269.statistics.median([float(x) for x in values]) if values else 0.0


    @staticmethod
    def main():
        batches = Length269.read_csv("execution_batches.csv")
        queries = Length269.read_csv("constraints_queries.csv")
        longq = Length269.read_csv("long_queries.csv")
        hist = Length269.read_csv("historic_shapes.csv")
        assert len(batches) == 197
        assert len(queries) == 656
        assert len([r for r in longq if r["section"] == "268"]) == 229
        assert {r["arm"] for r in batches} == set(Length269.ARMS)
        assert sum(int(r["live"]) > 128 for r in batches) == 197

        # This is a replay of recorded physical intervals. It never predicts a
        # rescue and never mutates the SGLang or service runtime.
        rows = []
        for arm in Length269.ARMS:
            for _, _, band in Length269.BANDS:
                xs = [r for r in batches if r["arm"] == arm and Length269.qband(r["live"]) == band]
                if not xs:
                    continue
                runs = [float(r["run"]) for r in xs]
                rows.append(dict(
                    arm=arm, band=band, n=len(xs),
                    run_median_ms=round(Length269.median(runs), 5),
                    run_p95_ms=round(Length269.percentile(runs, .95), 5),
                    run_max_ms=round(max(runs), 5),
                    over55=sum(v > 55 for v in runs),
                    under55=sum(v <= 55 for v in runs),
                    blocked_batches=sum(int(r["blocked"]) > 0 for r in xs),
                    confirmed_batches=sum(int(r["confirmed"]) > 0 for r in xs),
                    confirmed_peers=sum(int(r["confirmed"]) for r in xs),
                    self_overrun=sum(int(r["self_overrun"]) for r in xs),
                    nonpreemptive_boundary=sum(
                        float(r["run"]) > 55 and int(r["confirmed"]) > 0
                        and float(r["deadline_slack"]) >= 0 for r in xs),
                ))
        Length269.write_csv("length_execution.csv", rows)

        # Stable-query view keeps the causal categories separate.
        qrows = []
        long_map = {(r["arm"], r["id"]): int(float(r["max_tokens"]))
                    for r in longq if r["section"] == "268"}
        for arm in Length269.ARMS:
            qs = [r for r in queries if r["arm"] == arm and float(r["peak"]) > 55]
            long_qs = [r for r in qs if (arm, r["id"]) in long_map]
            for _, _, band in Length269.BANDS:
                ids = {r["id"] for r in long_qs
                       if Length269.qband(long_map[(arm, r["id"])]) == band}
                subset = [r for r in long_qs if r["id"] in ids]
                qrows.append(dict(
                    arm=arm, band=band, n=len(subset),
                    first_only=sum(r["quadrant"] == "first_only" for r in subset),
                    gap_only=sum(r["quadrant"] == "gap_only" for r in subset),
                    both=sum(r["quadrant"] == "both" for r in subset),
                    repeated_gap=sum(r["all_gaps"] not in ("none", "") for r in subset),
                ))
        Length269.write_csv("length_query_failures.csv", qrows)

        hrows = [r for r in hist if r["tenant"] == "all"]
        assert sum(int(r["n"]) for r in hrows) == 3584
        assert sum(int(r["n"]) for r in hrows if r["span"] != "1_128") == 878
        Length269.write_csv("historical_lengths.csv", hrows)

        checks = [
            dict(check="recorded_long_batch_count", value=197, status="pass"),
            dict(check="historical_queries", value=3584, status="pass"),
            dict(check="historical_over128", value=878, status="pass"),
            dict(check="exact_bands", value="129_192|193_256|257_384|above384", status="pass"),
            dict(check="interpretation", value="recorded_event_replay_only", status="pass"),
            dict(check="online_mutation", value="none", status="pass"),
        ]
        Length269.write_csv("validation.csv", checks)

        print("length execution")
        for r in rows:
            print(r)
        print("historical", hrows)
        print("validated", len(rows), len(qrows), len(hrows))


if __name__ == "__main__":
    Length269.main()
