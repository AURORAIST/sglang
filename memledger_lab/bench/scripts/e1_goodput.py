#!/usr/bin/env python3
"""Post-process E1 runs to add Goodput_SLO after event completeness checks."""
from __future__ import annotations

import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

SLO_TTFT = 120.0
SLO_GAP = 55.0


class E1Goodput:
    Path = Path
    datetime = datetime
    json = json
    statistics = statistics
    sys = sys
    timezone = timezone
    SLO_GAP = SLO_GAP
    SLO_TTFT = SLO_TTFT

    @staticmethod
    def now():
        return E1Goodput.datetime.now(E1Goodput.timezone.utc).isoformat()



    @staticmethod
    def analyze_run(base: Path):
        metrics_path = base / "metrics.json"
        if not metrics_path.exists():
            return None
        metrics = E1Goodput.json.loads(metrics_path.read_text())
        run_dir = base / "data"
        run_meta = E1Goodput.json.loads((run_dir / "run.json").read_text())
        summary = E1Goodput.json.loads((run_dir / "summary.json").read_text())
        plan = E1Goodput.json.loads((run_dir / "plan.json").read_text())
        all_row = next((r for r in summary.get("rows", []) if r.get("scope") == "all"), {})
        planned = int((plan.get("counts") or {}).get("query") or 0)

        events = []
        with (run_dir / "events.jsonl").open(encoding="utf8") as handle:
            for line in handle:
                if line.strip():
                    events.append(E1Goodput.json.loads(line))
        qs = [e for e in events if e.get("op") == "query"]

        required_fields = ["ttft_ms", "gaps_ms", "ok", "output_tokens", "finish", "duration_ms"]
        missing = {
            field: sum(1 for q in qs if q.get(field) is None)
            for field in required_fields
        }
        complete_events = len(qs) == planned and not any(missing.values())
        outcome_note = {
            "summary_failures": all_row.get("failures"),
            "summary_timeouts": all_row.get("timeouts"),
            "summary_skipped": all_row.get("skipped"),
            "event_ok_false": sum(1 for q in qs if not q.get("ok")),
            "reject_cancel_error_separately_recorded": False,
            "note": "runtime currently records failures/timeouts/skipped and ok flag; separate reject/cancel/error outcomes are not emitted",
        }

        completed = 0
        completed_slo = 0
        slo_joint = 0
        for q in qs:
            gaps = q.get("gaps_ms") or []
            max_gap = max(gaps) if gaps else 0.0
            ttft = q.get("ttft_ms")
            is_completed = bool(q.get("ok")) and int(q.get("output_tokens") or 0) > 0
            is_slo = ttft is not None and float(ttft) <= E1Goodput.SLO_TTFT and max_gap <= E1Goodput.SLO_GAP
            if is_completed:
                completed += 1
            if is_slo:
                slo_joint += 1
                if is_completed:
                    completed_slo += 1

        seconds = float(run_meta.get("seconds") or metrics.get("run_meta", {}).get("seconds") or 0.0)
        goodput = {
            "definition": "N(completed and SLO-compliant) / T_experiment",
            "T_experiment_seconds": seconds,
            "T_experiment_source": "run.json seconds (pipeline replay start to drain)",
            "planned_queries": planned,
            "executed_queries": len(qs),
            "completed_queries": completed,
            "completed_and_SLO_queries": completed_slo,
            "Goodput_SLO_per_s": round(completed_slo / seconds, 6) if seconds > 0 else None,
            "Goodput_completed_per_s": round(completed / seconds, 6) if seconds > 0 else None,
            "Goodput_executed_per_s": round(len(qs) / seconds, 6) if seconds > 0 else None,
            "slo_rule": {"ttft_ms_max": E1Goodput.SLO_TTFT, "max_gap_ms_max": E1Goodput.SLO_GAP},
            "arrival_context": {
                "trace": str((run_meta.get("parameters") or {}).get("trace")),
                "plan_sha256": (run_meta.get("plan") or {}).get("sha256"),
                "timeline_arrival_span_ms": all_row.get("timeline_arrival_span_ms"),
                "timeline_queries_planned": all_row.get("timeline_queries_planned"),
                "timeline_sessions_planned": all_row.get("timeline_sessions_planned"),
                "timeline_sessions_completed": all_row.get("timeline_sessions_completed"),
            },
            "event_completeness": {
                "complete_planned_events": complete_events,
                "query_events": len(qs),
                "planned_query_count": planned,
                "missing_fields": missing,
            },
            "outcome_fields": outcome_note,
            "scope_warning": (
                None
                if complete_events and len(qs) == completed
                else "planned/executed/completed counts differ or fields missing; Goodput computed from observed query events and must be reported with counts"
            ),
        }
        metrics["goodput"] = goodput
        metrics_path.write_text(E1Goodput.json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
        return goodput



    @staticmethod
    def main():
        root = E1Goodput.Path(E1Goodput.sys.argv[1]).resolve()
        results = []
        by_cfg = {}
        for round_idx in (1, 2, 3):
            for cfg in ("A", "B", "C", "D"):
                base = root / f"round-{round_idx:02d}" / cfg
                g = E1Goodput.analyze_run(base)
                if g is None:
                    continue
                row = {"round": round_idx, "config": cfg, **g}
                results.append(row)
                by_cfg.setdefault(cfg, []).append(row)
        aggregate = {"generated_at": E1Goodput.now(), "root": str(root), "runs": results, "per_config": {}}
        for cfg, rows in by_cfg.items():
            vals = [r["Goodput_SLO_per_s"] for r in rows if r.get("Goodput_SLO_per_s") is not None]
            aggregate["per_config"][cfg] = {
                "runs": len(rows),
                "Goodput_SLO_per_s": {
                    "median": round(E1Goodput.statistics.median(vals), 6) if vals else None,
                    "min": round(min(vals), 6) if vals else None,
                    "max": round(max(vals), 6) if vals else None,
                    "values": [round(v, 6) for v in vals],
                },
            }
        (root / "e1_goodput.json").write_text(
            E1Goodput.json.dumps(aggregate, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
        )
        lines = [
            "\n## Goodput_SLO (post-processed)\n\n",
            "Definition: `Goodput_SLO = N(completed and SLO-compliant) / T_experiment`, "
            "where `T_experiment` is pipeline replay wall seconds from start to drain; "
            "SLO uses fixed TTFT<=120ms and max gap<=55ms.\n\n",
            "| Round | Config | Planned | Executed | Completed | Completed&SLO | T (s) | Goodput_SLO/s | Event completeness |\n",
            "|---:|---|---:|---:|---:|---:|---:|---:|---|\n",
        ]
        for r in results:
            lines.append(
                f"| {r['round']} | {r['config']} | {r['planned_queries']} | {r['executed_queries']} | "
                f"{r['completed_queries']} | {r['completed_and_SLO_queries']} | {r['T_experiment_seconds']:.2f} | "
                f"{r['Goodput_SLO_per_s']} | {r['event_completeness']['complete_planned_events']} |\n"
            )
        lines.append(
            "\nNotes: all rows must be read together with the same Trace arrival process "
            "(timeline arrival span and planned/executed counts are in `e1_goodput.json`). "
            "Current runtime does not separately emit reject/cancel/error outcomes; failures/timeouts/missing are retained.\n"
        )
        report = root / "E1_REPORT.md"
        if report.exists():
            old = report.read_text(encoding="utf8")
            marker = "\n## Goodput_SLO (post-processed)\n"
            if marker in old:
                old = old.split(marker)[0]
            report.write_text(old + "".join(lines), encoding="utf8")
        print(E1Goodput.json.dumps(aggregate.get("per_config"), indent=2, ensure_ascii=False))



if __name__ == "__main__":
    E1Goodput.main()
