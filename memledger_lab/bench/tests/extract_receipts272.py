#!/usr/bin/env python3
"""Extract physical receipt events from archived real GPU runs.

This command only reads an archived result directory. It does not start a
server, change environment variables, or infer a semantic receipt from a raw
timestamp. Raw phase intervals remain named as observations until their
meaning is independently verified.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any


REPO = Path(__file__).resolve().parents[3]
DEFAULT_RUN = REPO / "memledger_lab" / "results" / "wakeup268" / "trial"
DEFAULT_OUT = REPO / "docs" / "research" / "272-spec-goals"


FIELDS = [
    "source_run",
    "trial",
    "event_type",
    "event_id",
    "op",
    "role",
    "start_ns",
    "end_ns",
    "elapsed_ms",
    "phase_forward_ms",
    "phase_post_forward_ms",
    "phase_settle_ms",
    "fwd_ms",
    "cpu_ms",
    "mem_ms",
    "graph_ms",
    "admitted",
    "signal",
    "received",
    "woke",
    "source_file",
]


class ExtractReceipts272:
    Any = Any
    DEFAULT_OUT = DEFAULT_OUT
    DEFAULT_RUN = DEFAULT_RUN
    FIELDS = FIELDS
    Path = Path
    REPO = REPO
    argparse = argparse
    csv = csv
    json = json
    statistics = statistics

    @staticmethod
    def read_json(path: Path, default: Any) -> Any:
        if not path.exists():
            return default
        with path.open("r", encoding="utf-8") as handle:
            return ExtractReceipts272.json.load(handle)



    @staticmethod
    def ms(start: Any, end: Any) -> str:
        try:
            return f"{(float(end) - float(start)) / 1_000_000.0:.9f}"
        except (TypeError, ValueError):
            return ""



    @staticmethod
    def number(value: Any) -> str:
        try:
            return f"{float(value):.9f}"
        except (TypeError, ValueError):
            return ""



    @staticmethod
    def event(**kwargs: Any) -> dict[str, str]:
        row = {field: "" for field in ExtractReceipts272.FIELDS}
        for key, value in kwargs.items():
            if key in row and value is not None:
                row[key] = str(value)
        return row



    @staticmethod
    def extract_trial(trial_dir: Path, output: list[dict[str, str]]) -> dict[str, Any]:
        trial = trial_dir.name
        source_run = str(trial_dir)
        batch_path = trial_dir / "guard1_target.batch.json"
        batch_paths = sorted(trial_dir.glob("guard*_target.batch.json"))
        if batch_paths:
            batch_path = batch_paths[0]

        event_counts: dict[str, int] = {}
        elapsed: dict[str, list[float]] = {}

        for batch_path in batch_paths:
            batch = ExtractReceipts272.read_json(batch_path, {})
            rows = batch.get("batches", []) if isinstance(batch, dict) else []
            profiles = batch.get("profile", []) if isinstance(batch, dict) else []
            for index, item in enumerate(rows):
                if not isinstance(item, list) or len(item) < 7:
                    continue
                t0, t1, t2, t3, t4, t5 = item[:6]
                op = item[6]
                role = item[8] if len(item) > 8 else ""
                output.append(
                    ExtractReceipts272.event(
                        source_run=source_run,
                        trial=trial,
                        event_type="batch_phase",
                        event_id=f"{batch_path.stem}:{index}",
                        op=op,
                        role=role,
                        start_ns=t0,
                        end_ns=t5,
                        elapsed_ms=ExtractReceipts272.ms(t0, t5),
                        phase_forward_ms=ExtractReceipts272.ms(t2, t3),
                        phase_post_forward_ms=ExtractReceipts272.ms(t3, t4),
                        phase_settle_ms=ExtractReceipts272.ms(t4, t5),
                        source_file=str(batch_path),
                    )
                )
                event_counts["batch_phase"] = event_counts.get("batch_phase", 0) + 1
                try:
                    elapsed.setdefault("batch_phase", []).append((float(t5) - float(t0)) / 1_000_000.0)
                except (TypeError, ValueError):
                    pass

            for index, item in enumerate(profiles):
                if not isinstance(item, dict):
                    continue
                output.append(
                    ExtractReceipts272.event(
                        source_run=source_run,
                        trial=trial,
                        event_type="profile_observation",
                        event_id=f"{batch_path.stem}:profile:{item.get('i', index)}",
                        op=item.get("gate", ""),
                        role=item.get("roles", ""),
                        elapsed_ms=item.get("stream_ms"),
                        fwd_ms=ExtractReceipts272.number(float(item.get("fwd_ns", 0)) / 1_000_000.0),
                        cpu_ms=ExtractReceipts272.number(float(item.get("cpu_ns", 0)) / 1_000_000.0),
                        mem_ms=ExtractReceipts272.number(float(item.get("mem_ns", 0)) / 1_000_000.0),
                        graph_ms=ExtractReceipts272.number(float(item.get("graph_ns", 0)) / 1_000_000.0),
                        admitted=item.get("admit"),
                        source_file=str(batch_path),
                    )
                )
                event_counts["profile_observation"] = event_counts.get("profile_observation", 0) + 1

        for client_path in sorted(trial_dir.glob("guard*_target.client.json")):
            client = ExtractReceipts272.read_json(client_path, {})
            for tx_id, item in (client.get("tx", {}) if isinstance(client, dict) else {}).items():
                if not isinstance(item, dict):
                    continue
                begin = item.get("begin", [None, None])
                publish = item.get("publish", [None, None])
                if len(begin) >= 2:
                    output.append(
                        ExtractReceipts272.event(
                            source_run=source_run,
                            trial=trial,
                            event_type="transaction_begin",
                            event_id=f"{client_path.stem}:{tx_id}:begin",
                            start_ns=begin[0],
                            end_ns=begin[1],
                            elapsed_ms=ExtractReceipts272.ms(begin[0], begin[1]),
                            source_file=str(client_path),
                        )
                    )
                    event_counts["transaction_begin"] = event_counts.get("transaction_begin", 0) + 1
                if len(publish) >= 2:
                    output.append(
                        ExtractReceipts272.event(
                            source_run=source_run,
                            trial=trial,
                            event_type="transaction_publish",
                            event_id=f"{client_path.stem}:{tx_id}:publish",
                            start_ns=publish[0],
                            end_ns=publish[1],
                            elapsed_ms=ExtractReceipts272.ms(publish[0], publish[1]),
                            source_file=str(client_path),
                        )
                    )
                    event_counts["transaction_publish"] = event_counts.get("transaction_publish", 0) + 1

        for event_name, suffix in (("fence", "fences"), ("retire", "retire")):
            for path in sorted(trial_dir.glob(f"guard*_target.{suffix}.json")):
                payload = ExtractReceipts272.read_json(path, {})
                if not isinstance(payload, dict):
                    continue
                for key, item in payload.items():
                    if event_name == "fence" and isinstance(item, dict):
                        start, end = item.get("a"), item.get("b")
                    elif event_name == "retire" and isinstance(item, list) and len(item) >= 2:
                        start, end = item[0], item[1]
                    else:
                        continue
                    output.append(
                        ExtractReceipts272.event(
                            source_run=source_run,
                            trial=trial,
                            event_type=event_name,
                            event_id=f"{path.stem}:{key}",
                            start_ns=start,
                            end_ns=end,
                            elapsed_ms=ExtractReceipts272.ms(start, end),
                            source_file=str(path),
                        )
                    )
                    event_counts[event_name] = event_counts.get(event_name, 0) + 1

        for path in sorted(trial_dir.glob("guard*_target.notice.json")):
            payload = ExtractReceipts272.read_json(path, {})
            for index, item in enumerate(payload.get("waits", []) if isinstance(payload, dict) else []):
                if not isinstance(item, dict):
                    continue
                start, end = item.get("start"), item.get("end")
                output.append(
                    ExtractReceipts272.event(
                        source_run=source_run,
                        trial=trial,
                        event_type="notification_wait",
                        event_id=f"{path.stem}:{index}",
                        start_ns=start,
                        end_ns=end,
                        elapsed_ms=ExtractReceipts272.ms(start, end),
                        signal=item.get("signal"),
                        received=item.get("received"),
                        woke=item.get("woke"),
                        source_file=str(path),
                    )
                )
                event_counts["notification_wait"] = event_counts.get("notification_wait", 0) + 1

        return {"trial": trial, "events": sum(event_counts.values()), "counts": event_counts, "source": source_run}



    @staticmethod
    def main() -> int:
        parser = ExtractReceipts272.argparse.ArgumentParser()
        parser.add_argument("--run", type=ExtractReceipts272.Path, default=ExtractReceipts272.DEFAULT_RUN)
        parser.add_argument("--output-dir", type=ExtractReceipts272.Path, default=ExtractReceipts272.DEFAULT_OUT)
        args = parser.parse_args()

        rows: list[dict[str, str]] = []
        summary = {"source_run": str(args.run), "trials": []}
        for trial_dir in [args.run]:
            summary["trials"].append(ExtractReceipts272.extract_trial(trial_dir, rows))

        args.output_dir.mkdir(parents=True, exist_ok=True)
        csv_path = args.output_dir / "physical_receipts_272.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = ExtractReceipts272.csv.DictWriter(handle, fieldnames=ExtractReceipts272.FIELDS)
            writer.writeheader()
            writer.writerows(rows)

        by_type: dict[str, list[float]] = {}
        for row in rows:
            try:
                by_type.setdefault(row["event_type"], []).append(float(row["elapsed_ms"]))
            except (TypeError, ValueError):
                continue
        summary["event_count"] = len(rows)
        summary["elapsed_ms"] = {
            name: {
                "count": len(values),
                "p50": ExtractReceipts272.statistics.median(values),
                "p95": sorted(values)[max(0, int(len(values) * 0.95) - 1)],
                "max": max(values),
            }
            for name, values in by_type.items()
            if values
        }
        summary["semantic_policy"] = "raw phase intervals are observations and are not renamed as delivery or receipt without independent mapping"
        (args.output_dir / "receipt_summary_272.json").write_text(ExtractReceipts272.json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(ExtractReceipts272.json.dumps({"output": str(csv_path), "event_count": len(rows), "trials": summary["trials"]}, ensure_ascii=False))
        return 0



if __name__ == "__main__":
    raise SystemExit(ExtractReceipts272.main())
