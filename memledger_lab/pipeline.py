"""The lab's whole flow in one file: plan -> replay -> probe/quality -> report.

The implementation is layered beside this file, and each layer only reads the
ones above it in this list:

* ``dataset/``      -- corpora registry, downloader and trace builders;
* ``pipeline.py``   -- unified hyperparameters, tenant table, versions and run record;
* ``bench/python/`` -- the replay engine (client, workload math, probes,
  reports) and the shadow/audit experiments built on top of it.

This file is the only CLI: it parses the knobs, then hands the whole flow to
the engine.  Run it from anywhere; the paths below are absolute.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from dataclasses import dataclass
from functools import lru_cache
import time
import math
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

LAB_ROOT = Path(__file__).resolve().parent
BENCH = LAB_ROOT / "bench" / "python"
for _path in (LAB_ROOT, BENCH):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

PIPELINE = Path(__file__).resolve()
DEFAULT_OVERLAY_MANIFEST = LAB_ROOT.parent / "manifest.json"
CONFIG_ENV_PREFIXES = ("MEMT_", "SGLANG_")
CONFIG_ENV_NAMES = frozenset(
    {
        "CHUNKED_PREFILL_SIZE",
        "MAX_RUNNING_REQUESTS",
        "MAX_TOTAL_TOKENS",
        "MAX_PREFILL_TOKENS",
        "MAX_RUNNING_REQUESTS_PER_DP",
        "PREFILL_TOKENS",
        "MEM_FRACTION_STATIC",
        "MEM_FRACTION",
        "PYTORCH_CUDA_ALLOC_CONF",
    }
)
_SECRET_MARKERS = ("_KEY", "KEYS", "SECRET", "PASSWORD", "CREDENTIAL", "AUTH")
CONFIG = LAB_ROOT / "configs" / "tenants.yaml"
SCHEMA = 1
# Lane order is part of the plan identity: quiet lanes are planned first.
GROUPS = ("quiet", "medium", "heavy", "deferred")


METRICS = (
    "ttft_p50_ms",
    "ttft_p95_ms",
    "ttft_max_ms",
    "ttft_with_wait_p50_ms",
    "ttft_with_wait_p95_ms",
    "admission_wait_p50_ms",
    "admission_wait_p95_ms",
    "commit_p50_ms",
    "commit_p95_ms",
    "commit_tps",
    "commits",
    "migrations",
    "migration_group_bytes",
    "migration_ms",
    "migration_bytes_per_slo_query",
    "recovery_ttft_p50_ms",
    "recovery_ttft_p95_ms",
    "resident_ttft_p50_ms",
    "resident_ttft_p95_ms",
    "slo_attainment_rate",
    "slo_goodput_qps",
    "slo_ttft_attainment_rate",
    "slo_gap_attainment_rate",
    "slo_queries",
    "slo_attaining_queries",
    "slo_missing_queries",
    "interference_worst_tenant_p95_ratio",
    "interference_direction_ratio",
    "interference_low_p95_ms",
    "interference_high_p95_ms",
    "interference_low_wait_p95_ms",
    "interference_high_wait_p95_ms",
    "frequency_rate_ratio_median",
    "fairness_tenants",
    "fairness_worst_tenant_slo_rate",
    "timeline_sessions_completed",
    "timeline_queries_unfinished",
    "timeline_sessions_active_p95",
)
TENANT_METRICS = (
    "median_tenant_p95_ms",
    "max_tenant_p95_ms",
    "worst_tenant_p95_ratio",
    "jain_tenant_ttft_p95",
    "worst_eligible_tenant_p95_ratio",
    "resource_jain",
    "resource_jain_demand_relative",
    "resource_jain_service",
    "resource_worst_share_ratio",
    "resource_share_ratio_median",
)


import os

from pathlib import Path

import subprocess

import sys

LAB = Path(__file__).resolve().parent

HOME = LAB.parent

START = LAB/"bench/scripts/start_nano.sh"

MODEL = HOME.parent/"models/MemT-1.0-Nano"

TOGGLES = ("MEMT_EXECUTION_WINDOW","MEMT_PREPARED_INGRESS","MEMT_RETRY_SLOT_CONFLICT",
           "MEMT_KV_PRESSURE_ONLY","MEMT_INLINE_RETIREMENT")

COMMON = dict(TP_SIZE="1", MAX_RUNNING="40", MAX_TOTAL_TOKENS="131072",
    PREFILL_TOKENS="8192", MEM_FRACTION="0.86", CHUNKED_PREFILL_SIZE="-1",
    MEMT_MAX_SESSIONS="40", MEMT_RESIDENT_SLOTS="4", MEMT_CANDIDATE_SLOTS="2",
    MEMT_HOST_SLOTS="21", MEMT_KV_UNITS="3477", MEMT_MAX_INFLIGHT_COMMITS="2",
    MEMT_MIN_KV_TOKENS="2048", MEMT_MAX_HOST_STATE_BYTES="4294967296",
    MEMT_POLICY="lru", MEMT_SLOT_POLICY="lazy", MEMT_AUTO_EVICT="1",
    MEMT_ADAPTIVE_BUDGET="0", MEMT_KV_PRESSURE_RECLAIM="1", MEMT_FAIR_GUARD="1",
    MEMT_VDQ_RAW="1", MEMT_VDQ="1", MEMT_VDQ_DECODE_WIDTH="8", MEMT_PREFILL_TILE="128",
    MEMT_PREFILL_GRAPH="1", MEMT_DECODE_GRAPH="1", MEMT_PREFILL_GRAPH_MAX="128",
    MEMT_PREFILL_GRAPH_BS=" ".join(map(str,range(8,129))), MEMT_NUMERICS="strict",
    MEMT_EXPERIMENT_COMMIT_PREFILL_GRAPH="1", MEMT_GRAPH_STATS_INTERVAL="0",
    MEMT_COMMIT_WINDOW_TOKENS="512", MEMT_QUERY_WINDOW_TOKENS="2048",
    MEMT_EXPERIMENT_TERMINAL_HANDOFF="0",
    # L1 admission is explicit in the main profile. A zero concurrency value
    # keeps the historical immediate-refusal path for controlled ablations.
    MEMT_RESTORE_CONCURRENCY="1", MEMT_RESTORE_TENANT_FAIR="0",
    MEMT_RESTORE_ADMISSION_TIMEOUT_MS="15000")

import argparse

import hashlib

import json

import time

BASE = HOME.parent

TEST = LAB/"bench/tests"

TRACE = BASE/"dataset/mixed_trace_15k"

SOURCE = LAB/"results/tail/handoff1/trial"

PLAN = SOURCE/"guard1_target"

RUNS = BASE/"experiment-runs/abc-v1"

DEFAULT_TREE = BASE/"experiment-runs/archive/p2-p6-check/runtime-check"

PIN = "fc7998fba7970b33890eb12182aaf0b14d3fb7e532d776685bc99652a4c70190"

META = "1dee9effdbc03868f9b205bdb67336d77c7c3d310762e884ad34436bedf82eda"


class Pipeline:
    def __init__(self):
        pass
    def arguments(self):
        parser = argparse.ArgumentParser(description=__doc__)
        commands = parser.add_subparsers(dest="command", required=True)
        MainService = Pipeline.MainService
        server = commands.add_parser("serve", help="Run the unified Tail model through the native launcher")
        server.add_argument("--tree", type=Path, required=True, help="Verified SGLang runtime tree")
        server.add_argument("--model", type=Path, default=MainService.MODEL)
        server.add_argument("--device", type=int)
        server.add_argument("--port", type=int, default=31800)
        server.add_argument("--state-dir", type=Path)
        server.add_argument("--check-only", action="store_true", help="Check model settings and launcher without a GPU")
        server.add_argument("--restore-concurrency", type=int, default=1,
                            help="Bounded L1 restore admission concurrency, 0 disables the queue")
        server.add_argument("--restore-tenant-fair", action="store_true",
                            help="Use weighted tenant round-robin for restore admissions")
        server.add_argument("--commit-greedy", action="store_true",
                help="Greedy completion token for internal merged commits only")
        server.add_argument("--empty-read", action="store_true",
                help="Use logical leases for proven pristine Qwen MEM queries")
        server.add_argument("--admission-wake", action="store_true",
                            help="Experimental: retry after confirmed release, still subject to native admission")
        server.add_argument("--restore-admission-timeout-ms", type=int, default=15000,
                            help="Maximum time a capacity admission waits inside the service")
        audit = commands.add_parser("evaluate", help="Read data, model modules and user outcomes from an existing timeline")
        audit.add_argument("--trace", type=Path, required=True)
        audit.add_argument("--run", type=Path, required=True)
        audit.add_argument("--against", type=Path, help="Optional complete reference run for descriptive pairing")
        for name in ("plan", "run", "probe", "quality"):
            cmd = commands.add_parser(name)
            cmd.add_argument("--trace", type=Path, required=True)
            cmd.add_argument(
                "--out", type=Path, required=True, help="New directory for this run"
            )
            if name != "plan":
                cmd.add_argument("--url", default="http://127.0.0.1:30000")
                cmd.add_argument("--timeout", type=int, default=300)
                cmd.add_argument("--label", default="default")
            if name == "quality":
                cmd.add_argument("--empty", action="store_true")
                cmd.add_argument("--limit", type=int, default=0)
            if name == "run":
                cmd.add_argument(
                    "--plan",
                    type=Path,
                    help="Replay an existing canonical plan instead of generating one",
                )
                cmd.add_argument(
                    "--measure-recovery",
                    action="store_true",
                    help="Ask the session for its KV residency before each query",
                )
                cmd.add_argument("--arrived-plans", action="store_true", help="Send estimates only for already due version dependencies")
                cmd.add_argument("--slo-profile", choices=["fixed","length","off"], help="Default: read server contract, legacy fixed if missing")
                cmd.add_argument("--slo-ttft-ms", type=float, help="Base budget, before length multiplier")
                cmd.add_argument("--slo-gap-ms", type=float)
                cmd.add_argument("--baseline-arm", choices=["A","B","C"], default=argparse.SUPPRESS,
                                 help="Validate the frozen baseline arm before replay")
                cmd.add_argument("--require-joint-planner", action="store_true", default=argparse.SUPPRESS,
                                 help="Require matching VDQ joint planner, verify dispatch deltas")
                cmd.add_argument("--restore-concurrency", type=int, default=1,
                                 help="Bounded L1 restore admission concurrency, 0 disables the queue")
                cmd.add_argument("--restore-tenant-fair", action="store_true",
                                 help="Use weighted tenant round-robin for restore admissions")
                cmd.add_argument("--commit-greedy", action="store_true",
                        help="Greedy completion token for internal merged commits only")
                cmd.add_argument("--empty-read", action="store_true",
                        help="Use logical leases for proven pristine Qwen MEM queries")
                cmd.add_argument("--admission-wake", action="store_true",
                                    help="Experimental: retry after confirmed release, still subject to native admission")
                cmd.add_argument("--restore-admission-timeout-ms", type=int, default=15000,
                                 help="Maximum time a capacity admission waits inside the service")
            if name in ("plan", "run"):
                cmd.add_argument("--profile", choices=PROFILES, default="small")
                cmd.add_argument(
                    "--retain", action=argparse.BooleanOptionalAction, default=True
                )
                cmd.add_argument("--only", help="Run one tenant from the original assignment")
                # Timeline mode replaces waves with per-tenant session arrivals over
                # one virtual day, replayed ``--speedup`` times faster. Frequency is
                # then the tenant's sessions per day, not its turn interval.
                cmd.add_argument(
                    "--timeline",
                    action="store_true",
                    help="Replay per-tenant session arrivals instead of wave batches",
                )
                cmd.add_argument(
                    "--sessions-per-day",
                    default="",
                    help="Sessions per virtual day by group, e.g. quiet=16,heavy=32",
                )
                # Frequency is a per-tenant property, not only a group constant:
                # ``quiet-00=250`` gives that one tenant the arrival rate of the heavy
                # group while keeping its group label for the report.
                cmd.add_argument(
                    "--tenant-intervals",
                    default="",
                    help="Per-tenant query interval in ms, e.g. quiet-00=250,heavy-00=1200",
                )
                cmd.add_argument("--arrival", choices=["spread", "poisson", "gamma", "burst"], default="spread")
                cmd.add_argument(
                    "--scenario",
                    choices=["W1", "W2", "W3", "W4", "W5"],
                    help="Paper W1-W5 scenario preset; explicit flags override its defaults",
                )
                cmd.add_argument("--skew80", action="store_true", help="Top fifth supplies 80 percent of sessions")
                cmd.add_argument("--revisit-ms", type=int, default=0, help="Minimum wall-clock idle time after first nonfinal publish")
                for flag, default in REPLAY_DEFAULTS:
                    cmd.add_argument("--" + flag.replace("_", "-"), type=int, default=default)
        args = parser.parse_args()
        if getattr(args,"baseline_arm",None):
            args.require_joint_planner = True
        for key, value in vars(args).items():
            if type(value) is int and (
                value < 0 or (value == 0 and key in MUST_BE_POSITIVE)
            ):
                parser.error(f"Invalid value for {key}")
        if hasattr(args, "restore_admission_timeout_ms") and args.restore_admission_timeout_ms <= 0:
            parser.error("restore-admission-timeout-ms must be positive")
        args.tenant_intervals = self.parse_intervals(getattr(args, "tenant_intervals", ""))
        args.sessions_per_day = self.parse_counts(
            getattr(args, "sessions_per_day", ""), GROUP_SESSIONS_PER_DAY
        )
        if getattr(args, "scenario", None):
            from workload import Workload
            explicit = {
                token[2:].split("=", 1)[0].replace("-", "_")
                for token in sys.argv[1:]
                if token.startswith("--")
            }
            Workload.apply_scenario(args, explicit=explicit)
        return args

    def parse_counts(self, text, known):
        """``group=count`` pairs into a count map; empty text means the defaults."""
        counts = {}
        for item in text.split(",") if text else ():
            group, separator, value = item.partition("=")
            if (
                not separator
                or group not in known
                or not value.isdigit()
                or int(value) <= 0
            ):
                raise ValueError(f"Invalid sessions-per-day entry: {item!r}")
            counts[group] = int(value)
        return counts

    def parse_intervals(self, text):
        """``tenant=ms`` pairs into an interval map; empty text means no override."""
        intervals = {}
        for item in text.split(",") if text else ():
            tenant, separator, value = item.partition("=")
            if not separator or not tenant or not value.isdigit() or int(value) <= 0:
                raise ValueError(f"Invalid --tenant-intervals entry: {item!r}")
            intervals[tenant] = int(value)
        return intervals

    def main(self):
        args = self.arguments()
        if args.command == "serve":
            return Pipeline.MainService().serve(args)
        if args.command == "evaluate":
            import json
            from report import TailEvaluation
            evaluate = TailEvaluation.evaluate
            print(json.dumps(evaluate(args.trace,args.run,args.against),indent=2,allow_nan=False))
            return 0
        from runner import Runner as runner
        return asyncio.run(runner.run(args))

    class MultiRun:
        def __init__(self):
            pass
        def _now(self):
            return datetime.now(timezone.utc).isoformat()

        def _number(self, value):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return None
            if not math.isfinite(value):
                return None
            return float(value)

        def _metric_stats(self, values):
            clean = [value for value in (self._number(item) for item in values) if value is not None]
            if not clean:
                return None
            return {
                "runs": len(clean),
                "median": round(statistics.median(clean), 3),
                "min": round(min(clean), 3),
                "max": round(max(clean), 3),
                "mean": round(statistics.mean(clean), 3),
                "values": [round(value, 3) for value in clean],
            }

        def _all_row(self, summary_payload):
            for row in summary_payload.get("rows", ()):
                if row.get("scope") == "all":
                    return row
            return {}

        def _jain(self, values):
            clean = [
                value
                for value in (self._number(item) for item in values)
                if value is not None and value >= 0
            ]
            if not clean:
                return None
            total = sum(clean)
            squares = sum(value * value for value in clean)
            if squares <= 0:
                return None
            return (total * total) / (len(clean) * squares)

        def _server_fairness(self, run_dir):
            path = Path(run_dir) / "after.json"
            if not path.exists():
                return {}
            try:
                payload = json.loads(path.read_text(encoding="utf8"))
                stats = payload.get("/memt/stats") or {}
                resources = stats.get("tenant_resources") or {}
                fairness = resources.get("fairness") or {}
                return fairness if isinstance(fairness, dict) else {}
            except (OSError, ValueError, TypeError, AttributeError):
                return {}

        def _tenant_metrics(self, summary_payload, server_fairness=None):
            server_fairness = server_fairness or {}
            p95 = {}
            eligible = {}
            for row in summary_payload.get("rows", ()):
                scope = row.get("scope")
                if not isinstance(scope, str) or not scope.startswith("u-"):
                    continue
                value = self._number(row.get("ttft_p95_ms"))
                if value is not None:
                    p95[scope] = value
                    queries = self._number(row.get("queries"))
                    if queries is not None and queries >= 8:
                        eligible[scope] = value
            service = server_fairness.get("service") or {}
            metrics = {
                "tenants": len(p95),
                "median_tenant_p95_ms": None,
                "max_tenant_p95_ms": None,
                "max_tenant_p95_tenant": None,
                "worst_tenant_p95_ratio": None,
                "jain_tenant_ttft_p95": None,
                "worst_eligible_tenant_p95_ratio": None,
                "resource_jain": self._number(server_fairness.get("jain_resource")),
                "resource_jain_demand_relative": self._number(
                    server_fairness.get("jain_demand_relative")
                ),
                "resource_jain_service": self._number(service.get("jain_service")),
                "resource_worst_share_ratio": self._number(
                    server_fairness.get("worst_share_ratio")
                ),
                "resource_share_ratio_median": self._number(
                    server_fairness.get("share_ratio_median")
                ),
            }
            if p95:
                median = statistics.median(p95.values())
                worst_tenant = max(p95, key=p95.get)
                metrics.update(
                    {
                        "median_tenant_p95_ms": round(median, 3),
                        "max_tenant_p95_ms": round(p95[worst_tenant], 3),
                        "max_tenant_p95_tenant": worst_tenant,
                        "worst_tenant_p95_ratio": (
                            round(p95[worst_tenant] / median, 3) if median else None
                        ),
                    }
                )
            if eligible:
                eligible_median = statistics.median(eligible.values())
                jain = self._jain(eligible.values())
                metrics["jain_tenant_ttft_p95"] = (
                    round(jain, 6) if jain is not None else None
                )
                metrics["worst_eligible_tenant_p95_ratio"] = (
                    round(max(eligible.values()) / eligible_median, 3)
                    if eligible_median
                    else None
                )
            return metrics

        def summarize_run(self, directory):
            """Read one completed run and return the fields compared across repeats."""
            run_dir = Path(directory)
            run_meta = json.loads((run_dir / "run.json").read_text(encoding="utf8"))
            summary_payload = json.loads(
                (run_dir / "summary.json").read_text(encoding="utf8")
            )
            all_row = self._all_row(summary_payload)
            metrics = {name: self._number(all_row.get(name)) for name in METRICS}
            return {
                "run": run_meta,
                "summary": summary_payload,
                "metrics": {name: value for name, value in metrics.items() if value is not None},
                "tenant_metrics": self._tenant_metrics(
                    summary_payload, self._server_fairness(run_dir)
                ),
            }

        def aggregate_runs(self, runs):
            """Combine metric dictionaries from successful runs into median/range cells."""
            aggregate = {}
            for metric in METRICS:
                stats = self._metric_stats(run.get("metrics", {}).get(metric) for run in runs)
                if stats is not None:
                    aggregate[metric] = stats
            tenant_aggregate = {}
            for metric in TENANT_METRICS:
                stats = self._metric_stats(
                    run.get("tenant_metrics", {}).get(metric) for run in runs
                )
                if stats is not None:
                    tenant_aggregate[metric] = stats
            return aggregate, tenant_aggregate

        def build_parser(self):
            parser = argparse.ArgumentParser(description=__doc__)
            parser.add_argument("--url", default="http://127.0.0.1:30000")
            parser.add_argument("--trace", required=True, type=Path)
            parser.add_argument("--plan", type=Path)
            parser.add_argument(
                "--out", required=True, type=Path, help="New directory for all repeats"
            )
            parser.add_argument("--label", default="multirun")
            parser.add_argument("--runs", type=int, default=3)
            parser.add_argument("--timeout", type=int, default=300)
            parser.add_argument(
                "--python",
                default=sys.executable,
                help="Python interpreter used to invoke pipeline.py",
            )
            return parser

        def _write(self, root, payload):
            (root / "multirun.json").write_text(
                json.dumps(payload, indent=2, default=str) + "\n", encoding="utf8"
            )

        def run_multirun(self, args, passthrough=(), *, invoke=subprocess.run):
            if args.runs < 1:
                raise ValueError("--runs must be at least 1")
            if not Path(args.trace).is_dir():
                raise ValueError(f"Trace directory not found: {args.trace}")
            if args.plan is not None and not Path(args.plan).is_dir():
                raise ValueError(f"Plan directory not found: {args.plan}")
            out = Path(args.out)
            out.mkdir(parents=True, exist_ok=False)
            snapshot = Versions.configuration_snapshot(
                trace_root=args.trace, plan_root=args.plan
            )
            metadata = {
                "schema": "memt-multirun-v1",
                "label": args.label,
                "runs_requested": args.runs,
                "runs_completed": 0,
                "complete": False,
                "started_at": self._now(),
                "finished_at": None,
                "command": [str(args.python), str(PIPELINE), *sys.argv[1:]],
                "configuration": snapshot,
                "configuration_sha256": snapshot["sha256"],
                "configuration_consistent": True,
                "server_capacity_consistent": True,
                "runs": [],
                "aggregate": {},
                "tenant_aggregate": {},
            }
            self._write(out, metadata)
            config_hashes = set()
            capacity_digests = set()
            successful = []
            for index in range(1, args.runs + 1):
                label = f"{args.label}-r{index:02d}"
                run_dir = out / f"run-{index:02d}"
                command = [
                    str(args.python),
                    str(PIPELINE),
                    "run",
                    "--trace",
                    str(args.trace),
                    "--out",
                    str(run_dir),
                    "--url",
                    str(args.url),
                    "--timeout",
                    str(args.timeout),
                    "--label",
                    label,
                ]
                if args.plan is not None:
                    command.extend(["--plan", str(args.plan)])
                command.extend(str(item) for item in passthrough)
                log_path = out / f"run-{index:02d}.log"
                process = invoke(command, capture_output=True, text=True)
                log_path.write_text(
                    (process.stdout or "")
                    + ("\n" if process.stdout and process.stderr else "")
                    + (process.stderr or ""),
                    encoding="utf8",
                )
                entry = {
                    "index": index,
                    "label": label,
                    "directory": str(run_dir),
                    "log": str(log_path),
                    "command": command,
                    "returncode": process.returncode,
                    "complete": False,
                }
                if process.returncode == 0:
                    try:
                        collected = self.summarize_run(run_dir)
                    except (OSError, ValueError, KeyError) as error:
                        entry["error"] = f"{type(error).__name__}: {error}"
                    else:
                        run_meta = collected["run"]
                        entry["complete"] = bool(run_meta.get("complete")) and not run_meta.get(
                            "failures"
                        )
                        entry["seconds"] = run_meta.get("seconds")
                        entry["metrics"] = collected["metrics"]
                        entry["tenant_metrics"] = collected["tenant_metrics"]
                        configuration = run_meta.get("configuration") or {}
                        if configuration:
                            config_hash = configuration.get("sha256")
                            entry["configuration_sha256"] = config_hash
                            config_hashes.add(config_hash)
                        capacity = (run_meta.get("capabilities") or {}).get("capacity")
                        if capacity is not None:
                            entry["server_capacity"] = capacity
                            digest = json.dumps(
                                capacity, sort_keys=True, separators=(",", ":")
                            )
                            capacity_digests.add(digest)
                        if entry["complete"]:
                            successful.append(entry)
                else:
                    entry["error"] = f"pipeline exited with status {process.returncode}"
                metadata["runs"].append(entry)
                metadata["runs_completed"] = len(successful)
                metadata["configuration_consistent"] = len(config_hashes) <= 1
                metadata["server_capacity_consistent"] = len(capacity_digests) <= 1
                metadata["aggregate"], metadata["tenant_aggregate"] = self.aggregate_runs(
                    successful
                )
                self._write(out, metadata)
                if not entry["complete"]:
                    break
            metadata["complete"] = len(successful) == args.runs
            metadata["finished_at"] = self._now()
            self._write(out, metadata)
            return metadata

        def main(self, argv=None):
            parser = self.build_parser()
            args, passthrough = parser.parse_known_args(argv)
            if passthrough and passthrough[0] == "--":
                passthrough = passthrough[1:]
            try:
                metadata = self.run_multirun(args, passthrough)
            except (OSError, ValueError) as error:
                print(f"multirun error: {error}", file=sys.stderr)
                return 2
            print(
                json.dumps(
                    {
                        "label": metadata["label"],
                        "complete": metadata["complete"],
                        "runs_completed": metadata["runs_completed"],
                        "runs_requested": metadata["runs_requested"],
                        "configuration_sha256": metadata["configuration_sha256"],
                        "configuration_consistent": metadata["configuration_consistent"],
                        "server_capacity_consistent": metadata["server_capacity_consistent"],
                        "aggregate": metadata["aggregate"],
                        "tenant_aggregate": metadata["tenant_aggregate"],
                    },
                    indent=2,
                    default=str,
                )
            )
            return 0 if metadata["complete"] else 1

    class MainService:
        LAB = LAB
        HOME = HOME
        START = START
        MODEL = MODEL
        TOGGLES = TOGGLES
        COMMON = COMMON
        def __init__(self):
            pass
        def configuration(self, *, window=True, prepared_ingress=True, retry_slot=True,
                          pressure_only=True, inline_retirement=True,
                          restore_concurrency=1, restore_tenant_fair=False,
                          restore_admission_timeout_ms=15000, admission_wake=False, empty_read=False,
                          commit_greedy=False):
            """One Tail objective. Individual execution modules remain independently testable."""
            controls=(window,prepared_ingress,retry_slot,pressure_only,inline_retirement)
            if not all(type(v) is bool for v in controls) or (prepared_ingress and not window):
                raise ValueError("invalid execution module combination")
            if type(restore_concurrency) is not int or restore_concurrency < 0:
                raise ValueError("restore_concurrency must be a nonnegative integer")
            if type(commit_greedy) is not bool:
                raise ValueError("commit_greedy must be bool")
            if type(empty_read) is not bool:
                raise ValueError("empty_read must be bool")
            if type(admission_wake) is not bool or (admission_wake and restore_concurrency == 0):
                raise ValueError("admission_wake requires an enabled restore queue")
            if type(restore_tenant_fair) is not bool:
                raise ValueError("restore_tenant_fair must be bool")
            if type(restore_admission_timeout_ms) is not int or restore_admission_timeout_ms <= 0:
                raise ValueError("restore_admission_timeout_ms must be positive")
            return dict(COMMON,MEMT_VDQ_OBJECTIVE="tail",MEMT_VDQ_SLO_PROFILE="off",
                        MEMT_EXPERIMENT_COMMIT_GREEDY=str(int(commit_greedy)),
                        MEMT_EXPERIMENT_EMPTY_READ=str(int(empty_read)),
                        MEMT_EXPERIMENT_ADMISSION_WAKE=str(int(admission_wake)),
                        MEMT_RESTORE_CONCURRENCY=str(restore_concurrency),
                        MEMT_RESTORE_TENANT_FAIR=str(int(restore_tenant_fair)),
                        MEMT_RESTORE_ADMISSION_TIMEOUT_MS=str(restore_admission_timeout_ms),
                        **{key:str(int(value)) for key,value in zip(TOGGLES,controls,strict=True)})

        def environment(self, config,tree,device,port):
            env={k:v for k,v in os.environ.items() if not k.startswith(("MEMT_","SGLANG_","PYTHONPATH"))}
            env.update(config)
            env.update(CUDA_VISIBLE_DEVICES=device,MEMT_PORT=str(port),MEMT_PYTHON=sys.executable,
                       MEMT_SGLANG_ROOT=str(tree.resolve()),MEMT_OVERLAY_ROOT=str(HOME),
                       PYTHONDONTWRITEBYTECODE="1",HF_HUB_DISABLE_TELEMETRY="1",DO_NOT_TRACK="1",
                       OTEL_SDK_DISABLED="true",HF_HUB_OFFLINE="1")
            return env

        def verify_runtime(self, plan,config):
            """Fail a declared module when its native execution path silently fell back."""
            def require(ok, message):
                if not ok:
                    raise ValueError(message)
            require(plan["objective"]==config["MEMT_VDQ_OBJECTIVE"],"wrong ordering")
            if plan["objective"]=="tail":
                require((plan["slo_profile"],plan["ttft_base_ms"],plan["gap_ms"])==("off",None,None),
                        "wrong server timing profile")
            active=plan["runtime_policy"]
            window,prepared,retry,pressure,inline=(config[k]=="1" for k in TOGGLES)
            for key,value in dict(retry_slot=retry,prepared_ingress=prepared,kv_pressure_only=pressure,
                                  handoff=inline,inline=inline,prefix_preview=window).items():
                require(active.get(key) is value,"feature drift: "+key)
            require(active.get("receive_retry") is False,"second receive must stay off")
            expected=dict(commit=int(config["MEMT_COMMIT_WINDOW_TOKENS"]),
                          query=int(config["MEMT_QUERY_WINDOW_TOKENS"]),shared_only=True,
                          pressure_only=pressure,prepare_guard=prepared)
            require("window" in active and active["window"]==(expected if window else None),"wrong execution window")
            # Newer snapshots expose the L1 admission module. Older archived evidence
            # remains readable, while live runs must agree with the declared profile.
            admission = active.get("admission")
            if admission is not None:
                require(admission.get("restore_concurrency") == int(config["MEMT_RESTORE_CONCURRENCY"]),
                        "feature drift: restore_concurrency")
                require(admission.get("restore_tenant_fair") == (config["MEMT_RESTORE_TENANT_FAIR"] == "1"),
                        "feature drift: restore_tenant_fair")
                require(admission.get("timeout_ms") == int(config["MEMT_RESTORE_ADMISSION_TIMEOUT_MS"]),
                        "feature drift: restore_admission_timeout_ms")

        def verify_main(self, snapshot, *, capabilities=None, config=None):
            """Require the main model at both live boundaries of an unlabelled Tail run."""
            cfg=self.configuration() if config is None else config
            vdq=snapshot["/memt/vdq"]
            self.verify_runtime(vdq["service_plan"],cfg)
            if vdq["policy"]!=cfg["MEMT_POLICY"] or vdq["decode_width"]!=int(cfg["MEMT_VDQ_DECODE_WIDTH"]):
                raise ValueError("main admission policy drift")
            resources=(vdq.get("tiers") or {}).get("resources") or {}
            resident = int(cfg["MEMT_RESIDENT_SLOTS"])
            candidate = int(cfg["MEMT_CANDIDATE_SLOTS"])
            floor = int(cfg["MEMT_HOST_SLOTS"])
            spill = int(cfg["MEMT_MAX_SESSIONS"]) - resident
            # The native allocator reserves one restore scratch slot before consuming
            # the source. A declared host pool is a floor, not the observed capacity.
            required = spill + 1 if cfg["MEMT_AUTO_EVICT"]=="1" and spill>0 else 0
            host = max(floor, required)
            if capabilities is not None:
                expected_commit = cfg.get("MEMT_EXPERIMENT_COMMIT_GREEDY", "0") == "1"
                if capabilities.get("commit_greedy", False) is not expected_commit:
                    raise ValueError("feature drift: commit_greedy")
                expected_empty = cfg.get("MEMT_EXPERIMENT_EMPTY_READ", "0") == "1"
                if capabilities.get("empty_read_enabled", False) is not expected_empty:
                    raise ValueError("feature drift: empty_read")
                expected_wake = cfg.get("MEMT_EXPERIMENT_ADMISSION_WAKE", "0") == "1"
                reported_wake = (capabilities.get("admission_queue") or {}).get("wake_on_release", False)
                if reported_wake is not expected_wake:
                    raise ValueError("feature drift: admission_wake")
                capacity = capabilities.get("capacity") or {}
                declared, actual = capacity.get("declared") or {}, capacity.get("effective") or {}
                expected = dict(resident_slots=resident, candidate_slots=candidate,
                                host_slots=floor, kv_units=int(cfg["MEMT_KV_UNITS"]))
                if any(declared.get(k)!=v for k,v in expected.items()):
                    raise ValueError("main capacity drift: declared")
                size = actual.get("session_bytes")
                if type(size) is not int or size<=0:
                    raise ValueError("missing physical session size")
                host_bytes = min(host*size, int(cfg["MEMT_MAX_HOST_STATE_BYTES"]))
                host = host_bytes // size
                effective = dict(host_slots=host, host_bytes=host_bytes, resident_slots=resident,
                                 published_budget_slots=resident, candidate_slots=candidate,
                                 published_state_bytes=resident*size, candidate_state_bytes=candidate*size,
                                 gpu_state_bytes=(resident+candidate)*size)
                if host<required or any(actual.get(k)!=v for k,v in effective.items()):
                    raise ValueError("main capacity drift: effective")
            for tier,count in (("gpu",resident),("dram",host)):
                if (resources.get(tier) or {}).get("capacity_slots")!=count:
                    raise ValueError("main capacity drift: "+tier)
            slots = (snapshot.get("/memt/stats") or {}).get("slot_observation") or {}
            if (slots.get("published_capacity_slots"),slots.get("candidate_capacity_slots"))!=(resident,candidate):
                raise ValueError("main capacity drift: physical slots")

        def serve(self, args):
            """Run the existing launcher in the foreground. No experiment hooks or archived code."""
            import json
            if not 1024<=args.port<=65535:
                raise ValueError("invalid service port")
            if not (args.model/"config.json").is_file():
                raise ValueError("model configuration not found")
            cfg=self.configuration(
                restore_concurrency=getattr(args, "restore_concurrency", 1),
                commit_greedy=getattr(args, "commit_greedy", False),
                empty_read=getattr(args, "empty_read", False),
                admission_wake=getattr(args, "admission_wake", False),
                restore_tenant_fair=getattr(args, "restore_tenant_fair", False),
                restore_admission_timeout_ms=getattr(args, "restore_admission_timeout_ms", 15000),
            )
            command=["bash",str(START),str(args.model.resolve())]
            if args.check_only:
                env=self.environment(cfg,args.tree,"",args.port)
                env["SGLANG_BIN"]="/usr/bin/echo"
                checked=subprocess.run(command,env=env,capture_output=True,text=True)
                if checked.returncode:
                    raise ValueError((checked.stderr+checked.stdout)[-600:])
                flags=checked.stdout.splitlines()[-1]
                if not flags.startswith("serve ") or "--disable-overlap-schedule" not in flags:
                    raise ValueError("launch verification failed")
                # Parse the same production parameters without importing GPU operators.
                env["PYTHONPATH"]=str(args.tree.resolve()/"python")
                check=subprocess.run([sys.executable,"-c",
                    "import runpy,sys,json,os; "
                    "p=runpy.run_path(sys.argv[1])['Params'].from_env(); "
                    "w=runpy.run_path(sys.argv[2])['ExecutionOptions'].from_env(os.environ); "
                    "print(json.dumps(dict(objective=p.objective,profile=p.slo_profile,"
                    "enabled=p.enabled,shared_guard_required=p.fair_guard,execution=vars(w))))",
                    str(HOME/"overlay/python/sglang/srt/memory/params.py"),
                    str(HOME/"overlay/python/sglang/srt/memory/scheduler/execution_window.py")],
                    env=env,text=True,capture_output=True,check=True)
                effective=json.loads(check.stdout)
                if not (effective["enabled"] and effective["shared_guard_required"]
                        and effective["objective"]=="tail" and effective["profile"]=="off"):
                    raise ValueError("main Tail profile was not selected")
                print(json.dumps(dict(status="cpu_launch_check",model=effective,flags=flags),indent=2))
                return 0
            if args.device is None or args.device<0 or args.state_dir is None:
                raise ValueError("explicit --device and new --state-dir required for a live service")
            env=self.environment(cfg,args.tree,str(args.device),args.port)
            args.state_dir.mkdir(parents=True,mode=0o700,exist_ok=False)
            env["MEMT_STATE_DIRECTORY"]=str(args.state_dir.resolve())
            env["MEMT_SCOPED_LEDGER_PATH"]=str((args.state_dir/"scoped-ledger.jsonl").resolve())
            os.execve("/bin/bash",command,env)


    class AbcBaseline:
        LAB = LAB
        HOME = HOME
        BASE = BASE
        TEST = TEST
        TRACE = TRACE
        MODEL = MODEL
        SOURCE = SOURCE
        PLAN = PLAN
        RUNS = RUNS
        DEFAULT_TREE = DEFAULT_TREE
        PIN = PIN
        META = META
        TOGGLES = TOGGLES
        COMMON = COMMON
        time = time
        def __init__(self, service=None):
            self.service = service or Pipeline.MainService()

        def need(self, ok, reason):
            if not ok:
                raise ValueError(reason)

        def sha(self, p):
            with p.open("rb") as fp:
                return hashlib.file_digest(fp,"sha256").hexdigest()

        def read(self, p):
            return json.loads(p.read_bytes())

        def write(self, p, data):
            tmp=p.with_name(p.name+".tmp")
            with tmp.open("x") as f:
                json.dump(data,f,ensure_ascii=False,allow_nan=False,indent=2)
            tmp.replace(p)

        def target_for(self, arm):
            self.need(arm in ("A","B","C"),"invalid baseline arm")
            return ("length",120.,120.) if arm=="A" else ("off",None,None)

        def configuration(self, arm):
            profile,_,_=self.target_for(arm)
            if arm=="C":
                return self.service.configuration()
            cfg=self.service.configuration(window=False,prepared_ingress=False,retry_slot=False,
                                   pressure_only=False,inline_retirement=False)
            if arm=="A":
                cfg.update(MEMT_VDQ_OBJECTIVE="slack_fit",MEMT_VDQ_SLO_PROFILE=profile)
            return cfg

        def verify_policy(self, arm, plan):
            self.service.verify_runtime(plan,self.configuration(arm))
            self.need((plan["slo_profile"],plan["ttft_base_ms"],plan["gap_ms"])==self.target_for(arm),
                 "wrong server timing profile")

        def inputs(self, tree):
            self.need(self.sha(PLAN/"plan.jsonl")==PIN and self.sha(PLAN/"plan.json")==META,"plan changed")
            meta=self.read(PLAN/"plan.json")
            self.need(meta["plan_sha256"]==PIN and self.sha(TRACE/"corpus.jsonl")==meta["trace"]["corpus_sha256"],
                 "workload drift")
            for i in (2,3,4):
                self.need(self.sha(SOURCE/f"guard{i}_target/plan.jsonl")==PIN,"different source plans")
            self.need((MODEL/"config.json").is_file(),"model not found")
            proc=subprocess.run([sys.executable,str(HOME/"tools/sync_overlay.py"),"check","--target",str(tree)],
                                capture_output=True,text=True)
            self.need(proc.returncode==0,(proc.stderr+proc.stdout)[:400])
            files=[HOME/"manifest.json",LAB/"pipeline.py",LAB/"bench/scripts/start_nano.sh",
                   TEST/"observe277/sitecustomize.py",TEST/"trace263.py"]
            files.extend(sorted((LAB/"bench/python").glob("*.py")))
            files.extend([LAB/"tail.py",HOME/"tools/sync_overlay.py"])
            files.extend([LAB/"configs/tenants.yaml"])
            shards={p.name:[p.stat().st_size,p.stat().st_mtime_ns] for p in MODEL.glob("*.safetensors")}
            self.need(shards and all(row[0]>0 for row in shards.values()),"missing model shards")
            index=MODEL/"model.safetensors.index.json"
            self.need(set(self.read(index)["weight_map"].values())<=set(shards),"missing indexed weight files")
            common=dict(model_config=self.sha(MODEL/"config.json"),model_index=self.sha(index),model_inventory=shards,
                plan=PIN,corpus=meta["trace"]["corpus_sha256"],
                count=meta["counts"],source={str(p.relative_to(HOME)):self.sha(p) for p in files},
                tree=str(tree.resolve()),common=COMMON)
            return common

        def environment(self, arm,tree,device,port,root=None):
            env=self.service.environment(self.configuration(arm),tree,device,port)
            env["PYTHONPATH"]=os.pathsep.join(map(str,[TEST/"observe277",LAB,TEST,LAB/"bench/python"]))
            if root is not None:
                env.update(MEMT_ABC_RUN=str(root),MEMT_STATE_DIRECTORY=str(root/"state"),
                           MEMT_SCOPED_LEDGER_PATH=str(root/"state"/"scoped-ledger.jsonl"))
            return env

        def install_capture(self, scheduler, root):
            """Arm only after the client claims the run. Never capture server warm-up."""
            from trace263 import Trace263
            ReceiptWindow = Trace263.ReceiptWindow
            original=scheduler.process_input_requests
            hook=None
            deadline=0
            def process(items):
                nonlocal deadline,hook
                result=original(items)
                now=self.time.monotonic_ns()
                if now<deadline:
                    return result
                deadline=now+100_000_000
                closing=(root/"seal").is_file()
                if hook is None:
                    if closing:
                        scheduler.process_input_requests=original
                        return result
                    if not (root/"start-capture").is_file():
                        return result
                    hook=ReceiptWindow(scheduler.vdq.planner,scheduler.memory.runtime.worker_sessions,root.name)
                    hook.decision.resource_source=scheduler
                    self.write(root/"capture-ready.json",dict(worker=os.getpid(),run=root.name))
                data=hook.collect(final=closing)
                if closing:
                    scheduler.process_input_requests=original
                    self.write(root/"receipts.json",dict(p0=data))
                return result
            scheduler.process_input_requests=process

        def wait_record(self, path,timeout=25):
            deadline=self.time.monotonic()+timeout
            while not path.is_file() and self.time.monotonic()<deadline:
                self.time.sleep(.2)
            self.need(path.is_file(),"worker did not acknowledge "+path.name)
            return self.read(path)

        def activate(self, scheduler, root):
            """Called by the normal TP1 event loop hook. No intervention or graph overrides."""
            spec=self.read(root/"design.json")
            arm=spec["arm"]
            planner=scheduler.vdq.planner
            self.need(scheduler.ps.attn_tp_size==1 and not scheduler.enable_overlap,"unsupported topology")
            self.need(scheduler.vdq.guard is scheduler.fair_guard and scheduler.fair_guard is not None,"guard inactive")
            self.need(scheduler.fair_guard.ledger is scheduler.vdq.ledger,"unshared service ledger")
            self.need(not scheduler.vdq.params.tenant_weights,"unexpected tenant weights")
            self.need(scheduler.vdq.params.policy=="lru" and scheduler.vdq.params.decode_width==8,
                 "unexpected resource policy or decode width")
            plan=planner.snapshot()
            self.verify_policy(arm,plan)
            self.need(all(os.environ.get(k)==v for k,v in self.configuration(arm).items()),"launch configuration drift")
            manifest=self.read(HOME/"manifest.json")["files"]
            loaded={}
            for name in ("managers.scheduler","memory.scheduler.service_plan","memory.params",
                         "memory.scheduler.vdq","memory.runtime.worker_sessions","memory.resource.admission"):
                module=sys.modules.get("sglang.srt."+name)
                if module is None:
                    from importlib import import_module
                    module=import_module("sglang.srt."+name)
                path=Path(module.__file__)
                rel="python/sglang/srt/"+name.replace(".","/")+".py"
                self.need(self.sha(path)==manifest[rel],"loaded module drift: "+name)
                loaded[name]=manifest[rel]
            if spec["capture"]:
                self.install_capture(scheduler,root)
            self.write(root/"loaded.json",dict(arm=arm,worker=os.getpid(),loaded=loaded,policy=plan,
                  capture=spec["capture"],port=spec["port"],device=spec["device"]))

        def client_args(self, arm,port,out):
            return [str(LAB/"pipeline.py"),"run","--url",f"http://127.0.0.1:{port}",
                "--trace",str(TRACE),"--plan",str(PLAN),"--out",str(out),
                "--label","abc-"+arm,"--require-joint-planner","--baseline-arm",arm,
                "--slo-profile",self.target_for(arm)[0]]

        def io_fingerprint(self, events):
            from report import TailEvaluation
            event_digest = TailEvaluation.event_digest
            return event_digest(PLAN,events)

        def paired_queries(self, left,right):
            from report import TailEvaluation
            compare_turns = TailEvaluation.paired_queries
            return compare_turns(left,right)

        def summarize(self, out):
            from report import Report
            latency_distribution = Report.latency_distribution
            from report import PlannerGate
            participation = PlannerGate.participation
            run=self.read(out/"run.json")
            self.need(run["complete"] and not run["failures"] and self.sha(out/"plan.jsonl")==PIN
                 and self.sha(out/"plan.json")==META,"incomplete run or changed plan")
            arm=run["parameters"]["baseline_arm"]
            ledger=participation(self.read(out/"before.json"),self.read(out/"after.json"),run["slo_contract"],baseline_arm=arm)
            self.verify_counts(ledger)
            self.need(ledger==run["planner_evidence"],"planner report drift")
            with (out/"events.jsonl").open() as fp:
                events=[json.loads(line) for line in fp if line.strip()]
            stats=latency_distribution(events,run["seconds"],planned=163)
            self.need(stats["valid_queries"]==stats["observed_queries"]==163 and stats["committed"]==64
                 and len(events)==227 and not stats["failures"],"incomplete observation")
            groups={}
            for item in events:
                groups.setdefault(item["tenant"],[]).append(item)
            tenants={k:latency_distribution(v,run["seconds"],planned=sum(r["op"]=="query" for r in v))
                     for k,v in groups.items()}
            return dict(arm=arm,io_digest=self.io_fingerprint(events),ledger=ledger,distribution=stats,tenants=tenants,
                worst_tenant_ttft_p99_ms=max(x["ttft_p99_ms"] for x in tenants.values() if x["valid_queries"]))

        def cpu_scheduler(self):
            """Use the native VDQ and guard factories with only the worker capabilities stubbed."""
            from types import SimpleNamespace as NS
            from sglang.srt.memory.system import build_system, build_fair_guard
            scheduler=NS(ps=NS(attn_tp_size=1),enable_overlap=False,enable_lora=False,
                         memory=NS(retain_kv=True),enable_hicache_storage=False,
                         tree_cache=NS(peek_query_prefix_len=lambda req: None),
                         server_args=NS(chunked_prefill_size=-1))
            scheduler.vdq=build_system(scheduler)
            scheduler.terminal_delivery=scheduler.vdq.planner.bind_runtime(scheduler)
            scheduler.fair_guard=build_fair_guard(scheduler)
            scheduler.vdq.attach(scheduler.fair_guard)
            self.need(scheduler.fair_guard.ledger is scheduler.vdq.ledger,"unshared service ledger")
            return scheduler

        def check_arm(self, arm):
            from types import SimpleNamespace as NS
            from sglang.srt.memory.control import _run_audit
            from workload import Objective
            resolve_contract = Objective.resolve_contract
            from report import PlannerGate
            identity = PlannerGate.identity
            scheduler=self.cpu_scheduler()
            snapshot={"/memt/vdq":_run_audit(scheduler,{"action":"vdq"})}
            plan=snapshot["/memt/vdq"]["service_plan"]
            contract=resolve_contract(NS(slo_profile=self.target_for(arm)[0]),snapshot)
            identity(snapshot,contract,baseline_arm=arm)
            print(json.dumps(dict(objective=plan["objective"],profile=plan["slo_profile"],
                  runtime=plan["runtime_policy"],contract=contract,shared_ledger=True)))

        def check_replay(self):
            """Read back known positive and negative controls. Never create a new trial."""
            from workload import Workload
            load_plan = Workload.load_plan
            is_timeline = Workload.is_timeline
            from report import PlannerGate
            participation = PlannerGate.participation
            from report import Report
            latency_distribution = Report.latency_distribution
            meta,_=load_plan(PLAN,Versions.load_trace(TRACE,"corpus.jsonl"))
            self.need(is_timeline(meta) and meta["plan_sha256"]==PIN,"different timeline")
            for arm in "ABC":
                saved=sys.argv
                try:
                    sys.argv=self.client_args(arm,31800,self.RUNS/"check-only")
                    args=Pipeline().arguments()
                finally:
                    sys.argv=saved
                self.need(args.baseline_arm==arm and args.require_joint_planner and args.slo_profile==self.target_for(arm)[0]
                     and args.max_lanes==0 and not args.arrived_plans and args.plan==PLAN and args.trace==TRACE,
                     "client configuration drift")
            logs=[]
            for i in range(1,5):
                root=SOURCE/f"guard{i}_target"
                run=self.read(root/"run.json")
                self.need(run["complete"] and not run["failures"],"invalid historical run")
                with (root/"events.jsonl").open() as fp:
                    events=[json.loads(line) for line in fp if line.strip()]
                metrics=latency_distribution(events,run["seconds"],planned=163)
                self.need(metrics["valid_queries"]==163 and metrics["committed"]==64,"incomplete archive")
                before,after=(self.read(root/p) for p in ("before.json","after.json"))
                try:
                    receipt=participation(before,after,run["slo_contract"],baseline_arm="C")
                except ValueError as exc:
                    if str(exc)!="second receive must stay off":
                        raise
                    receipt=None
                self.need((receipt is not None)==(i in (1,4)),"historical controls unexpectedly changed")
                if receipt:
                    self.verify_counts(receipt)
                logs.append(dict(archive=root.name,io=self.io_fingerprint(events),matches_C_switches=bool(receipt),
                    ttft_p99_ms=metrics["ttft_p99_ms"],maxgap_p99_ms=metrics["maxgap_p99_ms"],
                    completion_p99_ms=metrics["completion_p99_ms"],ledger=receipt))
            self.need(len({r["io"] for r in logs})==1,"different archived I/O")
            return logs

        def verify_counts(self, ledger):
            counts=ledger["observed_delta"]
            self.need((counts["admitted"],counts["started"],counts["prefill"],counts["commit"])==(227,227,163,64),
                 "unaccounted work or cross-traffic")

        def check_inputs(self, tree):
            common=self.inputs(tree)
            receipt={}
            for arm in "ABC":
                env=self.environment(arm,tree,"",31800)
                env["SGLANG_BIN"]="/usr/bin/echo"
                # Run the same launch shim and overlay check, with the executable
                # replaced by echo. Never load a model or touch a service in this path.
                a=subprocess.run(["bash",str(LAB/"bench/scripts/start_nano.sh"),str(MODEL)],
                                 env=env,capture_output=True,text=True,check=True)
                arguments=a.stdout.splitlines()[-1]
                self.need(arguments.startswith("serve ") and "--disable-overlap-schedule" in arguments,"launch check failed")
                if receipt:
                    self.need(sha_args==arguments,"different physical arguments")
                sha_args=arguments
                env["PYTHONPATH"]=str(tree/"python")+os.pathsep+env["PYTHONPATH"]
                a=subprocess.run([sys.executable,str(Path(__file__)),"--check-arm",arm],
                                 env=env,text=True,capture_output=True)
                self.need(a.returncode==0,a.stderr[-600:])
                receipt[arm]=json.loads(a.stdout.splitlines()[-1])
            print(json.dumps(dict(stamp=common,profiles=receipt,server_args=sha_args,
                  archives=self.check_replay(),historical_guard4_minus_guard1=self.paired_queries(
                      PLAN,SOURCE/"guard4_target"),status="cpu_config_only"),indent=2))

        def run_path(self, name):
            self.need(name and name.isascii() and name.replace("-","").isalnum() and len(name)<=64,"invalid run name")
            p=self.RUNS/name
            self.need(p.resolve()==p,"unexpected run path")
            return p

        def run_client(self, root,tree):
            spec=self.read(root/"design.json")
            ready=self.read(root/"loaded.json")
            arm=spec["arm"]
            self.need(ready["arm"]==arm and spec["stamp"]==self.inputs(tree) and
                 ready["capture"]==spec["capture"] and ready["device"]==spec["device"]
                 and ready["port"]==spec["port"],"run drift")
            self.verify_policy(arm,ready["policy"])
            pid=ready["worker"]
            self.need(type(pid) is int and pid>0 and (Path("/proc")/str(pid)).is_dir(),"worker not active")
            self.need(("MEMT_ABC_RUN="+str(root)).encode() in (Path("/proc")/str(pid)/"environ").read_bytes().split(b"\0"),
                 "worker ownership mismatch")
            out=root/"run"
            self.need(not out.exists() and not (root/"seal").exists(),"run already used")
            env=self.environment(arm,tree,"",spec["port"])
            (root/"measuring").touch(exist_ok=False)
            try:
                if spec["capture"]:
                    (root/"start-capture").touch(exist_ok=False)
                    ack=self.wait_record(root/"capture-ready.json")
                    self.need(ack==dict(worker=pid,run=root.name),"capture worker mismatch")
                subprocess.run([sys.executable,*self.client_args(arm,spec["port"],out)],env=env,
                               cwd=HOME,timeout=420,check=True)
            finally:
                if spec["capture"]:
                    (root/"seal").touch(exist_ok=False)
            result=self.summarize(out)
            if spec["capture"]:
                from tail import PhaseAudit
                self.wait_record(root/"receipts.json")
                evidence=PhaseAudit().inspect_batch(root/"receipts.json")
                self.write(root/"audit.json",evidence)
                d=evidence["decisions"]
                self.need(d["decisions"]>0 and d["accepted"]>0 and not d["unlinked"] and not d["errors"]
                     and not d["missing_pre_match"] and evidence["lifecycle"]["status"]=="matched",
                     "incomplete diagnostic trial")
                if arm in ("B","C"):
                    window=d["window"]
                    self.need(window["quoted_scans"]==d["decisions"] and not window["mismatches"]
                         and window["admission_to_dispatch_checked"]==d["linked"]
                         and not window["admission_to_dispatch_drift"] and (arm!="C" or window["comparable"]>0),
                         "missing tail proposals or incorrect first-span estimates")
                    assessment=self.read(out/"evaluation.json")
                    assessment["model"]["execution"]["first_span_accuracy"]=window
                    life=assessment["model"]["lifecycle"]
                    life["worker_receipts"]=evidence["lifecycle"]
                    life["publish_confirmation"]=evidence["lifecycle"]["status"]
                    life["release"]="verified" if evidence["lifecycle"]["slot_release_verified"] is True else "unknown"
                    assessment["model"]["scheduling"]["worker_receipts"]=d
                    self.write(out/"evaluation.json",assessment)
            result["diagnostic"]=spec["capture"]
            self.write(root/"outcomes.json",result)

        def compare(self, names):
            self.need(len(names)==3,"expected exactly three measurements")
            signatures=[]
            outputs={}
            runs={}
            for name in names:
                root=self.run_path(name)
                d=self.read(root/"design.json")
                output=self.read(root/"outcomes.json")
                self.need(not d["capture"] and not output["diagnostic"],"diagnostic run is not a timing control")
                self.need(output["arm"]==d["arm"] and output==dict(self.summarize(root/"run"),diagnostic=False),
                     "run changed after measurement")
                self.need(d["stamp"]["plan"]==PIN,"wrong plan")
                signatures.append((d["stamp"],d["device"],output["io_digest"]))
                outputs[d["arm"]]=output
                runs[d["arm"]]=root/"run"
            self.need(set(outputs)==set("ABC") and signatures[0]==signatures[1]==signatures[2],"unpaired arms")
            keys=("ttft_p99_ms","arrival_ttft_p99_ms","maxgap_p99_ms","completion_p99_ms",
                  "commit_p99_ms","valid_queries_per_s")
            def delta(left,right):
                a,b=outputs[left],outputs[right]
                self.need(set(a["tenants"])==set(b["tenants"]),"tenant mismatch")
                diff={k:b["distribution"][k]-a["distribution"][k] for k in keys}
                diff["worst_tenant_p99_ms"]=b["worst_tenant_ttft_p99_ms"]-a["worst_tenant_ttft_p99_ms"]
                diff["tenants_slower_ttft_p99"]=sum(b["tenants"][k]["ttft_p99_ms"]>v["ttft_p99_ms"]
                     for k,v in a["tenants"].items() if v["valid_queries"])
                diff["paired_queries"]=self.paired_queries(runs[left],runs[right])
                return diff
            return dict(objective_B_minus_A=delta("A","B"),execution_bundle_C_minus_B=delta("B","C"),
                        paired_repeats_required=True)

        def main(self):
            sys.path[:0]=[str(LAB/"bench/python"),str(TEST)]
            ap=argparse.ArgumentParser(description=__doc__)
            mode=ap.add_mutually_exclusive_group()
            mode.add_argument("--check",action="store_true",help="CPU preflight only (default)")
            mode.add_argument("--check-arm",choices=list("ABC"),help=argparse.SUPPRESS)
            mode.add_argument("--serve",choices=list("ABC"),help="start one explicit foreground model process")
            mode.add_argument("--measure",metavar="RUN",help="replay the sealed slice once on the matching service")
            mode.add_argument("--compare",nargs=3,metavar="RUN")
            ap.add_argument("--tree",type=Path,default=DEFAULT_TREE)
            ap.add_argument("--run")
            ap.add_argument("--device",type=int)
            ap.add_argument("--port",type=int)
            ap.add_argument("--capture",action="store_true",help="diagnostics only; excluded from timing comparisons")
            args=ap.parse_args()
            if not args.serve and (args.capture or args.run or args.device is not None or args.port is not None):
                ap.error("server options require --serve")
            tree=args.tree.resolve()
            if args.check_arm:
                self.check_arm(args.check_arm)
            elif args.serve:
                if not args.run or args.device is None or args.device<0 or not args.port or not 1024<=args.port<=65535:
                    ap.error("explicit --run, --device and --port required")
                root=self.run_path(args.run)
                spec=dict(arm=args.serve,stamp=self.inputs(tree),device=args.device,port=args.port,capture=args.capture)
                root.mkdir(mode=0o700,parents=True,exist_ok=False)
                self.write(root/"design.json",spec)
                env=self.environment(args.serve,tree,str(args.device),args.port,root)
                os.execve("/bin/bash",["bash",str(LAB/"bench/scripts/start_nano.sh"),str(MODEL)],env)
            elif args.measure:
                self.run_client(self.run_path(args.measure),tree)
            elif args.compare:
                print(json.dumps(self.compare(args.compare),indent=2))
            else:
                self.check_inputs(tree)

    class Params:
        CONFIG = CONFIG
        SCHEMA = SCHEMA
        GROUPS = GROUPS

        # Preserve the previous nested dataclass names under Params.

        @dataclass(frozen=True)
        class Group:
            """Traffic class of a tenant, independent of which profile it appears in."""

            name: str
            weight: float
            sessions: int
            sessions_per_day: int
            interval_ms: int

        @dataclass(frozen=True)
        class Profile:
            """One experiment layout: how many tenants per group and how many waves."""

            name: str
            lanes: dict[str, int]
            sessions: dict[str, int]
            samples_per_wave: int

            def sessions_for(self, group: str) -> int:
                """Sessions one tenant of ``group`` runs in this profile."""
                return self.sessions[group]

        @dataclass(frozen=True)
        class Table:
            version: int
            groups: dict[str, Group]
            profiles: dict[str, Profile]
            slo: dict
            interference: dict[str, str]

        @staticmethod
        def _require(mapping, key, where):
            if key not in mapping:
                raise ValueError(f"{CONFIG}: {where} is missing {key!r}")
            return mapping[key]

        @staticmethod
        def _positive(value, where):
            if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{CONFIG}: {where} must be a positive number, got {value!r}")
            return value

        @staticmethod
        def _count(value, where):
            if type(value) is not int or value < 0:
                raise ValueError(f"{CONFIG}: {where} must be a non-negative integer, got {value!r}")
            return value

        @staticmethod
        def parse(document, path=None) -> Table:
            """Validate a decoded ``tenants.yaml`` document."""
            where = str(path or CONFIG)
            version = Params._require(document, "version", "document")
            if version != SCHEMA:
                raise ValueError(f"{where}: unsupported version {version!r}, expected {SCHEMA}")
            raw_groups = Params._require(document, "groups", "document")
            missing = [name for name in GROUPS if name not in raw_groups]
            extra = [name for name in raw_groups if name not in GROUPS]
            if missing or extra:
                raise ValueError(f"{where}: groups must be exactly {GROUPS}, missing={missing} extra={extra}")
            groups = {}
            for name in GROUPS:
                entry = raw_groups[name]
                groups[name] = Params.Group(
                    name=name,
                    weight=float(Params._positive(Params._require(entry, "weight", f"groups.{name}"), f"groups.{name}.weight")),
                    sessions=Params._count(Params._require(entry, "sessions", f"groups.{name}"), f"groups.{name}.sessions"),
                    sessions_per_day=Params._count(
                        Params._require(entry, "sessions_per_day", f"groups.{name}"),
                        f"groups.{name}.sessions_per_day",
                    ),
                    interval_ms=Params._count(Params._require(entry, "interval_ms", f"groups.{name}"), f"groups.{name}.interval_ms"),
                )
                if groups[name].sessions < 1:
                    raise ValueError(f"{where}: groups.{name}.sessions must be at least 1")
                if groups[name].sessions_per_day < 1:
                    raise ValueError(f"{where}: groups.{name}.sessions_per_day must be at least 1")
                if groups[name].interval_ms < 1:
                    raise ValueError(f"{where}: groups.{name}.interval_ms must be at least 1")
            raw_profiles = Params._require(document, "profiles", "document")
            if not raw_profiles:
                raise ValueError(f"{where}: profiles must not be empty")
            profiles = {}
            for name, entry in raw_profiles.items():
                lanes = Params._require(entry, "lanes", f"profiles.{name}")
                unknown = [lane for lane in lanes if lane not in GROUPS]
                if unknown:
                    raise ValueError(f"{where}: profiles.{name}.lanes has unknown groups {unknown}")
                lanes = {
                    group: Params._count(lanes.get(group, 0), f"profiles.{name}.lanes.{group}")
                    for group in GROUPS
                }
                overrides = entry.get("sessions") or {}
                unknown = [group for group in overrides if group not in GROUPS]
                if unknown:
                    raise ValueError(f"{where}: profiles.{name}.sessions has unknown groups {unknown}")
                profiles[name] = Params.Profile(
                    name=name,
                    lanes=lanes,
                    # Resolve group defaults here so a profile answers every group, and
                    # a caller never has to know which keys the config overrode.
                    sessions={
                        group: Params._count(
                            overrides.get(group, groups[group].sessions),
                            f"profiles.{name}.sessions.{group}",
                        )
                        for group in GROUPS
                    },
                    samples_per_wave=Params._count(
                        Params._require(entry, "samples_per_wave", f"profiles.{name}"),
                        f"profiles.{name}.samples_per_wave",
                    ),
                )
                if sum(lanes.values()) < 1:
                    raise ValueError(f"{where}: profiles.{name} has no tenants")
            return Params.Table(
                version=version,
                groups=groups,
                profiles=profiles,
                slo=document.get("slo") or {},
                interference=Params._interference(document.get("interference") or {}, groups, where),
            )

        @staticmethod
        def _interference(section, groups, where):
            """Low/high frequency groups for the report's interference metrics.

            Config wins; without it the least and most frequent group is used, ties
            broken by lane order, so a new profile cannot silently compare a group
            against itself.
            """
            if section:
                unknown = [key for key in section if key not in ("low", "high")]
                if unknown:
                    raise ValueError(f"{where}: interference has unknown keys {unknown}")
                low = Params._require(section, "low", "interference")
                high = Params._require(section, "high", "interference")
                for name in (low, high):
                    if name not in GROUPS:
                        raise ValueError(f"{where}: interference names unknown group {name!r}")
                if low == high:
                    raise ValueError(f"{where}: interference low and high must differ, both {low!r}")
                return {"low": low, "high": high}
            ordered = sorted(GROUPS, key=lambda name: (groups[name].sessions_per_day, GROUPS.index(name)))
            return {"low": ordered[0], "high": ordered[-1]}

        @staticmethod
        @lru_cache(maxsize=4)
        def table(path=None) -> Table:
            """Decode and validate the tenant table once per path."""
            import yaml

            target = Path(path) if path else CONFIG
            with target.open(encoding="utf8") as config:
                return Params.parse(yaml.safe_load(config), target)

        @staticmethod
        def groups() -> dict[str, Group]:
            return Params.table().groups

        @staticmethod
        def profiles() -> tuple[str, ...]:
            return tuple(Params.table().profiles)

        @staticmethod
        def profile(name: str) -> Profile:
            known = Params.table().profiles
            if name not in known:
                raise ValueError(f"unknown profile {name!r}, expected one of {tuple(known)}")
            return known[name]

        @staticmethod
        def lanes(name: str) -> list[dict]:
            """Tenant lanes in plan order: quiet, medium, heavy, deferred."""
            layout = Params.profile(name)
            return [
                {
                    "group": group,
                    "tenant": f"{group}-{tenant:02}",
                    "slot": slot,
                    "weight": Params.groups()[group].weight,
                }
                for group in GROUPS
                for tenant in range(layout.lanes[group])
                for slot in range(layout.sessions_for(group))
            ]

        @staticmethod
        def sessions_for(name: str, group: str) -> int:
            return Params.profile(name).sessions_for(group)

        @staticmethod
        def samples_per_wave(name: str) -> int:
            return Params.profile(name).samples_per_wave

        @staticmethod
        def slo() -> dict:
            return Params.table().slo

        @staticmethod
        def interference() -> dict[str, str]:
            """Groups the report compares: ``{"low": ..., "high": ...}``."""
            return Params.table().interference

        @staticmethod
        def check_consistency() -> list[str]:
            """Differences between the config table and the module constants below."""
            found = []
            layout_groups = Params.groups()
            for name, counts in LANES.items():
                if name not in Params.table().profiles:
                    found.append(f"profile {name} missing from {CONFIG.name}")
                    continue
                lanes_named = Params.profile(name).lanes
                for group, count in zip(GROUPS, counts):
                    if lanes_named[group] != count:
                        found.append(f"{name}.{group}: yaml={lanes_named[group]} params={count}")
                if Params.samples_per_wave(name) != SAMPLES_PER_WAVE[name]:
                    found.append(f"{name}.samples_per_wave differs")
                overrides = PROFILE_SESSIONS.get(name, {})
                for group in GROUPS:
                    expected = overrides.get(group, SESSIONS[group])
                    if Params.sessions_for(name, group) != expected:
                        found.append(f"{name}.{group}.sessions: yaml={Params.sessions_for(name, group)} params={expected}")
            for name in Params.table().profiles:
                if name not in LANES:
                    found.append(f"profile {name} missing from LANES")
            for group, model in layout_groups.items():
                if model.sessions != SESSIONS[group]:
                    found.append(f"groups.{group}.sessions differs")
                if model.sessions_per_day != GROUP_SESSIONS_PER_DAY[group]:
                    found.append(f"groups.{group}.sessions_per_day differs")
                if model.weight != WEIGHTS.get(group, 1.0):
                    found.append(f"groups.{group}.weight differs")
            return found

        class Versions:
            """Reproducible version record plus the content hashes it depends on."""

            def __init__(
                self,
                path,
                parameters,
                manifest,
                *,
                trace_root=None,
                plan_root=None,
                overlay_manifest=None,
            ):
                self.path = Path(path)
                self.data = {
                    "parameters": parameters,
                    "hashes": manifest["hashes"],
                    "tokenizer": manifest["tokenizer"],
                    "dataset_revision": manifest["revision"],
                    "configuration": Versions.configuration_snapshot(
                        trace_root=trace_root,
                        plan_root=plan_root,
                        overlay_manifest=overlay_manifest,
                    ),
                    "complete": False,
                }

            def update(self, **fields):
                self.data.update(fields)

            def update_configuration(
                self, *, trace_root=None, plan_root=None, overlay_manifest=None
            ):
                self.data["configuration"] = Versions.configuration_snapshot(
                    trace_root=trace_root,
                    plan_root=plan_root,
                    overlay_manifest=overlay_manifest,
                )

            def save(self):
                self.path.write_text(
                    json.dumps(self.data, indent=2, default=str), encoding="utf8"
                )

            def close(self):
                self.data["complete"] = True
                self.save()

            @staticmethod
            def sha256_file(path) -> str:
                with Path(path).open("rb") as stream:
                    return hashlib.file_digest(stream, "sha256").hexdigest()

            @staticmethod
            def environment_snapshot(environ=None) -> dict:
                """Selected non-secret runtime environment for reproducible experiments."""
                source = os.environ if environ is None else environ
                values = {}
                for name in sorted(source):
                    if not (name.startswith(CONFIG_ENV_PREFIXES) or name in CONFIG_ENV_NAMES):
                        continue
                    value = source[name]
                    if any(marker in name.upper() for marker in _SECRET_MARKERS):
                        value = "<redacted>"
                    values[name] = value
                return values

            @staticmethod
            def configuration_digest(snapshot: dict) -> str:
                """Canonical SHA-256 of a configuration snapshot without its own digest."""
                payload = {key: value for key, value in snapshot.items() if key != "sha256"}
                return hashlib.sha256(
                    json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf8")
                ).hexdigest()

            @staticmethod
            def configuration_snapshot(
                *,
                trace_root=None,
                plan_root=None,
                overlay_manifest=None,
                environ=None,
            ) -> dict:
                """Configuration plus content hashes that identify one experimental setup."""
                hashes = {}
                if trace_root is not None:
                    trace_manifest = Path(trace_root) / "manifest.json"
                    if trace_manifest.is_file():
                        hashes["trace_manifest_sha256"] = Versions.sha256_file(trace_manifest)
                if plan_root is not None:
                    plan_root = Path(plan_root)
                    for filename, key in (
                        ("plan.json", "plan_manifest_sha256"),
                        ("plan.jsonl", "plan_jsonl_sha256"),
                    ):
                        path = plan_root / filename
                        if path.is_file():
                            hashes[key] = Versions.sha256_file(path)
                overlay = (
                    Path(overlay_manifest)
                    if overlay_manifest is not None
                    else DEFAULT_OVERLAY_MANIFEST
                )
                if overlay.is_file():
                    hashes["overlay_manifest_sha256"] = Versions.sha256_file(overlay)
                snapshot = {"environment": Versions.environment_snapshot(environ), "hashes": hashes}
                snapshot["sha256"] = Versions.configuration_digest(snapshot)
                return snapshot

            @staticmethod
            def load_trace(root, name):
                """Read a trace manifest and verify the file it describes."""
                root = Path(root)
                manifest = json.loads((root / "manifest.json").read_text(encoding="utf8"))
                path = root / name
                if Versions.sha256_file(path) != manifest["hashes"][name]:
                    raise ValueError(f"Trace checksum mismatch: {path}")
                return manifest


Params = Pipeline.Params
Versions = Pipeline.Params.Versions
# Profile layouts, in config order.
PROFILES = Params.profiles()

LANES = {
    name: tuple(layout.lanes[group] for group in Params.GROUPS)
    for name, layout in Params.table().profiles.items()
}

SESSIONS = {name: group.sessions for name, group in Params.groups().items()}

PROFILE_SESSIONS = {
    name: {
        group: count
        for group, count in layout.sessions.items()
        if count != SESSIONS[group]
    }
    for name, layout in Params.table().profiles.items()
}
PROFILE_SESSIONS = {name: overrides for name, overrides in PROFILE_SESSIONS.items() if overrides}


# The weight a heavy lane carries inside a wave; default groups carry 1.0.
WEIGHTS = {name: group.weight for name, group in Params.groups().items() if group.weight != 1.0}

# One wave reads at most this many corpus rows in a profile.
SAMPLES_PER_WAVE = {
    name: layout.samples_per_wave for name, layout in Params.table().profiles.items()
}

GROUP_SESSIONS_PER_DAY = {
    name: group.sessions_per_day for name, group in Params.groups().items()
}

_GROUP_INTERVALS = tuple(
    (f"{name}_ms", Params.groups()[name].interval_ms) for name in Params.GROUPS
)

REPLAY_DEFAULTS = (
    ("waves", 1),
    ("output_tokens", 64),
    *_GROUP_INTERVALS,
    ("delay_ms", 3000),
    ("commit_every", 3),
    ("tail_tokens", 0),
    ("bursts", 0),
    ("burst_tokens", 8192),
    ("turn_interval_ms", 3000),
    ("window_hours", 24),
    ("speedup", 50),
    ("arrival_seed", 1211),
    ("max_lanes", 0),
)

MUST_BE_POSITIVE = frozenset(
    {
        "waves",
        "timeout",
        "output_tokens",
        "commit_every",
        "burst_tokens",
        "turn_interval_ms",
        "window_hours",
        "speedup",
    }
)

# Backwards-compatible name for the old separate tenant-layer module.
Tenants = Params
Versions = Params.Versions

if __name__ == "__main__":
    raise SystemExit(Pipeline().main())
