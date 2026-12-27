"""The lab's whole flow in one file: plan -> replay -> probe/quality -> report.

The implementation is layered beside this file, and each layer only reads the
ones above it in this list:

* ``dataset/``      -- corpora registry, downloader and trace builders;
* ``params.py``     -- unified hyperparameters: profiles, capacities, defaults;
* ``versions.py``   -- trace/plan/run hashes, the ``run.json`` record;
* ``bench/python/`` -- the replay engine (client, workload math, probes,
  reports) and the shadow/audit experiments built on top of it.

This file is the only CLI: it parses the knobs, then hands the whole flow to
the engine.  Run it from anywhere; the paths below are absolute.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

LAB_ROOT = Path(__file__).resolve().parent
BENCH = LAB_ROOT / "bench" / "python"
for _path in (LAB_ROOT, BENCH):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import runner  # noqa: E402 - the path above must be installed first
from params import (  # noqa: E402
    GROUP_SESSIONS_PER_DAY,
    MUST_BE_POSITIVE,
    PROFILES,
    REPLAY_DEFAULTS,
)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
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
            cmd.add_argument("--slo-profile", choices=["fixed","length"], help="Default: read server contract, legacy fixed if missing")
            cmd.add_argument("--slo-ttft-ms", type=float, help="Base budget, before length multiplier")
            cmd.add_argument("--slo-gap-ms", type=float)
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
            cmd.add_argument("--skew80", action="store_true", help="Top fifth supplies 80 percent of sessions")
            cmd.add_argument("--revisit-ms", type=int, default=0, help="Minimum wall-clock idle time after first nonfinal publish")
            for flag, default in REPLAY_DEFAULTS:
                cmd.add_argument("--" + flag.replace("_", "-"), type=int, default=default)
    args = parser.parse_args()
    for key, value in vars(args).items():
        if type(value) is int and (
            value < 0 or (value == 0 and key in MUST_BE_POSITIVE)
        ):
            parser.error(f"Invalid value for {key}")
    args.tenant_intervals = parse_intervals(getattr(args, "tenant_intervals", ""))
    args.sessions_per_day = parse_counts(
        getattr(args, "sessions_per_day", ""), GROUP_SESSIONS_PER_DAY
    )
    return args


def parse_counts(text, known):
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


def parse_intervals(text):
    """``tenant=ms`` pairs into an interval map; empty text means no override."""
    intervals = {}
    for item in text.split(",") if text else ():
        tenant, separator, value = item.partition("=")
        if not separator or not tenant or not value.isdigit() or int(value) <= 0:
            raise ValueError(f"Invalid --tenant-intervals entry: {item!r}")
        intervals[tenant] = int(value)
    return intervals


def main():
    return asyncio.run(runner.run(arguments()))


if __name__ == "__main__":
    raise SystemExit(main())
