"""WildChat workload planner, MemT replay driver and quality checks (Python 3.11+)."""

import argparse
import asyncio
import json
import re
from collections import Counter
from pathlib import Path

import aiohttp
from client import Engine, Session, ms, open_sessions
from report import summary
from workload import (
    commit_inputs,
    load_plan,
    load_trace,
    planned_waves,
    read_rows,
    write_plan,
)


def save(path, data):
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf8")


def log(file, row):
    file.write(json.dumps(row, separators=(",", ":")) + "\n")
    file.flush()


def continuation(prompt, output, end):
    # The native streaming session owns exactly prompt+output, even when the cap cut a turn short.
    suffix = end[1:] if output[-1] == end[0] else end
    return prompt + output + suffix


async def replay_lane(session, plan, row, args, start, end, file):
    prefix = []
    # Whether the session's KV was resident when the previous event ended. A
    # query that starts from a non-resident session pays a restore before its
    # first token, which is the recovery cost this run reports.
    resident = None
    for index, event in enumerate(plan["events"]):
        due = start + event["at_ms"]
        await asyncio.sleep(max(0, (due - ms()) / 1000))
        record = {k: v for k, v in plan.items() if k != "events"}
        record.update(event, session=session.id)
        launched = ms()
        record.update(lag_ms=launched - due, start_ms=launched - start)
        try:
            async with session.lease():
                if event["op"] == "query":
                    prompt = prefix + row["turns"][event["turn"]]["prompt"]
                    record.update(input_tokens=len(prompt))
                    if args.measure_recovery:
                        # Read residency before the request: that is the state the
                        # query has to pay to restore. The terminal frame does not
                        # always carry it, so ask the session directly.
                        status = await session.control("status")
                        resident = bool((status.get("kv") or {}).get("resident"))
                    record["resident_before"] = resident
                    record["recovered"] = resident is False
                    result, metrics = await session.query(prompt, args.output_tokens)
                    record.update(metrics)
                    record["resident_after"] = result.get("memt_kv", {}).get("resident")
                    if not args.measure_recovery:
                        resident = record["resident_after"]
                    prefix = continuation(prompt, result["output_ids"], end)
                else:
                    segments = commit_inputs(row, event)
                    record.update(
                        input_tokens=sum(map(len, segments)), prefills=len(segments)
                    )
                    await session.commit(segments)
                    prefix = []
                    # A commit installs a new version; residency afterwards is
                    # only known once the next query observes it.
                    resident = None
            record["ok"] = True
        except (
            aiohttp.ClientError,
            RuntimeError,
            OSError,
            ValueError,
            KeyError,
        ) as error:
            # The rest of this lane depends on the failed operation. Other sessions can proceed.
            record.update(
                ok=False,
                error_type=type(error).__name__,
                error=str(error)[:400],
                skipped=len(plan["events"]) - index - 1,
            )
        record["duration_ms"] = ms() - launched
        log(file, record)
        if not record["ok"]:
            return 1
    return 0


def plan_workload(args, manifest):
    result = write_plan(args.out, args, manifest)
    print(json.dumps(result))
    return result


async def replay(engine, args, manifest):
    seconds = 0
    failures = 0
    batches = list(planned_waves(args, manifest))
    with (args.out / "events.jsonl").open("w", encoding="utf8") as f:
        for index, batch in enumerate(batches):
            sessions = [Session(engine, p["tenant"], args.retain) for p, _ in batch]
            async with open_sessions(sessions):
                start = ms()
                async with asyncio.TaskGroup() as tasks:
                    jobs = [
                        tasks.create_task(
                            replay_lane(s, p, row, args, start, manifest["turn_end"], f)
                        )
                        for s, (p, row) in zip(sessions, batch)
                    ]
                seconds += (ms() - start) / 1000
                failures += sum(job.result() for job in jobs)
                if index in (0, len(batches) - 1):
                    save(args.out / f"active-{index}.json", await engine.snapshot())
            print(
                f"Wave {index + 1}/{args.waves}, errors so far: {failures}", flush=True
            )
    return {"seconds": seconds, "failures": failures}


def codes(text):
    return re.findall(r"(?<!\d)\d{6}(?!\d)", text)


async def ask(session, prompt):
    result, _ = await session.query(prompt, 64)
    return codes(result["text"])


async def probe(engine, args):
    data = json.loads((args.trace / "probe.json").read_text(encoding="utf8"))
    a, b, discarded = data["facts"]
    sessions = [Session(engine, f"probe-{i}", True) for i in range(3)]
    checks = {}
    async with open_sessions(sessions):
        for session, key in zip(sessions, (a, b)):
            async with session.lease():
                await session.commit([data["facts"][key]])
                before = await session.control("status")
                checks[f"{session.tenant}_published"] = before.get("has_memory") is True
                await session.commit([data["facts"][discarded]], abort=True)
                after = await session.control("status")
                checks[f"{session.tenant}_abort"] = (
                    after.get("has_memory") is True
                    and after.get("status") == "aborted"
                    and "published_version" in after
                    and after["published_version"] == before.get("published_version")
                )
        for session, expected in zip(sessions, ([a], [b], [])):
            async with session.lease():
                answer = await ask(session, data["query"])
                if expected:
                    checks[session.tenant + "_recall"] = answer == expected
                else:
                    checks["empty_no_leak"] = not set(answer).intersection(
                        data["facts"]
                    )
        async with sessions[0].lease():
            before = await sessions[0].control("status")
            checks["kv_warm"] = bool(before.get("kv", {}).get("resident"))
            await sessions[0].commit([data["facts"][discarded]])
            after = await sessions[0].control("status")
            kv = after.get("kv", {})
            checks["kv_invalidated"] = (
                kv.get("resident") is False and kv.get("cached_tokens") == 0
            )
            checks["overwrite"] = await ask(sessions[0], data["query"]) == [discarded]
    return {"checks": checks, "failures": sum(not passed for passed in checks.values())}


def verify_reclaim(before, after, info):
    if "/memt/audit" not in before:
        info["reclaim"] = "skipped: MEMT_AUDIT_TOKEN not configured"
        return

    def pool_usage(snapshot):
        values = {}
        for rank in snapshot["/memt/audit"].get("ranks", []):
            for pool, key in (
                ("kv", "in_use"),
                ("mamba", "in_use"),
                ("memt_slots", "gpu_used"),
                ("memt_slots", "host_used"),
            ):
                value = rank.get(pool, {}).get(key)
                if isinstance(value, int):
                    values[f"rank{rank['rank']}_{pool}_{key}"] = value
        return values

    initial, final = pool_usage(before), pool_usage(after)
    passed = bool(initial) and initial == final
    info["checks"]["reclaim"] = passed
    info["reclaim"] = {"before": initial, "after": final}
    info["failures"] += int(not passed)


async def quality(engine, args):
    counts = Counter()
    correct = Counter()
    errors = 0
    with (args.out / "answers.jsonl").open("w", encoding="utf8") as f:
        for case in read_rows(args.trace / "quality.jsonl"):
            if args.limit and sum(counts.values()) >= args.limit:
                break
            group = case["category"]
            counts[group] += 1
            session = Session(engine, "quality", False)
            record = {k: case[k] for k in ("source", "case", "expected", "category")}
            try:
                async with open_sessions([session]), session.lease():
                    if not args.empty:
                        await session.commit(case["segments"])
                    # The query contains no original history or reference answers.
                    answer = await ask(session, case["query"])
                    record.update(prediction=answer, correct=answer == case["expected"])
                correct[group] += record["correct"]
            except (
                aiohttp.ClientError,
                RuntimeError,
                OSError,
                ValueError,
                KeyError,
            ) as error:
                record.update(error=str(error)[:400], correct=False)
                errors += 1
            log(f, record)
    scores = {
        k: {"total": n, "correct": correct[k], "accuracy": correct[k] / n}
        for k, n in counts.items()
    }
    print(json.dumps(scores, indent=2))
    return {"scores": scores, "failures": errors}


async def run(args):
    source = {"quality": "quality.jsonl", "probe": "probe.json"}.get(
        args.command, "corpus.jsonl"
    )
    manifest = load_trace(args.trace, source)
    external_plan = source == "corpus.jsonl" and getattr(args, "plan", None)
    if (
        source == "corpus.jsonl"
        and not external_plan
        and args.waves * (40 if args.profile == "main" else 6)
        > manifest["parameters"]["count"]
    ):
        raise ValueError(
            "Requested waves require more samples than this trace contains"
        )
    args.out.mkdir(parents=True, exist_ok=False)
    info = {
        "parameters": vars(args),
        "hashes": manifest["hashes"],
        "tokenizer": manifest["tokenizer"],
        "dataset_revision": manifest["revision"],
        "complete": False,
    }
    path = args.out / "run.json"
    save(path, info)
    if source == "corpus.jsonl":
        if external_plan:
            planned, _ = load_plan(args.plan, manifest)
            info["plan"] = dict(
                planned["counts"], sha256=planned["plan_sha256"]
            )
        else:
            info["plan"] = plan_workload(args, manifest)
    if args.command != "plan":
        async with Engine.connect(args.url, args.timeout) as engine:
            info["capabilities"] = engine.caps
            save(path, info)
            before = await engine.snapshot()
            save(args.out / "before.json", before)
            try:
                if args.command == "run":
                    info.update(await replay(engine, args, manifest))
                elif args.command == "quality":
                    info.update(await quality(engine, args))
                else:
                    info.update(await probe(engine, args))
            finally:
                after = await engine.snapshot()
                save(args.out / "after.json", after)
            if args.command == "probe":
                verify_reclaim(before, after, info)
                print(
                    json.dumps(
                        {"checks": info["checks"], "reclaim": info["reclaim"]}, indent=2
                    )
                )
    info["complete"] = True
    save(path, info)
    if args.command == "run":
        print(json.dumps(summary(args.out)[0], indent=2))
    return 1 if info.get("failures") else 0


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
        if name in ("plan", "run"):
            cmd.add_argument("--profile", choices=("small", "main"), default="small")
            cmd.add_argument(
                "--retain", action=argparse.BooleanOptionalAction, default=True
            )
            cmd.add_argument(
                "--only", help="Run one tenant from the original assignment"
            )
            for flag, default in (
                ("waves", 1),
                ("output-tokens", 64),
                ("quiet-ms", 3000),
                ("heavy-ms", 350),
                ("deferred-ms", 900),
                ("delay-ms", 3000),
                ("commit-every", 3),
                ("tail-tokens", 0),
                ("bursts", 0),
                ("burst-tokens", 8192),
            ):
                cmd.add_argument("--" + flag, type=int, default=default)
    args = parser.parse_args()
    for key, value in vars(args).items():
        if type(value) is int and (
            value < 0
            or (
                value == 0
                and key
                in {"waves", "timeout", "output_tokens", "commit_every", "burst_tokens"}
            )
        ):
            parser.error(f"Invalid value for {key}")
    return args


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run(arguments())))
