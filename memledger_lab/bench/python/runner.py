"""WildChat workload replay engine: waves, probes and quality checks.

This module is the engine only; the command line lives in ``pipeline.py`` and
the shared knobs in ``pipeline.py``.
"""

import asyncio
import hashlib
import shutil
import json
import re
from collections import Counter, defaultdict

import sys
from pathlib import Path as _LabPath
import aiohttp
_LAB_ROOT = _LabPath(__file__).resolve().parents[2]
if str(_LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(_LAB_ROOT))
from client import Client
Engine = Client.Engine
Session = Client.Session
ms = Client.ms
open_sessions = Client.open_sessions
from pipeline import SAMPLES_PER_WAVE
from report import Report
summary = Report.summary
from workload import Objective
resolve_contract = Objective.resolve_contract
ttft_budget_ms = Objective.ttft_budget_ms
from pipeline import Versions
from workload import Workload
commit_inputs = Workload.commit_inputs
is_timeline = Workload.is_timeline
load_plan = Workload.load_plan
planned_timeline = Workload.planned_timeline
planned_waves = Workload.planned_waves
read_rows = Workload.read_rows
timeline_sessions = Workload.timeline_sessions
write_plan = Workload.write_plan


class Runner:
    Client = Client
    Counter = Counter
    Engine = Engine
    Objective = Objective
    Report = Report
    SAMPLES_PER_WAVE = SAMPLES_PER_WAVE
    Session = Session
    Versions = Versions
    Workload = Workload
    aiohttp = aiohttp
    asyncio = asyncio
    commit_inputs = commit_inputs
    defaultdict = defaultdict
    hashlib = hashlib
    is_timeline = is_timeline
    json = json
    load_plan = load_plan
    ms = ms
    open_sessions = open_sessions
    planned_timeline = planned_timeline
    planned_waves = planned_waves
    re = re
    read_rows = read_rows
    resolve_contract = resolve_contract
    shutil = shutil
    summary = summary
    timeline_sessions = timeline_sessions
    ttft_budget_ms = ttft_budget_ms
    write_plan = write_plan

    @staticmethod
    def save(path, data):
        path.write_text(Runner.json.dumps(data, indent=2, default=str), encoding="utf8")



    @staticmethod
    def digest(ids):
        """Content fingerprint of a token sequence.

        Two runs of one plan draw their dataset rows independently, so an output
        hash alone cannot separate "different prompt" from "different state". Logging
        the consumed tokens as well is what makes an A/B equivalence check possible.
        """
        return Runner.hashlib.sha256(Runner.json.dumps(list(ids)).encode()).hexdigest()



    @staticmethod
    def log(file, row):
        file.write(Runner.json.dumps(row, separators=(",", ":")) + "\n")
        file.flush()



    @staticmethod
    def continuation(prompt, output, end):
        # The native streaming session owns exactly prompt+output, even when the cap cut a turn short.
        suffix = end[1:] if output[-1] == end[0] else end
        return prompt + output + suffix



    @staticmethod
    def arrived_chain(events, index, version, elapsed, limit, target, profile="fixed"):
        # Commit releases the *next* version. No forecast of unarrived user turns.
        if profile == "off":
            return None  # No deadline forecast can be inferred without an SLO.
        event = events[index]
        if event["op"] != "commit" or index+1 >= len(events):
            return None
        nxt = events[index+1]
        if nxt["op"] != "query" or nxt.get("revisit_ms") or nxt["at_ms"] > elapsed:
            return None
        target = Runner.ttft_budget_ms(nxt.get("tokens",nxt["prompt_tokens"]),target,profile)
        budget = max(1, min(600000, int(nxt["at_ms"] + target - elapsed)))
        return [[version, 1, 1, event["tokens"], budget],
                [version+1, nxt["prompt_tokens"], limit, 0, budget]]



    @staticmethod
    async def replay_lane(session, plan, row, args, start, end, file, opened=None):
        prefix = []
        last = len(plan["events"]) - 1
        # Whether the session's KV was resident when the previous event ended. A
        # query that starts from a non-resident session pays a restore before its
        # first token, which is the recovery cost this run reports.
        resident = None
        released_at = published = None
        version = 0
        previous_op = None
        for index, event in enumerate(plan["events"]):
            due = start + event["at_ms"]
            if event.get("revisit_ms"):
                due = max(due, released_at + event["revisit_ms"])
            await Runner.asyncio.sleep(max(0, (due - Runner.ms()) / 1000))
            record = {k: v for k, v in plan.items() if k != "events"}
            record.update(event, session=session.id, eligible_ms=due-start,
                          post_publish=(previous_op == "commit" and event["op"] == "query"))
            launched = Runner.ms()
            record.update(lag_ms=launched - due, start_ms=launched - start)
            try:
                lease_started = Runner.ms()
                async with session.lease():
                    record["lease_ms"] = Runner.ms() - lease_started
                    if event["op"] == "query":
                        status_ms = None
                        if event.get("revisit_ms"):
                            status_started = Runner.ms()
                            status = await session.control("status")
                            status_ms = Runner.ms() - status_started
                            record.update(resume_version=status["published_version"], idle_ms=launched-released_at)
                            if published is None or record["resume_version"] != published:
                                raise RuntimeError("Revisit version mismatch")
                        prompt = prefix + row["turns"][event["turn"]]["prompt"]
                        record.update(input_tokens=len(prompt),ttft_budget_ms=None if args.slo_profile == "off" else Runner.ttft_budget_ms(
                            len(prompt), getattr(args,"slo_ttft_ms",120.), getattr(args,"slo_profile","fixed")))
                        if args.measure_recovery:
                            # Read residency before the request: that is the state the
                            # query has to pay to restore. The terminal frame does not
                            # always carry it, so ask the session directly.
                            status_started = Runner.ms()
                            status = await session.control("status")
                            status_ms = Runner.ms() - status_started
                            resident = bool((status.get("kv") or {}).get("resident"))
                        record["status_ms"] = status_ms
                        record["resident_before"] = resident
                        record["recovered"] = resident is False
                        record["pre_call_ms"] = Runner.ms() - launched
                        record["query_call_ms"] = Runner.ms() - start
                        result, metrics = await session.query(prompt, args.output_tokens)
                        record["prompt_sha256"] = Runner.digest(prompt)
                        record["output_sha256"] = Runner.digest(result["output_ids"])
                        record.update(metrics)
                        record["first_token_ms"] = record["query_call_ms"] + metrics["ttft_ms"] + metrics.get("admission_wait_ms", 0)
                        record["planned_ttft_ms"] = record["first_token_ms"] - event["at_ms"]
                        record["resident_after"] = result.get("memt_kv", {}).get("resident")
                        if not args.measure_recovery:
                            resident = record["resident_after"]
                        prefix = Runner.continuation(prompt, result["output_ids"], end)
                    else:
                        segments = Runner.commit_inputs(row, event)
                        record.update(
                            input_tokens=sum(map(len, segments)), prefills=len(segments)
                        )
                        record["payload_sha256"] = Runner.digest(
                            [token for segment in segments for token in segment]
                        )
                        chain = None
                        if getattr(args, "arrived_plans", False):
                            chain = Runner.arrived_chain(plan["events"], index, version, Runner.ms()-start,
                                                  args.output_tokens, args.slo_ttft_ms, getattr(args,"slo_profile","fixed"))
                        record["chain_rows"] = len(chain or ())
                        def remaining():
                            return Runner.arrived_chain(plan["events"], index, version, Runner.ms()-start,
                                                 args.output_tokens, args.slo_ttft_ms, getattr(args,"slo_profile","fixed"))
                        receipt = await session.commit(segments, plan=remaining if chain else None)
                        if opened is not None:
                            version += 1
                            actual = receipt.get("published_version")
                            if actual is None:
                                actual = (await session.control("status"))["published_version"]
                            record["published_version"] = actual
                            if actual != version:
                                raise RuntimeError("Non-contiguous MEM publish")
                        if index < last and plan["events"][index+1].get("revisit_ms"):
                            published = (await session.control("status"))["published_version"]
                            record["published_version"] = published
                        prefix = []
                        # A commit installs a new version; residency afterwards is
                        # only known once the next query observes it.
                        resident = None
                released_at = Runner.ms()
                record["ok"] = True
                previous_op = event["op"]
            except (
                Runner.aiohttp.ClientError,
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
            record["duration_ms"] = Runner.ms() - launched
            record["end_ms"] = record["start_ms"] + record["duration_ms"]
            if index == last and opened is not None:
                # The session's own lifetime, from open to its last event, so the
                # report can count how many conversations were alive at once.
                record["session_last"] = True
                record["session_duration_ms"] = round(Runner.ms() - opened, 3)
            Runner.log(file, record)
            if not record["ok"]:
                return 1
        return 0



    @staticmethod
    def plan_workload(args, manifest):
        metadata = Runner.write_plan(args.out, args, manifest)
        print(Runner.json.dumps(metadata["counts"]))
        return dict(
            metadata["counts"],
            sha256=metadata["plan_sha256"],
            timing=metadata["timing"],
        )



    @staticmethod
    async def replay(engine, args, manifest):
        seconds = 0
        failures = 0
        batches = list(Runner.planned_waves(args, manifest))
        with (args.out / "events.jsonl").open("w", encoding="utf8") as f:
            for index, batch in enumerate(batches):
                sessions = [Runner.Session(engine, p["tenant"], args.retain) for p, _ in batch]
                async with Runner.open_sessions(sessions):
                    start = Runner.ms()
                    async with Runner.asyncio.TaskGroup() as tasks:
                        jobs = [
                            tasks.create_task(
                                Runner.replay_lane(s, p, row, args, start, manifest["turn_end"], f)
                            )
                            for s, (p, row) in zip(sessions, batch)
                        ]
                    seconds += (Runner.ms() - start) / 1000
                    failures += sum(job.result() for job in jobs)
                    if index in (0, len(batches) - 1):
                        Runner.save(args.out / f"active-{index}.json", await engine.snapshot())
                print(
                    f"Wave {index + 1}/{args.waves}, errors so far: {failures}", flush=True
                )
        return {"seconds": seconds, "failures": failures}



    @staticmethod
    async def replay_timeline(engine, args, manifest):
        """Replay per-tenant arrivals; concurrency emerges instead of being staged.

        Each session is its own task that sleeps until its arrival, opens a server
        session, runs its turns and closes.  There is no barrier, so the load the
        server sees is whatever overlapping lifetimes happen to produce, and a
        session that arrives while its tenant's previous one still runs queues
        behind it -- the lag is recorded, not hidden.
        """
        pairs = Runner.planned_timeline(args, manifest)
        total = len(pairs)
        origin = Runner.ms()
        failures = 0
        done = 0
        state = {"active": 0, "peak": 0}
        lanes = Runner.asyncio.Semaphore(args.max_lanes) if args.max_lanes else None
        # One session per tenant at a time: a tenant's sessions follow each other in
        # time, so the next one waits for the previous to close and the wait shows
        # up as arrival lag instead of as an extra concurrent session.
        tenant_locks = Runner.defaultdict(Runner.asyncio.Lock)

        async def one(plan, row, file):
            nonlocal failures, done
            due = origin + plan["arrival_ms"]
            await Runner.asyncio.sleep(max(0.0, (due - Runner.ms()) / 1000))
            lock = tenant_locks[plan["tenant"]]
            await lock.acquire()
            if lanes is not None:
                try:
                    await lanes.acquire()
                except BaseException:
                    lock.release()
                    raise
            session = Runner.Session(engine, plan["tenant"], args.retain)
            opened = Runner.ms()
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
            try:
                async with Runner.open_sessions([session]):
                    failures += await Runner.replay_lane(
                        session, plan, row, args, origin, manifest["turn_end"], file, opened
                    )
            except (
                Runner.aiohttp.ClientError,
                RuntimeError,
                OSError,
                ValueError,
                KeyError,
            ) as error:
                failures += 1
                Runner.log(
                    file,
                    dict(
                        op="open",
                        ok=False,
                        tenant=plan["tenant"],
                        group=plan["group"],
                        wave=plan["wave"],
                        source=plan["source"],
                        arrival_ms=plan["arrival_ms"],
                        session=session.id,
                        error_type=type(error).__name__,
                        error=str(error)[:400],
                    ),
                )
            finally:
                state["active"] -= 1
                lock.release()
                if lanes is not None:
                    lanes.release()
                done += 1
                if done % 50 == 0 or done == total:
                    print(
                        f"Timeline {done}/{total} sessions, active {state['active']}, "
                        f"peak {state['peak']}, errors so far: {failures}",
                        flush=True,
                    )

        with (args.out / "events.jsonl").open("w", encoding="utf8") as f:
            async with Runner.asyncio.TaskGroup() as tasks:
                for plan, row in pairs:
                    tasks.create_task(one(plan, row, f))
            Runner.save(args.out / "active-timeline.json", await engine.snapshot())
        return {"seconds": (Runner.ms() - origin) / 1000, "failures": failures}



    @staticmethod
    def codes(text):
        return Runner.re.findall(r"(?<!\d)\d{6}(?!\d)", text)



    @staticmethod
    async def ask(session, prompt):
        result, _ = await session.query(prompt, 64)
        return Runner.codes(result["text"])



    @staticmethod
    async def probe(engine, args):
        data = Runner.json.loads((args.trace / "probe.json").read_text(encoding="utf8"))
        a, b, discarded = data["facts"]
        sessions = [Runner.Session(engine, f"probe-{i}", True) for i in range(3)]
        checks = {}
        async with Runner.open_sessions(sessions):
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
                    answer = await Runner.ask(session, data["query"])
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
                checks["overwrite"] = await Runner.ask(sessions[0], data["query"]) == [discarded]
        return {"checks": checks, "failures": sum(not passed for passed in checks.values())}



    @staticmethod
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



    @staticmethod
    async def quality(engine, args):
        counts = Runner.Counter()
        correct = Runner.Counter()
        errors = 0
        with (args.out / "answers.jsonl").open("w", encoding="utf8") as f:
            for case in Runner.read_rows(args.trace / "quality.jsonl"):
                if args.limit and sum(counts.values()) >= args.limit:
                    break
                group = case["category"]
                counts[group] += 1
                session = Runner.Session(engine, "quality", False)
                record = {k: case[k] for k in ("source", "case", "expected", "category")}
                try:
                    async with Runner.open_sessions([session]), session.lease():
                        if not args.empty:
                            await session.commit(case["segments"])
                        # The query contains no original history or reference answers.
                        answer = await Runner.ask(session, case["query"])
                        record.update(prediction=answer, correct=answer == case["expected"])
                    correct[group] += record["correct"]
                except (
                    Runner.aiohttp.ClientError,
                    RuntimeError,
                    OSError,
                    ValueError,
                    KeyError,
                ) as error:
                    record.update(error=str(error)[:400], correct=False)
                    errors += 1
                Runner.log(f, record)
        scores = {
            k: {"total": n, "correct": correct[k], "accuracy": correct[k] / n}
            for k, n in counts.items()
        }
        print(Runner.json.dumps(scores, indent=2))
        return {"scores": scores, "failures": errors}



    @staticmethod
    async def run(args):
        scenario_meta = Runner.Workload.apply_scenario(args)
        source = {"quality": "quality.jsonl", "probe": "probe.json"}.get(
            args.command, "corpus.jsonl"
        )
        manifest = Runner.Versions.load_trace(args.trace, source)
        external_plan = source == "corpus.jsonl" and getattr(args, "plan", None)
        if source == "corpus.jsonl" and not external_plan:
            # A timeline plan consumes one corpus row per session; a wave plan
            # consumes a fixed number of rows per wave.
            needed = (
                Runner.timeline_sessions(args)
                if args.timeline
                else args.waves * Runner.SAMPLES_PER_WAVE[args.profile]
            )
            if needed > manifest["parameters"]["count"]:
                raise ValueError(
                    "Requested workload requires more samples than this trace contains"
                )
        args.out.mkdir(parents=True, exist_ok=False)
        record = Runner.Versions(
            args.out / "run.json", vars(args), manifest, trace_root=args.trace
        )
        if scenario_meta:
            record.update(paper_scenario=scenario_meta)
        record.save()
        if source == "corpus.jsonl":
            if external_plan:
                planned, _ = Runner.load_plan(args.plan, manifest)
                if Runner.is_timeline(planned):
                    for name in ("plan.json", "plan.jsonl"):
                        Runner.shutil.copyfile(args.plan / name, args.out / name)
                    args.plan = args.out
                    for name, value in planned["parameters"].items():
                        if name not in ("max_lanes",) and hasattr(args, name) and name in (
                            "timeline", "profile", "speedup", "output_tokens", "turn_interval_ms",
                            "window_hours", "arrival_seed", "sessions_per_day", "commit_every",
                            "delay_ms", "tail_tokens", "only"):
                            setattr(args, name, value)
                    record.update(parameters=vars(args), source_plan=str(external_plan))
                record.update(
                    plan=dict(
                        planned["counts"],
                        sha256=planned["plan_sha256"],
                        timing=planned["timing"],
                    )
                )
            else:
                record.update(plan=Runner.plan_workload(args, manifest))
            plan_root = (
                external_plan
                if external_plan and not (args.out / "plan.json").is_file()
                else args.out
            )
            record.update_configuration(trace_root=args.trace, plan_root=plan_root)
        if args.command != "plan":
            async with Runner.Engine.connect(args.url, args.timeout) as engine:
                record.update(capabilities=engine.caps)
                record.save()
                before = await engine.snapshot()
                Runner.save(args.out / "before.json", before)
                if args.command == "run":
                    main_tail = (getattr(args, "slo_profile", None)=="off"
                                 and not getattr(args, "baseline_arm", None)
                                 and Runner.is_timeline(record.data.get("plan") or {}))
                    contract = Runner.resolve_contract(args, before)
                    if args.slo_profile=="off" and Runner.is_timeline(record.data.get("plan") or {}):
                        args.require_joint_planner = True
                    record.update(parameters=vars(args),slo_contract=contract)
                    record.save()
                    if getattr(args, "require_joint_planner", False):
                        from report import PlannerGate
                        identity = PlannerGate.identity
                        identity(before, contract, baseline_arm=getattr(args, "baseline_arm", None))
                        if main_tail:
                            from pipeline import Pipeline
                            service = Pipeline.MainService()
                            service.verify_main(
                                before,
                                capabilities=engine.caps,
                                config=service.configuration(
                                    restore_concurrency=getattr(args, "restore_concurrency", 1),
                                    commit_greedy=getattr(args, "commit_greedy", False),
                                    empty_read=getattr(args, "empty_read", False),
                                    admission_wake=getattr(args, "admission_wake", False),
                                    restore_tenant_fair=getattr(args, "restore_tenant_fair", False),
                                    restore_admission_timeout_ms=getattr(
                                        args, "restore_admission_timeout_ms", 15000
                                    ),
                                ),
                            )
                try:
                    if args.command == "run":
                        if Runner.is_timeline(record.data.get("plan") or {}):
                            record.update(**await Runner.replay_timeline(engine, args, manifest))
                        else:
                            record.update(**await Runner.replay(engine, args, manifest))
                    elif args.command == "quality":
                        record.update(**await Runner.quality(engine, args))
                    else:
                        record.update(**await Runner.probe(engine, args))
                finally:
                    after = await engine.snapshot()
                    Runner.save(args.out / "after.json", after)
                if args.command == "run" and getattr(args, "require_joint_planner", False):
                    from report import PlannerGate
                    participation = PlannerGate.participation
                    if main_tail:
                        from pipeline import Pipeline
                        service = Pipeline.MainService()
                        service.verify_main(
                            after,
                            capabilities=engine.caps,
                            config=service.configuration(
                                restore_concurrency=getattr(args, "restore_concurrency", 1),
                                commit_greedy=getattr(args, "commit_greedy", False),
                                empty_read=getattr(args, "empty_read", False),
                                admission_wake=getattr(args, "admission_wake", False),
                                restore_tenant_fair=getattr(args, "restore_tenant_fair", False),
                                restore_admission_timeout_ms=getattr(
                                    args, "restore_admission_timeout_ms", 15000
                                ),
                            ),
                        )
                    record.update(planner_evidence=participation(before, after, contract,
                        baseline_arm=getattr(args, "baseline_arm", None)))
                    record.save()
                if args.command == "probe":
                    Runner.verify_reclaim(before, after, record.data)
                    print(
                        Runner.json.dumps(
                            {
                                "checks": record.data["checks"],
                                "reclaim": record.data["reclaim"],
                            },
                            indent=2,
                        )
                    )
        record.close()
        if args.command == "run":
            print(Runner.json.dumps(Runner.summary(args.out)[0], indent=2))
            if (args.slo_profile=="off" and Runner.is_timeline(record.data.get("plan") or {})
                    and not record.data.get("failures")):
                from report import TailEvaluation
                evaluate_run = TailEvaluation.evaluate_run
                report=evaluate_run(args.trace,args.out,manifest=manifest,check_sources=False)
                Runner.save(args.out / "evaluation.json",report)
            if args.slo_profile != "off" and Runner.is_timeline(record.data.get("plan") or {}):
                from report import Plots
                Plots.timeline_render(args.out)
        return 1 if record.data.get("failures") else 0

