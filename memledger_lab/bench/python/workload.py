"""Deterministic workload planning: wave batches or per-tenant session arrivals."""

import json
import random
from collections import Counter
from pathlib import Path

import labpaths  # noqa: F401 - puts the lab root on sys.path
import tenants
from params import GROUP_SESSIONS_PER_DAY
from versions import sha256_file

SCHEMA = "memt-workload-v1"


def read_rows(path):
    with Path(path).open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def lanes(profile):
    """Tenant lanes in plan order, read from configs/tenants.yaml."""
    yield from tenants.lanes(profile)


def interval_for(args, lane):
    """Arrival interval for a lane: a per-tenant override beats its group."""
    override = getattr(args, "tenant_intervals", {}).get(lane["tenant"])
    if override:
        return override
    return {
        "quiet": args.quiet_ms,
        "medium": args.medium_ms,
        "heavy": args.heavy_ms,
        "deferred": args.deferred_ms,
    }[lane["group"]]


def events(row, lane, args, burst, interval=None, base=0):
    """Times are target arrivals. Each session serializes its own queue.

    ``interval`` overrides the group's turn spacing (timeline mode holds it
    fixed for every tenant) and ``base`` shifts the whole session onto the
    arrival clock instead of the wave's.
    """
    group = lane["group"]
    interval = interval_for(args, lane) if interval is None else interval
    stride = args.commit_every if group != "deferred" else len(row["turns"])
    pending = 0
    pending_tokens = 0
    # The live replay sends what the session still owns plus this turn's prompt,
    # and a commit clears that state. Generated length is only known afterwards,
    # so the output cap stands in for it.
    prefix = 0
    for i, turn in enumerate(row["turns"]):
        due = base + i * interval
        prompt_tokens = len(turn["prompt"])
        history_tokens = len(turn["history"])
        yield {
            "op": "query",
            "turn": i,
            "at_ms": due,
            "tokens": prefix + prompt_tokens,
            "prompt_tokens": prompt_tokens,
            "history_tokens": history_tokens,
            "prefix_tokens": prefix,
        }
        prefix += prompt_tokens + args.output_tokens
        pending_tokens += history_tokens
        last = i == len(row["turns"]) - 1
        if burst and i == 1:
            yield {"op": "burst", "turn": i, "at_ms": due, "tokens": args.burst_tokens}
            pending = i + 1
            pending_tokens = 0
            prefix = 0
        elif (
            last
            or i + 1 - pending >= stride
            or (args.tail_tokens and pending_tokens >= args.tail_tokens)
        ):
            delay = args.delay_ms if group == "deferred" else 0
            yield {
                "op": "commit",
                "turn": i,
                "first": pending,
                "at_ms": due + delay,
                "tokens": pending_tokens,
            }
            pending = i + 1
            pending_tokens = 0
            prefix = 0


def waves(args):
    layout = list(lanes(args.profile))
    heavy_count = sum(lane["group"] == "heavy" for lane in layout)
    if args.bursts > heavy_count:
        raise ValueError(f"At most {heavy_count} bursts per wave in this profile")
    if args.only and args.only not in {lane["tenant"] for lane in layout}:
        raise ValueError("Unknown tenant for this profile")
    rows = iter(read_rows(args.trace / "corpus.jsonl"))
    for index in range(args.waves):
        batch = []
        bursts_left = args.bursts
        for lane in layout:
            row = next(rows, None)
            if row is None:
                raise ValueError("Insufficient corpus rows for full waves")
            burst = lane["group"] == "heavy" and bursts_left > 0
            if burst and len(row["turns"]) < 2:
                raise ValueError("Bursts require at least two turns")
            bursts_left -= int(burst)
            if args.only and args.only != lane["tenant"]:
                continue
            plan = dict(
                **lane,
                wave=index,
                source=str(row["id"]),
                session_key=f"{lane['tenant']}#{lane['slot']}#{index}",
                # Frequency is time, not session count: the plan states the
                # arrival interval so the report can compare it with what ran.
                interval_ms=interval_for(args, lane),
                events=list(events(row, lane, args, burst)),
            )
            batch.append((plan, row))
        yield batch


def sessions_per_day(args, group):
    """A tenant's sessions per virtual day: a CLI override beats its group."""
    override = getattr(args, "sessions_per_day", {}).get(group)
    return override if override else GROUP_SESSIONS_PER_DAY[group]


def timeline(args):
    """Per-tenant session arrivals over one virtual day, replayed at ``speedup``.

    Every tenant gets ``sessions per day`` sessions spread evenly across the
    window and phase-shifted so tenants do not arrive in lockstep.  Sessions of
    one tenant follow each other in time, which is what a real tenant does;
    concurrency is whatever overlapping lifetimes produce, so there is no wave
    barrier and no "all sessions start together" artefact.  The virtual clock
    is divided by ``speedup``: a 24 h offered load replays in ~window/ speedup,
    and the per-tenant arrival rate -- not the turn interval -- is the frequency
    variable the report compares against.
    """
    layout = [
        lane
        for lane in lanes(args.profile)
        if lane["slot"] == 0 and (not args.only or lane["tenant"] == args.only)
    ]
    if not layout:
        raise ValueError(f"Unknown tenant for this profile: {args.only}")
    window_ms = args.window_hours * 3_600_000
    rng = random.Random(args.arrival_seed)
    rows = read_rows(args.trace / "corpus.jsonl")
    plans = []
    totals = [max(1, round(sessions_per_day(args, l["group"]) * args.window_hours / 24)) for l in layout]
    mode = getattr(args, "arrival", "spread")
    if getattr(args, "skew80", False):
        n = len(layout)
        top = max(1, round(n * 0.2))
        count = sum(totals)
        hot = round(count * 0.8)
        if count - hot < n - top or top == n:
            raise ValueError("80/20 needs a larger window or more tenants")
        order = sorted(range(n), key=lambda k: -totals[k])
        for ids, size in [(order[:top], hot), (order[top:], count-hot)]:
            for j, k in enumerate(ids):
                totals[k] = size // len(ids) + int(j < size % len(ids))
    for lane, total in zip(layout, totals):
        gap = window_ms / total
        phase = rng.uniform(0.0, 1.0)
        if mode in ("gamma", "poisson"):
            # Normalized Gamma spacings, conditional on the exact tenant count.
            gaps = [rng.gammavariate(1 if mode == "poisson" else 0.25, 1) for _ in range(total + 1)]
            scale = window_ms / sum(gaps)
            elapsed = 0
        for index in range(total):
            # Ten percent of a gap of jitter keeps the spacing uneven enough
            # that two tenants do not hit the same millisecond for a whole day,
            # without letting one arrival overtake the next.
            virtual_ms = min(window_ms - 1, max(0, round(
                (index + phase + rng.uniform(-0.1, 0.1)) * gap
            )))
            if mode in ("gamma", "poisson"):
                elapsed += gaps[index]
                virtual_ms = min(window_ms - 1, int(elapsed * scale))
            elif mode == "burst":
                # Concentrate each hour's original arrivals in its first ten minutes.
                hour, rem = divmod(virtual_ms, 3600000)
                virtual_ms = hour * 3600000 + rem // 6
            arrival_ms = virtual_ms // args.speedup
            row = next(rows, None)
            if row is None:
                raise ValueError("Insufficient corpus rows for this timeline")
            interval = (
                getattr(args, "tenant_intervals", {}).get(lane["tenant"])
                or args.turn_interval_ms
            )
            plans.append(
                (
                    dict(
                        **lane,
                        wave=index,
                        source=str(row["id"]),
                        session_key=f"{lane['tenant']}#{lane['slot']}#{index}",
                        interval_ms=interval,
                        arrival_ms=arrival_ms,
                        virtual_arrival_ms=virtual_ms,
                        dataset_source=row.get("source", "unknown"),
                        bucket=row.get("bucket"),
                        events=list(
                            events(
                                row,
                                lane,
                                args,
                                False,
                                interval=interval,
                                base=arrival_ms,
                            )
                        ),
                    ),
                    row,
                )
            )
            offset = 0
            previous = None
            for event in plans[-1][0]["events"]:
                if (getattr(args, "revisit_ms", 0) and not offset and previous
                        and previous["op"] == "commit" and event["op"] == "query"):
                    offset = args.revisit_ms
                    event["revisit_ms"] = offset
                previous = event
                event["at_ms"] += offset
                event["virtual_at_ms"] = virtual_ms + (event["at_ms"] - arrival_ms) * args.speedup
    plans.sort(key=lambda item: (item[0]["arrival_ms"], item[0]["tenant"]))
    yield from plans


def timeline_sessions(args):
    """How many corpus rows a timeline plan consumes."""
    layout = [
        lane
        for lane in lanes(args.profile)
        if lane["slot"] == 0 and (not args.only or lane["tenant"] == args.only)
    ]
    return sum(
        max(1, round(sessions_per_day(args, lane["group"]) * args.window_hours / 24))
        for lane in layout
    )


def plan_metadata(args, manifest):
    names = (
        "profile",
        "waves",
        "output_tokens",
        "only",
        "quiet_ms",
        "medium_ms",
        "heavy_ms",
        "deferred_ms",
        "delay_ms",
        "commit_every",
        "tail_tokens",
        "bursts",
        "burst_tokens",
        "tenant_intervals",
        "timeline",
        "window_hours",
        "speedup",
        "turn_interval_ms",
        "arrival_seed",
        "max_lanes",
        "sessions_per_day",
    )
    return {
        "schema": SCHEMA,
        "parameters": {name: getattr(args, name) for name in names},
        "trace": {
            "dataset": manifest.get("dataset"),
            "revision": manifest.get("revision"),
            "tokenizer": manifest.get("tokenizer"),
            "corpus_sha256": manifest["hashes"]["corpus.jsonl"],
        },
        "timing": (
            "timeline-absolute-ms"
            if getattr(args, "timeline", False)
            else "per-wave-relative-ms"
        ),
        "query_tokens": "prompt_plus_session_prefix_estimate",
        "session_scope": (
            "conversation" if getattr(args, "timeline", False) else "wave"
        ),
    }


def write_plan(root, args, manifest):
    root = Path(root)
    timeline_mode = bool(getattr(args, "timeline", False))
    pairs = timeline(args) if timeline_mode else (
        pair for batch in waves(args) for pair in batch
    )
    counts = Counter()
    tenants = set()
    wave_ids = set()
    session_keys = set()
    tenant_sessions = Counter()
    last_arrival = 0
    with (root / "plan.jsonl").open("w", encoding="utf8") as f:
        for plan, _ in pairs:
            if plan["session_key"] in session_keys:
                raise ValueError(f"Duplicate session key: {plan['session_key']}")
            session_keys.add(plan["session_key"])
            wave_ids.add(plan["wave"])
            tenants.add(plan["tenant"])
            tenant_sessions[plan["tenant"]] += 1
            last_arrival = max(last_arrival, plan.get("arrival_ms", 0))
            counts.update(event["op"] for event in plan["events"])
            f.write(json.dumps(plan, separators=(",", ":")) + "\n")
    result = dict(
        tenants=len(tenants),
        sessions=len(session_keys),
        **counts,
    )
    if not timeline_mode:
        result["waves"] = len(wave_ids)
    else:
        result["session_arrivals_ms"] = last_arrival
    metadata = plan_metadata(args, manifest)
    metadata["counts"] = result
    if timeline_mode:
        metadata["timeline"] = {
            "tenant_sessions": dict(sorted(tenant_sessions.items())),
            "window_ms": round(args.window_hours * 3_600_000 / args.speedup),
            "sessions_per_day": {
                group: sessions_per_day(args, group)
                for group in ("quiet", "medium", "heavy", "deferred")
            },
            "turn_interval_ms": args.turn_interval_ms,
            "speedup": args.speedup,
            "virtual_window_ms": args.window_hours * 3600000,
            "turn_clock": "replay-ms",
            "session_order": "serial-per-tenant",
            "arrival": getattr(args, "arrival", "spread"),
            "skew80": getattr(args, "skew80", False),
            "revisit_ms": getattr(args, "revisit_ms", 0),
        }
    metadata["plan_sha256"] = sha256_file(root / "plan.jsonl")
    (root / "plan.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf8"
    )
    return metadata


def is_timeline(metadata):
    return str(metadata.get("timing", "")).startswith("timeline")


def load_plan(root, manifest=None):
    root = Path(root)
    metadata = json.loads((root / "plan.json").read_text(encoding="utf8"))
    if metadata.get("schema") != SCHEMA:
        raise ValueError(f"Unsupported workload plan schema: {metadata.get('schema')}")
    if sha256_file(root / "plan.jsonl") != metadata.get("plan_sha256"):
        raise ValueError(f"Plan checksum mismatch: {root / 'plan.jsonl'}")
    if manifest is not None and metadata.get("trace", {}).get(
        "corpus_sha256"
    ) != manifest["hashes"]["corpus.jsonl"]:
        raise ValueError("Plan trace checksum mismatch")

    timeline_mode = is_timeline(metadata)
    counts = Counter()
    tenants = set()
    session_keys = set()
    batches = {}
    sessions = []
    last_arrival = 0
    for plan in read_rows(root / "plan.jsonl"):
        session_key = plan["session_key"]
        expected = f"{plan['tenant']}#{plan['slot']}#{plan['wave']}"
        if session_key != expected or session_key in session_keys:
            raise ValueError(f"Invalid or duplicate session key: {session_key}")
        if "weight" not in plan:
            raise ValueError(f"Session has no weight: {session_key}")
        if timeline_mode:
            if not isinstance(plan.get("arrival_ms"), int):
                raise ValueError(f"Timeline session has no arrival: {session_key}")
            last_arrival = max(last_arrival, plan["arrival_ms"])
        session_keys.add(session_key)
        tenants.add(plan["tenant"])
        if timeline_mode:
            sessions.append(plan)
        else:
            batches.setdefault(plan["wave"], []).append(plan)
        for event in plan["events"]:
            if event["op"] not in {"query", "commit", "burst"}:
                raise ValueError(f"Unknown plan operation: {event['op']}")
            if event["at_ms"] < 0 or event["tokens"] < 0:
                raise ValueError("Plan times and token counts must be non-negative")
            if event["op"] == "query" and event["tokens"] != (
                event["prefix_tokens"] + event["prompt_tokens"]
            ):
                raise ValueError("Invalid query token accounting")
            counts[event["op"]] += 1
    result = dict(
        tenants=len(tenants),
        sessions=len(session_keys),
        **counts,
    )
    if timeline_mode:
        sessions.sort(key=lambda plan: (plan["arrival_ms"], plan["tenant"]))
        result["session_arrivals_ms"] = last_arrival
    else:
        result["waves"] = len(batches)
    if result != metadata.get("counts"):
        raise ValueError("Plan counts mismatch")
    return metadata, sessions if timeline_mode else [
        batches[wave] for wave in sorted(batches)
    ]


def planned_timeline(args, manifest):
    root = getattr(args, "plan", None) or args.out
    _, sessions = load_plan(root, manifest)
    wanted = {str(p["source"]) for p in sessions}
    if len(wanted) != len(sessions):
        raise ValueError("Duplicate conversation in timeline")
    rows = {}
    for row in read_rows(args.trace / "corpus.jsonl"):
        key = str(row["id"])
        if key in wanted:
            if key in rows:
                raise ValueError("Ambiguous corpus ID: " + key)
            rows[key] = row
    if rows.keys() != wanted:
        raise ValueError("Unknown corpus ID in timeline")
    return [
        (plan, rows[str(plan["source"])])
        for plan in sessions
    ]


def planned_waves(args, manifest):
    root = getattr(args, "plan", None) or args.out
    _, batches = load_plan(root, manifest)
    rows = {str(row["id"]): row for row in read_rows(args.trace / "corpus.jsonl")}
    for batch in batches:
        selected = []
        for plan in batch:
            source = str(plan["source"])
            if source not in rows:
                raise ValueError(f"Unknown plan source: {source}")
            selected.append((plan, rows[source]))
        yield selected


def commit_inputs(row, event):
    turns = row["turns"]
    if event["op"] == "burst":
        # A controlled, single-prefill stressor built solely from this session's past.
        history = [x for turn in turns[: event["turn"] + 1] for x in turn["history"]]
        size = event["tokens"]
        return [(history * ((size + len(history) - 1) // len(history)))[:size]]
    return [turn["history"] for turn in turns[event["first"] : event["turn"] + 1]]
