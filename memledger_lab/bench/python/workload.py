"""Deterministic workload planning. Each lane has one conversation per wave."""

import hashlib
import json
from collections import Counter
from pathlib import Path

SCHEMA = "memt-workload-v1"


def load_trace(root, name):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf8"))
    path = root / name
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != manifest["hashes"][name]:
            raise ValueError(f"Trace checksum mismatch: {path}")
    return manifest


def read_rows(path):
    with Path(path).open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def lanes(profile):
    quiet, heavy, deferred = {"small": (2, 1, 1), "main": (12, 8, 4)}[profile]
    for group, count, sessions in (
        ("quiet", quiet, 1),
        ("heavy", heavy, 3),
        ("deferred", deferred, 1),
    ):
        for tenant in range(count):
            for slot in range(sessions):
                yield {
                    "group": group,
                    "tenant": f"{group}-{tenant:02}",
                    "slot": slot,
                    "weight": 3.0 if group == "heavy" else 1.0,
                }


def events(row, lane, args, burst):
    """Times are target arrivals. Each session serializes its own queue."""
    group = lane["group"]
    interval = {
        "quiet": args.quiet_ms,
        "heavy": args.heavy_ms,
        "deferred": args.deferred_ms,
    }[group]
    stride = args.commit_every if group != "deferred" else len(row["turns"])
    pending = 0
    pending_tokens = 0
    # The live replay sends what the session still owns plus this turn's prompt,
    # and a commit clears that state. Generated length is only known afterwards,
    # so the output cap stands in for it.
    prefix = 0
    for i, turn in enumerate(row["turns"]):
        due = i * interval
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
                events=list(events(row, lane, args, burst)),
            )
            batch.append((plan, row))
        yield batch


def plan_metadata(args, manifest):
    names = (
        "profile",
        "waves",
        "output_tokens",
        "only",
        "quiet_ms",
        "heavy_ms",
        "deferred_ms",
        "delay_ms",
        "commit_every",
        "tail_tokens",
        "bursts",
        "burst_tokens",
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
        "timing": "per-wave-relative-ms",
        "query_tokens": "prompt_plus_session_prefix_estimate",
        "session_scope": "wave",
    }


def write_plan(root, args, manifest):
    root = Path(root)
    counts = Counter()
    tenants = set()
    wave_ids = set()
    session_keys = set()
    with (root / "plan.jsonl").open("w", encoding="utf8") as f:
        for batch in waves(args):
            for plan, _ in batch:
                if plan["session_key"] in session_keys:
                    raise ValueError(f"Duplicate session key: {plan['session_key']}")
                session_keys.add(plan["session_key"])
                wave_ids.add(plan["wave"])
                tenants.add(plan["tenant"])
                counts.update(event["op"] for event in plan["events"])
                f.write(json.dumps(plan, separators=(",", ":")) + "\n")
    result = dict(
        tenants=len(tenants),
        waves=len(wave_ids),
        sessions=len(session_keys),
        **counts,
    )
    metadata = plan_metadata(args, manifest)
    metadata["counts"] = result
    with (root / "plan.jsonl").open("rb") as f:
        metadata["plan_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    (root / "plan.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf8"
    )
    return result


def load_plan(root, manifest=None):
    root = Path(root)
    metadata = json.loads((root / "plan.json").read_text(encoding="utf8"))
    if metadata.get("schema") != SCHEMA:
        raise ValueError(f"Unsupported workload plan schema: {metadata.get('schema')}")
    with (root / "plan.jsonl").open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != metadata.get("plan_sha256"):
        raise ValueError(f"Plan checksum mismatch: {root / 'plan.jsonl'}")
    if manifest is not None and metadata.get("trace", {}).get(
        "corpus_sha256"
    ) != manifest["hashes"]["corpus.jsonl"]:
        raise ValueError("Plan trace checksum mismatch")

    counts = Counter()
    tenants = set()
    session_keys = set()
    batches = {}
    for plan in read_rows(root / "plan.jsonl"):
        session_key = plan["session_key"]
        expected = f"{plan['tenant']}#{plan['slot']}#{plan['wave']}"
        if session_key != expected or session_key in session_keys:
            raise ValueError(f"Invalid or duplicate session key: {session_key}")
        if "weight" not in plan:
            raise ValueError(f"Session has no weight: {session_key}")
        session_keys.add(session_key)
        tenants.add(plan["tenant"])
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
        waves=len(batches),
        sessions=len(session_keys),
        **counts,
    )
    if result != metadata.get("counts"):
        raise ValueError("Plan counts mismatch")
    return metadata, [batches[wave] for wave in sorted(batches)]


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
