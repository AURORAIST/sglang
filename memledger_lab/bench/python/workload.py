"""Deterministic workload planning: wave batches or per-tenant session arrivals."""

import json
import math
import random
import runpy
import sys
from collections import Counter
from pathlib import Path

_LAB_ROOT = Path(__file__).resolve().parents[2]
if str(_LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(_LAB_ROOT))
from pipeline import Tenants
from pipeline import GROUP_SESSIONS_PER_DAY
from pipeline import Versions

SCHEMA = "memt-workload-v1"


# Single contract source. Loading the dependency-free file avoids importing torch.
ttft_budget_ms = runpy.run_path(str(Path(__file__).resolve().parents[3] /
    "overlay/python/sglang/srt/memory/slo.py"))["ttft_budget_ms"]


class Workload:
    Counter = Counter
    GROUP_SESSIONS_PER_DAY = GROUP_SESSIONS_PER_DAY
    Path = Path
    Tenants = Tenants
    Versions = Versions
    json = json
    random = random
    SCHEMA = SCHEMA
    # Paper W1-W5 workload archetypes mapped onto the lab's replay knobs.
    SCENARIOS = {
        "W1": {
            "name": "heterogeneous_saas",
            "paper_reference": "MemLedger §8.2 W1 heterogeneous SaaS",
            "focus": "mixed quiet/medium/heavy/deferred SaaS tenants",
            "defaults": {
                "timeline": True, "arrival": "spread", "skew80": False,
                "revisit_ms": 0, "delay_ms": 3000, "commit_every": 3,
                "tail_tokens": 0, "turn_interval_ms": 3000,
            },
            "sessions_per_day": None,
        },
        "W2": {
            "name": "burst_recovery",
            "paper_reference": "MemLedger §8.2 W2 burst-recovery",
            "focus": "burst arrivals followed by idle recovery",
            "defaults": {
                "timeline": True, "arrival": "burst", "skew80": False,
                "revisit_ms": 1000, "delay_ms": 3000, "commit_every": 2,
                "tail_tokens": 0, "turn_interval_ms": 1500,
            },
            "sessions_per_day": {"quiet": 16, "medium": 24, "heavy": 32, "deferred": 8},
        },
        "W3": {
            "name": "oversubscribed_slots",
            "paper_reference": "MemLedger §8.2 W3 oversubscribed S_i^M=0.375",
            "focus": "3x session density to oversubscribe resident memory slots",
            "slot_fraction": 0.375,
            "defaults": {
                "timeline": True, "arrival": "spread", "skew80": False,
                "revisit_ms": 0, "delay_ms": 3000, "commit_every": 3,
                "tail_tokens": 0, "turn_interval_ms": 3000,
            },
            "sessions_per_day": {"quiet": 48, "medium": 72, "heavy": 96, "deferred": 24},
        },
        "W4": {
            "name": "delayed_commit_attack",
            "paper_reference": "MemLedger §8.2 W4 delayed-commit attackers",
            "focus": "deferred group bloat/delay commits under poisson arrivals",
            "defaults": {
                "timeline": True, "arrival": "poisson", "skew80": False,
                "revisit_ms": 0, "delay_ms": 30000, "commit_every": 3,
                "tail_tokens": 2048, "turn_interval_ms": 3000,
            },
            "sessions_per_day": {"quiet": 16, "medium": 24, "heavy": 32, "deferred": 16},
        },
        "W5": {
            "name": "agent_churn",
            "paper_reference": "MemLedger §8.2 W5 agent churn",
            "focus": "higher session churn with gamma arrivals",
            "defaults": {
                "timeline": True, "arrival": "gamma", "skew80": False,
                "revisit_ms": 200, "delay_ms": 3000, "commit_every": 2,
                "tail_tokens": 0, "turn_interval_ms": 1500,
            },
            "sessions_per_day": {"quiet": 32, "medium": 48, "heavy": 64, "deferred": 16},
        },
    }

    @staticmethod
    def read_rows(path):
        with Workload.Path(path).open(encoding="utf8") as f:
            for line in f:
                yield Workload.json.loads(line)



    @staticmethod
    def lanes(profile):
        """Tenant lanes in plan order, read from configs/tenants.yaml."""
        yield from Workload.Tenants.lanes(profile)



    @staticmethod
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



    @staticmethod
    def events(row, lane, args, burst, interval=None, base=0):
        """Times are target arrivals. Each session serializes its own queue.

        ``interval`` overrides the group's turn spacing (timeline mode holds it
        fixed for every tenant) and ``base`` shifts the whole session onto the
        arrival clock instead of the wave's.
        """
        group = lane["group"]
        interval = Workload.interval_for(args, lane) if interval is None else interval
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



    @staticmethod
    def waves(args):
        layout = list(Workload.lanes(args.profile))
        heavy_count = sum(lane["group"] == "heavy" for lane in layout)
        if args.bursts > heavy_count:
            raise ValueError(f"At most {heavy_count} bursts per wave in this profile")
        if args.only and args.only not in {lane["tenant"] for lane in layout}:
            raise ValueError("Unknown tenant for this profile")
        rows = iter(Workload.read_rows(args.trace / "corpus.jsonl"))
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
                    interval_ms=Workload.interval_for(args, lane),
                    events=list(Workload.events(row, lane, args, burst)),
                    **({"scenario": getattr(args, "scenario", None)}
                       if getattr(args, "scenario", None) else {}),
                )
                batch.append((plan, row))
            yield batch



    @staticmethod
    def sessions_per_day(args, group):
        """A tenant's sessions per virtual day: a CLI override beats its group."""
        override = getattr(args, "sessions_per_day", {}).get(group)
        return override if override else Workload.GROUP_SESSIONS_PER_DAY[group]



    @staticmethod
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
            for lane in Workload.lanes(args.profile)
            if lane["slot"] == 0 and (not args.only or lane["tenant"] == args.only)
        ]
        if not layout:
            raise ValueError(f"Unknown tenant for this profile: {args.only}")
        window_ms = args.window_hours * 3_600_000
        rng = Workload.random.Random(args.arrival_seed)
        rows = Workload.read_rows(args.trace / "corpus.jsonl")
        plans = []
        totals = [max(1, round(Workload.sessions_per_day(args, l["group"]) * args.window_hours / 24)) for l in layout]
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
                                Workload.events(
                                    row,
                                    lane,
                                    args,
                                    False,
                                    interval=interval,
                                    base=arrival_ms,
                                )
                            ),
                            **({"scenario": getattr(args, "scenario", None)}
                               if getattr(args, "scenario", None) else {}),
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



    @staticmethod
    def timeline_sessions(args):
        """How many corpus rows a timeline plan consumes."""
        layout = [
            lane
            for lane in Workload.lanes(args.profile)
            if lane["slot"] == 0 and (not args.only or lane["tenant"] == args.only)
        ]
        return sum(
            max(1, round(Workload.sessions_per_day(args, lane["group"]) * args.window_hours / 24))
            for lane in layout
        )



    @staticmethod
    def scenario_spec(name):
        """Return the paper scenario metadata for W1..W5."""
        key = str(name or "").upper()
        if key not in Workload.SCENARIOS:
            raise ValueError(f"Unknown paper scenario: {name!r}")
        spec = Workload.SCENARIOS[key]
        return {"id": key, **{k: v for k, v in spec.items() if k != "defaults"},
                "defaults": dict(spec.get("defaults", {}))}

    @staticmethod
    def scenario_metadata(parameters):
        """Describe a scenario recorded in run/plan parameters."""
        name = (parameters or {}).get("scenario")
        if not name:
            return None
        try:
            return Workload.scenario_spec(name)
        except ValueError:
            return {"id": str(name), "name": "custom"}

    @staticmethod
    def apply_scenario(args, explicit=None):
        """Apply W1-W5 defaults without overriding explicitly supplied flags."""
        name = getattr(args, "scenario", None)
        if not name or getattr(args, "scenario_applied", False):
            return Workload.scenario_metadata(vars(args)) if name else None
        spec = Workload.scenario_spec(name)
        explicit = set(explicit or ())
        for key, value in spec.get("defaults", {}).items():
            if key not in explicit:
                setattr(args, key, value)
        sessions = spec.get("sessions_per_day")
        if sessions is not None and "sessions_per_day" not in explicit:
            setattr(args, "sessions_per_day", dict(sessions))
        args.scenario = spec["id"]
        args.scenario_name = spec["name"]
        args.scenario_applied = True
        return Workload.scenario_metadata(vars(args))

    @staticmethod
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
            "scenario",
            "scenario_name",
            "window_hours",
            "speedup",
            "turn_interval_ms",
            "arrival_seed",
            "max_lanes",
            "sessions_per_day",
        )
        parameters = {name: getattr(args, name, None) for name in names}
        if not getattr(args, "scenario", None):
            parameters.pop("scenario", None)
            parameters.pop("scenario_name", None)
        return {
            "schema": Workload.SCHEMA,
            "parameters": parameters,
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



    @staticmethod
    def write_plan(root, args, manifest):
        root = Workload.Path(root)
        timeline_mode = bool(getattr(args, "timeline", False))
        pairs = Workload.timeline(args) if timeline_mode else (
            pair for batch in Workload.waves(args) for pair in batch
        )
        counts = Workload.Counter()
        tenants = set()
        wave_ids = set()
        session_keys = set()
        tenant_sessions = Workload.Counter()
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
                f.write(Workload.json.dumps(plan, separators=(",", ":")) + "\n")
        result = dict(
            tenants=len(tenants),
            sessions=len(session_keys),
            **counts,
        )
        if not timeline_mode:
            result["waves"] = len(wave_ids)
        else:
            result["session_arrivals_ms"] = last_arrival
        metadata = Workload.plan_metadata(args, manifest)
        metadata["counts"] = result
        if timeline_mode:
            metadata["timeline"] = {
                "tenant_sessions": dict(sorted(tenant_sessions.items())),
                "window_ms": round(args.window_hours * 3_600_000 / args.speedup),
                "sessions_per_day": {
                    group: Workload.sessions_per_day(args, group)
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
        metadata["plan_sha256"] = Workload.Versions.sha256_file(root / "plan.jsonl")
        (root / "plan.json").write_text(
            Workload.json.dumps(metadata, indent=2) + "\n", encoding="utf8"
        )
        return metadata



    @staticmethod
    def is_timeline(metadata):
        return str(metadata.get("timing", "")).startswith("timeline")



    @staticmethod
    def load_plan(root, manifest=None):
        root = Workload.Path(root)
        metadata = Workload.json.loads((root / "plan.json").read_text(encoding="utf8"))
        if metadata.get("schema") != Workload.SCHEMA:
            raise ValueError(f"Unsupported workload plan schema: {metadata.get('schema')}")
        if Workload.Versions.sha256_file(root / "plan.jsonl") != metadata.get("plan_sha256"):
            raise ValueError(f"Plan checksum mismatch: {root / 'plan.jsonl'}")
        if manifest is not None and metadata.get("trace", {}).get(
            "corpus_sha256"
        ) != manifest["hashes"]["corpus.jsonl"]:
            raise ValueError("Plan trace checksum mismatch")

        timeline_mode = Workload.is_timeline(metadata)
        counts = Workload.Counter()
        tenants = set()
        session_keys = set()
        batches = {}
        sessions = []
        last_arrival = 0
        for plan in Workload.read_rows(root / "plan.jsonl"):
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



    @staticmethod
    def planned_timeline(args, manifest):
        root = getattr(args, "plan", None) or args.out
        _, sessions = Workload.load_plan(root, manifest)
        wanted = {str(p["source"]) for p in sessions}
        if len(wanted) != len(sessions):
            raise ValueError("Duplicate conversation in timeline")
        rows = {}
        for row in Workload.read_rows(args.trace / "corpus.jsonl"):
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



    @staticmethod
    def planned_waves(args, manifest):
        root = getattr(args, "plan", None) or args.out
        _, batches = Workload.load_plan(root, manifest)
        rows = {str(row["id"]): row for row in Workload.read_rows(args.trace / "corpus.jsonl")}
        for batch in batches:
            selected = []
            for plan in batch:
                source = str(plan["source"])
                if source not in rows:
                    raise ValueError(f"Unknown plan source: {source}")
                selected.append((plan, rows[source]))
            yield selected



    @staticmethod
    def commit_inputs(row, event):
        turns = row["turns"]
        if event["op"] == "burst":
            # A controlled, single-prefill stressor built solely from this session's past.
            history = [x for turn in turns[: event["turn"] + 1] for x in turn["history"]]
            size = event["tokens"]
            return [(history * ((size + len(history) - 1) // len(history)))[:size]]
        return [turn["history"] for turn in turns[event["first"] : event["turn"] + 1]]

    class Objective:
        Path = Path
        math = math
        runpy = runpy
        ttft_budget_ms = ttft_budget_ms

        @staticmethod
        def threshold(row, base=120., profile="fixed"):
            tokens = row.get("input_tokens")
            if profile=="length" and (type(tokens) is not int or tokens < 0):
                return None  # incomplete measurements cannot earn a relaxed deadline
            return Objective.ttft_budget_ms(tokens, base, profile)



        @staticmethod
        def resolve_contract(args, before):
            data = before.get("/memt/vdq") or {}
            cfg = data.get("service_plan", {}) if isinstance(data, dict) else {}
            if not isinstance(cfg, dict):
                cfg = {}
            profile = getattr(args, "slo_profile", None) or cfg.get("slo_profile", "fixed")
            base = getattr(args, "slo_ttft_ms", None)
            if profile == "off" or cfg.get("objective") == "tail":
                if (profile != "off" or cfg.get("objective") != "tail"
                        or cfg.get("slo_profile") != "off" or cfg.get("ttft_base_ms") is not None
                        or cfg.get("gap_ms") is not None or base is not None
                        or getattr(args, "slo_gap_ms", None) is not None):
                    raise ValueError("Tail evaluation requires a matching server with no SLO thresholds")
                args.slo_profile, args.slo_ttft_ms, args.slo_gap_ms = "off", None, None
                return dict(source="server", server_profile="off", server_gap_ms=None, server_base_ms=None,
                            evaluation_profile="off", evaluation_base_ms=None, evaluation_gap_ms=None, mismatch=False)
            if base is None:
                base = cfg.get("ttft_base_ms", 120.)
            gap = getattr(args, "slo_gap_ms", None)
            if gap is None:
                gap = (cfg.get("gap_ms") if cfg.get("slo_profile")==profile else None)
                if gap is None:
                    gap = 120. if profile=="length" else 55.
            Objective.ttft_budget_ms(1, base, profile)
            if not Objective.math.isfinite(gap) or gap<=0:
                raise ValueError("gap must be finite and positive")
            args.slo_profile, args.slo_ttft_ms, args.slo_gap_ms = profile, base, gap
            return dict(source="server" if "slo_profile" in cfg else "legacy_or_explicit",
                        server_profile=cfg.get("slo_profile"), server_gap_ms=cfg.get("gap_ms"),
                        server_base_ms=cfg.get("ttft_base_ms"), evaluation_profile=profile,
                        evaluation_base_ms=base, evaluation_gap_ms=gap,
                        mismatch=bool("slo_profile" in cfg and
                            (cfg["slo_profile"],cfg.get("ttft_base_ms"),cfg.get("gap_ms"))!=(profile,base,gap)))



        @staticmethod
        def ttft(row):
            a,b = row.get("start_ms"),row.get("first_token_ms")
            if a is not None and b is not None:
                return b-a
            t = row.get("ttft_ms")
            return None if t is None else t+(row.get("admission_wait_ms") or 0)


        @staticmethod
        def halves(row, first_ms=120., gap_ms=55., profile="fixed", *, gap_rule="max"):
            first_ms=Objective.threshold(row,first_ms,profile)
            t=Objective.ttft(row)
            ok=bool(row.get("ok")) and t is not None and Objective.math.isfinite(t) and t>=0
            gaps=row.get("gaps_ms") or ()
            n=row.get("output_tokens")
            if gap_rule not in ("max", "p95"):
                raise ValueError("gap_rule must be max or p95")
            measured = (not row.get("coalesced") and (n is None or (n>=1 and len(gaps)==n-1))
                        and all(Objective.math.isfinite(g) and g>=0 for g in gaps))
            if measured and gaps:
                gap = max(gaps) if gap_rule == "max" else sorted(gaps)[Objective.math.ceil(.95*len(gaps))-1]
                measured = gap <= gap_ms
            return ok and first_ms is not None and t<=first_ms, ok and measured


        @staticmethod
        def good(row, first_ms=120., gap_ms=55., profile="fixed"):
            return all(Objective.halves(row,first_ms,gap_ms,profile))


Objective = Workload.Objective

