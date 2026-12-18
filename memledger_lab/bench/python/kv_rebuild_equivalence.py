"""Rebuild a released KV and compare the output bit for bit.

State D of the placement model is "memory resident, KV released". Releasing KV
empties the session's acknowledged context, so the next request is a full
prefill of the whole conversation. This harness asks the only question that
decides whether that state is safe:

    does the rebuilt prefix produce the same tokens as the retained-KV run?

Three outputs are captured for the same prompt:

* ``retained`` - the last turn of a multi-turn run that reused KV;
* ``rebuilt``  - the same prompt after ``kv_reset`` dropped the physical KV;
* ``fresh``    - the same prompt on a new session that never had any context.

The verdict separates three very different outcomes:

* all three agree                -> release and rebuild are numerically safe;
* rebuilt == fresh != retained   -> the *retained* path was the outlier, i.e.
  the divergence comes from segmented prefilling, not from the rebuild;
* rebuilt != fresh               -> the measurement is not deterministic and
  must be fixed before any capacity conclusion is drawn.

The runtime ledger is checked at the same time: after the release, the rebuilt
query must show ``kv_resets`` increased, ``tokens_reused`` flat and
``tokens_recomputed`` increased. A rebuild that the account cannot see is not a
rebuild.

Requires ``--enable-streaming-session`` on the server. Tenant auth, if enabled,
uses ``MEMT_TENANT_KEY`` (or the tenant key as SGLANG_API_KEY).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from pathlib import Path

from client import Engine, Session


def build_tokens(seed, count, vocab):
    rng = random.Random(seed)
    return [rng.randrange(vocab) for _ in range(count)]


async def ask(session, ids, limit):
    terminal, metrics = await session.query(ids, limit)
    return list(terminal["output_ids"]), metrics, terminal


def account(snapshot, session_id):
    stats = snapshot.get("/memt/stats") or {}
    if not isinstance(stats, dict) or stats.get("errors"):
        return {}
    conversation = (
        ((stats.get("ledger") or {}).get("conversations") or {}).get(session_id)
        or {}
    )
    counters = (stats.get("sessions") or {}).get(session_id) or {}
    return {
        "queries": conversation.get("queries"),
        "kv_resets": conversation.get("kv_resets"),
        "tokens_read": conversation.get("tokens_read"),
        "tokens_reused": conversation.get("tokens_reused"),
        "tokens_recomputed": conversation.get("tokens_recomputed"),
        "kv_hits": counters.get("kv_hits"),
        "kv_misses": counters.get("kv_misses"),
    }


async def warm(session, tokens, args):
    """Run ``args.turns`` queries and return the last prompt and its output."""
    per_turn = max(len(tokens) // args.turns, 1)
    prompt = tokens[:per_turn]
    ids, _, terminal = await ask(session, prompt, args.max_new_tokens)
    history = prompt + ids
    for turn in range(1, args.turns):
        prompt = history + tokens[turn * per_turn : (turn + 1) * per_turn]
        ids, _, terminal = await ask(session, prompt, args.max_new_tokens)
        history = prompt + ids
    return prompt, ids, terminal


def verdict(retained, rebuilt, fresh):
    if rebuilt == retained == fresh:
        return "safe"
    if rebuilt == fresh:
        return "geometry_divergence"
    return "nondeterministic"


async def run_case(engine, args, case_index):
    tokens = build_tokens(args.seed + case_index, args.prompt_tokens, args.vocab_size)
    session = Session(engine, args.tenant, retain=True)
    await session.open()
    try:
        async with session.lease():
            prompt, retained, retained_terminal = await warm(session, tokens, args)
            snapshot_before = await engine.snapshot()
            if args.mode == "reset":
                await session._control_settled("reset")
            else:
                await session.kv_reset()
            rebuilt, _, rebuilt_terminal = await ask(
                session, prompt, args.max_new_tokens
            )
            snapshot_after = await engine.snapshot()
    finally:
        await session.close()

    fresh_session = Session(engine, args.tenant, retain=True)
    await fresh_session.open()
    try:
        async with fresh_session.lease():
            fresh, _, fresh_terminal = await ask(
                fresh_session, prompt, args.max_new_tokens
            )
    finally:
        await fresh_session.close()

    before = account(snapshot_before, session.id)
    after = account(snapshot_after, session.id)
    delta = {
        name: (after.get(name) or 0) - (before.get(name) or 0)
        for name in ("kv_resets", "tokens_reused", "tokens_recomputed")
    }
    return {
        "case": case_index,
        "mode": args.mode,
        "session": session.id,
        "prompt_tokens": len(prompt),
        "output_tokens": len(retained),
        "finish": {
            "retained": retained_terminal["meta_info"]["finish_reason"]["type"],
            "rebuilt": rebuilt_terminal["meta_info"]["finish_reason"]["type"],
            "fresh": fresh_terminal["meta_info"]["finish_reason"]["type"],
        },
        "retained": retained,
        "rebuilt": rebuilt,
        "fresh": fresh,
        "match": {
            "rebuilt_vs_retained": rebuilt == retained,
            "rebuilt_vs_fresh": rebuilt == fresh,
            "retained_vs_fresh": retained == fresh,
        },
        "account_before": before,
        "account_after": after,
        "delta": delta,
        "verdict": verdict(retained, rebuilt, fresh),
    }


def check_account(result):
    """A rebuild the ledger cannot see would make the cost model blind."""
    delta = result["delta"]
    problems = []
    if delta["kv_resets"] < 1:
        problems.append("the release was not recorded as a kv_reset")
    if delta["tokens_reused"] != 0:
        problems.append(
            f"{delta['tokens_reused']} tokens were still billed as reused"
        )
    if delta["tokens_recomputed"] <= 0:
        problems.append("the rebuilt prompt was not billed as recomputed")
    return problems


async def run(args):
    async with Engine.connect(args.base_url) as engine:
        caps = engine.caps
        if not caps.get("kv_retention"):
            raise SystemExit(
                "Server does not retain KV; start it with --enable-streaming-session"
            )
        if args.turns < 1:
            raise SystemExit("--turns must be at least 1")
        budget = args.turns * max(args.prompt_tokens // args.turns, 1) + args.turns * (
            args.max_new_tokens + 1
        )
        if budget > caps["max_prefill_tokens"]:
            raise SystemExit(
                f"prompt budget {budget} exceeds max_prefill_tokens "
                f"{caps['max_prefill_tokens']}"
            )

        results = []
        for index in range(args.repeat):
            result = await run_case(engine, args, index)
            problems = check_account(result)
            result["account_problems"] = problems
            results.append(result)
            print(
                f"case {index}: tokens={result['prompt_tokens']} "
                f"rebuilt==retained={result['match']['rebuilt_vs_retained']} "
                f"rebuilt==fresh={result['match']['rebuilt_vs_fresh']} "
                f"verdict={result['verdict']}"
            )
            for problem in problems:
                print(f"  ACCOUNT FAIL {problem}")
            if problems:
                raise SystemExit(2)

        if args.out:
            path = Path(args.out)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(results, indent=2), encoding="utf8")
            print(f"wrote {path}")
        return results


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:30000")
    parser.add_argument("--tenant", default="acme")
    parser.add_argument("--mode", choices=("kv_reset", "reset"), default="kv_reset")
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--prompt-tokens", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--out", help="write the raw comparison as JSON")
    return parser.parse_args(argv)


if __name__ == "__main__":
    results = asyncio.run(run(parse_args()))
    unsafe = [r for r in results if r["verdict"] != "safe"]
    if unsafe:
        print(
            f"{len(unsafe)} case(s) did not reproduce the retained output: "
            + ", ".join(sorted({r["verdict"] for r in unsafe}))
        )
        sys.exit(1)
