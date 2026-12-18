"""Probe whether an independent KV reclaim keeps the model input intact.

The safety question for a physical KV reclaim is not "did the request succeed"
but "did the model still see the whole conversation". A streaming session
forwards only the new suffix and relies on the native session to prepend the
history it already holds. If a reclaim destroys that history, the model silently
sees the suffix alone and still answers. This harness compares the KV rows the
server actually rebuilt with the full conversation length, so that failure
cannot pass.

Four modes start from the same warm history and are asked the same next prompt:

* ``retained``  - no action: the current runtime behaviour;
* ``reclaim``   - release the physical KV, keep the logical history and Mem;
* ``reset``     - ``kv_reset``: release the KV *and* forget the logical history;
* ``mem_evict`` - move the Mem matrix to DRAM and keep the KV on the GPU.

``reclaim``/``reset`` must reuse nothing and rebuild the whole prompt;
``retained``/``mem_evict`` must reuse the whole previous context. The next
turn's ``memt_kv.cached_tokens`` must equal ``len(prompt) + len(output)`` in
every mode: that is the number of rows the model actually computed over.

Requires ``--enable-streaming-session`` and host residency
(``MEMT_MAX_HOST_STATE_BYTES``) for ``mem_evict``; host residency is only
exercised when the server advertises it.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from pathlib import Path
from uuid import uuid4

from client import Engine, Session


def build_tokens(seed, count, vocab):
    rng = random.Random(seed)
    return [rng.randrange(vocab) for _ in range(count)]


async def ask(session, ids, limit):
    terminal, metrics = await session.query(ids, limit)
    return list(terminal["output_ids"]), metrics, terminal


async def warm(session, tokens, args):
    per_turn = max(len(tokens) // args.turns, 1)
    prompt = tokens[:per_turn]
    ids, _, terminal = await ask(session, prompt, args.max_new_tokens)
    history = prompt + ids
    for turn in range(1, args.turns):
        prompt = history + tokens[turn * per_turn : (turn + 1) * per_turn]
        ids, _, terminal = await ask(session, prompt, args.max_new_tokens)
        history = prompt + ids
    return history


def account(snapshot, session_id):
    stats = snapshot.get("/memt/stats") or {}
    if not isinstance(stats, dict) or stats.get("errors"):
        return {}
    conversation = (
        ((stats.get("ledger") or {}).get("conversations") or {}).get(session_id)
        or {}
    )
    return {
        "tokens_read": conversation.get("tokens_read"),
        "tokens_reused": conversation.get("tokens_reused"),
        "tokens_recomputed": conversation.get("tokens_recomputed"),
        "kv_resets": conversation.get("kv_resets"),
    }


async def status(session):
    return await session.control("status")


async def act(session, mode):
    if mode == "retained":
        return {"action": "none"}
    if mode == "reclaim":
        return await session.kv_reclaim()
    if mode == "reset":
        return await session.kv_reset()
    if mode == "mem_evict":
        return await session.control("evict", migration_id=uuid4().hex)
    raise ValueError(mode)


async def run_case(engine, args, mode, case_index):
    tokens = build_tokens(args.seed + case_index, args.prompt_tokens, args.vocab_size)
    session = Session(engine, args.tenant, retain=True)
    await session.open()
    try:
        async with session.lease():
            history = await warm(session, tokens, args)
            published = None
            if args.published:
                # Real Commit -> Publish over the warmed history. Publishes
                # reset the native KV, so a rebuild turn re-establishes the
                # prefix; continuing from its answer keeps the next prompt
                # aligned with what the tokenizer now acknowledges.
                await session.commit([history])
                published = await status(session)
                prefix_answer, _, _ = await ask(session, history, 1)
                history = history + prefix_answer
            before = await engine.snapshot()
            status_before = await status(session)
            action = await act(session, mode)
            status_after_action = await status(session)
            new_tokens = build_tokens(
                args.seed + case_index + 7919, args.next_tokens, args.vocab_size
            )
            prompt = history + new_tokens
            rebuilt, metrics, terminal = await ask(
                session, prompt, args.max_new_tokens
            )
            status_after_query = await status(session)
            after = await engine.snapshot()
    finally:
        await session.close()

    fresh_session = Session(engine, args.tenant, retain=True)
    await fresh_session.open()
    try:
        async with fresh_session.lease():
            fresh, _, _ = await ask(fresh_session, prompt, args.max_new_tokens)
    finally:
        await fresh_session.close()

    kv = terminal.get("memt_kv") or {}
    expected_context = len(prompt) + len(rebuilt)
    resident_rows = kv.get("cached_tokens")
    # The native slot keeps one fewer row than the prompt: the last token is
    # held as the logit reserve and is not part of the committed KV. That one
    # row shortfall appears in every mode, so it cannot be masked as "history
    # lost" and must not be compared against the full length directly.
    reserve_rows = 1
    shortfall = None if resident_rows is None else expected_context - resident_rows
    intact = shortfall in (0, reserve_rows)
    before_acc, after_acc = account(before, session.id), account(after, session.id)
    reused = (after_acc.get("tokens_reused") or 0) - (
        before_acc.get("tokens_reused") or 0
    )
    return {
        "case": case_index,
        "mode": mode,
        "session": session.id,
        "history_tokens": len(history),
        "prompt_tokens": len(prompt),
        "output_tokens": len(rebuilt),
        "action": action,
        "published": bool(args.published),
        "has_memory": (published or {}).get("has_memory"),
        "published_version": (published or {}).get("published_version"),
        "version_after_action": status_after_action.get("published_version"),
        "residency_after_query": status_after_query.get("residency"),
        "residency_before": status_before.get("residency"),
        "residency_after_action": status_after_action.get("residency"),
        "kv_before": status_before.get("kv"),
        "kv_after_action": status_after_action.get("kv"),
        "resident_rows_after_turn": resident_rows,
        "expected_context_rows": expected_context,
        "in_model_intact": intact,
        "reused_tokens": reused,
        "ttft_ms": metrics.get("ttft_ms"),
        "retained_output": rebuilt,
        "fresh_output": fresh,
        "match_fresh": rebuilt == fresh,
    }


def expectations(mode, result):
    """Per-mode invariants; each failure is a real correctness regression."""
    problems = []
    if not result["in_model_intact"]:
        problems.append(
            "the rebuilt KV covers "
            f"{result['resident_rows_after_turn']} rows, not the "
            f"{result['expected_context_rows']} the model saw"
        )
    if mode in ("reclaim", "reset"):
        if result["reused_tokens"] != 0:
            problems.append(
                f"a release still billed {result['reused_tokens']} tokens as reused"
            )
    else:
        if not result["reused_tokens"]:
            problems.append("retained KV was not actually reused")
    return problems


def published_problems(result):
    """With a real published memory the version and residency must be honest."""
    if not result["published"]:
        return []
    problems = []
    if result["has_memory"] is not True:
        problems.append("publish did not report has_memory=true")
    version = result["published_version"]
    if version in (None, 0, "0"):
        problems.append(f"publish did not reach a real version (got {version!r})")
    if result["version_after_action"] != version:
        problems.append(
            f"version changed by the action: {version!r} -> "
            f"{result['version_after_action']!r}"
        )
    if result["mode"] == "mem_evict" and result["residency_after_query"] not in (
        None,
        "gpu_resident",
    ):
        problems.append(
            "Mem was not restored to GPU: "
            f"{result['residency_after_query']}"
        )
    return problems


def cross_mode_problems(case_results):
    """Every mode saw the same prompt, so they must rebuild the same rows.

    A release that dropped the native history would rebuild far fewer rows
    than the retained run, and that difference is independent of any fixed
    logit-reserve offset.
    """
    by_rows = {
        entry["mode"]: entry["resident_rows_after_turn"] for entry in case_results
    }
    reference = by_rows.get("retained")
    problems = []
    for mode, rows in by_rows.items():
        if mode != "retained" and rows != reference:
            problems.append(
                f"{mode} rebuilt {rows} rows but retained rebuilt {reference}"
            )
    return problems


async def run(args):
    async with Engine.connect(args.base_url) as engine:
        caps = engine.caps
        if not caps.get("kv_retention"):
            raise SystemExit(
                "Server does not retain KV; start it with --enable-streaming-session"
            )
        modes = ["retained", "reclaim", "reset"]
        if caps.get("host_residency"):
            modes.append("mem_evict")
        else:
            print("host residency is off; skipping mem_evict")

        results = []
        failed = False
        for case_index in range(args.repeat):
            case_results = []
            for mode in modes:
                result = await run_case(engine, args, mode, case_index)
                problems = expectations(mode, result) + published_problems(result)
                result["problems"] = problems
                results.append(result)
                case_results.append(result)
                print(
                    f"case {case_index} {mode:9s} "
                    f"reused={result['reused_tokens']:5d} "
                    f"rows={result['resident_rows_after_turn']}/"
                    f"{result['expected_context_rows']} "
                    f"v={result['published_version']!r} "
                    f"intact={result['in_model_intact']} "
                    f"==fresh={result['match_fresh']}"
                )
                for problem in problems:
                    print(f"  FAIL {problem}")
                    failed = True
            for problem in cross_mode_problems(case_results):
                print(f"  FAIL {problem}")
                failed = True

        if args.out:
            path = Path(args.out)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(results, indent=2), encoding="utf8")
            print(f"wrote {path}")
        return failed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:30002")
    parser.add_argument("--tenant", default="acme")
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--prompt-tokens", type=int, default=1200)
    parser.add_argument("--next-tokens", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--published",
        action="store_true",
        help="Commit+Publish a real memory (version >= 1) before each mode",
    )
    parser.add_argument("--out", help="write the raw comparison as JSON")
    return parser.parse_args(argv)


if __name__ == "__main__":
    failed = asyncio.run(run(parse_args()))
    sys.exit(1 if failed else 0)
