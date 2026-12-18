"""Drive one fixed Commit->Publish trajectory for the LRU eviction audit.

The workload is deliberately small and ordered, so the audit's decision, victim
and continuation records can be replayed step by step:

1. A commits and publishes a memory, then queries once (its KV is resident);
2. B does the same (newer than A, so a later LRU pick must take A);
3. C, a session that retains nothing, asks for a prompt the pool cannot fit:
   the scheduler is short of KV rows and reclaims the least recently used idle
   session -- A;
4. A returns with its acknowledged history plus a question. The server rebuilt
   the rows, so this is the "real continuation" the audit must verify;
5. B publishes a second version before any further turn of its own, which
   invalidates the rows it was still holding at step 3;
6. B returns, so the audit can tell an expired candidate from one whose rows
   were merely idle.

Every request is logged with an intent id. A 429/409/retry keeps the same
intent, and a planned request that is never sent is logged as such, so the
offline report never looks only at the requests that completed.

Only hashes and lengths of token ids are written, never the ids themselves.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from uuid import uuid4

from client import Engine, Session, check_result, ms, read_stream

ADMISSION_RETRY_SECONDS = 0.05
ADMISSION_TIMEOUT_MS = 300_000
SALT = os.environ.get("MEMT_LRU_AUDIT_SALT", "memt-lru-audit")


def anon(session_id):
    if not session_id:
        return None
    return hashlib.sha256(f"{SALT}:{session_id}".encode()).hexdigest()[:12]


def token_hash(tokens):
    if not tokens:
        return None
    digest = hashlib.sha256(
        ",".join(str(int(token)) for token in tokens).encode()
    ).hexdigest()
    return {"len": len(tokens), "hash": digest[:16]}


def build_tokens(seed, count, vocab):
    rng = random.Random(seed)
    return [rng.randrange(vocab) for _ in range(count)]


class Log:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("w", encoding="utf8")

    def __call__(self, kind, **fields):
        record = {
            "kind": kind,
            "role": "client",
            "ts": round(time.time(), 6),
            "mono_ms": round(time.monotonic() * 1000.0, 3),
            **fields,
        }
        self.stream.write(json.dumps(record, separators=(",", ":")) + "\n")
        self.stream.flush()


async def traced_query(engine, session, intent, ids, limit, log):
    """One semantic query; every transport attempt keeps the same intent."""
    start = ms()
    attempt = 0
    while True:
        attempt += 1
        payload = session.payload(ids, limit=limit)
        rid = payload["rid"]
        sent = ms()
        log(
            "attempt",
            intent=intent,
            session=session.id,
            session_anon=anon(session.id),
            rid=rid,
            attempt=attempt,
            prompt_len=len(ids),
            prompt=token_hash(ids),
            limit=limit,
        )
        async with engine.http.post(engine.url + "/generate", json=payload) as response:
            status = response.status
            if status != 200:
                detail = (await response.text())[:300]
                log(
                    "attempt_rejected",
                    intent=intent,
                    rid=rid,
                    attempt=attempt,
                    status=status,
                    detail=detail,
                )
                if status == 429:
                    if ms() - start > ADMISSION_TIMEOUT_MS:
                        log("timeout", intent=intent, rid=rid, attempt=attempt)
                        raise RuntimeError("Timed out waiting for a GPU slot")
                    await asyncio.sleep(ADMISSION_RETRY_SECONDS)
                    continue
                raise RuntimeError(f"HTTP {status}: {detail}")
            terminal, metrics = await read_stream(response, rid, sent)
        output = list(terminal.get("output_ids") or [])
        log(
            "completed",
            intent=intent,
            rid=rid,
            attempt=attempt,
            status=status,
            session=session.id,
            session_anon=anon(session.id),
            admission_wait_ms=round(sent - start, 3),
            ttft_ms=metrics.get("ttft_ms"),
            output_len=len(output),
            output=token_hash(output),
            prompt_len=len(ids),
            prompt=token_hash(ids),
            cached_tokens=(terminal.get("meta_info") or {}).get("cached_tokens"),
            memt_kv=terminal.get("memt_kv"),
        )
        return output, metrics


async def traced_commit(engine, session, intent, ids, log):
    """Commit then publish; both stages are logged under one intent."""
    transaction = uuid4().hex
    log(
        "commit_plan",
        intent=intent,
        transaction=transaction,
        session=session.id,
        session_anon=anon(session.id),
        prompt_len=len(ids),
        prompt=token_hash(ids),
    )
    await session.control("begin", transaction=transaction)
    payload = session.payload(ids, transaction=transaction)
    rid = payload["rid"]
    attempt = 0
    while True:
        attempt += 1
        log(
            "attempt",
            intent=intent,
            session=session.id,
            session_anon=anon(session.id),
            rid=rid,
            attempt=attempt,
            prompt_len=len(ids),
            prompt=token_hash(ids),
            transaction=transaction,
        )
        async with engine.http.post(engine.url + "/generate", json=payload) as response:
            status = response.status
            if status != 200:
                detail = (await response.text())[:300]
                log(
                    "attempt_rejected",
                    intent=intent,
                    rid=rid,
                    attempt=attempt,
                    status=status,
                    detail=detail,
                )
                if status == 429:
                    await asyncio.sleep(ADMISSION_RETRY_SECONDS)
                    continue
                raise RuntimeError(f"HTTP {status}: {detail}")
            check_result(await response.json(), rid)
        break
    log("commit_done", intent=intent, rid=rid, status=200, transaction=transaction)
    result = await session.control("publish", transaction=transaction)
    log(
        "publish",
        intent=intent,
        transaction=transaction,
        session=session.id,
        session_anon=anon(session.id),
        status=result.get("status"),
        published_version=result.get("published_version"),
        has_memory=result.get("has_memory"),
    )
    return result


async def close_session(session, log):
    """Release the lease first: closing with a stale lease is rejected."""
    if not session.created:
        return
    if session.token:
        try:
            await session._control_settled("release")
        except Exception as error:  # noqa: BLE001
            log(
                "session_release_failed",
                session=session.id,
                session_anon=anon(session.id),
                detail=str(error)[:200],
            )
        session.token = None
    await session.close()


async def run_natural(args, log):
    """Three sessions, publishes at their own pace: no arranged early expiry.

    A and B each commit and publish once, then take one turn. C asks for a
    prompt that does not fit, so the scheduler reclaims whoever is least
    recently used (A). A returns, which rebuilds it. D asks for another prompt
    that does not fit and takes B. B then returns under the same version it
    was evicted from -- nothing published in between. A closes, and B commits
    and publishes its new content afterwards, so at both decisions no kept
    candidate was already dead on version grounds.
    """
    blocks = {
        "a": build_tokens(args.seed + 11, args.seg_tokens, args.vocab),
        "b": build_tokens(args.seed + 23, args.seg_tokens, args.vocab),
        "c": build_tokens(args.seed + 37, args.seg_tokens, args.vocab),
        "d": build_tokens(args.seed + 43, args.seg_tokens, args.vocab),
    }
    questions = {
        "a": build_tokens(args.seed + 101, args.next_tokens, args.vocab),
        "b": build_tokens(args.seed + 211, args.next_tokens, args.vocab),
        "c": build_tokens(args.seed + 307, args.next_tokens, args.vocab),
        "d": build_tokens(args.seed + 311, args.next_tokens, args.vocab),
    }
    tail = build_tokens(args.seed + 401, args.second_tokens, args.vocab)

    async with Engine.connect(args.base_url) as engine:
        caps = engine.caps
        log(
            "caps",
            epoch=caps.get("epoch"),
            kv_retention=caps.get("kv_retention"),
            host_residency=caps.get("host_residency"),
            auto_eviction=caps.get("auto_eviction"),
            base_url=args.base_url,
            shape="natural",
            seg_tokens=args.seg_tokens,
            next_tokens=args.next_tokens,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed,
        )
        if not caps.get("kv_retention"):
            raise SystemExit("Server does not retain KV")

        a = Session(engine, args.tenant, retain=True)
        b = Session(engine, args.tenant, retain=True)
        c = Session(engine, args.tenant, retain=False)
        d = Session(engine, args.tenant, retain=False)
        sessions = (a, b, c, d)
        closed = set()
        results = {}
        try:
            for session in sessions:
                await session.open()
                log(
                    "session_open",
                    session=session.id,
                    session_anon=anon(session.id),
                    retain=session.retain,
                )
                await session.acquire()

            await traced_commit(engine, a, "A-commit-1", blocks["a"], log)
            a_out, _ = await traced_query(
                engine, a, "A-query-1", blocks["a"], args.max_new_tokens, log
            )
            results["A_ctx"] = blocks["a"] + a_out

            await traced_commit(engine, b, "B-commit-1", blocks["b"], log)
            b_out, _ = await traced_query(
                engine, b, "B-query-1", blocks["b"], args.max_new_tokens, log
            )
            results["B_ctx"] = blocks["b"] + b_out

            # First turn that cannot fit: A is the least recently used.
            c_out, c_metrics = await traced_query(
                engine, c, "C-query-1", blocks["c"] + questions["c"],
                args.max_new_tokens, log,
            )
            results["C_out"] = c_out
            log("stage", stage="first_decision", metrics=c_metrics)

            # A comes back at once, as its own next turn would.
            a2_out, a2_metrics = await traced_query(
                engine, a, "A-query-2", results["A_ctx"] + questions["a"],
                args.max_new_tokens, log,
            )
            results["A2_out"] = a2_out
            log("stage", stage="first_victim_returned", metrics=a2_metrics)

            # Second turn that cannot fit: B is now the least recently used.
            d_out, d_metrics = await traced_query(
                engine, d, "D-query-1", blocks["d"] + questions["d"],
                args.max_new_tokens, log,
            )
            results["D_out"] = d_out
            log("stage", stage="second_decision", metrics=d_metrics)

            # B returns under the same version it was evicted from.
            b2_prompt = results["B_ctx"] + questions["b"]
            b2_out, b2_metrics = await traced_query(
                engine, b, "B-query-2", b2_prompt, args.max_new_tokens, log
            )
            results["B2_out"] = b2_out
            log("stage", stage="second_victim_returned", metrics=b2_metrics)

            # A's conversation ends before B gets new content to publish.
            await close_session(a, log)
            log("session_close", session=a.id, session_anon=anon(a.id))
            closed.add(a.id)

            b_ctx2 = results["B_ctx"] + tail
            await traced_commit(engine, b, "B-commit-2", b_ctx2, log)
            results["B_ctx2"] = b_ctx2

            b3_prompt = b_ctx2 + questions["b"]
            b3_out, b3_metrics = await traced_query(
                engine, b, "B-query-3", b3_prompt, args.max_new_tokens, log
            )
            results["B3_out"] = b3_out
            log("stage", stage="post_publish_return", metrics=b3_metrics)

            stats = await engine.snapshot()
            log("stats", stats=stats.get("/memt/stats"))
            results["stats"] = stats.get("/memt/stats")

            log(
                "never_sent",
                intent="B-query-never-sent",
                session=b.id,
                session_anon=anon(b.id),
                reason="planned tail turn withheld by the harness",
            )
            results["ok"] = True
        finally:
            for session in sessions:
                try:
                    if session.id in closed:
                        continue
                    await close_session(session, log)
                    log(
                        "session_close",
                        session=session.id,
                        session_anon=anon(session.id),
                    )
                except Exception as error:  # noqa: BLE001
                    log(
                        "session_close_failed",
                        session=session.id,
                        session_anon=anon(session.id),
                        detail=str(error)[:200],
                    )
            log("run_done", ok=results.get("ok", False))
            log.stream.close()
    return results


async def run(args):
    log = Log(args.out)
    if args.shape == "natural":
        return await run_natural(args, log)
    blocks = {
        "a": build_tokens(args.seed + 11, args.seg_tokens, args.vocab),
        "b": build_tokens(args.seed + 23, args.seg_tokens, args.vocab),
        "c": build_tokens(args.seed + 37, args.seg_tokens, args.vocab),
    }
    questions = {
        "a": build_tokens(args.seed + 101, args.next_tokens, args.vocab),
        "b": build_tokens(args.seed + 211, args.next_tokens, args.vocab),
        "c": build_tokens(args.seed + 307, args.next_tokens, args.vocab),
    }
    second = {
        "b": build_tokens(args.seed + 401, args.second_tokens, args.vocab),
    }

    async with Engine.connect(args.base_url) as engine:
        caps = engine.caps
        log(
            "caps",
            epoch=caps.get("epoch"),
            kv_retention=caps.get("kv_retention"),
            host_residency=caps.get("host_residency"),
            auto_eviction=caps.get("auto_eviction"),
            base_url=args.base_url,
            seg_tokens=args.seg_tokens,
            next_tokens=args.next_tokens,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed,
        )
        if not caps.get("kv_retention"):
            raise SystemExit("Server does not retain KV")

        a = Session(engine, args.tenant, retain=True)
        b = Session(engine, args.tenant, retain=True)
        c = Session(engine, args.tenant, retain=False)
        results = {}
        a_closed = False
        try:
            for session in (a, b, c):
                await session.open()
                log(
                    "session_open",
                    session=session.id,
                    session_anon=anon(session.id),
                    retain=session.retain,
                )
                await session.acquire()

            # 1. A: publish v1, then a turn that leaves its KV resident.
            await traced_commit(engine, a, "A-commit-1", blocks["a"], log)
            a_out, _ = await traced_query(
                engine, a, "A-query-1", blocks["a"], args.max_new_tokens, log
            )
            results["A_ctx"] = blocks["a"] + a_out

            # 2. B: publish v1 and a resident turn, newer than A.
            await traced_commit(engine, b, "B-commit-1", blocks["b"], log)
            b_out, _ = await traced_query(
                engine, b, "B-query-1", blocks["b"], args.max_new_tokens, log
            )
            results["B_ctx"] = blocks["b"] + b_out

            # 3. C asks for a prompt the pool cannot fit: the decision.
            c_prompt = blocks["c"] + questions["c"]
            c_out, c_metrics = await traced_query(
                engine, c, "C-query-1", c_prompt, args.max_new_tokens, log
            )
            results["C_out"] = c_out
            log("stage", stage="decision_done", metrics=c_metrics)

            # 4. A returns with its whole acknowledged history plus a question.
            a_prompt = results["A_ctx"] + questions["a"]
            a2_out, a2_metrics = await traced_query(
                engine, a, "A-query-2", a_prompt, args.max_new_tokens, log
            )
            results["A2_out"] = a2_out
            log("stage", stage="victim_returned", metrics=a2_metrics)

            # The victim's turn is over: closing it keeps the next stage a
            # publish-only comparison instead of a second eviction decision.
            await close_session(a, log)
            log("session_close", session=a.id, session_anon=anon(a.id))
            a_closed = True

            # 5. B publishes a new version before any further turn of its own.
            b_ctx2 = results["B_ctx"] + second["b"]
            await traced_commit(engine, b, "B-commit-2", b_ctx2, log)
            results["B_ctx2"] = b_ctx2

            # 6. B returns under the new version.
            b2_prompt = b_ctx2 + questions["b"]
            b2_out, b2_metrics = await traced_query(
                engine, b, "B-query-2", b2_prompt, args.max_new_tokens, log
            )
            results["B2_out"] = b2_out
            log("stage", stage="alternative_returned", metrics=b2_metrics)

            stats = await engine.snapshot()
            log("stats", stats=stats.get("/memt/stats"))
            results["stats"] = stats.get("/memt/stats")

            # A turn that is planned and never sent: it must not look complete.
            log(
                "never_sent",
                intent="A-query-never-sent",
                session=a.id,
                session_anon=anon(a.id),
                reason="planned tail turn withheld by the harness",
            )
            results["ok"] = True
        finally:
            for session in (a, b, c):
                try:
                    if session is a and a_closed:
                        continue
                    await close_session(session, log)
                    log(
                        "session_close",
                        session=session.id,
                        session_anon=anon(session.id),
                    )
                except Exception as error:  # noqa: BLE001
                    log(
                        "session_close_failed",
                        session=session.id,
                        session_anon=anon(session.id),
                        detail=str(error)[:200],
                    )
            log("run_done", ok=results.get("ok", False))
            log.stream.close()
    return results


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:30006")
    parser.add_argument("--tenant", default="audit")
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--shape",
        default="directed",
        choices=("directed", "natural"),
        help="directed arranges the alternative's publish first; natural does not",
    )
    parser.add_argument("--seg-tokens", type=int, default=700)
    parser.add_argument("--next-tokens", type=int, default=120)
    parser.add_argument("--second-tokens", type=int, default=500)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--vocab", type=int, default=32000)
    parser.add_argument("--seed", type=int, default=17)
    return parser.parse_args(argv)


if __name__ == "__main__":
    outcome = asyncio.run(run(parse_args()))
    summary = {
        key: (
            {"len": len(value), "hash": token_hash(value)["hash"]}
            if isinstance(value, list)
            else value
        )
        for key, value in outcome.items()
        if key != "stats"
    }
    print(json.dumps(summary))
    sys.exit(0 if outcome.get("ok") else 1)
