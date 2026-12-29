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

Only hashes and lengths of token ids are written, never the ids themselves."""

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
from client import Client
Engine = Client.Engine
Session = Client.Session
check_result = Client.check_result
ms = Client.ms
read_stream = Client.read_stream
ADMISSION_RETRY_SECONDS = 0.05
ADMISSION_TIMEOUT_MS = 300_000
SALT = os.environ.get("MEMT_LRU_AUDIT_SALT", "memt-lru-audit")
import subprocess
REPO = Path(__file__).resolve().parents[4]
SWITCHES = (
    "MEMT_KV_PRESSURE_RECLAIM",
    "MEMT_LRU_AUDIT",
    "MEMT_LRU_AUDIT_DIR",
    "MEMT_LRU_AUDIT_SALT",
    "MEMT_SHADOW_KV",
    "MEMT_SLOT_POLICY",
    "MEMT_MAX_HOST_STATE_BYTES",
    "MEMT_AUTO_EVICT",
    "MEMT_AUTO_PREFETCH",
    "MEMT_POLICY",
    "CUDA_VISIBLE_DEVICES",
    "MAX_TOTAL_TOKENS",
    "MAX_RUNNING",
    "MEMT_MAX_SESSIONS",
    "MEMT_MIN_KV_TOKENS",
)
from datetime import datetime, timezone


class LruAudit:
    Client = Client
    Engine = Engine
    Path = Path
    Session = Session
    argparse = argparse
    asyncio = asyncio
    check_result = check_result
    hashlib = hashlib
    json = json
    ms = ms
    os = os
    random = random
    read_stream = read_stream
    sys = sys
    time = time
    uuid4 = uuid4
    ADMISSION_RETRY_SECONDS = ADMISSION_RETRY_SECONDS
    ADMISSION_TIMEOUT_MS = ADMISSION_TIMEOUT_MS
    SALT = SALT
    subprocess = subprocess
    REPO = REPO
    SWITCHES = SWITCHES
    datetime = datetime
    timezone = timezone

    class Log:
        def __init__(self, path):
            self.path = LruAuditTrace.Path(path)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.stream = self.path.open("w", encoding="utf8")

        def __call__(self, kind, **fields):
            record = {
                "kind": kind,
                "role": "client",
                "ts": round(LruAuditTrace.time.time(), 6),
                "mono_ms": round(LruAuditTrace.time.monotonic() * 1000.0, 3),
                **fields,
            }
            self.stream.write(LruAuditTrace.json.dumps(record, separators=(",", ":")) + "\n")
            self.stream.flush()

    def trace_anon(session_id):
        if not session_id:
            return None
        return LruAudit.hashlib.sha256(f"{LruAudit.SALT}:{session_id}".encode()).hexdigest()[:12]

    def trace_token_hash(tokens):
        if not tokens:
            return None
        digest = LruAudit.hashlib.sha256(
            ",".join(str(int(token)) for token in tokens).encode()
        ).hexdigest()
        return {"len": len(tokens), "hash": digest[:16]}

    def trace_build_tokens(seed, count, vocab):
        rng = LruAudit.random.Random(seed)
        return [rng.randrange(vocab) for _ in range(count)]

    async def trace_traced_query(engine, session, intent, ids, limit, log):
        """One semantic query; every transport attempt keeps the same intent."""
        start = LruAudit.ms()
        attempt = 0
        while True:
            attempt += 1
            payload = session.payload(ids, limit=limit)
            rid = payload["rid"]
            sent = LruAudit.ms()
            log(
                "attempt",
                intent=intent,
                session=session.id,
                session_anon=LruAudit.trace_anon(session.id),
                rid=rid,
                attempt=attempt,
                prompt_len=len(ids),
                prompt=LruAudit.trace_token_hash(ids),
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
                        if LruAudit.ms() - start > LruAudit.ADMISSION_TIMEOUT_MS:
                            log("timeout", intent=intent, rid=rid, attempt=attempt)
                            raise RuntimeError("Timed out waiting for a GPU slot")
                        await LruAudit.asyncio.sleep(LruAudit.ADMISSION_RETRY_SECONDS)
                        continue
                    raise RuntimeError(f"HTTP {status}: {detail}")
                terminal, metrics = await LruAudit.read_stream(response, rid, sent)
            output = list(terminal.get("output_ids") or [])
            log(
                "completed",
                intent=intent,
                rid=rid,
                attempt=attempt,
                status=status,
                session=session.id,
                session_anon=LruAudit.trace_anon(session.id),
                admission_wait_ms=round(sent - start, 3),
                ttft_ms=metrics.get("ttft_ms"),
                output_len=len(output),
                output=LruAudit.trace_token_hash(output),
                prompt_len=len(ids),
                prompt=LruAudit.trace_token_hash(ids),
                cached_tokens=(terminal.get("meta_info") or {}).get("cached_tokens"),
                memt_kv=terminal.get("memt_kv"),
            )
            return output, metrics

    async def trace_traced_commit(engine, session, intent, ids, log):
        """Commit then publish; both stages are logged under one intent."""
        transaction = LruAudit.uuid4().hex
        log(
            "commit_plan",
            intent=intent,
            transaction=transaction,
            session=session.id,
            session_anon=LruAudit.trace_anon(session.id),
            prompt_len=len(ids),
            prompt=LruAudit.trace_token_hash(ids),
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
                session_anon=LruAudit.trace_anon(session.id),
                rid=rid,
                attempt=attempt,
                prompt_len=len(ids),
                prompt=LruAudit.trace_token_hash(ids),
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
                        await LruAudit.asyncio.sleep(LruAudit.ADMISSION_RETRY_SECONDS)
                        continue
                    raise RuntimeError(f"HTTP {status}: {detail}")
                LruAudit.check_result(await response.json(), rid)
            break
        log("commit_done", intent=intent, rid=rid, status=200, transaction=transaction)
        result = await session.control("publish", transaction=transaction)
        log(
            "publish",
            intent=intent,
            transaction=transaction,
            session=session.id,
            session_anon=LruAudit.trace_anon(session.id),
            status=result.get("status"),
            published_version=result.get("published_version"),
            has_memory=result.get("has_memory"),
        )
        return result

    async def trace_close_session(session, log):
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
                    session_anon=LruAudit.trace_anon(session.id),
                    detail=str(error)[:200],
                )
            session.token = None
        await session.close()

    async def trace_run_natural(args, log):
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
            "a": LruAudit.trace_build_tokens(args.seed + 11, args.seg_tokens, args.vocab),
            "b": LruAudit.trace_build_tokens(args.seed + 23, args.seg_tokens, args.vocab),
            "c": LruAudit.trace_build_tokens(args.seed + 37, args.seg_tokens, args.vocab),
            "d": LruAudit.trace_build_tokens(args.seed + 43, args.seg_tokens, args.vocab),
        }
        questions = {
            "a": LruAudit.trace_build_tokens(args.seed + 101, args.next_tokens, args.vocab),
            "b": LruAudit.trace_build_tokens(args.seed + 211, args.next_tokens, args.vocab),
            "c": LruAudit.trace_build_tokens(args.seed + 307, args.next_tokens, args.vocab),
            "d": LruAudit.trace_build_tokens(args.seed + 311, args.next_tokens, args.vocab),
        }
        tail = LruAudit.trace_build_tokens(args.seed + 401, args.second_tokens, args.vocab)

        async with LruAudit.Engine.connect(args.base_url) as engine:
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

            a = LruAudit.Session(engine, args.tenant, retain=True)
            b = LruAudit.Session(engine, args.tenant, retain=True)
            c = LruAudit.Session(engine, args.tenant, retain=False)
            d = LruAudit.Session(engine, args.tenant, retain=False)
            sessions = (a, b, c, d)
            closed = set()
            results = {}
            try:
                for session in sessions:
                    await session.open()
                    log(
                        "session_open",
                        session=session.id,
                        session_anon=LruAudit.trace_anon(session.id),
                        retain=session.retain,
                    )
                    await session.acquire()

                await LruAudit.trace_traced_commit(engine, a, "A-commit-1", blocks["a"], log)
                a_out, _ = await LruAudit.trace_traced_query(
                    engine, a, "A-query-1", blocks["a"], args.max_new_tokens, log
                )
                results["A_ctx"] = blocks["a"] + a_out

                await LruAudit.trace_traced_commit(engine, b, "B-commit-1", blocks["b"], log)
                b_out, _ = await LruAudit.trace_traced_query(
                    engine, b, "B-query-1", blocks["b"], args.max_new_tokens, log
                )
                results["B_ctx"] = blocks["b"] + b_out

                # First turn that cannot fit: A is the least recently used.
                c_out, c_metrics = await LruAudit.trace_traced_query(
                    engine, c, "C-query-1", blocks["c"] + questions["c"],
                    args.max_new_tokens, log,
                )
                results["C_out"] = c_out
                log("stage", stage="first_decision", metrics=c_metrics)

                # A comes back at once, as its own next turn would.
                a2_out, a2_metrics = await LruAudit.trace_traced_query(
                    engine, a, "A-query-2", results["A_ctx"] + questions["a"],
                    args.max_new_tokens, log,
                )
                results["A2_out"] = a2_out
                log("stage", stage="first_victim_returned", metrics=a2_metrics)

                # Second turn that cannot fit: B is now the least recently used.
                d_out, d_metrics = await LruAudit.trace_traced_query(
                    engine, d, "D-query-1", blocks["d"] + questions["d"],
                    args.max_new_tokens, log,
                )
                results["D_out"] = d_out
                log("stage", stage="second_decision", metrics=d_metrics)

                # B returns under the same version it was evicted from.
                b2_prompt = results["B_ctx"] + questions["b"]
                b2_out, b2_metrics = await LruAudit.trace_traced_query(
                    engine, b, "B-query-2", b2_prompt, args.max_new_tokens, log
                )
                results["B2_out"] = b2_out
                log("stage", stage="second_victim_returned", metrics=b2_metrics)

                # A's conversation ends before B gets new content to publish.
                await LruAudit.trace_close_session(a, log)
                log("session_close", session=a.id, session_anon=LruAudit.trace_anon(a.id))
                closed.add(a.id)

                b_ctx2 = results["B_ctx"] + tail
                await LruAudit.trace_traced_commit(engine, b, "B-commit-2", b_ctx2, log)
                results["B_ctx2"] = b_ctx2

                b3_prompt = b_ctx2 + questions["b"]
                b3_out, b3_metrics = await LruAudit.trace_traced_query(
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
                    session_anon=LruAudit.trace_anon(b.id),
                    reason="planned tail turn withheld by the harness",
                )
                results["ok"] = True
            finally:
                for session in sessions:
                    try:
                        if session.id in closed:
                            continue
                        await LruAudit.trace_close_session(session, log)
                        log(
                            "session_close",
                            session=session.id,
                            session_anon=LruAudit.trace_anon(session.id),
                        )
                    except Exception as error:  # noqa: BLE001
                        log(
                            "session_close_failed",
                            session=session.id,
                            session_anon=LruAudit.trace_anon(session.id),
                            detail=str(error)[:200],
                        )
                log("run_done", ok=results.get("ok", False))
                log.stream.close()
        return results

    async def trace_run(args):
        log = LruAudit.Log(args.out)
        if args.shape == "natural":
            return await LruAudit.trace_run_natural(args, log)
        blocks = {
            "a": LruAudit.trace_build_tokens(args.seed + 11, args.seg_tokens, args.vocab),
            "b": LruAudit.trace_build_tokens(args.seed + 23, args.seg_tokens, args.vocab),
            "c": LruAudit.trace_build_tokens(args.seed + 37, args.seg_tokens, args.vocab),
        }
        questions = {
            "a": LruAudit.trace_build_tokens(args.seed + 101, args.next_tokens, args.vocab),
            "b": LruAudit.trace_build_tokens(args.seed + 211, args.next_tokens, args.vocab),
            "c": LruAudit.trace_build_tokens(args.seed + 307, args.next_tokens, args.vocab),
        }
        second = {
            "b": LruAudit.trace_build_tokens(args.seed + 401, args.second_tokens, args.vocab),
        }

        async with LruAudit.Engine.connect(args.base_url) as engine:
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

            a = LruAudit.Session(engine, args.tenant, retain=True)
            b = LruAudit.Session(engine, args.tenant, retain=True)
            c = LruAudit.Session(engine, args.tenant, retain=False)
            results = {}
            a_closed = False
            try:
                for session in (a, b, c):
                    await session.open()
                    log(
                        "session_open",
                        session=session.id,
                        session_anon=LruAudit.trace_anon(session.id),
                        retain=session.retain,
                    )
                    await session.acquire()

                # 1. A: publish v1, then a turn that leaves its KV resident.
                await LruAudit.trace_traced_commit(engine, a, "A-commit-1", blocks["a"], log)
                a_out, _ = await LruAudit.trace_traced_query(
                    engine, a, "A-query-1", blocks["a"], args.max_new_tokens, log
                )
                results["A_ctx"] = blocks["a"] + a_out

                # 2. B: publish v1 and a resident turn, newer than A.
                await LruAudit.trace_traced_commit(engine, b, "B-commit-1", blocks["b"], log)
                b_out, _ = await LruAudit.trace_traced_query(
                    engine, b, "B-query-1", blocks["b"], args.max_new_tokens, log
                )
                results["B_ctx"] = blocks["b"] + b_out

                # 3. C asks for a prompt the pool cannot fit: the decision.
                c_prompt = blocks["c"] + questions["c"]
                c_out, c_metrics = await LruAudit.trace_traced_query(
                    engine, c, "C-query-1", c_prompt, args.max_new_tokens, log
                )
                results["C_out"] = c_out
                log("stage", stage="decision_done", metrics=c_metrics)

                # 4. A returns with its whole acknowledged history plus a question.
                a_prompt = results["A_ctx"] + questions["a"]
                a2_out, a2_metrics = await LruAudit.trace_traced_query(
                    engine, a, "A-query-2", a_prompt, args.max_new_tokens, log
                )
                results["A2_out"] = a2_out
                log("stage", stage="victim_returned", metrics=a2_metrics)

                # The victim's turn is over: closing it keeps the next stage a
                # publish-only comparison instead of a second eviction decision.
                await LruAudit.trace_close_session(a, log)
                log("session_close", session=a.id, session_anon=LruAudit.trace_anon(a.id))
                a_closed = True

                # 5. B publishes a new version before any further turn of its own.
                b_ctx2 = results["B_ctx"] + second["b"]
                await LruAudit.trace_traced_commit(engine, b, "B-commit-2", b_ctx2, log)
                results["B_ctx2"] = b_ctx2

                # 6. B returns under the new version.
                b2_prompt = b_ctx2 + questions["b"]
                b2_out, b2_metrics = await LruAudit.trace_traced_query(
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
                    session_anon=LruAudit.trace_anon(a.id),
                    reason="planned tail turn withheld by the harness",
                )
                results["ok"] = True
            finally:
                for session in (a, b, c):
                    try:
                        if session is a and a_closed:
                            continue
                        await LruAudit.trace_close_session(session, log)
                        log(
                            "session_close",
                            session=session.id,
                            session_anon=LruAudit.trace_anon(session.id),
                        )
                    except Exception as error:  # noqa: BLE001
                        log(
                            "session_close_failed",
                            session=session.id,
                            session_anon=LruAudit.trace_anon(session.id),
                            detail=str(error)[:200],
                        )
                log("run_done", ok=results.get("ok", False))
                log.stream.close()
        return results

    def trace_parse_args(argv=None):
        parser = LruAudit.argparse.ArgumentParser(description=__doc__)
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

    def meta_gpu_name(index):
        try:
            out = LruAudit.subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name",
                    "--format=csv,noheader",
                ],
                capture_output=True,
                text=True,
                timeout=20,
            ).stdout
        except (OSError, LruAudit.subprocess.SubprocessError):
            return None
        for line in out.splitlines():
            parts = [item.strip() for item in line.split(",")]
            if parts and parts[0] == str(index) and len(parts) > 1:
                return parts[1]
        return None

    def meta_observed_rows(client_log):
        """Largest resident row count any slot reported, as the pool's real size."""
        best = None
        path = LruAudit.Path(client_log)
        if not path.is_file():
            return None
        for line in path.read_text(encoding="utf8").splitlines():
            try:
                record = LruAudit.json.loads(line)
            except ValueError:
                continue
            rows = (record.get("memt_kv") or {}).get("cached_tokens")
            if isinstance(rows, int) and (best is None or rows > best):
                best = rows
        return best

    def meta_main(argv=None):
        parser = LruAudit.argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--run-dir", required=True)
        parser.add_argument("--port", type=int, required=True)
        parser.add_argument("--gpu", type=int, required=True)
        parser.add_argument("--model", required=True)
        parser.add_argument("--seed", type=int, default=17)
        parser.add_argument("--seg-tokens", type=int, default=700)
        parser.add_argument("--next-tokens", type=int, default=120)
        parser.add_argument("--max-new-tokens", type=int, default=8)
        parser.add_argument("--tag", default="on")
        parser.add_argument("--shape", default="directed")
        args = parser.parse_args(argv)

        run_dir = LruAudit.Path(args.run_dir)
        raw = run_dir / "raw"
        manifest_path = LruAudit.REPO / "memt-sglang" / "manifest.json"
        overlay_count = None
        if manifest_path.is_file():
            overlay_count = LruAudit.json.loads(manifest_path.read_text(encoding="utf8")).get(
                "file_count"
            )
        meta = {
            "run_id": run_dir.name,
            "tag": args.tag,
            "shape": args.shape,
            "sglang_version": "0.5.16",
            "target_tree": str(LruAudit.REPO / "1211" / "sglang-0.5.16"),
            "overlay_file_count": overlay_count,
            "gpu_index": args.gpu,
            "gpu_name": LruAudit.meta_gpu_name(args.gpu),
            "tp_size": int(LruAudit.os.environ.get("TP_SIZE", "1")),
            "model": args.model,
            "max_total_tokens": int(LruAudit.os.environ.get("MAX_TOTAL_TOKENS", "0")) or None,
            "max_running": int(LruAudit.os.environ.get("MAX_RUNNING", "0")) or None,
            "max_prefill_tokens": int(LruAudit.os.environ.get("PREFILL_TOKENS", "0")) or None,
            "memt_runtime": {
                "max_sessions_per_rank": LruAudit.os.environ.get("MEMT_MAX_SESSIONS"),
                "max_inflight_commits_per_rank": LruAudit.os.environ.get(
                    "MEMT_MAX_INFLIGHT_COMMITS"
                ),
                "min_kv_tokens": LruAudit.os.environ.get("MEMT_MIN_KV_TOKENS"),
            },
            "observed_slot_rows": LruAudit.meta_observed_rows(raw / "client.jsonl"),
            "env": {name: LruAudit.os.environ.get(name) for name in LruAudit.SWITCHES},
            "seed": args.seed,
            "seg_tokens": args.seg_tokens,
            "next_tokens": args.next_tokens,
            "max_new_tokens": args.max_new_tokens,
            "reproduce": [
                "RUN_DIR=%s TAG=%s GPU=%s PORT=%s SHAPE=%s bash %s"
                % (
                    run_dir,
                    args.tag,
                    args.gpu,
                    args.port,
                    args.shape,
                    LruAudit.REPO / "memt-sglang/memledger_lab/bench/scripts/run_lru_audit.sh",
                ),
                "%s %s --run %s"
                % (
                    LruAudit.REPO / ".venvs/memtsglang/bin/python",
                    LruAudit.REPO / "memt-sglang/memledger_lab/bench/python/lru_audit.py",
                    run_dir,
                ),
            ],
            "files": {
                "worker": str(raw / "worker.jsonl"),
                "tokenizer": str(raw / "tokenizer.jsonl"),
                "client": str(raw / "client.jsonl"),
                "server_log": str(raw / "server.log"),
            },
        }
        (raw / "run_meta.json").write_text(
            LruAudit.json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )
        print(LruAudit.json.dumps({"wrote": str(raw / "run_meta.json"), "tag": args.tag}))
        return 0

    class Run:
        def __init__(self, root):
            self.root = LruAuditReport.Path(root)
            self.raw = self.root / "raw"
            self.worker = LruAuditReport.by_time(LruAuditReport.load(self.raw / "worker.jsonl"))
            self.tokenizer = LruAuditReport.by_time(LruAuditReport.load(self.raw / "tokenizer.jsonl"))
            self.client = LruAuditReport.by_time(LruAuditReport.load(self.raw / "client.jsonl"))
            self.meta = {}
            meta_path = self.raw / "run_meta.json"
            if meta_path.is_file():
                self.meta = LruAuditReport.json.loads(meta_path.read_text(encoding="utf8"))

            self.forward = [r for r in self.worker if r.get("kind") == "forward"]
            self.decisions = [r for r in self.worker if r.get("kind") == "decision"]
            self.lifecycle = [r for r in self.worker if r.get("kind") == "lifecycle"]

            # client rid -> intent, and internal rid -> intent, for every join below
            self.client_intent = {}
            self.internal_intent = {}
            for record in self.client:
                rid, intent = record.get("rid"), record.get("intent")
                if rid and intent:
                    self.client_intent[rid] = intent
            for record in self.tokenizer:
                intent = self.client_intent.get(record.get("client_rid"))
                if intent and record.get("internal_rid"):
                    self.internal_intent[record["internal_rid"]] = intent

        def intent_of(self, record):
            rid = record.get("rid")
            if rid in self.internal_intent:
                return self.internal_intent[rid]
            if rid in self.client_intent:
                return self.client_intent[rid]
            return record.get("intent")

    def report_sha256_file(path):
        if not path or not LruAudit.Path(path).is_file():
            return None
        digest = LruAudit.hashlib.sha256()
        with open(path, "rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
        return digest.hexdigest()

    def report_load(path):
        records = []
        path = LruAudit.Path(path)
        if not path.is_file():
            return records
        for line in path.read_text(encoding="utf8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                records.append(LruAudit.json.loads(line))
            except ValueError:
                continue
        return records

    def report_by_time(records):
        return sorted(records, key=lambda item: item.get("mono_ms") or 0.0)

    def report_lifecycle_stream(run):
        """One merged, time-ordered stream of what happened to each session."""
        out = []
        for record in run.client:
            kind = record.get("kind")
            if kind in {"caps", "stats", "stage"}:
                continue
            entry = {
                "event": kind,
                "source": "client",
                "ts": record.get("ts"),
                "mono_ms": record.get("mono_ms"),
                "session": record.get("session_anon") or record.get("session"),
                "intent": record.get("intent"),
                "rid": record.get("rid"),
            }
            for key in (
                "status",
                "attempt",
                "detail",
                "reason",
                "prompt_len",
                "output_len",
                "output",
                "prompt",
                "ttft_ms",
                "cached_tokens",
                "published_version",
                "has_memory",
                "memt_kv",
                "transaction",
                "retain",
                "admission_wait_ms",
            ):
                if key in record:
                    entry[key] = record[key]
            out.append(entry)
        for record in run.tokenizer:
            out.append(
                {
                    "event": "prepare",
                    "source": "tokenizer",
                    "ts": record.get("ts"),
                    "mono_ms": record.get("mono_ms"),
                    "session": record.get("session"),
                    "instance": record.get("instance"),
                    "intent": run.client_intent.get(record.get("client_rid")),
                    "client_rid": record.get("client_rid"),
                    "internal_rid": record.get("internal_rid"),
                    "operation": record.get("operation"),
                    "read_mode": record.get("read_mode"),
                    "retain_kv": record.get("retain_kv"),
                    "input_len": record.get("input_len"),
                    "context_len": record.get("context_len"),
                    "forwarded_len": record.get("forwarded_len"),
                }
            )
        for record in run.forward:
            out.append(
                {
                    "event": "forward",
                    "source": "worker",
                    "ts": record.get("ts"),
                    "mono_ms": record.get("mono_ms"),
                    "session": record.get("session"),
                    "instance": record.get("instance"),
                    "intent": run.intent_of(record),
                    "rid": record.get("rid"),
                    "read_mode": record.get("read_mode"),
                    "published_version": record.get("published_version"),
                    "slot_version": record.get("slot_version"),
                    "kv_slot": record.get("kv_slot"),
                    "prompt_len": record.get("prompt_len"),
                    "physical_hit": record.get("physical_hit"),
                    "prefill_tokens": record.get("prefill_tokens"),
                    "source_detail": record.get("source"),
                    "hit_prefix": record.get("hit_prefix"),
                    "reclaim": record.get("reclaim"),
                    "reclaim_verified_len": record.get("reclaim_verified_len"),
                }
            )
        for record in run.lifecycle:
            if record.get("action") == "close" and record.get("published_version") is None:
                # The close path can forget a session twice; keep the first record,
                # which still carries the version the session ended with.
                if any(
                    item.get("event") == "close"
                    and item.get("session") == record.get("session")
                    and item.get("mono_ms") is not None
                    and (record.get("mono_ms") or 0.0) - (item.get("mono_ms") or 0.0) < 5.0
                    for item in out
                    if item.get("source") == "worker"
                ):
                    continue
            out.append(
                {
                    "event": record.get("action"),
                    "source": "worker",
                    "ts": record.get("ts"),
                    "mono_ms": record.get("mono_ms"),
                    "session": record.get("session"),
                    "instance": record.get("instance"),
                    "read_mode": record.get("read_mode"),
                    "old_version": record.get("old_version"),
                    "new_version": record.get("new_version"),
                    "published_version": record.get("published_version"),
                    "memory_version": record.get("memory_version"),
                    "slot_present": record.get("slot_present"),
                    "slot_version": record.get("slot_version"),
                    "slot_cover": record.get("slot_cover"),
                    "source_detail": record.get("source"),
                    "released_rows": record.get("released_rows"),
                    "cloned": record.get("cloned"),
                }
            )
        return LruAudit.report_by_time(out)

    def report_eviction_records(run):
        out = []
        for decision in run.decisions:
            releases = decision.get("releases") or []
            victim = next((item for item in releases if item.get("victim")), None)
            trigger = decision.get("trigger") or {}
            gap = decision.get("gap") or {}
            out.append(
                {
                    "decision_id": decision.get("decision_id"),
                    "ts": decision.get("ts"),
                    "mono_ms": decision.get("mono_ms"),
                    "sched_step": decision.get("sched_step"),
                    "trigger": {
                        **trigger,
                        "intent": run.intent_of(trigger),
                    },
                    "resource_short": gap.get("resource"),
                    "shortfall": gap.get("shortfall"),
                    "needed": gap.get("needed"),
                    "available": gap.get("available"),
                    "gap": gap,
                    "alloc_before": decision.get("alloc_before"),
                    "alloc_after": decision.get("alloc_after"),
                    "candidates": decision.get("candidates"),
                    "candidate_total": decision.get("candidate_total"),
                    "candidates_truncated": decision.get("candidates_truncated"),
                    "victim": victim,
                    "releases": releases,
                    "retry_ok": decision.get("retry_ok"),
                    "trigger_admitted": decision.get("trigger_admitted"),
                    "reclaimed": decision.get("reclaimed"),
                    "admitted_rids": decision.get("admitted_rids"),
                }
            )
        return out

    def report_first_after(records, session, when, predicate=None):
        for record in records:
            if record.get("session") != session:
                continue
            if (record.get("mono_ms") or 0.0) <= when:
                continue
            if predicate is not None and not predicate(record):
                continue
            return record
        return None

    def report_analyse(run, evictions):
        forwards = run.forward
        publishes = [r for r in run.lifecycle if r.get("action") == "publish"]
        resets = [
            r
            for r in run.lifecycle
            if r.get("action") in {"reset", "kv_reset", "memory_read", "kv_reclaim"}
        ]
        closes = [r for r in run.lifecycle if r.get("action") == "close"]
        # Every point where rows actually left a session: an LRU victim release or
        # an explicit reclaim. A later publish only invalidates rows that are still
        # there; if the alternative lost them earlier, the publish proves nothing.
        released_at = []
        for item in evictions:
            released_victim = item.get("victim")
            if released_victim:
                released_at.append(
                    (released_victim["session"], item.get("mono_ms") or 0.0)
                )
        for record in run.lifecycle:
            if record.get("action") == "kv_reclaim":
                released_at.append((record.get("session"), record.get("mono_ms") or 0.0))

        buckets = {
            "a_verified": [],
            "invalidated_by_publish": [],
            "invalidated_by_reset_close": [],
            "no_return_observed": [],
            "unknown_prefix": [],
            "victim_without_prefix": [],
            "no_victim": [],
        }
        examples = []
        for eviction in evictions:
            victim = eviction.get("victim")
            decision_id = eviction.get("decision_id")
            when = eviction.get("mono_ms") or 0.0
            if victim is None:
                buckets["no_victim"].append(eviction)
                continue
            prefix = victim.get("prefix") or {}
            cover = prefix.get("cover")
            verified = LruAudit.report_first_after(
                forwards,
                victim["session"],
                when,
                lambda record, d=decision_id: (
                    (record.get("reclaim") or {}).get("decision_id") == d
                    and record.get("reclaim_verified_len") == cover
                    and record.get("slot_cleared_by_reclaim")
                ),
            )
            if verified is not None:
                buckets["a_verified"].append((eviction, verified))
            elif not prefix:
                buckets["victim_without_prefix"].append(eviction)
                continue
            else:
                unknown = LruAudit.report_first_after(
                    forwards,
                    victim["session"],
                    when,
                    lambda record, d=decision_id: (
                        (record.get("reclaim") or {}).get("decision_id") == d
                    ),
                )
                publish = LruAudit.report_first_after(publishes, victim["session"], when)
                reset = LruAudit.report_first_after(resets, victim["session"], when)
                close = LruAudit.report_first_after(closes, victim["session"], when)
                invalidations = [
                    item for item in (publish, reset, close) if item is not None
                ]
                first_invalidation = min(
                    invalidations, key=lambda item: item.get("mono_ms") or 0.0
                ) if invalidations else None
                if unknown is not None and (
                    first_invalidation is None
                    or (unknown.get("mono_ms") or 0.0)
                    < (first_invalidation.get("mono_ms") or 0.0)
                ):
                    buckets["unknown_prefix"].append(eviction)
                    continue
                if first_invalidation is reset or first_invalidation is close:
                    buckets["invalidated_by_reset_close"].append(eviction)
                    continue
                if first_invalidation is publish:
                    buckets["invalidated_by_publish"].append(eviction)
                    continue
                buckets["no_return_observed"].append(eviction)
                continue

            # -- the alternative candidate, kept at decision time ----------------
            gap = eviction.get("shortfall")
            required = victim.get("released_rows") or 0
            if isinstance(gap, int) and gap > 0:
                required = min(gap, required) if required else gap
            candidates = eviction.get("candidates") or []
            alternative = None
            for candidate in candidates:
                if candidate.get("session") == victim["session"]:
                    continue
                if not candidate.get("lru_candidate"):
                    continue
                if candidate.get("excluded") is not None:
                    continue
                if (candidate.get("reclaimable_rows") or 0) < required:
                    continue
                alternative = candidate
                break
            record = {
                "decision_id": decision_id,
                "victim": {
                    "session": victim["session"],
                    "instance": victim.get("instance"),
                    "released_rows": victim.get("released_rows"),
                    "kv_rows_delta": victim.get("kv_rows_delta"),
                    "version": victim.get("version_at_release"),
                    "slot_version": victim.get("slot_version"),
                    "kv_slot": victim.get("kv_slot"),
                    "cover": cover,
                    "prefix_hash": prefix.get("hash"),
                },
                "return": {
                    "intent": run.intent_of(verified),
                    "rid": verified.get("rid"),
                    "physical_hit": verified.get("physical_hit"),
                    "prefill_tokens": verified.get("prefill_tokens"),
                    "reclaim_verified_len": verified.get("reclaim_verified_len"),
                },
                "shortfall": eviction.get("shortfall"),
                "required_rows": required,
                "alternative": alternative,
            }
            if alternative is None:
                record["alternative_rejected"] = "no_safe_candidate_covering_the_gap"
                examples.append(record)
                continue
            publish = LruAudit.report_first_after(
                publishes,
                alternative["session"],
                when,
                lambda item, version=alternative.get("mem_version"): (
                    item.get("old_version") == version
                ),
            )
            if publish is None:
                record["alternative_rejected"] = "no_publish_before_next_use"
                examples.append(record)
                continue
            lost_rows = [
                moment
                for session, moment in released_at
                if session == alternative["session"]
                and when < moment < (publish.get("mono_ms") or 0.0)
            ]
            if lost_rows:
                record["alternative_rejected"] = "alternative_rows_released_before_publish"
                record["alternative_released_at"] = min(lost_rows)
                examples.append(record)
                continue
            reused_before = LruAudit.report_first_after(
                forwards,
                alternative["session"],
                when,
                lambda item, version=alternative.get("mem_version"): (
                    (item.get("physical_hit") or 0) > 0
                    and item.get("slot_version") == version
                ),
            )
            if reused_before is not None and (
                (reused_before.get("mono_ms") or 0.0) < (publish.get("mono_ms") or 0.0)
            ):
                record["alternative_rejected"] = "old_rows_were_read_before_publish"
                examples.append(record)
                continue
            after_publish = LruAudit.report_first_after(
                forwards, alternative["session"], publish.get("mono_ms") or 0.0
            )
            if after_publish is None:
                record["alternative_rejected"] = "alternative_never_returned"
                examples.append(record)
                continue
            record["alternative_return"] = {
                "intent": run.intent_of(after_publish),
                "rid": after_publish.get("rid"),
                "published_version": after_publish.get("published_version"),
                "slot_version": after_publish.get("slot_version"),
                "physical_hit": after_publish.get("physical_hit"),
            }
            record["publish"] = {
                "mono_ms": publish.get("mono_ms"),
                "old_version": publish.get("old_version"),
                "new_version": publish.get("new_version"),
            }
            record["high_confidence"] = True
            record["dedupe_key"] = [
                record["return"]["intent"] or victim["session"],
                record["victim"]["version"],
                f"0:{cover}",
            ]
            record["local_avoidable_tokens"] = max(
                0,
                min(
                    cover or 0,
                    victim.get("released_rows") or 0,
                    alternative.get("reclaimable_rows") or 0,
                )
                - (verified.get("physical_hit") or 0),
            )
            examples.append(record)

        confirmed = [item for item in examples if item.get("high_confidence")]
        deduped = {}
        for item in confirmed:
            deduped[tuple(item["dedupe_key"])] = item
        local_tokens = sum(item["local_avoidable_tokens"] for item in deduped.values())

        return {
            "buckets": buckets,
            "candidate_examples": examples,
            "confirmed": list(deduped.values()),
            "local_avoidable_tokens": local_tokens,
        }

    def report_summarise(run, evictions, analysis):
        intents = set()
        completed = set()
        timeouts = set()
        never_sent = set()
        for record in run.client:
            intent = record.get("intent")
            kind = record.get("kind")
            if intent:
                intents.add(intent)
            if kind == "completed":
                completed.add(intent)
            elif kind == "timeout":
                timeouts.add(intent)
            elif kind == "never_sent":
                never_sent.add(intent)
        for record in run.client:
            if record.get("kind") == "publish" and record.get("status") == "published":
                completed.add(record.get("intent"))

        decisions = len(evictions)
        reclaimed_admitted = sum(
            1 for item in evictions if item.get("reclaimed") and item.get("trigger_admitted")
        )
        buckets = analysis["buckets"]
        decidable = len(buckets["a_verified"]) + len(buckets["invalidated_by_publish"]) + len(
            buckets["invalidated_by_reset_close"]
        )
        unknown = len(buckets["unknown_prefix"]) + len(buckets["victim_without_prefix"])
        truncated = sum(
            1 for item in evictions if item.get("candidates_truncated")
        )
        confirmed = analysis["confirmed"]
        unpublished_victims = [
            {
                "decision_id": item.get("decision_id"),
                "victim": (item.get("victim") or {}).get("session"),
                "cover": (item.get("victim") or {}).get("cover"),
            }
            for item in buckets["invalidated_by_publish"]
        ]
        reset_close_victims = [
            {
                "decision_id": item.get("decision_id"),
                "victim": (item.get("victim") or {}).get("session"),
            }
            for item in buckets["invalidated_by_reset_close"]
        ]
        no_return = [
            {
                "decision_id": item.get("decision_id"),
                "victim": (item.get("victim") or {}).get("session"),
                "released_rows": (item.get("victim") or {}).get("released_rows"),
            }
            for item in buckets["no_return_observed"]
        ]
        real_publish = any(
            (record.get("new_version") or 0) >= 1
            for record in run.lifecycle
            if record.get("action") in {"publish", "publish_echo"}
        )
        conversations = LruAudit.report_ledger_conversations(run)
        names = LruAudit.report_raw_sessions(run)
        class_counts, class_rows = LruAudit.report_classify_decisions(run, evictions)
        billing_mismatch = []
        seen = set()
        for eviction, returning in analysis["buckets"]["a_verified"]:
            session = (eviction.get("victim") or {}).get("session")
            raw = names.get(session)
            if raw is None or raw not in conversations or session in seen:
                continue
            seen.add(session)
            reused = conversations[raw].get("tokens_reused")
            physical = returning.get("physical_hit")
            if isinstance(reused, int) and physical is not None and reused > physical:
                billing_mismatch.append(
                    {
                        "session": session,
                        "verified_prefix": returning.get("reclaim_verified_len"),
                        "ledger_tokens_reused": reused,
                        "physical_hit_at_return": physical,
                        "prefill_tokens": returning.get("prefill_tokens"),
                    }
                )
        return {
            "requests": {
                "planned": len(intents),
                "completed": len(completed),
                "timeout": len(timeouts),
                "never_sent": len(never_sent),
                "unadmitted": len(intents - completed - timeouts - never_sent),
            },
            "pressure": {
                "real_decisions": decisions,
                "decisions_with_victim": decisions - len(buckets["no_victim"]),
                "reclaimed_and_admitted": reclaimed_admitted,
                "candidates_truncated": truncated,
            },
            "decisions": {
                "decidable": decidable,
                "a_verified": len(buckets["a_verified"]),
                "victim_invalidated_by_publish_only": len(buckets["invalidated_by_publish"]),
                "victim_invalidated_by_reset_or_close": len(
                    buckets["invalidated_by_reset_close"]
                ),
                "victim_no_return_observed": len(buckets["no_return_observed"]),
                "unknown_or_unverifiable": unknown,
            },
            "high_confidence": {
                "examples": len(confirmed),
                "share_of_all_decisions": (
                    round(len(confirmed) / decisions, 4) if decisions else 0.0
                ),
                "share_of_decidable": (
                    round(len(confirmed) / decidable, 4) if decidable else 0.0
                ),
                "local_avoidable_history_tokens": analysis["local_avoidable_tokens"],
                "note": (
                    "Single-bottleneck, single-victim decisions only; one alternative "
                    "per decision, deduped by request/version/prefix interval. This is "
                    "a local upper bound on what a different victim choice could have "
                    "saved in these decisions, not a strategy-level gain or a latency "
                    "number."
                ),
            },
            "publish": {"real_publish_observed": real_publish},
            "mechanism_control": LruAudit.report_mechanism_control(),
            "decision_class": {
                "counts": class_counts,
                "decisions": class_rows,
                "note": (
                    "signal_at_decision counts LRU keeping a candidate whose rows "
                    "already carried a superseded memory version while its release "
                    "alone covered the deficit; hindsight_only counts a verified "
                    "victim return with no such decision-time signal. Publish in "
                    "this runtime drops the native rows, so a dead kept candidate "
                    "cannot normally exist."
                ),
            },
            "billing_caveat": {
                "pressure_reclaim_leaves_tokenizer_prefix_intact": bool(billing_mismatch),
                "cases": billing_mismatch,
                "note": (
                    "A pressure reclaim happens in the scheduler, so the tokenizer's "
                    "resident_prefix_len still claims the reclaimed history. The "
                    "ledger therefore bills tokens as reused that the forward "
                    "actually prefilled again. This is why the audit reads the "
                    "physical hit from the forward and never substitutes "
                    "reused_tokens or kv_resets for it."
                ),
            },
            "victims": {
                "invalidated_by_publish_before_return": unpublished_victims,
                "invalidated_by_reset_or_close": reset_close_victims,
                "never_returned": no_return,
            },
            "examples": confirmed[:3],
            "rejected_examples": [
                {
                    "decision_id": item.get("decision_id"),
                    "victim": (item.get("victim") or {}).get("session"),
                    "reason": item.get("alternative_rejected"),
                    "alternative": (item.get("alternative") or {}).get("session"),
                        "shortfall": item.get("shortfall"),
                    "required_rows": item.get("required_rows"),
                }
                for item in analysis["candidate_examples"]
                if not item.get("high_confidence")
            ][:5],
            "unverified_returns": [
                {
                    "decision_id": item.get("decision_id"),
                    "victim": (item.get("victim") or {}).get("session"),
                    "reason": (item.get("victim") or {}).get("prefix_unknown_reason")
                    or "no_matching_return",
                }
                for item in buckets["victim_without_prefix"] + buckets["unknown_prefix"]
            ][:5],
        }

    def report_ledger_conversations(run):
        """The tokenizer-side account; never used as a physical reuse measurement."""
        for record in reversed(run.client):
            if record.get("kind") != "stats":
                continue
            stats = record.get("stats") or {}
            conversations = ((stats.get("ledger") or {}).get("conversations")) or {}
            return conversations
        return {}

    def report_raw_sessions(run):
        mapping = {}
        for record in run.client:
            session = record.get("session")
            anonymous = record.get("session_anon")
            if session and anonymous:
                mapping[anonymous] = session
        return mapping

    def report_mechanism_control():
        """The earlier 48-round pressure trace, kept as a mechanism comparison."""
        path = LruAudit.REPO / "experiment-runs" / "kv-pressure" / "pressure_trace.json"
        if not path.is_file():
            return {"available": False, "path": str(path)}
        data = LruAudit.json.loads(path.read_text(encoding="utf8"))
        arms = {}
        for arm in ("native", "reclaim"):
            entry = data.get(arm) or {}
            arms[arm] = {
                "rounds": entry.get("rounds"),
                "turns_completed": entry.get("turns_completed"),
                "stalls": entry.get("stalls"),
                "stalled_at_round": entry.get("stalled_at_round"),
                "reported_kv_resets": entry.get("kv_resets"),
                "reported_tokens_reused": entry.get("tokens_reused"),
            }
        return {
            "available": True,
            "path": str(path),
            "arms": arms,
            "real_publish": "publish" in LruAudit.json.dumps(data),
            "note": (
                "This trajectory has no Commit->Publish, so it only explains the "
                "admission stall (native stops at round "
                f"{(data.get('native') or {}).get('stalled_at_round')}); it cannot "
                "answer whether a published version changed what the retained KV "
                "was worth. Its kv_resets is a historical counter, not a released "
                "row count."
            ),
        }

    def report_classify_decisions(run, evictions):
        """Split decisions by what was knowable at the moment of eviction.

        ``signal_at_decision``: a candidate the LRU kept was already dead weight
        for a reason visible then -- its rows carried an older memory version than
        the session's published one -- and releasing it would have covered the same
        deficit. That needs no future knowledge.
        ``hindsight_only``: the victim came back and its head verified, so the
        eviction did cost reusable work, but at the time every kept candidate
        looked equally alive. Only the return order reveals the better choice.
        """
        publishes = [r for r in run.lifecycle if r.get("action") == "publish"]
        counts = {
            "signal_at_decision": 0,
            "hindsight_only": 0,
            "victim_no_return": 0,
            "victim_invalidated_by_publish": 0,
            "victim_invalidated_by_reset_or_close": 0,
            "victim_unverifiable": 0,
            "no_victim": 0,
        }
        rows = []
        for eviction in evictions:
            victim = eviction.get("victim")
            when = eviction.get("mono_ms") or 0.0
            decision_id = eviction.get("decision_id")
            if victim is None:
                counts["no_victim"] += 1
                continue
            prefix = victim.get("prefix") or {}
            cover = prefix.get("cover")
            shortfall = eviction.get("shortfall")
            required = victim.get("released_rows") or 0
            if isinstance(shortfall, int) and shortfall > 0:
                required = min(shortfall, required) if required else shortfall
            kept = [
                candidate
                for candidate in eviction.get("candidates") or []
                if candidate.get("session") != victim["session"]
                and candidate.get("lru_candidate")
                and candidate.get("excluded") is None
            ]
            dead = [
                candidate
                for candidate in kept
                if candidate.get("mem_version") is not None
                and candidate.get("published_version") is not None
                and candidate.get("mem_version") != candidate.get("published_version")
                and (candidate.get("reclaimable_rows") or 0) >= required
            ]
            verified = None
            if prefix:
                verified = LruAudit.report_first_after(
                    run.forward,
                    victim["session"],
                    when,
                    lambda record, d=decision_id: (
                        (record.get("reclaim") or {}).get("decision_id") == d
                        and record.get("reclaim_verified_len") == cover
                        and record.get("slot_cleared_by_reclaim")
                    ),
                )
            publish = LruAudit.report_first_after(publishes, victim["session"], when)
            if verified is not None:
                label = "signal_at_decision" if dead else "hindsight_only"
            elif not prefix:
                label = "victim_unverifiable"
            elif publish is not None:
                label = "victim_invalidated_by_publish"
            else:
                later = LruAudit.report_first_after(run.forward, victim["session"], when)
                label = "victim_unverifiable" if later is not None else "victim_no_return"
            counts[label] += 1
            rows.append(
                {
                    "decision_id": decision_id,
                    "victim": victim["session"],
                    "cover": cover,
                    "released_rows": victim.get("released_rows"),
                    "shortfall": shortfall,
                    "kept_candidates": [c.get("session") for c in kept],
                    "kept_versions": [
                        [c.get("mem_version"), c.get("published_version")] for c in kept
                    ],
                    "dead_kept_candidates": [c.get("session") for c in dead],
                    "class": label,
                }
            )
        return counts, rows

    def report_compare_control(run, control_dir):
        """Did the audit switch change any output or admission outcome?"""
        path = LruAudit.Path(control_dir) / "raw" / "client.jsonl"
        if not path.is_file():
            return {"control": str(path), "available": False}
        control = {}
        for record in LruAudit.report_load(path):
            if record.get("kind") == "completed":
                control[record.get("intent")] = record.get("output")
        current = {}
        for record in run.client:
            if record.get("kind") == "completed":
                current[record.get("intent")] = record.get("output")
        shared = sorted(set(control) & set(current))
        differing = [
            intent for intent in shared if control[intent] != current[intent]
        ]
        def attempts(directory):
            counts = {}
            for record in LruAudit.report_load(LruAudit.Path(directory) / "raw" / "client.jsonl"):
                if record.get("kind") == "attempt":
                    key = record.get("intent")
                    counts[key] = counts.get(key, 0) + 1
                elif record.get("kind") == "publish":
                    key = f"publish:{record.get('intent')}"
                    counts[key] = (record.get("status"), record.get("published_version"))
            return counts

        control_attempts = attempts(control_dir)
        current_attempts = attempts(run.root)
        return {
            "control": str(path),
            "available": True,
            "intents_compared": len(shared),
            "outputs_identical": not differing,
            "differing_intents": differing,
            "attempt_counts_identical": control_attempts == current_attempts,
            "attempt_counts": current_attempts,
            "intents_only_in_control": sorted(set(control) - set(current)),
            "intents_only_in_this_run": sorted(set(current) - set(control)),
        }

    def report_build_manifest(run, summary):
        meta = run.meta or {}
        overlay_manifest = LruAudit.REPO / "memt-sglang" / "manifest.json"
        overlay_hash = LruAudit.report_sha256_file(overlay_manifest)
        driver = LruAudit.REPO / "memt-sglang" / "memledger_lab" / "bench" / "python" / "lru_audit.py"
        return {
            "format": 1,
            "run_id": run.root.name,
            "created_utc": LruAudit.datetime.now(LruAudit.timezone.utc).isoformat(timespec="seconds"),
            "runtime_tree": {
                "sglang_version": meta.get("sglang_version", "0.5.16"),
                "source_of_truth": "memt-sglang/overlay",
                "overlay_manifest": str(overlay_manifest),
                "overlay_manifest_sha256": overlay_hash,
                "overlay_file_count": meta.get("overlay_file_count"),
                "target_tree": meta.get("target_tree"),
                "audit_module": "sglang/srt/memory/runtime/audit.py",
            },
            "hardware": {
                "gpu_index": meta.get("gpu_index"),
                "gpu_name": meta.get("gpu_name"),
                "tp_size": meta.get("tp_size", 1),
                "shadow_kv": meta.get("env", {}).get("MEMT_SHADOW_KV"),
            },
            "model": meta.get("model"),
            "pool": {
                "max_total_tokens": meta.get("max_total_tokens"),
                "max_running_requests": meta.get("max_running"),
                "max_prefill_tokens": meta.get("max_prefill_tokens"),
                "observed_max_resident_rows": meta.get("observed_slot_rows"),
                "memt_runtime": meta.get("memt_runtime"),
            },
            "switches": meta.get("env", {}),
            "trace": {
                "driver": str(driver.relative_to(LruAudit.REPO)),
                "driver_sha256": LruAudit.report_sha256_file(driver),
                "client_log_sha256": LruAudit.report_sha256_file(run.raw / "client.jsonl"),
                "seed": meta.get("seed"),
                "shape": meta.get("shape"),
                "seg_tokens": meta.get("seg_tokens"),
                "next_tokens": meta.get("next_tokens"),
                "max_new_tokens": meta.get("max_new_tokens"),
                "arrival_order": "A commit+publish, B commit+publish, C pressure, A return, B publish v2, B return",
            },
            "real_publish": summary["publish"]["real_publish_observed"],
            "verification": summary.get("switch_equivalence"),
            "reproduce": meta.get("reproduce") or [],
            "notes": [
                "Audit is observational: MEMT_LRU_AUDIT=0 leaves selection and output untouched.",
                "No raw token ids or text are stored; only lengths and sha256 prefixes.",
                "kv_resets is a historical counter and is never used as a release volume.",
            ],
        }

    def report_main(argv=None):
        parser = LruAudit.argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--run", required=True, help="run directory containing raw/")
        parser.add_argument(
            "--control",
            help="audit-off run directory; its outputs are compared with this run",
        )
        args = parser.parse_args(argv)
        run = LruAudit.Run(args.run)
        lifecycle = LruAudit.report_lifecycle_stream(run)
        evictions = LruAudit.report_eviction_records(run)
        analysis = LruAudit.report_analyse(run, evictions)
        summary = LruAudit.report_summarise(run, evictions, analysis)
        if args.control:
            summary["switch_equivalence"] = LruAudit.report_compare_control(run, args.control)
            summary["switch_equivalence"]["claim"] = (
                "With the audit on, every output token and admission outcome of the "
                "same fixed trajectory must equal the audit-off arm; the only "
                "difference may be the recorded observation files."
            )
        manifest = LruAudit.report_build_manifest(run, summary)

        root = run.root
        root.mkdir(parents=True, exist_ok=True)
        (root / "manifest.json").write_text(
            LruAudit.json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )
        with (root / "evictions.jsonl").open("w", encoding="utf8") as stream:
            for record in evictions:
                stream.write(LruAudit.json.dumps(record, ensure_ascii=False) + "\n")
        with (root / "lifecycle.jsonl").open("w", encoding="utf8") as stream:
            for record in lifecycle:
                stream.write(LruAudit.json.dumps(record, ensure_ascii=False) + "\n")
        (root / "audit_summary.json").write_text(
            LruAudit.json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )
        print(
            LruAudit.json.dumps(
                {
                    "decisions": summary["pressure"]["real_decisions"],
                    "reclaimed": summary["pressure"]["reclaimed_and_admitted"],
                    "decidable": summary["decisions"]["decidable"],
                    "examples": summary["high_confidence"]["examples"],
                    "local_tokens": summary["high_confidence"][
                        "local_avoidable_history_tokens"
                    ],
                    "lifecycle_lines": len(lifecycle),
                },
                ensure_ascii=False,
            )
        )
        return 0

if __name__ == "__main__":
    _args = sys.argv[1:]
    _mode = _args[0] if _args else "report"
    sys.argv = [sys.argv[0], *_args[1:]]
    if _mode == "trace":
        _outcome = asyncio.run(LruAudit.trace_run(LruAudit.trace_parse_args()))
        _summary = {
            key: (
                {"len": len(value), "hash": LruAudit.trace_token_hash(value)["hash"]}
                if isinstance(value, list)
                else value
            )
            for key, value in _outcome.items()
            if key != "stats"
        }
        print(json.dumps(_summary))
        raise SystemExit(0 if _outcome.get("ok") else 1)
    if _mode == "meta":
        raise SystemExit(LruAudit.meta_main())
    if _mode == "report":
        raise SystemExit(LruAudit.report_main())
    raise SystemExit(f"unknown lru-audit mode: {_mode}")
