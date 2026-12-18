"""Async memt-http-v1 transport. No SGLang or model imports."""

import asyncio
import json
import os
import time
from contextlib import asynccontextmanager
from uuid import uuid4

import aiohttp

# A request that finds every GPU slot held by a session that cannot be evicted
# is answered with 429. That is not a rejected request: it is the workload
# waiting for a slot, which a 40-session deployment over 14 slots does
# continuously. Waiting here keeps the measurement comparable instead of
# turning capacity pressure into a lane failure.
ADMISSION_RETRY_SECONDS = 0.05
ADMISSION_TIMEOUT_MS = 300_000


def ms():
    return time.perf_counter() * 1000


async def check_http(response):
    if response.status != 200:
        detail = (await response.text())[:300]
        raise RuntimeError(f"{response.url.path} HTTP {response.status}: {detail}")


def check_result(result, rid, terminal=True):
    meta = result.get("meta_info", {})
    if result.get("error") or meta.get("id") != rid:
        raise RuntimeError(
            f"Invalid response for {rid}: {str(result.get('error'))[:200]}"
        )
    if terminal and (meta.get("finish_reason") or {}).get("type") not in (
        "stop",
        "length",
    ):
        raise RuntimeError("Missing successful terminal metadata")
    return meta


async def read_stream(response, rid, start):
    previous = []
    last_time = None
    first = None
    terminal = None
    gaps = []
    coalesced = False
    async for raw in response.content:
        if not raw.startswith(b"data:"):
            continue
        data = raw[5:].strip()
        if data == b"[DONE]":
            break
        if terminal is not None:
            raise RuntimeError("Unexpected event after terminal frame")
        result = json.loads(data)
        meta = check_result(result, rid, terminal=False)
        output = result["output_ids"]
        if not isinstance(output, list) or output[: len(previous)] != previous:
            raise RuntimeError("Expected cumulative token IDs")
        added = len(output) - len(previous)
        if added:
            now = ms()
            if first is None:
                first = now
            if last_time is not None:
                gaps.append(now - last_time)
            coalesced |= added > 1
            last_time = now
            previous = output
        if meta.get("finish_reason") is not None:
            check_result(result, rid)
            terminal = result
    else:
        raise RuntimeError("Stream disconnected before [DONE]")
    if terminal is None or first is None:
        raise RuntimeError("Missing terminal frame or generated tokens")
    meta = terminal["meta_info"]
    return terminal, {
        "ttft_ms": first - start,
        "output_tokens": len(previous),
        "cached_tokens": meta.get("cached_tokens"),
        "gaps_ms": gaps,
        "coalesced": coalesced,
        "finish": meta["finish_reason"]["type"],
    }


class Engine:
    def __init__(self, http, url, caps):
        self.http = http
        self.url = url
        self.caps = caps

    @classmethod
    @asynccontextmanager
    async def connect(cls, url, timeout=300):
        headers = {}
        if key := os.getenv("SGLANG_API_KEY"):
            headers["Authorization"] = f"Bearer {key}"
        # A deployment that already uses --api-key keeps Authorization for it and
        # proves the tenant through the dedicated header.
        if tenant_key := os.getenv("MEMT_TENANT_KEY"):
            headers["x-memt-tenant-key"] = tenant_key
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=timeout),
            headers=headers,
            read_bufsize=2**21,
        ) as http:
            url = url.rstrip("/")
            async with http.get(url + "/memt/capabilities") as response:
                await check_http(response)
                caps = await response.json()
            if (
                caps.get("protocol") != "memt-http-v1"
                or not caps.get("epoch")
                or not caps.get("query_stream")
                or caps.get("stream_format") != "cumulative"
                or not isinstance(caps.get("max_prefill_tokens"), int)
            ):
                raise RuntimeError(
                    "Requires memt-http-v1 with cumulative query streaming"
                )
            yield cls(http, url, caps)

    async def snapshot(self):
        result = {}
        paths = {"/memt/stats": {}, "/metrics": {}}
        if token := os.getenv("MEMT_AUDIT_TOKEN"):
            paths["/memt/audit"] = {"x-memt-audit-token": token}
        for path, headers in paths.items():
            try:
                async with self.http.get(
                    self.url + path, headers=headers, timeout=15
                ) as response:
                    await check_http(response)
                    if path == "/metrics":
                        result[path] = [
                            line
                            for line in (await response.text()).splitlines()
                            if line.startswith(("memt_", "sglang:memt_"))
                        ]
                    else:
                        result[path] = await response.json()
            except (
                aiohttp.ClientError,
                ValueError,
                RuntimeError,
                TimeoutError,
            ) as error:
                result[path] = {"error": str(error)}
        return result


class Session:
    def __init__(self, engine, tenant, retain):
        self.engine = engine
        self.tenant = tenant
        self.retain = retain
        self.id = uuid4().hex
        self.token = None
        self.created = False

    async def control(self, action, **fields):
        payload = dict(
            session=self.id,
            action=action,
            lease=self.token,
            epoch=self.engine.caps["epoch"],
            **fields,
        )
        async with self.engine.http.post(
            self.engine.url + "/memt/control", json=payload
        ) as response:
            await check_http(response)
            result = await response.json()
        if not isinstance(result, dict) or result.get("error"):
            raise RuntimeError(f"Failed control operation {action}")
        return result

    async def open(self):
        if self.retain and not self.engine.caps.get("kv_retention"):
            raise RuntimeError(
                "Start server with --enable-streaming-session or use --no-retain"
            )
        try:
            result = await self.control(
                "create", tenant_id=self.tenant, retain_kv=self.retain, memory_read=True
            )
        except (aiohttp.ClientError, TimeoutError, ValueError, RuntimeError) as error:
            # Inspect this fresh random ID after a lost create acknowledgement.
            try:
                known = await self.control("inspect")
                self.created = known.get("session") == self.id
            except (
                aiohttp.ClientError,
                TimeoutError,
                ValueError,
                RuntimeError,
            ) as inspection:
                error.add_note(f"Could not confirm creation of {self.id}: {inspection}")
            raise
        self.created = True
        if (
            result.get("epoch") != self.engine.caps["epoch"]
            or result.get("session") != self.id
        ):
            raise RuntimeError("Session creation acknowledgement mismatch")

    async def acquire(self):
        if self.token:
            raise RuntimeError("Lease already held")
        self.token = (await self.control("acquire", ttl=3600))["lease"]

    async def _control_settled(self, action, **fields):
        """Send a control action that may race with a request still retiring.

        A query returns to the client before the server has cleared its active
        operation, so the release that follows is rejected with 409. With many
        concurrent sessions that race is the normal case, not an exception.
        """
        for attempt in range(240):
            try:
                return await self.control(action, **fields)
            except RuntimeError as error:
                if "active operation" not in str(error) or attempt == 239:
                    raise
                await asyncio.sleep(0.5)

    @asynccontextmanager
    async def lease(self):
        await self.acquire()
        try:
            yield
        finally:
            await self._control_settled("release")
            self.token = None

    async def close(self):
        if not self.created:
            return
        if self.token:
            await self._control_settled("recover")
            self.token = None
        else:
            await self.acquire()
        await self._control_settled("close")
        self.token = None
        self.created = False

    def payload(self, ids, *, limit=0, transaction=None):
        if not ids or len(ids) > self.engine.caps["max_prefill_tokens"]:
            raise ValueError(
                f"Input of {len(ids)} tokens outside server prefill limits"
            )
        if not self.token:
            raise RuntimeError("Missing lease")
        action = f"commit:{len(ids)}" if transaction else "query"
        return {
            "rid": f"memt|{self.id}|{action}|{uuid4().hex}",
            "input_ids": ids,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": limit,
                "n": 1,
                "skip_special_tokens": False,
                "ignore_eos": False,
            },
            "stream": not transaction,
            "memt_lease": self.token,
            "memt_epoch": self.engine.caps["epoch"],
            "memt_transaction": transaction,
        }

    async def query(self, ids, limit, *, top_logprobs_num=0):        # Time to first token is reported from the attempt that actually ran, so
        # the wait for a slot is a separate number instead of inflating latency.
        start = ms()
        while True:
            attempt = ms()
            payload = self.payload(ids, limit=limit)
            payload["return_logprob"] = top_logprobs_num > 0
            payload["top_logprobs_num"] = top_logprobs_num
            async with self.engine.http.post(
                self.engine.url + "/generate", json=payload
            ) as response:
                if response.status == 429:
                    await response.text()
                    if ms() - start > ADMISSION_TIMEOUT_MS:
                        raise RuntimeError("Timed out waiting for a GPU slot")
                    await asyncio.sleep(ADMISSION_RETRY_SECONDS)
                    continue
                await check_http(response)
                terminal, metrics = await read_stream(
                    response, payload["rid"], attempt
                )
            metrics["admission_wait_ms"] = round(attempt - start, 3)
            return terminal, metrics

    async def commit(self, segments, *, abort=False):
        tx = uuid4().hex
        await self.control("begin", transaction=tx)
        try:
            for ids in segments:
                payload = self.payload(ids, transaction=tx)
                while True:
                    async with self.engine.http.post(
                        self.engine.url + "/generate", json=payload
                    ) as response:
                        if response.status == 429:
                            await response.text()
                            await asyncio.sleep(ADMISSION_RETRY_SECONDS)
                            continue
                        await check_http(response)
                        check_result(await response.json(), payload["rid"])
                    break
            action = "abort" if abort else "publish"
            result = await self.control(action, transaction=tx)
        except Exception:
            # The acknowledgement may have been lost. Never replay a write.
            status = await self.control("recover")
            if (
                abort
                or status.get("transaction") != tx
                or status.get("status") != "published"
            ):
                raise
            result = status
        expected = "aborted" if abort else "published"
        if result.get("transaction") != tx or result.get("status") != expected:
            raise RuntimeError(f"Unconfirmed {expected} for {tx}")

    async def kv_reset(self):
        """Drop this session's physical KV and keep its memory resident.

        This is state D of the placement model: the session still owns its
        matrix state, but the next query must prefill the whole prompt again.
        """
        return await self._control_settled("kv_reset")

    async def kv_reclaim(self):
        """Return the physical KV rows but keep the logical conversation.

        Unlike ``kv_reset`` this does not forget the acknowledged prefix: the
        next query replays the same full input and reuses none of the released
        rows, which is what a pressure-driven reclaim must guarantee.
        """
        return await self._control_settled("kv_reclaim")


@asynccontextmanager
async def open_sessions(sessions):
    try:
        for session in sessions:
            await session.open()
        yield
    finally:
        results = await asyncio.gather(
            *(s.close() for s in sessions), return_exceptions=True
        )
        errors = [
            f"{s.id}: {error}"
            for s, error in zip(sessions, results)
            if isinstance(error, BaseException)
        ]
        if errors:
            raise RuntimeError(
                "Failed to close benchmark sessions: " + ", ".join(errors)
            )
