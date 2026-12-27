"""Prefill recompute and commit cost, measured against a live memory server.

The simulator needs two rates it cannot derive from geometry:

* ``commit_ms_per_token`` -- the write cost of admitting history into memory;
* ``prefill_ms_per_token`` -- the cost of serving a query after the published
  memory invalidated the KV, which is the penalty the current engine pays on
  every publish.

Both are measured end to end, because the interesting part is not the matmul:
it is the chunking, the scheduler slot and the state write that the client
actually waits for. That means a running server and a valid lease, so the
measurement is skipped rather than approximated when either is missing.

The endpoint speaks the same wire protocol as ``memt_client`` (``/memt/control``
plus ``memt|session|operation|nonce`` RIDs). It is re-implemented here with the
standard library so this package keeps no dependency on the replay harness.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from uuid import uuid4

DEFAULT_TIMEOUT = 300.0


class EndpointError(RuntimeError):
    pass


class Endpoint:
    def __init__(self, url, *, timeout=DEFAULT_TIMEOUT):
        self.url = url.rstrip("/")
        self.timeout = timeout

    def _request(self, path, payload):
        data = None if payload is None else json.dumps(payload).encode()
        request = urllib.request.Request(
            self.url + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method="GET" if data is None else "POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.load(response)
        except (urllib.error.HTTPError, urllib.error.URLError, OSError) as error:
            raise EndpointError(f"{path}: {error}") from error

    def _post(self, path, payload):
        return self._request(path, payload)

    def capabilities(self):
        # The capability document is a GET; the control and generate endpoints
        # are POST and reject an empty-body GET with 405.
        return self._request("/memt/capabilities", None)

    def control(self, session, action, **fields):
        payload = {"session": session, "action": action, **fields}
        result = self._post("/memt/control", payload)
        if not isinstance(result, dict) or result.get("error"):
            raise EndpointError(f"{action} failed: {result!r}")
        return result

    @contextmanager
    def session(self):
        identifier = "probe-" + uuid4().hex[:16]
        self.control(identifier, "create")
        lease = self.control(identifier, "acquire", ttl=900)["lease"]
        try:
            yield identifier, lease
        finally:
            try:
                self.control(identifier, "close", lease=lease)
            except EndpointError:
                # A leaked lease on a probe session is harmless; the server
                # expires it. Failing here would hide the measurement.
                pass

    def _generate(self, payload):
        result = self._post("/generate", payload)
        if isinstance(result, dict) and result.get("error"):
            raise EndpointError(f"generate failed: {result['error']}")
        return result

    def commit(self, session, ids, *, lease, transaction):
        rid = f"memt|{session}|commit:{len(ids)}|{uuid4().hex[:16]}"
        return self._generate(
            {
                "rid": rid,
                "input_ids": list(ids),
                "sampling_params": {
                    "max_new_tokens": 0,
                    "n": 1,
                    "ignore_eos": False,
                    "skip_special_tokens": False,
                },
                "stream": False,
                "memt_lease": lease,
                "memt_transaction": transaction,
            }
        )

    def query(self, session, ids, *, lease, max_new_tokens=0):
        rid = f"memt|{session}|query|{uuid4().hex[:16]}"
        return self._generate(
            {
                "rid": rid,
                "input_ids": list(ids),
                "sampling_params": {
                    "max_new_tokens": max_new_tokens,
                    "n": 1,
                    "ignore_eos": False,
                    "skip_special_tokens": False,
                },
                "stream": False,
                "memt_lease": lease,
            }
        )


def measure(url, lengths, *, token=220, repeat=1, max_new_tokens=1, timeout=None):
    """Commit and cold-query latency for each history length."""
    endpoint = Endpoint(url, timeout=timeout or DEFAULT_TIMEOUT)
    capabilities = endpoint.capabilities()
    chunk = capabilities.get("chunk_tokens", 2048)
    prefill_limit = capabilities.get("max_prefill_tokens", 8192)
    rows = []
    for length in sorted(set(int(n) for n in lengths)):
        if length <= 0:
            raise ValueError("lengths must be positive")
        if length > prefill_limit:
            raise ValueError(
                f"{length} tokens exceed max_prefill_tokens={prefill_limit}"
            )
        ids = [token] * length
        with endpoint.session() as (session, lease):
            transaction = uuid4().hex
            endpoint.control(session, "begin", lease=lease, transaction=transaction)
            commit_ms = 0.0
            for offset in range(0, length, chunk):
                piece = ids[offset : offset + chunk]
                start = time.perf_counter()
                endpoint.commit(
                    session, piece, lease=lease, transaction=transaction
                )
                commit_ms += (time.perf_counter() - start) * 1e3
            start = time.perf_counter()
            endpoint.control(session, "publish", lease=lease, transaction=transaction)
            publish_ms = (time.perf_counter() - start) * 1e3
            timings = []
            for _ in range(repeat):
                start = time.perf_counter()
                endpoint.query(
                    session,
                    ids,
                    lease=lease,
                    max_new_tokens=max_new_tokens,
                )
                timings.append((time.perf_counter() - start) * 1e3)
        rows.append(
            {
                "tokens": length,
                "chunks": (length + chunk - 1) // chunk,
                "commit_ms": commit_ms,
                "publish_ms": publish_ms,
                "query_ms": min(timings),
                "commit_ms_per_token": commit_ms / length,
                "query_ms_per_token": min(timings) / length,
            }
        )
    return {
        "url": url,
        "capabilities": capabilities,
        "rows": rows,
    }


def table(report):
    lines = [
        f"prefill / commit against {report['url']}",
        f"  {'tokens':>7}{'chunks':>8}{'commit ms':>11}{'publish ms':>12}"
        f"{'query ms':>10}{'ms/1K query':>13}",
    ]
    for row in report["rows"]:
        lines.append(
            f"  {row['tokens']:>7}{row['chunks']:>8}{row['commit_ms']:>11.1f}"
            f"{row['publish_ms']:>12.1f}{row['query_ms']:>10.1f}"
            f"{row['query_ms_per_token'] * 1000:>13.1f}"
        )
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", required=True)
    parser.add_argument(
        "--lengths", default="1024,2048,4096,8192", help="comma-separated token counts"
    )
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--token", type=int, default=220)
    parser.add_argument("--json", default=None)
    args = parser.parse_args(argv)
    lengths = [int(item) for item in args.lengths.split(",") if item.strip()]
    report = measure(
        args.url, lengths, token=args.token, repeat=args.repeat
    )
    print(table(report))
    if args.json:
        with open(args.json, "w", encoding="utf8") as handle:
            json.dump(report, handle, indent=2)
    return report


if __name__ == "__main__":
    main()
