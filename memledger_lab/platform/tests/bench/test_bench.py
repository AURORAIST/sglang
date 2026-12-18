"""Offline integration tests. Run python -m pytest tests/bench from the project root."""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestServer
from memt_platform.bench.bench import arguments, run
from memt_platform.bench.report import compare, summary
from memt_platform.bench.workload import read_rows


class ReplayTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.trace = Path(__file__).resolve().parent / "traces/nano500"
        self.probe = json.loads((self.trace / "probe.json").read_text())
        self.states = {}
        self.fault = None
        self.merged = False
        app = web.Application()
        app.router.add_get("/memt/capabilities", self.capabilities)
        app.router.add_get("/memt/audit", self.audit)
        app.router.add_post("/memt/control", self.control)
        app.router.add_post("/generate", self.generate)
        self.server = TestServer(app)
        await self.server.start_server()
        self.addAsyncCleanup(self.server.close)

    async def audit(self, request):
        self.assertEqual(request.headers.get("x-memt-audit-token"), "local-test")
        return web.json_response(
            {"ranks": [{"rank": 0, "kv": {"in_use": len(self.states)}}]}
        )

    async def capabilities(self, request):
        return web.json_response(
            {
                "protocol": "memt-http-v1",
                "epoch": "test",
                "query_stream": True,
                "stream_format": "cumulative",
                "kv_retention": True,
                "max_prefill_tokens": 16384,
            }
        )

    async def control(self, request):
        data = await request.json()
        sid = data["session"]
        action = data["action"]
        self.assertEqual(data["epoch"], "test")
        if action == "create":
            self.assertNotIn(sid, self.states)
            self.states[sid] = {
                "tenant": data["tenant_id"],
                "retain": data["retain_kv"],
                "prefix": [],
                "lease": None,
                "transaction": None,
                "published": "",
                "version": 0,
                "status": "idle",
            }
            return web.json_response({"session": sid, "epoch": "test"})
        state = self.states[sid]
        self.assertEqual(data["lease"], state["lease"])
        if action == "acquire":
            self.assertIsNone(state["lease"])
            state["lease"] = "token-" + sid
            return web.json_response({"lease": state["lease"]})
        self.assertIsNotNone(state["lease"])
        if action == "begin":
            state.update(transaction=data["transaction"], candidate="", status="open")
        elif action in ("publish", "abort"):
            self.assertEqual(data["transaction"], state["transaction"])
            if action == "publish":
                state.update(
                    published=state["candidate"],
                    prefix=[],
                    status="published",
                    version=state["version"] + 1,
                )
                if self.fault == "ack":
                    self.fault = None
                    raise web.HTTPBadGateway()
            else:
                state.update(status="aborted")
        elif action == "release":
            state["lease"] = None
        elif action == "close":
            del self.states[sid]
        elif action not in ("status", "recover"):
            self.fail(action)
        return web.json_response(
            {
                "status": state["status"],
                "transaction": state["transaction"],
                "has_memory": bool(state["published"]),
                "published_version": state["version"],
                "kv": {
                    "resident": bool(state["prefix"]),
                    "cached_tokens": len(state["prefix"]),
                },
            }
        )

    async def generate(self, request):
        data = await request.json()
        rid = data["rid"]
        _, sid, op, _ = rid.split("|")
        state = self.states[sid]
        self.assertEqual(state["lease"], data["memt_lease"])
        self.assertEqual(data["memt_epoch"], "test")
        ids = data["input_ids"]
        meta = {
            "id": rid,
            "finish_reason": {"type": "stop"},
            "cached_tokens": len(state["prefix"]),
        }
        if op != "query":
            self.assertEqual(op, f"commit:{len(ids)}")
            self.assertEqual(state["transaction"], data["memt_transaction"])
            self.assertFalse(data["stream"])
            self.assertEqual(data["sampling_params"]["max_new_tokens"], 0)
            for code, fact in self.probe["facts"].items():
                if fact == ids:
                    state["candidate"] = code
            return web.json_response({"meta_info": meta})
        self.assertTrue(data["stream"])
        self.assertEqual(ids[: len(state["prefix"])], state["prefix"])
        if state["retain"]:
            state["prefix"] = ids + [11, 12]
        frames = []
        if not self.merged:
            frames.append(
                {"output_ids": [11], "meta_info": {"id": rid, "finish_reason": None}}
            )
        frames.append(
            {"output_ids": [11, 12], "text": state["published"], "meta_info": meta}
        )
        body = "".join("data: " + json.dumps(frame) + "\n\n" for frame in frames)
        if self.fault != "disconnect":
            body += "data: [DONE]\n\n"
        return web.Response(text=body, content_type="text/event-stream")

    async def execute(self, command, name, *extra):
        folder = self.root / name
        args = [
            "bench.py",
            command,
            "--trace",
            str(self.trace),
            "--out",
            str(folder),
            "--url",
            str(self.server.make_url("/")),
            *extra,
        ]
        if command == "run":
            args.extend(
                [
                    "--quiet-ms",
                    "0",
                    "--heavy-ms",
                    "0",
                    "--deferred-ms",
                    "0",
                    "--delay-ms",
                    "0",
                ]
            )
        with (
            patch.object(sys, "argv", args),
            patch.dict(
                os.environ, {"MEMT_AUDIT_TOKEN": "local-test", "SGLANG_API_KEY": ""}
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            code = await run(arguments())
        self.assertEqual(self.states, {})
        return code, folder

    async def test_probe_abort_and_lost_ack(self):
        self.fault = "ack"
        code, output = await self.execute("probe", "checks")
        self.assertEqual(code, 0)
        self.assertTrue(
            json.loads((output / "run.json").read_text())["checks"]["reclaim"]
        )
        self.assertIsNone(self.fault)

    async def test_main_burst_and_paired_tenant(self):
        flags = ["--profile", "main", "--bursts", "6"]
        code, folder = await self.execute("run", "shared", *flags)
        self.assertEqual(code, 0)
        rows = list(read_rows(folder / "events.jsonl"))
        self.assertEqual(len({r["tenant"] for r in rows}), 24)
        self.assertEqual(len({r["session"] for r in rows}), 40)
        self.assertEqual(
            [r["input_tokens"] for r in rows if r["op"] == "burst"], [8192] * 6
        )
        self.assertGreater(summary(folder)[0]["cached_token_fraction"], 0)
        code, isolated = await self.execute(
            "run", "isolated", *flags, "--only", "quiet-00"
        )
        self.assertEqual(code, 0)
        self.assertGreater(compare(folder, isolated)["paired_queries"], 0)

    async def test_interrupted_stream(self):
        self.fault = "disconnect"
        code, folder = await self.execute("run", "failed")
        self.assertEqual(code, 1)
        row = summary(folder)[0]
        self.assertEqual(row["failures"], 6)
        self.assertEqual(row["queries"], 0)
        self.assertGreater(row["skipped"], 0)

    async def test_merged_frames_and_no_retention(self):
        self.merged = True
        code, folder = await self.execute("run", "merged", "--no-retain")
        self.assertEqual(code, 0)
        row = summary(folder)[0]
        self.assertIsNone(row["itl_p99_ms"])
        self.assertEqual(row["merged_queries"], row["queries"])
        self.assertEqual(row["cached_token_fraction"], 0)

    async def test_plan_round_trip_and_tamper_detection(self):
        code, direct = await self.execute("run", "direct")
        self.assertEqual(code, 0)
        metadata = json.loads((direct / "plan.json").read_text())
        self.assertEqual(metadata["schema"], "memt-workload-v1")
        self.assertEqual(metadata["session_scope"], "wave")
        self.assertEqual(
            metadata["trace"]["corpus_sha256"],
            json.loads((direct / "run.json").read_text())["hashes"][
                "corpus.jsonl"
            ],
        )
        planned_rows = list(read_rows(direct / "plan.jsonl"))
        self.assertTrue(all("weight" in row for row in planned_rows))
        self.assertTrue(
            all(
                row["session_key"]
                == f"{row['tenant']}#{row['slot']}#{row['wave']}"
                for row in planned_rows
            )
        )

        code, replayed = await self.execute(
            "run", "replayed", "--plan", str(direct)
        )
        self.assertEqual(code, 0)
        keys = (
            "wave",
            "session_key",
            "source",
            "turn",
            "op",
            "at_ms",
            "tokens",
            "input_tokens",
        )
        direct_rows = [
            tuple(row[key] for key in keys)
            for row in read_rows(direct / "events.jsonl")
        ]
        replayed_rows = [
            tuple(row[key] for key in keys)
            for row in read_rows(replayed / "events.jsonl")
        ]
        self.assertEqual(direct_rows, replayed_rows)
        self.assertTrue(
            all(
                row["tokens"] == row["prefix_tokens"] + row["prompt_tokens"]
                for row in read_rows(replayed / "events.jsonl")
                if row["op"] == "query"
            )
        )

        with (direct / "plan.jsonl").open("ab") as f:
            f.write(b"\n")
        with self.assertRaisesRegex(ValueError, "Plan checksum mismatch"):
            await self.execute("run", "tampered", "--plan", str(direct))

    async def test_quality_and_empty_control(self):
        for name, flags in (("stored", []), ("empty", ["--empty"])):
            code, folder = await self.execute("quality", name, "--limit", "4", *flags)
            self.assertEqual(code, 0)
            rows = list(read_rows(folder / "answers.jsonl"))
            self.assertEqual(len(rows), 4)
            self.assertTrue(all(not row["correct"] for row in rows))
