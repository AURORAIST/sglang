"""Offline integration tests for the bench runner.

Run with `pytest bench/tests` from the lab root, or `python -m unittest -v`
from this directory.
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

# Bench business modules live in ../python; keep tests out of that directory.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pipeline import Pipeline
from runner import Runner as runner

pipeline = Pipeline()
from aiohttp import web
from aiohttp.test_utils import TestServer
from report import Report
compare = Report.compare
summary = Report.summary
from shadow_lab import ShadowLab
compare_e5 = ShadowLab.e5_compare
from workload import Workload
read_rows = Workload.read_rows


class ShadowE5CompareTest(unittest.TestCase):
    def test_pairs_by_turn_and_keeps_negative_roi(self):
        def record(episode, turn, query, ttft, gpu=None):
            return {
                "episode": episode,
                "turn": turn,
                "query_in_publish": query,
                "ttft_ms": ttft,
                "ok": True,
                "shadow_efficiency": (
                    {"gpu_spent_ms": gpu} if gpu is not None else {}
                ),
            }

        off = [
            record(0, 0, 0, 100),
            record(0, 1, 1, 50),
            record(1, 0, 0, 80),
            record(1, 1, 1, 40),
            record(2, 0, 0, 70),
        ]
        always = [
            record(0, 1, 1, 70, gpu=10),
            record(1, 0, 0, 100, gpu=20),
            record(0, 0, 0, 60, gpu=10),
            record(1, 1, 1, 45, gpu=25),
        ]

        result = compare_e5(off, always)

        self.assertEqual(result["paired_queries"], 4)
        self.assertEqual(result["unpaired_off_queries"], 1)
        self.assertEqual(result["unpaired_always_queries"], 0)
        self.assertEqual(result["post_publish"]["ttft_delta_ms_total"], 20)
        self.assertEqual(result["followup"]["ttft_delta_ms_total"], -25)
        self.assertEqual(result["all"]["off_ttft_ms_total"], 270)
        self.assertEqual(result["all"]["always_ttft_ms_total"], 275)
        self.assertEqual(result["all"]["ttft_delta_ms_total"], -5)
        self.assertEqual(result["all"]["ttft_delta_ms_mean"], -1.25)
        self.assertEqual(result["all"]["negative_delta_pairs"], 3)
        self.assertEqual(result["actual_warm_gpu_spent_ms"], 25)
        self.assertEqual(result["value_saved_ms"], -5)
        self.assertEqual(result["value_per_gpu_ms"], -0.2)


class PaperScenarioMetricsTest(unittest.TestCase):
    def test_w1_to_w5_scenario_mapping(self):
        names = {key: Workload.scenario_spec(key)["name"] for key in ("W1", "W2", "W3", "W4", "W5")}
        self.assertEqual(len(set(names.values())), 5)
        self.assertEqual(Workload.scenario_spec("W3")["slot_fraction"], 0.375)
        from types import SimpleNamespace
        args = SimpleNamespace(scenario="W3", timeline=False, arrival="spread",
                               sessions_per_day={"quiet": 16}, scenario_applied=False)
        meta = Workload.apply_scenario(args, explicit={"arrival"})
        self.assertEqual(meta["id"], "W3")
        self.assertEqual(args.arrival, "spread")
        self.assertTrue(args.timeline)
        self.assertEqual(args.sessions_per_day["quiet"], 48)
        self.assertTrue(args.scenario_applied)
        argv = ["pipeline.py", "plan", "--trace", ".", "--out", ".",
                "--scenario", "W4", "--delay-ms", "1234"]
        with patch.object(sys, "argv", argv):
            parsed = pipeline.arguments()
        self.assertEqual(parsed.scenario_name, "delayed_commit_attack")
        self.assertTrue(parsed.timeline)
        self.assertEqual(parsed.delay_ms, 1234)
        self.assertIn(parsed.scenario, {"W4"})

    def test_report_paper_metrics_mapping(self):
        records = [
            dict(op="query", ok=True, group="quiet", tenant="quiet-00", session="s1",
                 start_ms=0, first_token_ms=100, ttft_ms=100, gaps_ms=[10, 20, 600],
                 output_tokens=4, coalesced=False, cached_tokens=8, input_tokens=10,
                 recovered=False, resident_before=True, post_publish=True),
            dict(op="query", ok=True, group="medium", tenant="medium-00", session="s2",
                 start_ms=0, first_token_ms=200, ttft_ms=200, gaps_ms=[],
                 output_tokens=1, coalesced=False, cached_tokens=4, input_tokens=8,
                 recovered=True, resident_before=False, post_publish=False),
        ]
        groups = {"all": records, "quiet": [records[0]]}
        counters = {"s1": {"kv_hits": 3, "kv_misses": 1, "kv_resets": 1}}
        row = dict(kv_hit_rate=0.75, kv_resets=1, itl_p99_ms=None,
                   gaps_over_400ms=1, qps=2.0, commit_tps=10.0,
                   resident_ttft_p50_ms=100.0)
        mapped = Report.paper_metrics(
            "all", records, groups, counters, {}, 2.0,
            {"scenario": "W1"}, row,
        )
        self.assertEqual(mapped["paper_scenario"], "W1")
        self.assertEqual(mapped["paper_scenario_name"], "heterogeneous_saas")
        self.assertEqual(mapped["paper_quiet_kv_hit_rate"], 0.75)
        self.assertEqual(mapped["paper_victim_ttft_p50_ms"], 100.0)
        self.assertEqual(mapped["paper_decode_stalls_400ms"], 1)
        self.assertEqual(mapped["paper_decode_stalls_500ms"], 1)
        self.assertEqual(mapped["paper_decode_stall_max_ms"], 600)
        self.assertEqual(mapped["paper_post_publish_queries"], 1)
        self.assertEqual(mapped["paper_post_publish_ttft_p50_ms"], 100.0)
        self.assertEqual(mapped["paper_recovery_queries"], 1)
        self.assertEqual(mapped["paper_phi_proxy_p95_ms"], 100.0)
        self.assertEqual(mapped["paper_restore_cost_proxy_s"], 0.2)


class ReplayTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        # A 500-row trace ships next to the tests, so the suite needs no
        # prepared corpus on disk; MEMT_TRACE_ROOT still selects a real one.
        self.trace = (
            Path(
                os.environ.get(
                    "MEMT_TRACE_ROOT", Path(__file__).resolve().parent / "traces"
                )
            )
            / "nano500"
        )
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
            "pipeline.py",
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
            code = await runner.run(pipeline.arguments())
        self.assertEqual(self.states, {})
        return code, folder

    async def test_timeline_replay(self):
        flags = ["--timeline", "--profile", "small", "--speedup", "1000000",
                 "--sessions-per-day", "quiet=2,medium=2,heavy=2,deferred=2",
                 "--turn-interval-ms", "1", "--max-lanes", "2"]
        code, folder = await self.execute("run", "timeline", *flags)
        self.assertEqual(code, 0)
        plans = list(read_rows(folder / "plan.jsonl"))
        self.assertEqual(len(plans), 10)
        self.assertEqual(len({p["tenant"] for p in plans}), 5)
        self.assertEqual(len({p["source"] for p in plans}), 10)
        code, replay = await self.execute("run", "timeline-copy", "--plan", str(folder))
        self.assertEqual(code, 0)
        stats = summary(replay)[0]
        self.assertEqual(stats["timeline_sessions_completed"], 10)
        self.assertEqual(stats["timeline_queries_unfinished"], 0)
        self.assertTrue((replay / "minutes.csv").exists())

    async def test_revisit_version_and_time_axis(self):
        code, folder = await self.execute("run", "returns", "--timeline",
            "--profile", "small", "--speedup", "10000000", "--arrival", "burst",
            "--turn-interval-ms", "1", "--commit-every", "1", "--revisit-ms", "10",
            "--sessions-per-day", "quiet=1,medium=1,heavy=1,deferred=1")
        self.assertEqual(code, 0)
        events = list(read_rows(folder / "events.jsonl"))
        returns = [r for r in events if r.get("revisit_ms")]
        self.assertTrue(returns)
        for r in returns:
            self.assertGreaterEqual(r["idle_ms"], 9.99)
            self.assertEqual(r["resume_version"], 1)
            self.assertTrue(any(e["session"]==r["session"] and e.get("published_version")==1 for e in events))
        self.assertTrue((folder / "plots/time.csv").exists())
        self.assertIn("time_s", (folder / "plots/time.csv").read_text())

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
        # Every lane loses its stream, and a lost stream is never a query.
        self.assertEqual(row["failures"], len(list(read_rows(folder / "plan.jsonl"))))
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
