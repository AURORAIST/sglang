#!/usr/bin/env python3
"""E1 capacity experiment runner for MemT v3.2 frozen protocol.

Runs A/B/C/D configs with fresh server per run on the selected GPU, captures
startup memory audit and per-run metrics, and aggregates paired comparisons.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/home/lxy/infra/1211")
BENCH = ROOT / "memt-sglang/memledger_lab/bench"
PY = ROOT / ".venvs/memtsglang/bin/python"
PIPELINE = ROOT / "memt-sglang/memledger_lab/pipeline.py"
TRACE = Path(os.environ.get(
    "MEMT_EXPERIMENT_TRACE",
    str(ROOT / "dataset/traces/wildchat_0615_merged"),
))
PLAN = Path(os.environ.get(
    "MEMT_EXPERIMENT_PLAN",
    str(ROOT / "experiment-runs/wildchat-real-merged-plan"),
))
MODEL = Path(os.environ.get(
    "MEMT_EXPERIMENT_MODEL",
    str(ROOT / "models/MemT-1.0-Nano"),
))
PORT = int(os.environ.get("MEMT_EXPERIMENT_PORT", "30641"))
URL = f"http://127.0.0.1:{PORT}"
SLO_TTFT = float(os.environ.get("MEMT_EXPERIMENT_SLO_TTFT_MS", "120"))
SLO_GAP = float(os.environ.get("MEMT_EXPERIMENT_SLO_GAP_MS", "55"))
SESSION_BYTES = 41943040

# The runner must never select a GPU implicitly. Set MEMT_EXPERIMENT_GPU
# explicitly for each real-GPU run. This prevents an experiment from taking
# another user's device when the free-card inventory changes.
EXPERIMENT_GPU = os.environ.get("MEMT_EXPERIMENT_GPU")
if EXPERIMENT_GPU is not None and (
    not EXPERIMENT_GPU.isdigit() or "," in EXPERIMENT_GPU
):
    raise ValueError("MEMT_EXPERIMENT_GPU must be one physical GPU index")

MB = 1024 * 1024
GB = 1024 * 1024 * 1024

COMMON_ENV = {
    # Fixed converged protocol (docs/_spec/memt_few_slot_robustness_spec.md)
    "TP_SIZE": "1",
    "CUDA_VISIBLE_DEVICES": EXPERIMENT_GPU or "",
    "MAX_RUNNING": "40",
    "MAX_TOTAL_TOKENS": "131072",
    "PREFILL_TOKENS": "8192",
    "MEM_FRACTION": "0.86",  # TP1 adaptation on a single H20; noted in report
    "CHUNKED_PREFILL_SIZE": "512",
    "MEMT_MAX_SESSIONS": "40",
    "MEMT_MAX_INFLIGHT_COMMITS": "2",
    "MEMT_MIN_KV_TOKENS": "2048",
    "MEMT_CANDIDATE_SLOTS": "2",
    "MEMT_HOST_SLOTS": "32",
    "MEMT_KV_UNITS": "3477",
    "MEMT_POLICY": "vdq",
    "MEMT_SLOT_POLICY": "lazy",
    "MEMT_AUTO_EVICT": "1",
    "MEMT_MAX_HOST_STATE_BYTES": "1384120320",
    "MEMT_PREFILL_TILE": "256",
    "MEMT_EXPERIMENT_QUERY_CHUNKS": "1",
    "MEMT_DECODE_GRAPH": "1",
    "MEMT_DECODE_GRAPH_BS": "24",
    "MEMT_PREFILL_GRAPH": "1",
    "MEMT_PREFILL_GRAPH_BS": "128 256 512 1024 2048 4096 8192",
    "MEMT_PREFILL_GRAPH_MAX": "8192",
    "MEMT_KV_PRESSURE_RECLAIM": "1",
    "MEMT_FAIR_GUARD": "1",
    "MEMT_VDQ_RAW": "1",
    "MEMT_FAIR_SCHEDULING": "0",
    "MEMT_RESTORE_TENANT_FAIR": "0",
    "MEMT_RESTORE_CONCURRENCY": "1",
    "MEMT_RESTORE_RETRY_MS": "5",
    "MEMT_RESTORE_RETRY_MAX_MS": "25",
    "MEMT_RESTORE_ADMISSION_TIMEOUT_MS": "15000",
    "MEMT_PORT": str(PORT),
    "MEMT_PYTHON": str(PY),
    "MEMT_SGLANG_ROOT": str(ROOT / "sglang-0.5.16"),
    "MEMT_OVERLAY_ROOT": str(ROOT / "memt-sglang"),
}

CONFIGS = {
    "A": {
        "label": "A_static8",
        "budget": "8 Static",
        "slots": 8,
        "env": {
            "MEMT_RESIDENT_SLOTS": "8",
            "MEMT_GPU_STATE_AUTOSIZE": "0",
            "MEMT_ADAPTIVE_BUDGET": "0",
            "MEMT_MAX_GPU_STATE_BYTES": str(8 * SESSION_BYTES),
        },
    },
    "B": {
        "label": "B_static24",
        "budget": "24 Static",
        "slots": 24,
        "env": {
            "MEMT_RESIDENT_SLOTS": "24",
            "MEMT_GPU_STATE_AUTOSIZE": "0",
            "MEMT_ADAPTIVE_BUDGET": "0",
            "MEMT_MAX_GPU_STATE_BYTES": str(24 * SESSION_BYTES),
        },
    },
    "C": {
        "label": "C_adaptive8to24",
        "budget": "24 Adaptive 8->24",
        "slots": 24,
        "env": {
            "MEMT_RESIDENT_SLOTS": "8",
            "MEMT_GPU_STATE_AUTOSIZE": "1",
            "MEMT_MAX_GPU_STATE_BYTES": str(24 * SESSION_BYTES),
            "MEMT_ADAPTIVE_BUDGET": "1",
            "MEMT_ADAPTIVE_BUDGET_INITIAL_SLOTS": "8",
            "MEMT_ADAPTIVE_BUDGET_MIN_SLOTS": "8",
            "MEMT_ADAPTIVE_BUDGET_INTERVAL_MS": "200",
        },
    },
    "D": {
        "label": "D_static40",
        "budget": "40 Static",
        "slots": 40,
        "env": {
            "MEMT_RESIDENT_SLOTS": "40",
            "MEMT_GPU_STATE_AUTOSIZE": "0",
            "MEMT_ADAPTIVE_BUDGET": "0",
            "MEMT_MAX_GPU_STATE_BYTES": str(40 * SESSION_BYTES),
        },
    },
}


class E1Runner:
    Path = Path
    argparse = argparse
    datetime = datetime
    json = json
    os = os
    re = re
    shutil = shutil
    signal = signal
    statistics = statistics
    subprocess = subprocess
    sys = sys
    time = time
    timezone = timezone
    urllib = urllib
    BENCH = BENCH
    COMMON_ENV = COMMON_ENV
    EXPERIMENT_GPU = EXPERIMENT_GPU
    CONFIGS = CONFIGS
    GB = GB
    MB = MB
    MODEL = MODEL
    PIPELINE = PIPELINE
    PLAN = PLAN
    PORT = PORT
    PY = PY
    ROOT = ROOT
    SESSION_BYTES = SESSION_BYTES
    SLO_GAP = SLO_GAP
    SLO_TTFT = SLO_TTFT
    TRACE = TRACE
    URL = URL

    @staticmethod
    def now_iso() -> str:
        return E1Runner.datetime.now(E1Runner.timezone.utc).isoformat()



    @staticmethod
    def http_json(path: str, timeout: float = 5.0):
        with E1Runner.urllib.request.urlopen(f"{E1Runner.URL}{path}", timeout=timeout) as response:
            return E1Runner.json.load(response)



    @staticmethod
    def http_ok(path: str, timeout: float = 2.0) -> bool:
        try:
            with E1Runner.urllib.request.urlopen(f"{E1Runner.URL}{path}", timeout=timeout) as response:
                return response.status == 200
        except Exception:
            return False



    @staticmethod
    def nvidia_smi(gpu: str | None = None) -> dict:
        gpu = E1Runner.EXPERIMENT_GPU if gpu is None else gpu
        if not gpu:
            raise RuntimeError("MEMT_EXPERIMENT_GPU is required for nvidia-smi audit")
        cmd = [
            "nvidia-smi",
            "-i",
            gpu,
            "--query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
        out = E1Runner.subprocess.run(cmd, capture_output=True, text=True, check=False).stdout.strip()
        result = {"raw": out, "time": E1Runner.now_iso(), "gpu": gpu}
        parts = [p.strip() for p in out.split(",")]
        if len(parts) >= 7:
            result.update(
                {
                    "index": int(parts[0]),
                    "uuid": parts[1],
                    "name": parts[2],
                    "total_mib": float(parts[3]),
                    "used_mib": float(parts[4]),
                    "free_mib": float(parts[5]),
                    "utilization_gpu": float(parts[6]),
                    "total_bytes": int(float(parts[3]) * E1Runner.MB),
                    "used_bytes": int(float(parts[4]) * E1Runner.MB),
                    "free_bytes": int(float(parts[5]) * E1Runner.MB),
                }
            )
        return result



    @staticmethod
    def save_json(path: Path, payload) -> None:
        path.write_text(
            E1Runner.json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf8",
        )



    @staticmethod
    def parse_startup_audit(server_log: Path, capabilities: dict, before_smi: dict, ready_smi: dict) -> dict:
        text = server_log.read_text(encoding="utf8", errors="replace")
        audit = {
            "captured_at": E1Runner.now_iso(),
            "server_log_bytes": len(text.encode("utf8")),
            "gpu_before_start": before_smi,
            "gpu_after_ready": ready_smi,
            "capabilities_pools": (capabilities or {}).get("pools"),
            "capabilities_effective": ((capabilities or {}).get("capacity") or {}).get("effective"),
            "adaptive_budget": ((capabilities or {}).get("capacity") or {}).get("adaptive_budget"),
            "parsed": {},
            "raw_lines": {},
        }

        def lines(pattern: str):
            return [m.group(0) for m in E1Runner.re.finditer(pattern, text, E1Runner.re.MULTILINE)]

        # Model weights: take the last "Load weight end" line per rank.
        weight_lines = lines(r"^\[[^\n]*Load weight end[^\n]*$")
        by_rank = {}
        for line in weight_lines:
            rank_match = E1Runner.re.search(r"\[[^\]]*?(TP\d+)\]", line)
            rank = rank_match.group(1) if rank_match else "TP?"
            mem_match = E1Runner.re.search(r"mem usage=([\d.]+)\s*GB", line)
            elapsed_match = E1Runner.re.search(r"elapsed=([\d.]+)\s*s", line)
            if mem_match:
                by_rank[rank] = {
                    "line": line,
                    "mem_usage_gb": float(mem_match.group(1)),
                    "elapsed_s": float(elapsed_match.group(1)) if elapsed_match else None,
                }
        weight_total_gb = sum(v["mem_usage_gb"] for v in by_rank.values())
        audit["parsed"]["model_weights_per_rank"] = by_rank
        audit["parsed"]["model_weights_gb"] = round(weight_total_gb, 3)
        audit["parsed"]["model_weights_bytes"] = int(round(weight_total_gb * E1Runner.GB))

        state_lines = lines(r"^\[[^\n]*Memory state pool:[^\n]*$")
        state_match = E1Runner.re.search(
            r"Memory state pool:\s*(\d+)\s*bytes.*?free before=([\d.]+)\s*GiB,\s*free after=([\d.]+)\s*GiB",
            text,
        )
        audit["raw_lines"]["state_pool"] = state_lines[:4]
        if state_match:
            audit["parsed"]["memt_state_pool_bytes"] = int(state_match.group(1))
            audit["parsed"]["memt_state_pool_slots"] = round(int(state_match.group(1)) / E1Runner.SESSION_BYTES, 3)
            audit["parsed"]["state_pool_free_before_gib"] = float(state_match.group(2))
            audit["parsed"]["state_pool_free_after_gib"] = float(state_match.group(3))

        mamba_match = E1Runner.re.search(
            r"Mamba Cache is allocated\.\s*max_mamba_cache_size:\s*(\d+),\s*"
            r"conv_state size:\s*([\d.]+)GB,\s*ssm_state size:\s*([\d.]+)GB",
            text,
        )
        audit["raw_lines"]["mamba_cache"] = lines(r"^\[[^\n]*Mamba Cache is allocated[^\n]*$")[:4]
        if mamba_match:
            conv = float(mamba_match.group(2))
            ssm = float(mamba_match.group(3))
            audit["parsed"]["mamba_max_cache_size"] = int(mamba_match.group(1))
            audit["parsed"]["mamba_conv_state_gb"] = conv
            audit["parsed"]["mamba_ssm_state_gb"] = ssm
            audit["parsed"]["mamba_state_bytes"] = int(round((conv + ssm) * E1Runner.GB))

        kv_match = E1Runner.re.search(
            r"KV Cache is allocated\.\s*dtype:\s*([^,]+),\s*#tokens:\s*(\d+),\s*"
            r"K size:\s*([\d.]+)\s*GB,\s*V size:\s*([\d.]+)\s*GB",
            text,
        )
        audit["raw_lines"]["kv_cache"] = lines(r"^\[[^\n]*KV Cache is allocated[^\n]*$")[:4]
        if kv_match:
            k = float(kv_match.group(3))
            v = float(kv_match.group(4))
            audit["parsed"]["kv_dtype"] = kv_match.group(1)
            audit["parsed"]["kv_tokens_reserved"] = int(kv_match.group(2))
            audit["parsed"]["kv_k_gb"] = k
            audit["parsed"]["kv_v_gb"] = v
            audit["parsed"]["native_kv_cache_bytes"] = int(round((k + v) * E1Runner.GB))

        graphs = {}
        for phase, pattern in {
            "prefill": r"^\[[^\n]*Capture target prefill CUDA graph end[^\n]*$",
            "decode": r"^\[[^\n]*Capture target decode CUDA graph end[^\n]*$",
        }.items():
            glines = lines(pattern)
            audit["raw_lines"][f"{phase}_graph"] = glines[:4]
            vals = []
            for line in glines:
                m = E1Runner.re.search(r"mem usage=([\d.]+)\s*GB", line)
                if m:
                    vals.append(float(m.group(1)))
            graphs[phase] = vals
        graph_gb = sum(graphs.get("prefill", [])[:1]) + sum(graphs.get("decode", [])[:1])
        audit["parsed"]["graph_mem_prefill_gb_values"] = graphs.get("prefill", [])
        audit["parsed"]["graph_mem_decode_gb_values"] = graphs.get("decode", [])
        audit["parsed"]["graph_workspace_bytes_upper"] = int(
            round((sum(graphs.get("prefill", [])) + sum(graphs.get("decode", []))) * E1Runner.GB)
        )
        audit["parsed"]["graph_workspace_bytes_primary"] = int(round(graph_gb * E1Runner.GB))

        available_match = E1Runner.re.search(r"available_gpu_mem=([\d.]+)\s*GB", text)
        if available_match:
            audit["parsed"]["available_gpu_mem_gb"] = float(available_match.group(1))
        pool_end_match = E1Runner.re.search(r"Memory pool end\.\s*avail mem=([\d.]+)\s*GB", text)
        if pool_end_match:
            audit["parsed"]["memory_pool_end_avail_gb"] = float(pool_end_match.group(1))

        cap_match = E1Runner.re.search(
            r"memt capacity:\s*sessions=(\d+)\s+gpu_slots=(\d+)\s+resident_cap=(\d+)\s+"
            r"host_slots=(\d+)\s+host_bytes=(\d+)\s+session_bytes=(\d+)\s+kv_units=(\d+)",
            text,
        )
        audit["raw_lines"]["capacity"] = lines(r"^\[[^\n]*memt capacity:[^\n]*$")[:4]
        if cap_match:
            audit["parsed"]["capacity_line"] = {
                "sessions": int(cap_match.group(1)),
                "gpu_slots": int(cap_match.group(2)),
                "resident_cap": int(cap_match.group(3)),
                "host_slots": int(cap_match.group(4)),
                "host_bytes": int(cap_match.group(5)),
                "session_bytes": int(cap_match.group(6)),
                "kv_units": int(cap_match.group(7)),
            }

        audit["raw_lines"]["fair_guard"] = lines(r"^\[[^\n]*MemT fair guard enabled[^\n]*$")[:4]
        audit["raw_lines"]["host_pool_raised"] = lines(r"^\[[^\n]*memt host pool raised[^\n]*$")[:4]
        audit["raw_lines"]["adaptive_budget"] = lines(r"^\[[^\n]*adaptive budget[^\n]*$")[:8]

        native_total = audit["parsed"].get("native_kv_cache_bytes", 0) + audit["parsed"].get(
            "mamba_state_bytes", 0
        )
        audit["parsed"]["native_kv_plus_mamba_reserved_bytes"] = native_total

        # Observed accounting from nvidia-smi after ready.
        if "used_bytes" in ready_smi:
            accounted = (
                audit["parsed"].get("model_weights_bytes", 0)
                + audit["parsed"].get("memt_state_pool_bytes", 0)
                + native_total
                + audit["parsed"].get("graph_workspace_bytes_primary", 0)
            )
            used = ready_smi["used_bytes"]
            audit["parsed"]["observed_gpu_used_bytes"] = used
            audit["parsed"]["observed_gpu_free_bytes"] = ready_smi.get("free_bytes")
            audit["parsed"]["accounted_weights_state_kv_graph_bytes"] = accounted
            audit["parsed"]["residual_used_bytes_runtime_cuda_context"] = used - accounted
            audit["parsed"]["residual_free_bytes_safety_headroom"] = ready_smi.get("free_bytes")

        # Effective capacity interpretation.
        eff = audit.get("capabilities_effective") or {}
        if eff:
            session_bytes = eff.get("session_bytes") or E1Runner.SESSION_BYTES
            pool_bytes = audit["parsed"].get("memt_state_pool_bytes")
            audit["parsed"]["session_bytes"] = session_bytes
            audit["parsed"]["candidate_bytes_from_capabilities"] = eff.get("candidate_state_bytes")
            audit["parsed"]["published_state_bytes_from_capabilities"] = eff.get("published_state_bytes")
            audit["parsed"]["c_eff_published_budget_slots"] = eff.get("published_budget_slots")
            audit["parsed"]["c_eff_effective_resident_slots"] = eff.get("resident_slots")
            audit["parsed"]["c_eff_state_budget_slots"] = eff.get("state_budget_slots")
            if pool_bytes:
                audit["parsed"]["state_pool_slots_from_audit"] = round(pool_bytes / session_bytes, 3)
        return audit



    @staticmethod
    def validate_capabilities(cfg_id: str, capabilities: dict) -> dict:
        cfg = E1Runner.CONFIGS[cfg_id]
        pools = capabilities.get("pools") or {}
        eff = ((capabilities.get("capacity") or {}).get("effective") or {})
        adaptive = ((capabilities.get("capacity") or {}).get("adaptive_budget") or {})
        expected_slots = cfg["slots"]
        problems = []

        if pools.get("resident_slots") != (8 if cfg_id in ("A", "C") else expected_slots):
            problems.append(f"declared resident_slots={pools.get('resident_slots')} expected={8 if cfg_id in ('A','C') else expected_slots}")
        if eff.get("resident_slots") != expected_slots:
            problems.append(f"effective resident_slots={eff.get('resident_slots')} expected={expected_slots}")
        if eff.get("state_budget_bytes") != expected_slots * E1Runner.SESSION_BYTES:
            problems.append(
                f"state_budget_bytes={eff.get('state_budget_bytes')} expected={expected_slots * E1Runner.SESSION_BYTES}"
            )
        if eff.get("state_budget_slots") != expected_slots:
            problems.append(f"state_budget_slots={eff.get('state_budget_slots')} expected={expected_slots}")
        expected_autosize = cfg_id == "C"
        if bool(eff.get("state_autosize")) != expected_autosize:
            problems.append(f"state_autosize={eff.get('state_autosize')} expected={expected_autosize}")

        if cfg_id == "C":
            if not adaptive.get("enabled"):
                problems.append("adaptive_budget not enabled")
            if adaptive.get("min_slots") != 8 or adaptive.get("max_slots") != 24:
                problems.append(f"adaptive min/max={adaptive.get('min_slots')}/{adaptive.get('max_slots')} expected 8/24")
            if eff.get("published_budget_slots") != 8:
                problems.append(f"adaptive initial published_budget_slots={eff.get('published_budget_slots')} expected 8")
        else:
            if adaptive.get("enabled"):
                problems.append("adaptive_budget unexpectedly enabled")
            if eff.get("published_budget_slots") != expected_slots:
                problems.append(
                    f"published_budget_slots={eff.get('published_budget_slots')} expected={expected_slots}"
                )

        return {
            "config": cfg_id,
            "expected_effective_slots": expected_slots,
            "expected_autosize": expected_autosize,
            "checked_at": E1Runner.now_iso(),
            "problems": problems,
            "ok": not problems,
        }



    @staticmethod
    def stop_server(proc: subprocess.Popen | None, run_dir: Path) -> None:
        if proc is None:
            return
        if proc.poll() is None:
            try:
                E1Runner.os.killpg(E1Runner.os.getpgid(proc.pid), E1Runner.signal.SIGTERM)
            except ProcessLookupError:
                pass
            for _ in range(30):
                if proc.poll() is not None:
                    break
                E1Runner.time.sleep(1)
            if proc.poll() is None:
                try:
                    E1Runner.os.killpg(E1Runner.os.getpgid(proc.pid), E1Runner.signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=10)
        for _ in range(30):
            if not E1Runner.http_ok("/health"):
                break
            E1Runner.time.sleep(1)
        E1Runner.save_json(run_dir / "server_exit.json", {"returncode": proc.poll(), "stopped_at": E1Runner.now_iso()})



    @staticmethod
    def start_server(cfg_id: str, run_dir: Path):
        cfg = E1Runner.CONFIGS[cfg_id]
        env = E1Runner.os.environ.copy()
        env.update(E1Runner.COMMON_ENV)
        env.update(cfg["env"])
        env["MEMT_STATE_DIRECTORY"] = str(run_dir / "memt-state")
        run_dir.mkdir(parents=True, exist_ok=True)
        if E1Runner.http_ok("/health"):
            raise RuntimeError(f"port {E1Runner.PORT} already has a healthy server; refusing to start")

        before_smi = E1Runner.nvidia_smi()
        log_path = run_dir / "server.log"
        log_handle = log_path.open("wb")
        cmd = ["bash", str(E1Runner.BENCH / "scripts/start_nano.sh"), str(E1Runner.MODEL)]
        started_at = E1Runner.now_iso()
        proc = E1Runner.subprocess.Popen(
            cmd,
            cwd=str(E1Runner.BENCH),
            env=env,
            stdout=log_handle,
            stderr=E1Runner.subprocess.STDOUT,
            start_new_session=True,
        )
        E1Runner.save_json(
            run_dir / "launch.json",
            {
                "config": cfg_id,
                "label": cfg["label"],
                "budget": cfg["budget"],
                "started_at": started_at,
                "command": cmd,
                "cwd": str(E1Runner.BENCH),
                "port": E1Runner.PORT,
                "url": E1Runner.URL,
                "env": {k: env[k] for k in sorted(env) if k.startswith(("MEMT_", "TP_", "CUDA_", "MAX_", "PREFILL_", "CHUNKED_", "MEM_"))},
                "gpu_before_start": before_smi,
            },
        )
        deadline = E1Runner.time.time() + 300
        while E1Runner.time.time() < deadline:
            if proc.poll() is not None:
                log_handle.flush()
                tail = log_path.read_text(encoding="utf8", errors="replace")[-4000:]
                E1Runner.save_json(run_dir / "start_failure.json", {"returncode": proc.poll(), "log_tail": tail})
                raise RuntimeError(f"server exited during startup with {proc.poll()}: {tail[-800:]}")
            if E1Runner.http_ok("/health"):
                break
            E1Runner.time.sleep(2)
        else:
            E1Runner.stop_server(proc, run_dir)
            log_handle.close()
            raise RuntimeError("server did not become healthy within 300s")

        ready_at = E1Runner.now_iso()
        ready_smi = E1Runner.nvidia_smi()
        capabilities = E1Runner.http_json("/memt/capabilities")
        stats = E1Runner.http_json("/memt/stats")
        E1Runner.save_json(run_dir / "capabilities_initial.json", capabilities)
        E1Runner.save_json(run_dir / "server_stats_initial.json", stats)
        E1Runner.save_json(run_dir / "gpu_after_ready.json", ready_smi)
        E1Runner.save_json(run_dir / "gpu_before_start.json", before_smi)

        log_handle.flush()
        audit = E1Runner.parse_startup_audit(log_path, capabilities, before_smi, ready_smi)
        audit["started_at"] = started_at
        audit["ready_at"] = ready_at
        audit["startup_seconds"] = (
            E1Runner.datetime.fromisoformat(ready_at) - E1Runner.datetime.fromisoformat(started_at)
        ).total_seconds()
        validation = E1Runner.validate_capabilities(cfg_id, capabilities)
        audit["capacity_validation"] = validation
        E1Runner.save_json(run_dir / "startup_audit.json", audit)
        return proc, log_handle, audit



    @staticmethod
    def read_events(events_path: Path):
        events = []
        with events_path.open(encoding="utf8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    events.append(E1Runner.json.loads(line))
        return events



    @staticmethod
    def build_metrics_and_calibration(run_dir: Path, cfg_id: str, round_idx: int) -> dict:
        data = run_dir / "data"
        run_meta = E1Runner.json.loads((data / "run.json").read_text())
        summary = E1Runner.json.loads((data / "summary.json").read_text())
        all_row = next((row for row in summary.get("rows", []) if row.get("scope") == "all"), {})
        plan = E1Runner.json.loads((data / "plan.json").read_text())
        counts = plan.get("counts") or {}
        planned_queries = int(counts.get("query") or 0)
        planned_commits = int(counts.get("commit") or 0)
        events = E1Runner.read_events(data / "events.jsonl")
        query_events = [e for e in events if e.get("op") == "query"]
        commit_events = [e for e in events if e.get("op") == "commit"]

        completed = 0
        slo_ttft = 0
        slo_gap = 0
        slo_joint = 0
        effective = 0
        for q in query_events:
            ttft = q.get("ttft_ms")
            gaps = q.get("gaps_ms") or []
            max_gap = max(gaps) if gaps else 0.0
            ok = bool(q.get("ok"))
            out_tokens = int(q.get("output_tokens") or 0)
            is_completed = ok and out_tokens > 0
            t_ok = ttft is not None and float(ttft) <= E1Runner.SLO_TTFT
            g_ok = max_gap <= E1Runner.SLO_GAP
            if is_completed:
                completed += 1
            if t_ok:
                slo_ttft += 1
            if g_ok:
                slo_gap += 1
            if t_ok and g_ok:
                slo_joint += 1
                if is_completed:
                    effective += 1

        denom = planned_queries or len(query_events) or 1
        metrics = {
            "config": cfg_id,
            "round": round_idx,
            "collected_at": E1Runner.now_iso(),
            "source_summary": str(data / "summary.json"),
            "planned_queries": planned_queries,
            "planned_commits": planned_commits,
            "queries_executed": len(query_events),
            "commits_executed": len(commit_events),
            "queries_missing": max(0, planned_queries - len(query_events)),
            "commits_missing": max(0, planned_commits - len(commit_events)),
            "queries_completed": completed,
            "failures": all_row.get("failures"),
            "timeouts": all_row.get("timeouts"),
            "skipped": all_row.get("skipped"),
            "R_reject": None,
            "R_cancel": None,
            "R_timeout": all_row.get("timeouts"),
            "R_error": all_row.get("failures"),
            "outcome_decomposition_note": "current runtime lacks separate reject/cancel/error counters; failures/timeouts/missing retained",
            "C_SLO_planned": round(slo_joint / denom, 6),
            "C_TTFT_planned": round(slo_ttft / denom, 6),
            "C_gap_planned": round(slo_gap / denom, 6),
            "C_complete_planned": round(completed / denom, 6),
            "C_effective_planned": round(effective / denom, 6),
            "summary": {
                k: all_row.get(k)
                for k in (
                    "queries",
                    "commits",
                    "failures",
                    "timeouts",
                    "skipped",
                    "ttft_p50_ms",
                    "ttft_p95_ms",
                    "itl_p99_ms",
                    "stream_gap_p99_ms",
                    "gaps_over_200ms",
                    "gaps_over_400ms",
                    "stalled_queries",
                    "stalls_over_400ms",
                    "commit_p95_ms",
                    "commit_tps",
                    "migrations",
                    "migration_ms",
                    "migration_group_bytes",
                    "token_hit_rate",
                    "cached_token_fraction",
                    "kv_resets",
                    "slo_profile",
                    "slo_ttft_target_ms",
                    "slo_gap_target_ms",
                    "slo_queries",
                    "slo_attaining_queries",
                    "slo_attainment_rate",
                    "slo_ttft_attainment_rate",
                    "slo_gap_attainment_rate",
                    "slo_goodput_qps",
                    "fairness_tenants",
                    "fairness_worst_tenant_slo_rate",
                    "interference_worst_tenant_p95_ratio",
                    "timeline_sessions_planned",
                    "timeline_sessions_completed",
                    "timeline_queries_planned",
                    "timeline_queries_unfinished",
                    "timeline_sessions_active_p95",
                    "timeline_drain_ms",
                    "qps",
                    "output_tps",
                )
            },
            "run_meta": {
                "complete": run_meta.get("complete"),
                "seconds": run_meta.get("seconds"),
                "failures": run_meta.get("failures"),
                "plan": run_meta.get("plan"),
                "slo_contract": run_meta.get("slo_contract"),
                "configuration_sha256": (run_meta.get("configuration") or {}).get("sha256"),
            },
        }

        # Calibration sample retention for later epsilon join (actuals + context).
        calib_rows = []
        for q in query_events:
            gaps = q.get("gaps_ms") or []
            calib_rows.append(
                {
                    "config": cfg_id,
                    "round": round_idx,
                    "op": "query",
                    "tenant": q.get("tenant"),
                    "session": q.get("session"),
                    "turn": q.get("turn"),
                    "group": q.get("group"),
                    "bucket": q.get("bucket"),
                    "input_tokens": q.get("input_tokens"),
                    "output_tokens": q.get("output_tokens"),
                    "resident_before": q.get("resident_before"),
                    "ttft_ms": q.get("ttft_ms"),
                    "duration_ms": q.get("duration_ms"),
                    "gaps_ms": gaps,
                    "max_gap_ms": max(gaps) if gaps else 0.0,
                    "mean_gap_ms": (sum(gaps) / len(gaps)) if gaps else 0.0,
                    "ok": q.get("ok"),
                    "finish": q.get("finish"),
                    "predicted_ttft_ms": q.get("planned_ttft_ms"),
                    "prediction_fields_present": q.get("planned_ttft_ms") is not None,
                }
            )
        for c in commit_events:
            calib_rows.append(
                {
                    "config": cfg_id,
                    "round": round_idx,
                    "op": "commit",
                    "tenant": c.get("tenant"),
                    "session": c.get("session"),
                    "turn": c.get("turn"),
                    "input_tokens": c.get("input_tokens"),
                    "prefills": c.get("prefills"),
                    "chain_rows": c.get("chain_rows"),
                    "duration_ms": c.get("duration_ms"),
                    "ok": c.get("ok"),
                    "published_version": c.get("published_version"),
                    "prediction_fields_present": False,
                }
            )
        with (run_dir / "calibration_samples.jsonl").open("w", encoding="utf8") as handle:
            for row in calib_rows:
                handle.write(E1Runner.json.dumps(row, ensure_ascii=False) + "\n")
        metrics["calibration_samples"] = str(run_dir / "calibration_samples.jsonl")
        metrics["calibration_query_rows"] = len(query_events)
        metrics["calibration_commit_rows"] = len(commit_events)

        E1Runner.save_json(run_dir / "metrics.json", metrics)
        return metrics



    @staticmethod
    def run_one(cfg_id: str, round_idx: int, root: Path, preflight: bool = False) -> dict:
        cfg = E1Runner.CONFIGS[cfg_id]
        base = root / ("preflight" if preflight else f"round-{round_idx:02d}") / cfg_id
        base.mkdir(parents=True, exist_ok=True)
        proc = None
        log_handle = None
        record = {"config": cfg_id, "label": cfg["label"], "budget": cfg["budget"], "round": round_idx, "started_at": E1Runner.now_iso()}
        try:
            proc, log_handle, audit = E1Runner.start_server(cfg_id, base)
            validation = audit["capacity_validation"]
            record["startup_audit"] = str(base / "startup_audit.json")
            record["capacity_validation"] = validation
            if not validation["ok"]:
                raise RuntimeError(f"capacity validation failed for {cfg_id}: {validation['problems']}")
            if preflight:
                record["status"] = "preflight_ok"
                E1Runner.save_json(base / "preflight.json", record)
                return record
            data_dir = base / "data"
            if data_dir.exists():
                raise RuntimeError(f"output already exists: {data_dir}")
            cmd = [
                str(E1Runner.PY),
                str(E1Runner.PIPELINE),
                "run",
                "--url",
                E1Runner.URL,
                "--trace",
                str(E1Runner.TRACE),
                "--plan",
                str(E1Runner.PLAN),
                "--out",
                str(data_dir),
                "--label",
                f"e1-{cfg_id}-r{round_idx:02d}",
                "--timeout",
                "300",
                "--slo-profile",
                "fixed",
                "--slo-ttft-ms",
                str(E1Runner.SLO_TTFT),
                "--slo-gap-ms",
                str(E1Runner.SLO_GAP),
            ]
            run_env = E1Runner.os.environ.copy()
            run_env["PYTHONPATH"] = str(E1Runner.ROOT / "sglang-0.5.16/python")
            work_started = E1Runner.time.time()
            with (base / "pipeline.log").open("w", encoding="utf8") as plog:
                result = E1Runner.subprocess.run(
                    cmd,
                    cwd=str(E1Runner.ROOT),
                    env=run_env,
                    stdout=plog,
                    stderr=E1Runner.subprocess.STDOUT,
                    timeout=2400,
                )
            record["pipeline_returncode"] = result.returncode
            record["workload_seconds"] = round(E1Runner.time.time() - work_started, 3)
            if result.returncode != 0:
                tail = (base / "pipeline.log").read_text(encoding="utf8", errors="replace")[-3000:]
                record["status"] = "pipeline_failed"
                record["log_tail"] = tail
                raise RuntimeError(f"pipeline failed rc={result.returncode}: {tail[-800:]}")
            after_caps = E1Runner.http_json("/memt/capabilities")
            after_stats = E1Runner.http_json("/memt/stats")
            E1Runner.save_json(base / "capabilities_after.json", after_caps)
            E1Runner.save_json(base / "server_stats_after.json", after_stats)
            E1Runner.save_json(base / "gpu_after_workload.json", E1Runner.nvidia_smi())
            metrics = E1Runner.build_metrics_and_calibration(base, cfg_id, round_idx)
            record["status"] = "ok"
            record["metrics"] = metrics
            record["adaptive_budget_after"] = ((after_caps.get("capacity") or {}).get("adaptive_budget"))
            record["capacity_after"] = ((after_caps.get("capacity") or {}).get("effective"))
            record["finished_at"] = E1Runner.now_iso()
            E1Runner.save_json(base / "run_record.json", record)
            return record
        except Exception as exc:
            record["status"] = "error"
            record["error"] = f"{type(exc).__name__}: {exc}"
            record.setdefault("finished_at", E1Runner.now_iso())
            E1Runner.save_json(base / "run_record.json", record)
            raise
        finally:
            if proc is not None and not preflight:
                E1Runner.stop_server(proc, base)
                E1Runner.save_json(base / "gpu_after_stop.json", E1Runner.nvidia_smi())
                E1Runner.time.sleep(5)
            elif proc is not None and preflight:
                E1Runner.stop_server(proc, base)
                E1Runner.save_json(base / "gpu_after_stop.json", E1Runner.nvidia_smi())
                E1Runner.time.sleep(5)
            if log_handle is not None:
                log_handle.close()



    @staticmethod
    def aggregate(root: Path, rounds: list[int]) -> None:
        records = []
        for round_idx in rounds:
            for cfg_id in E1Runner.CONFIGS:
                rp = root / f"round-{round_idx:02d}" / cfg_id / "run_record.json"
                if rp.exists():
                    rec = E1Runner.json.loads(rp.read_text())
                    rec["round"] = round_idx
                    rec["config"] = cfg_id
                    records.append(rec)
        E1Runner.save_json(root / "all_run_records.json", records)

        metric_keys = [
            "C_SLO_planned",
            "C_TTFT_planned",
            "C_gap_planned",
            "C_complete_planned",
            "C_effective_planned",
        ]
        summary_keys = [
            "ttft_p50_ms",
            "ttft_p95_ms",
            "itl_p99_ms",
            "stream_gap_p99_ms",
            "gaps_over_200ms",
            "gaps_over_400ms",
            "stalled_queries",
            "commit_p95_ms",
            "migrations",
            "migration_ms",
            "token_hit_rate",
            "slo_attainment_rate",
            "slo_ttft_attainment_rate",
            "slo_gap_attainment_rate",
            "failures",
            "timeouts",
            "skipped",
            "queries",
        ]

        per_config = {}
        for cfg_id in E1Runner.CONFIGS:
            cfg_recs = [r for r in records if r.get("config") == cfg_id and r.get("status") == "ok"]
            cfg_summary = {"label": E1Runner.CONFIGS[cfg_id]["label"], "budget": E1Runner.CONFIGS[cfg_id]["budget"], "rounds": []}
            for rec in cfg_recs:
                m = rec["metrics"]
                flat = {k: m.get(k) for k in metric_keys}
                flat.update({f"summary.{k}": m.get("summary", {}).get(k) for k in summary_keys})
                flat["round"] = rec["round"]
                flat["seconds"] = m["run_meta"].get("seconds")
                flat["startup_seconds"] = (rec.get("startup_audit") and E1Runner.json.loads(E1Runner.Path(rec["startup_audit"]).read_text()).get("startup_seconds"))
                flat["adaptive_budget_after"] = rec.get("adaptive_budget_after")
                flat["capacity_after"] = rec.get("capacity_after")
                cfg_summary["rounds"].append(flat)
            numeric_keys = []
            if cfg_summary["rounds"]:
                numeric_keys = [
                    k
                    for k, v in cfg_summary["rounds"][0].items()
                    if isinstance(v, (int, float)) and k != "round"
                ]
            stats = {}
            for key in numeric_keys:
                vals = [r[key] for r in cfg_summary["rounds"] if isinstance(r.get(key), (int, float))]
                if vals:
                    stats[key] = {
                        "n": len(vals),
                        "median": round(E1Runner.statistics.median(vals), 6),
                        "min": round(min(vals), 6),
                        "max": round(max(vals), 6),
                        "values": [round(v, 6) for v in vals],
                    }
            cfg_summary["stats"] = stats
            per_config[cfg_id] = cfg_summary

        # Paired differences per round for A<->B, B<->D, B<->C.
        comparisons = {}
        for left, right in (("A", "B"), ("B", "D"), ("B", "C")):
            diffs = []
            left_by_round = {r["round"]: r for r in per_config[left]["rounds"]}
            right_by_round = {r["round"]: r for r in per_config[right]["rounds"]}
            for rnd in sorted(set(left_by_round) & set(right_by_round)):
                l = left_by_round[rnd]
                r = right_by_round[rnd]
                row = {"round": rnd}
                for key in metric_keys:
                    row[key] = round((r.get(key) or 0) - (l.get(key) or 0), 6)
                for sk in summary_keys:
                    full = f"summary.{sk}"
                    if isinstance(l.get(full), (int, float)) and isinstance(r.get(full), (int, float)):
                        row[full] = round(r[full] - l[full], 6)
                diffs.append(row)
            comp_stats = {}
            if diffs:
                for key in diffs[0]:
                    if key == "round":
                        continue
                    vals = [d[key] for d in diffs if d.get(key) is not None]
                    if vals:
                        comp_stats[key] = {
                            "n": len(vals),
                            "median": round(E1Runner.statistics.median(vals), 6),
                            "min": round(min(vals), 6),
                            "max": round(max(vals), 6),
                            "values": [round(v, 6) for v in vals],
                        }
            comparisons[f"{left}<->{right}"] = {"definition": f"{right} minus {left}", "pairs": diffs, "stats": comp_stats}

        aggregate = {
            "schema": "memt-e1-capacity-v1",
            "generated_at": E1Runner.now_iso(),
            "protocol": {
                "report_version": "v3.2 (83-page experimental boundary/execution freeze)",
                "configs": {k: {"label": v["label"], "budget": v["budget"]} for k, v in E1Runner.CONFIGS.items()},
                "round_order": "cyclic Latin square per round; fresh server per config/run",
                "rounds": rounds,
                "deviation": "TP_SIZE=1 on single dedicated GPU3, MEM_FRACTION=0.86; frozen baseline previously TP2/0.6 because only one GPU was free",
                "common_env": E1Runner.COMMON_ENV,
            },
            "per_config": per_config,
            "comparisons": comparisons,
        }
        E1Runner.save_json(root / "e1_aggregate.json", aggregate)



    @staticmethod
    def write_summary_md(root: Path, aggregate: dict) -> None:
        lines = []
        lines.append("# MemT v3.2 E1 Capacity Experiment\n")
        lines.append(f"Generated: {aggregate['generated_at']}\n")
        lines.append("## Protocol and deviation\n")
        lines.append(
            "- Configs: A=8 Static, B=24 Static, C=24 Adaptive 8->24, D=40 Static; "
            "same trace `wildchat_0615_merged`, canonical plan, SLO fixed TTFT<=120ms / gap<=55ms.\n"
        )
        lines.append(
            "- Fresh server per config/run, cyclic order per round; startup audit, capabilities, "
            "nvidia-smi before/ready/after workload, and per-query/commit calibration samples are saved.\n"
        )
        lines.append(
            "- **Resource deviation**: frozen baseline used TP2 and MEM_FRACTION=0.6; this run uses "
            "TP1 + MEM_FRACTION=0.86 on dedicated GPU3 because only one GPU was free. All four configs "
            "share this environment, so internal paired comparisons remain controlled, but absolute latency "
            "is not directly comparable to earlier TP2 runs.\n"
        )
        lines.append("\n## Per-config median/range\n")
        keys = [
            ("summary.ttft_p50_ms", "TTFT p50 ms"),
            ("summary.ttft_p95_ms", "TTFT p95 ms"),
            ("summary.commit_p95_ms", "Commit p95 ms"),
            ("summary.migrations", "Migrations"),
            ("summary.migration_ms", "Migration total ms"),
            ("summary.gaps_over_200ms", "Gaps >200ms"),
            ("summary.slo_attainment_rate", "Joint SLO (summary)"),
            ("C_SLO_planned", "C^SLO planned denom"),
            ("C_TTFT_planned", "C^TTFT planned denom"),
            ("C_gap_planned", "C^gap planned denom"),
            ("C_complete_planned", "C^complete"),
            ("C_effective_planned", "C^effective"),
            ("summary.token_hit_rate", "Token hit rate"),
            ("summary.failures", "Failures"),
            ("summary.timeouts", "Timeouts"),
        ]
        for cfg_id in ("A", "B", "C", "D"):
            info = aggregate["per_config"].get(cfg_id, {})
            lines.append(f"\n### {cfg_id}: {info.get('label')} ({info.get('budget')})\n")
            lines.append("| Metric | n | Median | Min | Max | Values |\n|---|---:|---:|---:|---:|---|\n")
            stats = info.get("stats", {})
            for key, name in keys:
                st = stats.get(key)
                if not st:
                    continue
                vals = ", ".join(f"{v:.4g}" for v in st["values"])
                lines.append(
                    f"| {name} | {st['n']} | {st['median']:.4g} | {st['min']:.4g} | {st['max']:.4g} | [{vals}] |\n"
                )
        lines.append("\n## Paired comparisons (median of paired deltas)\n")
        for pair, comp in aggregate["comparisons"].items():
            lines.append(f"\n### {pair} ({comp['definition']})\n")
            lines.append("| Metric | Median delta | Min | Max |\n|---|---:|---:|---:|\n")
            for key in (
                "summary.ttft_p50_ms",
                "summary.ttft_p95_ms",
                "summary.commit_p95_ms",
                "summary.migrations",
                "summary.migration_ms",
                "summary.gaps_over_200ms",
                "summary.slo_attainment_rate",
                "C_effective_planned",
            ):
                st = comp["stats"].get(key)
                if st:
                    lines.append(f"| {key} | {st['median']:.4g} | {st['min']:.4g} | {st['max']:.4g} |\n")
        lines.append(
            "\n## Caveats\n"
            "- Current runtime does not separately emit reject/cancel/error counters; "
            "failures/timeouts/missing are recorded and outcome decomposition fields are marked null.\n"
            "- Prediction fields for epsilon calibration are not yet emitted per request; "
            "per-query/commit actuals and context are retained in `calibration_samples.jsonl` for later join.\n"
            "- Startup memory audit fields are captured per run; effective `C_eff` and adaptive controller "
            "state are in each run's `startup_audit.json` and `capabilities_*.json`.\n"
        )
        (root / "E1_REPORT.md").write_text("".join(lines), encoding="utf8")



    @staticmethod
    def main() -> int:
        parser = E1Runner.argparse.ArgumentParser()
        parser.add_argument("--root", type=E1Runner.Path, required=True)
        parser.add_argument("--rounds", default="1,2,3")
        parser.add_argument("--order", default="cyclic", choices=["cyclic", "ABCD"])
        parser.add_argument("--preflight", action="store_true")
        parser.add_argument("--configs", default="A,B,C,D")
        parser.add_argument("--skip-existing", action="store_true")
        args = parser.parse_args()
        if not E1Runner.EXPERIMENT_GPU:
            raise RuntimeError(
                "Set MEMT_EXPERIMENT_GPU explicitly before starting a real-GPU experiment"
            )
        for label, path in (("trace", E1Runner.TRACE), ("plan", E1Runner.PLAN),
                            ("model", E1Runner.MODEL)):
            if not path.exists():
                raise FileNotFoundError(f"{label} does not exist: {path}")
        root = args.root.resolve()
        root.mkdir(parents=True, exist_ok=True)
        E1Runner.save_json(
            root / "e1_protocol.json",
            {
                "created_at": E1Runner.now_iso(),
                "rounds": args.rounds,
                "order": args.order,
                "configs": E1Runner.CONFIGS,
                "common_env": E1Runner.COMMON_ENV,
                "trace": str(E1Runner.TRACE),
                "plan": str(E1Runner.PLAN),
            },
        )
        configs = [c.strip().upper() for c in args.configs.split(",") if c.strip()]
        unknown = [c for c in configs if c not in E1Runner.CONFIGS]
        if unknown:
            raise ValueError(f"unknown config(s): {unknown}; available={sorted(E1Runner.CONFIGS)}")
        if not configs:
            raise ValueError("--configs must select at least one config")
        if args.preflight:
            results = []
            for cfg_id in configs:
                print(f"[preflight] {cfg_id} {E1Runner.now_iso()}", flush=True)
                try:
                    rec = E1Runner.run_one(cfg_id, 0, root, preflight=True)
                    results.append(rec)
                    print(f"[preflight-ok] {cfg_id}", flush=True)
                except Exception as exc:
                    print(f"[preflight-error] {cfg_id}: {exc}", flush=True)
                    E1Runner.save_json(root / "preflight_results.json", results)
                    return 1
            E1Runner.save_json(root / "preflight_results.json", results)
            return 0

        rounds = [int(x) for x in args.rounds.split(",") if x.strip()]
        orders = {
            1: ["A", "B", "C", "D"],
            2: ["B", "C", "D", "A"],
            3: ["C", "D", "A", "B"],
        }
        failures = []
        for round_idx in rounds:
            full_order = orders.get(round_idx, [f for f in ("D", "A", "B", "C")]) if args.order == "cyclic" else ["A", "B", "C", "D"]
            order = [cfg_id for cfg_id in full_order if cfg_id in configs]
            for cfg_id in order:
                base = root / f"round-{round_idx:02d}" / cfg_id
                if args.skip_existing and (base / "run_record.json").exists():
                    rec = E1Runner.json.loads((base / "run_record.json").read_text())
                    if rec.get("status") == "ok":
                        print(f"[skip] round={round_idx} {cfg_id}", flush=True)
                        continue
                print(f"[run] round={round_idx} config={cfg_id} order={order} {E1Runner.now_iso()}", flush=True)
                try:
                    rec = E1Runner.run_one(cfg_id, round_idx, root, preflight=False)
                    print(
                        f"[ok] round={round_idx} config={cfg_id} ttft_p95={rec['metrics']['summary'].get('ttft_p95_ms')} "
                        f"C_eff={rec['metrics']['C_effective_planned']} seconds={rec['workload_seconds']}",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"[error] round={round_idx} config={cfg_id}: {exc}", flush=True)
                    failures.append({"round": round_idx, "config": cfg_id, "error": str(exc)})
                    E1Runner.save_json(root / "failures.json", failures)
                    E1Runner.aggregate(root, [r for r in rounds if r <= round_idx])
                    E1Runner.write_summary_md(root, E1Runner.json.loads((root / "e1_aggregate.json").read_text()))
                    return 1
            E1Runner.aggregate(root, [r for r in rounds if r <= round_idx])
        E1Runner.aggregate(root, rounds)
        aggregate_payload = E1Runner.json.loads((root / "e1_aggregate.json").read_text())
        E1Runner.write_summary_md(root, aggregate_payload)
        print(f"[done] {root} {E1Runner.now_iso()}", flush=True)
        return 0



if __name__ == "__main__":
    raise SystemExit(E1Runner.main())
