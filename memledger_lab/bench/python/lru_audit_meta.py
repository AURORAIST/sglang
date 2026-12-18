"""Describe one audit run: the tree, the card, the switches and the trace."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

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


def gpu_name(index):
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        parts = [item.strip() for item in line.split(",")]
        if parts and parts[0] == str(index) and len(parts) > 1:
            return parts[1]
    return None


def observed_rows(client_log):
    """Largest resident row count any slot reported, as the pool's real size."""
    best = None
    path = Path(client_log)
    if not path.is_file():
        return None
    for line in path.read_text(encoding="utf8").splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        rows = (record.get("memt_kv") or {}).get("cached_tokens")
        if isinstance(rows, int) and (best is None or rows > best):
            best = rows
    return best


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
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

    run_dir = Path(args.run_dir)
    raw = run_dir / "raw"
    manifest_path = REPO / "memt-sglang" / "manifest.json"
    overlay_count = None
    if manifest_path.is_file():
        overlay_count = json.loads(manifest_path.read_text(encoding="utf8")).get(
            "file_count"
        )
    meta = {
        "run_id": run_dir.name,
        "tag": args.tag,
        "shape": args.shape,
        "sglang_version": "0.5.16",
        "target_tree": str(REPO / "1211" / "sglang-0.5.16"),
        "overlay_file_count": overlay_count,
        "gpu_index": args.gpu,
        "gpu_name": gpu_name(args.gpu),
        "tp_size": int(os.environ.get("TP_SIZE", "1")),
        "model": args.model,
        "max_total_tokens": int(os.environ.get("MAX_TOTAL_TOKENS", "0")) or None,
        "max_running": int(os.environ.get("MAX_RUNNING", "0")) or None,
        "max_prefill_tokens": int(os.environ.get("PREFILL_TOKENS", "0")) or None,
        "memt_runtime": {
            "max_sessions_per_rank": os.environ.get("MEMT_MAX_SESSIONS"),
            "max_inflight_commits_per_rank": os.environ.get(
                "MEMT_MAX_INFLIGHT_COMMITS"
            ),
            "min_kv_tokens": os.environ.get("MEMT_MIN_KV_TOKENS"),
        },
        "observed_slot_rows": observed_rows(raw / "client.jsonl"),
        "env": {name: os.environ.get(name) for name in SWITCHES},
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
                REPO / "memt-sglang/memledger_lab/bench/scripts/run_lru_audit.sh",
            ),
            "%s %s --run %s"
            % (
                REPO / ".venvs/memtsglang/bin/python",
                REPO / "memt-sglang/memledger_lab/bench/python/lru_audit_report.py",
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
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps({"wrote": str(raw / "run_meta.json"), "tag": args.tag}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
