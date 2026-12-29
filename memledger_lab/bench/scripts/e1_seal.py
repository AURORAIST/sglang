#!/usr/bin/env python3
"""Seal E1 data: five completion checks + integrity manifest + markdown block."""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

CONFIGS = ("A", "B", "C", "D")
LABELS = {
    "A": "A_static8",
    "B": "B_static24",
    "C": "C_adaptive8to24",
    "D": "D_static40",
}
SLO_TTFT = 120.0
SLO_GAP = 55.0
SESSION_BYTES = 41943040


class E1Seal:
    Path = Path
    argparse = argparse
    datetime = datetime
    hashlib = hashlib
    json = json
    statistics = statistics
    timezone = timezone
    CONFIGS = CONFIGS
    LABELS = LABELS
    SESSION_BYTES = SESSION_BYTES
    SLO_GAP = SLO_GAP
    SLO_TTFT = SLO_TTFT

    @staticmethod
    def now() -> str:
        return E1Seal.datetime.now(E1Seal.timezone.utc).isoformat()



    @staticmethod
    def read_json(path: Path):
        if not path.exists():
            return None
        return E1Seal.json.loads(path.read_text(encoding="utf8"))



    @staticmethod
    def read_events(path: Path):
        rows = []
        if not path.exists():
            return rows
        with path.open(encoding="utf8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(E1Seal.json.loads(line))
        return rows



    @staticmethod
    def physical_audit(run_dir: Path) -> dict:
        audit = E1Seal.read_json(run_dir / "startup_audit.json") or {}
        parsed = audit.get("parsed") or {}
        cap_init = E1Seal.read_json(run_dir / "capabilities_initial.json") or {}
        cap_after = E1Seal.read_json(run_dir / "capabilities_after.json") or {}
        cap = (cap_init.get("capacity") or {})
        eff = cap.get("effective") or {}
        init_adaptive = (cap.get("adaptive_budget") or {})
        after_eff = ((cap_after.get("capacity") or {}).get("effective") or {})
        after_adaptive = ((cap_after.get("capacity") or {}).get("adaptive_budget") or {})

        session_bytes = int(eff.get("session_bytes") or parsed.get("session_bytes") or E1Seal.SESSION_BYTES)
        candidate_slots = int(eff.get("candidate_slots") or 2)
        state_pool_bytes = int(parsed.get("memt_state_pool_bytes") or eff.get("gpu_state_bytes") or 0)
        c_pool_audit = state_pool_bytes // session_bytes if session_bytes else 0
        c_fit_pub = max(0, c_pool_audit - candidate_slots)
        c_gpu_declared = int(eff.get("resident_slots") or 0)
        c_eff_physical = min(c_gpu_declared, c_fit_pub) if c_gpu_declared else c_fit_pub

        history = after_adaptive.get("history") or []
        w_peak = after_adaptive.get("current_slots") or init_adaptive.get("current_slots")
        for row in history:
            new_slots = row.get("new_slots")
            if isinstance(new_slots, int):
                w_peak = max(w_peak, new_slots) if isinstance(w_peak, int) else new_slots

        return {
            "startup_seconds": audit.get("startup_seconds"),
            "capacity_validation_ok": (audit.get("capacity_validation") or {}).get("ok"),
            "capacity_validation_problems": (audit.get("capacity_validation") or {}).get("problems"),
            "actual_gpu_total_bytes": (audit.get("gpu_before_start") or {}).get("total_bytes"),
            "actual_model_weight_bytes": parsed.get("model_weights_bytes"),
            "native_attention_kv_reserved_bytes": parsed.get("native_kv_cache_bytes"),
            "native_mamba_ssm_state_bytes": parsed.get("mamba_state_bytes"),
            "B_native_reserved": parsed.get("native_kv_plus_mamba_reserved_bytes"),
            "actual_graph_workspace_bytes": parsed.get("graph_workspace_bytes_primary"),
            "actual_runtime_overhead_bytes": parsed.get("residual_used_bytes_runtime_cuda_context"),
            "actual_memt_state_pool_bytes": state_pool_bytes,
            "actual_candidate_bytes": eff.get("candidate_state_bytes"),
            "actual_published_state_bytes": eff.get("published_state_bytes"),
            "observed_gpu_used_bytes": parsed.get("observed_gpu_used_bytes"),
            "observed_gpu_free_bytes": parsed.get("observed_gpu_free_bytes"),
            "session_bytes": session_bytes,
            "candidate_slots": candidate_slots,
            "C_pool_audit": c_pool_audit,
            "C_fit_pub_audit": c_fit_pub,
            "C_gpu_declared": c_gpu_declared,
            "C_eff_physical": c_eff_physical,
            "pool_layout": "shared",
            "shared_pool_identity_ok": state_pool_bytes == (c_gpu_declared + candidate_slots) * session_bytes,
            "adaptive": {
                "enabled": bool(init_adaptive.get("enabled")),
                "W_0": init_adaptive.get("current_slots"),
                "W_min": init_adaptive.get("min_slots"),
                "W_max": init_adaptive.get("max_slots"),
                "W_current": after_adaptive.get("current_slots"),
                "W_peak": w_peak,
                "W_max_eff": (
                    min(after_adaptive.get("max_slots"), c_eff_physical)
                    if after_adaptive.get("enabled") and isinstance(after_adaptive.get("max_slots"), int)
                    else None
                ),
                "actions": after_adaptive.get("actions"),
                "increases": after_adaptive.get("increases"),
                "decreases": after_adaptive.get("decreases"),
                "history": history,
                "effective_after": after_eff,
            },
        }



    @staticmethod
    def analyze_run(base: Path) -> dict | None:
        metrics = E1Seal.read_json(base / "metrics.json")
        if metrics is None:
            return None
        data = base / "data"
        run_meta = E1Seal.read_json(data / "run.json") or {}
        summary = E1Seal.read_json(data / "summary.json") or {}
        plan = E1Seal.read_json(data / "plan.json") or {}
        all_row = next((r for r in summary.get("rows", []) if r.get("scope") == "all"), {})
        planned = int((plan.get("counts") or {}).get("query") or 0)
        queries = [e for e in E1Seal.read_events(data / "events.jsonl") if e.get("op") == "query"]

        completed = 0
        completed_slo = 0
        slo_joint = 0
        for q in queries:
            gaps = q.get("gaps_ms") or []
            max_gap = max(gaps) if gaps else 0.0
            ttft = q.get("ttft_ms")
            is_completed = bool(q.get("ok")) and int(q.get("output_tokens") or 0) > 0
            is_slo = ttft is not None and float(ttft) <= E1Seal.SLO_TTFT and max_gap <= E1Seal.SLO_GAP
            if is_completed:
                completed += 1
            if is_slo:
                slo_joint += 1
                if is_completed:
                    completed_slo += 1

        seconds = float(run_meta.get("seconds") or (metrics.get("run_meta") or {}).get("seconds") or 0.0)
        return {
            "round": int(base.parent.name.split("-")[-1]),
            "config": base.name,
            "label": E1Seal.LABELS.get(base.name),
            "planned_queries": planned,
            "executed_queries": len(queries),
            "missing_queries": max(0, planned - len(queries)),
            "completed_queries": completed,
            "completed_and_slo_queries": completed_slo,
            "ok_false": sum(1 for q in queries if not q.get("ok")),
            "summary_failures": all_row.get("failures"),
            "summary_timeouts": all_row.get("timeouts"),
            "summary_skipped": all_row.get("skipped"),
            "outcome_decomposition_note": (
                "runtime records failures/timeouts/skipped/ok=false; reject/cancel/error "
                "are not separately emitted"
            ),
            "T_experiment_seconds": round(seconds, 6),
            "C_SLO": metrics.get("C_SLO_planned"),
            "C_TTFT": metrics.get("C_TTFT_planned"),
            "C_gap": metrics.get("C_gap_planned"),
            "C_complete": metrics.get("C_complete_planned"),
            "C_effective": metrics.get("C_effective_planned"),
            "Goodput_SLO_per_s": (
                round(completed_slo / seconds, 6) if seconds > 0 else None
            ),
            "summary": {
                k: (metrics.get("summary") or {}).get(k)
                for k in (
                    "ttft_p50_ms",
                    "ttft_p95_ms",
                    "itl_p99_ms",
                    "stream_gap_p99_ms",
                    "commit_p95_ms",
                    "migrations",
                    "migration_ms",
                    "token_hit_rate",
                    "failures",
                    "timeouts",
                    "skipped",
                    "queries",
                )
            },
            "audit": E1Seal.physical_audit(base),
        }



    @staticmethod
    def sha256_file(path: Path) -> str:
        digest = E1Seal.hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()



    @staticmethod
    def build_manifest(root: Path) -> dict:
        files = []
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            if rel.endswith(".seal.tmp") or rel in ("E1_SEAL.json", "E1_REPORT.md"):
                continue
            files.append({"path": rel, "bytes": path.stat().st_size, "sha256": E1Seal.sha256_file(path)})
        payload = E1Seal.json.dumps(files, sort_keys=True, ensure_ascii=False).encode("utf8")
        return {
            "file_count": len(files),
            "total_bytes": sum(f["bytes"] for f in files),
            "manifest_sha256": E1Seal.hashlib.sha256(payload).hexdigest(),
            "files": files,
        }



    @staticmethod
    def median(values):
        vals = [v for v in values if isinstance(v, (int, float))]
        return round(E1Seal.statistics.median(vals), 6) if vals else None



    @staticmethod
    def build_markdown(seal: dict) -> str:
        runs = seal["runs"]
        lines = ["\n## E1 封存与五项核对（自动生成）\n"]
        lines.append(f"\n封存时间：{seal['generated_at']}；数据目录：`{seal['root']}`。\n")
        lines.append(
            "\n### 1. 计划量与实际完成量\n\n"
            "| 轮次 | 配置 | 计划 Query | 实际执行 | 缺失 | 完成 | 完成且 SLO | ok=false | failures | timeouts | skipped |\n"
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
        )
        for r in runs:
            lines.append(
                f"| {r['round']} | {r['config']} | {r['planned_queries']} | {r['executed_queries']} | "
                f"{r['missing_queries']} | {r['completed_queries']} | {r['completed_and_slo_queries']} | "
                f"{r['ok_false']} | {r['summary_failures']} | {r['summary_timeouts']} | {r['summary_skipped']} |\n"
            )

        lines.append(
            "\n### 2. 成功率分解与 Goodput\n\n"
            "口径：`C^{SLO}`、`C^{complete}`、`C^{effective}` 均以计划 Query 数为分母；"
            "`Goodput_SLO = N(完成且 TTFT<=120ms 且 max gap<=55ms) / T_experiment`。\n\n"
            "| 轮次 | 配置 | C^SLO | C^TTFT | C^gap | C^complete | C^effective | T (s) | Goodput_SLO/s |\n"
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|\n"
        )
        for r in runs:
            lines.append(
                f"| {r['round']} | {r['config']} | {r['C_SLO']} | {r['C_TTFT']} | {r['C_gap']} | "
                f"{r['C_complete']} | {r['C_effective']} | {r['T_experiment_seconds']:.2f} | "
                f"{r['Goodput_SLO_per_s']} |\n"
            )

        lines.append(
            "\n### 3. 启动审计与物理有效容量\n\n"
            "`C_eff_physical = min(C_gpu, floor(state_pool_bytes / B_state) - C_cand)`；"
            "共享池恒等式为 `state_pool_bytes = (published_alloc_slots + C_cand) · B_state`。\n\n"
            "| 轮次 | 配置 | C_gpu | state_pool (B) | C_pool_audit | C_eff_physical | 恒等式 | GPU used (GiB) | GPU free (GiB) | W_0 | W_peak | W_current |\n"
            "|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|\n"
        )
        for r in runs:
            a = r["audit"]
            used = (a["observed_gpu_used_bytes"] or 0) / (1024 ** 3)
            free = (a["observed_gpu_free_bytes"] or 0) / (1024 ** 3)
            ad = a["adaptive"]
            w = lambda value: "—" if value is None else value
            lines.append(
                f"| {r['round']} | {r['config']} | {a['C_gpu_declared']} | {a['actual_memt_state_pool_bytes']} | "
                f"{a['C_pool_audit']} | {a['C_eff_physical']} | {a['shared_pool_identity_ok']} | "
                f"{used:.2f} | {free:.2f} | {w(ad['W_0'])} | {w(ad['W_peak'])} | {w(ad['W_current'])} |\n"
            )

        lines.append("\n### 4. 各配置三轮中位数\n\n")
        lines.append(
            "| 配置 | 预算 | n | C^SLO | C^complete | C^effective | Goodput_SLO/s | TTFT p95 (ms) | Commit p95 (ms) | Migrations |\n"
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n"
        )
        def stat_median(stats: dict, key: str):
            row = stats.get(key)
            return row.get("median") if isinstance(row, dict) else row

        for cfg in E1Seal.CONFIGS:
            info = seal["per_config"].get(cfg) or {}
            st = info.get("stats") or {}
            lines.append(
                f"| {cfg} | {info.get('budget')} | {info.get('runs', 0)} | "
                f"{stat_median(st, 'C_SLO')} | {stat_median(st, 'C_complete')} | "
                f"{stat_median(st, 'C_effective')} | {stat_median(st, 'Goodput_SLO_per_s')} | "
                f"{stat_median(st, 'summary.ttft_p95_ms')} | "
                f"{stat_median(st, 'summary.commit_p95_ms')} | "
                f"{stat_median(st, 'summary.migrations')} |\n"
            )

        lines.append(
            "\n### 5. 完整性封存\n\n"
            f"- 文件数：{seal['integrity']['file_count']}；总字节：{seal['integrity']['total_bytes']}。\n"
            f"- 清单 SHA-256：`{seal['integrity']['manifest_sha256']}`。\n"
            "- 每个文件的路径、大小与 SHA-256 见 `E1_SEAL.json` 的 `integrity.files`。\n"
        )
        lines.append(
            "\n### 6. 适用边界\n\n"
            "- 本次 E1 为 TP1 + MEM_FRACTION=0.86（专用 GPU3），绝对时延不得与此前 TP2/0.6 结果直接横向比较；"
            "四组配置共享同一环境，内部配对比较有效。\n"
            "- 当前运行时未单独输出 reject/cancel/error 计数；`ok=false`、failures、timeouts、skipped 与缺失事件共同构成可观测结果分布。\n"
            "- B 与 C 的 `C_eff_physical` 同为 24，但工作预算轨迹不同（B 恒为 24，C 从 8 自适应到 24），"
            "不得把两者当作同一工作预算运行。\n"
        )
        return "".join(lines)



    @staticmethod
    def main() -> int:
        parser = E1Seal.argparse.ArgumentParser()
        parser.add_argument("root", type=E1Seal.Path)
        parser.add_argument("--rounds", default="1,2,3")
        parser.add_argument("--dry-run", action="store_true")
        args = parser.parse_args()
        root = args.root.resolve()
        rounds = [int(x) for x in args.rounds.split(",") if x.strip()]

        runs = []
        for round_idx in rounds:
            for cfg in E1Seal.CONFIGS:
                rec = E1Seal.analyze_run(root / f"round-{round_idx:02d}" / cfg)
                if rec:
                    runs.append(rec)

        per_config = {}
        for cfg in E1Seal.CONFIGS:
            rows = [r for r in runs if r["config"] == cfg]
            info = {
                "label": E1Seal.LABELS[cfg],
                "budget": {"A": "8 Static", "B": "24 Static", "C": "24 Adaptive 8->24", "D": "40 Static"}[cfg],
                "runs": len(rows),
                "stats": {},
            }
            keys = [
                "C_SLO",
                "C_TTFT",
                "C_gap",
                "C_complete",
                "C_effective",
                "Goodput_SLO_per_s",
                "summary.ttft_p50_ms",
                "summary.ttft_p95_ms",
                "summary.commit_p95_ms",
                "summary.migrations",
                "summary.migration_ms",
                "summary.token_hit_rate",
                "summary.failures",
                "summary.timeouts",
            ]
            for key in keys:
                if key.startswith("summary."):
                    vals = [(r["summary"] or {}).get(key.split(".", 1)[1]) for r in rows]
                else:
                    vals = [r.get(key) for r in rows]
                values = [v for v in vals if isinstance(v, (int, float))]
                if values:
                    info["stats"][key] = {
                        "n": len(values),
                        "median": round(E1Seal.statistics.median(values), 6),
                        "min": round(min(values), 6),
                        "max": round(max(values), 6),
                        "values": [round(v, 6) for v in values],
                    }
            per_config[cfg] = info

        seal = {
            "schema": "memt-e1-seal-v1",
            "generated_at": E1Seal.now(),
            "root": str(root),
            "slo_rule": {"ttft_ms_max": E1Seal.SLO_TTFT, "max_gap_ms_max": E1Seal.SLO_GAP},
            "runs": runs,
            "per_config": per_config,
            "integrity": E1Seal.build_manifest(root),
        }

        if args.dry_run:
            print(E1Seal.json.dumps({"runs": len(runs), "per_config": per_config}, indent=2, ensure_ascii=False))
            return 0

        (root / "E1_SEAL.json").write_text(
            E1Seal.json.dumps(seal, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
        )
        report = root / "E1_REPORT.md"
        old = report.read_text(encoding="utf8") if report.exists() else "# MemT v3.2 E1 Capacity Experiment\n"
        marker = "\n## E1 封存与五项核对（自动生成）\n"
        if marker in old:
            old = old.split(marker)[0]
        report.write_text(old.rstrip() + "\n" + E1Seal.build_markdown(seal), encoding="utf8")
        print(E1Seal.json.dumps({"runs": len(runs), "integrity": {k: seal["integrity"][k] for k in ("file_count", "total_bytes", "manifest_sha256")}}, indent=2))
        return 0



if __name__ == "__main__":
    raise SystemExit(E1Seal.main())
