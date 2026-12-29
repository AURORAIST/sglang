"""E3-A / E6 runner for MemT v3.2 frozen validity criteria.

E3-A: fixed 24 static slots, only Fairness Off/On changes.
E6:   fixed 24 static slots, only the victim policy changes (VDQ vs LRU).

Both use fresh servers, paired alternating rounds, and the same trace/plan.
The runner reuses the E1 server lifecycle and metric builder, then adds the
tenant-level, fairness-action and retention-cost fields required by section
11.8 of the technical report.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/home/lxy/infra/1211")
BENCH = ROOT / "memt-sglang/memledger_lab/bench"
SCRIPTS = BENCH / "scripts"
sys.path.insert(0, str(SCRIPTS))

from e1_runner import E1Runner as e1

PY = e1.PY
PIPELINE = e1.PIPELINE
TRACE = e1.TRACE
PLAN = e1.PLAN
MODEL = e1.MODEL
SLO_TTFT = e1.SLO_TTFT
SLO_GAP = e1.SLO_GAP
SESSION_BYTES = e1.SESSION_BYTES

PORT = 30642
URL = f"http://127.0.0.1:{PORT}"
MIN_TENANT_QUERIES = 10

BASE_ENV = dict(e1.COMMON_ENV)
BASE_ENV.update(
    {
        "MEMT_PORT": str(PORT),
        "MEMT_RESIDENT_SLOTS": "24",
        "MEMT_GPU_STATE_AUTOSIZE": "0",
        "MEMT_ADAPTIVE_BUDGET": "0",
        "MEMT_MAX_GPU_STATE_BYTES": str(24 * SESSION_BYTES),
        "MEMT_FAIR_GUARD": "1",
        "MEMT_FAIR_SCHEDULING": "0",
        "MEMT_RESTORE_TENANT_FAIR": "0",
        "MEMT_POLICY": "vdq",
    }
)

EXPERIMENTS = {
    "e3a": {
        "title": "E3-A fairness Off/On",
        "arms": {
            "F0": {
                "label": "F0_fair_off",
                "budget": "24 Static, fairness off",
                "slots": 24,
                "env": {"MEMT_FAIR_SCHEDULING": "0", "MEMT_POLICY": "vdq"},
            },
            "F1": {
                "label": "F1_fair_on",
                "budget": "24 Static, fairness on",
                "slots": 24,
                "env": {"MEMT_FAIR_SCHEDULING": "1", "MEMT_POLICY": "vdq"},
            },
        },
        "order": [["F0", "F1"], ["F1", "F0"], ["F0", "F1"]],
        "compare": ("F1", "F0"),
    },
    "e6": {
        "title": "E6 VDQ vs LRU",
        "arms": {
            "V": {
                "label": "V_vdq",
                "budget": "24 Static, VDQ",
                "slots": 24,
                "env": {"MEMT_FAIR_SCHEDULING": "0", "MEMT_POLICY": "vdq"},
            },
            "L": {
                "label": "L_lru",
                "budget": "24 Static, LRU",
                "slots": 24,
                "env": {"MEMT_FAIR_SCHEDULING": "0", "MEMT_POLICY": "lru"},
            },
        },
        "order": [["V", "L"], ["L", "V"], ["V", "L"]],
        "compare": ("V", "L"),
    },
}


KEYS = [
    "C_SLO_planned",
    "C_complete_planned",
    "C_effective_planned",
    "summary.ttft_p95_ms",
    "summary.ttft_p50_ms",
    "summary.commit_p95_ms",
    "summary.migrations",
    "summary.token_hit_rate",
    "tenant.worst_tenant_slo",
    "tenant.c_min_slo",
    "tenant.max_tenant_p95_ms",
    "tenant.jain_service_derived",
    "tenant.tenants_eligible",
    "retention.retention_byte_s",
    "retention.migration_bytes",
    "retention.migration_s",
    "retention.restore_s",
    "fairness_actions.total",
]
class E3E6Runner:
    Path = Path
    argparse = argparse
    datetime = datetime
    e1 = e1
    json = json
    math = math
    os = os
    statistics = statistics
    subprocess = subprocess
    sys = sys
    time = time
    timezone = timezone
    BASE_ENV = BASE_ENV
    BENCH = BENCH
    EXPERIMENTS = EXPERIMENTS
    KEYS = KEYS
    MIN_TENANT_QUERIES = MIN_TENANT_QUERIES
    MODEL = MODEL
    PIPELINE = PIPELINE
    PLAN = PLAN
    PORT = PORT
    PY = PY
    ROOT = ROOT
    SCRIPTS = SCRIPTS
    SESSION_BYTES = SESSION_BYTES
    SLO_GAP = SLO_GAP
    SLO_TTFT = SLO_TTFT
    TRACE = TRACE
    URL = URL

    @staticmethod
    def now_iso() -> str:
        return E3E6Runner.datetime.now(E3E6Runner.timezone.utc).isoformat()



    @staticmethod
    def save_json(path: Path, payload) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            E3E6Runner.json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf8",
        )



    @staticmethod
    def p95(values: list[float]) -> float | None:
        if not values:
            return None
        vals = sorted(float(v) for v in values)
        idx = max(0, E3E6Runner.math.ceil(0.95 * len(vals)) - 1)
        return vals[idx]



    @staticmethod
    def percentile(values: list[float], q: float) -> float | None:
        if not values:
            return None
        vals = sorted(float(v) for v in values)
        idx = max(0, min(len(vals) - 1, E3E6Runner.math.ceil(q * len(vals)) - 1))
        return vals[idx]



    @staticmethod
    def jain(values: list[float]) -> float | None:
        vals = [float(v) for v in values if v is not None]
        if not vals:
            return None
        total = sum(vals)
        denom = len(vals) * sum(v * v for v in vals)
        return round((total * total) / denom, 6) if denom else None



    @staticmethod
    def planned_queries_by_tenant(plan_jsonl: Path) -> dict[str, int]:
        counts: dict[str, int] = {}
        with plan_jsonl.open(encoding="utf8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = E3E6Runner.json.loads(line)
                tenant = row.get("tenant")
                n = sum(1 for event in row.get("events", []) if event.get("op") == "query")
                counts[tenant] = counts.get(tenant, 0) + n
        return counts



    @staticmethod
    def tenant_metrics(data_dir: Path) -> dict:
        summary = E3E6Runner.json.loads((data_dir / "summary.json").read_text())
        rows = {row.get("scope"): row for row in summary.get("rows", [])}
        planned = E3E6Runner.planned_queries_by_tenant(data_dir / "plan.jsonl")
        eligible = {t: n for t, n in planned.items() if n >= E3E6Runner.MIN_TENANT_QUERIES}

        per_tenant = {}
        for tenant, n_planned in planned.items():
            row = rows.get(tenant)
            if not row:
                continue
            attained = int(row.get("slo_attaining_queries") or 0)
            per_tenant[tenant] = {
                "planned_queries": n_planned,
                "executed_queries": int(row.get("slo_queries") or 0),
                "attaining_queries": attained,
                "slo_rate_planned": round(attained / n_planned, 6) if n_planned else None,
                "ttft_p95_ms": row.get("ttft_p95_ms"),
                "failures": row.get("failures"),
                "timeouts": row.get("timeouts"),
            }

        eligible_rows = {t: per_tenant[t] for t in eligible if t in per_tenant}
        rates = [v["slo_rate_planned"] for v in eligible_rows.values() if v["slo_rate_planned"] is not None]
        p95s = [v["ttft_p95_ms"] for v in eligible_rows.values() if v["ttft_p95_ms"] is not None]

        def group(scope: str) -> dict:
            row = rows.get(scope) or {}
            return {
                "planned_queries": planned.get(scope),
                "slo_queries": row.get("slo_queries"),
                "slo_attaining_queries": row.get("slo_attaining_queries"),
                "slo_attainment_rate": row.get("slo_attainment_rate"),
                "ttft_p95_ms": row.get("ttft_p95_ms"),
            }

        return {
            "min_tenant_queries": E3E6Runner.MIN_TENANT_QUERIES,
            "tenants_total": len(planned),
            "tenants_eligible": len(eligible_rows),
            "eligible_planned_queries": sum(eligible.values()),
            "worst_tenant_slo": min(rates) if rates else None,
            "worst_tenant": min(eligible_rows, key=lambda t: eligible_rows[t]["slo_rate_planned"]) if rates else None,
            "c_min_slo": min(rates) if rates else None,
            "rate_p10": E3E6Runner.percentile(rates, 0.10),
            "rate_p25": E3E6Runner.percentile(rates, 0.25),
            "rate_median": E3E6Runner.statistics.median(rates) if rates else None,
            "rate_mean": (sum(rates) / len(rates)) if rates else None,
            "max_tenant_p95_ms": max(p95s) if p95s else None,
            "jain_service_derived": E3E6Runner.jain(rates),
            "groups": {"heavy": group("heavy"), "quiet": group("quiet")},
            "per_tenant": per_tenant,
        }



    @staticmethod
    def retention_metrics(stats: dict) -> dict:
        totals = ((stats or {}).get("tenant_resources") or {}).get("totals") or {}
        gpu = float(totals.get("gpu_state_bytes_s") or 0.0)
        host = float(totals.get("host_state_bytes_s") or 0.0)
        kv = float(totals.get("kv_state_bytes_s") or 0.0)
        return {
            "gpu_state_bytes_s": gpu,
            "host_state_bytes_s": host,
            "kv_state_bytes_s": kv,
            "retention_byte_s": gpu + host + kv,
            "migrations": totals.get("migrations"),
            "migration_bytes": totals.get("migration_bytes"),
            "evict_bytes": totals.get("evict_bytes"),
            "restore_bytes": totals.get("restore_bytes"),
            "migration_s": totals.get("migration_s"),
            "evict_s": totals.get("evict_s"),
            "restore_s": totals.get("restore_s"),
            "tokens_read": totals.get("tokens_read"),
            "tokens_written": totals.get("tokens_written"),
            "tokens_reused": totals.get("tokens_reused"),
        }



    @staticmethod
    def fairness_actions(vdq: dict) -> dict:
        guard = (vdq or {}).get("fair_guard") or {}
        actions = guard.get("fairness_actions") or {}
        return {
            "admitted": int(actions.get("admitted") or 0),
            "yielded": int(actions.get("yielded") or 0),
            "forced": int(actions.get("forced") or 0),
            "total": int(actions.get("admitted") or 0)
            + int(actions.get("yielded") or 0)
            + int(actions.get("forced") or 0),
        }



    @staticmethod
    def initial_ledger_totals(stats: dict) -> dict:
        return ((stats or {}).get("tenant_resources") or {}).get("totals") or {}



    @staticmethod
    def run_arm(experiment: str, arm: str, round_idx: int, root: Path, force: bool = False) -> dict:
        exp = E3E6Runner.EXPERIMENTS[experiment]
        cfg = exp["arms"][arm]
        base = root / experiment / f"round-{round_idx:02d}" / arm
        metrics_path = base / "metrics.json"
        record_path = base / "run_record.json"
        if metrics_path.exists() and not force:
            return E3E6Runner.json.loads(record_path.read_text())

        base.mkdir(parents=True, exist_ok=True)
        E3E6Runner.e1.CONFIGS = {arm: cfg}
        E3E6Runner.e1.COMMON_ENV = dict(E3E6Runner.BASE_ENV)
        E3E6Runner.e1.COMMON_ENV.update(cfg["env"])
        E3E6Runner.e1.PORT = E3E6Runner.PORT
        E3E6Runner.e1.URL = E3E6Runner.URL

        proc = None
        log_handle = None
        record = {
            "experiment": experiment,
            "arm": arm,
            "label": cfg["label"],
            "budget": cfg["budget"],
            "round": round_idx,
            "started_at": E3E6Runner.now_iso(),
        }
        try:
            if E3E6Runner.e1.http_ok("/health"):
                raise RuntimeError(f"port {E3E6Runner.PORT} already has a healthy server")
            proc, log_handle, audit = E3E6Runner.e1.start_server(arm, base)
            validation = audit["capacity_validation"]
            record["capacity_validation"] = validation
            if not validation["ok"]:
                raise RuntimeError(f"capacity validation failed: {validation['problems']}")
            try:
                E3E6Runner.save_json(base / "vdq_initial.json", E3E6Runner.e1.http_json("/memt/vdq"))
            except Exception as exc:
                E3E6Runner.save_json(base / "vdq_initial.json", {"error": f"{type(exc).__name__}: {exc}"})

            data_dir = base / "data"
            if data_dir.exists():
                raise RuntimeError(f"output already exists: {data_dir}")
            cmd = [
                str(E3E6Runner.PY),
                str(E3E6Runner.PIPELINE),
                "run",
                "--url",
                E3E6Runner.URL,
                "--trace",
                str(E3E6Runner.TRACE),
                "--plan",
                str(E3E6Runner.PLAN),
                "--out",
                str(data_dir),
                "--label",
                f"{experiment}-{arm}-r{round_idx:02d}",
                "--timeout",
                "300",
                "--slo-profile",
                "fixed",
                "--slo-ttft-ms",
                str(E3E6Runner.SLO_TTFT),
                "--slo-gap-ms",
                str(E3E6Runner.SLO_GAP),
            ]
            run_env = E3E6Runner.os.environ.copy()
            run_env["PYTHONPATH"] = str(E3E6Runner.ROOT / "sglang-0.5.16/python")
            work_started = E3E6Runner.time.time()
            with (base / "pipeline.log").open("w", encoding="utf8") as plog:
                result = E3E6Runner.subprocess.run(
                    cmd,
                    cwd=str(E3E6Runner.ROOT),
                    env=run_env,
                    stdout=plog,
                    stderr=E3E6Runner.subprocess.STDOUT,
                    timeout=2400,
                )
            record["pipeline_returncode"] = result.returncode
            record["workload_seconds"] = round(E3E6Runner.time.time() - work_started, 3)
            if result.returncode != 0:
                tail = (base / "pipeline.log").read_text(encoding="utf8", errors="replace")[-3000:]
                raise RuntimeError(f"pipeline failed rc={result.returncode}: {tail[-800:]}")

            after_caps = E3E6Runner.e1.http_json("/memt/capabilities")
            after_stats = E3E6Runner.e1.http_json("/memt/stats")
            try:
                after_vdq = E3E6Runner.e1.http_json("/memt/vdq")
            except Exception as exc:  # the endpoint may be absent on older builds
                after_vdq = {"error": f"{type(exc).__name__}: {exc}"}
            E3E6Runner.save_json(base / "capabilities_after.json", after_caps)
            E3E6Runner.save_json(base / "server_stats_after.json", after_stats)
            E3E6Runner.save_json(base / "vdq_after.json", after_vdq)
            E3E6Runner.save_json(base / "gpu_after_workload.json", E3E6Runner.e1.nvidia_smi())

            metrics = E3E6Runner.e1.build_metrics_and_calibration(base, arm, round_idx)
            stats_initial = E3E6Runner.json.loads((base / "server_stats_initial.json").read_text())
            vdq_initial = {}
            vdq_initial_path = base / "vdq_initial.json"
            if vdq_initial_path.exists():
                vdq_initial = E3E6Runner.json.loads(vdq_initial_path.read_text())

            eff = ((after_caps.get("capacity") or {}).get("effective") or {})
            pools = after_caps.get("pools") or {}
            metrics.update(
                {
                    "experiment": experiment,
                    "arm": arm,
                    "arm_label": cfg["label"],
                    "capacity": {
                        "pools": pools,
                        "effective": eff,
                        "c_eff_physical": eff.get("resident_slots"),
                        "published_budget_slots": eff.get("published_budget_slots"),
                        "state_budget_slots": eff.get("state_budget_slots"),
                        "state_autosize": eff.get("state_autosize"),
                    },
                    "tenant": E3E6Runner.tenant_metrics(data_dir),
                    "fairness_actions": E3E6Runner.fairness_actions(after_vdq),
                    "fairness_initial_actions": E3E6Runner.fairness_actions(vdq_initial),
                    "initial_ledger_totals": E3E6Runner.initial_ledger_totals(stats_initial),
                    "retention": E3E6Runner.retention_metrics(after_stats),
                }
            )
            E3E6Runner.save_json(metrics_path, metrics)
            record["status"] = "ok"
            record["metrics"] = str(metrics_path)
            record["capacity_after"] = eff
            record["fairness_actions"] = metrics["fairness_actions"]
            record["finished_at"] = E3E6Runner.now_iso()
            E3E6Runner.save_json(record_path, record)
            return record
        except Exception as exc:
            record["status"] = "error"
            record["error"] = f"{type(exc).__name__}: {exc}"
            record.setdefault("finished_at", E3E6Runner.now_iso())
            E3E6Runner.save_json(record_path, record)
            raise
        finally:
            if proc is not None:
                E3E6Runner.e1.stop_server(proc, base)
                E3E6Runner.save_json(base / "gpu_after_stop.json", E3E6Runner.e1.nvidia_smi())
                E3E6Runner.time.sleep(5)
            if log_handle is not None:
                log_handle.close()



    @staticmethod
    def median(values: list[float]) -> float | None:
        vals = [float(v) for v in values if v is not None]
        return E3E6Runner.statistics.median(vals) if vals else None



    @staticmethod
    def metric(metrics: dict, path: str):
        cur = metrics
        for key in path.split("."):
            if not isinstance(cur, dict):
                return None
            cur = cur.get(key)
        return cur





    @staticmethod
    def load_runs(root: Path, experiment: str, rounds: list[int]) -> dict[str, dict[int, dict]]:
        data: dict[str, dict[int, dict]] = {}
        for round_idx in rounds:
            for arm in E3E6Runner.EXPERIMENTS[experiment]["arms"]:
                path = root / experiment / f"round-{round_idx:02d}" / arm / "metrics.json"
                if path.exists():
                    data.setdefault(arm, {})[round_idx] = E3E6Runner.json.loads(path.read_text())
        return data



    @staticmethod
    def paired_delta(a: dict, b: dict, path: str):
        av, bv = E3E6Runner.metric(a, path), E3E6Runner.metric(b, path)
        return None if av is None or bv is None else bv - av



    @staticmethod
    def aggregate(root: Path, rounds: list[int]) -> dict:
        out = {"generated_at": E3E6Runner.now_iso(), "root": str(root), "rounds": rounds, "experiments": {}}

        for experiment, exp in E3E6Runner.EXPERIMENTS.items():
            data = E3E6Runner.load_runs(root, experiment, rounds)
            if not data:
                continue
            arm_summary = {}
            for arm, by_round in data.items():
                arm_summary[arm] = {
                    key: {
                        "median": E3E6Runner.median([E3E6Runner.metric(m, key) for m in by_round.values()]),
                        "values": {str(r): E3E6Runner.metric(m, key) for r, m in by_round.items()},
                    }
                    for key in E3E6Runner.KEYS
                }
            compare = exp["compare"]
            deltas = {}
            for r in rounds:
                if r in data.get(compare[0], {}) and r in data.get(compare[1], {}):
                    deltas[str(r)] = {
                        key: E3E6Runner.paired_delta(data[compare[1]][r], data[compare[0]][r], key)
                        for key in E3E6Runner.KEYS
                    }
            out["experiments"][experiment] = {
                "title": exp["title"],
                "compare": compare,
                "arms": arm_summary,
                "paired_deltas": deltas,
            }

        e3 = out["experiments"].get("e3a") or {}
        e3_data = E3E6Runner.load_runs(root, "e3a", rounds) if e3 else {}
        if e3:
            f0 = e3["arms"].get("F0", {})
            f1 = e3["arms"].get("F1", {})
            actions_on = [v for v in f1.get("fairness_actions.total", {}).get("values", {}).values()]
            actions_off = [v for v in f0.get("fairness_actions.total", {}).get("values", {}).values()]
            eligible = f1.get("tenant.tenants_eligible", {}).get("median")
            deltas = list(e3.get("paired_deltas", {}).values())
            worst_delta = [d.get("tenant.worst_tenant_slo") for d in deltas if d]
            cmin_delta = [d.get("tenant.c_min_slo") for d in deltas if d]
            global_delta = [d.get("C_SLO_planned") for d in deltas if d]
            p95_delta = [d.get("summary.ttft_p95_ms") for d in deltas if d]
            tenant_deltas = []
            quiet_deltas = []
            for r in rounds:
                f0m = e3_data.get("F0", {}).get(r)
                f1m = e3_data.get("F1", {}).get(r)
                if not f0m or not f1m:
                    continue
                t0 = f0m.get("tenant", {}).get("per_tenant", {})
                t1 = f1m.get("tenant", {}).get("per_tenant", {})
                for tenant, row0 in t0.items():
                    row1 = t1.get(tenant)
                    if not row1 or row0.get("planned_queries", 0) < E3E6Runner.MIN_TENANT_QUERIES:
                        continue
                    a = row0.get("slo_rate_planned")
                    b = row1.get("slo_rate_planned")
                    if a is not None and b is not None:
                        tenant_deltas.append(b - a)
                q0 = (f0m.get("tenant", {}).get("groups", {}).get("quiet") or {}).get("slo_attainment_rate")
                q1 = (f1m.get("tenant", {}).get("groups", {}).get("quiet") or {}).get("slo_attainment_rate")
                if q0 is not None and q1 is not None:
                    quiet_deltas.append(q1 - q0)
            initial = [
                m.get("initial_ledger_totals")
                for arm in ("F0", "F1")
                for m in e3_data.get(arm, {}).values()
            ]
            initial_ok = bool(initial) and all(x == initial[0] for x in initial)
            valid = bool(
                actions_on
                and all(v and v > 0 for v in actions_on)
                and all((v or 0) == 0 for v in actions_off)
                and eligible
                and eligible >= 1
                and initial_ok
            )
            supported = bool(
                valid
                and (
                    (E3E6Runner.median(worst_delta) or 0) >= 0.01
                    or (E3E6Runner.median(cmin_delta) or 0) >= 0.01
                )
                and (E3E6Runner.median(global_delta) or 0) >= -0.005
                and (E3E6Runner.median(p95_delta) or 10**9) <= 0.05 * (f0.get("summary.ttft_p95_ms", {}).get("median") or 1)
            )
            e3["validity"] = {
                "fairness_actions_on": actions_on,
                "fairness_actions_off": actions_off,
                "eligible_tenants": eligible,
                "initial_ledger_consistent": initial_ok,
                "worst_tenant_slo_delta_median": E3E6Runner.median(worst_delta),
                "c_min_slo_delta_median": E3E6Runner.median(cmin_delta),
                "global_C_SLO_delta_median": E3E6Runner.median(global_delta),
                "ttft_p95_delta_median_ms": E3E6Runner.median(p95_delta),
                "tenant_slo_delta_median": E3E6Runner.median(tenant_deltas),
                "tenants_improved": sum(1 for d in tenant_deltas if d > 0),
                "tenants_worsened": sum(1 for d in tenant_deltas if d < 0),
                "tenants_unchanged": sum(1 for d in tenant_deltas if d == 0),
                "quiet_group_slo_delta_median": E3E6Runner.median(quiet_deltas),
                "valid": valid,
                "supported": supported,
                "note": "supported requires F1-F0 worst/C_min >= +1pp, global C_SLO >= -0.5pp, TTFT p95 regression <= 5%",
            }

        e6 = out["experiments"].get("e6") or {}
        e6_data = E3E6Runner.load_runs(root, "e6", rounds) if e6 else {}
        if e6:
            v = e6["arms"].get("V", {})
            l = e6["arms"].get("L", {})
            deltas = list(e6.get("paired_deltas", {}).values())
            retention_delta = [d.get("retention.retention_byte_s") for d in deltas if d]
            migration_bytes_delta = [d.get("retention.migration_bytes") for d in deltas if d]
            migration_s_delta = [d.get("retention.migration_s") for d in deltas if d]
            base_ret = l.get("retention.retention_byte_s", {}).get("median") or 0
            base_mig_bytes = l.get("retention.migration_bytes", {}).get("median") or 0
            base_mig_s = l.get("retention.migration_s", {}).get("median") or 0
            ret_rel = (E3E6Runner.median(retention_delta) / base_ret) if base_ret and retention_delta else None
            mig_bytes_rel = (
                E3E6Runner.median(migration_bytes_delta) / base_mig_bytes
                if base_mig_bytes and migration_bytes_delta
                else None
            )
            mig_s_rel = (
                E3E6Runner.median(migration_s_delta) / base_mig_s
                if base_mig_s and migration_s_delta
                else None
            )
            cost_rels = [x for x in (ret_rel, mig_bytes_rel, mig_s_rel) if x is not None]
            best_cost_rel = min(cost_rels) if cost_rels else None
            migrations_v = v.get("summary.migrations", {}).get("values", {})
            migrations_l = l.get("summary.migrations", {}).get("values", {})
            c_eff_v = [m.get("capacity", {}).get("c_eff_physical") for m in e6_data.get("V", {}).values()]
            c_eff_l = [m.get("capacity", {}).get("c_eff_physical") for m in e6_data.get("L", {}).values()]
            initial6 = [
                m.get("initial_ledger_totals")
                for arm in ("V", "L")
                for m in e6_data.get(arm, {}).values()
            ]
            initial6_ok = bool(initial6) and all(x == initial6[0] for x in initial6)
            valid = bool(
                migrations_v
                and migrations_l
                and all((x or 0) > 0 for x in migrations_v.values())
                and all((x or 0) > 0 for x in migrations_l.values())
                and c_eff_v
                and c_eff_l
                and set(c_eff_v) == {24}
                and set(c_eff_l) == {24}
                and initial6_ok
            )
            slo_ok = (
                (E3E6Runner.median([d.get("C_SLO_planned") for d in deltas if d]) or 0) >= -0.005
                and (E3E6Runner.median([d.get("summary.commit_p95_ms") for d in deltas if d]) or 10**9)
                <= 0.05 * (l.get("summary.commit_p95_ms", {}).get("median") or 1)
            )
            retention_supported = bool(
                slo_ok and ret_rel is not None and ret_rel <= -0.10
            )
            migration_supported = bool(
                slo_ok
                and any(x is not None and x <= -0.10 for x in (mig_bytes_rel, mig_s_rel))
            )
            supported = bool(valid and (retention_supported or migration_supported))
            e6["validity"] = {
                "migrations_vdq": migrations_v,
                "migrations_lru": migrations_l,
                "retention_relative_delta": ret_rel,
                "migration_bytes_relative_delta": mig_bytes_rel,
                "migration_s_relative_delta": mig_s_rel,
                "best_cost_relative_delta": best_cost_rel,
                "initial_ledger_consistent": initial6_ok,
                "slo_ok": slo_ok,
                "retention_cost_supported": retention_supported,
                "migration_cost_supported": migration_supported,
                "valid": valid,
                "supported": supported,
                "note": "negative cost delta means VDQ is cheaper; supported requires one of retention/migration bytes/migration seconds <= -10%, global C_SLO >= -0.5pp, commit p95 regression <= 5%",
            }

        E3E6Runner.save_json(root / "E3E6_AGGREGATE.json", out)
        (root / "E3E6_REPORT.md").write_text(E3E6Runner.render_report(out), encoding="utf8")
        return out



    @staticmethod
    def fmt(v, digits=3):
        if v is None:
            return "—"
        if isinstance(v, float):
            return f"{v:.{digits}f}"
        return str(v)



    @staticmethod
    def render_report(out: dict) -> str:
        lines = [
            "# E3-A / E6 实验结果",
            "",
            f"生成时间：`{out['generated_at']}`",
            "",
            "本报告按技术报告 11.8 的有效性判据生成；原始运行目录与逐轮 metrics 保留在实验根目录。",
            "",
        ]
        for experiment, block in out["experiments"].items():
            lines += [f"## {block['title']}", "", "### 各 arm 中位数", ""]
            keys = [
                ("C_SLO_planned", "C^SLO"),
                ("tenant.worst_tenant_slo", "最差租户 SLO"),
                ("tenant.c_min_slo", "C_min^SLO"),
                ("tenant.jain_service_derived", "J_service（派生）"),
                ("summary.ttft_p95_ms", "TTFT p95 (ms)"),
                ("summary.commit_p95_ms", "Commit p95 (ms)"),
                ("summary.migrations", "Migrations"),
                ("retention.retention_byte_s", "驻留成本 (B·s)"),
                ("fairness_actions.total", "公平动作数"),
            ]
            arms = list(block["arms"])
            lines.append("| 指标 | " + " | ".join(arms) + " |")
            lines.append("|---|" + "---:|" * len(arms))
            for key, label in keys:
                lines.append(
                    "| " + label + " | " + " | ".join(E3E6Runner.fmt(block["arms"][a][key]["median"], 2) for a in arms) + " |"
                )
            lines += ["", "### 逐轮配对差值", ""]
            lines.append("| 轮次 | " + " | ".join(k for k, _ in keys[:7]) + " |")
            lines.append("|---|" + "---:|" * 7)
            for r, delta in sorted(block["paired_deltas"].items()):
                lines.append(
                    "| "
                    + r
                    + " | "
                    + " | ".join(E3E6Runner.fmt(delta.get(k), 2) for k, _ in keys[:7])
                    + " |"
                )
            validity = block.get("validity") or {}
            lines += ["", "### 有效性判定", "", "```text"]
            for k, v in validity.items():
                lines.append(f"{k}: {v}")
            lines += ["```", ""]
        return "\n".join(lines) + "\n"



    @staticmethod
    def main() -> None:
        parser = E3E6Runner.argparse.ArgumentParser()
        parser.add_argument("--experiment", choices=["e3a", "e6", "all"], default="all")
        parser.add_argument("--rounds", default="1,2,3")
        parser.add_argument("--arms", default="")
        parser.add_argument("--root", default=str(E3E6Runner.ROOT / "experiment-runs/e3-e6-v32-20261228"))
        parser.add_argument("--force", action="store_true")
        parser.add_argument("--aggregate-only", action="store_true")
        args = parser.parse_args()

        rounds = [int(x) for x in args.rounds.split(",") if x.strip()]
        # Resolve once because the pipeline runs with cwd=ROOT. Without this,
        # a relative root writes data under ROOT while the runner reads it from
        # the caller's cwd, producing a false FileNotFoundError after a valid run.
        root = E3E6Runner.Path(args.root).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        experiments = list(E3E6Runner.EXPERIMENTS) if args.experiment == "all" else [args.experiment]
        selected_arms = {x.strip() for x in args.arms.split(",") if x.strip()}

        if not args.aggregate_only:
            for experiment in experiments:
                exp = E3E6Runner.EXPERIMENTS[experiment]
                for idx, order in enumerate(exp["order"], start=1):
                    if idx not in rounds:
                        continue
                    for arm in order:
                        if selected_arms and arm not in selected_arms:
                            continue
                        print(f"[run] {experiment} round={idx} arm={arm}", flush=True)
                        E3E6Runner.run_arm(experiment, arm, idx, root, force=args.force)

        out = E3E6Runner.aggregate(root, rounds)
        print(E3E6Runner.json.dumps(out.get("experiments", {}), indent=2, ensure_ascii=False, default=str)[:6000])



if __name__ == "__main__":
    E3E6Runner.main()
