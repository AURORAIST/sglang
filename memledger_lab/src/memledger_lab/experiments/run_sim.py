"""Compare eviction policies on a real trace without a GPU.

The output is the table a paper appendix needs: latency percentiles, recovery cost
per request, eviction and migration counts, and the interference index phi for
every tenant. All of it comes from one arrival stream, so the columns differ only
by policy -- not by workload.

Example::

    python -m memledger_lab.experiments.run_sim \\
        --trace /home/lxy/infra/1211/1211/dataset/traces/nano500 \\
        --profile small --slots 4,8,16 --waves 4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from memledger_lab.calibration.cost_model import CostModel, load
from memledger_lab.policies import POLICIES, make
from memledger_lab.simulator.engine import SimConfig, simulate
from memledger_lab.simulator.interference import measure, quotas, summary as phi_summary
from memledger_lab.metrics.report import HEADER, row, tenant_table, per_tenant
from memledger_lab.workloads import replay
from memledger_lab.workloads.plan import load_plan

MIB = 1024 * 1024


def parse_ints(text):
    values = [int(item) for item in text.split(",") if item.strip()]
    if not values:
        raise ValueError("expected at least one integer")
    return values


def parse_names(text):
    names = [item.strip() for item in text.split(",") if item.strip()]
    unknown = [name for name in names if name not in POLICIES]
    if unknown:
        raise ValueError(f"Unknown policies {unknown}; known: {sorted(POLICIES)}")
    return names


def run(args):
    if getattr(args, "plan", None):
        planned = load_plan(
            args.plan, args.trace, verify=not args.no_verify
        )
        arrivals = planned.arrivals
        weights = planned.weights
        profile = planned.metadata["parameters"]["profile"]
        waves = planned.metadata["counts"]["waves"]
        decode_tokens = planned.metadata["parameters"]["output_tokens"]
        plan_info = {
            "path": str(args.plan),
            "sha256": planned.metadata["plan_sha256"],
        }
    else:
        intervals = {
            group: value * args.rate_scale
            for group, value in replay.INTERVALS.items()
        }
        arrivals = replay.plan(
            args.trace,
            profile=args.profile,
            waves=args.waves,
            commit_every=args.commit_every,
            deferred_delay_ms=args.deferred_delay_ms,
            intervals=intervals,
            verify=not args.no_verify,
        )
        weights = replay.weights(args.profile)
        profile = args.profile
        waves = args.waves
        decode_tokens = args.output_tokens
        plan_info = None
    costs = load(args.cost_json) if args.cost_json else CostModel()
    rows = []
    phi_rows = []
    detail = {}
    for slots in parse_ints(args.slots):
        config = SimConfig(
            gpu_slots=slots,
            cpu_slots=args.cpu_slots,
            kv_tokens=args.kv_tokens,
            session_bytes=int(args.session_mib * MIB),
            decode_tokens=decode_tokens,
            costs=costs,
            invalidate_kv_on_publish=not args.shadow_kv,
            weights=weights,
        )
        quota = quotas(slots, weights)
        for name in parse_names(args.policies):
            result = simulate(arrivals, config, make(name))
            summary = result.summary()
            summary["quota"] = quota
            rows.append(summary)
            phi = measure(
                result,
                arrivals,
                quota=quota,
                migration_ms=costs.migration_ms(config.session_bytes),
            )
            entry = {
                "gpu_slots": slots,
                "policy": name,
                "tenants": [item.to_dict() for item in phi],
                **phi_summary(phi),
            }
            phi_rows.append(entry)
            if args.tenants and name == parse_names(args.policies)[0]:
                detail[f"{slots}:{name}"] = per_tenant(result)
    return {
        "trace": str(args.trace),
        "profile": profile,
        "waves": waves,
        "plan": plan_info,
        "arrivals": len(arrivals),
        "cost_provenance": costs.provenance,
        "costs": costs.to_dict(),
        "runs": rows,
        "interference": phi_rows,
        "tenant_detail": detail,
    }


def print_report(report):
    print(f"trace {report['trace']}  profile={report['profile']}  "
          f"waves={report['waves']}  arrivals={report['arrivals']:,}")
    print(f"costs {report['cost_provenance']}")
    print(HEADER)
    for item in report["runs"]:
        print(row(item))
    print()
    print(f"  {'slots':>5}{'policy':>12}{'phi mean':>10}{'phi max':>9}{'worst':>14}")
    for item in report["interference"]:
        print(
            f"  {item['gpu_slots']:>5}{item['policy']:>12}"
            f"{item['phi_mean_ms']:>10.1f}{item['phi_max_ms']:>9.1f}"
            f"{str(item['phi_worst']):>14}"
        )
    for key, tenants in report["tenant_detail"].items():
        print(f"\n  tenants for {key}")
        print(tenant_table(tenants))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--trace",
        default="/home/lxy/infra/1211/1211/dataset/traces/nano500",
    )
    parser.add_argument("--profile", default="small", choices=sorted(replay.LAYOUT))
    parser.add_argument(
        "--plan",
        default=None,
        help="consume a canonical plan; workload generation flags and rate scale "
        "apply only when no plan is supplied",
    )
    parser.add_argument("--waves", type=int, default=4)
    parser.add_argument("--slots", default="4,8,16")
    parser.add_argument("--policies", default="lru,economic,drf,space-fair")
    parser.add_argument("--cpu-slots", type=int, default=32)
    parser.add_argument("--kv-tokens", type=int, default=131072)
    parser.add_argument("--session-mib", type=float, default=40.0)
    parser.add_argument("--commit-every", type=int, default=3)
    parser.add_argument("--deferred-delay-ms", type=float, default=3000.0)
    parser.add_argument(
        "--output-tokens",
        type=int,
        default=64,
        help="tokens generated per query; a plan supplies its own value",
    )
    parser.add_argument(
        "--shadow-kv",
        action="store_true",
        help="keep KV across a publish (prices the Shadow KV assumption)",
    )
    parser.add_argument(
        "--rate-scale",
        type=float,
        default=1.0,
        help="multiply every inter-arrival interval; the 24-tenant profile "
        "saturates one replica at 1.0 and the latency columns then describe "
        "the queue instead of the policy",
    )
    parser.add_argument("--cost-json", default=None)
    parser.add_argument("--tenants", action="store_true")
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    report = run(args)
    print_report(report)
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf8")
        print(f"\nwrote {path}")
    return report


if __name__ == "__main__":
    main()
