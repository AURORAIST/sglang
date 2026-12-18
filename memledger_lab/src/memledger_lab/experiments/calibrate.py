"""One command that produces the numbers every other experiment consumes.

Order matters: geometry first (free), then transfers (GPU), then end-to-end
prefill (needs a running server). Each stage writes its own file, so a node with
a GPU but no server still yields a usable partial calibration, and the cost model
records which stages ran.

    python -m memledger_lab.experiments.calibrate \\
        --model /home/lxy/infra/1211/models/MemT-1.0-Nano \\
        --out results/calibration --gpu

Adding ``--endpoint http://127.0.0.1:30001`` also fits the commit and prefill
curves and writes ``costs.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from memledger_lab.calibration import (
    cost_model as costs_module,
    kv_profiler,
    mamba_profiler,
    memory_profiler,
    migration_profiler,
    prefill_profiler,
)
from memledger_lab.calibration.geometry import from_config


def write(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf8")
    return path


def run(args):
    out = Path(args.out)
    geometry = from_config(
        args.model, kv_dtype=args.kv_dtype, state_dtype=args.state_dtype, tp=args.tp
    )
    stages = {}
    memory = memory_profiler.profile(
        args.model,
        kv_dtype=args.kv_dtype,
        state_dtype=args.state_dtype,
        tp=args.tp,
        hbm_gib=args.hbm_gib,
        reserve_gib=args.reserve_gib,
        slots=args.slots,
    )
    stages["memory"] = str(write(out / "memory.json", memory))
    stages["kv"] = str(write(out / "kv.json", kv_profiler.profile(args.model, tp=args.tp)))
    stages["mamba"] = str(
        write(out / "mamba.json", mamba_profiler.profile(args.model, tp=args.tp))
    )
    print(memory_profiler.geometry_line(memory))
    print()
    print(mamba_profiler.table(mamba_profiler.profile(args.model, tp=args.tp)))

    migration = None
    if args.gpu:
        migration = migration_profiler.measure_variants(
            geometry.session_bytes, device=args.device
        )
        stages["migration"] = str(
            write(out / "migration.json", {"rows": migration})
        )
        best = [row for row in migration if row["pinned"] and row["chunks"] == 1][0]
        print(
            f"\nmigration  {best['session_mib']:.1f} MiB: "
            f"H2D {best['h2d_ms']:.3f} ms, D2H {best['d2h_ms']:.3f} ms"
        )

    prefill = None
    if args.endpoint:
        lengths = [int(item) for item in args.lengths.split(",") if item.strip()]
        prefill = prefill_profiler.measure(
            args.endpoint, lengths, repeat=args.repeat
        )
        stages["prefill"] = str(write(out / "prefill.json", prefill))
        print()
        print(prefill_profiler.table(prefill))

    if migration is not None and prefill is not None:
        model, problems = costs_module.from_measurements(
            prefill,
            {"rows": migration},
            session_bytes=geometry.session_bytes,
            strict=False,
        )
        stages["costs"] = str(write(out / "costs.json", model.to_dict()))
        if problems:
            print("\ncalibration warnings: " + "; ".join(problems))
        print(
            f"\ncost model: commit {model.commit_ms_per_token * 1e3:.3f} ms/1K, "
            f"prefill {model.prefill_ms_per_token * 1e3:.2f} ms/1K, "
            f"H2D {model.h2d_ms_per_mib:.3f} ms/MiB"
        )
    else:
        reference = costs_module.CostModel()
        stages["costs"] = str(write(out / "costs.json", reference.to_dict()))
        print(
            "\ncost model: reference values (run with --gpu and --endpoint "
            "to replace them)"
        )
    return {"stages": stages, "geometry": geometry.to_dict()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", default="results/calibration")
    parser.add_argument("--kv-dtype", default=None)
    parser.add_argument("--state-dtype", default="bfloat16")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--hbm-gib", type=float, default=None)
    parser.add_argument("--reserve-gib", type=float, default=None)
    parser.add_argument("--slots", type=int, default=None)
    parser.add_argument("--gpu", action="store_true", help="measure HBM<->host transfer")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--endpoint", default=None, help="live memory server URL")
    parser.add_argument("--lengths", default="1024,2048,4096,8192")
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args(argv)
    result = run(args)
    print("\nwrote " + ", ".join(result["stages"].values()))
    return result


if __name__ == "__main__":
    main()
