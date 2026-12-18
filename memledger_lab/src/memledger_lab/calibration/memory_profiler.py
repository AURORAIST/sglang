"""Per-session memory footprint of a MemT checkpoint.

The number that matters for scheduling is ``session_bytes``: the state a session
pins while it is resident. It is independent of history length, which is exactly
what makes a memory slot a different resource from a KV page and why the
simulator tracks them as two pools.

The function also reports the reference figures of the MemLedger report so the
two can be compared before either is trusted. Differences are labelled, not
silently averaged: a mismatch means the serving build stores state at a
different dtype or shards it differently, and that has to be settled by
measurement before the number enters a cost model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from memledger_lab.calibration.geometry import (
    GIB,
    MIB,
    capacity_curve,
    from_config,
    human_bytes,
)


def profile(
    model_dir,
    *,
    kv_dtype=None,
    state_dtype="bfloat16",
    tp=1,
    hbm_gib=None,
    reserve_gib=None,
    slots=None,
):
    geometry = from_config(
        model_dir, kv_dtype=kv_dtype, state_dtype=state_dtype, tp=tp
    )
    report = {
        "model": geometry.name,
        "model_dir": str(model_dir),
        "tp": tp,
        "geometry": geometry.to_dict(),
        "session": {
            "memory_bytes": geometry.memory_bytes,
            "mamba_bytes": geometry.mamba_bytes,
            "conv_state_bytes": geometry.conv_state_bytes,
            "recurrent_state_bytes": geometry.recurrent_state_bytes,
            "session_bytes": geometry.session_bytes,
        },
        "kv": {
            "bytes_per_token": geometry.kv_bytes_per_token,
            "bytes_per_4k": geometry.kv_bytes(4096),
            "tokens_per_gib": int(GIB // geometry.kv_bytes_per_token),
        },
        "equivalent_kv_tokens": {
            "memory_matrix": geometry.kv_token_equivalents(geometry.memory_bytes),
            "mamba": geometry.kv_token_equivalents(geometry.mamba_bytes),
            "session": geometry.kv_token_equivalents(geometry.session_bytes),
        },
    }
    if hbm_gib is not None:
        point = capacity_curve(
            geometry,
            hbm_gib,
            reserve_gib or 0.0,
            sessions=slots,
        )
        report["capacity"] = point.to_dict()
    return report


def compare(report, reference):
    """Ratio of derived bytes to a reference figure, per named quantity.

    A ratio near 1.0 confirms the derivation. Anything else is reported with the
    dtype used, because that is the usual cause: fp8 KV halves the per-token
    cost, and storing recurrent state in fp32 doubles the fixed footprint.
    """
    derived = {
        "memory_mib": report["session"]["memory_bytes"] / MIB,
        "mamba_mib": report["session"]["mamba_bytes"] / MIB,
        "session_mib": report["session"]["session_bytes"] / MIB,
        "kv_kib_per_token": report["kv"]["bytes_per_token"] / 1024,
    }
    rows = []
    for key, expected in reference.items():
        if key not in derived:
            raise ValueError(
                f"Unknown reference quantity {key!r}; known: {sorted(derived)}"
            )
        actual = derived[key]
        rows.append(
            {
                "quantity": key,
                "derived": actual,
                "reference": expected,
                "ratio": actual / expected if expected else float("inf"),
            }
        )
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="checkpoint directory")
    parser.add_argument("--kv-dtype", default=None, help="KV cache dtype override")
    parser.add_argument("--state-dtype", default="bfloat16")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--hbm-gib", type=float, default=None)
    parser.add_argument("--reserve-gib", type=float, default=None)
    parser.add_argument("--slots", type=int, default=None)
    parser.add_argument("--reference", default=None, help="JSON of expected sizes")
    parser.add_argument("--json", default=None, help="write the report here")
    args = parser.parse_args(argv)

    report = profile(
        args.model,
        kv_dtype=args.kv_dtype,
        state_dtype=args.state_dtype,
        tp=args.tp,
        hbm_gib=args.hbm_gib,
        reserve_gib=args.reserve_gib,
        slots=args.slots,
    )
    print(geometry_line(report))
    if "capacity" in report:
        point = report["capacity"]
        print(
            f"  capacity @ {point['hbm_gib']:.0f} GiB "
            f"(reserve {point['reserve_gib']:.0f} GiB): "
            f"{point['sessions']} sessions, {point['kv_tokens']:,} KV tokens"
        )
    if args.reference:
        expected = json.loads(Path(args.reference).read_text(encoding="utf8"))
        print("\n  derived vs reference")
        for row in compare(report, expected):
            print(
                f"    {row['quantity']:<18} {row['derived']:>10.3f} "
                f"vs {row['reference']:>10.3f}  (x{row['ratio']:.3f})"
            )
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(
            json.dumps(report, indent=2), encoding="utf8"
        )
        print(f"\n  wrote {args.json}")
    return report


def geometry_line(report):
    session = report["session"]
    kv = report["kv"]
    return "\n".join(
        [
            f"{report['model']}  tp={report['tp']}",
            f"  memory matrix   {human_bytes(session['memory_bytes'])}",
            f"  mamba state     {human_bytes(session['mamba_bytes'])} "
            f"(conv {human_bytes(session['conv_state_bytes'])})",
            f"  session total   {human_bytes(session['session_bytes'])}",
            f"  KV per token    {human_bytes(kv['bytes_per_token'])} "
            f"({kv['bytes_per_4k'] / MIB:.2f} MiB per 4K)",
            f"  session ==      {report['equivalent_kv_tokens']['session']:.0f} KV tokens",
        ]
    )


if __name__ == "__main__":
    main()
