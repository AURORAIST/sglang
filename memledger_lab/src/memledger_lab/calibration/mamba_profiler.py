"""Recurrent state of the linear-attention layers, per session.

Two components with different lifetimes live here. The convolution window is
tiny and needed on every step; the SSM state is the large, persistent tensor.
Together they are the reason a "*mamba* slot" is not free even when a session
holds no KV at all, and why a MemT session cannot be modelled as KV alone.

The dtype is a parameter, not an assumption. The engine declares FP32 in the
checkpoint, but the reference report's 33.75 MiB for Nano only matches a
two-byte state; a serving build that stores the recurrent tensor in bf16 keeps
twice as many sessions for the same HBM. Measuring which one is live is the
point of running this on the serving node.
"""

from __future__ import annotations

import argparse
import json

from memledger_lab.calibration.geometry import MIB, from_config, human_bytes

DTYPES = ("bfloat16", "float32")


def profile(model_dir, *, tp=1, dtypes=DTYPES):
    rows = []
    for dtype in dtypes:
        geometry = from_config(model_dir, state_dtype=dtype, tp=tp)
        rows.append(
            {
                "state_dtype": dtype,
                "conv_bytes": geometry.conv_state_bytes,
                "recurrent_bytes": geometry.recurrent_state_bytes,
                "mamba_bytes": geometry.mamba_bytes,
                "per_layer_bytes": geometry.mamba_bytes // len(geometry.recurrent_layers),
                "conv_mib": geometry.conv_state_bytes / MIB,
                "recurrent_mib": geometry.recurrent_state_bytes / MIB,
                "mamba_mib": geometry.mamba_bytes / MIB,
                "recurrent_layers": len(geometry.recurrent_layers),
            }
        )
    return {
        "model_dir": str(model_dir),
        "tp": tp,
        "rows": rows,
        "reconciliation": reconcile(rows),
    }


def reconcile(rows, reference_mib=33.75, tolerance=0.02):
    """Which dtype reproduces the reference figure, if any.

    The reference number is a whole-session constant measured on H20-3e. A match
    within ``tolerance`` identifies the storage dtype; no match means the serving
    build differs in shape or sharding and needs a direct measurement instead.
    """
    matches = [
        row["state_dtype"]
        for row in rows
        if abs(row["mamba_mib"] - reference_mib) / reference_mib <= tolerance
    ]
    return {
        "reference_mib": reference_mib,
        "tolerance": tolerance,
        "consistent_with": matches,
        "explained": bool(matches),
    }


def table(report):
    lines = [
        f"mamba / recurrent state  tp={report['tp']}",
        f"  {'dtype':<10}{'conv':>10}{'recurrent':>12}{'total':>10}{'per layer':>12}",
    ]
    for row in report["rows"]:
        lines.append(
            f"  {row['state_dtype']:<10}{human_bytes(row['conv_bytes']):>10}"
            f"{human_bytes(row['recurrent_bytes']):>12}"
            f"{human_bytes(row['mamba_bytes']):>10}"
            f"{human_bytes(row['per_layer_bytes']):>12}"
        )
    note = report["reconciliation"]
    if note["consistent_with"]:
        lines.append(
            f"  reference {note['reference_mib']} MiB matches: "
            + ", ".join(note["consistent_with"])
        )
    else:
        lines.append(
            f"  reference {note['reference_mib']} MiB matches no dtype; "
            "measure on the serving node before using it"
        )
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--json", default=None)
    args = parser.parse_args(argv)
    report = profile(args.model, tp=args.tp)
    print(table(report))
    if args.json:
        with open(args.json, "w", encoding="utf8") as handle:
            json.dump(report, handle, indent=2)
    return report


if __name__ == "__main__":
    main()
