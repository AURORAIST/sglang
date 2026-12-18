"""KV cache geometry: the per-token rate the memory server competes with.

``kv_bytes_per_token`` is the only quantity a ``s``-shared prefix, a 131K
context and an eviction decision all convert through, so it is reported for
every serving dtype. The fp8 row is worth computing even when the deployment
runs bf16: the reference report's 10 KiB/token for Nano is only consistent with
this checkpoint's 10 full-attention layers at one byte per element, which is a
claim about *their* serving dtype that a bf16 run here must not inherit.
"""

from __future__ import annotations

import argparse
import json

from memledger_lab.calibration.geometry import GIB, MIB, from_config, human_bytes

DTYPES = ("bfloat16", "float16", "fp8_e4m3")


def profile(model_dir, *, dtypes=DTYPES, tp=1, hbm_gib=1.0):
    if hbm_gib <= 0:
        raise ValueError("hbm_gib must be positive")
    rows = []
    for dtype in dtypes:
        geometry = from_config(model_dir, kv_dtype=dtype, tp=tp)
        per_token = geometry.kv_bytes_per_token
        rows.append(
            {
                "dtype": dtype,
                "bytes_per_token": per_token,
                "kib_per_token": per_token / 1024,
                "mib_per_4k": geometry.kv_bytes(4096) / MIB,
                "tokens_per_gib": int(GIB // per_token),
                "tokens_for_hbm": int(hbm_gib * GIB // per_token),
                "session_equivalent_tokens": (
                    geometry.session_bytes / per_token
                ),
            }
        )
    return {"model_dir": str(model_dir), "tp": tp, "rows": rows}


def table(report):
    lines = [
        f"KV geometry  tp={report['tp']}",
        f"  {'dtype':<10}{'B/token':>9}{'KiB/token':>12}{'MiB/4K':>9}"
        f"{'tokens/GiB':>12}{'session==':>12}",
    ]
    for row in report["rows"]:
        lines.append(
            f"  {row['dtype']:<10}{row['bytes_per_token']:>9}"
            f"{row['kib_per_token']:>12.2f}{row['mib_per_4k']:>9.2f}"
            f"{row['tokens_per_gib']:>12,}{row['session_equivalent_tokens']:>12.0f}"
        )
    return "\n".join(lines)


def kv_capacity(hbm_gib, reserve_gib, per_token, tp=1):
    """KV tokens a rank can hold when it stores no session state at all."""
    free = int(hbm_gib * GIB) - int(reserve_gib * GIB)
    if free <= 0:
        raise ValueError("reserve_gib leaves no HBM")
    return int(free // (per_token * tp))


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
