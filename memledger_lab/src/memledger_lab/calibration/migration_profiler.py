"""HBM <-> host transfer cost of one session state, measured on the GPU.

A migration is the price of eviction, so its latency decides whether a memory
slot is worth keeping. The reference report measures 2.31 ms per 40 MiB on
H20-3e; that number is a property of the interconnect and the pinned-memory
setting, not of the model, so it must be re-measured on the serving node.

Three variants are reported because they differ by an order of magnitude:

* pageable host memory -- the default if ``pin_memory`` is never used, and the
  mistake that makes eviction look unaffordable;
* pinned host memory -- the only mode worth using, and the one the engine's
  ``MEMT_HOST_POOL`` path should be configured for;
* the same transfer through a small number of chunks, which is what a chunked
  commit actually issues.
"""

from __future__ import annotations

import argparse
import json
import statistics

from memledger_lab.calibration.geometry import MIB


def require_torch():
    try:
        import torch
    except ImportError as error:  # pragma: no cover - depends on the node
        raise RuntimeError(
            "migration profiling needs torch on the serving node"
        ) from error
    if not torch.cuda.is_available():
        raise RuntimeError(
            "migration profiling needs a CUDA device; run it on the serving node"
        )
    return torch


def _time(torch, operation, iterations, warmup):
    for _ in range(warmup):
        operation()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iterations):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        operation()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return samples


def measure(
    session_bytes,
    *,
    device="cuda:0",
    iterations=30,
    warmup=5,
    chunks=1,
    pinned=True,
):
    """Milliseconds for one state-sized transfer in each direction."""
    if session_bytes <= 0:
        raise ValueError("session_bytes must be positive")
    if chunks < 1:
        raise ValueError("chunks must be a positive integer")
    if session_bytes % chunks:
        raise ValueError("session_bytes must be divisible by chunks")
    torch = require_torch()
    if torch.device(device).type != "cuda":
        raise ValueError("device must be a CUDA device")

    gpu = torch.empty(session_bytes, dtype=torch.uint8, device=device)
    host = torch.empty(
        session_bytes, dtype=torch.uint8, pin_memory=bool(pinned)
    )
    piece = session_bytes // chunks
    slices = [
        (i * piece, (i + 1) * piece) for i in range(chunks)
    ]

    def down():
        for begin, end in slices:
            host[begin:end].copy_(gpu[begin:end], non_blocking=True)

    def up():
        for begin, end in slices:
            gpu[begin:end].copy_(host[begin:end], non_blocking=True)

    d2h = _time(torch, down, iterations, warmup)
    h2d = _time(torch, up, iterations, warmup)
    return {
        "session_bytes": session_bytes,
        "session_mib": session_bytes / MIB,
        "device": str(device),
        "pinned": bool(pinned),
        "chunks": chunks,
        "d2h_ms": statistics.median(d2h),
        "h2d_ms": statistics.median(h2d),
        "d2h_ms_p95": _percentile(d2h, 0.95),
        "h2d_ms_p95": _percentile(h2d, 0.95),
        "d2h_mib_per_s": session_bytes / MIB / (statistics.median(d2h) / 1000),
        "h2d_mib_per_s": session_bytes / MIB / (statistics.median(h2d) / 1000),
    }


def _percentile(values, fraction):
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return ordered[index]


def measure_variants(session_bytes, *, device="cuda:0", chunking=(1, 4)):
    """The same transfer under each host-memory and chunking mode."""
    return [
        measure(session_bytes, device=device, pinned=pinned, chunks=chunks)
        for pinned in (False, True)
        for chunks in chunking
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--session-mib", type=float, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--json", default=None)
    args = parser.parse_args(argv)
    session_bytes = int(args.session_mib * MIB)
    rows = []
    for pinned in (False, True):
        for chunks in (1, 4):
            rows.append(
                measure(
                    session_bytes,
                    device=args.device,
                    iterations=args.iterations,
                    pinned=pinned,
                    chunks=chunks,
                )
            )
    print(f"state migration  {args.session_mib:.1f} MiB on {args.device}")
    print(f"  {'pinned':<8}{'chunks':>7}{'D2H ms':>9}{'H2D ms':>9}{'H2D MiB/s':>12}")
    for row in rows:
        print(
            f"  {str(row['pinned']):<8}{row['chunks']:>7}"
            f"{row['d2h_ms']:>9.3f}{row['h2d_ms']:>9.3f}"
            f"{row['h2d_mib_per_s']:>12.1f}"
        )
    report = {
        "session_mib": args.session_mib,
        "device": args.device,
        "rows": rows,
    }
    if args.json:
        with open(args.json, "w", encoding="utf8") as handle:
            json.dump(report, handle, indent=2)
    return report


if __name__ == "__main__":
    main()
