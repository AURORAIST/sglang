"""Break-even between a fixed memory state and a shared KV prefix.

Three quantities are being compared, all in KV-token equivalents:

* ``mu`` -- the memory matrix's size, independent of history;
* ``P_keep`` -- the fixed prefix every request must keep anyway;
* ``W`` -- the tail window that is still kept as KV.

A traditional deployment that shares a fraction ``s`` of its prefix pays
``(1 - s) * L`` unique KV tokens for a history of ``L``. A memory server pays
``mu + P_keep + W`` regardless of ``L``. Setting the two equal gives the length
above which the memory server is the smaller of the two:

    L* = (mu + P_keep + W) / (1 - s)

which is the report's space break-even. The formula is only as honest as its
inputs: ``mu`` here comes from the checkpoint's own state shape, so the curve can
be recomputed for a different model or TP degree without editing constants.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

from memledger_lab.calibration.geometry import from_config


@dataclass(frozen=True)
class BreakEven:
    mu_tokens: float
    keep_tokens: float
    window_tokens: float
    share: float

    def __post_init__(self):
        if not 0 <= self.share < 1:
            raise ValueError("share must be in [0, 1)")
        for name in ("mu_tokens", "keep_tokens", "window_tokens"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")

    @property
    def fixed_tokens(self):
        return self.mu_tokens + self.keep_tokens + self.window_tokens

    @property
    def length(self):
        """History length above which the fixed state is cheaper than shared KV."""
        return self.fixed_tokens / (1 - self.share)

    def kv_tokens(self, length):
        if length < 0:
            raise ValueError("length must be non-negative")
        return (1 - self.share) * length

    def advantage(self, length):
        """KV tokens the memory server avoids; negative means it is the larger."""
        return self.kv_tokens(length) - self.fixed_tokens

    def curve(self, lengths):
        return [
            {
                "length": length,
                "kv_tokens": self.kv_tokens(length),
                "fixed_tokens": self.fixed_tokens,
                "advantage": self.advantage(length),
            }
            for length in lengths
        ]


def from_geometry(geometry, *, share, keep_tokens=0, window_tokens=0):
    return BreakEven(
        mu_tokens=geometry.kv_token_equivalents(geometry.session_bytes),
        keep_tokens=keep_tokens,
        window_tokens=window_tokens,
        share=share,
    )


def crossover_table(geometry, shares=(0.0, 0.5, 0.9), keep_tokens=0, window_tokens=0):
    rows = []
    for share in shares:
        point = from_geometry(
            geometry,
            share=share,
            keep_tokens=keep_tokens,
            window_tokens=window_tokens,
        )
        rows.append({"share": share, "length": point.length})
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--keep", type=int, default=0, help="fixed prefix tokens")
    parser.add_argument("--window", type=int, default=0, help="kept tail tokens")
    parser.add_argument("--shares", default="0,0.5,0.9")
    args = parser.parse_args(argv)
    geometry = from_config(args.model)
    print(f"space break-even for {geometry.name}")
    print(f"  fixed state = {geometry.session_bytes / 1024:.0f} KiB per session")
    for row in crossover_table(
        geometry,
        shares=[float(item) for item in args.shares.split(",")],
        keep_tokens=args.keep,
        window_tokens=args.window,
    ):
        print(f"  share s={row['share']:.1f}: L* = {row['length']:,.0f} tokens")
    return 0


if __name__ == "__main__":
    main()
