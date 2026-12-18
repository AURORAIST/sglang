"""Is a read-only fork bit-identical, and does it stay that way?

Session C is A with no write permission. If the implementation is correct, the
activations must match A exactly -- not approximately. This is the cheapest test
that catches a fork sharing mutable state, which would silently let one tenant
write into another's memory through an alias.

The check is reported per layer rather than as one boolean so a partial alias
(one attention block) is visible instead of being averaged away.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from memledger_lab.characterization.layer_probe import divergence


@dataclass(frozen=True)
class ForkCheck:
    layers: int
    max_abs: float
    worst_layer: int | None
    identical: bool

    def to_dict(self):
        return {
            "layers": self.layers,
            "max_abs": self.max_abs,
            "worst_layer": self.worst_layer,
            "identical": self.identical,
        }


def compare(reference, fork, *, tolerance=0.0):
    """Exact equality by default: a fork may not change a single bit."""
    metrics = divergence(reference, fork)
    worst = max(metrics, key=lambda item: item.max_abs)
    return ForkCheck(
        layers=len(metrics),
        max_abs=worst.max_abs,
        worst_layer=worst.layer if worst.max_abs > tolerance else None,
        identical=all(item.max_abs <= tolerance for item in metrics),
    )


def report(captures, *, tolerance=0.0):
    if "A" not in captures or "C" not in captures:
        raise ValueError("fork consistency needs captures 'A' and 'C'")
    check = compare(captures["A"], captures["C"], tolerance=tolerance)
    payload = {"A-C": check.to_dict()}
    return payload


def write(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf8")
    return path


def summarize(payload):
    check = payload["A-C"]
    if check["identical"]:
        return f"fork is bit-identical across {check['layers']} layers"
    return (
        f"fork differs: max |delta| = {check['max_abs']:.3g} "
        f"at layer {check['worst_layer']}"
    )
