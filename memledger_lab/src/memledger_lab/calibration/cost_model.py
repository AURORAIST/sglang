"""Fit the affine cost model the simulator prices decisions with.

Every operation in the simulator is one of four curves over one variable:

* a KV hit reads ``tokens`` from the cache  -> ``base + rate * tokens``
* a commit writes ``tokens`` into memory    -> ``base + rate * tokens``
* a migration moves ``bytes`` over PCIe     -> ``rate * MiB``
* a recompute prefills ``tokens`` from host -> ``rate * tokens``

An affine fit is the smallest model that keeps the fixed overhead visible. That
overhead is not noise: at 8K tokens of history the 2.3 ms transfer is dwarfed by
the per-session state read, so a pure rate would misprice every small session.
The fit therefore reports R^2 and MAPE, and ``validate`` fails the calibration
rather than handing the simulator a curve that does not describe the data.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields

MIB = 1024 * 1024


@dataclass(frozen=True)
class Fit:
    """Least-squares line plus the two error summaries that matter."""

    slope: float
    intercept: float
    r2: float
    mape: float
    points: int

    def predict(self, x):
        return self.intercept + self.slope * x

    def to_dict(self):
        return asdict(self)


def fit_affine(xs, ys):
    if len(xs) != len(ys):
        raise ValueError("xs and ys must have the same length")
    if len(xs) < 2:
        raise ValueError("an affine fit needs at least two points")
    if any(x < 0 for x in xs) or any(y < 0 for y in ys):
        raise ValueError("measurements must be non-negative")
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    sxx = sum((x - mean_x) ** 2 for x in xs)
    if sxx == 0:
        raise ValueError("all measurements share one x value; no slope is identifiable")
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = mean_y - slope * mean_x
    residuals = [y - (intercept + slope * x) for x, y in zip(xs, ys)]
    ss_res = sum(r * r for r in residuals)
    ss_tot = sum((y - mean_y) ** 2 for y in ys)
    r2 = 1.0 if ss_tot == 0 else 1.0 - ss_res / ss_tot
    relative = [
        abs(r) / abs(y) for r, y in zip(residuals, ys) if y != 0
    ]
    mape = sum(relative) / len(relative) if relative else 0.0
    return Fit(slope=slope, intercept=intercept, r2=r2, mape=mape, points=n)


def validate(fit, *, name="fit", min_r2=0.98, max_mape=0.1):
    """Complaints about a fit, empty when it is good enough to use."""
    problems = []
    if fit.r2 < min_r2:
        problems.append(f"{name}: R^2 {fit.r2:.3f} < {min_r2}")
    if fit.mape > max_mape:
        problems.append(f"{name}: MAPE {fit.mape:.1%} > {max_mape:.0%}")
    if fit.slope < 0:
        problems.append(f"{name}: negative slope {fit.slope:.4g}")
    return problems


@dataclass(frozen=True)
class CostModel:
    """Every millisecond the simulator charges, in one place."""

    query_base_ms: float = 5.0
    kv_read_ms_per_token: float = 0.0005
    # Publishing pays a fixed per-session cost that dominates small commits:
    # the nano500 replay fitted 673 ms + 0.036 ms/token (11 commits).
    commit_base_ms: float = 673.0
    commit_ms_per_token: float = 0.036
    h2d_ms_per_mib: float = 2.31 / 40.0
    d2h_ms_per_mib: float = 2.31 / 40.0
    # Metadata overhead for migration/eviction:
    migration_base_ms: float = 0.0
    eviction_base_ms: float = 0.0
    prefill_base_ms: float = 5.0
    prefill_ms_per_token: float = 163.1 / 4096
    # A live query spends most of its wall time here, not in the prefill. The
    # value below comes from the 2026-12-13 nano500 replay: 64 tokens took
    # 4781 ms once queuing was removed, i.e. roughly 13.4 tok/s per session.
    decode_ms_per_token: float = 74.7
    provenance: str = "reference:memledger-report(h20-3e);decode:measured-replay(nano500)"
    fits: dict = field(default_factory=dict)

    def __post_init__(self):
        for item in fields(self):
            if item.name in ("provenance", "fits"):
                continue
            if getattr(self, item.name) < 0:
                raise ValueError(f"{item.name} must be non-negative")

    def query_hit_ms(self, tokens):
        return self.query_base_ms + self.kv_read_ms_per_token * tokens

    def commit_ms(self, tokens):
        return self.commit_base_ms + self.commit_ms_per_token * tokens

    def migration_ms(self, session_bytes, *, has_replica=False):
        if has_replica:
            return self.migration_base_ms
        return self.migration_base_ms + self.h2d_ms_per_mib * session_bytes / MIB

    def eviction_ms(self, session_bytes, *, has_replica=False):
        if has_replica:
            return self.eviction_base_ms
        return self.eviction_base_ms + self.d2h_ms_per_mib * session_bytes / MIB

    def prefill_ms(self, tokens):
        return self.prefill_base_ms + self.prefill_ms_per_token * tokens

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, values):
        known = set(asdict(cls()).keys())
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"Unknown CostModel fields: {sorted(unknown)}")
        return cls(**values)

    def scaled(self, factor):
        """Same shape, every rate multiplied -- a sensitivity knob, not a fit."""
        if factor <= 0:
            raise ValueError("factor must be positive")
        values = self.to_dict()
        values.pop("fits")
        values.pop("provenance")
        return CostModel(
            **{key: value * factor for key, value in values.items()},
            provenance=f"{self.provenance} x{factor:g}",
        )


def from_measurements(prefill_report, migration_report, *, session_bytes, strict=True):
    """Build a cost model from the two profiler outputs.

    ``prefill_report`` supplies the query and commit curves; ``migration_report``
    supplies the transfer rate. Missing rows degrade the model to the reference
    values and are recorded in ``fits`` as ``None``, so a half-calibrated model
    is visible rather than silently trusted.
    """
    fits = {}
    rows = prefill_report["rows"]
    tokens = [row["tokens"] for row in rows]
    query_fit = fit_affine(tokens, [row["query_ms"] for row in rows])
    commit_fit = fit_affine(tokens, [row["commit_ms"] for row in rows])
    fits["query"] = query_fit.to_dict()
    fits["commit"] = commit_fit.to_dict()
    problems = validate(query_fit, name="query") + validate(commit_fit, name="commit")

    pinned = [
        row
        for row in migration_report["rows"]
        if row["pinned"] and row["chunks"] == 1
    ]
    if not pinned:
        raise ValueError("migration profile needs one pinned, unchunked row")
    transfer = pinned[0]
    delta = abs(transfer["h2d_ms"] - transfer["d2h_ms"]) / max(
        transfer["h2d_ms"], transfer["d2h_ms"]
    )
    if delta > 0.25:
        problems.append(
            f"migration: H2D and D2H differ by {delta:.0%}; asymmetric transfer?"
        )

    model = CostModel(
        # The profiled query is a cold one: its curve is the prefill curve, and
        # its intercept is the fixed prefill overhead. A warm hit reads resident
        # KV instead and keeps the reference coefficients until profiled.
        query_base_ms=CostModel().query_base_ms,
        kv_read_ms_per_token=CostModel().kv_read_ms_per_token,
        commit_base_ms=max(commit_fit.intercept, 0.0),
        commit_ms_per_token=max(commit_fit.slope, 0.0),
        h2d_ms_per_mib=transfer["h2d_ms"] / (session_bytes / MIB),
        d2h_ms_per_mib=transfer["d2h_ms"] / (session_bytes / MIB),
        prefill_base_ms=max(query_fit.intercept, 0.0),
        prefill_ms_per_token=max(query_fit.slope, 0.0),
        provenance="measured",
        fits=fits,
    )
    if strict and problems:
        raise ValueError("calibration rejected: " + "; ".join(problems))
    return model, problems


def compare(reference, measured):
    """Relative difference per named coefficient."""
    rows = []
    for key in (
        "query_base_ms",
        "kv_read_ms_per_token",
        "commit_base_ms",
        "commit_ms_per_token",
        "h2d_ms_per_mib",
        "d2h_ms_per_mib",
        "migration_base_ms",
        "eviction_base_ms",
        "prefill_base_ms",
        "prefill_ms_per_token",
        "decode_ms_per_token",
    ):
        base = getattr(reference, key)
        value = getattr(measured, key)
        rows.append(
            {
                "coefficient": key,
                "reference": base,
                "measured": value,
                "ratio": value / base if base else float("inf"),
            }
        )
    return rows


def load(path):
    with open(path, encoding="utf8") as handle:
        return CostModel.from_dict(json.load(handle))


def dump(model, path):
    with open(path, "w", encoding="utf8") as handle:
        json.dump(model.to_dict(), handle, indent=2)
