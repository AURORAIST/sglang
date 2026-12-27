"""A few hundred lines of SVG instead of a plotting dependency.

The lab has to render a curve on a node that may have no matplotlib and no
network. Two functions cover what the experiments need: a multi-series line chart
with a log option, and a table-like bar comparison. Both write plain SVG, so the
figure can be committed next to the JSON it came from.
"""

from __future__ import annotations

import math
from html import escape

WIDTH = 720
HEIGHT = 420
MARGIN = {"left": 70, "right": 150, "top": 40, "bottom": 55}
PALETTE = ("#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2")


def _nice_ticks(low, high, count=5):
    """Round tick values that contain the range."""
    if high <= low:
        high = low + 1.0
    raw = (high - low) / count
    magnitude = 10 ** math.floor(math.log10(raw))
    for step in (1, 2, 2.5, 5, 10):
        if raw <= step * magnitude:
            step *= magnitude
            break
    start = math.floor(low / step) * step
    ticks = []
    value = start
    while value <= high + step * 0.5:
        ticks.append(value)
        value += step
    return ticks


def _scale(values, log):
    if log:
        positive = [value for value in values if value > 0]
        floor = min(positive) if positive else 1e-12
        return lambda value: math.log10(max(value, floor)), floor
    return lambda value: value, 0.0


def line_chart(
    series,
    path,
    *,
    title="",
    x_label="",
    y_label="",
    log_y=False,
    threshold=None,
    width=WIDTH,
    height=HEIGHT,
):
    """Write ``series`` as an SVG line chart.

    ``series`` is a list of ``{"name": str, "points": [(x, y), ...]}``. Missing
    or non-positive y values under ``log_y`` are skipped rather than faked.
    """
    if not series:
        raise ValueError("nothing to plot")
    xs = [x for item in series for x, _ in item["points"]]
    ys = [y for item in series for _, y in item["points"]]
    if not xs:
        raise ValueError("series carry no points")
    transform, floor = _scale(ys, log_y)
    x_ticks = _nice_ticks(min(xs), max(xs), 6)
    y_ticks = _nice_ticks(
        transform(min(ys)) if not log_y else math.log10(max(min(ys), floor)),
        transform(max(ys)),
        5,
    )
    plot_w = width - MARGIN["left"] - MARGIN["right"]
    plot_h = height - MARGIN["top"] - MARGIN["bottom"]
    x_low, x_high = min(xs), max(xs)
    x_span = (x_high - x_low) or 1.0
    y_low, y_high = y_ticks[0], y_ticks[-1]
    y_span = (y_high - y_low) or 1.0

    def x_at(value):
        return MARGIN["left"] + (value - x_low) / x_span * plot_w

    def y_at(value):
        scaled = transform(value) if not log_y else math.log10(max(value, floor))
        return MARGIN["top"] + plot_h - (scaled - y_low) / y_span * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="Helvetica,Arial,sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{MARGIN["left"]}" y="22" font-size="15" fill="#111827">{escape(title)}</text>',
    ]
    for tick in y_ticks:
        y = MARGIN["top"] + plot_h - (tick - y_low) / y_span * plot_h
        label = f"{10 ** tick:.3g}" if log_y else f"{tick:.3g}"
        parts.append(
            f'<line x1="{MARGIN["left"]}" y1="{y:.1f}" x2="{MARGIN["left"] + plot_w}" '
            f'y2="{y:.1f}" stroke="#e5e7eb"/>'
        )
        parts.append(
            f'<text x="{MARGIN["left"] - 10}" y="{y + 4:.1f}" font-size="11" '
            f'fill="#374151" text-anchor="end">{label}</text>'
        )
    for tick in x_ticks:
        x = x_at(tick)
        parts.append(
            f'<text x="{x:.1f}" y="{MARGIN["top"] + plot_h + 18}" font-size="11" '
            f'fill="#374151" text-anchor="middle">{tick:.3g}</text>'
        )
    if threshold is not None:
        y = y_at(threshold)
        parts.append(
            f'<line x1="{MARGIN["left"]}" y1="{y:.1f}" x2="{MARGIN["left"] + plot_w}" '
            f'y2="{y:.1f}" stroke="#9ca3af" stroke-dasharray="4 4"/>'
        )
    for index, item in enumerate(series):
        colour = PALETTE[index % len(PALETTE)]
        points = " ".join(
            f"{x_at(x):.1f},{y_at(y):.1f}" for x, y in item["points"] if y > 0 or not log_y
        )
        parts.append(
            f'<polyline fill="none" stroke="{colour}" stroke-width="2" points="{points}"/>'
        )
        for x, y in item["points"]:
            if y > 0 or not log_y:
                parts.append(
                    f'<circle cx="{x_at(x):.1f}" cy="{y_at(y):.1f}" r="3" '
                    f'fill="{colour}"/>'
                )
        legend_y = MARGIN["top"] + 14 + index * 20
        parts.append(
            f'<line x1="{MARGIN["left"] + plot_w + 14}" y1="{legend_y}" '
            f'x2="{MARGIN["left"] + plot_w + 34}" y2="{legend_y}" stroke="{colour}" '
            f'stroke-width="2"/>'
        )
        parts.append(
            f'<text x="{MARGIN["left"] + plot_w + 40}" y="{legend_y + 4}" font-size="11" '
            f'fill="#111827">{escape(item["name"])}</text>'
        )
    parts.append(
        f'<line x1="{MARGIN["left"]}" y1="{MARGIN["top"] + plot_h}" '
        f'x2="{MARGIN["left"] + plot_w}" y2="{MARGIN["top"] + plot_h}" stroke="#111827"/>'
    )
    parts.append(
        f'<line x1="{MARGIN["left"]}" y1="{MARGIN["top"]}" x2="{MARGIN["left"]}" '
        f'y2="{MARGIN["top"] + plot_h}" stroke="#111827"/>'
    )
    parts.append(
        f'<text x="{MARGIN["left"] + plot_w / 2}" y="{height - 12}" font-size="12" '
        f'fill="#111827" text-anchor="middle">{escape(x_label)}</text>'
    )
    parts.append(
        f'<text x="16" y="{MARGIN["top"] + plot_h / 2}" font-size="12" fill="#111827" '
        f'transform="rotate(-90 16 {MARGIN["top"] + plot_h / 2})" '
        f'text-anchor="middle">{escape(y_label)}</text>'
    )
    parts.append("</svg>")
    with open(path, "w", encoding="utf8") as handle:
        handle.write("\n".join(parts))
    return path
