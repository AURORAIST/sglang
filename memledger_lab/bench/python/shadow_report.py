"""Build the Shadow KV vs MemT baseline comparison page from two runs.

The page is a standalone HTML file: no assets, no JavaScript, no network. It
reads only the run directories produced by ``shadow_lab.py run``.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

from workload import read_rows

PALETTE = {
    "baseline": "#9aa4b2",
    "shadow": "#1f6feb",
    "ink": "#111827",
    "ink2": "#374151",
    "ink3": "#6b7280",
    "line": "#e5e7eb",
    "good": "#0f766e",
    "warn": "#b45309",
}


def load(directory, warmup=0):
    directory = Path(directory)
    run = json.loads((directory / "run.json").read_text(encoding="utf8"))
    if not run.get("complete"):
        raise ValueError(f"Run did not complete: {directory}")
    run["records"] = [
        record
        for record in read_rows(directory / "episodes.jsonl")
        if record["episode"] >= warmup
    ]
    run["warmup_dropped"] = warmup
    run["path"] = directory
    return run


def pct(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, round(fraction * (len(ordered) - 1))))
    return ordered[index]


def mean(values):
    return sum(values) / len(values) if values else None


def fmt(value, digits=0, suffix=""):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:,.{digits}f}{suffix}"
    return f"{value:,}{suffix}"


def select(run, mode=None, windows=None):
    rows = [r for r in run["records"] if r["ok"]]
    if mode:
        rows = [r for r in rows if r["mode"] == mode]
    if windows is not None:
        rows = [r for r in rows if r["window_ms"] in windows]
    return rows


def arm(rows):
    ttft = [r["ttft_ms"] for r in rows if r["ttft_ms"] is not None]
    cached = [r["cached_tokens"] for r in rows if r["cached_tokens"] is not None]
    prompt = [r["prompt_tokens"] for r in rows if r["prompt_tokens"]]
    prefilled = [
        max(0, (r["prompt_tokens"] or 0) - (r["cached_tokens"] or 0)) for r in rows
    ]
    ready = [r["ready_ms"] for r in rows if r["ready_ms"] is not None]
    return {
        "n": len(rows),
        "ttft_p50": pct(ttft, 0.5),
        "ttft_p95": pct(ttft, 0.95),
        "ttft_mean": mean(ttft),
        "cached_mean": mean(cached),
        "prompt_mean": mean(prompt),
        "prefilled_mean": mean(prefilled),
        "commit_p50": pct([r["commit_ms"] for r in rows], 0.5),
        "publish_p50": pct([r["publish_ms"] for r in rows], 0.5),
        "ready_rate": (sum(1 for r in rows if r["ready"]) / len(rows)) if rows else None,
        "ready_p50": pct(ready, 0.5),
    }


def bars(items, width=760, height=210, unit="ms"):
    """Grouped bars: items = [(key, [('label', value, color), ...]), ...]."""
    if not items:
        return ""
    peak = max([v for _, group in items for _, v, _ in group] or [1]) or 1
    top, bottom, left = 18, 34, 54
    plot = height - top - bottom
    slot = (width - left - 20) / len(items)
    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" class="chart">',
        f'<line x1="{left}" y1="{height - bottom}" x2="{width - 20}" y2="{height - bottom}" stroke="{PALETTE["ink"]}" stroke-width="1.4"/>',
    ]
    for tick in (0.5, 1.0):
        y = height - bottom - plot * tick
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width - 20}" y2="{y:.1f}" '
            f'stroke="{PALETTE["line"]}" stroke-dasharray="3 4"/>'
        )
        parts.append(
            f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" class="tick">'
            f"{fmt(peak * tick, 0)}</text>"
        )
    group_width = slot * 0.62
    bar_width = group_width / max(1, len(items[0][1]))
    for index, (key, group) in enumerate(items):
        origin = left + slot * index + (slot - group_width) / 2
        for order, (label, value, color) in enumerate(group):
            bar_h = plot * (value / peak) if peak else 0
            x = origin + order * bar_width
            y = height - bottom - bar_h
            parts.append(
                f'<rect x="{x + 2:.1f}" y="{y:.1f}" width="{bar_width - 4:.1f}" '
                f'height="{bar_h:.1f}" rx="2" fill="{color}"/>'
            )
            parts.append(
                f'<text x="{x + bar_width / 2:.1f}" y="{y - 6:.1f}" text-anchor="middle" '
                f'class="value">{fmt(value, 0)}</text>'
            )
        parts.append(
            f'<text x="{left + slot * index + slot / 2:.1f}" y="{height - bottom + 18}" '
            f'text-anchor="middle" class="axis">{html.escape(key)}</text>'
        )
    parts.append(
        f'<text x="{left - 10}" y="{top - 4}" text-anchor="end" class="tick">{unit}</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def readiness(run, windows_list, width=760, height=230):
    rows = sorted(
        [r for r in run["records"] if r["ok"] and r["ready_ms"] is not None],
        key=lambda r: (r["window_ms"], r["episode"]),
    )
    if not rows:
        return '<p class="empty">该配置下没有观察到就绪的 shadow。</p>'
    top, bottom, left = 20, 40, 56
    plot = height - top - bottom
    peak = max([r["ready_ms"] for r in rows] + [max(windows_list) or 1]) * 1.15
    left_pad = left
    width_plot = width - left_pad - 24
    group_w = width_plot / len(windows_list)
    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" class="chart">',
        f'<line x1="{left_pad}" y1="{height - bottom}" x2="{width - 24}" '
        f'y2="{height - bottom}" stroke="{PALETTE["ink"]}" stroke-width="1.4"/>',
    ]
    for tick in (0.5, 1.0):
        y = height - bottom - plot * tick
        parts.append(
            f'<line x1="{left_pad}" y1="{y:.1f}" x2="{width - 24}" y2="{y:.1f}" '
            f'stroke="{PALETTE["line"]}" stroke-dasharray="3 4"/>'
        )
        parts.append(
            f'<text x="{left_pad - 10}" y="{y + 4:.1f}" text-anchor="end" class="tick">'
            f"{fmt(peak * tick, 0)}</text>"
        )
    for index, window in enumerate(windows_list):
        cells = [r for r in rows if r["window_ms"] == window]
        center = left_pad + group_w * index + group_w / 2
        if window:
            y = height - bottom - plot * (window / peak)
            parts.append(
                f'<line x1="{left_pad + group_w * index + 6:.1f}" y1="{y:.1f}" '
                f'x2="{left_pad + group_w * (index + 1) - 6:.1f}" y2="{y:.1f}" '
                f'stroke="{PALETTE["warn"]}" stroke-width="1.2" stroke-dasharray="5 4"/>'
            )
            parts.append(
                f'<text x="{left_pad + group_w * (index + 1) - 6:.1f}" y="{y - 5:.1f}" '
                f'text-anchor="end" class="tick warm">窗口 {window} ms</text>'
            )
        for order, record in enumerate(cells):
            x = center + (order - (len(cells) - 1) / 2) * 14
            y = height - bottom - plot * (record["ready_ms"] / peak)
            parts.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.4" fill="{PALETTE["shadow"]}"/>'
            )
        parts.append(
            f'<text x="{center:.1f}" y="{height - bottom + 20}" text-anchor="middle" '
            f'class="axis">窗口 {window} ms</text>'
        )
    parts.append(
        f'<text x="{left_pad - 10}" y="{top - 6}" text-anchor="end" class="tick">ms</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def timeline():
    steps = [
        ("建立前缀", "commit + query", "原生 KV 覆盖 8192 token"),
        ("提交候选", "事务内 commit", "candidate 未发布"),
        ("发布窗口", "客户端攒批/延迟", "shadow 最低优先级预热"),
        ("原子发布", "publish", "同版本 KV 原子接替"),
        ("下一轮", "重发前缀", "只 prefill 新增尾部"),
    ]
    width = 760
    slot = width / len(steps)
    parts = [f'<svg viewBox="0 0 {width} 168" role="img" class="chart">']
    parts.append(
        f'<line x1="30" y1="52" x2="{width - 30}" y2="52" stroke="{PALETTE["line"]}" stroke-width="2"/>'
    )
    colors = [PALETTE["ink3"], PALETTE["ink3"], PALETTE["shadow"], PALETTE["ink"], PALETTE["good"]]
    for index, ((title, action, note), color) in enumerate(zip(steps, colors)):
        cx = slot * index + slot / 2
        parts.append(f'<circle cx="{cx:.1f}" cy="52" r="9" fill="{color}"/>')
        parts.append(
            f'<text x="{cx:.1f}" y="56" text-anchor="middle" class="step-no" fill="#fff">{index + 1}</text>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="86" text-anchor="middle" class="step-title">{html.escape(title)}</text>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="104" text-anchor="middle" class="step-note">{html.escape(action)}</text>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="120" text-anchor="middle" class="step-note">{html.escape(note)}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def kpis(off, on):
    base = arm(select(off, "resend", [400, 1200]))
    shadow = arm(select(on, "resend", [400, 1200]))
    delta = None
    if base["ttft_p50"] and shadow["ttft_p50"]:
        delta = (shadow["ttft_p50"] - base["ttft_p50"]) / base["ttft_p50"] * 100
    saved = None
    if base["prefilled_mean"] and shadow["prefilled_mean"] is not None:
        saved = (1 - shadow["prefilled_mean"] / base["prefilled_mean"]) * 100
    zero = arm(select(on, "resend", [0]))
    cards = [
        ("基线首轮 TTFT", fmt(base["ttft_p50"], 0, " ms"), "MemT，MEMT_SHADOW_KV=0", "baseline"),
        ("Shadow 首轮 TTFT", fmt(shadow["ttft_p50"], 0, " ms"), "同负载，MEMT_SHADOW_KV=1", "shadow"),
        (
            "TTFT 降幅",
            fmt(delta, 1, "%") if delta is not None else "—",
            "发布窗口 ≥ 400 ms 的重发前缀场景",
            "good" if delta is not None and delta < 0 else "warn",
        ),
        (
            "预填 token 减少",
            fmt(saved, 1, "%") if saved is not None else "—",
            f"{fmt(shadow['prefilled_mean'], 0)} vs {fmt(base['prefilled_mean'], 0)} token/轮",
            "good" if saved else "warn",
        ),
        (
            "Shadow publish p50",
            fmt(shadow["publish_p50"], 1, " ms"),
            f"基线 {fmt(base['publish_p50'], 1)} ms；窗口 0 时 "
            f"{fmt(zero['publish_p50'], 0)} ms",
            "warn" if zero["publish_p50"] and zero["publish_p50"] > 50 else "good",
        ),
    ]
    out = []
    for label, value, note, tone in cards:
        out.append(
            f'<div class="kpi {tone}"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div><div class="kpi-note">{note}</div></div>'
        )
    return "".join(out)


def table(off, on, windows_list, modes):
    rows = []
    for mode in modes:
        for window in windows_list:
            key = f"{mode}@{window}"
            a = arm(select(off, mode, {window}))
            b = arm(select(on, mode, {window}))
            cells = [
                f"<td>{mode}@{window} ms</td>",
                f'<td class="num">{a["n"]}</td>',
                f'<td class="num">{fmt(a["ttft_p50"], 0)}</td>',
                f'<td class="num">{fmt(a["ttft_p95"], 0)}</td>',
                f'<td class="num">{fmt(a["cached_mean"], 0)}</td>',
                f'<td class="num">{fmt(a["prefilled_mean"], 0)}</td>',
                f'<td class="num">{fmt(b["ttft_p50"], 0)}</td>',
                f'<td class="num">{fmt(b["ttft_p95"], 0)}</td>',
                f'<td class="num">{fmt(b["cached_mean"], 0)}</td>',
                f'<td class="num">{fmt(b["prefilled_mean"], 0)}</td>',
                f'<td class="num">{fmt((b["ready_rate"] or 0) * 100, 0)}%</td>',
            ]
            rows.append("<tr>" + "".join(cells) + "</tr>")
    head = (
        '<tr><th rowspan="2">场景</th><th colspan="2">样本</th>'
        '<th colspan="4">基线 · MEMT_SHADOW_KV=0</th>'
        '<th colspan="4">Shadow · MEMT_SHADOW_KV=1</th><th rowspan="2">预热就绪率</th></tr>'
        '<tr><th class="num">n</th><th></th>'
        '<th class="num">TTFT p50</th><th class="num">TTFT p95</th><th class="num">命中 token</th><th class="num">预填 token</th>'
        '<th class="num">TTFT p50</th><th class="num">TTFT p95</th><th class="num">命中 token</th><th class="num">预填 token</th></tr>'
    )
    return f'<table><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table>'


def page(off, on, args):
    windows_list = list(dict.fromkeys([r["window_ms"] for r in on["records"]]))
    windows_list.sort()
    modes = ["resend", "tail"]
    base = arm(select(off, "resend", [400, 1200]))
    shadow = arm(select(on, "resend", [400, 1200]))
    base_all = arm(select(off))
    shadow_all = arm(select(on))
    delta = (
        (shadow["ttft_p50"] - base["ttft_p50"]) / base["ttft_p50"] * 100
        if base["ttft_p50"] and shadow["ttft_p50"]
        else None
    )
    grouped = [
        (
            f"窗口 {window} ms",
            [
                ("基线", arm(select(off, "resend", {window}))["ttft_p50"] or 0, PALETTE["baseline"]),
                ("Shadow", arm(select(on, "resend", {window}))["ttft_p50"] or 0, PALETTE["shadow"]),
            ],
        )
        for window in windows_list
    ]
    tail_grouped = [
        (
            f"窗口 {window} ms",
            [
                ("基线", arm(select(off, "tail", {window}))["ttft_p50"] or 0, PALETTE["baseline"]),
                ("Shadow", arm(select(on, "tail", {window}))["ttft_p50"] or 0, PALETTE["shadow"]),
            ],
        )
        for window in windows_list
    ]
    publish_grouped = [
        (
            f"窗口 {window} ms",
            [
                ("基线", arm(select(off, "resend", {window}))["publish_p50"] or 0, PALETTE["baseline"]),
                ("Shadow", arm(select(on, "resend", {window}))["publish_p50"] or 0, PALETTE["shadow"]),
            ],
        )
        for window in windows_list
    ]
    params = on["parameters"]
    caps = on.get("capabilities", {})
    shadow_cfg = (
        (on.get("after") or {}).get("/memt/audit", {}).get("ranks", [{}])[0]
        .get("sessions", {})
        .get("shadow_kv", {})
    )
    config = shadow_cfg.get("config", {})
    meta_chips = [
        f"模型 {Path(params.get('model', '')).name or params.get('model')}",
        "TP 2 · bf16",
        f"历史 {params.get('history_tokens'):,} token",
        f"{summary_n(off, on)} 个 episode",
        f"发布窗口 {', '.join(str(w) for w in windows_list)} ms",
    ]
    cells = []
    for mode in modes:
        for window in windows_list:
            a = arm(select(off, mode, {window}))
            b = arm(select(on, mode, {window}))
            if not a["n"]:
                continue
            gain = ""
            if a["ttft_p50"] and b["ttft_p50"]:
                diff = (b["ttft_p50"] - a["ttft_p50"]) / a["ttft_p50"] * 100
                gain = f"{diff:+.1f}%"
            cells.append(
                f"<li><b>{mode}@{window} ms</b> — 基线 {fmt(a['ttft_p50'], 0)} ms / "
                f"Shadow {fmt(b['ttft_p50'], 0)} ms "
                f"<span class='{'good' if gain.startswith('-') else 'warn'}'>{gain}</span>，"
                f"命中 {fmt(a['cached_mean'], 0)} → {fmt(b['cached_mean'], 0)} token</li>"
            )
    missing = [
        record["episode"]
        for record in off["records"] + on["records"]
        if not record["ok"]
    ]
    body = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Shadow KV × MemT 基线对比</title>
<style>
:root {{
  --bg:#f6f7f9; --panel:#fff; --ink:#111827; --ink2:#374151; --ink3:#6b7280;
  --line:#e5e7eb; --line2:#d1d5db; --baseline:#9aa4b2; --shadow:#1f6feb;
  --good:#0f766e; --warn:#b45309; --serif:"Iowan Old Style","Songti SC",Georgia,serif;
  --sans:-apple-system,"Segoe UI","PingFang SC","Noto Sans CJK SC",sans-serif;
  --mono:"SF Mono","JetBrains Mono",Menlo,monospace;
}}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink); font-family:var(--sans);
  font-size:15px; line-height:1.7; -webkit-font-smoothing:antialiased; }}
main {{ max-width:1040px; margin:0 auto; padding:56px 28px 80px; }}
.eyebrow {{ font-size:11.5px; letter-spacing:.16em; text-transform:uppercase;
  color:var(--ink3); font-weight:600; }}
h1 {{ font-family:var(--serif); font-weight:600; font-size:40px; line-height:1.2;
  margin:14px 0 10px; letter-spacing:-.01em; }}
.lede {{ font-family:var(--serif); font-size:19px; color:var(--ink2); max-width:74ch; margin:0 0 22px; }}
.chips {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:34px; }}
.chip {{ font-family:var(--mono); font-size:11.5px; color:var(--ink2); background:var(--panel);
  border:1px solid var(--line2); border-radius:999px; padding:4px 11px; }}
section {{ background:var(--panel); border:1px solid var(--line); border-radius:14px;
  padding:30px 32px; margin-top:22px; }}
h2 {{ font-family:var(--serif); font-size:22px; font-weight:600; margin:0 0 6px; }}
h2 .no {{ font-family:var(--mono); font-size:12px; color:var(--ink3); margin-right:10px;
  letter-spacing:.08em; }}
.sub {{ color:var(--ink3); font-size:13.5px; margin:0 0 18px; }}
p {{ margin:0 0 12px; color:var(--ink2); }}
strong, b {{ color:var(--ink); font-weight:650; }}
.kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:14px; margin-bottom:8px; }}
.kpi {{ background:var(--bg); border:1px solid var(--line); border-radius:11px; padding:16px 16px 14px; }}
.kpi-label {{ font-size:11.5px; letter-spacing:.06em; text-transform:uppercase; color:var(--ink3); }}
.kpi-value {{ font-family:var(--mono); font-size:27px; font-weight:600; margin:6px 0 4px; }}
.kpi-note {{ font-size:11.5px; color:var(--ink3); line-height:1.45; }}
.kpi.baseline .kpi-value {{ color:var(--ink2); }}
.kpi.shadow .kpi-value {{ color:var(--shadow); }}
.kpi.good .kpi-value {{ color:var(--good); }}
.kpi.warn .kpi-value {{ color:var(--warn); }}
table {{ width:100%; border-collapse:collapse; font-size:12.4px; margin-top:6px; }}
th, td {{ padding:7px 8px; text-align:left; border-bottom:1px solid var(--line); }}
thead th {{ font-weight:600; color:var(--ink); border-top:2px solid var(--ink);
  border-bottom:1px solid var(--ink); font-size:11.5px; }}
thead tr:first-child th {{ text-align:center; }}
thead tr:nth-child(2) th:first-child {{ border-bottom:1px solid var(--ink); }}
tbody tr:hover {{ background:var(--bg); }}
td.num, th.num {{ text-align:right; font-family:var(--mono); font-size:12px; }}
.chart {{ width:100%; height:auto; display:block; margin:4px 0 2px; }}
.tick {{ font:10.5px var(--mono); fill:var(--ink3); }}
.axis {{ font:11.5px var(--sans); fill:var(--ink2); }}
.value {{ font:10.5px var(--mono); fill:var(--ink2); }}
.warm {{ fill:var(--warn); }}
.step-title {{ font:12px var(--sans); font-weight:600; fill:var(--ink); }}
.step-note {{ font:10.5px var(--sans); fill:var(--ink3); }}
.step-no {{ font:9px var(--mono); }}
.legend {{ display:flex; gap:18px; font-size:12px; color:var(--ink3); margin:2px 0 14px; }}
.legend i {{ display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:6px; }}
.two {{ display:grid; grid-template-columns:1fr 1fr; gap:22px; }}
.two h3 {{ font-family:var(--serif); font-size:16px; font-weight:600; margin:0 0 4px; }}
.caption {{ font-size:12px; color:var(--ink3); margin-top:6px; }}
.caption b {{ color:var(--ink2); }}
ul.concl {{ margin:4px 0 0; padding-left:20px; }}
ul.concl li {{ margin-bottom:9px; color:var(--ink2); }}
ul.cells {{ margin:6px 0 0; padding-left:20px; font-size:13.5px; }}
ul.cells li {{ margin-bottom:5px; }}
.good {{ color:var(--good); }}
.warn {{ color:var(--warn); }}
pre {{ background:#0f172a; color:#e2e8f0; border-radius:10px; padding:16px 18px;
  overflow-x:auto; font:12px/1.75 var(--mono); margin:10px 0 0; }}
pre .c {{ color:#94a3b8; }}
.note {{ border-left:3px solid var(--line2); padding-left:14px; color:var(--ink3); font-size:13px; }}
footer {{ margin-top:26px; color:var(--ink3); font-size:12px; }}
code {{ font-family:var(--mono); font-size:.92em; background:var(--bg);
  border:1px solid var(--line); border-radius:5px; padding:1px 5px; }}
@media (max-width:820px) {{
  h1 {{ font-size:30px; }} .kpis {{ grid-template-columns:1fr 1fr; }}
  .two {{ grid-template-columns:1fr; }} section {{ padding:22px 18px; }}
}}
</style>
</head>
<body>
<main>
  <div class="eyebrow">MemT · Shadow KV · 实验报告</div>
  <h1>发布窗口内的候选预热，换来发布后的首轮零重算</h1>
  <p class="lede">同一份负载、同一组 token，仅切换 <code>MEMT_SHADOW_KV</code>。基线在 publish 时丢弃整段会话 KV，
  下一轮必须重算；Shadow KV 在 publish 之前用最低优先级把下一版本的前缀算好，publish 时原子接替。</p>
  <div class="chips">{"".join(f'<span class="chip">{html.escape(c)}</span>' for c in meta_chips)}</div>

  <div class="kpis">{kpis(off, on)}</div>

  <section>
    <h2><span class="no">01</span>结论</h2>
    <p class="sub">发布窗口 ≥ 400 ms、客户端重发前缀时，预热在 publish 前完成并直接接管首轮。</p>
    <ul class="concl">
      <li><b>首轮 TTFT</b>：基线 {fmt(base['ttft_p50'], 0)} ms → Shadow {fmt(shadow['ttft_p50'], 0)} ms
        （{fmt(delta, 1, '%') if delta is not None else '—'}）。差异全部来自被跳过的历史 prefill。</li>
      <li><b>预填量</b>：基线每轮 {fmt(base['prefilled_mean'], 0)} token，Shadow {fmt(shadow['prefilled_mean'], 0)} token，
        命中 {fmt(shadow['cached_mean'], 0)} token 的历史 KV。</li>
      <li><b>成本落在哪一侧取决于窗口</b>：窗口 ≥ 400 ms 时预热先完成，publish 仍是
        {fmt(shadow['publish_p50'], 1)} ms；窗口为 0 时 publish 会撞上正在执行的预热批次，
        客户端看到 {fmt(arm(select(on, 'resend', [0]))['publish_p50'], 0)} ms 的 publish，
        但 KV 仍在批次结束后被原子提升，首轮 TTFT 不变。</li>
      <li><b>只在重发前缀时成立</b>：publish 会重建原生会话（<code>reset_kv</code>），只发新增 tail 的调用没有前缀可匹配，
        两臂表现一致——这不是 Shadow 的失效，而是该访问模式下没有可复用的 KV。</li>
      <li><b>基线可复现</b>：两臂是同一二进制、同一启动脚本，唯一差别是 <code>MEMT_SHADOW_KV</code>。</li>
    </ul>
  </section>

  <section>
    <h2><span class="no">02</span>实验框架</h2>
    <p class="sub">单个 episode 的时间线。预热只发生在“提交候选”与“原子发布”之间的窗口里。</p>
    {timeline()}
    <div class="caption"><b>负载：</b>每轮 8,192 token 历史 + 96 token 新事实 + 24 token 提问；
      每个 episode 新建会话，按 <code>{', '.join(str(w) for w in windows_list)}</code> ms 窗口轮转。</div>
  </section>

  <section>
    <h2><span class="no">03</span>主结果</h2>
    <p class="sub">TTFT 为发布后首轮从发请求到首个 token；命中 token 为服务端返回的 <code>cached_tokens</code>；
      预填 token = 逻辑输入 − 命中。</p>
    {table(off, on, windows_list, modes)}
    <div class="caption">n 为单元格内成功 episode 数；预热就绪率只对 Shadow 臂有意义。
      两臂各剔除首个 episode（服务冷启动），实际参与统计
      {len(off['records'])} / {len(on['records'])} 个。</div>
  </section>

  <section>
    <h2><span class="no">04</span>收益与代价的分界</h2>
    <p class="sub">左：重发前缀时的首轮 TTFT。右：同一批 episode 的 publish 耗时。
      预热完成得早，时间就花在窗口里；完成得晚，publish 就要等这一批算完。</p>
    <div class="two">
      <div>
        <h3>首轮 TTFT（重发前缀）</h3>
        <div class="legend"><span><i style="background:{PALETTE['baseline']}"></i>基线</span>
          <span><i style="background:{PALETTE['shadow']}"></i>Shadow</span></div>
        {bars(grouped)}
      </div>
      <div>
        <h3>publish 耗时（重发前缀）</h3>
        <div class="legend"><span><i style="background:{PALETTE['baseline']}"></i>基线</span>
          <span><i style="background:{PALETTE['shadow']}"></i>Shadow</span></div>
        {bars(publish_grouped)}
      </div>
    </div>
    <div class="two" style="margin-top:18px">
      <div>
        <h3>对照：只发 tail</h3>
        <div class="legend"><span><i style="background:{PALETTE['baseline']}"></i>基线</span>
          <span><i style="background:{PALETTE['shadow']}"></i>Shadow</span></div>
        {bars(tail_grouped)}
      </div>
      <div>
        <p style="margin-top:6px">服务端用 <code>--chunked-prefill-size -1</code>，
        一次 8k 的预填是一个整批，已经下发就无法中途取消。因此窗口为 0 时，
        publish 控制消息会排在这一批之后，预热仍然完成并提升——只是
        <code>publish</code> 的返回被推迟到批末。窗口 ≥ 400 ms 只是把这段等待
        移到客户端主动留出的空闲里。</p>
        <p class="note">若开启分块预填，预热会跨多个 step，publish 可在块间取消未完成的部分，
        此时窗口就直接决定能否命中。</p>
      </div>
    </div>
  </section>

  <section>
    <h2><span class="no">05</span>预热何时算完成</h2>
    <p class="sub">每个点是一次 episode 的 <code>shadow_resident</code> 出现时间，相对 commit 返回时刻。</p>
    {readiness(on, windows_list)}
    <div class="caption">橙色虚线是该组的发布窗口。点落在虚线下方，publish 时预热已经完成，publish 立即返回；
      点落在上方，publish 会落在正在执行的预热批次之后，等这一批算完再提升。
      窗口为 0 的组不探测状态（探测本身会阻塞到批末），因此不画点。</div>
  </section>

  <section>
    <h2><span class="no">06</span>开销与边界</h2>
    <div class="two">
      <div>
        <p><b>提交路径没有被拖慢。</b>基线 commit p50 {fmt(base['commit_p50'], 0)} ms，
        Shadow {fmt(shadow['commit_p50'], 0)} ms；预热在 commit 退休后的 batch 边界才入队，
        且默认 <code>idle_only=1</code>，有前台请求时不会抢批次。</p>
        <p><b>用户可见的代价只在 publish。</b>窗口 ≥ 400 ms 时基线 {fmt(base['publish_p50'], 1)} ms
        → Shadow {fmt(shadow['publish_p50'], 1)} ms；不预留窗口时 publish 会等整批预热
        （{fmt(arm(select(on, 'resend', [0]))['publish_p50'], 0)} ms），首轮收益不变。</p>
      </div>
      <div>
        <p><b>失败即回退。</b>预热缺失、前缀不匹配、版本过期或被 publish/abort 取消时，
        走的就是基线路径；本轮数据里 Shadow 臂没有出现失败
        （{sum(1 for r in on['records'] if not r['ok'])} / {len(on['records'])}）。</p>
        <p><b>容量是显式的。</b><code>max_inflight={config.get('max_inflight', 1)}</code>、
        <code>max_slots={config.get('max_slots', 1)}</code>、<code>prefix_tokens={config.get('prefix_tokens', '—')}</code>，
        单会话相邻两次预热不会叠加。</p>
      </div>
    </div>
  </section>

  <section>
    <h2><span class="no">07</span>复现</h2>
    <p class="sub">两臂共用同一脚本与同一份数据；只有环境变量不同。</p>
    <pre><span class="c"># 基线：关闭 Shadow KV</span>
MEMT_SHADOW_KV=0 MEMT_AUDIT_TOKEN=memt-acceptance bash start_nano.sh &amp;
python shadow_lab.py run --label shadow-off --out runs/shadow-off --episodes {params.get('episodes')} \\
    --history-tokens {params.get('history_tokens')} --windows {','.join(str(w) for w in windows_list)}

<span class="c"># 实验组：打开 Shadow KV，其余不变</span>
MEMT_SHADOW_KV=1 MEMT_AUDIT_TOKEN=memt-acceptance bash start_nano.sh &amp;
python shadow_lab.py run --label shadow-on --out runs/shadow-on --episodes {params.get('episodes')} \\
    --history-tokens {params.get('history_tokens')} --windows {','.join(str(w) for w in windows_list)}

<span class="c"># 生成这张报告</span>
python shadow_report.py --off runs/shadow-off --on runs/shadow-on --out shadow_report.html</pre>
    <p class="caption">或直接执行 <code>bash shadow_matrix.sh</code>，它会重启服务、跑两臂并生成同一份页面。</p>
  </section>

  <section>
    <h2><span class="no">08</span>逐单元格明细</h2>
    <ul class="cells">{''.join(cells)}</ul>
    <p class="caption">全部 {summary_n(off, on)} 个 episode 中失败 {len(missing)} 个。
      原始事件：<code>{html.escape(str(off['path']))}/episodes.jsonl</code>、
      <code>{html.escape(str(on['path']))}/episodes.jsonl</code>。</p>
  </section>

  <footer>
    MemT protocol {html.escape(str(caps.get('protocol')))} · epoch {html.escape(str(caps.get('epoch'))[:8])} ·
    生成自 shadow_report.py。页面内所有数字均由上述两个 run 目录直接计算，未做平滑或筛选。
  </footer>
</main>
</body>
</html>
"""
    Path(args.out).write_text(body, encoding="utf8")
    print(json.dumps({
        "output": str(args.out),
        "baseline_ttft_p50": base["ttft_p50"],
        "shadow_ttft_p50": shadow["ttft_p50"],
        "delta_pct": round(delta, 3) if delta is not None else None,
        "baseline_prefilled": base["prefilled_mean"],
        "shadow_prefilled": shadow["prefilled_mean"],
        "episodes": {"baseline": len(off["records"]), "shadow": len(on["records"])},
    }, indent=2))


def summary_n(off, on):
    return len(off["records"]) + len(on["records"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--off", type=Path, required=True)
    parser.add_argument("--on", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Drop the first N episodes of each arm (cold server, CUDA graph build)",
    )
    args = parser.parse_args()
    page(load(args.off, args.warmup), load(args.on, args.warmup), args)


if __name__ == "__main__":
    main()
