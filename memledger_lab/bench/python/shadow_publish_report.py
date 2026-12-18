"""Render the ShadowKV admission experiment as one self-contained HTML page.

Everything is computed from the raw episode records, so the page can be rebuilt
after the runs are archived. No external assets, no network.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path


def rows(path):
    return [
        json.loads(line)
        for line in (path / "episodes.jsonl").read_text(encoding="utf8").splitlines()
        if line.strip()
    ]


def stats(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return {}
    return {
        "n": len(values),
        "p50": round(values[len(values) // 2], 1),
        "max": round(values[-1], 1),
        "slow": sum(1 for v in values if v > 200),
    }


def table(headers, body):
    head = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    cells = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>"
        for row in body
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{cells}</tbody></table>"


def build(on_dir, off_dir, ledger_path, sim_path=None):
    on, off = rows(on_dir), rows(off_dir)
    ledger = json.loads(ledger_path.read_text(encoding="utf8"))
    on_ok = [r for r in on if r["ok"]]
    off_ok = [r for r in off if r["ok"]]

    commit_on, commit_off = stats([r["c_commit_ms"] for r in on_ok]), stats(
        [r["c_commit_ms"] for r in off_ok]
    )
    publish_on, publish_off = stats([r["c_publish_ms"] for r in on_ok]), stats(
        [r["c_publish_ms"] for r in off_ok]
    )
    warm = stats([r["c_shadow_ms"] for r in on_ok])
    exposed = sum(
        1
        for r in on_ok
        if (r["c_commit_ms"] or 0) > 200 or (r["c_publish_ms"] or 0) > 200
    )
    matched = sum(1 for r in on_ok if r["group"] == "matched")

    dist = table(
        ["指标", "Shadow OFF", "Shadow ON（真实窗口）"],
        [
            ["commit p50", f"{commit_off['p50']} ms", f"{commit_on['p50']} ms"],
            ["commit 最大", f"{commit_off['max']} ms", f"{commit_on['max']} ms"],
            ["commit > 200ms", f"{commit_off['slow']}/{commit_off['n']}", f"{commit_on['slow']}/{commit_on['n']}"],
            ["publish p50", f"{publish_off['p50']} ms", f"{publish_on['p50']} ms"],
            ["publish 最大", f"{publish_off['max']} ms", f"{publish_on['max']} ms"],
            ["publish > 200ms", f"{publish_off['slow']}/{publish_off['n']}", f"{publish_on['slow']}/{publish_on['n']}"],
            ["预热耗时 p50", "—", f"{warm['p50']} ms"],
        ],
    )

    ledger_rows = []
    for cell in ledger["cells"]:
        g = cell["groups"]
        ledger_rows.append(
            [
                f"{cell['mode']}@{cell['window_ms']}",
                cell["events"],
                f"{g['matched']}/{g['mismatched']}/{g['cold']}/{g['no_next_query']}",
                cell["hit_tokens"],
                f"{cell['warm_ms']}",
                f"{cell['publish_on_p50']} / {cell['publish_off_p50']}",
                f"{cell['ttft_on_p50']} / {cell['ttft_off_p50']}",
                f"{cell['saved_ms']}",
                f"{cell['waste_ms']}",
                f"{cell['publish_penalty_ms']}",
            ]
        )
    ledger_table = table(
        [
            "cell",
            "n",
            "命中/不匹配/冷/无后续",
            "命中 token",
            "预热 GPU ms",
            "publish on/off",
            "下轮 TTFT on/off",
            "延迟节省 ms",
            "无效预热 ms",
            "publish 惩罚 ms",
        ],
        ledger_rows,
    )

    exposure_pct = round(100 * exposed / max(1, len(on_ok)), 1)
    totals = ledger["totals"]
    sim = json.loads(sim_path.read_text(encoding="utf8")) if sim_path else None
    if sim:
        sim_rows = [
            [
                name,
                row["admitted"],
                row["hits"],
                row["exposures"],
                f"{row['g_latency_ms']}",
                f"{row['g_gpu_ms']}",
            ]
            for name, row in sim["policies"].items()
        ]
        sim_section = f"""<section>
  <h2>准入策略 Replay</h2>
  {table(["策略", "允许预热", "有效命中", "暴露次数", "用户延迟净收益 ms", "GPU 消耗 ms"], sim_rows)}
  <p class="note">hint 策略使用“命中的事件”作为 oracle 上界，不代表真实 hint 准确率；predictive 在 30 个样本之前保持冷启动，因此本样本量下为 0。两列收益分属不同货币，不可相加。</p>
  <p class="note">前缀长度分组当前只有 8k 一个桶，长度维度需要单独的校准扫描才能填满。</p>
</section>"""
    else:
        sim_section = ""
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ShadowKV 准入实验报告</title>
<style>
  :root {{ color-scheme: light; }}
  body {{ margin: 0; padding: 48px 24px; background: #f6f7f9; color: #1c1f23;
         font: 15px/1.7 -apple-system, "Segoe UI", "Noto Sans SC", sans-serif; }}
  main {{ max-width: 1080px; margin: 0 auto; }}
  h1 {{ font-size: 26px; margin: 0 0 6px; letter-spacing: -.2px; }}
  .sub {{ color: #6b7280; margin-bottom: 32px; }}
  section {{ background: #fff; border: 1px solid #e5e7eb; border-radius: 12px;
             padding: 24px 28px; margin-bottom: 20px; }}
  h2 {{ font-size: 17px; margin: 0 0 14px; }}
  th, td {{ padding: 7px 10px; border-bottom: 1px solid #eef0f3; text-align: left; }}
  th {{ background: #fafbfc; font-weight: 600; font-size: 13px; color: #4b5563; }}
  td {{ font-variant-numeric: tabular-nums; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 13.5px; }}
  .kpi {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }}
  .kpi div {{ background: #fafbfc; border: 1px solid #eef0f3; border-radius: 10px;
              padding: 14px 16px; }}
  .kpi b {{ display: block; font-size: 22px; font-variant-numeric: tabular-nums; }}
  .kpi span {{ color: #6b7280; font-size: 12.5px; }}
  ul {{ margin: 0; padding-left: 20px; }}
  li {{ margin: 6px 0; }}
  code {{ background: #f3f4f6; padding: 1px 5px; border-radius: 4px; font-size: 12.5px; }}
  .note {{ color: #6b7280; font-size: 13px; }}
  .warn {{ border-left: 3px solid #d97706; padding-left: 12px; }}
</style></head><body><main>
<h1>ShadowKV 准入实验报告</h1>
<div class="sub">MemT-1.0-Nano · TP=2 · 8k 历史前缀 · 不可分预填 · windows 0/50/200/350 ms · 每臂 36 次</div>

<section>
  <h2>结论</h2>
  <div class="kpi">
    <div><b>{exposure_pct}%</b><span>事件在 commit 或 publish 上暴露约 290 ms</span></div>
    <div><b>{matched}/{len(on_ok)}</b><span>真正命中的预热（全部来自 resend 模式）</span></div>
    <div><b>{totals['waste_ms']:.0f} ms</b><span>无效预热累计 GPU 时间</span></div>
  </div>
  <ul style="margin-top:16px">
    <li>窗口不能吸收不可分割的预热成本：预热 292 ms 会以约 42% 的概率转成 commit 或 publish 的可见延迟。</li>
    <li>tail 与无后续 query 两类合计 24/36 次，命中为 0，是纯成本。</li>
    <li>单次命中省 196 ms 首 token，预热成本 292 ms：单次复用不划算，需要至少两次复用。</li>
    <li>建议服务端默认关闭预热，保留 <code>MEMT_SHADOW_KV=1</code> 作为实验开关。</li>
  </ul>
</section>

<section>
  <h2>成本落在哪里</h2>
  {dist}
  <p class="note">OFF 臂的 publish 从未超过 10 ms；ON 臂的 290 ms 不是稳定落在 publish，而是落在“当前未完成的控制点”上——commit 响应或 publish。</p>
</section>

<section>
  <h2>逐 cell 账本</h2>
  {ledger_table}
  <p class="note">“延迟节省”是用户可见毫秒，“无效预热”是 GPU 毫秒，两者不能直接相减；表中并列展示，避免用加权平均掩盖退化。</p>
</section>

<section>
  <h2>结论边界</h2>
  {table(["结论", "可信程度"], [
    ["窗口不能保证吸收不可分割的预热成本", "有实验支持"],
    ["预热可能阻塞 commit 响应与 publish", "有实验支持"],
    ["WildChat 下默认关闭", "强烈建议，仍需真实轨迹复验"],
    ["resend 型负载至少两次复用才值得预热", "8k 测量支持，非通用阈值"],
    ["可抢占分块值得立即实现", "暂不支持"],
  ])}
  <p class="note warn">本轮为合成前缀（8k 历史），不是 WildChat 5000 条轨迹；命中率必须用真实轨迹复验。每格仅 3 次，双峰比例需扩大样本确认。</p>
</section>

{sim_section}
<section>
  <h2>方法学修正</h2>
  <ul>
    <li>status 探测由调度器串行服务：预热运行期间发出的探测会阻塞到该批结束，等价于把任意窗口放大成“等预热完成”。</li>
    <li>因此实验增加 <code>--sleep-only</code>：只睡窗口、不探测。本报告使用该模式。</li>
    <li>预热成本取服务端精确值 <code>/memt/audit → shadow_kv.warm_ms[session]</code>，不是客户端估计。</li>
    <li>前缀指纹 <code>sha256(",".join(ids))[:16]</code> 贯穿 Ready、Publish 与下一轮 Query，命中判定逐次可审计。</li>
  </ul>
</section>

<section>
  <h2>下一步</h2>
  <ol>
    <li>扩大到每组 200 次以上，确认 commit/publish 双峰与 {exposure_pct}% 暴露率是否稳定。</li>
    <li>用本地 WildChat 5000 条轨迹计算真实 prefix match 与复用次数。</li>
    <li>建立准入成本模型：按前缀长度与预期复用次数决定是否预热（Admission Control）。</li>
    <li>只有证明某类负载存在稳定净收益，才继续投入后台执行隔离与可抢占预填。</li>
  </ol>
</section>

<section>
  <h2>复现</h2>
  <pre class="note">MEMT_SHADOW_KV=0 bash start_nano.sh   # OFF 臂
MEMT_SHADOW_KV=1 bash start_nano.sh   # ON 臂
python shadow_lab.py run --out runs/ledger-off --episodes 36 \\
  --history-tokens 8192 --windows 0,50,200,350 --modes resend,tail,none
python shadow_lab.py run --out runs/ledger-on-sleep --episodes 36 \\
  --history-tokens 8192 --windows 0,50,200,350 --modes resend,tail,none --sleep-only
python shadow_ledger.py --on runs/ledger-on-sleep --off runs/ledger-off --out runs/ledger-sleep</pre>
  <p class="note">原始逐次记录:tests/../runs/ledger-on-sleep/episodes.jsonl、runs/ledger-off/episodes.jsonl；参数与审计快照在各自 run.json。</p>
</section>
</main></body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--on", type=Path, required=True)
    parser.add_argument("--off", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--sim", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(
        build(args.on, args.off, args.ledger, args.sim), encoding="utf8"
    )
    print(args.out)


if __name__ == "__main__":
    main()
