"""Elapsed replay time; arrival cohorts for SLO, completions for throughput."""
import csv
from objective import good, ttft as client_ttft
import json
import math
from collections import Counter, defaultdict
from html import escape
from pathlib import Path


def p95(a):
    return sorted(a)[math.ceil(.95 * len(a))-1] if a else None


def render(directory, out=None, seconds_per_bin=None):
    d = Path(directory)
    out = Path(out or d/'plots')
    out.mkdir(exist_ok=True, parents=True)
    meta = json.loads((d/'run.json').read_text())
    params = meta['parameters']
    target = params.get('slo_ttft_ms',120)
    gap = params.get('slo_gap_ms',55)
    duration = meta['seconds']
    step = seconds_per_bin or (60 if duration >= 600 else 5 if duration >= 60 else 1)
    def rows(name):
        with (d/name).open(encoding='utf8') as f:
            yield from map(json.loads, f)
    bins = defaultdict(Counter)
    tt, gaps, users = defaultdict(list), defaultdict(list), defaultdict(set)
    demand, met = defaultdict(Counter), defaultdict(Counter)
    def idx(ms):
        return int(ms // (1000 * step))
    for p in rows('plan.jsonl'):
        bins[idx(p['arrival_ms'])]['sessions_due'] += 1
        for e in p['events']:
            if e['op'] == 'query':
                demand[idx(e['at_ms'])][p['tenant']] += 1
                bins[idx(e['at_ms'])]['offered'] += 1
    for r in rows('events.jsonl'):
        if 'start_ms' not in r:
            continue
        end = idx(r['start_ms']+r['duration_ms'])
        if r.get('session_last') and r['ok']:
            bins[end]['sessions_done'] += 1
        if not r['ok']:
            bins[end]['failed_ops'] += 1
            continue
        if r['op'] != 'query':
            bins[end]['commits'] += 1
            continue
        start = idx(r['start_ms'])
        t = client_ttft(r)
        g = r['gaps_ms']
        tt[start].append(t)
        gaps[start].extend(g)
        users[end].add(r['tenant'])
        bins[end]['answers'] += 1
        if r.get('revisit_ms'):
            bins[end]['returns'] += 1
        if good(r,target,gap,params.get("slo_profile","fixed")):
            bins[end]['good'] += 1
            met[idx(r['at_ms'])][r['tenant']] += 1
    data = []
    for i in range(max(math.ceil(duration/step),max(bins,default=0)+1)):
        a = bins[i]
        seconds = min(step,duration-i*step)
        rates = [100*met[i][k]/v for k,v in demand[i].items()]
        data.append(dict(time_s=i*step,window_s=max(0,seconds),
            **{k:a[k] for k in 'sessions_due sessions_done offered answers good commits returns failed_ops'.split()},
            tenants=len(users[i]),qps=a['answers']/seconds if seconds>0 else None,
            goodput=a['good']/seconds if seconds>0 else None,
            ttft95=p95(tt[i]),tbt95=p95(gaps[i]),
            worst_pct=min(rates,default=None),
            slo_pct=100*sum(met[i].values())/a['offered'] if a['offered'] else None))
    path=out/'time.csv'
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    groups=[('服务吞吐 · 请求/秒', [('qps','完成'),('goodput','双达标')]),
            ('会话 · 每窗口数量',[('sessions_due','计划到达'),('sessions_done','完成'),('returns','复访成功')]),
            ('用户体验 · P95 (ms)',[('ttft95','首词元'),('tbt95','可见词元间隔')]),
            ('到达队列 · 双达标率 (%)',[('slo_pct','全部'),('worst_pct','最差租户')]),
            ('服务覆盖 · 每窗口数量',[('tenants','收到回答的租户'),('commits','提交'),('failed_ops','失败操作')])]
    title=escape(str(params.get('label') or d.name))
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="1230" viewBox="0 0 1080 1230">',
         '<rect width="100%" height="100%" fill="white"/><g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#18324a" font-size="14">',
         f'<text x="38" y="38" font-size="22" font-weight="bold">{title}   /   多租户服务时间线</text>',
         f'<text x="38" y="66">每 {step} 秒一个窗口 · 横轴为回放经过时间 · 无样本的分位数和达标率留空</text>']
    scale=60 if duration>=600 else 1
    xmax=max(step,(len(data)-1)*step)
    for j,(name,series) in enumerate(groups):
        top=122+j*219
        high=100 if j==3 else max([1]+[r[k] or 0 for r in data for k,_ in series])
        svg.append(f'<text x="38" y="{top-18}" font-size="17" font-weight="bold">{name}</text>')
        for n in range(5):
            y=top+132-33*n
            svg.append(f'<path d="M94 {y}H1030" stroke="#dbe4ed"/><text x="84" y="{y+5}" text-anchor="end">{high*n/4:.3g}</text>')
        for n in range(7):
            x=94+n*156
            svg.append(f'<text x="{x}" y="{top+153}" text-anchor="middle">{xmax*n/6/scale:.2f}</text>')
        unit="分钟" if scale==60 else "秒"
        svg.append(f'<text x="560" y="{top+173}" text-anchor="middle">回放时间（{unit}）</text>')
        for z,(k,label) in enumerate(series):
            color=['#1264a3','#008568','#c05c12'][z]
            svg.append(f'<text x="{530+z*175}" y="{top-18}" fill="{color}">● {label}</text>')
            prev=None
            for r in data:
                v=r[k]
                if v is None:
                    prev=None
                    continue
                x=94+936*r['time_s']/xmax
                y=top+132-132*v/high
                if prev:
                    svg.append(f'<path d="M{prev}L{x} {y}" stroke="{color}" stroke-width="2" fill="none"/>')
                svg.append(f'<circle cx="{x}" cy="{y}" r="3" fill="{color}"><title>{label} {r["time_s"]}s · {v:.3f}</title></circle>')
                prev=f'{x} {y}'
    svg.append('</g></svg>')
    image=out/'timeline.svg'
    image.write_text('\n'.join(svg),encoding='utf8')
    return [image,path]
