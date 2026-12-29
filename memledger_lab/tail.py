"""One entry for the isolated live scheduler, workload and paired tail audit."""
from pathlib import Path
from collections import defaultdict, Counter
from statistics import mean
import argparse, csv, hashlib, json, math, os, re, subprocess as sp, sys, zipfile
from importlib.util import spec_from_file_location, module_from_spec
from bisect import bisect_left, bisect_right
from fractions import Fraction
from hashlib import sha256
from math import ceil, isfinite
from statistics import mean, median, median_low
import numpy as np

LAB = Path(__file__).resolve().parent
HOME = LAB.parent
WORK = HOME.parent
TEST = LAB/"bench/tests"
RUNS = LAB/"results/tail"
ARCHIVE = HOME/"memledger_lab/results/tail"
EVIDENCE = HOME/"docs/research/tail/resource-design/evidence"
REPORT = HOME/"docs/research/tail"
sys.path[:0] = [str(TEST), str(LAB/"bench/python")]
from real273 import Real273
rd = Real273.rd
require = Real273.require
records = Real273.records
sha = Real273.sha
save = Real273.save
ttft = Real273.ttft
quant = Real273.quant
from evidence277 import Evidence277
receipts = Evidence277.receipts
PLAN = Evidence277.PLAN
CORPUS = Evidence277.CORPUS
DAY_METADATA = Evidence277.DAY_METADATA
workload = Evidence277.workload
valid_controls = Evidence277.valid_controls
from report import Report
latency_distribution = Report.latency_distribution
from ledger265 import Ledger265
ident = Ledger265.ident
from window278 import Window278
link = Window278.link
from pressure_slice import PressureSlice
from route257 import Route257
lane_key = Route257.key
key = Route257.key
is_pressure = PressureSlice.is_pressure
pressure_description = PressureSlice.description
DAY_ROOT = Evidence277.DAY_ROOT
validate_day = Evidence277.validate_day
checked_events = Real273.checked_events
index = Real273.index

LABELS = tuple("guard%d_target" % n for n in range(1,5))
NAMES = ("A1","B1","B2","A2")
AXES = ("arrival_ttft","ttft","maxgap","terminal_gap","nonterminal_max","completion","commit")
M = 1_000_000

AB_REG = "22d85c6ca65a9ed088d93c14b9b48783da0c9c17badc8d2e7f3bd09c81ddc4af"

METRICS = ("valid_queries_per_s","tokens_per_s","valid_queries","committed","failures",
           "ttft_p99_ms","arrival_ttft_p99_ms","maxgap_p99_ms","commit_p99_ms",
           "completion_p99_ms","worst_tenant_ttft_median_ms","worst_tenant_arrival_ttft_median_ms",
           "ttft_worst_1pct_mean_ms","ttft_max_ms","arrival_ttft_worst_1pct_mean_ms",
           "arrival_ttft_max_ms","maxgap_worst_1pct_mean_ms","maxgap_max_ms","slowest_queue_mean")

OUTCOME_AXES = ("ttft","arrival","queue","gap","lag","visible")

PARTS=("other_session","prior_first","prior_stream","prior_finish","prior_commit","prior_lane_idle","unassigned",
       "pre","eligible","queue","compute","delivery")

EVIDENCE_AXES=("arrival_ttft","ttft","maxgap","visible_end")

DAY_REG = "55d6f154fe7d41a64bf77a59b9b2384ddcdba0ff3d6293382c999ed940a6456e"

CODE_REG = "d067028edd5d31ab4d4b6645a85c6b5a177a50c0f68bdfd0a554e3b8a2e1bf12"

PROTOCOL = "1e4b0349397481dbb5bc3b9add90d63b4036532aa5e7663d36644553efc90bf4"

DEST = REPORT / "window-time"

FEATURES = ("n_query", "n_commit", "has_prior", "proposed", "known_reads",
            "prompt", "write_remaining", "new_write_span", "continuing_write",
            "active", "total_context", "max_context", "max_generated", "max_age",
            "eligible", "waiting", "extend_quote", "decode_quote", "control_delay",
            "prepare_native", "native_age", "allow_decode")

TARGETS = ("first", "next_visible", "publish", "complete", "occupation", "next_result")

STRATA = {"first": ("Q","CQ"), "complete": ("Q","CQ"), "publish": ("C","CQ"),
          "occupation": ("Q","C","CQ","D"), "next_visible": ("Q","C","CQ","D"),
          "next_result": ("Q","C","CQ","D")}

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MemT · 单请求执行窗口</title>
<style>
*{box-sizing:border-box}body{font:15px/1.7 system-ui,"Microsoft YaHei",sans-serif;color:#152b3d;background:#f5f6f3;margin:0;font-variant-numeric:tabular-nums}
main{max-width:1160px;margin:auto;padding:30px 24px}header{border-top:5px solid #174a55;padding:20px 0 4px}
h1{font-size:clamp(25px,4vw,38px);letter-spacing:-.035em;margin:8px 0}h2{font-size:19px;margin:0 0 10px}
small,p{color:#475e6b}p{margin:7px 0 14px}b{font-weight:650}.k{color:#17695f;font-size:12px;font-weight:bold;letter-spacing:2px}
section{background:white;border:1px solid #dce3e5;border-radius:12px;padding:21px 24px;margin:17px 0}
select,button{font:inherit;border:1px solid #afbec2;background:#fff;padding:7px 11px;border-radius:6px;max-width:100%;color:#193e48}
button:hover{background:#deeeea;cursor:pointer}nav{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
label{font-size:13px;color:#43626c;display:flex;flex-direction:column;gap:4px} .wide{overflow-x:auto}
table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:14px;text-align:right}th{color:#45606c;font-weight:500}
td,th{padding:8px 12px;border-bottom:1px solid #e8edef}tr:last-child td{border:none}td:first-child,th:first-child{text-align:left;padding-left:0}
.barrow{display:grid;grid-template-columns:32px auto 88px;align-items:center;gap:10px;margin:15px 0}.stack{display:flex;height:26px;background:#f1f4f4;border-radius:4px;overflow:hidden}
.legend{display:flex;gap:9px 19px;flex-wrap:wrap;font-size:13px;margin:18px 0 6px}.legend i{display:inline-block;width:10px;height:10px;margin-right:5px;border-radius:2px}
.right{text-align:right} .em{color:#116b5f;font-weight:bold}.cols{display:grid;grid-template-columns:1fr 1fr;gap:22px}.note{font-size:13px}
@media(max-width:750px){main{padding:15px 12px}section{padding:16px}.cols{grid-template-columns:1fr}.barrow{grid-template-columns:26px auto 74px;gap:4px}}
</style><main><header><div class="k">MEMT / SGLANG　·　真实负载复核</div>
<h1>一条查询的时间花在哪里</h1><p>同一小时的 163 条逻辑查询，四次实际执行。每条长度和延迟都来自服务器回执，时间单位为毫秒。</p></header>
<nav><label>选择实验<select id="exp"><option value="ingress5">准备后有界接收与让行</option><option value="handoff1">剩余预算内再收一次</option></select></label>
<label>租户 · 查询摘要 · 会话轮次<select id="req"></select></label>
<button id="miss">查看交接案例</button><button id="cold">最大预填充</button><button id="reg">首词回退最多</button></nav>
<p id="desc"></p>
<section><h2 id="title"></h2><div id="bars"></div><div id="legend" class="legend"></div><p id="top" class="note"></p>
<div class="wide" id="detail"></div></section>
<section><h2>原生工作量和词元交付</h2><div class="wide" id="work"></div>
<p class="note">Q 表示查询预填充，C 表示记忆提交。提议词元与实际同成员词元按报价时已知的有序成员比较。最后一列批量包括后续加入的请求。设备计时与主机时间可重叠。</p></section>
<section><h2>怎样读这些时间</h2><div class="cols"><div><b>控制消息排队和入队后的等待分别看</b>
<p>准备前分为发起至控制消息发出，以及发出至工作进程开始准备。入队到获选包括等待首次进入候选和实际的候选竞争。准备到入队还包括回信、分词通道及其他执行中的批次。</p></div><div>
<b>每行的彩条只计算一次服务首词</b><p>计划到达首词还包括实际发起前的延迟。最大词间隔取本请求所有相邻输出的最大值。四轮按 A1、B1、B2、A2 的顺序执行，请按 A1 与 B1、A2 与 B2 配对查看。</p></div></div></section>
<small>GPU 4 · TP1 · 严格数值模式 · 固定时延门槛关闭 · 租户权重关闭 · 仅含匿名元数据 · 离线可用</small></main>
<script>
const DATA=__DATA__, F=__FIELDS__,names=['A1','B1','B2','A2'], $=id=>document.getElementById(id);
const stages=['发起至发出','消息排队','准备至入队','入队至获选','组批启动','前向调用','返回至首词'];
const colors=['#708da0','#b55d37','#dba53b','#805a97','#5d9675','#197977','#344f71'];
const fmt=x=>Number(x).toFixed(2), rows=()=>DATA[$('exp').value].q;
const unpack=r=>Object.fromEntries(F.map((k,i)=>[k,r[i]]));
const part=q=>[q.before_prepare-q.rpc_wait,q.rpc_wait,q.prep_native,q.native_choice,q.to_launch,q.first_to_last_run,q.after_return];
function table(dest,head,body){
 $(dest).innerHTML='<table><thead><tr>'+head.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+body.map(row=>'<tr>'+row.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>'}
function render(){
 const key=$('req').value, rr=rows()[key].map(unpack), mx=Math.max(...rr.map(r=>r.ttft));
 const base=$('exp').value==='ingress5';
 $('desc').textContent=base?'A 使用常规接收，B 增加有界接收和一次自愿让行。四轮均未使用新的时间估价。':'四轮保留同一套准备保护。仅 B 允许收到其他消息后，在同一预算内再收一次。KV 前缀预览只用于核对。';
 $('title').textContent=rr[0].tenant+'　·　'+key+'　·　输入 '+rr[0].input+'，输出 '+rr[0].output+' 个词元';
 $('legend').innerHTML=stages.map((s,j)=>'<span><i style="background:'+colors[j]+'"></i>'+s+'</span>').join('');
 $('bars').innerHTML=rr.map((r,i)=>'<div class="barrow"><b>'+names[i]+'</b><div class="stack">'+part(r).map((v,j)=>'<div title="'+stages[j]+' '+fmt(v)+' ms" style="background:'+colors[j]+';width:'+100*v/mx+'%"></div>').join('')+'</div><b class="right">'+fmt(r.ttft)+'</b></div>').join('');
 const delta=(a,b)=>{const d=rr[b].ttft-rr[a].ttft;return (d>0?'+':'')+fmt(d)};
 $('top').textContent='B 相对 A 的服务首词变化为 '+delta(0,1)+' 毫秒和 '+delta(3,2)+' 毫秒。正数表示等待变长。';
 table('detail',['轮次',...stages,'到达首词','最大词间隔'],rr.map((r,i)=>[names[i],...part(r).map(fmt),fmt(r.arrival_ttft),fmt(r.maxgap)]));
 table('work',['轮次','批号','角色','复用前缀','设备耗时','额外接收 / 命中','提议词元','实际同成员','最终批量'],rr.map((r,i)=>[names[i],r.first_batch,r.roles,r.cached,fmt(r.stream_ms),r.poll+' / '+r.hit,r.proposed,r.executed_prefix_tokens,r.tokens]));
}
function pick(id){$('req').value=id;render()}
function best(score){return Object.keys(rows()).map(k=>[k,score(rows()[k].map(unpack))]).sort((a,b)=>b[1]-a[1])[0][0]}
function init(){const prior=$('req').value;$('req').replaceChildren();Object.entries(rows()).sort((a,b)=>a[1][0][0].localeCompare(b[1][0][0])).forEach(([k,v])=>{let x=unpack(v[0]);$('req').add(new Option(x.tenant+' · '+k+' · 第 '+(x.turn+1)+' 轮',k))});pick(rows()[prior]?prior:DATA[$('exp').value].example)}
$('exp').onchange=init;$('req').onchange=render;$('miss').onclick=()=>pick(DATA[$('exp').value].example);
$('cold').onclick=()=>pick(best(v=>v[0].input-v[0].cached));$('reg').onclick=()=>pick(best(v=>v[1].ttft+v[2].ttft-v[0].ttft-v[3].ttft));init()
</script></html>"""




class Tail:
    def __init__(self):
        self.tail = self
        self.queue = self
        self.outcome = self
        self.evidence = self
        self.lifecycle = self
        self.effects = self

    def directory(self, name):
        require(name.isalnum() and len(name)<=32 and name!="resident", "invalid recording name")
        path=RUNS/name
        require(path.resolve()==path and path.parent==RUNS, "unsafe result location")
        return path

    def seal(self, d,*,old):
        """Accept only the archived code of this recording. Never execute it."""
        timeline=records(d/"progress.jsonl")
        day=not old and rd(d/"g2_design.json").get("trial")=="day_baseline"
        labels=LABELS[:1] if day else LABELS
        pin,nq,nc=workload(day,d/"trial")
        phases=[v["phase"] for v in timeline]
        require(phases[:4]==["preflight","idle_resident_handoff","trial_starting","trial_ready"]
                and phases[-4:]==["measurement_complete","restoring","restored","finished"]
                and "failure" not in phases and all(a["at"]<=b["at"] for a,b in zip(timeline,timeline[1:])),
                "measurement or service restoration incomplete")
        require([v["mode"] for v in timeline if v["phase"]=="recorded"]==list(labels)==
                [v["mode"] for v in timeline if v["phase"]=="running"], "wrong number or order of rounds")
        require(sha(d/"source293.json")==timeline[0]["source_sha256"]==timeline[-4]["source_sha256"]
                and timeline[0]["plan"]==pin, "source receipt drift")
        source=rd(d/"source293.json")
        active=rd(d/"trial/loaded.json")
        manifest=rd(d/"manifest.json")
        conf=rd(d/"config.json")
        require(active["modules"]==source["modules"] and active["pid"]==timeline[3]["rank"]==
                int((d/"trial/rank.ready").read_text()) and not active["weighted"] and active["tp"]==1 and
                active["chunk"]==-1 and active["page"]==1 and
                source["frozen_ns"]<=round(timeline[0]["at"]*1e9) and
                manifest["sources"]==source["sources"] and sha(d/"manifest.json")==source["manifest_sha256"]
                and sha(d/"config.json")==sha(d/"settings.json")==source["trial_config_sha256"]
                and source["controller"] in source["sources"] and sha(d/"sources293.zip")==source["archive_sha256"],
                "unverified activation")
        require(rd(d/"trial/config.json")==dict(conf,MEMT_STATE_DIRECTORY=conf["MEMT_LAB_277"]+"/state"),
                "server settings drift")
        expected={"project/"+k:v for k,v in source["sources"].items()}
        expected.update({"runtime/"+k.replace(".","/")+".py":v for k,v in active["modules"].items()})
        with zipfile.ZipFile(d/"sources293.zip") as z:
            require(len(z.namelist())==len(expected) and set(z.namelist())==set(expected)
                    and all(z.getinfo(n).file_size < 4*1024*1024 and
                            hashlib.sha256(z.read(n)).hexdigest()==v for n,v in expected.items()), "invalid source snapshot")
        require(sha(WORK/"dataset/mixed_trace_15k/corpus.jsonl")==CORPUS,"wrong corpus")
        if old:
            require(conf["MEMT_VDQ_OBJECTIVE"]=="slack_fit" and len(active["modules"])==15,"historical baseline")
        else:
            from proof293 import Proof293
            MODULES = Proof293.MODULES
            require(conf["MEMT_LAB_277"]==str(d/"trial") and active["import_root"]==str(WORK/"sglang-0.5.16/python")
                    and active["objective"]==timeline[3]["objective"]==timeline[-2]["objective"]=="tail"
                    and conf["MEMT_VDQ_SLO_PROFILE"]=="off" and active["thresholds"] is None
                    and not {"MEMT_VDQ_TTFT_MS","MEMT_VDQ_GAP_MS","MEMT_TENANT_WEIGHTS"}.intersection(conf)
                    and active["modules"].keys()==set(MODULES),"wrong isolated deployment")
            design=rd(d/"g2_design.json")
            if is_pressure(d/"trial"):
                selected=pressure_description()
                repair=design.get("intervention")=="execution_window"
                if repair:
                    registration=REPORT/(d.name+".preregister.json")
                    reg=rd(registration)
                    bridge="ingress" in reg or "ingress" in design
                    if bridge:
                        repeat="receive_retry" in reg or "receive_retry" in design
                        if repeat:
                            require(reg["receive_retry"]==design["receive_retry"]==[False,True,True,False]
                                    and active["startup_policy"]["receive_retry"] is False,
                                    "incorrect retry activation")
                        require(reg["ingress"]==design["ingress"]==([True]*4 if repeat else [False,True,True,False])
                                and conf["MEMT_TAIL_PREPARED_INGRESS"]=="1" and active["startup_policy"]["prepared_ingress"] is True,
                                "incorrect ingress activation")
                    if reg.get("native_default"):
                        boot=active["startup_policy"]
                        if "resource_guard" in reg or "resource_guard" in design:
                            require(reg["resource_guard"]==design["resource_guard"]==[True]*4
                                    and boot["kv_pressure_only"] is True,"L1 must stay fixed for all arms")
                        require(design["native_default"] and active["deterministic"] is True and
                                active["backend"]=="triton" and active["alignment"]==design["alignment"]==
                                reg["alignment"]==int(conf["MEMT_PREFILL_TILE"])==128 and
                                reg["numerics"]==design["numerics"]==conf["MEMT_NUMERICS"]=="strict"
                                and conf["MEMT_TAIL_EXECUTION_WINDOW"]=="1" and boot["window"]==reg["quanta"]
                                and boot["retry_slot"] and boot["handoff"] and boot["inline"],
                                "native startup or deterministic engine mismatch")
                    require(sha(registration)==design["prereg_sha"] and
                            reg["registered_ns"]<source["frozen_ns"] and reg["runtime_modules"]==active["modules"]
                            and reg["quanta"]==design["quanta"] and reg["input"]==selected
                            and reg["terminal_guard"]==design["terminal_guard"]==([True]*4 if bridge else [False,True,True,False])
                            and reg["slot_retry"]==design["slot_retry"]==[True]*4, "unregistered execution window")
                require(all(design[k]==selected[k] for k in ("plan","plan_metadata","selection","counts"))
                        and conf.get("MEMT_LAB_SLOT_TEST")=="1" and "MEMT_LAB_REAL_DAY" not in conf
                        and design["handoff_all"] is False and design["terminal_all_off"]==(not repair)
                        and design["price_change"] is False and design["slot_retry"]==([True]*4 if repair else [False,True,True,False])
                        and design["speedup"]==50 and design["hours"]==1
                        and (design["queries"],design["commits"])==(nq,nc)
                        and "memledger_lab/bench/tests/pressure_slice.py" in source["sources"],
                        "single-switch design drift")
            if day:
                require(conf.get("MEMT_LAB_REAL_DAY")=="1" and "MEMT_LAB_SLOT_TEST" not in conf and
                        design["mode"]=="diagnostic" and design["claim"] is False and
                        design["retry_slot"] is False and design["handoff_all"] is False and
                        design["hours"]==24 and design["speedup"]==50 and
                        design["plan_metadata"]==DAY_METADATA and (design["queries"],design["commits"])==(nq,nc),
                        "wrong full-day design")
            require(design["arms"]==(["A"] if day else list("ABBA")) and design["thresholds"] is None and design["cap_ms"]==4
                    and design["plan"]==pin and design["dataset"]==CORPUS,"arm design drift")
            require(sha(RUNS/"resident/config.json")==timeline[-2]["config_sha256"],"idle settings drift")
            require(not [r for r in re.findall("rid='([^']+)' but the state was deleted",
                        (d/"trial/server.log").read_text(errors="replace")) if not r.startswith("memt|warmup-")],
                    "unresolved business output")
        return timeline,source

    def arm(self, t, label, pos, *, old=False,day=False):
        _,nq,nc=workload(day,t)
        pressure=is_pressure(t)
        nu=pressure_description()["counts"]["tenants"] if pressure else 40
        rows,met,bs,pr,heads,pieces,outputs,cmap,choice,c,fs,z=receipts(t,label,day=day)
        joined=link(rows,c,fs,expected=nq)
        run=rd(t/label/"run.json")
        timing=latency_distribution(rows,run["seconds"],planned=nq)
        require(timing["valid_queries"]==nq and timing["committed"]==nc and len(rows)==nq+nc and
                not timing["failures"] and len(set(r["tenant"] for r in rows))==nu,"missing streams")
        protected=Counter()
        tmap={r["tenant"]:i+1 for i,r in enumerate(sorted(
            ({"tenant":u} for u in {r["tenant"] for r in rows}),key=lambda r:r["tenant"]))}
        if not old:
            a=z["handoff280"]
            hmap={x["uid"]:x for x in a["terminal"]}
            slot=rd(t.parent/"g2_design.json").get("trial")=="retry_slot"
            repair=pressure and rd(t.parent/"g2_design.json").get("intervention")=="execution_window"
            bridge=repair and "ingress" in rd(t.parent/"g2_design.json")
            require(a["native"] and a["treatment"]==((not pressure or repair) and (slot or bridge or pos in [1,2])) and len(a["terminal"])==len(hmap)==len(joined)
                    and hmap.keys()==joined.keys() and all(h[3] is None for s in z["window274"]["search"] for h in s[5])
                    and all(not r["ttft_budget_ms"] for r in rows if r["op"]=="query")
                    and all("peak_ms" in s[1] and not any(k[3] for k in s[2]) for s in z["decisions278"]),
                    "hidden budget or incomplete decision evidence")
            if day:
                require(not slot and pos==0 and not a["treatment"] and not z["retry_slot"]["enabled"],
                        "day diagnostic is not an intervention")
            if slot or day or pressure:
                info=z["retry_slot"]
                require(info["enabled"]==(repair or pos in [1,2]) and (day or rd(t/"config.json")["MEMT_LAB_SLOT_TEST"]=="1"),
                        "slot arm identity")
                seqmap={x[0]:x for x in z["window274"]["search"]}
                steps={};prev=min(seqmap)-1
                for i,entry,exit,seq,slot_id,members in z["window274"]["batch"]:
                    for n in range(prev+1,seq+1):steps[n]=i
                    prev=seq
                adds={x[0]:x for x in z["adder278"]}
                def count(when):
                    return rd(t/label/(when+".json"))["/memt/vdq"]["service_plan"]["counters"].get("retry_slot_conflict",0)
                delta=count("after")-count("before")
                require(delta==(len(info["conflicts"]) if info["enabled"] else 0),"retry count")
                protected["retries"]=delta
                protected["conflicts"]=len(info["conflicts"])
                for seq,uid,width in info["conflicts"]:
                    add=adds[seq]
                    require(seqmap[seq][6]==uid==add[1] and add[7]==width and add[8]=="OTHER" and
                            not add[9] and (add[2] or add[10] is not None),"conflict provenance")
                    if steps.get(seq+1)!=steps[seq]:continue
                    follow=seqmap[seq+1]
                    require(info["enabled"] and uid not in {v[0] for v in follow[5]}
                            and follow[4]==seqmap[seq][4], "same-scan retry is unsafe")
                    protected["rescanned"]+=1
                    if seq+1 in adds and adds[seq+1][9]:
                        require(any(r[0]==follow[6] for r in z["window274"]["batch"][steps[seq]][-1]),
                                "admission without execution")
                        protected["next_accepted"]+=1
            snap=rd(t/label/"summary.json")
            require(snap["thresholds"] is None and snap["rows"][0]==dict(group="all",**timing), "client metrics mismatch")
        individual=[]
        from bisect import bisect_right
        from collections import defaultdict
        selections = [v[0] for v in bs]
        turns = set()
        slots = defaultdict(list)
        for stamp,j,seq,slot,queue in z["window274"]["attempt"]:
            slots[j].append((stamp,slot))
        for rec,detail in zip(z["window274"]["search"],z["decisions278"],strict=True):
            seq,now,allow,running,prefix,options,winner=rec
            n,score,live,heads_detail,step=detail
            require(n==seq, "unmatched search")
            if "order" not in score:continue
            oldest = min(x[2] for x in options)
            require(abs((now-oldest)/M-score["head_wait_ms"])<.00001 and
                    (winner is None or next(x for x in options if x[0]==winner)[2]==oldest),
                    "eligible age order")
            if prefix:require(winner and score["order"]=="pack", "discarded available pack")
            if score["order"] in ("extend_first","decode_first"):
                g=[max(0.,(now-(last if last is not None else start if start is not None else now))/M)
                   for uid,last,start,failed in live]
                require(g and allow,"decode must be available")
                e,d,w=score["extend_ms"],score["decode_ms"],score["head_wait_ms"]
                pref=max([w+e]+[age+e+d for age in g])
                dec=max([w+d+e]+[age+d for age in g])
                require(math.isclose(score["peak_ms"],pref if winner else dec,abs_tol=.00001)
                        and (pref if winner else dec)<=min(pref,dec)+.00001,"wrong service order")
                protected["orders_checked"]+=1
            if score["order"]=="advance_stream":
                require(winner is None and not prefix and running and allow,"invalid progress yield")
        protected["packed"]=sum(len(v[8])>1 for v in bs)
        protected["selected"]=len(z["window274"]["search"])
        for h,(r,ts,f) in joined.items():
            ix=outputs[h]
            pub=f["public"]
            require(len(ix)==len(ts)==len(c["tokens_digest"][pub])==r["output_tokens"]
                    and f["success"] and f["end"]<=ts[-1]<=c["release"][pub][0]
                    and valid_controls(f, bool(repair and rd(t.parent/"g2_design.json").get("terminal_guard", [False,True,True,False])[pos]))
                    and all(v[3] and v[5]==f["lane"] for v in f["controls"])
                    and all(bs[i][4]<=u for i,u in zip(ix,ts)),"stream or confirmation gap")
            _,pick,arr,fee,live,prefix,selected,due=next(v for v in heads[h] if v[0]==choice[h])
            ready=heads[h][0][1];end=bs[ix[0]][4]
            require(selected and arr<=ready<=pick<=end<=ts[0] and (old or due is None),"first-token order")
            first=ttft(r)
            g=r["gaps_ms"]
            require(abs(first+r["lag_ms"]-r["planned_ttft_ms"])<0.01, "first-token clock mismatch")
            used=False
            if not old:
                q=hmap[h]
                require(bs[ix[-1]][4]<=q["entry"]<=q["terminal"]<=bs[ix[-1]][5] and
                        bs[ix[-2]][4]<=q["last"]<=bs[ix[-2]][5] and
                        q["expires"]==q["terminal"]+4*M and q["status_expires"]==q["fence"]+4*M and
                        q["terminal"]<=q["fence"]<=q["status"]<=f["end"] and
                        all(start<=q[k]<=stop for k,start,stop,*_ in f["controls"]), "worker acknowledgment mismatch")
                require(bool(q.get("compound"))==(len(f["controls"])==1)
                        and (not q.get("compound") or q["status"]==q["fence"]), "retirement proof mismatch")
                used=bool(q["yields"])
                require(used==(a["treatment"] and q["opportunity"] is not None) and
                        q["yields"]==q["fence_yields"]+q["status_yields"], "unaccounted yield")
                protected["eligible"]+=q["opportunity"] is not None
                offered=q.get("offered_turns",[])
                executed=q.get("active_turns",[])
                require(len({v[2] for v in offered})==len(offered)<=2 and
                        executed==(offered if a["treatment"] else []),"duplicate or unassigned active handoff")
                protected["active_offered"]+=len(offered)
                for stamp,continuation,fenced in executed:
                    j=bisect_right(selections,stamp)-1
                    require(j>ix[-1] and bs[j][0]<=stamp<=bs[j][1] and not bs[j][8]
                            and bs[j][6]=="DECODE" and bs[j][7]>0 and stamp<q["status"]
                            and ((q["fence"]<=stamp<q["status_expires"]) if fenced else
                                 (q["terminal"]<=stamp<min(q["expires"],q["fence"]))),
                            "yield did not produce a native decode in its time window")
                    require(slots[j] and (slots[j][-1][1] is not None)==continuation,"continuation mismatch")
                    if continuation:
                        slot=slots[j][-1][1]
                        subsequent=next((i for i in range(j+1,len(bs)) if bs[i][8]),None)
                        require(subsequent is not None and any(v[0]==slot for v in z["window274"]["batch"][subsequent][-1]),
                                "lost continuation after yield")
                        protected["continued"]+=1
                    protected["confirmed_active"]+=1
                    turns.add(j)
                if used:
                    require(q["terminal"]<=q["first_yield"]==q["opportunity"]<=q["last_yield"]<
                            min(q["status"],q["status_expires"]),"unbounded yield")
                    protected["acted"]+=1
                    protected["second_stage"]+=bool(q["status_yields"])
                    protected["after_first_expiry"]+=q["last_yield"]>=q["expires"]
            individual.append(dict(key=ident(r), tenant="T%02d"%tmap[r["tenant"]], ttft=first,
                  arrival_ttft=r["planned_ttft_ms"],lag=r["lag_ms"],maxgap=max(g,default=0),
                  terminal=g[-1] if g else 0.,normal=max(g[:-1],default=0),
                  pre=first-(ts[0]-arr)/M,eligible=(ready-arr)/M,queue=(pick-ready)/M,
                  compute=(end-pick)/M,delivery=(ts[0]-end)/M,choices=len(heads[h]),
                  visible_end=r["end_ms"]-r["at_ms"],guard=used,
                  prompt=r["prompt_sha256"],output=r["output_sha256"]))
        require(len({q["key"] for q in individual})==len(individual)==nq, "ambiguous query")
        protected["decode_turns"]=len(turns)
        return dict(name=("R"+str(pos+1) if old else NAMES[pos]),expected_tenants=nu,seconds=run["seconds"],batches=len(bs),
                    protected=protected,measurements=timing,queries=individual,records=rows)

    def aggregate(self, sub):
        people=defaultdict(list)
        allq=[]
        allrows=[]
        selected=Counter()
        for entry in sub:
            selected.update(entry["protected"])
            allrows.extend(entry["records"])
            allq.extend(entry["queries"])
            for row in entry["queries"]:
                people[row["tenant"]].append(row)
        require(all(len(people)==e["expected_tenants"] for e in sub),"tenant census")
        seconds=sum(e["seconds"] for e in sub)
        metrics=latency_distribution(allrows, seconds, planned=sum(e["measurements"]["planned_queries"] for e in sub))
        metrics.update(seconds=round(seconds,4),batches=sum(e["batches"] for e in sub),
                       tenant_count=len(people),protected=selected["acted"],second_stage=selected["second_stage"],
                       after_first_expiry=selected["after_first_expiry"],
                       **{k:selected[k] for k in ("decode_turns","continued","confirmed_active","active_offered",
                                                  "packed","orders_checked","selected","conflicts","retries","rescanned","next_accepted")})
        tenants=[]
        for k,arr in sorted(people.items()):
            item=dict(tenant=k, n=len(arr))
            for axis in ("ttft","arrival_ttft","maxgap","visible_end"):
                for pct,tag in ((.5,"median"),(.95,"p95"),(1.,"max")):
                    item[axis+"_"+tag]=quant([q[axis] for q in arr],pct)
            tenants.append(item)
        for k in ("ttft","arrival_ttft","maxgap"):
            metrics["worst_tenant_"+k+"_median_ms"]=max(t[k+"_median"] for t in tenants)
            metrics["tenant_p95_"+k+"_median_ms"]=quant([t[k+"_median"] for t in tenants],.95)
        worst=sorted(allq,key=lambda q:-q["ttft"])[:math.ceil(len(allq)/100)]
        metrics["slowest_queries"]=len(worst)
        for k in ("pre","eligible","queue","compute","delivery","choices"):
            metrics["slowest_"+k+"_mean"]=round(mean(q[k] for q in worst),3)
        return metrics,tenants

    def paired(self, left,right):
        a={x["key"]:x for x in left["queries"]}
        b={x["key"]:x for x in right["queries"]}
        require(a.keys()==b.keys() and len(a)==left["measurements"]["planned_queries"]==right["measurements"]["planned_queries"],"pairing")
        selected=[k for k in a if (a[k]["prompt"],a[k]["output"])==(b[k]["prompt"],b[k]["output"])]
        require(bool(selected),"no identical prompts and outputs")
        result=dict(pair=left["name"]+"-"+right["name"],logical=len(a),same_io=len(selected),
                    different_input=sum(a[k]["prompt"]!=b[k]["prompt"] for k in a))
        result["output_only"]=len(a)-len(selected)-result["different_input"]
        for metric in ("arrival_ttft","ttft","maxgap","visible_end"):
            delta=[b[k][metric]-a[k][metric] for k in selected]
            result[metric+"_better"]=sum(d<0 for d in delta)
            result[metric+"_worse"]=sum(d>0 for d in delta)
            result[metric+"_median_delta_ms"]=quant(delta,.5)
            result[metric+"_p99_delta_ms"]=quant(delta,.99)
            result[metric+"_max_delta_ms"]=quant(delta,1)
        return result

    def slot_impact(self, d, out):
        """Pair actual queued alternatives across explicit native slot conflicts."""
        trial = d / "trial"
        items = []
        arms = {}
        for pos, label in enumerate(LABELS):
            rows, _, _, _, heads, _, _, _, choices, client, finishes, native = receipts(trial, label)
            streams = link(rows, client, finishes, expected=workload(False,trial)[1])
            query = {h: ident(row) for h, (row, _, _) in streams.items()}
            searches = {s[0]: s for s in native["window274"]["search"]}
            exposed = Counter()
            for seq, refused, _ in native["retry_slot"]["conflicts"]:
                for candidate in searches[seq][5]:
                    rid = candidate[0]
                    if rid != refused and rid in query:
                        exposed[query[rid]] += 1
            calls = {}
            for rid, (row, _, _) in streams.items():
                chosen = next(r for r in heads[rid] if r[0] == choices[rid])
                key = ident(row)
                calls[key] = dict(wait=round((chosen[1]-heads[rid][0][1])/M, 3),
                                  service=round(ttft(row), 3), arrival=round(row["planned_ttft_ms"], 3),
                                  worst_gap=round(max(row["gaps_ms"], default=0.), 3),
                                  input=row["prompt_sha256"], output=row["output_sha256"],
                                  conflicts=exposed[key])
            arms[NAMES[pos]] = calls
        for control, test in (("A1","B1"), ("A2","B2")):
            for key, a in arms[control].items():
                b = arms[test][key]
                if not (a["conflicts"] or b["conflicts"]):
                    continue
                item = dict(pair=control+"-"+test, anon=key, input_equal=a["input"]==b["input"],
                            output_equal=a["output"]==b["output"])
                for letter, measurement in (("A",a), ("B",b)):
                    item.update({letter+"_"+k:v for k,v in measurement.items() if k not in ("input","output")})
                items.append(item)
        if items:
            save(out/"affected.csv", items)
        save(out/"affected.json", dict(items=items, query_exposures=len(items)))
        save(out/"queue.json", {arm:dict(max=max(v["wait"] for v in rows.values()),
                              p99=quant(v["wait"] for v in rows.values()),
                              affected=sum(v["conflicts"] > 0 for v in rows.values()))
                              for arm, rows in arms.items()})

    def audit(self, name):
        old=name=="history"
        d=LAB/"results/joint290/b" if old else self.directory(name)
        timeline,source=self.seal(d,old=old)
        out=REPORT/name
        day=not old and rd(d/"g2_design.json").get("trial")=="day_baseline"
        labels=LABELS[:1] if day else LABELS
        data=[self.arm(d/"trial",label,i,old=old,day=day) for i,label in enumerate(labels)]
        recorded=[v for v in timeline if v["phase"]=="recorded"]
        require(all(a["batches"]==r["batches"] and abs(a["seconds"]-r["seconds"])<1e-6 for a,r in zip(data,recorded)),
                "receipt totals")
        arms=[]
        individuals=[]
        for q in data:
            arms.append(dict(arm=q["name"], **self.aggregate([q])[0]))
            individuals.extend(dict(arm=q["name"],**{k:v for k,v in r.items() if k not in ("prompt","output")})
                               for r in q["queries"])
        groups={"history":data} if old else {"day":data} if day else {"A":[data[0],data[3]],"B":data[1:3],"all":data}
        totals={};people=[]
        for k,v in groups.items():
            totals[k],tenants=self.aggregate(v)
            people.extend(dict(group=k,**r) for r in tenants)
        comparisons=[] if day else [self.paired(data[l],data[r]) for l,r in [(0,1),(3,2),(0,3),(1,2)]]
        files=[d/k for k in ("source293.json","sources293.zip","progress.jsonl","settings.json","config.json","manifest.json")]
        if not old:files+=[d/"g2_design.json"]
        t=d/"trial"
        files+=[t/n for n in ("server.log","imports.jsonl","loaded.json","rank.ready","pid","config.json")]
        for label in labels:
            if day or is_pressure(t):files.append(t/label/"plan.json")
            files+=[t/label/n for n in ("run.json","plan.jsonl","before.json","after.json","events.jsonl","summary.json")]
            files+=[t/(label+"."+n) for n in ("client.json","finish.jsonl","batch.json","log")]
        require(all(f.is_file() and not f.is_symlink() and f.resolve().is_relative_to(d) for f in files),"missing evidence")
        ids={str(f.relative_to(d)):sha(f) for f in files}
        pin=out/"files.sha256.json"
        if pin.exists():require(rd(pin)==ids,"recording changed")
        else:save(pin,ids)
        meta=dict(schema="tail-receipts.v1",run=name,archived=old,source=str(d.relative_to(HOME)),plan=workload(day,t)[0],corpus=CORPUS,
                  sampler="real mixed_trace_15k, 50x, TP1, 40 tenants, 24 hours, single baseline" if day else "real mixed_trace_15k, 50x, TP1, 40 tenants, one-hour slice repeated four times",
                  objective="historical_slack_fit" if old else "tail",thresholds=[120,55] if old else None,weights=False,
                  gpu=4,receipts=sha(pin),source_hash=sha(d/"source293.json"),modules=source["modules"],
                  service_plan=source["modules"]["sglang.srt.memory.scheduler.service_plan"],
                  evaluator=sha(Path(__file__)),totals=totals,arms=arms,paired=comparisons,
                  full_day=day,performance_claim=False,paper_ready=False,release_ready=False)
        if is_pressure(t):
            meta["sampler"]="real mixed_trace_15k, 50x, TP1, complete sessions by input pressure, ABBA"
            meta["pressure"]=pressure_description()
        if not old and (is_pressure(t) or rd(d/"g2_design.json").get("trial") == "retry_slot"):
            self.slot_impact(d, out)
        for filename,rows in (("summary.json",meta),("metrics.csv",arms),("tenants.csv",people),
                             ("queries.csv",individuals),("pairs.csv",comparisons)):
            if filename!="pairs.csv" or comparisons:save(out/filename,rows)
        print(json.dumps({group:{k:v for k,v in r.items() if k in
             ("valid_queries","committed","protected","failures","valid_queries_per_s","slowest_queue_mean")
             or k.endswith("_p99_ms")} for group,r in totals.items()},ensure_ascii=False))
        return meta

    def main(self):
        ap=argparse.ArgumentParser(description=__doc__)
        group=ap.add_mutually_exclusive_group(required=True)
        group.add_argument("--module-metrics", type=Path, metavar="ARCHIVE", help="CPU audit of real archived module outcomes")
        group.add_argument("--check",action="store_true",help="CPU contracts and publication inventory, no GPU launch")
        group.add_argument("--evidence",metavar="RUN",help="join sealed recording with measured actions and tenant cohorts")
        group.add_argument("--review",metavar="RUN",help="verify measured mechanism, paired effects and registered holdout on CPU")
        group.add_argument("--audit",metavar="RUN",help="verify a completed recording or history on CPU")
        group.add_argument("--status",action="store_true",help="inspect our idle service, configuration and deployed files")
        group.add_argument("--alignment",metavar="RUN",help="prefill admission alignment audit")
        group.add_argument("--output-consistency",metavar="RUN",help="real token identity audit")
        group.add_argument("--repair",metavar="RUN",help="native windows with slot retry held on, ABBA")
        group.add_argument("--pressure",metavar="RUN",help="real pressure slice on GPU 4, only continuation retry varies")
        group.add_argument("--day",metavar="RUN",help="run one diagnostic day with no trial interventions on verified GPU 4")
        group.add_argument("--run",metavar="RUN",help="use only the verified idle GPU 4, run four real arms, restore our service")
        group.add_argument("--receive-retry",metavar="RUN",help="keep ingress fixed and vary a second receive within the same budget")
        ap.add_argument('--p0-capture',action='store_true',help='record bounded P0 receipts on a pressure or repair slice')
        args=ap.parse_args()
        if args.p0_capture and args.pressure is None and args.repair is None and args.receive_retry is None:
            ap.error('--p0-capture requires a short pressure or repair slice')
        if args.alignment is not None:
            os.environ["CUDA_VISIBLE_DEVICES"]=""
            self.alignment_diagnosis(args.alignment)
            return
        if args.output_consistency is not None:
            os.environ["CUDA_VISIBLE_DEVICES"]=""
            self.output_analyze(args.output_consistency)
            return
        if args.module_metrics is not None:
            print(json.dumps(self.evidence_evaluate(args.module_metrics), indent=2))
            return
        require(__debug__ and HOME.name == "memt-sglang" and WORK in
                (Path("/home/lxy/infra/1211"), Path("/home/lxy/infra/1211/memt-tail")), "unexpected workspace")
        if args.receive_retry is not None:args.repair=args.receive_retry
        if args.repair is not None:args.pressure=args.repair
        if args.review is not None:
            os.environ["CUDA_VISIBLE_DEVICES"]=""
            sys.modules.setdefault("tail",sys.modules[__name__])
            self.review(args.review)
            return
        if args.check or args.evidence is not None:
            os.environ["CUDA_VISIBLE_DEVICES"]=""
            sys.modules.setdefault("tail",sys.modules[__name__])
            if args.check:
                self.contracts()
            else:
                self.analyze(args.evidence)
            return
        if args.audit:
            os.environ["CUDA_VISIBLE_DEVICES"]=""
            self.audit(args.audit)
            return
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", HF_HUB_DISABLE_TELEMETRY="1",
                 DO_NOT_TRACK="1",OTEL_SDK_DISABLED="true",PYTHONPATH=str(WORK/"sglang-0.5.16/python"))
        for k in ("CUDA_VISIBLE_DEVICES","PYTEST_DISABLE_PLUGIN_AUTOLOAD","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
            env.pop(k,None)
        cmd=[sys.executable,"-B","-u",str(TEST/"controller290.py")]
        name=args.day if args.day is not None else args.pressure if args.pressure is not None else args.run
        if name is not None:
            require(name!="history" and not self.directory(name).exists() and not (REPORT/name).exists(),
                    "choose an unused run name")
            if args.pressure is not None:
                sys.modules.setdefault("tail",sys.modules[__name__])
                self.register_pressure(name,repair=args.repair is not None,receive_retry=args.receive_retry is not None)
            cmd+=["--day" if args.day is not None else "--repair" if args.repair is not None else "--pressure" if args.pressure is not None else "--run",name]
        if args.p0_capture:cmd.append("--p0-capture")
        sp.run(cmd,cwd=HOME,env=env,check=True)
        if name:self.audit(name)

    def sealed(self, name):
        root = self.tail.directory(name)
        timeline, source = self.tail.seal(root, old=False)
        meta = rd(REPORT / name / "summary.json")
        pin = REPORT / name / "files.sha256.json"
        require(sha(pin) == meta["receipts"] and meta["modules"] == source["modules"]
                and meta["objective"] == "tail" and meta["thresholds"] is None
                and meta["weights"] is False, "inconsistent recording")
        for rel, expected in rd(pin).items():
            f = root / rel
            require(not f.is_symlink() and f.resolve().is_relative_to(root.resolve())
                    and sha(f) == expected, "unsealed recording member")
        return root, meta, timeline

    def percentile(self, xs, p=.99):
        return round(sorted(xs)[ceil(p*len(xs))-1], 4) if xs else None

    def queue_breakdown(self, t, label, day):
        rows, _, bs, profiles, heads, pieces, outputs, commits, chosen, client, finish, z = receipts(t, label, day=day)
        streams = link(rows, client, finish, expected=workload(day,t)[1])
        w = z["window274"]
        ss = {s[0]:s for s in w["search"]}
        ds = {s[0]:s[1] for s in z["decisions278"]}
        adds = {a[0]:a for a in z["adder278"]}
        mapping = {}
        prev = min(ss)-1
        for i, _, _, end, _, members in w["batch"]:
            for seq in range(prev+1,end+1):
                mapping[seq] = i
            prev = end
        require(mapping.keys() == ss.keys() == ds.keys(), "incomplete scan join")
        conflict = {}
        for seq, uid, width in z["retry_slot"]["conflicts"]:
            a = adds[seq]
            require(ss[seq][-1] == uid == a[1] and a[7] == width and (uid in commits or uid in streams and a[6] is not None and a[5]-a[4]>a[6])
                    and a[8] == "OTHER" and not a[9] and (a[2] or a[10] is not None),
                    "missing native conflict evidence")
            conflict[seq] = uid
        alt = {seq:{v[0] for v in ss[seq][5] if v[0] in streams and v[0]!=conflict[seq]} for seq in conflict}
        attempts = {n for n, q in alt.items() if q}
        exposed = {uid for q in alt.values() for uid in q}
        retry = {s for s in conflict if mapping.get(s+1) == mapping[s]}
        accepted = {s for s in retry if s+1 in adds and adds[s+1][9] and ss[s+1][-1] in alt[s]}
        for s in accepted:
            uid=ss[s+1][-1]
            require(chosen[uid]==s+1 and pieces[uid][0][0]==mapping[s] and
                    ss[s][4]==ss[s+1][4], "unverified alternate dispatch")
        actual = {ss[s+1][-1] for s in accepted}
        disposition = Counter()
        for s in attempts:
            nxt = s+1
            if s not in retry:
                reason = "scan_end"
            elif s in accepted:
                reason = "admitted_query"
            elif nxt in conflict:
                reason = "another_slot_conflict"
            elif ss[nxt][-1] is None:
                reason = "no_offer_" + str(ds[nxt].get("order","unset"))
            elif nxt in adds and adds[nxt][9]:
                reason = "admitted_other"
            else:
                reason = "other_rejection"
            disposition[reason] += 1
        require(sum(disposition.values()) == len(attempts) and len(actual)==len(accepted),
                "ambiguous query after conflict")
        end_times=[v[5] for v in bs]
        kinds={}
        def kind(i):
            if i not in kinds:
                roles=set(bs[i][8])
                more=any(v[1]=="C" and pieces[v[0]][0][0] < i for v in w["batch"][i][-1])
                kinds[i] = ("decode" if not roles else "query" if roles=={"Q"} else "mixed"
                            if len(roles)>1 else "commit_continuation" if more else "commit_first")
            return kinds[i]
        result=[]
        for uid, (r, times, f) in streams.items():
            records=heads[uid]
            k=next(k for k, v in enumerate(records) if v[0]==chosen[uid])
            visits=records[:k+1]
            start, stop = visits[0][1], visits[-1][1]
            queue=stop-start
            require(queue>=0 and visits[-1][6] and mapping[chosen[uid]]==pieces[uid][0][0],
                    "missing selected query")
            outcome, physical = Counter(), Counter()
            blockers=Counter()
            for a,b in zip(visits, visits[1:]):
                seq = a[0]
                delta = b[1]-a[1]
                require(delta>=0 and uid in {v[0] for v in ss[seq][5]}, "eligibility drift")
                winner=ss[seq][-1]
                if seq in conflict:
                    require(uid in alt[seq] or conflict[seq]==uid,"wrong alternate")
                    reason=("other_commit_slot_denied" if conflict[seq] in commits else
                            "self_query_slot_denied" if conflict[seq]==uid else "other_query_slot_denied")
                    blockers[conflict[seq]]+=1
                elif winner is None:
                    reason=ds[seq]["order"]
                elif winner==uid:
                    reason="self_not_executed"
                else:
                    reason="older_commit" if winner in commits else "older_query"
                outcome[reason] += delta
            for i in range(bisect_right(end_times,start),outputs[uid][0]+1):
                if bs[i][0]>=stop:break
                duration=max(0,min(stop,bs[i][5])-max(start,bs[i][0]))
                physical[kind(i)]+=duration
            physical["outside_batch"]=queue-sum(physical.values())
            require(sum(outcome.values())==queue and sum(physical.values())==queue
                    and min(physical.values())>=0,"queue time is not conserved")
            result.append(dict(key=ident(r),ttft=ttft(r),arrival=r["planned_ttft_ms"],queue=queue/M,
                         lag=r["lag_ms"],visible=r["end_ms"]-r["at_ms"],
                         exposed=uid in exposed,alternate=uid in actual,scans=sum(blockers.values()),same_blocker=max(blockers.values(),default=0),
                         outcomes=outcome,physical=physical,tenant=r["tenant"],prompt=r["prompt_sha256"],
                         output=r["output_sha256"],gap=max(r["gaps_ms"],default=0.)))

        def report(selected):
            n=len(selected)
            if not n:return {"n":0}
            out=dict(n=n,tenants=len({v["tenant"] for v in selected}),
                     exposed=sum(v["exposed"] for v in selected),
                     repeated_same_blocker=sum(v["same_blocker"]>=2 for v in selected),
                     most_same_blocker=max(v["same_blocker"] for v in selected),
                     service_mean_ms=round(mean(v["ttft"] for v in selected),4),
                     service_p99_ms=self.percentile([v["ttft"] for v in selected]),
                     queue_mean_ms=round(mean(v["queue"] for v in selected),4),
                     queue_p99_ms=self.percentile([v["queue"] for v in selected]))
            for axis in ("outcomes","physical"):
                parts=Counter()
                for v in selected:parts.update(v[axis])
                out[axis+"_mean_ms"]={k:round(t/M/n,4) for k,t in parts.items()}
            return out
        def worst(field):
            return sorted(result,key=lambda v:(-v[field],v["key"]))[:ceil(.01*len(result))]
        groups={"service_worst_1pct":worst("ttft"),"arrival_worst_1pct":worst("arrival"),
                "queue_worst_1pct":worst("queue"),"all":result,
                "exposed":[v for v in result if v["exposed"]],
                "not_exposed":[v for v in result if not v["exposed"]]}
        return dict(slot_retry=z["retry_slot"]["enabled"],conflicts=len(conflict),
            conflicts_with_eligible_query=len(attempts),distinct_eligible_queries=len(exposed),
            rescans=len(retry),rescans_with_eligible_query=len(retry & attempts),
            alternate_query_dispatched=len(accepted),eligible_outcome=dict(disposition),
            groups={k:report(v) for k,v in groups.items()}),result

    def queue_run(self, name, *, observations=None):
        d,meta,_=self.sealed(name)
        day=meta["full_day"]
        arms={}
        for i,label in enumerate(LABELS[:1] if day else LABELS):
            arm,detail=self.queue_breakdown(d/"trial",label,day)
            if observations is not None:observations[NAMES[i]]=detail
            arms[NAMES[i]]=arm
        info=dict(schema="tail-queue.v1",recording=name,source_manifest=meta["receipts"],
                  reviewer=sha(Path(__file__)),arms=arms,causal_savings_claim=False)
        save(REPORT/name/"queue_attribution.json",info)
        for k,v in arms.items():
            print(name,k,json.dumps({n:x for n,x in v.items() if n!="groups"}))
            print(json.dumps(v["groups"]["service_worst_1pct"]))
        return info

    def verify_evidence(self, name, meta):
        base = REPORT / name / "evidence"
        check = rd(base / "checks.json")
        require(check["recording"] == name and check["raw_sha256"] == meta["receipts"]
                and check["source_sha256"] == meta["source_hash"] and check["thresholds"] is None
                and check["weights"] is False and check["TP"] == 1, "inconsistent evidence")
        for filename, h in check["digests"].items():
            require(Path(filename).name == filename and sha(base / filename)==h, "changed evidence table")
        return sha(base / "checks.json")

    def register_pressure(self, name,*,repair=False,receive_retry=False):
        """Close the input, arm and source checks before handing over the resident GPU."""
        import time
        from tail import CORPUS
        from proof293 import Proof293
        collect = Proof293.collect
        ENTRY = Proof293.ENTRY
        require(not self.tail.directory(name).exists(), "cannot preregister after recording")
        checks=rd(REPORT/"contracts.json")
        live=collect(ENTRY)[0]["modules"]
        code=checks["source_identity"]
        require(checks["window_checks_passed"] and checks["unified_tail"]["passed"]
                and code["modules"]==live and code["root_cli"]==sha(LAB/"tail.py")
                and code["reader"]==sha(LAB/"tail.py"), "run current CPU checks first")
        p=REPORT/(name+".preregister.json")
        if not p.exists():
            plan=dict(run=name, registered_ns=time.time_ns(), input=pressure_description(),
                      selector=sha(LAB/"bench/tests/pressure_slice.py"),corpus=CORPUS,
                      runtime_modules=live,tp=1,gpu=4,speedup=50,output_tokens=64,
                      objective="tail",thresholds=None,weights=False,arms=list(NAMES),
                      slot_retry=[False,True,True,False],terminal_guard=False,
                      diagnostic_price=False,nonempty_stop=False,claim=False,
                      comparison="Require lower service and arrival P99 in both AB pairs. Check same IO, queue, gap, commit, throughput and tenant interference.")
            if repair:
                plan.update(numerics="strict",native_default=True,alignment=128,resource_guard=[True]*4,
                            equivalence="Compare identical real prompt and committed payload chain, greedy token digests and first disagreement. Report all four and within-policy repeatability. No speed claim across different numerical profiles.",
                            intervention="execution_window",slot_retry=[True]*4,terminal_guard=[True]*4,ingress=[False,True,True,False],
                            quanta=dict(commit=512,query=2048,shared_only=True,pressure_only=True,prepare_guard=True), compound=[True]*4,
                            comparison="Only the prepared ingress guard varies: normal native receive (at most 3ms per poll within the 4ms preparation lease) and at most one discretionary turn per pending query, never ahead of a mandatory continuation or natural yield. Record service, RPC, prepare, native, choice and actual execution in both arms. No new price is activated. All arms retain L1 pressure, L2 window and L3 confirmation. Compare prepare to actual enqueue and first eligible search, including P95, P99 and maximum, and check mixed prefill and per-tenant regressions. Require identical prompt, published inputs and token digests for all four runs before a matched-work claim. Split query only with active decode. Limit a continuing write to 128 during a live query handoff under 4ms. Check P95 migration alongside P99. Report prior commit overlap, longest query end-to-end and final wait, maxgap and terminal P99, publication integrity, output divergence, arrival TTFT, throughput, equal-tenant medians and completion. Do not promote on a shifted tail or unverified semantics.")
            if receive_retry:
                require(repair,"receive retry requires fixed base guard")
                plan.update(ingress=[True]*4,receive_retry=[False,True,True,False],
                            comparison="Only the second socket check varies. On an unrelated nonempty receive, allow one more normal receive using the remainder of the SAME 3ms allowance within the original 4ms lease. Both arms keep ingress, pressure, quanta, continuation, terminal, prices and objectives fixed. The read-only native prefix preview is recorded on all arms. Require exact ordered accepted members for work verification, no input, prior payload or output divergence, lower service and arrival P99 in both pairs, and check tail displacement to P95, gaps, commit, throughput, worst tenant and normal traffic. No promotion on regression. No reuse or time-price claim from future cache hits.")
            with p.open("x") as dest:
                json.dump(plan,dest,indent=2)
        reg=self.preflight_ab(name)
        require((reg.get("intervention")=="execution_window")==repair and
                ("receive_retry" in reg)==receive_retry,"registered comparison differs")
        require(reg["runtime_modules"]==live and reg["corpus"]==CORPUS, "registered modules changed")
        print("registered",name,sha(p),flush=True)

    def preflight_ab(self, name):
        p = REPORT / (name + ".preregister.json")
        reg = rd(p)
        if name == "pressure1":
            require(sha(p) == AB_REG, "changed AB registration")
        repair=reg.get("intervention")=="execution_window"
        repeat="receive_retry" in reg
        if repeat:
            require(repair and reg.get("ingress")==[True]*4 and
                    reg["receive_retry"]==[False,True,True,False],"invalid receive retry registration")
        require(reg["run"] == name and reg["input"] == pressure_description() and
                sha(LAB / "bench/tests/pressure_slice.py") == reg["selector"] and reg["arms"] == list(NAMES)
                and reg["slot_retry"] == ([True]*4 if repair else [False,True,True,False])
                and reg["terminal_guard"] == (([True]*4 if "ingress" in reg else [False,True,True,False]) if repair else False)
                and ("ingress" not in reg or (repair and reg["ingress"]==([True]*4 if repeat else [False,True,True,False]) and reg["compound"]==[True]*4))
                and reg["diagnostic_price"] is False and reg["nonempty_stop"] is False
                and reg["thresholds"] is None and reg["weights"] is False and reg["objective"]=="tail"
                and (reg["gpu"],reg["tp"],reg["speedup"],reg["output_tokens"]) == (4,1,50,64),
                "unregistered arm or input")
        return reg

    def values(self, data):
        if not data:
            return dict(n=0)
        x = sorted(data)
        return dict(n=len(x), mean=round(mean(x),4), median=round(median(x),4),
                    p99=self.queue.percentile(x), worst=round(mean(x[-ceil(len(x)/100):]),4), peak=round(x[-1],4))

    def pair(self, a,b,keys):
        same = [k for k in keys if (a[k]["prompt"],a[k]["output"]) == (b[k]["prompt"],b[k]["output"])]
        result = dict(n=len(keys),same_io=len(same),changed_input=sum(a[k]["prompt"]!=b[k]["prompt"] for k in keys),
                      same_prompt_changed_output=sum(a[k]["prompt"]==b[k]["prompt"] and
                                                  a[k]["output"]!=b[k]["output"] for k in keys))
        if not keys:
            return result
        for axis in OUTCOME_AXES:
            aa,bb = [[r[k][axis] for k in keys] for r in (a,b)]
            diff = [y-x for x,y in zip(aa,bb)]
            result[axis] = dict(A=self.values(aa),B=self.values(bb),faster=sum(d<0 for d in diff),
                              slower=sum(d>0 for d in diff),mean_delta=round(mean(diff),4),
                              median_delta=round(median(diff),4))
        return result

    def index_queries(self, rows):
        out={q["key"]:q for q in rows}
        require(len(out)==len(rows),"nonunique logical queries")
        return out

    def compare(self, a,b,stable):
        require(a.keys()==b.keys() and all(a[k]["tenant"]==b[k]["tenant"] for k in a),
                "different logical workload or tenant")
        keys = sorted(a)
        affected=[k for k in keys if a[k]["exposed"]]
        alternate=[k for k in keys if b[k]["alternate"]]
        cohorts = dict(all=keys, equal_io=[k for k in keys if k in stable], exposed_in_A=affected,
                       exposed_in_A_equal_io=[k for k in affected if k in stable],
                       A_no_conflict=[k for k in keys if not a[k]["exposed"]],
                       dispatched_in_B=alternate, dispatched_in_B_equal_io=[k for k in alternate if k in stable])
        return {name:self.pair(a,b,v) for name,v in cohorts.items()}

    def snapshot(self, v):
        return {k:v[k] for k in METRICS}

    def session_hours(self, d, table):
        # Compare the preselected cohort with the day in context. Attribute the entire
        # session to its opening hour (not the query clock used in hours.csv).
        from pressure_slice import PressureSlice
        HOUR = PressureSlice.HOUR
        t=d / "trial" / LABELS[0]
        ids={s["session_key"]:s["arrival_ms"] // HOUR for s in records(t/"plan.jsonl")}
        slots={h:[] for h in range(24)}
        for r in records(t/"events.jsonl"):
            if r["op"]=="query":
                slots[ids[r["session_key"]]].append(table[ident(r)])
        require(sum(map(len,slots.values()))==len(table), "session hour coverage")
        slow={x["key"] for x in sorted(table.values(),key=lambda x:(-x["ttft"],x["key"]))[:ceil(len(table)/100)]}
        rule=pressure_description()["selection"]
        rows=[]
        for h,cohort in slots.items():
            rows.append(dict(virtual_hour=h,selected=h==rule["virtual_hour"],planned_overlap=rule["scores"][h][0],
                             prior_commit_tokens=rule["scores"][h][1], queries=len(cohort),
                             exposed=sum(q["exposed"] for q in cohort),
                             repeated=sum(q["same_blocker"]>=2 for q in cohort),
                             repeated_max=max((q["same_blocker"] for q in cohort),default=0),
                             day_slowest_count=sum(q["key"] in slow for q in cohort),
                             queue_p99_ms=self.queue.percentile([q["queue"] for q in cohort]),
                             ttft_p99_ms=self.queue.percentile([q["ttft"] for q in cohort]),
                             arrival_p99_ms=self.queue.percentile([q["arrival"] for q in cohort])))
        return rows

    def review(self, name):
        d = self.tail.directory(name)
        out = REPORT / name
        meta = rd(out/"summary.json")
        dig = self.verify_evidence(name,meta)
        observations={}
        queue = self.queue_run(name,observations=observations)
        tables = {n:self.index_queries(rows) for n,rows in observations.items()}
        result = dict(recording=name, schema="tail-outcome.v1", receipts=meta["receipts"], evidence=dig,
                      code=sha(Path(__file__)), queue=sha(out/"queue_attribution.json"),
                      performance_claim=False, paper_ready=False, release_ready=False)
        if meta["full_day"]:
            report=self.replication_run(name)
            reference=rd(REPORT/(name+".preregister.json"))["reference"]
            prior, old, _=self.queue.sealed(reference)
            require(old["plan"]==meta["plan"] and old["corpus"]==meta["corpus"]
                    and old["gpu"]==meta["gpu"]==4 and old["full_day"], "day drift")
            # Compare submitted and emitted data on logical events, without exposing their digests.
            by_hour=self.session_hours(d,tables["A1"])
            save(out/"session_hours.csv",by_hour)
            result["selected_in_context"]=next(x for x in by_hour if x["selected"])
            result["session_hours_sha"]=sha(out/"session_hours.csv")
            def index(day):
                rows=records(day/"trial"/LABELS[0]/"events.jsonl")
                queries=[r for r in rows if r["op"]=="query"]
                q={ident(r):(r["prompt_sha256"],r["output_sha256"]) for r in queries}
                require(len(q)==len(queries)==3584,"day query identity")
                return q
            a,b=index(prior),index(d)
            require(a.keys()==b.keys()==tables["A1"].keys(), "day identity drift")
            result.update(same_io=sum(a[k]==b[k] for k in a), changed_input=sum(a[k][0]!=b[k][0] for k in a),
                          same_input_changed_output=sum(a[k][0]==b[k][0] and a[k][1]!=b[k][1] for k in a),
                          reference=reference, prior=self.snapshot(old["totals"]["day"]), current=self.snapshot(meta["totals"]["day"]),
                          comparison="same trace, different runtime snapshots; descriptive only",
                          cost_pass=report["pass_all"],cost_sha=sha(out/"replication.json"))
        else:
            require(is_pressure(d/"trial") and tuple(tables)==NAMES,"review expects pressure ABBA")
            reg=self.preflight_ab(name)
            source=rd(d/"source293.json")
            require(reg["registered_ns"]<source["frozen_ns"] and reg["runtime_modules"]==meta["modules"]
                    and reg["corpus"]==meta["corpus"] and reg["input"]==meta["pressure"]
                    and reg["selector"]==source["sources"]["memledger_lab/bench/tests/pressure_slice.py"],
                    "unregistered runtime or input")
            repair=reg.get("intervention")=="execution_window"
            require(all((x["protected"]==0 or (repair and ("ingress" in reg or x["arm"] in ("B1","B2")))) and x["failures"]==0 and x["valid_queries"]==reg["input"]["counts"]["query"]
                        and x["committed"]==reg["input"]["counts"]["commit"] for x in meta["arms"])
                    and [v["slot_retry"] for v in queue["arms"].values()]==reg["slot_retry"], "arm mismatch")
            ks=tables["A1"].keys()
            require(all(x.keys()==ks for x in tables.values()),"incomplete pairing")
            stable={k for k in ks if len({(x[k]["prompt"],x[k]["output"]) for x in tables.values()})==1}
            paired={a+"-"+b:self.compare(tables[a],tables[b],stable) for a,b in
                    (("A1","B1"),("A2","B2"),("A1","A2"),("B1","B2"))}
            names=("A1-B1","A2-B2")
            direction={axis:all(paired[n]["all"][axis]["B"]["p99"] <
                                paired[n]["all"][axis]["A"]["p99"] for n in names) for axis in OUTCOME_AXES}
            result.update(registration=sha(REPORT/(name+".preregister.json")), stable_io=len(stable),
                          queries=len(ks), pairs=paired, both_pairs_lower_p99=direction,
                          directional_replication=direction["ttft"] and direction["arrival"],
                          arms={v["arm"]:self.snapshot(v) for v in meta["arms"]},
                          pooled={k:self.snapshot(meta["totals"][k]) for k in ("A","B")})
        save(out/"outcome.json",result)
        print(json.dumps({k:v for k,v in result.items() if k not in ("pairs","arms")}))
        return result

    def group(self, data, field):
        dest=defaultdict(list)
        for v in data:dest[v[field]].append(v)
        return dest

    def paired_check(self, arms):
        # Four repeats of the same logical workload. Never count them as independent trials.
        by={a["name"]:{q["key"]:q for q in a["queries"]} for a in arms}
        require(tuple(by)==NAMES and all(m.keys()==by["A1"].keys() for m in by.values()),"unequal logical cohorts")
        all_keys=sorted(by["A1"])
        require(all(len({m[k]["tenant"] for m in by.values()})==1 for k in all_keys),"unstable tenant mapping")
        stable=[k for k in all_keys if len({(m[k]["prompt"],m[k]["output"]) for m in by.values()})==1]
        require(stable,"no stable logical queries")
        details=[]; out=[]
        for sample,keys in (("all",all_keys),("equal_io_all_four",stable)):
            users=defaultdict(list)
            for k in keys:users[by["A1"][k]["tenant"]].append(k)
            for axis in EVIDENCE_AXES:
                per=[]
                for u,ks in sorted(users.items()):
                    x=[[by[name][k][axis] for name in pair for k in ks] for pair in (("A1","A2"),("B1","B2"))]
                    a,b=map(median,x)
                    la,lb=map(median_low,x)
                    v=dict(sample=sample,axis=axis,tenant=u,logical=len(ks),observations_per_arm=len(x[0]),
                           A_ms=round(a,4),B_ms=round(b,4),delta_ms=round(b-a,4),
                           A_lower_ms=round(la,4),B_lower_ms=round(lb,4))
                    details.append(v);per.append(v)
                def diff(l,r,k):return by[r][k][axis]-by[l][k][axis]
                pairs=[(diff("A1","B1",k),diff("A2","B2",k)) for k in keys]
                aa=[abs(diff("A1","A2",k)) for k in keys]
                bb=[abs(diff("B1","B2",k)) for k in keys]
                a1,b1=max(per,key=lambda v:v["A_ms"]),max(per,key=lambda v:v["B_ms"])
                out.append(dict(sample=sample,axis=axis,logical=len(keys),tenants=len(users),
                    single_key_tenants=sum(len(v)==1 for v in users.values()),
                    A_worst=a1["tenant"],A_worst_ms=a1["A_ms"],B_worst=b1["tenant"],B_worst_ms=b1["B_ms"],
                    tenants_slower=sum(v["delta_ms"]>0 for v in per),
                    tenants_slower_lower=sum(v["B_lower_ms"]>v["A_lower_ms"] for v in per),
                    tenant_macro_delta_ms=round(mean(v["delta_ms"] for v in per),4),
                    both_faster=sum(x<0 and y<0 for x,y in pairs),both_slower=sum(x>0 and y>0 for x,y in pairs),
                    pair1_median_ms=round(median(x for x,y in pairs),4),pair2_median_ms=round(median(y for x,y in pairs),4),
                    AA_abs_median_ms=round(median(aa),4),BB_abs_median_ms=round(median(bb),4),
                    AB_abs_median_ms=round(median(abs(z) for changes in pairs for z in changes),4)))
        return out,details

    def timing_marks(self, t,label,slot):
        rows,_,bs,_,heads,_,outputs,_,choices,client,fin,z=receipts(t,label)
        joined=link(rows,client,fin,expected=workload(False,t)[1])
        streams={ident(r):dict(head=ts[0],end=ts[-1],input=r["prompt_sha256"],output=r["output_sha256"],
                   tenant=r["tenant"],last_native=bs[outputs[h][-1]][4])
                 for h,(r,ts,f) in joined.items()}
        action=[];effect=[];exposed=set()
        if slot:
            alt=z["retry_slot"]
            require(alt["enabled"],"expected actual B intervention arm")
            searches={v[0]:v for v in z["window274"]["search"]}
            adds={v[0]:v for v in z["adder278"]}
            for seq,h,width in alt["conflicts"]:
                row=searches[seq]
                action.append(row[1])
                # The prior arm verifier has already checked the native rejection,
                # unchanged prefix, rescan provenance and actual execution membership.
                for uid,*rest in row[5]:
                    if uid!=h and uid in joined:exposed.add(ident(joined[uid][0]))
            # A different chosen, admitted member within the same native batch is
            # evidence of a rescan changing selection. Count it once, not per reject.
            last=min(searches)-1
            conflicts={x[0] for x in alt["conflicts"]}
            for i,entry,stop,seq,existing,members in z["window274"]["batch"]:
                seen=False
                for n in range(last+1,seq+1):
                    if seen and n in adds and adds[n][9]:
                        uid=adds[n][1]
                        require(uid in {v[0] for v in members},"rescan without execution")
                        effect.append((searches[n][1],ident(joined[uid][0]) if uid in joined else None))
                        break
                    seen=seen or n in conflicts
                last=seq
        else:
            for x in z["handoff280"]["terminal"]:
                if x["yields"]:
                    action.append(x["first_yield"])
                    effect.append((x["first_yield"],ident(joined[x["uid"]][0])))
        return streams,action,effect,exposed

    def divergence(self, t,arms,slot):
        out=[]
        for l,r in [(0,1),(3,2)]:
            a={v["key"]:v for v in arms[l]["queries"]}
            b={v["key"]:v for v in arms[r]["queries"]}
            links,action,effect,exposed=self.timing_marks(t,LABELS[r],slot)
            require(links.keys()==a.keys()==b.keys(),"stream key mismatch")
            first=min(action,default=None)
            first_effect=min((m for m,_ in effect),default=None)
            changed=[k for k in a if a[k]["prompt"]==b[k]["prompt"] and a[k]["output"]!=b[k]["output"]]
            targets={k for m,k in effect if k is not None}
            def count_before(stamp,keys):
                return sum(links[k]["end"]<stamp for k in keys) if stamp is not None else None
            out.append(dict(pair=NAMES[l]+"-"+NAMES[r],actions=len(action),realized=len(effect),
                        realized_queries=len(targets),candidate_queries=len(exposed) if slot else None,
                        same_io_realized_queries=sum(all(a[k][axis]==b[k][axis] for axis in ("prompt","output")) for k in targets),
                        same_prompt_changed_output=len(changed),completed_before_first_action=count_before(first,a),
                        changed_before_first_action=count_before(first,changed),
                        completed_before_first_realization=count_before(first_effect,a),
                        changed_before_first_realization=count_before(first_effect,changed),
                        no_realization=not effect))
        return out

    def window_activations(self, t,arms):
        result=[]
        for i,label in enumerate(LABELS):
            z=rd(t/(label+".batch.json"))
            terminal=z["handoff280"]["terminal"]
            pieces=[r for b in z["window274"]["batch"] for r in b[-1] if r[1]!="D"]
            result.append(dict(arm=NAMES[i],inline=sum(bool(f.get("compound")) for f in terminal),
                separate=len(terminal)-sum(bool(f.get("compound")) for f in terminal),
                yielded=sum(bool(f["yields"]) for f in terminal),
                changed_commits=len({r[0] for r in pieces if r[1]=="C" and r[6]!=128}),
                split_queries=len({r[0] for r in pieces if r[1]=="Q" and r[4]<r[5]}),
                commit_steps=sum(r[1]=="C" for r in pieces),query_steps=sum(r[1]=="Q" for r in pieces)))
        return result

    def clipped(self, a,b,u,v):
        return max(0.,min(b,v)-max(a,u))

    def pressure(self, armdata,*,historical=False):
        # A session runs serially, protected by the real runner's tenant mutex. Clip
        # actual work into each [planned, start) interval. No due time is a dispatch.
        bills={q["key"]:q for q in armdata["queries"]}
        ledger=[]
        for tenant,events in self.group(armdata["records"],"tenant").items():
            events.sort(key=lambda r:r["start_ms"])
            ends=[];counts=Counter();finished=set();last=None
            lane_end=0.
            for i,r in enumerate(events):
                lane=r["session_key"]
                require(r["at_ms"]<=r["start_ms"]+.001 and (not ends or ends[-1]<=r["start_ms"]+.001)
                        and r["start_ms"]<=r["end_ms"],"tenant lane order")
                require(lane not in finished,"session reused after closure")
                if i and last!=lane:lane_end=ends[-1]
                counts[lane]+=1
                if r.get("session_last"):finished.add(lane)
                if r["op"]=="query":
                    k=ident(r)
                    bill=bills[k]
                    a,b=r["at_ms"],r["start_ms"]
                    d={f:0. for f in PARTS[:5]}
                    contributors=Counter()
                    for prev in events[bisect_right(ends,a):i]:
                        u,v=prev["start_ms"],prev["end_ms"]
                        if prev["session_key"]!=lane:
                            d["other_session"]+=self.clipped(a,b,u,v)
                        elif prev["op"]=="commit":
                            d["prior_commit"]+=self.clipped(a,b,u,v)
                        else:
                            f=prev["first_token_ms"]
                            stop=f+sum(prev["gaps_ms"])
                            require(u<=f<=stop<=v+.01,"client phase order")
                            d["prior_first"]+=self.clipped(a,b,u,f)
                            d["prior_stream"]+=self.clipped(a,b,f,min(v,stop))
                            d["prior_finish"]+=self.clipped(a,b,min(v,stop),v)
                        contributors[prev["op"]]+=1
                    d["prior_lane_idle"]=max(0.,min(lane_end,b)-a)-d["other_session"]
                    require(d["prior_lane_idle"]>=-.01,"prior session overlap")
                    residue=b-a-sum(d.values())
                    require(residue>=-.01 and abs(b-a-bill["lag"])<.01,"unexplained lane overlap")
                    d["unassigned"]=residue
                    d.update({"service":bill["ttft"]} if historical else {p:bill[p] for p in PARTS[7:]})
                    require(abs(sum(d.values())-bill["arrival_ttft"])<.012 and
                            (historical or abs(sum(d[p] for p in PARTS[7:])-bill["ttft"])<.012),"first-token mass balance")
                    ledger.append(dict(**bill,**{p:d[p] for p in PARTS[:7]},lane=lane,turn=r["turn"],
                           active_events=sum(contributors.values()),input_tokens=r["input_tokens"],
                           output_tokens=r["output_tokens"],cached_tokens=r["cached_tokens"],
                           preceding="new_session" if last!=lane else events[i-1]["op"],
                           hour=int(r["at_ms"]*50//3600000)))
                ends.append(r["end_ms"])
                last=lane
            require(finished==counts.keys(),"missing session close")
        require(len(ledger)==len(bills) and {q["key"] for q in ledger}==bills.keys(),"incomplete pressure ledger")
        return ledger

    def worst(self, data,axis,p):
        return sorted(data,key=lambda x:(-x[axis],x["key"]))[:ceil(len(data)*p/100)]

    def describe_pressure(self, data,*,historical=False):
        result=[];intersections=[]
        for pct in [1,5,100]:
            groups={k:self.worst(data,k,pct) for k in ("arrival_ttft","ttft","maxgap")}
            for axis,sel in groups.items():
                keys={q["key"] for q in sel}
                people=Counter(q["tenant"] for q in sel)
                joint=dict(sample_pct=pct,axis=axis,n=len(sel),tenants=len(people),
                           sessions=len({q["lane"] for q in sel}),max_tenant_n=max(people.values()),
                           repeated_earlier_events=sum(q["active_events"]>=2 for q in sel),
                           prior_query=sum(q["preceding"]=="query" for q in sel),
                           prior_commit_n=sum(q["preceding"]=="commit" for q in sel),
                           new_session=sum(q["preceding"]=="new_session" for q in sel))
                for k in (*EVIDENCE_AXES,"lag","terminal","normal","input_tokens","output_tokens",*(PARTS[:7] if historical else PARTS)):
                    joint[k+"_mean"]=round(mean(q[k] for q in sel),4)
                joint["lag_share_pct"]=round(100*sum(q["lag"] for q in sel)/sum(q["arrival_ttft"] for q in sel),3)
                joint["queue_share_service_pct"]=None if historical else round(100*sum(q["queue"] for q in sel)/sum(q["ttft"] for q in sel),3)
                result.append(joint)
                if pct<100:
                    intersections.append(dict(sample_pct=pct,axis=axis,n=len(keys),
                       **{k:len(keys.intersection(q["key"] for q in v)) for k,v in groups.items()}))
        return result,intersections

    def day_tenants(self, data):
        rows=[]
        for u,qs in sorted(self.group(data,"tenant").items()):
            row=dict(tenant=u,queries=len(qs),sessions=len({q["lane"] for q in qs}))
            for k in (*EVIDENCE_AXES,"lag","queue"):
                vs=[q[k] for q in qs]
                row.update({k+"_median":round(median(vs),4),k+"_lower_median":quant(vs,.5),
                            k+"_p95":quant(vs,.95),k+"_maximum":quant(vs,1)})
            rows.append(row)
        return rows

    def hourly(self, data):
        out=[]
        for h,rows in sorted(self.group(data,"hour").items()):
            v=dict(hour=h,queries=len(rows),tenant_count=len(set(r["tenant"] for r in rows)))
            for k in ("arrival_ttft","ttft","maxgap","lag","queue"):
                vs=[q[k] for q in rows]
                v.update({k+"_p99":quant(vs),k+"_max":quant(vs,1),k+"_median":round(median(vs),4)})
            out.append(v)
        return out

    def gap_windows(self, t,label,day):
        """Decompose each request's worst visible pause on the worker monotonic clock."""
        rows,_,bs,_,_,pieces,outputs,cmap,choices,client,finish,z=receipts(t,label,day=day)
        joined=link(rows,client,finish,expected=workload(day,t)[1])
        hmap={i["uid"]:i for i in z["handoff280"]["terminal"]}
        batch_ends=[b[5] for b in bs]
        windows=[];observed=Counter();tx=defaultdict(list)
        for tid,d in z["tx"].items():
            tx[d["lane"]].append((d["begin"][0],tid))
        from route257 import Route257
        key = Route257.key
        committed={key(k):sorted((r for r in v if r["op"]=="commit"),key=lambda e:e["start_ms"])
                   for k,v in self.group(rows,"session").items()}
        require({k for k,v in committed.items() if v}==tx.keys(),"commit lane mismatch")
        for lane,calls in tx.items():
            for version,((_,tid),op) in enumerate(zip(sorted(calls),committed[lane],strict=True),1):
                d=z["tx"][tid]
                require(d["retired"] and (op["input_tokens"],op["published_version"])==(d["tokens"],version),
                        "commit input or published version mismatch")
                observed["published_versions"]+=1
        for h,(r,ts,f) in joined.items():
            require(f["lane"]==key(r["session"]),"public lane mismatch")
            require(len(ts)>=2 and len(ts)==len(r["gaps_ms"])+1,"gap denominator")
            gaps=r["gaps_ms"]
            j=max(range(len(gaps)),key=gaps.__getitem__)+1
            a,b=ts[j-1],ts[j]
            p=outputs[h][j]
            terminal=j==len(ts)-1
            require(a<=b and bs[p][4]<=b,"delivery order")
            emit=max(a,bs[p][4])
            v=Counter()
            start=bisect_right(batch_ends,a)
            for i in range(start,p+1):
                dur=self.clipped(a,emit,bs[i][0],bs[i][5])
                if not dur:continue
                kinds=set(bs[i][8])
                if i==p:
                    require(not kinds and bs[i][6]=="DECODE","non-native decode")
                    key_name="own_decode"
                elif not kinds:key_name="other_decode"
                elif kinds=={"C"}:key_name="commit_batch"
                elif kinds=={"Q"}:key_name="query_batch"
                else:
                    require(kinds=={"Q","C"},"unclassified batch")
                    key_name="mixed_batch"
                v[key_name]+=dur
            v["outside_batch"]=emit-a-sum(v.values())
            if terminal:
                item=hmap[h]
                seq=[emit,*[max(emit,item[k]) for k in ("terminal","fence","status")],b]
                require(sorted(seq)==seq,"invalid completion order")
                for k,x,y in zip(GAP_PARTS[6:],seq,seq[1:]):v[k]+=y-x
            else:v["deliver"]=b-emit
            require(sum(v.values())==b-a and min(v.values())>=0,"gap overlap or missing time")
            windows.append(dict(key=ident(r),is_final=int(terminal),client_gap=gaps[j-1],
                                interval_ms=(b-a)/M,clock_delta_ms=abs((b-a)/M-gaps[j-1]),
                                **{k:v[k]/M for k in GAP_PARTS}))
        summary=[]
        for pct in [1,5,100]:
            sub=self.worst(windows,"client_gap",pct)
            summary.append(dict(sample_pct=pct,n=len(sub),end_token=sum(v["is_final"] for v in sub),
                overlapping_commit_only=sum(v["commit_batch"]>0 for v in sub),
                overlapping_mixed=sum(v["mixed_batch"]>0 for v in sub),
                overlapping_query_only=sum(v["query_batch"]>0 for v in sub),
                client_gap_mean_ms=round(mean(v["client_gap"] for v in sub),4),
                observer_interval_mean_ms=round(mean(v["interval_ms"] for v in sub),4),
                max_clock_difference_ms=round(max(v["clock_delta_ms"] for v in sub),5),
                **{k+"_mean_ms":round(mean(v[k] for v in sub),4) for k in GAP_PARTS}))
        observed["native_continuations"]=sum(len(v)-1 for v in pieces.values())
        observed["query_continuations"]=sum(len(v)-1 for h,v in pieces.items() if h not in cmap)
        observed["native_batches"]=len(bs)
        observed["all_streams"]=len(joined)
        observed["all_tokens"]=sum(len(ix) for ix in outputs.values())
        observed["attempts_observed"]=int("attempt283" in client)
        observed["retired_transactions"]=sum(v["retired"] for v in z["tx"].values())
        observed["continuous_version_lanes"]=len(tx)
        return summary,dict(observed)

    def prediction(self, t,label,*,holdout=None):
        """Join actual, unmodified score to the next native step and live output.

        No elapsed time from the rejected order is imputed. Calculate on unique
        dispatches; a rejected suggestion cannot stand in for a dispatched one.
        """
        z=rd(t/(label+".batch.json"))
        bs=z["batches"]; w=z["window274"]
        scans={s[0]:s for s in w["search"]}
        scores={s[0]:s for s in z["decisions278"]}
        require(scans.keys()==scores.keys(),"decision identity")
        by_stream=defaultdict(list)
        for i,entry,stop,seq,slot,members in w["batch"]:
            for uid,role,*rest in members:
                if role!="C" and rest[-2]==rest[-3]+1:by_stream[uid].append(i)
        adds={k[0]:k for k in z["adder278"]}
        prev=min(scans)-1;items=[]
        count=Counter()
        for i,entry,stop,end,slot,members in w["batch"]:
            start=prev+1
            prev=end
            for seq in range(start,end+1):
                n,now,allow,live,prefix,heads,winner=scans[seq]
                _,score,active,_,_=scores[n]
                order=score.get("order")
                if order not in ("extend_first","decode_first","advance_stream"):continue
                count["observed"]+=1
                require(allow and live and not prefix,"unavailable competition")
                uids={v[0] for v in members}
                if not (bs[i][0]<=now<=bs[i][1]):
                    count["earlier_search"]+=1;continue
                if winner is not None and winner not in uids:
                    count["native_rejection"]+=1;continue
                if winner is None and bs[i][8]:
                    count["different_forward"]+=1;continue
                require(set(live)=={x[0] for x in active},"wrong live members")
                heads_ready=[]
                for uid in live:
                    steps=by_stream[uid]
                    pos=bisect_right(steps,i-1)
                    if pos<len(steps):heads_ready.append(steps[pos])
                if len(heads_ready)!=len(live):
                    count["missing_live_output"]+=1;continue
                count["joined"]+=1
                target=max(heads_ready)
                require(target>=i and (winner is None or target>i),"live output ordering")
                following=range(i,target)
                multiple=len(members)>1 and winner is not None
                typ="decode" if winner is None else "packed" if multiple else "single"
                path="".join(sorted(set(bs[i][8]))) or "D"
                predicted=score["decode_ms"]+(score["extend_ms"] if winner is not None else 0.)
                real=(bs[target][4]-now)/M
                # Compare the last pre-admission quote with the first one only
                # when that quote covers the exact same ordered native batch.
                matching=[];shape=None
                if multiple:
                    for s in range(seq+1,end+1):
                        if s not in adds or not adds[s][9]:continue
                        scan=scans[s]
                        if [*scan[4],scan[-1]]!=[r[0] for r in members] or set(scan[3])!=set(live):continue
                        rec=scores[s][1]
                        require(rec["order"]=="pack","wrong packed quote")
                        if n not in adds or not adds[n][9] or adds[n][1]!=winner or adds[s][1]!=scan[-1]:continue
                        # Build the covariates using only roles visible in candidate
                        # scans. Membership is checked against the recorded batch.
                        roles={scans[k][6]:next(item[1] for item in scans[k][5] if item[0]==scans[k][6])
                               for k in range(n,s+1) if k in adds and adds[k][9]}
                        if not all(m[0] in roles for m in members):continue
                        require(all(m[1]==("C" if roles[m[0]] else "Q") for m in members),"role drift")
                        commits=sum(roles[m[0]] for m in members)
                        shape=(len(members)-commits,commits,len(live))
                        matching.append(rec["extend_ms"]+rec["decode_ms"])
                require(len(matching)<=1,"ambiguous matched pack")
                items.append(dict(i=i,active=tuple(sorted(live)),winner=winner,order=order,kind=typ,path=path,live=len(live),steps=target-i,
                             predicted=predicted,real=real,error=real-predicted,
                             intervening=sum(1 for j in following if bs[j][8]),
                             packed_after=multiple,forward=(bs[i][4]-now)/M,
                             est_forward=score["decode_ms"] if winner is None else score["extend_ms"],
                             start_ns=now,end_ns=bs[target][4],matched=bool(matching),shape=shape,
                             members=len(members),packed_quote=matching[0] if matching else None,
                             packed_error=real-matching[0] if matching else None))
        # Some native paths call the selector twice before dispatching a single decode.
        # Keep the last matching decision when both name the same active work.
        grouped=self.group(items,"i")
        unique=[]
        for bucket in grouped.values():
            if len({(r["winner"],r["active"],r["order"]) for r in bucket})!=1:
                count["ambiguous_scans"]+=len(bucket)
            else:
                unique.append(bucket[-1])
                count["additional_scans"]+=len(bucket)-1
        items=unique
        count["joined"]=len(items)
        require(count["observed"]==sum(v for k,v in count.items() if k!="observed"),"comparison loss")
        summary=[]
        for (order,kind,path),g in sorted(self.group3(items).items()):
            final=[v for v in g if v["packed_error"] is not None]
            summary.append(dict(order=order,kind=kind,roles=path,n=len(g),
                       mean_predicted_ms=round(mean(x["predicted"] for x in g),4),
                       mean_measured_ms=round(mean(x["real"] for x in g),4),
                       error_median_ms=round(median(x["error"] for x in g),4),
                       error_max_ms=quant([x["error"] for x in g],1),
                       error_p95_ms=quant([x["error"] for x in g],.95),
                       abs_error_median_ms=round(median(abs(x["error"]) for x in g),4),
                       more_than_one_extend=sum(x["intervening"]>1 for x in g),
                       underestimated=sum(x["error"]>0 for x in g),
                       final_quotes=len(final),
                       initial_same_mae_ms=round(mean(abs(x["error"]) for x in final),4) if final else None,
                       final_same_mae_ms=round(mean(abs(x["packed_error"]) for x in final),4) if final else None,
                       final_same_under=sum(x["packed_error"]>0 for x in final)))
        if holdout is not None:
            holdout["report"]=self.validate_window(items,bs,holdout)
            holdout["diagnostic"]=self.diagnose_window_cost(items,bs,holdout["report"])
        return summary,dict(count)

    def group3(self, data):
        out=defaultdict(list)
        for v in data:out[v["order"],v["kind"],v["path"]].append(v)
        return out

    def archived_day(self):
        src=rd(REPORT/"history/day.json")
        validate_day(DAY_ROOT)
        require(src["plan"]==workload(True)[0] and src["corpus"]==CORPUS and
                src["sha"]==sha(DAY_ROOT/"events.jsonl") and not src["same_configuration"],"archived day drift")
        events=checked_events(DAY_ROOT,index(records(DAY_ROOT/"plan.jsonl")))
        require((len(events),sum(r["op"]=="query" for r in events))==(5000,3584),"old inputs")
        tmap={t:"T%02d"%(i+1) for i,t in enumerate(sorted({r["tenant"] for r in events}))}
        queries=[dict(key=ident(r),tenant=tmap[r["tenant"]],arrival_ttft=r["planned_ttft_ms"],
                   ttft=ttft(r),lag=r["lag_ms"],visible_end=r["end_ms"]-r["at_ms"],
                   maxgap=max(r["gaps_ms"],default=0.),terminal=(r["gaps_ms"] or [0.])[-1],
                   normal=max(r["gaps_ms"][:-1],default=0.)) for r in events if r["op"]=="query"]
        data=self.pressure(dict(queries=queries,records=events),historical=True)
        return self.describe_pressure(data,historical=True)

    def analyze(self, name):
        d=self.tail.directory(name)
        timeline,source=self.tail.seal(d,old=False)
        out=REPORT/name
        evidence=out/"evidence"
        pin=out/"files.sha256.json"; meta=rd(out/"summary.json")
        day=meta["full_day"]
        design=rd(d/"g2_design.json")
        require(meta["run"]==name and meta["receipts"]==sha(pin) and
                meta["source_hash"]==sha(d/"source293.json") and
                meta["modules"]==source["modules"] and meta["objective"]=="tail"
                and meta["thresholds"] is None and meta["weights"] is False and
                meta["plan"]==workload(day,d/"trial")[0] and meta["corpus"]==CORPUS and
                day==(design.get("trial")=="day_baseline"),"unmatched summary")
        labels=LABELS[:1] if day else LABELS
        keys=rd(pin)
        require(len(keys)==13+len(labels)*(10+int(day or is_pressure(d/"trial"))),"incomplete receipt inventory")
        def verify():
            for rel,expected in keys.items():
                file=d/rel
                require(not file.is_symlink() and file.resolve().is_relative_to(d) and sha(file)==expected,
                        "receipt changed "+rel)
        verify()
        t=d/"trial"
        resource_rows=[];arms=[];ps=[];overlaps=[];gaps=[];predictions=[];counts={};notices={}
        for i,label in enumerate(labels):
            a=self.tail.arm(t,label,i,day=day)
            require(a["seconds"]==[v for v in timeline if v["phase"]=="recorded"][i]["seconds"],"arm does not match receipt")
            arms.append(a)
            data=self.pressure(a)
            p,overlap=self.describe_pressure(data)
            g,confirmed=self.gap_windows(t,label,day)
            split=None
            if day and name=="daybase":
                split=dict(source_sha=meta["source_hash"],
                           start_ns=round(next(o["at"] for o in timeline if o["phase"]=="running")*1e9),
                           end_ns=round(next(o["at"] for o in timeline if o["phase"]=="recorded")*1e9))
            e,scans=self.prediction(t,label,holdout=split)
            tag=a["name"]
            resource_rows.append(dict(arm=tag,**self.resources(t,label,a["records"])))
            counts[tag]=confirmed;notices[tag]=scans
            for dest,src in [(ps,p),(overlaps,overlap),(gaps,g),(predictions,e)]:
                dest.extend(dict(arm=tag,**r) for r in src)
        tables={"resources.csv":resource_rows,"pressure.csv":ps,"overlap.csv":overlaps,"intervals.csv":gaps,"prediction.csv":predictions}
        if day:
            if split is not None:
                tables["holdout_result.json"]=split["report"]
                tables["cost_diagnostic.json"]=split["diagnostic"]
            old,j=self.archived_day()
            tables.update({"day_tenants.csv":self.day_tenants(data),"hours.csv":self.hourly(data),
                             "historical_tp2_pressure.csv":old,"historical_tp2_overlap.csv":j})
        else:
            profiles,people=self.paired_check(arms)
            # In the window trial both arms retry, so the first retry cannot
            # identify the first treatment. Report action clocks separately.
            actions=(self.window_activations(t,arms) if design.get("intervention")=="execution_window"
                     else self.divergence(t,arms,is_pressure(t) or design.get("trial")=="retry_slot"))
            tables.update({"repeat.csv":profiles,"tenants_median.csv":people,"activation.csv":actions})
        verify()
        for f,rows in tables.items():save(evidence/f,rows)
        proof=dict(schema="tail-evidence.v1",recording=name,full_day=day,
                   raw_sha256=sha(pin),source_sha256=meta["source_hash"],
                   audit_code=sha(Path(__file__)),reader_code=sha(LAB/"tail.py"),
                   digests={f:sha(evidence/f) for f in tables},
                   selected_counts=notices,verified=counts,
                   TP=1,thresholds=None,weights=False,performance_claim=False,
                   failure_recovery_proven=False,paper_ready=False,release_ready=False)
        save(evidence/"checks.json",proof)
        print(json.dumps(dict(recording=name,full_day=day,arms=len(arms),
                    verified=sum(v["all_streams"] for v in counts.values()),tables=len(tables))))
        return proof

    def contracts(self):
        """Repository safety inventory and CPU-only regression, without lab stubs."""
        import os, subprocess as sp, sys, re
        from proof293 import Proof293
        collect = Proof293.collect
        ENTRY = Proof293.ENTRY
        from tail import TEST
        environment=dict(os.environ,CUDA_VISIBLE_DEVICES="",PYTHONDONTWRITEBYTECODE="1",
            PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
            PYTHONPATH=os.pathsep.join(map(str,[WORK/"sglang-0.5.16/python",LAB/"bench/python",LAB,TEST])),
            HF_HUB_DISABLE_TELEMETRY="1",DO_NOT_TRACK="1",OTEL_SDK_DISABLED="true")
        require(not any(k.startswith("MEMT_") for k in environment),"use a clean CPU environment")
        def execute(cmd,*,check=True):
            return sp.run(cmd,stdin=sp.DEVNULL,capture_output=True,text=True,timeout=160,cwd=HOME,
                          env=environment,check=check)
        coverage=validate_day(DAY_ROOT)
        require(sha(WORK/"dataset/mixed_trace_15k/corpus.jsonl")==CORPUS,"corpus drift")
        overlay=execute([sys.executable,"-B","tools/sync_overlay.py","check","--target",str(WORK/"sglang-0.5.16")])
        active=collect(ENTRY)[0]["modules"]
        helpers=tuple("memledger_lab/bench/tests/"+name+".py" for name in (
            "unified_tail_model", "batch_window_model", "verify_unified_tail"))
        inputs={n:sha(HOME/n) for n in (*TESTS,*helpers)}
        cmd=[sys.executable,"-B","-m","pytest","--noconftest","-q","-p","no:cacheprovider",
             "--disable-warnings","--tb=short","--maxfail=4",*TESTS]
        p=execute(cmd,check=False)
        last=p.stdout.strip().splitlines()[-1:] or ["pytest reported no results"]
        passed=re.search(r"\b(\d+) passed\b",last[0])
        if p.returncode or not passed or re.search(r"skipped|xfailed|deselected",last[0]):
            print((p.stdout+p.stderr)[-1800:]);raise ValueError("contract tests incomplete")
        validation=execute([sys.executable,"-B",helpers[-1]],check=False)
        if validation.returncode:
            print((validation.stdout+validation.stderr)[-2200:])
            raise ValueError("unified tail validation failed")
        replay=json.loads(validation.stdout)
        require(replay["passed"] and replay["planner_sha256"]==active["sglang.srt.memory.scheduler.service_plan"]
                and replay["model_sha256"]==inputs[helpers[0]] and replay["verifier_sha256"]==inputs[helpers[-1]],
                "unverified scheduler or contract")
        require(inputs=={n:sha(HOME/n) for n in (*TESTS,*helpers)} and active==collect(ENTRY)[0]["modules"],
                "tree changed while checking")
        tracked=execute(["git","ls-files","-z"]).stdout.strip("\0").split("\0")
        review={k:sum(f.startswith("memledger_lab/"+k+"/") for f in tracked)
                for k in ["results","artifacts","bench/tests/traces"]}
        probes=["memledger_lab/results/tail/daybase/trial/guard1_target/events.jsonl",
                "memledger_lab/results/tail/daybase/sources293.zip","memledger_lab/results/tail/daybase/config.json",
                "docs/research/tail/slot/queries.csv","docs/research/tail/slot/affected.csv"]
        hidden=execute(["git","check-ignore","--no-index",*probes],check=False)
        require(hidden.returncode==0 and set(hidden.stdout.splitlines())==set(probes),"private receipts not excluded")
        report=dict(schema="tail-contracts.v1",trial="CPU regression, no GPU recovery claim",
             tests=inputs,command=cmd[1:10],result=last[0],passed=int(passed.group(1)),
             unified_tail=replay,window_checks_passed=replay["passed"],
             source_identity={"root_cli":sha(LAB/"tail.py"),"reader":sha(Path(__file__)),"modules":active},
             full_day_inputs=coverage,overlay_verified=True,ignored_new_data_paths=len(probes),
             tracked_review=review,tracked_files=len(tracked),
             root_license_detected=any(x.upper().startswith(("LICENSE","COPYING")) and "/" not in x for x in tracked),
             cli_tracked="memledger_lab/tail.py" in tracked,
             portable_install_validated=False,redistribution_review=False,privacy_review=False,
             hardware_fault_recovery=False,performance_claim=False,paper_ready=False,release_ready=False)
        save(REPORT/"contracts.json",report)
        print(json.dumps({k:report[k] for k in ("result","window_checks_passed","tracked_review","ignored_new_data_paths","cli_tracked",
                         "root_license_detected","hardware_fault_recovery","paper_ready","release_ready")}))
        return report

    def diagnose_window_cost(self, items, batches, registered):
        """Retrospective diagnosis only. Never replace the registered holdout.

        The estimator sees the final quote and pre-admission counts, never the
        measured wait of the window it is pricing. All observations must have
        completed before the original training boundary.
        """
        cutoff = batches[0][0] + 864 * 10**9
        train, later = defaultdict(list), []
        for x in items:
            if x["kind"] != "packed" or x["order"] != "extend_first" or not x["matched"]:
                continue
            require(all(isfinite(v) and v >= 0 for v in (x["real"], x["packed_quote"])),
                    "invalid observed window or quote")
            if x["end_ns"] < cutoff:
                train[x["shape"][:2]].append((x["shape"], x["real"], x["packed_quote"]))
            elif x["start_ns"] >= cutoff:
                later.append(x)
        require(sum(map(len, train.values())) == registered["split"]["training"]
                and len(later) == registered["split"]["held_out"], "chronological cohort drift")

        def center(shape, rows, quote):
            exact = [elapsed for key, elapsed, _ in rows if key == shape]
            if len(exact) >= 3:
                return median(exact), "exact"
            if len(rows) >= 3:
                return median(elapsed for _, elapsed, _ in rows), "same_counts"
            return quote, "packed"

        def under95(errors):
            return max(0., sorted(errors)[ceil(.95 * len(errors)) - 1])

        # Keep the point estimate and its one-sided risk separate. The prior's
        # tail error belongs to a different predictor, so it is reported for
        # diagnosis and never deducted from the new predictor's own reserve.
        # Below 20 observations the empirical P95 would be the maximum.
        margins, prior_under = {}, {}
        for key, rows in train.items():
            if len(rows) < 20:
                continue
            residuals = []
            for i, (shape, elapsed, quote) in enumerate(rows):
                estimate, _ = center(shape, rows[:i] + rows[i+1:], quote)
                residuals.append(elapsed - estimate)
            margins[key] = under95(residuals)
            prior_under[key] = under95([v-q for _, v, q in rows])

        groups = defaultdict(list)
        for x in later:
            shape, quote = x["shape"], x["packed_quote"]
            key = shape[:2]
            c, source = center(shape, train.get(key, ()), quote)
            guarded = c + margins.get(key, 0.)
            baseline = c if source == "exact" else quote
            for role in (x["path"], "all"):
                groups[role].append((source, x["real"] - baseline, x["real"] - c,
                                     x["real"] - guarded, key in margins))

        stats = {}
        for role, rows in groups.items():
            original = [r[1] for r in rows]
            corrected = [r[2] for r in rows]
            risk = [r[3] for r in rows]
            before = next(r for r in registered["groups"]
                          if r["roles"] == role and r["model"] == "calibrated")
            require(before["n"] == len(rows) and before["mae_ms"] == round(mean(map(abs,original)),4)
                    and before["under_p95_ms"] == round(under95(original),4), "original estimator drift")
            stats[role] = dict(n=len(rows), support=dict(Counter(x[0] for x in rows)),
                fallback_abs_error_ms=round(sum(abs(r[1]) for r in rows if r[0]!="exact"),4),
                total_abs_error_ms=round(sum(map(abs,original)),4),
                original_mae_ms=before["mae_ms"], original_under_p95_ms=before["under_p95_ms"],
                diagnostic_mae_ms=round(mean(map(abs,corrected)),4),
                diagnostic_under_p95_ms=round(under95(corrected),4),
                diagnostic_max_under_ms=round(max(0., max(corrected)),4),
                reserve_coverage=sum(r[4] for r in rows),
                guarded_mae_ms=round(mean(map(abs,risk)),4),
                guarded_under_p95_ms=round(under95(risk),4),
                guarded_max_under_ms=round(max(0.,max(risk)),4))
        return dict(schema="tail-cost-diagnosis.v1", source_proof=registered["source_proof"],
                    split=registered["split"], unseen_roles=registered["unseen_roles"],
                    reserves=[dict(queries=k[0],commits=k[1],training=len(train[k]),ms=round(v,4),
                                   prior_under_p95_ms=round(prior_under[k],4))
                              for k,v in sorted(margins.items())],
                    groups=stats, retrospective=True, independent_validation=False,
                    online_enabled=False, performance_claim=False)

    def validate_window(self, items,batches,proof):
        """Check fixed chronological predictions, without hypothetical dispatch."""
        if "replication" in proof:
            return self.score_window(items,batches,self.verify_registration(proof["replication"]))
        registration=REPORT/"holdout.json"
        require(sha(registration)=="2e0c55c6e613a006af482066a575bc34c35a7e7f4250b94b9325602eaed8531f",
                "missing holdout registration")
        reg=rd(registration)
        require(reg["protocol"]==sha(REPORT/"holdout.md") and reg["code_at_start"]==proof["source_sha"]
                and reg["source_plan"]==workload(True)[0] and reg["phase"]=="running"
                and not reg["batch_file_available"] and proof["start_ns"]<reg["scheduled_at_ns"]<proof["end_ns"],
                "holdout must be registered before the snapshot")
        return self.score_window(items,batches,registration)

    def score_window(self, items,batches,registration):
        horizon=batches[0][0]+864*1_000_000_000
        population=[x for x in items if x["kind"]=="packed" and x["order"]=="extend_first"]
        past=defaultdict(list); evalset=[]; progress=Counter()
        for x in population:
            if not x["matched"]:
                progress["not_matched"]+=1;continue
            shape=x["shape"]
            if x["end_ns"]<horizon:
                past[shape].append(x["real"]);progress["training"]+=1
            elif x["start_ns"]>=horizon:
                evalset.append(x);progress["held_out"]+=1
            else:progress["crossing"]+=1
        require(len(population)==sum(progress.values()),"split count")
        bytype=defaultdict(list)
        for x in evalset:
            hist=past.get(x["shape"],[])
            measured=x["real"]
            last=measured-x["packed_error"]
            observed=len(hist)>=3
            cal=median(hist) if observed else last
            vals=dict(initial=measured-x["predicted"],packed=measured-last,calibrated=measured-cal,observed=observed)
            for g in (x["path"],"all"):bytype[g].append(vals)
        stats=[];doors={}
        for typ,sel in sorted(bytype.items()):
            scores={}
            for model in ("initial","packed","calibrated"):
                errors=[r[model] for r in sel]
                cost=mean(map(abs,errors))
                under=[max(0.,v) for v in errors]
                p95=sorted(under)[ceil(len(under)*.95)-1]
                scores[model]=(cost,p95)
                stats.append(dict(roles=typ,model=model,n=len(sel),
                     measured_shape_support=sum(r["observed"] for r in sel),
                     fallback=sum(not r["observed"] for r in sel),
                     mae_ms=round(cost,4),under_p95_ms=round(p95,4),mean_error_ms=round(mean(errors),4),
                     largest_under_ms=round(max(under),4),under_n=sum(v>0 for v in under)))
            doors[typ]=any(r["observed"] for r in sel) and all(
                scores["calibrated"][0]<scores[k][0] and scores["calibrated"][1]<=scores[k][1]
                for k in ("initial","packed"))
        return dict(schema="tail-window.v1",source_proof=sha(registration),census=len(population),
            split=progress,role_passed=doors,observed_groups_passed=bool(doors) and all(doors.values()),
            unseen_roles=sorted({"Q","C","CQ"}-doors.keys()),performance_claim=False,
            online_enabled=False,groups=stats)

    def resources(self, t,label,rows):
        """Match client actions to per-session retirement, separate segments from transactions."""
        a,b=[rd(t/label/(s+".json"))["/memt/stats"] for s in ("before","after")]
        groups=self.group(rows,"session")
        require(b["retired"].keys()-a["retired"].keys()==groups.keys()
                and not a["sessions"] and not b["sessions"] and
                all(k in b["retired"] for k in a["retired"]),"retirement delta incomplete")
        total=Counter()
        instances=set()
        for lane,events in groups.items():
            v=b["retired"][lane]
            tx=[x for x in events if x["op"]=="commit"]
            qs=[x for x in events if x["op"]=="query"]
            require(len({x["session_key"] for x in events})==1 and
                    all(v["tenant_id"]==x["tenant"] for x in events),"wrong retired session owner")
            require(v["queries"]==len(qs) and v["commits"]==sum(x["prefills"] for x in tx)
                    and v["transactions_begun"]==v["transactions_published"]==len(tx)
                    and sum(x["input_tokens"] for x in tx)==v["tokens_written"]
                    and sum(x["input_tokens"] for x in qs)==v["tokens_read"],"segment, transfer or transaction accounting")
            require(v["instance"] is not None,"unbound session")
            instances.add((lane,v["instance"]))
            for k in ("queries","queries_aborted","commits","commits_aborted","transactions_begun",
                      "transactions_aborted","transactions_published","tokens_read","tokens_written","migration_bytes",
                      "migrations","migration_failures","kv_hits","kv_misses","kv_resets","ledger_failures"):
                total[k]+=v[k]
        require(len(instances)==len(groups),"duplicate session binding")
        total["commit_segments"]=total.pop("commits")
        total["sessions_retired"]=len(groups)
        q=b["slot_observation"]
        for snapshot in (a,b):
            slots=snapshot["slot_observation"]
            require((slots["published_capacity_slots"],slots["candidate_capacity_slots"])==(21,2)
                    and all(not slots[k] for k in ("active_sessions","allocated_slots","published_slots",
                        "candidate_slots","active_lease_refs")) and slots["free_slots"]==23,
                    "incomplete MEM pool release")
        require(q["peak_published_slots"]<=21 and q["peak_candidate_slots"]<=2 and q["peak_allocated_slots"]<=23,
                "MEM pool limits")
        for k in ("peak_published_slots","peak_candidate_slots","peak_allocated_slots","free_slots"):
            total["service_"+k]=q[k]
        for k in ("capacity_retries","capacity_retry_successes","capacity_timeouts"):
            total[k]=b["capacity_observation"][k]-a["capacity_observation"][k]
        for k in ("query","commit","begin"):
            def samples(s):return s["capacity_observation"]["admission_wait"].get(k,{})
            total[k+"_admission_samples"]=samples(b).get("count",0)-samples(a).get("count",0)
            total[k+"_admission_total_ms"]=round(samples(b).get("total_ms",0.)-samples(a).get("total_ms",0.),4)
        return dict(total)

    def gap_audit(self, t,label):
        lag={r["key"]:r for r in self.evidence.pressure(self.tail.arm(t,label,LABELS.index(label)))}
        rows,_,bs,_,heads,_,outputs,cmap,chosen,c,fs,z=receipts(t,label)
        join=link(rows,c,fs,expected=workload(False,t)[1])
        search={s[0]:s for s in z["window274"]["search"]}
        attempts={x[0]:x for x in z["adder278"]}
        conflicts={s for s,uid,width in z["retry_slot"]["conflicts"]}
        decisions={d[0]:d[1] for d in z["decisions278"]}
        confirmed={v["uid"]:v for v in z["handoff280"]["terminal"]}
        dispatch={}
        last=min(search)-1
        for i,entry,stop,seq,existing,members in z["window274"]["batch"]:
            batch_conflicts=[]
            for n in range(last+1,seq+1):
                if n in conflicts:
                    batch_conflicts.append(n)
                    continue
                if not batch_conflicts or n not in attempts or not attempts[n][9]:
                    continue
                uid=attempts[n][1]
                require(uid in {v[0] for v in members} and uid==search[n][-1],"unexecuted alternative")
                if uid not in join:continue
                require(chosen[uid]==n and outputs[uid][0]==i and z["retry_slot"]["enabled"],
                        "retry dispatch identity")
                dispatch.setdefault(i,[]).append((uid,n))
            last=seq
        retry_times=[(bs[i][0],bs[i][5]) for i in dispatch]
        first_retry=min((a for a,b in retry_times),default=None)
        first_conflict=min((search[n][1] for n in conflicts),default=None)
        alternatives={uid for items in dispatch.values() for uid,n in items}
        ends=[b[5] for b in bs]
        per=[]; overlap=Counter(); calls={}
        for uid,(r,ts,fin) in join.items():
            gaps=r["gaps_ms"]
            require(len(gaps)==len(ts)-1 and len(gaps)>0,"missing stream")
            j=max(range(1,len(ts)),key=lambda k:gaps[k-1])
            for k,(x,y) in enumerate(zip(ts,ts[1:]),1):
                if any(self.evidence.clipped(x,y,begin,end)>0 for begin,end in retry_times):
                    overlap["all_intervals"]+=1
                    if k==j:overlap["worst_in_stream"]+=1
                    if k==len(ts)-1:overlap["terminal_intervals"]+=1
            a,b=ts[j-1],ts[j]
            p=outputs[uid][j]
            emit=max(a,bs[p][4])
            parts=Counter(); batch_roles=[]; retry_ns=0
            for i in range(bisect_right(ends,a),p+1):
                dt=self.evidence.clipped(a,emit,bs[i][0],bs[i][5])
                if dt<=0:continue
                role=bs[i][8] or "decode"
                if role!="decode":batch_roles.append(role)
                parts["own_decode" if i==p else role]+=dt
                if i in dispatch:retry_ns+=dt
            parts["between_batches"]=emit-a-sum(parts.values())
            terminal=j==len(ts)-1
            if terminal:
                v=confirmed[uid]
                e=max(emit,v["terminal"]);f=max(emit,v["fence"]);u=max(emit,v["status"])
                require(emit<=e<=f<=u<=b,"terminal clocks")
                parts.update(finalize=e-emit, fence=f-e, status=u-f, deliver=b-u)
            else:parts["deliver"]=b-emit
            require(sum(parts.values())==b-a and min(parts.values())>=0,"interval conservation")
            direct=sum(self.evidence.clipped(a,b,x,y) for x,y in retry_times)
            require(0<=retry_ns<=direct<=b-a,"retry interval invalid")
            case=dict(gap_ms=round(gaps[j-1],4),terminal=terminal,parts_ms={k:round(v/M,4) for k,v in parts.items()},
                      visible_retry_overlap_ms=round(direct/M,4),before_emit_retry_ms=round(retry_ns/M,4),
                      before_first_conflict=b<=first_conflict if first_conflict is not None else None,
                      before_first_alternative=b<=first_retry if first_retry is not None else None,
                      extend_batches=batch_roles,output_length=len(ts),token_index=j+1)
            per.append(case)
            i=outputs[uid][0]
            ready=heads[uid][0][1]
            pick=search[chosen[uid]][1]
            dual=self.evidence.clipped(bs[i][4],ts[0],bs[i][4],bs[i][5])
            require(ready<=pick<=bs[i][4]<=ts[0] and 0<=dual<=ts[0]-bs[i][4],"first token clocks")
            ledger=lag[ident(r)]
            service=dict(prior_commit_ms=round(ledger["prior_commit"],4),
                         prior_stream_ms=round(ledger["prior_stream"],4),
                         service_ms=round(ttft(r),4),arrival_ms=round(r["planned_ttft_ms"],4),
                         lag_ms=round(r["lag_ms"],4),queue_ms=round((pick-ready)/M,4),
                         pick_result_ms=round((bs[i][4]-pick)/M,4),delivery_ms=round((ts[0]-bs[i][4])/M,4),
                         while_result_processing_ms=round(dual/M,4),output_tokens=len(ts),first_roles=bs[i][8],
                         alternate=uid in alternatives,prior_to_first_alternative=ts[0]<=first_retry if first_retry else None)
            calls[ident(r)]=dict(first=service,gap=gaps[j-1],prompt=r["prompt_sha256"],output=r["output_sha256"],
                before_first_alternative=first_retry is None or ts[-1]<first_retry,
                overlaps_alternative=bool(direct),case=case)
        worst=sorted(per,key=lambda u:-u["gap_ms"])[:ceil(.01*len(per))]
        changes=[]
        for i,items in dispatch.items():
            for h,n in items:
                scan=search[n]
                live=scan[3]
                changes.append(dict(roles=bs[i][8],active=len(live),order=decisions[n].get("order"),
                                   elapsed_ms=round((bs[i][5]-bs[i][0])/M,4),
                                   add_to_result_ms=round((bs[i][4]-scan[1])/M,4)))
        n=ceil(len(per)/100)
        firsts=[r["first"] for r in calls.values()]
        return dict(queries=len(per), dispatches=changes, retry_overlap=dict(overlap),
                    slow_service=sorted(firsts,key=lambda u:-u["service_ms"])[:n],
                    slow_arrival=sorted(firsts,key=lambda u:-u["arrival_ms"])[:n],
                    top_gap_overlap=sum(v["visible_retry_overlap_ms"]>0 for v in worst),worst=worst),calls

    def gap_run(self, name):
        d,meta,_=self.queue.sealed(name)
        reg=self.outcome.preflight_ab(name)
        check=self.outcome.verify_evidence(name,meta)
        require(meta["plan"]==reg["input"]["plan"],"plan mismatch")
        base=REPORT/name
        queue=rd(base/"queue_attribution.json")
        obs=rd(base/"outcome.json")
        require(sha(base/"queue_attribution.json")==obs["queue"] and obs["receipts"]==meta["receipts"],
                "unsealed analysis")
        truth={};by={}
        for n,l,m in zip(NAMES,LABELS,meta["arms"],strict=True):
            truth[n],by[n]=self.gap_audit(d/"trial",l)
            count=len(truth[n]["dispatches"])
            require(count==queue["arms"][n]["alternate_query_dispatched"]
                    and abs(m["maxgap_p99_ms"]-truth[n]["worst"][-1]["gap_ms"])<.001,
                    "gap identity or dispatch coverage")
        for a,b in (("A1","B1"),("A2","B2")):
            require(by[a].keys()==by[b].keys(),"unmatched stream")
            for k,p in by[b].items():
                f=p["first"]
                f["same_io_as_A"]=all(p[axis]==by[a][k][axis] for axis in ("prompt","output"))
                f["paired_A_service_ms"]=by[a][k]["first"]["service_ms"]
                f["paired_A_arrival_ms"]=by[a][k]["first"]["arrival_ms"]
                f["paired_A_queue_ms"]=by[a][k]["first"]["queue_ms"]
            truth[b]["actual_alternatives"]=[p["first"] for p in by[b].values() if p["first"]["alternate"]]
            cases=sorted(by[b].items(),key=lambda item:-item[1]["gap"])[:len(truth[b]["worst"])]
            for k,v in cases:
                v["case"].update(paired_A_gap_ms=round(by[a][k]["gap"],4),
                   equal_io=all(v[axis]==by[a][k][axis] for axis in ("prompt","output")))
        targets=[{k for k,v in by[n].items() if v["first"]["alternate"]} for n in ("B1","B2")]
        all_keys=set.union(*targets)
        identical=sum(len({(by[n][k]["prompt"],by[n][k]["output"]) for n in NAMES})==1 for k in all_keys)
        out=dict(schema="retry-gap-overlap.v1",recording=name,receipts=meta["receipts"],evidence=check,
                 distinct_alternatives=len(all_keys),repeated_alternatives=len(set.intersection(*targets)),
                 alternatives_equal_all_four=identical,
                 code=sha(Path(__file__)),arms=truth,causal_claim=False)
        save(base/"gap_overlap.json",out)
        print("distinct, repeated, same across all four",len(all_keys),len(set.intersection(*targets)),identical)
        for n in ("B1","B2"):print(n, "prior_commit_ms", [v["prior_commit_ms"] for v in truth[n]["slow_arrival"]])
        return out

    def verify_registration(self, name):
        reg_path = REPORT / (name + ".preregister.json")
        scoring_path = REPORT / (name + ".scoring.json")
        require(sha(reg_path) == DAY_REG and sha(scoring_path) == CODE_REG, "unregistered scoring")
        reg, proof = rd(reg_path), rd(scoring_path)
        d = self.tail.directory(name)
        source = rd(d / "source293.json")
        meta = rd(REPORT / name / "summary.json")
        timeline = records(d / "progress.jsonl")
        ended = next(i["at"] for i in timeline if i["phase"] == "recorded")
        require(reg["registered_ns"] < source["frozen_ns"] <= round(timeline[0]["at"]*1e9)
                and reg["registered_ns"] < proof["before_snapshot_ns"] < round(ended*1e9)
                and reg["run"] == name and meta["run"] == name and meta["full_day"]
                and reg["runtime_modules"] == source["modules"] == meta["modules"]
                and reg["plan"] == meta["plan"] and reg["corpus"] == meta["corpus"] == CORPUS
                and reg["contracts_sha"] == sha(REPORT / (name+".contracts.json"))
                and reg["reference_summary"] == sha(REPORT / reg["reference"] / "summary.json"),
                "registration or workload drift")
        for path, digest in reg["files"].items():
            if path in ("memledger_lab/tail_evidence.py", "memledger_lab/tail.py"):
                require(digest == proof["module"], "wrong scoring module at registration")
            elif path == "manifest.json":
                require(digest == rd(d / "manifest.json")["overlay_manifest"], "overlay changed")
            else:
                require(source["sources"][path] == digest, "source at activation differs from registration")
        src = Path(__file__).read_text()
        actual = {}
        tree = ast.parse(src)
        nodes = list(tree.body)
        for klass in [n for n in tree.body if isinstance(n, ast.ClassDef)]:
            nodes.extend(klass.body)
        for node in nodes:
            if getattr(node, "name", None) in proof["scoring"]:
                code = ast.get_source_segment(src, node)
                if node.name == "score_window":
                    code = code[code.index("horizon="):]
                actual[node.name] = hashlib.sha256(code.encode()).hexdigest()
        require(actual == proof["scoring"], "changed joins, estimates, cohort or scoring")
        return reg_path

    def replication_run(self, name):
        d, meta, _ = self.queue.sealed(name)
        proof = dict(replication=name)
        _, scans = self.evidence.prediction(d / "trial", LABELS[0], holdout=proof)
        baseline, candidate = proof["report"], proof["diagnostic"]
        results = {}
        for role in ("Q", "CQ", "C", "all"):
            r = candidate["groups"].get(role)
            if r is None:
                results[role] = dict(n=0, decision="unobserved")
                continue
            raw = {s["model"]:s for s in baseline["groups"] if s["roles"] == role}
            cmp = {m:dict(mae_ms=raw[m]["mae_ms"], under_p95_ms=raw[m]["under_p95_ms"])
                   for m in ("initial", "packed", "calibrated")}
            cmp["guarded"] = dict(mae_ms=r["guarded_mae_ms"], under_p95_ms=r["guarded_under_p95_ms"])
            ok = all(r["guarded_mae_ms"] < cmp[k]["mae_ms"] and
                     r["guarded_under_p95_ms"] <= cmp[k]["under_p95_ms"] for k in ("initial","packed"))
            results[role] = dict(n=r["n"], decision="pass" if ok else "fail", errors=cmp,
                                 reserve_coverage=r["reserve_coverage"], support=r["support"])
        report = dict(schema="registered-repeat-cost.v1", run=name, receipts=meta["receipts"],
            registration=DAY_REG, scoring=CODE_REG, code=sha(Path(__file__)), split=baseline["split"],
            scans=scans, results=results, precision_ms=.0001,
            pass_all=all(x["decision"]=="pass" for x in results.values()),
            online_enabled=False, performance_claim=False, independent_trace=False,
            original_score=baseline, guarded_score=candidate)
        save(REPORT / name / "replication.json", report)
        print(json.dumps(dict(split=report["split"], results=results, pass_all=report["pass_all"])))
        return report

    def fit(self, x, y, depth=0):
        """Small CART fit. Use only training rows. Fixed depth, terminal median."""
        size = len(y)
        if size < 10 or depth >= 5 or np.all(y == y[0]):
            return float(np.median(y))
        z = np.log1p(y)
        z -= z.mean()
        best = (0., None, None)
        for j in range(x.shape[1]):
            ids = np.argsort(x[:, j], kind="stable")
            col = x[ids, j]
            idx = np.flatnonzero(col[:-1] < col[1:]) + 1
            idx = idx[(idx >= 5) & (idx <= size-5)]
            if not len(idx):
                continue
            left = np.cumsum(z[ids])[idx-1]
            gain = left*left*size/(idx*(size-idx))
            k = int(np.argmax(gain))
            if gain[k] > best[0]:
                best = (float(gain[k]), j, float(col[idx[k]-1]))
        _, j, limit = best
        if j is None:
            return float(np.median(y))
        mask = x[:, j] <= limit
        return (j, limit, self.fit(x[mask], y[mask], depth+1),
                self.fit(x[~mask], y[~mask], depth+1))

    def predict(self, tree, x):
        while isinstance(tree,tuple):
            j, threshold, left, right = tree
            tree = left if x[j] <= threshold else right
        return tree

    def stats(self, errors):
        return {"mae":round(mean(abs(x) for x in errors),4),
                "under95":self.queue.percentile([max(0.,x) for x in errors],.95),
                "bias":round(mean(errors),4)}

    def frame(self, t, label, day):
        rows,_,bs,profiles,heads,pieces,out,cmap,picked,client,finish,z=receipts(t,label,day=day)
        joined=link(rows,client,finish,expected=workload(day,t)[1])
        require(set(picked)==set(cmap)|set(joined),"missing chosen action")
        config=rd(t/"config.json")
        page=rd(t/"loaded.json")["page"]
        cap=int(config["PREFILL_TOKENS"])
        tile=int(config["MEMT_PREFILL_TILE"])
        require(not config.get("MEMT_DEBUG_PREFILL_TILE_ZERO_PREFIX") and cap>0 and page>0,"unpriced tile")
        window=None if day else ExecutionWindow(**rd(t.parent/"g2_design.json")["quanta"])
        require(all(len(pieces[h])==1 for h in joined),"unpriced multi-piece query")
        w=z["window274"]
        ss={k[0]:k for k in w["search"]}
        dd={k[0]:k for k in z["decisions278"]}
        require(set(ss)==set(dd) and not z["overflow"] and not w["overflow"],"missing decisions")
        adder={(x[0],x[1]) for x in z["adder278"] if x[9]}
        epoch=[ts[0]-round(r["first_token_ms"]*M) for r,ts,f in joined.values()]
        jitter=(max(epoch)-min(epoch))/M
        require(jitter<10,"driver and worker clock drift")
        # Exclude any label or decision within the alignment uncertainty.
        half_ms=864000 if day else 36000
        cut_lo=min(epoch)+half_ms*M
        cut_hi=max(epoch)+half_ms*M
        # Only the announced turn time, never a session's first arrival.
        scheduled={h:r["at_ms"] for h,(r,ts,f) in joined.items()}
        by_lane=defaultdict(list)
        for r in rows:
            if r["op"]=="commit":
                by_lane[lane_key(r["session"])].append(r)
        txno=Counter()
        for h,tid in sorted(cmap.items(),key=lambda p:z["tx"][p[1]]["begin"][0]):
            tx=z["tx"][tid]; lane=tx["lane"]
            txno[lane]+=1
            r=sorted(by_lane[lane],key=lambda q:q["published_version"])[txno[lane]-1]
            require(r["published_version"]==txno[lane] and r["input_tokens"]==tx["tokens"],"invalid publish")
            scheduled[h]=r["at_ms"]
        def advance_of(h, i):
            return sum(n for k,n,_ in pieces[h] if k<i)
        def write_work(h,i,now):
            # Payload length was recorded immediately after native enqueue.
            tx=z["tx"][cmap[h]]
            require(tx["enqueue"][1]<=now,"write size not yet observable")
            return tx["tokens"]-advance_of(h,i)
        def one(seq,i,h,decode=False):
            _,now,allow,live,prior,heads_now,winner=ss[seq]
            _,score,active,_,_=dd[seq]
            require(bs[i][0]<=now<=bs[i][1],"stale choice clock")
            require(set(live)=={r[0] for r in active} and set(live)<=set(joined),"nonquery live row")
            require(winner==h and (not decode or (not prior and h is None)),"wrong proposed row")
            working=[] if decode else [*prior,h]
            roles="".join("C" if uid in cmap else "Q" for uid in working)
            kind="".join(sorted(set(roles))) or "D"
            quote={} if day or decode else score["window"]
            if not decode and not day:
                require(quote["roles"]==roles,"role at commit mismatch")
            # No post-match cached_tokens or future members are used as features.
            prompts=sum(joined[u][0]["input_tokens"] for u in working if u in joined)
            writes=sum(write_work(u,i,now) for u in working if u in cmap)
            continuation=sum(int(u in cmap and advance_of(u,i)>0) for u in prior)
            new=old_new=0
            if h in cmap:
                full=write_work(h,i,now)
                old_new=min(tile,full)
                limit=(window.bound(write=True,merged=True,existing=tile,remaining=full,
                        page=page,step_capacity=cap) if window else tile)
                new=min(limit,full)
            old_span=quote.get("proposed_tokens",-1)
            corrected=old_span+new-old_new if old_span>=0 else -1
            reads=quote.get("prefix_preview")
            # Active length and generated counts come strictly from prior producers.
            produced=[bisect_left(out[u],i) for u in live]
            ctx=[joined[u][0]["input_tokens"]+n for u,n in zip(live,produced)]
            age=[(now-(last if last is not None else arrival))/M for _,last,arrival,_ in active
                 if last is not None or arrival is not None]
            extend=float(score["extend_ms"]) if not decode else 0.
            cost=float(score["decode_ms"])
            vals=(roles.count("Q"),roles.count("C"),int(bool(prior)),corrected,
                -1 if reads is None else reads,prompts,writes,new,continuation,
                len(live),sum(ctx),max(ctx,default=0),max(produced,default=0),
                max(age,default=0),len(heads_now),score.get("head_wait_ms",0.),extend,cost,
                quote.get("rpc_to_prepare_s",-.001)*1000,quote.get("prepare_to_native_s",-.001)*1000,
                quote.get("native_to_choice_s",-.001)*1000,int(allow))
            require(len(vals)==len(FEATURES) and all(math.isfinite(x) for x in vals),"invalid feature")
            old=list(vals);old[3]=old_span;old[7]=old_new
            return dict(i=i,seq=seq,kind=kind,now=now,features=vals,old=old,live=live,prior=prior,
                        proposed=corrected,old_proposed=old_span,new=new,old_new=old_new,roles=roles,
                        current=h,extend=extend,decode=cost)
        bins=defaultdict(list);obs=Counter();span_rows=[];selected=defaultdict(list)
        def tag(row,target,end,raw=None):
            now=row["now"];h=row["current"];i=row["i"]
            require(end>=now and (raw is None or (math.isfinite(raw) and raw>=0)),"negative target")
            # Never train on the delayed outcome of work that crosses the split.
            period=("train" if end<cut_lo and (h is None or scheduled[h]<half_ms)
                else "test" if now>=cut_hi and (h is None or scheduled[h]>=half_ms)
                else "cross")
            bins[target].append(dict(x=row["features"],old=row["old"],i=i,seq=row["seq"],
                kind=row["kind"],raw=raw,y=(end-now)/M,period=period,
                logical=ident(joined[h][0]) if h in joined else "",now=now,end=end))
        for h,seq in picked.items():
            j=pieces[h][0][0]
            require((seq,h) in adder,"unverified selected row")
            row=one(seq,j,h)
            now=row["now"]
            members=w["batch"][j][-1]
            order=[*row["prior"],h]
            exact=[x[0] for x in members[:len(order)]]==order
            require(exact,"ordered prefix changed")
            expected=sum(v[4]-v[3] for v in members[:len(order)])
            if not day:
                group="commit" if h in cmap else "query"
                obs[group]+=1;obs[group+"_old_match"]+=int(row["old_proposed"]==expected)
                obs[group+"_new_match"]+=int(row["proposed"]==expected)
                obs["later_members"]+=int(len(members)>len(order))
                span_rows.append(dict(batch=j,seq=seq,action=group,before=row["old_proposed"],
                    preview=row["proposed"],actual_known_members=expected,final=bs[j][9],
                    later_members=len(members)-len(order)))
            selected[j].append(row)
            if h in joined:
                r,ts,f=joined[h]
                tag(row,"first",ts[0],row["extend"])
                tag(row,"complete",ts[0]+round((r["end_ms"]-r["first_token_ms"])*M))
            else:
                tag(row,"publish",z["tx"][cmap[h]]["publish"][1])
        physical=[];prev=min(ss)-1
        for i,entry,stop,upto,slot,members in w["batch"]:
            options=range(prev+1,upto+1);prev=upto
            if bs[i][8]:
                if i not in selected:
                    obs["unquoted_continuation"]+=1;continue
                first=min(selected[i],key=lambda row:row["seq"])
                require(first["seq"] in options,"mislinked forward")
                obs["quoted_extend"]+=1
            else:
                ok=[n for n in options if ss[n][6] is None and dd[n][1].get("order") in
                    ("decode_first","advance_stream") and bs[i][0]<=ss[n][1]<=bs[i][1]
                    and set(ss[n][3])=={m[0] for m in members}]
                if not ok:
                    obs["unquoted_decode"]+=1;continue
                first=one(ok[-1],i,None,True)
                obs["quoted_decode"]+=1
            physical.append(first)
            tag(first,"occupation",bs[i][5],first["extend"] if bs[i][8] else first["decode"])
            if not first["live"]:continue
            future=[]
            for u in first["live"]:
                k=bisect_left(out[u],i)
                if k>=len(out[u]):break
                future.append((bs[out[u][k]][4],joined[u][1][k]))
            if len(future)!=len(first["live"]):
                obs["no_live_result"]+=1;continue
            quote=first["extend"]+first["decode"]
            tag(first,"next_result",max(a for a,b in future),quote)
            tag(first,"next_visible",max(b for a,b in future),quote)
        require(len(physical)+obs["unquoted_decode"]+obs["unquoted_continuation"]==len(bs),
                "batch accounting failed")
        require(len(bins["first"])==len(bins["complete"])==len(joined) and
                len(bins["publish"])==len(cmap),"missing admission")
        obs["epoch_spread_us"]=round(jitter*1000,2)
        obs["all_batches"]=len(bs)
        return bins,dict(obs),span_rows

    def evaluate(self, bins, name, arm):
        detail=[];scores=[]
        for target in TARGETS:
            entries=bins[target]
            train=[r for r in entries if r["period"]=="train"]
            later=[r for r in entries if r["period"]=="test"]
            require(train and later and max(x["end"] for x in train)<min(x["now"] for x in later),
                    "chronological leakage or missing samples")
            require(not ({x["logical"] for x in train if x["logical"]} &
                         {x["logical"] for x in later if x["logical"]}),"training query in holdout")
            by=defaultdict(list)
            for r in train:by[r["kind"]].append(r["y"])
            y=np.array([r["y"] for r in train],dtype=float)
            model=self.fit(np.array([r["x"] for r in train]),y)
            legacy=self.fit(np.array([r["old"] for r in train]),y)
            for r in later:
                r["candidate"]=self.predict(model,r["x"])
                r["same_model_old_span"]=self.predict(legacy,r["old"])
                r["category"]=median(by[r["kind"]]) if by[r["kind"]] else median(y)
                detail.append(dict(run=name,arm=arm,target=target,batch=r["i"],seq=r["seq"],
                    role=r["kind"],query=r["logical"],measured=round(r["y"],5),
                    reference=round(r["raw"],5) if r["raw"] is not None else None,
                    median_by_role=round(r["category"],5),legacy=round(r["same_model_old_span"],5),
                    candidate=round(r["candidate"],5)))
            require(set(r["kind"] for r in entries)<=set(STRATA[target]),"unmapped cohort")
            for group in ("all",*STRATA[target]):
                g=[r for r in later if group=="all" or r["kind"]==group]
                tr=len(train) if group=="all" else len(by[group])
                crossed=sum(x["period"]=="cross" and (group=="all" or x["kind"]==group) for x in entries)
                row=dict(run=name,arm=arm,target=target,role=group,train=tr,test=len(g),
                    cross=crossed,status="insufficient")
                for k in ("raw","category","same_model_old_span","candidate"):
                    ok=g and all(r[k] is not None for r in g)
                    s=self.stats([r["y"]-r[k] for r in g]) if ok else {}
                    for field in ("mae","under95","bias"):
                        row[k+"_"+field]=s.get(field)
                if min(tr,len(g))>=20:
                    refs=["category"]+(["raw"] if row["raw_mae"] is not None else [])
                    row["status"]="pass" if all(
                        row["candidate_mae"]<row[k+"_mae"] and
                        row["candidate_under95"]<=row[k+"_under95"] for k in refs) else "fail"
                scores.append(row)
        return scores,detail

    def time_main(self):
        require(sha(REPORT/"window-time-protocol.md")==PROTOCOL,"changed protocol")
        runs={};table=[];corrections=[];example=[]
        for name in ("handoff1","dayrepair1"):
            d,meta,_=self.queue.sealed(name)
            day=bool(meta["full_day"])
            proof=self.outcome.verify_evidence(name,meta)
            require(day==(name=="dayrepair1") and meta["weights"] is False and meta["thresholds"] is None,
                    "wrong mode")
            if not day:
                reg=self.outcome.preflight_ab(name)
                require(reg["runtime_modules"]==meta["modules"] and reg["receive_retry"]==[False,True,True,False]
                        and rd(REPORT/name/"output_consistency.json")["all_equal"],"execution mismatch")
            entry=dict(seal=meta["receipts"],proof=proof,plan=meta["plan"],arms={},
                       features="no native preview or RPC clocks" if day else "native preview and RPC")
            runs[name]=entry
            for arm,label in zip(("day",) if day else NAMES,LABELS):
                bins,obs,span=self.frame(d/"trial",label,day)
                sc,detail=self.evaluate(bins,name,arm)
                entry["arms"][arm]=dict(coverage=obs,verdict=dict(Counter(r["status"] for r in sc)),
                    totals=[r for r in sc if r["role"]=="all"])
                table+=sc
                for row in span:corrections.append(dict(arm=arm,**row))
                if not day:example+=detail
                print(name,arm,obs,flush=True)
                for row in sc:
                    if row["role"]=="all":
                        print(row["target"],row["train"],row["test"],row["status"],
                              row["raw_mae"],row["category_mae"],row["candidate_mae"],
                              row["raw_under95"],row["category_under95"],row["candidate_under95"],flush=True)
        require(len(corrections)==4*227,"incomplete short study")
        p=DEST
        for fn,items in (("scores.csv",table),("work.csv",corrections)):
            save(p/fn,items)
        for arm in NAMES:
            save(p/(arm+".csv"),[x for x in example if x["arm"]==arm])
        digests={f:sha(p/f) for f in ["scores.csv","work.csv",*[n+".csv" for n in NAMES]]}
        save(p/"summary.json",dict(schema=1,runs=runs,protocol=PROTOCOL,program=sha(Path(__file__)),
            decision_coverage=dict(Counter(r["status"] for r in table)),
            price_gate=all(row["status"]=="pass" for row in table),
            features=list(FEATURES),retrospective=True,online_change=False,performance_claim=False,
            numpy=np.__version__,files=digests))

    def ms(self, ns):
        return round(ns/M, 6)

    def profile(self, xs):
        xs = list(xs)
        return dict(self.effects.dist(xs), p95=self.queue.percentile(xs, .95)) if xs else dict(n=0)

    def overlaps(self, bs, ends, start, stop):
        rows=[]
        for i in range(bisect_right(ends,start),len(bs)):
            b=bs[i]
            if b[0]>=stop:break
            a=max(start,b[0]);e=min(stop,b[5])
            if e>a:
                rows.append(dict(batch=i,roles=b[8] or "D",tokens=b[9],
                    overlap=self.ms(e-a),run=self.ms(max(0,min(e,b[3])-max(a,b[2])))))
        require(sum(x["overlap"] for x in rows)<=self.ms(stop-start)+.00001, "overlapping native steps")
        return rows

    def read_arm(self, root,pos,highlight=None):
        label=LABELS[pos]
        rows,met,bs,pr,heads,pieces,out,txmap,picked,c,fs,z=receipts(root,label)
        joined=link(rows,c,fs,expected=workload(False,root)[1])
        term={v["uid"]:v for v in z["handoff280"]["terminal"]}
        prep={h:(a,b) for h,a,b in z["preparations"]}
        native=dict(z["native_entries"])
        rpc=dict(z.get("rpc_sent",[]))
        require(len(prep)==len(z["preparations"]) and len(native)==len(z["native_entries"]),
                "duplicate lifecycle clock")
        require(set(joined)<=prep.keys() & native.keys(),"query missing preparation or entry")
        decisions={x[0]:x[1] for x in z["decisions278"]}
        admitted={(x[0],x[1]):x for x in z["adder278"] if x[9]}
        rx=defaultdict(list)
        for x in z["receives"]:rx[x[0]].append(x)
        ends=[b[5] for b in bs]
        tenant={t:"T%02d"%(j+1) for j,t in enumerate(sorted({r["tenant"] for r in rows}))}
        observations=[];keys={};cases={};serial=Counter();estimates=defaultdict(list)
        for h,(r,ts,f) in joined.items():
            k=ident(r)
            require(k not in keys,"ambiguous logical key")
            keys[k]=(r["prompt_sha256"],r["output_sha256"])
            j=pieces[h][0][0];i=out[h][0]
            require(i==pieces[h][-1][0] and len(ts)==len(out[h]),"unmatched output")
            earliest=heads[h][0][1]
            seq=picked[h]
            accept=next(x for x in heads[h] if x[0]==seq)
            require((seq,h) in admitted and accept[6] and any(u[0]==h for u in
                z["window274"]["batch"][j][-1]),"proposal was not executed")
            chosen=accept[1];a,b=prep[h];n=native[h]
            t0=ts[0]-round(ttft(r)*M)
            # A synchronous batch return may precede completion of its GPU work.
            # Preserve the observed return-to-token interval and never add stream_ms.
            cuts=[t0,a,b,n,earliest,chosen,bs[j][2],bs[i][3],ts[0]]
            require(cuts==sorted(cuts),"unordered query window "+k)
            stages=("before_prepare","prepare","to_native","to_search","wait_selection",
                    "to_launch","first_to_last_run","after_return")
            parts=dict(zip(stages,(self.ms(v-u) for u,v in zip(cuts,cuts[1:]))))
            require(abs(sum(parts.values())-ttft(r))<.000002,"unbalanced service window")
            require(abs(r["planned_ttft_ms"]-ttft(r)-r["lag_ms"])<.01 and
                    abs(r["first_token_ms"]-r["at_ms"]-r["planned_ttft_ms"])<.01,
                    "planned turn differs from scheduled arrival")
            service=f.get("service_window")
            extra=dict(to_service=None,service_to_start=None,start_to_rpc=None,rpc_wait=None,
                       rpc_batch_overlap=None,reply=None,admitted_to_native=None)
            if "rpc_sent" in z:
                require(h in rpc and service and all(type(x) is int and x>0 for x in [*service,rpc[h]]),
                        "missing service receipt")
                arr,start,admitted_at=service
                micro=[t0,arr,start,rpc[h],a,b,admitted_at,n]
                require(micro==sorted(micro),"invalid service clock order "+k)
                extra.update(to_service=self.ms(arr-t0),service_to_start=self.ms(start-arr),
                    start_to_rpc=self.ms(rpc[h]-start),rpc_wait=self.ms(a-rpc[h]),
                    rpc_batch_overlap=round(sum(x["overlap"] for x in self.overlaps(bs,ends,rpc[h],a)),6),
                    reply=self.ms(admitted_at-b),admitted_to_native=self.ms(n-admitted_at))
                require(abs(sum(extra[x] for x in ("to_service","service_to_start","start_to_rpc","rpc_wait"))
                            -parts["before_prepare"])<.000002,"ingress clock reconciliation")
            dec=decisions[seq];proposal=dec.get("window",{})
            actual=bs[j]
            same_order=proposal.get("roles")==actual[8]
            same_size=proposal.get("proposed_tokens")==actual[9]
            if proposal:
                serial["quotes"]+=1
                serial["joined_clock"]+=int("rpc_to_action_s" in proposal)
                serial["same_roles"]+=int(same_order)
                serial["same_roles_tokens"]+=int(same_order and same_size)
                if same_order and len(pieces[h])==1:
                    estimates[actual[8]].append(self.ms(actual[3]-actual[2])-dec["extend_ms"])
            item=dict(arm=NAMES[pos],key=k,tenant=tenant[r["tenant"]],turn=r["turn"],
                input=r["input_tokens"],cached=r["cached_tokens"],output=len(ts),
                ttft=self.ms(ts[0]-t0),arrival_ttft=round(r["planned_ttft_ms"],6),
                maxgap=round(max(r["gaps_ms"]),6),**parts,**extra,prep_native=self.ms(n-a),
                prep_search=self.ms(earliest-a),native_choice=self.ms(chosen-n),
                first_batch=j,roles=actual[8],tokens=actual[9],steps=len(pieces[h]),
                order=dec["order"],proposed=proposal.get("proposed_tokens"),
                proposed_roles=proposal.get("roles"),price_ms=round(dec["extend_ms"],5),
                poll=len(rx[h]),hit=sum(int(x[6]) for x in rx[h]))
            observations.append(item)
            cases[k]=(h,r,ts,f,t0,chosen,seq,item)
        def session(k):
            h,r,ts,f,t0,chosen,seq,item=cases[k]
            fi=out[h][0];last=out[h][-1];p=term[h]
            rel=c["release"][f["public"]]
            profile_row=pr[fi]
            peak,final=self.effects.gap_segments(ts,out[h],bs,ends,p,r["gaps_ms"])
            run=[]
            for i in sorted(set([fi,last]+[u for u in range(fi+1,min(fi+4,last))])):
                b=bs[i]
                run.append(dict(batch=i,role=b[8] or "D",members=b[7],tokens=b[9],
                    run=self.ms(b[3]-b[2]),interval=self.ms(b[5]-b[0]),
                    spans=[dict(role=x[1],start=x[3],end=x[4],full=x[5],cap=x[6],
                        focus=x[0]==h) for x in z["window274"]["batch"][i][-1]] if b[8] else []))
            same=sorted([v for v in cases.values() if v[3]["lane"]==f["lane"]],key=lambda v:v[4])
            tx=[]
            for ch,tid in txmap.items():
                w=z["tx"][tid]
                if w["lane"]!=f["lane"]:continue
                steps=pieces[ch]
                require(w["retired"] and w["tokens"]==sum(x[1] for x in steps)
                    and w["begin"][0]<=w["enqueue"][1]<=bs[steps[0][0]][2]
                    <=bs[steps[-1][0]][3]<=w["publish"][1]<=w["settle"][1],
                    "commit window mismatch")
                tx.append(dict(tokens=w["tokens"],steps=steps,retired=w["retired"],
                    after_focus=self.ms(w["begin"][0]-t0),enqueue_to_run=self.ms(bs[steps[0][0]][2]-w["enqueue"][1]),
                    begin_to_publish=self.ms(w["publish"][1]-w["begin"][0]),
                    publish_to_settle=self.ms(w["settle"][1]-w["publish"][1])))
            require(p["terminal"]<=p["fence"]<=p["status"]<=ts[-1]<=rel[0]<=rel[1]<=rel[2],
                    "completion intervals")
            return dict(query=item,native=h,lane=f["lane"],decision=decisions[seq],
                sequence=seq,adder=admitted[seq,h][8],proposals=len(heads[h]),
                ingress_overlap=self.overlaps(bs,ends,t0,prep[h][0]),
                rpc_overlap=self.overlaps(bs,ends,rpc[h],prep[h][0]) if h in rpc else None,
                receive=[dict(offset=self.ms(x[1]-t0),wall=self.ms(x[4]-x[1]),budget=x[2],count=x[5],hit=x[6])
                         for x in rx[h]],
                before_native=self.overlaps(bs,ends,prep[h][0],native[h]),steps=run,
                gpu_ms=profile_row["stream_ms"],peak=peak,final=final,
                terminal=dict(batch=last,inline=bool(p.get("compound")),
                    inflight=f["controls"][-1][4],to_status=self.ms(p["status"]-p["terminal"]),
                    to_last=self.ms(ts[-1]-p["terminal"]),client_release=self.ms(rel[2]-rel[1])),
                session_queries=[dict(key=v[7]["key"],turn=v[7]["turn"],start=self.ms(v[4]-t0),
                    input=v[7]["input"],cached=v[7]["cached"],output=v[7]["output"],
                    steps=pieces[v[0]],ttft=v[7]["ttft"]) for v in same],commits=tx)
        def count(key):
            def value(when):
                return rd(root/label/(when+".json"))["/memt/vdq"]["service_plan"]["counters"].get(key,0)
            return value("after")-value("before")
        expected={x["key"]:x for x in csv.DictReader(
            (REPORT/root.parent.name/"queries.csv").read_text().splitlines()) if x["arm"]==NAMES[pos]}
        require(len(expected)==len(observations) and all(abs(float(expected[x["key"]][k])-x[k])<.00001
                for x in observations for k in ("arrival_ttft","ttft","maxgap")), "canonical query mismatch")
        stats={k:self.profile(x[k] for x in observations if x[k] is not None) for k in
               (*stages,*extra,"ttft","arrival_ttft","prep_native","prep_search","native_choice","maxgap")}
        tails=sorted(observations,key=lambda x:-x["ttft"])[:2]
        stats.update(polls=len(z["receives"]),hits=sum(x[6] for x in z["receives"]),
            yield_counter=count("prepared_yields"),tail_keys=[x["key"] for x in tails],
            proposal=dict(serial),run_minus_price={k:self.profile(v) for k,v in estimates.items()},
            slowest=[{k:x[k] for k in ("key","ttft","input","cached","roles",*stages)} for x in tails])
        focus=None
        if pos==1:
            cand=[x for x in observations if x["poll"]>x["hit"]]
            chosen=max(cand or observations,key=lambda x:(x["prep_native"] if cand else x["ttft"],x["key"]))
            focus=session(chosen["key"])
            focus["rule"]="largest prepare-to-native among B1 queries with missed receives" if cand else "largest B1 TTFT"
        if rpc:
            peak=max(observations,key=lambda x:x["rpc_wait"])
            stats["peak_rpc"]=session(peak["key"])
            stats["rpc_overlap_ratio"]=sum(x["rpc_batch_overlap"] for x in observations)/sum(x["rpc_wait"] for x in observations)
        if highlight is not None:
            stats["paired_regression"]=session(highlight)
        return observations,keys,stats,focus

    def lifecycle_run(self, name):
        d,meta,_=self.queue.sealed(name)
        proof=self.outcome.verify_evidence(name,meta);reg=self.outcome.preflight_ab(name)
        require("ingress" in reg and reg["runtime_modules"]==meta["modules"],"wrong runtime")
        arms={};rows=[];keys=[];focus=None
        # Pick the largest total service regression across both pairs. This is a
        # descriptive failure drill-down, never an input to the scheduling policy.
        source=REPORT/name/"queries.csv"
        paired=defaultdict(dict)
        for row in csv.DictReader(source.read_text().splitlines()):
            paired[row["key"]][row["arm"]]=float(row["ttft"])
        require(paired and all(set(v)==set(NAMES) for v in paired.values()),"unpaired query summary")
        def delta(k):
            x=paired[k]
            return (x["B1"]-x["A1"]+x["B2"]-x["A2"],k)
        highlight=max(paired,key=delta)
        for i,n in enumerate(NAMES):
            observations,io,arms[n],example=self.read_arm(d/"trial",i,highlight)
            rows.extend(observations);keys.append(io)
            if example:focus=example
        require(all(x.keys()==keys[0].keys() for x in keys),"unequal query sets")
        pairwise={}
        for a,b in (("A1","B1"),("A2","B2")):
            left={x["key"]:x for x in rows if x["arm"]==a}
            right={x["key"]:x for x in rows if x["arm"]==b}
            pairwise[a+b]={}
            for field in ("ttft","maxgap","arrival_ttft"):
                worse=[k for k in left if right[k][field]>left[k][field]]
                pairwise[a+b][field]=len(worse)
        tenants=[]
        for tenant in sorted({x["tenant"] for x in rows}):
            u=[x for x in rows if x["tenant"]==tenant]
            item=dict(tenant=tenant,n=len(u)//4)
            for field in ("ttft","arrival_ttft","maxgap","before_prepare","prep_native",
                    "native_choice","first_to_last_run","after_return"):
                for g in "AB":
                    item[field+"_"+g]=round(median(x[field] for x in u if x["arm"][0]==g),5)
            tenants.append(item)
        dest=REPORT/name
        save(dest/"stages.csv",rows);save(dest/"stages_tenants.csv",tenants)
        result=dict(name=name,evidence_sha256=proof,raw_seal=meta["receipts"],reader=sha(Path(__file__)),
            clocks="ms, local monotonic. Driver start inferred from first hook minus service TTFT. Overlaps are not additive.",
            rows=len(rows),equal_io=sum(len({x[k] for x in keys})==1 for k in keys[0]),
            reconciled=len(rows),arms=arms,example=focus,pairs_worse=pairwise,
            regression_rule="maximum summed B-A service TTFT over both pairs, exploratory",
            regression_key=highlight,regression_sum_ms=round(delta(highlight)[0],6),
            tenant_medians={field:dict(worse=sum(t[field+"_B"]>t[field+"_A"] for t in tenants),
                macro_delta=round(mean(t[field+"_B"]-t[field+"_A"] for t in tenants),5),
                worst_A=max(t[field+"_A"] for t in tenants),worst_B=max(t[field+"_B"] for t in tenants))
                for field in ("ttft","arrival_ttft","maxgap")},
            files={fn:sha(dest/fn) for fn in ("stages.csv","stages_tenants.csv")})
        save(dest/"lifecycle.json",result)
        print(name,result["reconciled"],"queries",result["equal_io"],"same I/O",focus["query"]["key"])

    def dist(self, xs):
        a=list(xs)
        if not a:return dict(n=0)
        return dict(n=len(a),mean=round(mean(a),4),median=round(median(a),4),p99=self.queue.percentile(a),max=round(max(a),4))

    def gap_segments(self, ts, producers, batches, ends, terminal, gaps):
        from bisect import bisect_right
        def dissect(j):
            a,b=ts[j-1],ts[j]; i=producers[j]
            emit=max(a,batches[i][4])
            parts=Counter()
            for p in range(bisect_right(ends,a),i+1):
                lo=max(a,batches[p][0]);hi=min(emit,batches[p][5])
                if hi>lo:
                    kind="own_decode" if p==i else batches[p][8] or "D"
                    parts[kind]+=hi-lo
            parts["outside_batch"]=emit-a-sum(parts.values())
            if j==len(ts)-1:
                e=max(emit,terminal["terminal"])
                f=max(emit,terminal["fence"])
                s=max(emit,terminal["status"])
                parts.update(finalize=e-emit,to_fence=f-e,after_fence=s-f,delivery=b-s)
            else:parts["delivery"]=b-emit
            require(min(parts.values())>=0 and sum(parts.values())==b-a,"token interval conservation")
            # Driver gaps are read after the token hook; never attribute that residual to a batch.
            return dict(gap=round(gaps[j-1],4),hook_interval=round((b-a)/M,4),
                clock_residual=round(gaps[j-1]-(b-a)/M,6),
                last=j==len(ts)-1,compound=bool(terminal.get("compound")),
                token=j+1,outputs=len(ts),parts={k:round(v/M,4) for k,v in parts.items()})
        require(len(gaps)==len(producers)-1==len(ts)-1 and len(gaps)>0,"stream lengths")
        return dissect(max(range(1,len(ts)),key=lambda j:gaps[j-1])),dissect(len(ts)-1)

    def native_ledger(self, z, joined, pieces, heads):
        """Join the native pressure path to the next query on the same private session."""
        from bisect import bisect_right
        from route257 import Route257
        key = Route257.key
        press=z.get("kv_pressure",[])
        releases=z.get("kv_release",[])
        attempts=z["window274"]["attempt"]
        stamps=[e[0] for e in attempts]
        orders={x[0]:x[1].get("order","other") for x in z["decisions278"]}
        def source(event):
            ns,why,allowed,running,free,seq=event
            if why:return why
            i=bisect_right(stamps,ns)-1
            return orders.get(seq,"other") if seq and i>=0 and attempts[i][2]<seq else "no_search"
        released=Counter()
        for ns,lane,n,seq in releases:
            if n>0:
                released[source(press[seq-1])]+=1
        follows=miss=matched=lost=0; carried=0
        prev={};long=[]
        for h,(r,ts,f) in sorted(joined.items(),key=lambda pair:pair[1][1][0]):
            lane=key(r["session"])
            require(f["lane"]==lane,"invalid lane identity")
            prefix=r["prefix_tokens"];cached=r["cached_tokens"]
            span=sum(n for i,n,lim in pieces[h])
            if prefix:
                require(lane in prev and prev[lane]<ts[0],"missing preceding turn")
                follows+=1
                matching=[n for ns,owner,n,w in releases
                          if lane==owner and n>0 and prev[lane]<ns<=heads[h][0][1]]
                if cached==0:
                    miss+=1
                    if matching:matched+=1;lost+=sum(matching)
                elif matching:carried+=1
            else:matching=[]
            if r["input_tokens"]>2048:
                long.append(dict(input=r["input_tokens"],cached=cached,native=span,
                     parts=len(pieces[h]),preceding_release_tokens=sum(matching),
                     active_at_first_search=heads[h][0][4],ttft=round(ttft(r),4)))
            prev[lane]=ts[-1]
        return dict(instrumented="kv_pressure" in z,empty_passes=len(press),
            observed_reasons=dict(Counter(map(source,press))),
            denied=sum(not e[2] for e in press),released_by_reason=dict(released),
            released=sum(released.values()),released_tokens=sum(x[2] for x in releases),
            native_no_token=sum(row[8]=="NO_TOKEN" and not row[9] for row in z["adder278"]),
            followups=follows,zero_reuse=miss,release_before_zero_reuse=matched,
            released_rows_before_zero_reuse=lost,reused_after_release=carried,
            queries_over_2048_full_input=long)

    def effects_analyze(self, t,pos):
        label=LABELS[pos]
        rows,metrics,bs,profiles,heads,pieces,outputs,txmap,chosen,client,finished,z=receipts(t,label)
        joined=link(rows,client,finished,expected=workload(False,t)[1])
        a=self.tail.arm(t,label,pos)
        timed={r["key"]:r for r in self.evidence.pressure(a)}
        term={r["uid"]:r for r in z["handoff280"]["terminal"]}
        cohort={}; max_gaps=[]; final_gaps=[]; residual=[]; ends=[b[5] for b in bs]
        for h,(r,ts,f) in joined.items():
            k=ident(r)
            v=timed[k]
            pieces_q=pieces[h]
            n=sum(span for i,span,lim in pieces_q)
            i0=pieces_q[0][0]; i1=outputs[h][0]
            require(i1==pieces_q[-1][0] and v["key"]==k and
                    all(0 < sz and (lim is None or sz<=lim) for _,sz,lim in pieces_q),
                    "unmatched first token")
            active=next(x for x in heads[h] if x[0]==chosen[h])[4]
            duration=(bs[i1][5]-bs[i0][0])/M
            obs=[profiles[i]["stream_ms"] for i,_,_ in pieces_q]
            cpu=[profiles[i]["fwd_ns"]/M for i,_,_ in pieces_q]
            effect=dict(native_input=n,parts=len(pieces_q),active=active,full_prompt=r["input_tokens"],
                output=r["output_tokens"],cached=r["cached_tokens"],ttft=v["ttft"],arrival=v["arrival_ttft"],
                lag=v["lag"],prior_commit=v["prior_commit"],previous_stream=v["prior_stream"],eligible=v["eligible"],
                pre=v["pre"],queue=v["queue"],first_to_result=v["compute"],result_to_first=v["delivery"],full_prefill=duration,
                batch_roles=bs[i1][8],realized_batch_tokens=bs[i1][9],
                all_batch_entry_to_return=sum((bs[i][5]-bs[i][4])/M for i,_,_ in pieces_q),
                largest_step=max((bs[i][5]-bs[i][0])/M for i,_,_ in pieces_q),
                graph_batches=sum(bool(profiles[i]["gear"]) for i,_,_ in pieces_q),
                gpu_measured=sum(obs) if all(x is not None for x in obs) else None,forward_host=sum(cpu),
                terminal_gap=v["terminal"],gap=v["maxgap"],visible=v["visible_end"],
                fence=(term[h]["fence"]-term[h]["terminal"])/M,status=(term[h]["status"]-term[h]["fence"])/M,
                retire=(term[h]["status"]-term[h]["terminal"])/M,
                final_delivery=(ts[-1]-term[h]["terminal"])/M,inline=bool(term[h].get("compound")),
                output_end=f["end"]-f["start"],yields=term[h]["yields"])
            effect["io"]=(r["prompt_sha256"],r["output_sha256"])
            effect["tenant"]=r["tenant"]
            require(abs(effect["arrival"]-effect["ttft"]-effect["lag"])<.02 and
                    0<=effect["retire"]<=effect["final_delivery"] and
                    (not effect["inline"] or len(f["controls"])==1 and f["controls"][0][4] is False),
                    "clock or completion proof")
            peak,last=self.gap_segments(ts,outputs[h],bs,ends,term[h],r['gaps_ms'])
            max_gaps.append(peak);final_gaps.append(last)
            residual.extend(abs(g-(b-a)/M) for a,b,g in zip(ts,ts[1:],r["gaps_ms"]))
            cohort[k]=effect
        tx=[]
        for h,tid in txmap.items():
            steps=pieces[h]
            i0,i1=steps[0][0],steps[-1][0]
            w=z["tx"][tid]; c=client["tx"][tid]
            require(sum(j for i,j,l in steps)==w["tokens"] and w["retired"],"commit content coverage")
            tx.append(dict(tokens=w["tokens"],pieces=len(steps),
                begin=(c["begin"][1]-c["begin"][0])/M,segments=(c["publish"][0]-c["begin"][1])/M,
                enqueue_wait=(bs[i0][0]-w["enqueue"][1])/M, execution=(bs[i1][5]-bs[i0][0])/M,
                forward_occupancy=sum((bs[i][5]-bs[i][0])/M for i,n,l in steps),
                to_publication=(c["publish"][1]-c["begin"][0])/M,
                largest_step=max((bs[i][5]-bs[i][0])/M for i,n,l in steps)))
        tx.sort(key=lambda r:-r["tokens"])
        def round_row(v):
            return {k:round(x,4) if type(x)==float else x for k,x in v.items() if k not in ("io","tenant")}
        qs=list(cohort.values())
        extended=sorted((v for v in qs if v["native_input"]>2048),key=lambda x:-x["native_input"])
        slow=sorted(qs,key=lambda v:-v["arrival"])[:2]
        result=dict(native_pressure=self.native_ledger(z, joined, pieces, heads),
            queries=len(qs),transaction_count=len(tx),query_splits=sum(q["parts"]>1 for q in qs),
            commit_pieces=sum(r["pieces"] for r in tx),inline=sum(r["inline"] for r in qs),
            separate=sum(not r["inline"] for r in qs),yields=sum(r["yields"]>0 for r in qs),
            long_queries=[round_row(q) for q in extended], largest_commit=round_row(tx[0]),
            gap_clock_error=self.dist(residual),worst_gaps=sorted(max_gaps,key=lambda v:-v['gap'])[:3],
            worst_final=sorted(final_gaps,key=lambda v:-v['gap'])[:3],
            longest_arrivals=[round_row(q) for q in slow],
            longest_service=[round_row(q) for q in sorted(qs,key=lambda v:-v["ttft"])[:3]],
            tx_stats={k:self.dist(r[k] for r in tx) for k in tx[0]},
            stats={k:self.dist(v[k] for v in qs) for k in ("lag","queue","ttft","arrival","prior_commit",
                 "fence","status","retire","final_delivery","terminal_gap","gap","visible","result_to_first")},
            prior_commit_exposed=sum(x["prior_commit"]>0 for x in qs),
            prior_commit_ms=round(sum(x["prior_commit"] for x in qs),4),
            late_streams=sum(x["retire"]>z["handoff280"]["cap_ms"] for x in qs))
        return result,cohort

    def effects_run(self, name):
        d,meta,_=self.queue.sealed(name)
        proof=self.outcome.verify_evidence(name,meta)
        p=self.outcome.preflight_ab(name)
        require(p.get("intervention")=="execution_window" and p["runtime_modules"]==meta["modules"], "wrong intervention")
        results={};logical={}
        for i,n in enumerate(NAMES):
            results[n],logical[n]=self.effects_analyze(d/"trial",i)
            require(results[n]["inline"]+results[n]["separate"]==p["input"]["counts"]["query"],"missing retirements")
        keys=logical["A1"].keys()
        require(all(m.keys()==keys for m in logical.values()),"different keys")
        stable={k for k in keys if len({v[k]["io"] for v in logical.values()})==1}
        pairs={}
        for a,b in (("A1","B1"),("A2","B2"),("A1","A2"),("B1","B2")):
            x,y=logical[a],logical[b]
            same={k for k in keys if x[k]["io"]==y[k]["io"]}
            long={k for k in keys if max(x[k]["native_input"],y[k]["native_input"])>2048}
            base={k for k in keys if x[k]["prior_commit"]>0}
            sub={}
            for group,kk in [("all",keys),("long",long),("same_io_long",same & long),("stable_four",stable),
                             ("prior_commit_in_A",base),("same_io",same)]:
                sub[group]=dict(n=len(kk),io_equal=len(kk & same),
                            mean_change_ms={field:round(mean(y[k][field]-x[k][field] for k in kk),4) for field in
                            ("ttft","arrival","queue","prior_commit","result_to_first","retire","gap","visible")} if kk else {})
            sub["long_full_inputs"]=[dict(full_input_A=x[k]["full_prompt"],full_input_B=y[k]["full_prompt"],
                            same_input=x[k]["io"][0]==y[k]["io"][0],same_output=x[k]["io"][1]==y[k]["io"][1],
                            same_io_all_four=k in stable,native_A=x[k]["native_input"],native_B=y[k]["native_input"],
                            ttft_A=round(x[k]["ttft"],4),ttft_B=round(y[k]["ttft"],4))
                for k in sorted(keys,key=lambda k:(x[k]["full_prompt"],str(k))) if max(x[k]["full_prompt"],y[k]["full_prompt"])>2048]
            pairs[a+"-"+b]=sub
        output=dict(schema="actual-execution-window.v1",recording=name,code=sha(Path(__file__)),evidence=proof,
                    receipts=meta["receipts"],arms=results,pairs=pairs,independent_days=0,performance_claim=False,
                    stable_n=len(stable),stable_tenants=len({logical["A1"][k]["tenant"] for k in stable}),
                    stable_stats={n:{field:self.dist(vals[k][field] for k in stable)
                                    for field in ("ttft","arrival","gap","terminal_gap","retire","visible")}
                                  for n,vals in logical.items()})
        save(REPORT/name/"window_effects.json",output)
        for n,r in results.items():
            print(n,"pieces",r["commit_pieces"],"prior_commit_ms",r["prior_commit_ms"],"inline",r["inline"],
                  "retire_p99",r["stats"]["retire"]["p99"],"long",[(x["native_input"],x["parts"],x["ttft"],x["result_to_first"]) for x in r["long_queries"]])
        return output

    def counter(self, t,label,field):
        def value(when):
            return rd(t/label/(when+".json"))["/memt/vdq"]["service_plan"]["counters"].get(field,0)
        return value("after")-value("before")

    def audit_arm(self, t,idx):
        arm=NAMES[idx];label=LABELS[idx]
        rows,_,bs,pr,heads,pieces,out,txmap,picked,c,fs,z=receipts(t,label)
        joined=link(rows,c,fs,expected=workload(False,t)[1])
        require(bool(z.get("rpc_sent")) and not z["overflow"],"missing transport records")
        rpc=dict(z["rpc_sent"]);pre={x[0]:x[1] for x in z["preparations"]}
        native=dict(z["native_entries"])
        search={x[0]:x for x in z["window274"]["search"]}
        decisions={x[0]:x[1] for x in z["decisions278"]}
        adds={(x[0],x[1]) for x in z["adder278"] if x[9]}
        ends=[b[5] for b in bs]
        stats=Counter();seen_rows=[];ledger=Counter();blockers=Counter()
        samples=[];previews=[];polls=z["receives"]
        repeat=self.counter(t,label,"prepared_repolls")
        require(self.counter(t,label,"prepared_receives")==len(polls) and
                self.counter(t,label,"prepared_enqueued")==sum(r[6] for r in polls),"receive counts")
        possible=[]
        for k,(h,stamp,budget,poll_end,done,count,hit,batch) in enumerate(polls):
            require(h in joined and pre[h]<=stamp<pre[h]+4_000_000 and 0<=budget<=3
                    and stamp+budget*1_000_000<=pre[h]+4_000_000 and
                    stamp<=poll_end<=done and (not hit or native[h]<=done),"invalid poll budget")
            if not k:continue
            prior=polls[k-1]
            if (h==prior[0] and batch==prior[7] and prior[5] and not prior[6] and
                    prior[4]<=stamp and stamp+budget*1_000_000<=prior[1]+3_000_000):
                possible.append(dict(key=ident(joined[h][0]),second_hit=hit,second_timeout_ms=budget,
                    scheduled_end_ms=self.lifecycle.ms(stamp+budget*1_000_000-prior[1]),
                    wall_ms=self.lifecycle.ms(done-prior[1]),to_native_ms=self.lifecycle.ms(native[h]-pre[h])))
        require(0<=repeat<=len(possible) and (z.get("receive_retry") or repeat==0),"unwitnessed repeat")
        for h,(r,ts,f) in joined.items():
            seq=picked[h];step=pieces[h][0][0];batch=bs[step]
            observed=z["window274"]["batch"][step][-1]
            members=[x[0] for x in observed]
            row=next(x for x in observed if x[0]==h)
            prior=search[seq][4]
            require(search[seq][6]==h and (seq,h) in adds,"missing admission")
            prop=[*prior,h]
            exact=members==prop
            prefix_ok=prop==members[:len(prop)]
            quote=decisions[seq]["window"]
            req_tokens=quote["proposed_tokens"]
            old=quote.get("before_preview_tokens",req_tokens)
            preview=quote.get("prefix_preview")
            actual=row[4]-row[3]
            require(actual==pieces[h][0][1] and row[3]==row[2],"span mismatch")
            if prefix_ok:
                prefix_tokens=sum(x[4]-x[3] for x in observed[:len(prop)])
                stats["ordered_prefix"]+=1
                stats["prefix_span_equal"]+=int(prefix_tokens==req_tokens)
                stats["prior_span_equal"]+=int(prefix_tokens==old)
                stats["prefix_diff_is_cached"]+=int(old!=prefix_tokens and old-prefix_tokens==row[3])
            else:prefix_tokens=None
            stats["queries"]+=1
            stats["exact_members"]+=int(exact)
            stats["exact_tokens"]+=int(exact and req_tokens==batch[9])
            stats["exact_tokens_before_preview"]+=int(exact and old==batch[9])
            stats["later_additions"]+=int(prefix_ok and not exact)
            stats["full_input_mismatch_explained_by_cache"]+=int(exact and old!=batch[9] and old-batch[9]==row[3])
            stats["observed_reuse"]+=int(row[3]>0)
            stats["preview_present"]+=int(preview is not None)
            stats["preview_correct"]+=int(preview==row[3])
            stats["preview_positive"]+=int(preview is not None and preview>0)
            stats["preview_positive_wrong"]+=int(preview is not None and preview>0 and preview!=row[3])
            stats["action_clock_joined"]+=int("rpc_to_action_s" in quote)
            if preview is not None:previews.append(preview-row[3])
            start=rpc[h];stop=pre[h]
            require(start<=stop<=native[h]<=search[seq][1],"decision clock mismatch")
            ledger["rpc_wait"]+=stop-start
            clipped=0
            for x in self.lifecycle.overlaps(bs,ends,start,stop):
                b=bs[x["batch"]]
                for kind,u,v in (("selection",b[0],b[2]),("host_run",b[2],b[3]),
                               ("return_to_result",b[3],b[4]),("result_handling",b[4],b[5])):
                    dur=max(0,min(v,stop)-max(u,start))
                    ledger[kind]+=dur;clipped+=dur;blockers[b[8] or "D"]+=dur
            require(clipped<=stop-start,"double counted RPC wait")
            ledger["outside_recorded_batch"]+=stop-start-clipped
            if exact and len(pieces[h])==1:
                samples.append(dict(role=batch[8],actual=batch[9],quoted=req_tokens,
                    predicted_ms=decisions[seq]["extend_ms"],host_run_ms=self.lifecycle.ms(batch[3]-batch[2]),
                    to_result_ms=self.lifecycle.ms(batch[4]-batch[2]),device_ms=pr[step]["stream_ms"]))
            seen_rows.append(dict(arm=arm,key=ident(r),batch=step,seq=seq,
                exact_members=int(exact),ordered_prefix=int(prefix_ok),actual_roles=batch[8],
                proposed_roles=quote["roles"],old_tokens=old,proposed_tokens=req_tokens,
                executed_prefix_tokens=prefix_tokens,final_tokens=batch[9],
                preview_cache=preview,observed_prefix=row[3],native_query_tokens=actual,
                rpc_wait_ms=self.lifecycle.ms(stop-start),within_batch_ms=self.lifecycle.ms(clipped),
                stream_ms=round(pr[step]["stream_ms"],5),run_ms=self.lifecycle.ms(batch[3]-batch[2]),
                return_to_token_ms=self.lifecycle.ms(ts[0]-batch[3]),ttft_ms=round(ttft(r),6)))
        require(sum(ledger.values())==2*ledger["rpc_wait"] and
                sum(blockers.values())+ledger["outside_recorded_batch"]==ledger["rpc_wait"],"bad attribution")
        # Descriptive only. Neither elapsed host time nor device time is an
        # interchangeable substitute for the next visible token of every stream.
        cold=max(seen_rows,key=lambda x:x["native_query_tokens"])
        return dict(work=dict(stats),rpc_ms={k:self.lifecycle.ms(v) for k,v in ledger.items()},
            by_role_ms={k:self.lifecycle.ms(v) for k,v in blockers.items()},longest_input=cold,
            polls=len(polls),hits=sum(int(v[6]) for v in polls),repolls=repeat,
            repoll_receipts=possible if repeat==len(possible) else None,
            observed_batch_count=len(samples),prefix_delta=self.lifecycle.profile(previews),
            paired_same_members_hosts={k:self.lifecycle.profile(x["host_run_ms"]-x["predicted_ms"] for x in samples
                                     if x["role"]==k) for k in sorted({x["role"] for x in samples})}),seen_rows

    def provenance_run(self, name):
        d,meta,_=self.queue.sealed(name);reg=self.outcome.preflight_ab(name)
        require(reg["runtime_modules"]==meta["modules"] and "ingress" in reg,"wrong modules")
        proof=self.outcome.verify_evidence(name,meta);data=[];arms={}
        for i,n in enumerate(NAMES):
            arms[n],items=self.audit_arm(d/"trial",i);data.extend(items)
        dest=REPORT/name
        save(dest/"work_audit.csv",data)
        summary=dict(name=name,seal=meta["receipts"],evidence=proof,reader=sha(Path(__file__)),
            records=len(data),arm=arms,classification="diagnostic, no price activation or performance claim",
            table_sha256=sha(dest/"work_audit.csv"))
        save(dest/"work_audit.json",summary)
        print(name,{n:[a["work"]["exact_members"],a["work"]["exact_tokens"],a["work"]["preview_correct"],
            a["work"]["ordered_prefix"],a["work"]["prefix_span_equal"],a["repolls"]] for n,a in arms.items()})

    def load_arm(self, t,label):
        rows,_,bs,_,heads,parts,out,_,picked,c,fs,z=receipts(t,label)
        joined=link(rows,c,fs,expected=workload(False,t)[1])
        res={}; ranks=[]
        for h,(r,ts,fin) in joined.items():
            key=ident(r)
            dg=c["tokens_digest"][fin["public"]]
            n=sum(span for i,span,lim in parts[h])
            require(key not in res and len(dg)==r["output_tokens"] and n>0, "identity coverage")
            res[key]=(r["prompt_sha256"],r["output_sha256"],dg,r["input_tokens"],n,r["cached_tokens"])
            ranks.append((ttft(r),h,ts[0],r["input_tokens"]))
        waits=[]
        for total,h,first,n in sorted(ranks,reverse=True)[:3]:
            ready=heads[h][0][1];start=first-round(total*M)
            at=next(a[2] for a in heads[h] if a[0]==picked[h])
            spans=[]
            for low,high in [(start,at),(at,ready)]:
                dur=Counter()
                for batch in bs[:parts[h][0][0]]:
                    overlap=self.evidence.clipped(low,high,batch[0],batch[5])
                    if overlap>0:dur[batch[8] or "D"]+=overlap
                require(sum(dur.values())<=high-low,"batch overlap clock")
                dur["outside"]=high-low-sum(dur.values())
                spans.append({k:round(v/M,4) for k,v in dur.items()})
            waits.append(dict(input=n,service=round(total,4),before_arrival=spans[0],
                              before_first_search=spans[1],first_batch=bs[parts[h][0][0]][8]))
        handoffs=[]
        for i,stamp,h,received,cid,a,e,limit in z.get("prepare_steps",[]):
            r,ts,fin=joined[h]
            require(i<parts[h][0][0] and heads[h][0][1]>stamp and e-a<=128 and limit>128,
                    "late handoff or no work restricted")
            handoffs.append(dict(queued_after=(heads[h][0][1]-stamp)/M,
                  passed_ms=round((stamp-received)/M,6),duration=round((bs[i][5]-bs[i][0])/M,4),
                  native_commit=e-a,nominal_cap=limit,roles=bs[i][8],query_tokens=r["input_tokens"],
                  query_ttft=round(ttft(r),4),next_roles=bs[parts[h][0][0]][8],
                  prefill_batches_before_query=sum(bool(v[8]) for v in bs[i+1:parts[h][0][0]])))
        return res,waits,handoffs

    def identity_compare(self, a,b):
        different_inputs=0
        split=defaultdict(Counter);large=[]
        for k,x in a.items():
            y=b[k]
            if x[0]!=y[0]:
                different_inputs+=1;continue
            group="more_reuse" if y[5]>x[5] else "less_reuse" if y[5]<x[5] else "same_reuse"
            z=split[group];z["same_input"]+=1
            same=x[1]==y[1]
            require(same==(x[2]==y[2]),"prefix/answer digest disagreement")
            j=next((i for i,(u,v) in enumerate(zip(x[2],y[2])) if u!=v),min(len(x[2]),len(y[2])))
            z["same_output" if same else "different_output"]+=1
            if j==0:z["changed_at_first_token"]+=1
            if not same and j>0:z["shared_some_output_then_changed"]+=1
            if x[3]>2048:
                large.append(dict(input=x[3],native=[x[4],y[4]],output_lengths=[len(x[2]),len(y[2])],
                                  equal_output=same,common_output_prefix=j))
        return dict(changed_prompt=different_inputs,by_reuse=dict(split),long_inputs=sorted(large,key=lambda v:v["input"]))

    def identity_run(self, name):
        d,meta,_=self.queue.sealed(name)
        check=self.outcome.verify_evidence(name,meta)
        require(self.outcome.preflight_ab(name).get("intervention")=="execution_window","intervention")
        data={};waits={};handoffs={}
        for n,l in zip(NAMES,LABELS):
            data[n],waits[n],handoffs[n]=self.load_arm(d/"trial",l)
        require(all(v.keys()==data["A1"].keys() for v in data.values()),"unmatched turns")
        pairs={a+"-"+b:self.identity_compare(data[a],data[b]) for a,b in
                (("A1","B1"),("A2","B2"),("A1","A2"),("B1","B2"))}
        consistent=Counter()
        for k in data["A1"]:
            e=[data[n][k] for n in ("A1","A2","B1","B2")]
            if len({r[0] for r in e})!=1:continue
            consistent["same_input"]+=1
            if e[0][1]==e[1][1] and e[2][1]==e[3][1] and e[0][1]!=e[2][1]:
                consistent["stable_within_changed_across"]+=1
                if max(r[5] for r in e[:2])<min(r[5] for r in e[2:]):consistent["both_more_reuse"]+=1
        result=dict(schema="native-prefix-audit.v1",recording=name,receipts=meta["receipts"],source=sha(Path(__file__)),
                    evidence=check,pairs=pairs,across_four=consistent,early_waits=waits,preparation=handoffs,quality_verified=False)
        save(REPORT/name/"prefix_identity.json",result)
        print(name,dict(consistent),pairs["A1-B1"],pairs["A2-B2"],waits["B1"][0])

    def assess(self, label, t, name):
        rows,_,bs,pr,heads,pieces,out,cmap,picked,c,fs,z=receipts(t,label)
        joined=link(rows,c,fs,expected=workload(False,t)[1])
        qids={h:ident(r) for h,(r,_,_) in joined.items()}
        logical=dict(qids)
        lane=defaultdict(list)
        for h,(r,ts,f) in joined.items():
            lane[f["lane"]].append(ident(r))
        lat={qids[h]:dict(first=ttft(r),arrival=r["planned_ttft_ms"],gap=max(r["gaps_ms"]),
                       complete=r["end_ms"]-r["at_ms"]) for h,(r,ts,f) in joined.items()}
        io={qids[h]:(r["prompt_sha256"],r["output_sha256"],r["input_tokens"],r["output_tokens"],
                      r["at_ms"],r["tenant"]) for h,(r,_,_) in joined.items()}
        by_lane=defaultdict(list)
        for r in rows:
            if r["op"]=="commit":by_lane[key(r["session"])].append(r)
        order=Counter()
        for h,tid in sorted(cmap.items(),key=lambda a:z["tx"][a[1]]["begin"][0]):
            tx=z["tx"][tid];sid=tx["lane"];order[sid]+=1
            logical[h]="tx_"+min(lane[sid])+"_"+str(order[sid])
            r=sorted(by_lane[sid],key=lambda x:x["start_ms"])[order[sid]-1]
            require(r["input_tokens"]==tx["tokens"] and r["published_version"]==order[sid] and
                    tx["retired"] and r["payload_sha256"],"commit or version mismatch")
            io[logical[h]]=(r["payload_sha256"],r["at_ms"],r["tenant"])
            lat[logical[h]]=dict(commit=r["duration_ms"])
        require(len(set(logical.values()))==len(rows)==227,"logical collisions")
        active=defaultdict(set)
        for h,producers in out.items():
            # Only Extend batches strictly inside this stream's lifetime. Use the
            # union from all arms to compare the same users on both actual paths.
            for j in range(producers[0]+1,producers[-1]):
                if bs[j][8]:active[j].add(qids[h])
        launches=[]; units=Counter()
        phases={"extend":[],"decode":[]}
        seen=0;total_work=0
        for i,b in enumerate(bs):
            role=b[8]
            durations=phases["extend" if role else "decode"]
            durations.append((b[5]-b[0])/M)
            if not role:
                seen+=b[7];continue
            members=z["window274"]["batch"][i][-1]
            shape=tuple(sorted((logical[x[0]],x[3],x[4]) for x in members))
            for k,begin,end in shape:units[k]+=end-begin
            require(sum(y-x for _,x,y in shape)==b[9],"packed shape")
            total_work+=b[9]
            launches.append((shape,durations[-1],active[i],i))
        require(seen==sum(len(v)-1 for v in out.values()),"decode mismatch")
        totals={k+"_ms":round(sum(v),5) for k,v in phases.items()}
        totals.update(extend_steps=len(phases["extend"]),decode_steps=len(phases["decode"]),
             query_tokens_after_first=seen,extend_tokens=total_work,
             combined_ms=round(sum(sum(v) for v in phases.values()),5))
        replay=Counter()
        event={}
        native=dict(z["native_entries"]); prepared={h:a for h,a,b in z["preparations"]}
        for h,k in qids.items():
            event[k]=dict(prepared_to_native=(native[h]-prepared[h])/M,native=native[h])
        for h in cmap:
            event[logical[h]]=dict(second_start=bs[pieces[h][1][0]][0] if len(pieces[h])>1 else None)
        if name=="handoff1":
            from types import SimpleNamespace as NS
            from sglang.srt.memory.scheduler.service_plan import ServicePlanner, ExecutionWindow
            from sglang.srt.memory.scheduler.vdq import VdqScheduler
            # Replay only the deterministic preview on the original pre-dispatch
            # fields, before consulting the executed span. No mocked time samples.
            config=rd(t/"config.json")
            decisions={a[0]:a[1] for a in z["decisions278"]}
            ss={x[0]:x for x in z["window274"]["search"]}
            policy=VdqScheduler.__new__(VdqScheduler)
            policy.is_commit=lambda req:req.rid in cmap
            planner=ServicePlanner(policy)
            planner.execution_window=ExecutionWindow(**rd(t.parent/"g2_design.json")["quanta"])
            planner._merged_writes=cmap.keys()
            planner._window_page=rd(t/"loaded.json")["page"]
            planner._window_capacity=int(config["PREFILL_TOKENS"])
            for h,tid in cmap.items():
                seq=picked[h];a=ss[seq];quote=decisions[seq];w=quote["window"];tx=z["tx"][tid]
                require(tx["enqueue"][1]<=a[1],"late payload")
                req=NS(rid=h,origin_input_ids=range(tx["tokens"]),chunk_tokens_limit=int(config["MEMT_PREFILL_TILE"]))
                old=policy.action_tokens(req)
                proposal=planner.execution_window_quote(NS(req=req),[req],a[1]/1e9,
                        quote["extend_ms"]/1000,quote["decode_ms"]/1000,decode_first=False)
                require(proposal["first_commit_tokens"]==proposal["proposed_tokens"] and
                        proposal["action_finish_s"]==quote["extend_ms"]/1000,"quote side effect")
                # Keep the old accepted prefix unchanged. Do not replace it by
                # observed final members added after the original proposal.
                result=w["proposed_tokens"]-old+proposal["first_commit_tokens"]
                batch=pieces[h][0][0]
                pack=z["window274"]["batch"][batch][-1][:1+len(a[4])]
                require([x[0] for x in pack]==[*a[4],h],"changed admission prefix")
                actual=sum(x[4]-x[3] for x in pack)
                replay["new_first_commit_match"]+=int(result==actual)
                replay["old_first_commit_match"]+=int(w["proposed_tokens"]==actual)
                replay["first_commits"]+=1
        return dict(lat=lat,io=io,units=units,launches=launches,totals=totals,replay=dict(replay),event=event)

    def components(self, arms):
        parents={}
        def root(u):
            r=parents.setdefault(u,u)
            if r!=u:parents[u]=root(r)
            return parents[u]
        for arm in arms:
            for shape,_,_,_ in arm["launches"]:
                for u,_,_ in shape:parents[root(u)]=root(shape[0][0])
        groups=defaultdict(list)
        for u in parents:groups[root(u)].append(u)
        return list(groups.values())

    def comparisons(self, groups,arms,name):
        def relation(ds):
            if all(x<=0 for x in ds) and any(x<0 for x in ds):return "B"
            if all(x>=0 for x in ds) and any(x>0 for x in ds):return "A"
            return "tradeoff"
        summary=Counter(components=len(groups));rows=[];candidates=[]
        for g in groups:
            sets=set(g)
            related=[[x for x in arm["launches"] if x[0][0][0] in sets] for arm in arms]
            require(all(all(k in sets for k,_,_ in x[0]) for group in related for x in group),
                    "component not closed")
            # Keep unordered multisets of physical members/spans. Dispatch order
            # and neighbouring work can differ and are not controlled here.
            shapes=[sorted(x[0] for x in a) for a in related]
            if all(b==shapes[0] for b in shapes):continue
            summary["changed"]+=1
            if shapes[0]!=shapes[3] or shapes[1]!=shapes[2]:continue
            summary["replicated"]+=1
            extra=set.union(*(x[2] for group in related for x in group))-sets
            q=[k for k in g if not k.startswith("tx_")]
            writes=sorted(set(g)-set(q))
            summary["direct_queries"]+=len(q);summary["direct_commits"]+=len(writes)
            exp=[sum(x[1] for x in a) for a in related]
            gid=sha256("|".join(sorted(g)).encode()).hexdigest()[:12]
            decisions=[];direct=[];cost=[];peaks=[];sums=[]
            for pair,a,b in (("1",0,1),("2",3,2)):
                def delta(k,v):return arms[b]["lat"][k][v]-arms[a]["lat"][k][v]
                def path(j):
                    return " ".join("".join("C" if u.startswith("tx_") else "Q"
                        for u,_,_ in x[0])+str(sum(e-s for _,s,e in x[0])) for x in related[j])
                change=exp[b]-exp[a]
                base=[change]+[delta(k,v) for k in g for v in arms[a]["lat"][k]]
                d=base+[delta(k,v) for k in extra for v in ("gap","complete")]
                direct.append(relation(base));decisions.append(relation(d));cost.append(change)
                # The five axes use the same query and write sets on both paths.
                # Maxima and totals are two descriptive aggregation choices.
                def vector(agg):
                    differences=[change]
                    for axis,items in (("arrival",q),("gap",set(q)|extra),("commit",writes),
                                       ("complete",set(q)|extra)):
                        if items:
                            differences.append(agg(arms[b]["lat"][k][axis] for k in items)
                                              -agg(arms[a]["lat"][k][axis] for k in items))
                    return differences
                peaks.append(relation(vector(max)))
                sums.append(relation(vector(sum)))
                row=dict(run=name,component=gid,pair=pair,n_query=len(q),n_commit=len(writes),
                    active_others=len(extra),query_keys=" ".join(sorted(q)),
                    member_tokens=" ".join(str(n) for n in sorted(arms[0]["units"][k] for k in g)),
                    A_path=path(a),B_path=path(b),A_extend=round(exp[a],4),B_extend=round(exp[b],4),
                    extend_delta=round(change,4),direct_relation=direct[-1],with_live_relation=decisions[-1],
                    peak_relation=peaks[-1],sum_relation=sums[-1])
                for v,items in (("first",q),("arrival",q),("gap",q),("complete",q),("commit",writes),
                                ("live_gap",extra),("live_complete",extra)):
                    values=[delta(k,v.split("_")[-1]) for k in items]
                    row[v+"_sum_delta"]=round(sum(values),4) if values else None
                    row[v+"_worst_change"]=round(max(values),4) if values else None
                rows.append(row)
            if peaks==sums==["B","B"] and len(q)==len(writes)==1:
                candidates.append((q[0],writes[0]))
            summary["less_extend_both"]+=int(max(cost)<0)
            summary["peak_consistent"]+=int(peaks[0]==peaks[1] and peaks[0]!="tradeoff")
            summary["sum_consistent"]+=int(sums[0]==sums[1] and sums[0]!="tradeoff")
            summary["direct_consistent"]+=int(direct[0]==direct[1] and direct[0]!="tradeoff")
            summary["with_live_consistent"]+=int(decisions[0]==decisions[1] and decisions[0]!="tradeoff")
        return dict(summary),rows,candidates

    def inspect_witness(self, arms, name, cohort, identity):
        result=[]
        for q,c in cohort:
            for tag,arm in zip(NAMES,arms):
                ids={q,c}
                require(all(arm["io"][k]==identity[k] for k in ids),"different witness I/O")
                sub=[a for a in arm["launches"] if any(x[0] in ids for x in a[0])]
                require(all(all(x[0] in ids for x in a[0]) for a in sub),"witness has extra work")
                second=arm["event"][c]["second_start"]
                require(second is not None,"missing continuation")
                active=set.union(*(x[2] for x in sub))-ids
                def path(shape):
                    roles="".join(sorted("C" if k==c else "Q" for k,_,_ in shape))
                    return roles+str(sum(b-a for _,a,b in shape))
                result.append(dict(run=name,arm=tag,query=q,commit_tokens=arm["units"][c],
                    query_new=arm["units"][q],path=" ".join(path(x[0]) for x in sub),
                    extend=round(sum(x[1] for x in sub),4),active=len(active),
                    **{k:round(v,4) for k,v in arm["lat"][q].items()},
                    commit=round(arm["lat"][c]["commit"],4),
                    prepare_to_native=round(arm["event"][q]["prepared_to_native"],4),
                    entered_before_second=round((second-arm["event"][q]["native"])/M,4)))
        return result

    def groups_main(self):
        result={};rows=[];witness=[]
        for name in ("ingress5","handoff1"):
            root,meta,_=self.queue.sealed(name)
            proof=self.outcome.verify_evidence(name,meta);reg=self.outcome.preflight_ab(name)
            require(meta["modules"]==reg["runtime_modules"] and
                    rd(REPORT/name/"output_consistency.json")["all_equal"],"not matched")
            arms=[self.assess(label,root/"trial",name) for label in LABELS]
            require(all(a["units"]==arms[0]["units"] and a["io"]==arms[0]["io"] and
                    a["totals"]["query_tokens_after_first"]==arms[0]["totals"]["query_tokens_after_first"]
                    for a in arms),"work or I/O mismatch")
            counts,items,cases=self.comparisons(self.components(arms),arms,name);rows+=items
            if name=="ingress5":
                chosen=cases
                identity=arms[0]["io"]
            witness+=self.inspect_witness(arms,name,chosen,identity)
            result[name]=dict(counts=counts,arms={n:dict(a["totals"],**a["replay"]) for n,a in zip(NAMES,arms)},
                seal=meta["receipts"],evidence=proof)
            print(name,counts,result[name]["arms"]["A1"])
        other,meta,_=self.queue.sealed("ingress4");proof=self.outcome.verify_evidence("ingress4",meta)
        require(self.outcome.preflight_ab("ingress4")["runtime_modules"]==meta["modules"] and
                rd(REPORT/"ingress4/output_consistency.json")["all_equal"],"witness not matched")
        witness+=self.inspect_witness([self.assess(l,other/"trial","ingress4") for l in LABELS],"ingress4",chosen,identity)
        save(DEST/"witness.csv",witness)
        save(DEST/"groups.csv",rows)
        save(DEST/"groups.json",dict(runs=result,reader=sha(Path(__file__)),table=sha(DEST/"groups.csv"),
            planner=sha(HOME/"overlay/python/sglang/srt/memory/scheduler/execution_window.py"),
            witness_sha=sha(DEST/"witness.csv"),ingress4=dict(seal=meta["receipts"],proof=proof),
            exploratory=True,same_state_proven=False,performance_claim=False))

    def build(self, root):
        fields="tenant turn input output before_prepare rpc_wait prep_native native_choice to_launch first_to_last_run after_return ttft arrival_ttft maxgap first_batch roles cached stream_ms poll hit proposed executed_prefix_tokens tokens".split()
        data={}
        for name in ("ingress5","handoff1"):
            p=root/name
            def read(filename):
                return json.loads((p/filename).read_bytes())
            def table(filename,digest):
                f=p/filename
                assert hashlib.sha256(f.read_bytes()).hexdigest()==digest
                with f.open(encoding="utf8") as fp:
                    return {(x["key"],x["arm"]):x for x in csv.DictReader(fp)}
            meta=read("lifecycle.json")
            work=read("work_audit.json")
            assert meta["raw_seal"]==work["seal"] and meta["equal_io"]==163
            assert read("output_consistency.json")["all_equal"]
            stages=table("stages.csv",meta["files"]["stages.csv"])
            native=table("work_audit.csv",work["table_sha256"])
            assert len(stages)==652 and stages.keys()==native.keys()
            q={}
            for key in sorted({k for k,n in stages}):
                q[key]=[]
                for arm in ("A1","B1","B2","A2"):
                    r={**stages[key,arm],**native[key,arm]}
                    assert r["ordered_prefix"]=="1" and r["batch"]==r["first_batch"]
                    assert abs(sum(float(r[f]) for f in ("before_prepare","prep_native","native_choice",
                        "to_launch","first_to_last_run","after_return"))-float(r["ttft"]))<.00001
                    q[key].append([r[k] if k in ("tenant","roles") else
                        (int(r[k]) if r[k].isdigit() else round(float(r[k]),4)) for k in fields])
            data[name]=dict(q=q,example=meta["example"]["query"]["key"])
        page=PAGE.replace("__DATA__",json.dumps(data,separators=(",",":")).replace("<","\\u003c")).replace("__FIELDS__",json.dumps(fields))
        (root/"window-view.html").write_bytes(page.encode())
        print("verified",sum(len(x["q"])*4 for x in data.values()),"observed windows")

    def alignment_arm(self, t, label):
        log=t/(label+".batch.json")
        d=rd(log)
        rows=d["adder278"]
        blocked=Counter()
        sizes={}
        for seq,uid,held,new,prefix,total,limit,packed,result,accepted,taken in rows:
            if (not held and new is None and not accepted and not packed
                    and limit is not None and total-prefix>limit and result=="OTHER"):
                blocked[uid]+=1
                sizes[uid]=(total-prefix,limit)
        longest=max(blocked,key=blocked.get) if blocked else None
        batches=d["batches"]
        gaps=[(right[0]-left[5])*1e-6 for left,right in zip(batches,batches[1:])]
        event=t/label/"events.jsonl"
        with event.open() as f:
            done=[json.loads(x) for x in f if x.endswith("\n")]
        largest=max(gaps,default=0)
        return dict(attempts_recorded=len(rows),empty_slot_split_refusals=sum(blocked.values()),
                    most_for_one_candidate=blocked[longest] if longest else 0,
                    remaining_and_limit=sizes.get(longest),trace_overflow=d["overflow"],
                    window_overflow=d["window274"]["overflow"],
                    pending_at_end=sum(not v.get("retired") for v in d["tx"].values()),
                    batch_count=len(batches),longest_interbatch_idle_ms=round(largest,3),
                    longest_compute_ms=round(max((x[3]-x[2])*1e-6 for x in batches),3),
                    queries_ok=sum(r["ok"] and r["op"]=="query" for r in done),
                    commits_ok=sum(r["ok"] and r["op"]=="commit" for r in done),
                    failed_rows=sum(not r["ok"] for r in done),
                    ack_unavailable=sum("acknowledgement unavailable" in r.get("error","") for r in done if not r["ok"]),
                    batch_sha256=sha(log),event_sha256=sha(event))

    def forward_profile(self, t):
        # Native request roles and the recorded gear describe observed shapes,
        # not a compiler cache key. No attribution to compilation without a trace.
        from statistics import median
        series = {}
        high = {}
        for name, label in zip(NAMES, LABELS):
            path = t / (label + ".batch.json")
            if not path.is_file():
                continue
            log = rd(path)
            rows = []
            for v in log["profile"]:
                b = log["batches"][v["i"]]
                key = (b[8], b[9], v["gear"])
                seen = series.setdefault(key, [])
                duration = (b[3] - b[2]) * 1e-6
                item = dict(batch=v["i"], roles=b[8], tokens=b[9], gear=v["gear"],
                            previous_occurrences=len(seen), run_ms=round(duration, 3),
                            stream_ms=v["stream_ms"], host_forward_ms=round(v["fwd_ns"] / 1e6, 3),
                            mem_host_ms=round(v["mem_ns"] / 1e6, 3))
                rows.append(item)
                seen.append(duration)
            high[name] = sorted(rows, key=lambda v: -v["run_ms"])[:5]
        for rows in high.values():
            for v in rows:
                values = series[(v["roles"], v["tokens"], v["gear"])]
                v["shape_observations"] = len(values)
                v["later_median_ms"] = round(median(values[1:]),3) if len(values)>1 else None
        return high

    def alignment_diagnosis(self, name):
        d=self.directory(name)
        t=d/"trial"
        phases=[json.loads(s) for s in (d/"progress.jsonl").read_text().splitlines()]
        require(phases[-1]["phase"] in ("finished","failure"),"run still active")
        cfg=rd(d/"settings.json")
        live=rd(t/"loaded.json")
        design=rd(d/"g2_design.json")
        require(live["deterministic"] and cfg["MEMT_NUMERICS"]=="strict" and
                live["tp"]==1 and live["thresholds"] is None and not live["weighted"],"not a strict tail recording")
        arms={n:self.arm(t,l) for n,l in zip(NAMES,LABELS) if (t/(l+".batch.json")).exists()}
        require(bool(arms),"no scheduler receipts")
        report=dict(schema="memt-admission-diagnostic.v1",run=name,plan=design["plan"],
                    completed=phases[-1]["phase"]=="finished",diagnostic_only=True,code=sha(Path(__file__)),
                    restored=any(x["phase"]=="restored" for x in phases),tile=int(cfg["MEMT_PREFILL_TILE"]),
                    observed_alignment=live.get("alignment"),backend=live.get("backend"),
                    peak_prefill=self.forward_profile(t),shape_is_compiler_cache_key=False,
                    launch_sha256=sha(t/"loaded.json"),progress_sha256=sha(d/"progress.jsonl"),arms=arms)
        out=REPORT/name
        out.mkdir(exist_ok=True)
        save(out/"alignment_audit.json",report)
        print(name,"observed alignment",report["observed_alignment"],"completed",report["completed"])
        for n,a in arms.items():
            print(n,{k:a[k] for k in ("queries_ok","commits_ok","failed_rows","empty_slot_split_refusals",
                  "most_for_one_candidate","longest_interbatch_idle_ms","longest_compute_ms","trace_overflow")})

    def output_read_turns(self, t, label):
        rows,_,bs,pr,heads,pieces,outputs,cmap,choices,c,fs,z = receipts(t,label)
        joined = link(rows,c,fs,expected=workload(False,t)[1])
        chains = defaultdict(list)
        versions = {}
        for r in sorted(rows,key=lambda r:r["start_ms"]):
            lane=r["session_key"]
            if r["op"]=="commit":
                require(r.get("payload_sha256") and r["ok"],"uncertified input to publish")
                chains[lane].append((r["payload_sha256"],r["input_tokens"],r["turn"]))
                if "published_version" in r:
                    require(r["published_version"]==len(chains[lane]),"skipped publication")
            else:
                versions[ident(r)]=tuple(chains[lane])
        table={}
        for h,(r,ts,f) in joined.items():
            k=ident(r)
            tok=tuple(c["tokens_digest"][f["public"]])
            seq=outputs[h]
            require(len(tok)==len(seq)==r["output_tokens"] and k not in table,"stream coverage")
            shapes=tuple((bs[i][6],bs[i][7],bs[i][8],bs[i][9],pr[i]["gear"] if i in pr else 0)
                         for i in seq)
            table[k]=dict(lane=r["session_key"],when=r["start_ms"],committed=versions[k],
                          prompt=r["prompt_sha256"],answer=r["output_sha256"],cached=r["cached_tokens"],
                          prefill=tuple((n,bs[i][8],bs[i][9],pr[i]["gear"]) for i,n,lim in pieces[h]),
                          tokens=tok,shapes=shapes)
        require(table.keys()==versions.keys(),"turn mismatch")
        return table

    def output_compare(self, a,b):
        require(a.keys()==b.keys(),"logical turns differ")
        counts=Counter(); cohorts=defaultdict(Counter); changed=set()
        for k in sorted(a,key=lambda k:a[k]["when"]):
            x,y=a[k],b[k];lane=x["lane"]
            require(lane==y["lane"] and x["committed"]==y["committed"],"different prior commit payloads")
            counts["queries"]+=1
            if x["prompt"]!=y["prompt"]:
                counts["changed_prompt"]+=1
                if lane in changed:counts["changed_prompt_after_divergence"]+=1
                continue
            counts["same_prompt_and_prior_commits"]+=1
            tx="after_commit" if x["committed"] else "before_any_commit"
            reuse="same_reuse" if x["cached"]==y["cached"] else "different_reuse"
            prefill="same_prefill_shape" if x["prefill"]==y["prefill"] else "different_prefill_shape"
            equal=x["tokens"]==y["tokens"]
            require(equal==(x["answer"]==y["answer"]),"prefix hash mismatch")
            for group in (tx,reuse,prefill,tx+"_"+reuse):
                row=cohorts[group];row["comparable"]+=1;row["different"]+=int(not equal)
            if equal:
                counts["identical_io"]+=1
                continue
            changed.add(lane);counts["changed_output"]+=1
            j=next((j for j,(u,v) in enumerate(zip(x["tokens"],y["tokens"])) if u!=v),
                   min(len(x["tokens"]),len(y["tokens"])))
            if j==0:counts["different_first_token"]+=1
            if j==min(len(x["tokens"]),len(y["tokens"])):
                counts["one_output_is_prefix"]+=1
            elif x["shapes"][:j+1]==y["shapes"][:j+1] and x["prefill"]==y["prefill"] and x["cached"]==y["cached"]:
                counts["changed_despite_same_observed_shapes"]+=1
            if j>0:counts["same_first_token_then_changed"]+=1
        counts["lanes_with_changed_output"]=len(changed)
        require(counts["queries"]==counts["changed_prompt"]+counts["changed_output"]+counts["identical_io"],
                "disjoint categories")
        return dict(totals=dict(counts),cohorts=dict(cohorts))

    def output_analyze(self, name):
        d,meta,_=self.sealed(name)
        ev=self.verify_evidence(name,meta)
        reg=self.preflight_ab(name)
        t=d/"trial"
        loaded=rd(t/"loaded.json")
        arms={n:self.read_turns(t,l) for n,l in zip(NAMES,LABELS)}
        pairs={a+"-"+b:self.compare(arms[a],arms[b]) for a,b in
               (("A1","B1"),("A2","B2"),("A1","A2"),("B1","B2"))}
        n=len(arms["A1"])
        stable=sum(len({(a[k]["prompt"],a[k]["answer"],a[k]["committed"]) for a in arms.values()})==1
                   for k in arms["A1"])
        require(stable==rd(REPORT/name/"outcome.json")["stable_io"],"independent overlap mismatch")
        report=dict(schema="memt-real-turns.v1",name=name,receipts=meta["receipts"],proof=ev,code=sha(Path(__file__)),
                    plan=reg["input"]["plan"],numerics=reg.get("numerics","legacy"),
                    deterministic_loaded=loaded.get("deterministic"),startup=loaded.get("startup_policy"),
                    queries=n,identical_all_four=stable,all_equal=(stable==n),
                    pairs=pairs,semantic_quality_scored=False)
        save(REPORT/name/"output_consistency.json",report)
        print(name,stable,n)
        for arm,v in pairs.items():
            u=v["totals"]
            print(arm,[u.get(key,0) for key in ("same_prompt_and_prior_commits","identical_io","changed_output",
                  "different_first_token","changed_prompt","changed_prompt_after_divergence")],
                  {k:[r["different"],r["comparable"]] for k,r in v["cohorts"].items()
                   if k in ("before_any_commit","after_commit","different_reuse")})
        return report

    def quantile(self, values, p):
        if not values:
            return None
        return sorted(values)[ceil(p * len(values)) - 1]

    def fraction(self, n, d):
        return n / d if d else None

    def check(self, condition, reason):
        if not condition:
            raise ValueError(reason)

    def policy_type(self):
        source = Path(__file__).resolve().parents[1] / "overlay/python/sglang/srt/memory/scheduler/execution_window.py"
        spec = spec_from_file_location("execution_window", source)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.ExecutionWindow

    def audit_receipts(self, log, *, page, capacity, tile):
        w = log["window274"]
        self.check(w["schema"] == 1 and not (log["overflow"] or w["overflow"] or w["errors"]),
              "partial native recording")
        policy = (self.policy_type()(**log["execution_window"]["quanta"])
                  if log.get("execution_window") else None)
        owners = {p["i"]: p["owners"] for p in log["profile"]}
        searches = {r[0]: r for r in w["search"]}
        scores = {r[0]: r[1] for r in log["decisions278"]}
        self.check(len(searches) == len(w["search"]) == len(scores) == len(log["decisions278"])
              and scores.keys() == searches.keys(), "ambiguous scan/score linkage")
        counts = Counter(scans=len(searches))
        accepted = {}
        attempts = set()
        for seq, rid, owned, new, prefix, full, limit, prev, code, admitted, post in log["adder278"]:
            self.check(seq not in attempts and searches[seq][-1] == rid, "incorrect admission identity")
            attempts.add(seq)
            counts["submitted"] += 1
            self.check(type(admitted) is bool, "missing admission result")
            if admitted:
                counts["accepted"] += 1
                accepted[seq] = rid
            else:
                counts["rejected"] += 1
        counts["extension_proposals"] = sum(row[-1] is not None for row in searches.values())
        counts["proposal_without_attempt"] = counts["extension_proposals"] - counts["submitted"]
        counts["decode_or_veto"] = counts["scans"] - counts["extension_proposals"]
        last_seq = max(searches)
        pending = {}
        batches = set()
        previous = min(searches) - 1
        self.check(max(searches) - previous == len(searches), "non-contiguous search IDs")
        for bid, entry, end, seq, chunk, members in w["batch"]:
            self.check(bid not in batches and previous <= seq <= last_seq, "invalid batch order")
            batches.add(bid)
            for k in range(previous + 1, seq + 1):
                if k in accepted:
                    pending[k] = accepted[k]
            previous = seq
            extends = {r[0]: r for r in members if r[1] in ("C", "Q")}
            self.check(len(extends) == sum(r[1] in ("C", "Q") for r in members), "duplicate member")
            for k, rid in list(pending.items()):
                if rid not in extends:
                    continue
                counts["matched_execution"] += 1
                del pending[k]
                prefix = searches[k][4]
                keys = [*prefix, rid]
                if not set(keys) <= extends.keys():
                    counts["missing_prefix"] += 1
                    continue
                quote = scores[k].get("window") or {}
                preview = quote.get("proposed_tokens")
                if preview is None:
                    continue
                actual = sum(extends[r][4] - extends[r][3] for r in keys)
                # Sealed owner IDs join receipts only. The forecast may read
                # transaction length only if recorded before this decision.
                corrected = preview
                if extends[rid][1] == "C":
                    position = next(i for i,r in enumerate(members) if r[0] == rid)
                    owner = owners[bid][position]
                    tx = log["tx"][owner]
                    self.check(tx["enqueue"][1] <= searches[k][1], "future write length")
                    self.check(extends[rid][3] == 0, "not a first commit slice")
                    self.check(policy is not None, "missing window configuration")
                    span = policy.first_merged_span(remaining=tx["tokens"], existing=tile,
                                                    page=page, step_capacity=capacity)
                    self.check(span is not None, "unsupported merged span")
                    prior = quote.get("first_commit_tokens")
                    corrected += span - (min(tile, tx["tokens"]) if prior is None else prior)
                    counts["write_heads"] += 1
                counts["corrected_abs_tokens"] += abs(corrected - actual)
                counts["corrected_exact"] += int(corrected == actual)
                counts["quoted"] += 1
                counts["preview_exact"] += int(preview == actual)
                counts["preview_abs_tokens"] += abs(preview - actual)
                raw = quote.get("before_preview_tokens")
                if raw is not None:
                    counts["raw_known"] += 1
                    counts["raw_abs_tokens"] += abs(raw - actual)
                    counts["raw_exact"] += int(raw == actual)
            counts["unmatched_at_next_batch"] += len(pending)
            pending.clear()
        counts["unmatched_total"] = counts["accepted"] - counts["matched_execution"]
        return dict(counts), dict(native_acceptance=self.fraction(counts["accepted"], counts["submitted"]),
            execution_coverage=self.fraction(counts["matched_execution"], counts["accepted"]),
            quote_coverage=self.fraction(counts["quoted"], counts["matched_execution"]),
            corrected_mae_tokens=self.fraction(counts["corrected_abs_tokens"], counts["quoted"]),
            raw_mae_tokens=self.fraction(counts["raw_abs_tokens"], counts["raw_known"]),
            preview_mae_tokens=self.fraction(counts["preview_abs_tokens"], counts["quoted"]))

    def audit_terminal(self, log):
        events = log["handoff280"]["terminal"]
        end_by_uid = {}
        for _, entry, end, _, _, members in log["window274"]["batch"]:
            for rid, role, *rest in members:
                if role in ("Q", "D") and rest[-1] and rest[-2] > rest[-3]:
                    self.check(rid not in end_by_uid, "duplicate terminal output")
                    end_by_uid[rid] = (entry, end)
        delays = []
        seen = set()
        c = Counter(terminal_outputs=len(end_by_uid), records=len(events))
        for item in events:
            uid = item["uid"]
            self.check(uid not in seen, "duplicate terminal observation")
            seen.add(uid)
            t = item["terminal"]
            if uid in end_by_uid and end_by_uid[uid][0] <= t <= end_by_uid[uid][1]:
                c["linked"] += 1
            if item["opportunity"] is not None:
                c["opportunities"] += 1
            if item["yields"]:
                c["yielded"] += 1
            fence, status = item["fence"], item["status"]
            if status is None:
                c["unconfirmed"] += 1
                continue
            self.check(fence is not None and t <= fence <= status, "confirmation order")
            delays.append((status - t) / 1e6)
            c["confirmed"] += 1
            c["inline"] += int(bool(item.get("compound")))
        return dict(c), dict(linked_ratio=self.fraction(c["linked"], c["terminal_outputs"]),
            confirmed_ratio=self.fraction(c["confirmed"], len(events)),
            confirmation_ms_p50=self.quantile(delays, .50), confirmation_ms_p99=self.quantile(delays, .99))

    def audit_transactions(self, log, client):
        owners = {p["i"]: p["owners"] for p in log["profile"]}
        ends = Counter()
        for bid, _, end, _, _, members in log["window274"]["batch"]:
            for position, row in enumerate(members):
                if row[1] != "C":
                    continue
                tx = owners[bid][position]
                self.check(tx in log["tx"], "unlinked write")
                self.check(row[3] == ends[tx] and row[4] > row[3], "noncontiguous write")
                ends[tx] = row[4]
        self.check(ends.keys() == log["tx"].keys() == client["tx"].keys(), "transaction coverage")
        latencies = []
        complete = 0
        for key, tx in log["tx"].items():
            lo, hi = client["tx"][key]["publish"]
            complete += int(ends[key] == tx["tokens"] and tx["retired"] is True
                            and lo <= tx["publish"][0] <= tx["publish"][1] <= hi)
            latencies.append((hi-lo)/1e6)
        gaps = [max(b-a for a,b in zip(seq,seq[1:]))/1e6
                for seq in client["times"].values() if len(seq)>1]
        return dict(transactions=len(ends), matched_write_and_publish=complete,
                    published_ratio=self.fraction(complete,len(ends)),
                    publish_rpc_ms_p99=self.quantile(latencies,.99),
                    per_query_max_itl_ms_p99=self.quantile(gaps,.99),
                    slot_release_verified=None)

    def evidence_evaluate(self, archive):
        results = {}
        for run, labels in [("handoff1", ("A1", "B1", "B2", "A2")), ("dayrepair1", ("day",))]:
            for n, label in enumerate(labels, 1):
                with (Path(archive)/run/"trial"/f"guard{n}_target.batch.json").open() as stream:
                    log = json.load(stream)
                settings = json.loads((Path(archive)/run/"settings.json").read_text())
                loaded = json.loads((Path(archive)/run/"trial"/"loaded.json").read_text())
                counts, rates = self.audit_receipts(log, page=loaded.get("page"),
                    capacity=int(settings["PREFILL_TOKENS"]), tile=int(settings["MEMT_PREFILL_TILE"]))
                terminal, timing = self.audit_terminal(log)
                with (Path(archive)/run/"trial"/f"guard{n}_target.client.json").open() as stream:
                    client = json.load(stream)
                tx = self.audit_transactions(log, client)
                del client
                results[label] = dict(run=run, lifecycle=tx, native=counts, rates=rates, terminal=terminal, timing=timing)
                del log
        return results

    class PhaseAudit:
        def __init__(self, evidence=None, ledger=None, receipts=None, choice=None, window=None):
            self._reset_ledger()
            self.ledger = ledger or self
            self.receipts = receipts or self
            self.choice = choice or self
            self.window = window or Tail()
            self.evidence = evidence or self.window

        def _reset_ledger(self):
            self.reference = Counter()
            self.actual = Counter()
            self.settled = {}
            self.unknown = set()

        def rows(self, p):
            with p.open(encoding="utf-8-sig") as source:
                return list(csv.DictReader(source))

        def digest(self, path):
            with path.open("rb") as source:
                return hashlib.file_digest(source,"sha256").hexdigest()

        def read(self, p):
            return json.loads(p.read_bytes())

        def inspect_batch(self, path):
            capture = self.read(path).get("p0")
            return dict(lifecycle=self.receipts.verify_lifecycle(capture),decisions=self.receipts.verify_decisions(capture))

        def local_windows(self):
            groups=defaultdict(list)
            seen=set()
            for row in self.rows(EVIDENCE/"work.csv"):
                uid=row["arm"],int(row["seq"])
                self.evidence.check(uid not in seen,"duplicate action")
                seen.add(uid)
                self.evidence.check(int(row["preview"])==int(row["actual_known_members"]),"prefix work error")
                groups[row["arm"],int(row["batch"])].append(row)
            tally=Counter()
            for group in groups.values():
                group.sort(key=lambda row:int(row["seq"]))
                self.evidence.check(len({x["final"] for x in group})==1,"physical batch total changed")
                self.evidence.check(all(int(x["later_members"])==len(group)-i-1 for i,x in enumerate(group)),
                      "unaccounted later member")
                self.evidence.check(int(group[-1]["preview"])==int(group[-1]["final"]),"unmatched final work")
                tally["multiple_nominations" if len(group)>1 else "single_nomination"]+=1
                tally["prefix_extensions"]+=len(group)-1
                tally["mixed_nominations"]+=len({x["action"] for x in group})>1
                tally["extra_tokens_after_first"]+=int(group[-1]["final"])-int(group[0]["preview"])
            strata=[r for r in self.rows(EVIDENCE/"scores.csv") if r["role"]=="CQ"]
            self.evidence.check(len({(x["arm"],x["target"]) for x in strata})==len(strata)==30,"incomplete CQ scores")
            return dict(actions=len(seen),batches=len(groups),observed=tally,
                        mixed_status={x["arm"]:{a["target"]:a["status"] for a in strata
                            if a["arm"]==x["arm"]} for x in strata},paired_join_split=None)

        def pressure(self):
            data={}
            plans=set()
            for slots in (8,16,24):
                d=RUNS/f"wildchat-merged-tiered{slots}-fifo-vdq/arrival"
                plans.add(self.digest(d/"plan.jsonl"))
                items=[r for r in self.rows(d/"summary.csv") if r["scope"]=="all"]
                self.evidence.check(len(items)==1,"ambiguous pressure summary")
                a=items[0]
                self.evidence.check(not any(int(a[k]) for k in ("failures","timeouts","skipped")),"incomplete comparison")
                def mib(which):
                    return self.read(d/(which+".json"))["/memt/stats"]["cost_model"]["vector"]["migration_mib"]
                data[str(slots)]={k:int(a[k]) for k in ("queries","commits","migrations","gaps_over_200ms","migration_group_bytes")}
                data[str(slots)].update({k:float(a[k]) for k in ("ttft_with_wait_p95_ms","itl_p99_ms","qps")})
                data[str(slots)]["cost_model_delta_mib"]=mib("after")-mib("before")
            self.evidence.check(len(plans)==1 and len({(a["queries"],a["commits"]) for a in data.values()})==1,
                  "pressure inputs diverge")
            return dict(plan_sha256=plans.pop(),historical_runs=data,isolated_policy_effect=None)

        def baseline(self):
            arms={}
            for run,labels in [("handoff1",["A1","B1","B2","A2"]),("dayrepair1",["day"])]:
                for n,label in enumerate(labels,1):
                    t=ARCHIVE/run/"trial"
                    d=t/f"guard{n}_target"
                    data=self.rows(d/"summary.csv")
                    a,=[r for r in data if r["group"]=="all"]
                    self.evidence.check(int(a["valid_queries"])==int(a["planned_queries"]) and int(a["failures"])==0,
                          "incomplete trial")
                    tenants=[r for r in data if r["group"].startswith("tenant/") and int(r["valid_queries"])]
                    self.evidence.check(sum(int(r["valid_queries"]) for r in tenants)==int(a["valid_queries"]),"tenant census")
                    def total(which):
                        return self.read(d/(which+".json"))["/memt/stats"]["tenant_resources"]["totals"]["migrations"]
                    after=total("after")
                    before=total("before")
                    self.evidence.check(after>=before,"migration counter reset")
                    arms[label]=dict(queries=int(a["valid_queries"]),tenants=len(tenants),migrations=after-before,
                         plan=self.digest(d/"plan.jsonl"),worst_tenant_p99_ms=max(float(r["ttft_p99_ms"]) for r in tenants),
                         **{k:float(a[k]) for k in ("ttft_p99_ms","arrival_ttft_p99_ms","maxgap_p99_ms",
                              "completion_p99_ms","commit_p99_ms","valid_queries_per_s")})
            return arms

        def main(self):
            import argparse
            parser=argparse.ArgumentParser(description=__doc__)
            parser.add_argument("--batch", type=Path, help="verify a single P0 worker receipt without replaying historical arms")
            parser.add_argument("--m7", type=Path, help="inspect M7 same-decision receipts against worker decisions")
            args=parser.parse_args()
            if args.m7 is not None:
                print(json.dumps(self.m7_inspect(args.m7.resolve()),indent=2,allow_nan=False))
                return
            if args.batch is not None:
                print(json.dumps(self.inspect_batch(args.batch),indent=2,allow_nan=False))
                return
            receipts=self.evidence.evidence_evaluate(ARCHIVE)
            tx={k:x["lifecycle"] for k,x in receipts.items()}
            p2={}
            for run,labels in [("handoff1",["A1","B1","B2","A2"]),("dayrepair1",["day"])]:
                for i,k in enumerate(labels,1):
                    p2[k]=self.inspect_batch(ARCHIVE/run/"trial"/f"guard{i}_target.batch.json")
            opportunity=EVIDENCE/"opportunities.csv"
            strict=self.ledger.historical_diagnostics(opportunity)
            comparison=self.choice.replay(ARCHIVE,opportunity)
            self.evidence.check(all(comparison[k]["observed"]==n for k,n in strict["by_run"].items()),"ledger census")
            print(json.dumps(dict(p2=dict(archive=tx,worker=p2),p3=self.local_windows(),p4=self.pressure(),
                p5=dict(ledger=strict,replay=comparison),p6=dict(baseline=self.baseline(),paired_candidate=None)),
                indent=2,allow_nan=False,default=lambda x:float(x)))

        def shape_stats(self, errors):
            if not errors:
                return None
            return dict(n=len(errors), mae_ms=round(mean(map(abs, errors)), 4),
                        under95_ms=round(sorted(max(0., x) for x in errors)[ceil(.95*len(errors))-1], 4))

        def shape_key(self, role, tokens):
            require(role in ("Q","C") and type(tokens) is int and tokens > 0, "invalid singleton")
            return role, tokens.bit_length()

        def shape_compare(self, rows):
            # Both arms use only training-period completed physical singletons.
            # One observation per batch, identical target, sample floor and fallback.
            history, by_role = defaultdict(list), defaultdict(list)
            for x in rows:
                if x["period"] == "train":
                    history[self.shape_key(x["role"],x["actual"])].append(x["y"])
                    by_role[x["role"]].append(x["y"])
            result = {}
            for role in ("Q","C"):
                test = [r for r in rows if r["period"]=="test" and r["role"]==role]
                train = by_role[role]
                errors = defaultdict(list)
                hits = Counter()
                for x in test:
                    if not train:
                        continue
                    fallback = median(train)
                    for name in ("full","preview"):
                        data = history.get(self.shape_key(role,x[name]),())
                        hits[name] += len(data)>=3
                        pred = median(data) if len(data)>=3 else fallback
                        errors[name].append(x["y"]-pred)
                    errors["role"].append(x["y"]-fallback)
                    errors["archived"].append(x["y"]-x["quote"])
                metrics = {k:self.shape_stats(v) for k,v in errors.items()}
                status = "insufficient"
                if min(len(train),len(test))>=20:
                    p = metrics["preview"]
                    status = "pass" if all(p["mae_ms"]<metrics[k]["mae_ms"]
                        and p["under95_ms"]<=metrics[k]["under95_ms"]
                        for k in ("full","role","archived")) else "fail"
                result[role] = dict(train=len(train),test=len(test),hits=dict(hits),metrics=metrics,status=status)
            return result

        def shape_audit(self, t, label):
            bins,counts,spans=self.window.frame(t,label,False)
            path=t/(label+".batch.json")
            z=rd(path)
            batch={e[0]:e[5] for e in z["window274"]["batch"]}
            span={e["seq"]:e for e in spans}
            require(len(span)==len(spans),"duplicate decision")
            rows=[]
            tally=Counter()
            for r in bins["occupation"]:
                if r["kind"]=="D":
                    continue
                receipt=span[r["seq"]]
                require(receipt["batch"]==r["i"],"dispatch mismatch")
                members=batch[r["i"]]
                if len(members)!=1 or r["kind"] not in ("Q","C") or r["x"][2]:
                    tally["non_singleton"]+=1
                    continue
                x=dict(zip(FEATURES,r["x"],strict=True))
                role=r["kind"]
                full=x["prompt"] if role=="Q" else x["write_remaining"]
                preview=x["proposed"]
                actual=members[0][4]-members[0][3]
                require(members[0][1]==role and receipt["actual_known_members"]==actual
                        and receipt["final"]==actual and receipt["preview"]==preview, "work mismatch")
                require(isfinite(r["y"]) and r["y"]>=0 and isfinite(r["raw"]) and r["raw"]>=0,
                        "invalid time")
                tally[role+"_single"]+=1
                tally[role+"_full_mismatch"]+=self.shape_key(role,full)!=self.shape_key(role,actual)
                tally[role+"_preview_mismatch"]+=self.shape_key(role,preview)!=self.shape_key(role,actual)
                tally[role+"_preview_exact"]+=preview==actual
                tally[r["period"]]+=1
                rows.append(dict(period=r["period"],role=role,full=full,preview=preview,
                                 actual=actual,y=r["y"],quote=r["raw"]))
            require(len(rows)+tally["non_singleton"]==counts["quoted_extend"],"missing dispatch")
            require(len({r["i"] for r in bins["occupation"]})==len(bins["occupation"]),"duplicate batch")
            early=[r["end"] for r in bins["occupation"] if r["period"]=="train"]
            late=[r["now"] for r in bins["occupation"] if r["period"]=="test"]
            require(early and late and max(early)<min(late),"overlapping periods")
            return dict(source=sha256(path.read_bytes()).hexdigest(),counts=dict(tally),
                        quoted_extend=counts["quoted_extend"],unquoted_continuation=counts.get("unquoted_continuation",0),
                        comparison=self.shape_compare(rows))

        def shape_main(self):
            t=HOME/"memledger_lab/results/tail/handoff1/trial"
            result={k:self.shape_audit(t,f"guard{i}_target") for i,k in enumerate(("A1","B1","B2","A2"),1)}
            print(json.dumps(result,indent=2,allow_nan=False))

        def verify_lifecycle(self, capture):
            """Match each retired published slot to its exact generation, never to a fence."""
            if capture is None:
                return {"status":"unknown","reason":"no_worker_capture","slot_release_verified":None}
            self.evidence.check(capture.get("capture_intact") is True and capture.get("run_id")
                  and capture.get("worker") is not None and capture.get("domain")
                  and capture.get("dropped") and not any(capture["dropped"].values()), "incomplete capture")
            pending, returned, promoted, aborts = set(), set(), set(), set()
            net = Counter()
            writes, handoffs, requests = {}, {}, {}
            seen = set()
            counts = Counter()
            previous = -1
            for index, row in enumerate(capture["lifecycle"], 1):
                self.evidence.check(row["run_id"]==capture["run_id"] and row["event_id"]==index
                      and row["timestamp_ns"]>=previous,"event gap or clock reversal")
                previous = row["timestamp_ns"]
                kind = row["kind"]
                counts[kind] += 1
                if kind not in ("promote","return_slot","abort_return","write","rewind","handoff","unpin"):
                    continue
                scope = row["session"], row["instance"]
                self.evidence.check(all(x is not None and x!="" for x in scope),"missing session instance")
                def identity(prefix=""):
                    slot, generation = row[prefix+"slot"],row[prefix+"generation"]
                    self.evidence.check(type(slot) is int and slot>=0 and type(generation) is int and generation>=0,
                          "invalid slot identity")
                    return (*scope,slot,generation)
                handle = identity()
                tx = (*scope,row.get("transaction"))
                if kind in ("promote","abort_return","handoff","write"):
                    self.evidence.check(tx[-1] not in ("",None),"missing transaction")
                    self.evidence.check(tx not in seen,"transaction already ended")
                if kind=="promote":
                    old = identity("old_")
                    self.evidence.check(old != handle and old not in pending|returned|aborts and handle not in promoted|aborts|returned,
                          "invalid or repeated promotion")
                    seen.add(tx)
                    promoted.add(handle)
                    pending.add(old)
                    if tx in handoffs:
                        owner, length = handoffs[tx]
                        self.evidence.check(owner==handle,"candidate changed")
                        self.evidence.check(net[tx,handle]==length,
                              "net merged work mismatch")
                        counts["merged_verified"]+=1
                elif kind=="return_slot":
                    self.evidence.check(handle in pending,"return without exact promotion")
                    pending.remove(handle)
                    returned.add(handle)
                elif kind=="abort_return":
                    self.evidence.check(handle not in promoted|pending|returned|aborts,"invalid candidate return")
                    aborts.add(handle)
                    seen.add(tx)
                elif kind=="handoff":
                    self.evidence.check(tx not in handoffs and type(row["tokens"]) is int and row["tokens"]>=0,
                          "ambiguous handoff")
                    handoffs[tx]=handle,row["tokens"]
                elif kind in ("write","rewind"):
                    rid = (*scope,row["rid"],handle)
                    if kind=="write":
                        self.evidence.check(requests.setdefault(rid,(tx,handle))==(tx,handle),"writer changed")
                        self.evidence.check(row["start"]==writes.get(rid,0) and row["end"]>row["start"],"write gap")
                        net[tx,handle]+=row["end"]-row["start"]
                        writes[rid]=row["end"]
                    else:
                        self.evidence.check(row["previous_end"]==writes.get(rid,0),"rewind mismatch")
                        if rid in writes:
                            net[requests[rid]]-=writes[rid]
                            writes[rid]=0
            unresolved = (set(handoffs)|{v[0] for v in requests.values()})-seen
            verified = (True if promoted and not pending else None)
            return dict(status="matched" if verified and not unresolved else "unknown",
                        slot_release_verified=verified,promotions=len(promoted),returned=len(returned),
                        pending=len(pending),unresolved_transactions=len(unresolved),aborted=len(aborts),
                        net_written_tokens=sum(writes.values()),events=dict(counts))

        def verify_decisions(self, capture):
            """Check accounting boundaries; never infer first progress or alternative feasibility."""
            if capture is None:
                return {"status":"unknown","reason":"no_worker_capture"}
            self.evidence.check(capture.get("capture_intact") is True and capture.get("dropped")
                  and not any(capture["dropped"].values()),"incomplete capture")
            plans, proposals, submitted, outcomes, linked = {}, {}, set(), {}, set()
            batches, closed = set(),set()
            work, accepted_work, dispatched_work = {}, {}, {}
            priced = orders = visible_heads = 0
            visible=observed=0
            for row in capture["decision"]:
                self.evidence.check(row["run_id"]==capture["run_id"],"mixed run")
                kind=row["kind"]
                if kind=="admission":
                    # Capacity-wait metadata attached at prepare; not a scheduling scan.
                    self.evidence.check(isinstance(row.get("waited_ms"),(int,float)) and
                          isinstance(row.get("action"),str),"invalid admission trace")
                    continue
                if kind=="dispatch":
                    bid=row["batch_id"]
                    self.evidence.check(bid is not None and bid not in batches,"duplicate batch")
                    batches.add(bid)
                    lengths=row.get("extend_lens")
                    self.evidence.check(lengths is None or len(lengths)==len(row["members"]), "dispatch length census drift")
                    for i,(rid,d) in enumerate(row["members"]):
                        if d is None:
                            continue
                        self.evidence.check(not row["decode"] and outcomes.get(d) is True and proposals[d]==rid
                              and d not in linked,"invalid dispatch link")
                        linked.add(d)
                        dispatched_work[d]=lengths[i] if lengths is not None else None
                    continue
                d=row["decision_id"]
                if kind=="decision":
                    self.evidence.check(d not in plans,"duplicate decision")
                    if not row["prefix"] and len({x[0] for x in row["heads"]})>1:
                        visible+=1
                        snapshot=row.get("pre_match")
                        if snapshot is not None:
                            self.evidence.check(snapshot["phase"]=="before_select_before_match" and
                                  [(x["tenant"],x["rid"]) for x in snapshot["candidates"]]==
                                  [(x[0],x[1]) for x in row["heads"]],"candidate identity mismatch")
                            observed+=1
                    plans[d]=row
                    continue
                self.evidence.check(d in plans,"missing scan")
                if kind=="proposal":
                    self.evidence.check(d not in proposals and (row["rid"] is None or
                          any(h[1]==row["rid"] for h in plans[d]["heads"])),"invalid proposal")
                    proposals[d]=row["rid"]
                    quote=row.get("tail")
                    if quote is not None:
                        self.evidence.check(quote["visible"]==len(plans[d]["heads"]), "tail head census drift")
                        self.evidence.check((quote["priced_heads"],quote["scored_orders"]) in ((0,0),(1,1),(1,2)),
                              "invalid tail comparison count")
                        if quote["scored_orders"]==2:
                            self.evidence.check(not plans[d]["prefix"] and plans[d]["allow_decode"] and plans[d]["active"],
                                  "locked or inactive order comparison")
                        amount=quote["member_tokens"]
                        self.evidence.check(amount is None or type(amount) is int and amount>0, "invalid first span")
                        work[d]=amount
                        priced+=quote["priced_heads"]
                        orders+=quote["scored_orders"]
                        visible_heads+=quote["visible"]
                else:
                    self.evidence.check(d in proposals and proposals[d] is not None and proposals[d]==row["rid"],
                          "mismatched request")
                    if kind=="submitted":
                        self.evidence.check(d not in submitted|closed,"duplicate submission")
                        submitted.add(d)
                    elif kind=="not_submitted":
                        self.evidence.check(d not in submitted|closed,"duplicate closure")
                        closed.add(d)
                    elif kind in ("native_result","native_error"):
                        self.evidence.check(d in submitted and d not in outcomes,"result without unique submission")
                        self.evidence.check((kind=="native_error" and row["accepted"] is None) or
                              (kind=="native_result" and type(row["accepted"]) is bool),"invalid result")
                        outcomes[d]=row["accepted"]
                        if row["accepted"]:
                            accepted_work[d]=row.get("accepted_extend_tokens")
                    else:
                        self.evidence.check(kind in ("before_match","capacity"),"unknown decision event")
            self.evidence.check(set(plans)==set(proposals) and submitted==set(outcomes) and
                  {d for d,r in proposals.items() if r is not None}==submitted|closed,"unclosed decisions")
            accepted=sum(x is True for x in outcomes.values())
            errors=sum(x is None for x in outcomes.values())
            native=[d for d in linked if type(accepted_work[d]) is int and accepted_work[d]>0 and
                    type(dispatched_work[d]) is int and dispatched_work[d]>0]
            measured=[d for d in native if work.get(d) is not None]
            exact=sum(work[d]==accepted_work[d]==dispatched_work[d] for d in measured)
            window=dict(quoted_scans=len(work),visible_heads=visible_heads,priced_heads=priced,
                        admission_to_dispatch_checked=len(native),
                        admission_to_dispatch_drift=sum(accepted_work[d]!=dispatched_work[d] for d in native),
                        scored_orders=orders,comparable=len(measured),exact=exact,
                        mismatches=len(measured)-exact,unknown=len(linked)-len(measured),
                        exact_rate=exact/len(measured) if measured else None)
            return dict(window=window,visible_competitions=visible,pre_match_snapshots=observed,
                        missing_pre_match=visible-observed,decisions=len(plans),submitted=len(submitted),accepted=accepted,errors=errors,
                        rejected=len(submitted)-accepted-errors,not_submitted=len(closed),
                        linked=len(linked),unlinked=accepted-len(linked),batches=len(batches),
                        acceptance_rate=accepted/len(submitted) if submitted and not errors else None,
                        strict_opportunity_rate=None,user_benefit_rate=None)

        def strict_feasibility(self, capture):
            """Report cross-tenant L1 screens separately from proven native alternatives.

            A single observed order does not certify the other order. Missing snapshots
            stay in the denominator. Never infer native feasibility from L1 alone.
            """
            from sglang.srt.memory.resource.admission import assess_snapshot
            self.evidence.check(capture.get("capture_intact") is True
                                and not any((capture.get("dropped") or {}).values()), "incomplete capture")
            plans, proposals, submitted, outcomes, live_capacity = {}, {}, set(), {}, {}
            for row in capture.get("decision", []):
                kind, d = row.get("kind"), row.get("decision_id")
                self.evidence.check(row.get("run_id", capture["run_id"]) == capture["run_id"], "mixed run")
                if kind == "decision":
                    self.evidence.check(d is not None and d not in plans, "duplicate decision")
                    plans[d] = row
                elif kind == "proposal":
                    self.evidence.check(d in plans and d not in proposals, "invalid proposal")
                    proposals[d] = row["rid"]
                elif kind == "submitted":
                    submitted.add(d)
                elif kind in ("native_result", "native_error"):
                    outcomes[d] = row["accepted"]
                elif kind == "capacity":
                    live_capacity[d] = row
            visible = observed = 0
            for row in plans.values():
                if not row["prefix"] and len({x[0] for x in row["heads"]}) > 1:
                    visible += 1
                    if row.get("pre_match") is not None:
                        observed += 1
            status = Counter()
            blocked, unknown, chosen = Counter(), Counter(), Counter()
            denominator = screened = any_candidate = unproven = no_choice = 0
            accepted_chosen = accepted_with_alternative = 0
            live_checked = live_matched = 0
            live_mismatch = []
            for d, row in plans.items():
                if row["prefix"] or len({x[0] for x in row["heads"]}) < 2:
                    continue
                self.evidence.check(d in proposals, "missing proposal")
                chosen_rid = proposals[d]
                if chosen_rid is None:
                    no_choice += 1
                else:
                    self.evidence.check(sum(x[1] == chosen_rid for x in row["heads"]) == 1,
                                        "chosen request not unique")
                    denominator += 1
                snapshot = row.get("pre_match")
                if snapshot is None:
                    unproven += int(chosen_rid is not None)
                    continue
                self.evidence.check(snapshot["phase"] == "before_select_before_match" and
                      [(x["tenant"], x["rid"]) for x in snapshot["candidates"]] ==
                      [(x[0], x[1]) for x in row["heads"]], "candidate identity mismatch")
                common = snapshot.get("common") or {}
                results = {}
                for cand in snapshot.get("candidates") or []:
                    result = assess_snapshot(common, cand)
                    results[cand["rid"]] = result
                    status[result.status] += 1
                    for name in result.blocked:
                        blocked[name] += 1
                    for name in result.unknown:
                        unknown[name] += 1
                if chosen_rid is None:
                    continue
                chosen_row = next((c for c in snapshot.get("candidates") or []
                                   if c["rid"] == chosen_rid), None)
                self.evidence.check(chosen_row is not None, "chosen candidate missing")
                chosen[results[chosen_rid].status] += 1
                any_fit = other_tenant = possible = False
                for cand in snapshot.get("candidates") or []:
                    if cand["rid"] == chosen_rid:
                        continue
                    got = results[cand["rid"]].status
                    if got == "fits":
                        any_fit = True
                        other_tenant = other_tenant or cand["tenant"] != chosen_row["tenant"]
                    elif got == "unknown" and cand["tenant"] != chosen_row["tenant"]:
                        possible = True
                screened += other_tenant
                any_candidate += any_fit
                if not other_tenant and possible:
                    unproven += 1
                if d in submitted and outcomes.get(d) is True:
                    accepted_chosen += 1
                    accepted_with_alternative += other_tenant
                live = live_capacity.get(d)
                if live is not None and live.get("rid") == chosen_rid:
                    live_checked += 1
                    frozen = results[chosen_rid]
                    if ((live.get("status"), tuple(live.get("unknown") or ()),
                         tuple(live.get("blocked") or ()))
                            == (frozen.status, frozen.unknown, frozen.blocked)):
                        live_matched += 1
                    elif len(live_mismatch) < 5:
                        live_mismatch.append(dict(
                            decision_id=d, snapshot=frozen.status,
                            live=live.get("status"), live_unknown=live.get("unknown"),
                            live_blocked=live.get("blocked")))
            return dict(visible_competitions=visible, pre_match_snapshots=observed,
                        missing_pre_match=visible - observed,
                        decisions_with_choice=denominator,
                        l1_cross_tenant_alternatives=screened,
                        l1_screen_rate=screened / denominator if denominator else None,
                        strict_alternatives=None, strict_opportunity_rate=None,
                        strict_unknown=denominator, user_benefit_rate=None,
                        any_candidate_alternatives=any_candidate,
                        any_candidate_rate=any_candidate / denominator if denominator else None,
                        unproven_possible=unproven, no_choice_decisions=no_choice,
                        candidate_statuses=dict(status), blocked_reasons=dict(blocked),
                        unknown_reasons=dict(unknown), chosen_statuses=dict(chosen),
                        accepted_chosen=accepted_chosen,
                        accepted_chosen_with_l1_alternative=accepted_with_alternative,
                        live_capacity_checked=live_checked,
                        live_capacity_matches=live_matched,
                        live_capacity_mismatches=live_mismatch)

        def compare_choice(self, search, batch):
            _, now, _, _, selected, heads, chosen = search
            if selected or chosen is None or chosen not in {h[0] for h in heads}:
                raise ValueError("not an empty-prefix extension nomination")
            if chosen not in {member[0] for member in batch[5] if member[1] != "D"}:
                raise ValueError("nominated head missing from physical extension")
            if not heads or any(h[2] is None or h[2] > now for h in heads):
                raise ValueError("unusable arrival clock")
            earliest = min(h[2] for h in heads)
            oldest = [h[0] for h in heads if h[2] == earliest]
            # The archive lacks the service tie-break key. Never invent a winner.
            return dict(native_age=chosen, wait_only=oldest[0] if len(oldest)==1 else None,
                        opportunity_debt=None, joint=None,
                        missing=("independent_feasibility", "verified_ledger", "migration_evidence"))

        def replay(self, archive, evidence):
            arms = {"day":1, "A1":1, "B1":2, "B2":3, "A2":4}
            groups = {}
            with Path(evidence).open(encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    groups.setdefault((row["run"], row["arm"]), []).append(row)
            results = {}
            seen = set()
            for (run, arm), rows in groups.items():
                if run not in ("handoff1", "dayrepair1") or (run == "dayrepair1") != (arm == "day"):
                    raise ValueError("unexpected archive")
                path = Path(archive)/run/"trial"/f"guard{arms[arm]}_target.batch.json"
                with path.open() as stream:
                    log = json.load(stream)["window274"]
                if log["schema"] != 1 or log["errors"] or log["overflow"]:
                    raise ValueError("incomplete archive")
                scans = {x[0]: x for x in log["search"]}
                batches = {x[0]: x for x in log["batch"]}
                if len(scans) != len(log["search"]) or len(batches) != len(log["batch"]):
                    raise ValueError("duplicate archive identity")
                for row in rows:
                    key = run, arm, int(row["batch"])
                    if key in seen:
                        raise ValueError("duplicate competition batch")
                    seen.add(key)
                    votes = self.compare_choice(scans[int(row["search"])], batches[key[-1]])
                    for group in (run, row["classification"]):
                        c = results.setdefault(group, Counter())
                        c["observed"] += 1
                        c["wait_unknown" if votes["wait_only"] is None else
                          "wait_same" if votes["wait_only"] == votes["native_age"] else "wait_changed"] += 1
                        c["debt_unknown"] += int(votes["opportunity_debt"] is None)
                        c["joint_unknown"] += int(votes["joint"] is None)
                del scans, batches, log
            return results

        def m7_score(pairs):
            sample = [(x, y) for x, y in pairs if type(x) is int and type(y) is int]
            errors = [abs(x - y) for x, y in sample]
            return dict(total=len(pairs), measured=len(sample), unknown=len(pairs)-len(sample),
                        exact=errors.count(0), false_zero=sum(x == 0 and y > 0 for x, y in sample),
                        absolute_error_tokens=sum(errors) if errors else None,
                        mae_tokens=sum(errors) / len(errors) if errors else None,
                        max_error_tokens=max(errors, default=None))

        def m7_compare(self, capture):
            receipt = self.verify_decisions(capture)
            screening = self.strict_feasibility(capture)
            rows = defaultdict(dict)
            first = {}
            progress = {}
            for event in capture["decision"]:
                kind = event["kind"]
                if kind == "dispatch" and not event["decode"]:
                    for j, (rid, d) in enumerate(event["members"]):
                        if d is None:
                            continue
                        lens = event.get("extend_lens")
                        progress[d] = dict(batch=event["batch_id"], ns=event["timestamp_ns"],
                                           span=lens[j] if lens else None, rid=rid)
                        first.setdefault(rid, progress[d])
                elif event.get("decision_id") is not None:
                    d = event["decision_id"]
                    if kind in rows[d]:
                        raise ValueError(f"duplicate {kind} event in decision {d}")
                    rows[d][kind] = event
            compared, split, refusals = [], [], []
            same = unresolved = snapshots = raw_zero = preview_unknown = 0
            same_with_choice = submitted_choices = accepted_choices = 0
            preview_sources = Counter()
            for d, entry in rows.items():
                plan = entry["decision"]
                submit = entry.get("submitted", {})
                outcome = entry.get("native_result", {})
                capacity = entry.get("capacity", {})
                details = capacity.get("resources") or {}
                if outcome.get("accepted") is False:
                    refusals.append(dict(decision_id=d, after_match=capacity.get("status"),
                                         native=outcome["result"], busy=submit.get("continuation_busy"),
                                         remaining=submit.get("matched_remaining"),
                                         limit=submit.get("effective_limit"),
                                         conflict=outcome.get("continuation_conflict")))
                if plan["prefix"] or len({h[0] for h in plan["heads"]}) < 2:
                    continue
                chosen = entry["proposal"]["rid"]
                submitted_choices += int(bool(submit))
                accepted_choices += int(outcome.get("accepted") is True)
                snapshot = plan.get("pre_match") or {}
                candidates = snapshot.get("candidates", [])
                for c in candidates:
                    snapshots += 1
                    raw = c.get("raw_extend_tokens", c.get("extend_tokens"))
                    raw_zero += int(raw == 0 and c["input_tokens"] > 0)
                    preview_sources[c.get("demand_source", "legacy_unverified")] += 1
                    estimate = c.get("extend_tokens") if snapshot.get("schema") == 2 else None
                    preview_unknown += int(estimate is None)
                    if c["rid"] != chosen or not submit:
                        continue
                    linked = progress.get(d, {})
                    compared.append(dict(decision_id=d, tenant=c["tenant"], commit=c["commit"],
                        raw=raw, preview=estimate, actual=submit.get("matched_remaining"),
                        reservation=c.get("native_reservation"), post=details.get("native_reservation"),
                        span=c.get("first_span"), accepted=outcome.get("accepted"),
                        admitted_span=outcome.get("accepted_extend_tokens"), dispatched=linked.get("span")))
                # This describes the original order only, including scans that selected decode.
                group = [first.get(h[1]) for h in plan["heads"]]
                if any(not item or item["ns"] < plan["timestamp_ns"] for item in group):
                    unresolved += 1
                elif len({item["batch"] for item in group}) == 1:
                    same += 1
                    same_with_choice += int(chosen is not None)
                else:
                    times = [item["ns"] for item in group]
                    split.append(dict(decision_id=d, selected=chosen is not None,
                        batches=[item["batch"] for item in group], first_spans=[item["span"] for item in group],
                        input_tokens=[c["input_tokens"] for c in candidates],
                        gap_ms=round((max(times)-min(times))/1e6, 3)))
            if same + len(split) + unresolved != screening["visible_competitions"]:
                raise ValueError("incomplete competition census")
            paired = [c for c in compared if all(type(c[k]) is int for k in ("raw","preview","actual"))]
            accepted = [c for c in compared if c["accepted"] is True]
            return dict(original_order=receipt, screening=screening,
                candidate_rows=dict(total=snapshots, raw_zero_nonempty=raw_zero,
                                    preview_unknown=preview_unknown, sources=dict(preview_sources)),
                chosen=dict(submitted=submitted_choices, accepted=accepted_choices,
                            missing_candidates=submitted_choices-len(compared), paired=len(paired),
                            legacy=self.m7_score([(c["raw"],c["actual"]) for c in paired]),
                            preview=self.m7_score([(c["preview"],c["actual"]) for c in paired]),
                            reservation_consistency=self.m7_score([(c["reservation"],c["post"]) for c in compared]),
                            span_to_dispatch=self.m7_score([(c["span"],c["dispatched"]) for c in accepted]),
                            rows=compared),
                observed_order=dict(same_batch=same, same_with_choice=same_with_choice,
                                    split=split, unresolved=unresolved),
                rejections=refusals, alternative_submissions=0, paired_user_outcomes=0,
                alternative_acceptance_rate=None, user_benefit_rate=None, reorder_enabled=False)

        def m7_inspect(self, root):
            path = root / "receipts.json"
            raw = path.read_bytes()
            capture = json.loads(raw)["p0"]
            if capture["run_id"] != root.name:
                raise ValueError("run ID mismatch")
            metrics = json.loads((root/"run/evaluation.json").read_bytes())
            run = json.loads((root/"run/run.json").read_bytes())
            if not run["complete"] or run["failures"] or metrics["data"]["status"] != "verified":
                raise ValueError("unverified workload")
            if metrics["data"]["plan_sha256"] != sha256((root/"run/plan.jsonl").read_bytes()).hexdigest():
                raise ValueError("workload changed")
            return dict(run_id=root.name, receipts_sha256=sha256(raw).hexdigest(),
                        data=metrics["data"], objective=metrics["model"]["objective"],
                        thresholds=metrics["model"]["thresholds"], resources=metrics["model"]["resources"],
                        observed=metrics["evaluation"]["observed"],
                        worst_tenant_ttft_p99_ms=metrics["evaluation"]["worst_tenant_ttft_p99_ms"],
                        lifecycle=self.verify_lifecycle(capture), **self.compare(capture))

        def settle(self, *, run, domain, batch_id, eligible, progressed,
                   verified, extension=True):
            if not extension:
                return False
            if not run or not domain or batch_id is None or batch_id == "":
                raise ValueError("missing physical batch identity")
            key = (run, domain, batch_id)
            if verified is not True:
                if key not in self.settled:
                    self.unknown.add(key)
                return False
            e, p = frozenset(eligible), frozenset(progressed)
            if len(e) < 2 or not p <= e or not all(e):
                raise ValueError("inconsistent competition evidence")
            if key in self.settled:
                if self.settled[key] != (e, p):
                    raise ValueError("conflicting receipts for a settled batch")
                return False
            self.unknown.discard(key)
            self.settled[key] = (e, p)
            share = Fraction(len(p), len(e))
            for tenant in e:
                self.reference[tenant] += share
                self.actual[tenant] += int(tenant in p)
            return True

        def debt(self, tenant):
            return self.reference[tenant] - self.actual[tenant]

        def summary(self):
            ratios = {i: self.actual[i] / ref for i, ref in self.reference.items() if ref > 0}
            denom = len(ratios) * sum(v*v for v in ratios.values())
            return dict(batches=len(self.settled), unknown=len(self.unknown),
                        tenants=len(ratios), zero_progress=sum(v == 0 for v in ratios.values()),
                        worst=min(ratios.values(), default=None),
                        jain=sum(ratios.values())**2 / denom if denom else None,
                        residual=sum(self.debt(i) for i in self.reference))

        def historical_diagnostics(self, path):
            """Old CSV lacks pre-selection feasibility. Report visible counts only."""
            counts, visible = Counter(), Counter()
            strict = type(self).__new__(type(self))
            strict._reset_ledger()
            seen = {}
            with open(path, encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    key = (row["run"], row["arm"], row["batch"])
                    if not all(key):
                        raise ValueError("missing archive identity")
                    tenants = frozenset(filter(None, row["tenants"].split(",")))
                    winners = frozenset(filter(None, row["progress"].split(",")))
                    evidence = (tenants, winners, row["classification"])
                    if key in seen:
                        if seen[key] != evidence:
                            raise ValueError("conflicting archive rows")
                        continue
                    seen[key] = evidence
                    counts[row["run"]] += 1
                    strict.settle(run=key[0], domain=key[1], batch_id=key[2],
                                  eligible=tenants, progressed=winners, verified=False)
                    if row["classification"] == "one_lane_unverified":
                        for i in tenants:
                            visible[i] += int(i in winners)
            return dict(by_run=dict(counts), single_position=sum(r[2] == "one_lane_unverified"
                        for r in seen.values()), visible_tenants=len(visible),
                        visible_zero=sum(n == 0 for n in visible.values()), strict=strict.summary())

PhaseAudit = Tail.PhaseAudit
ExecutionWindow = Tail().policy_type()

if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="phase":
        sys.argv=[sys.argv[0],*sys.argv[2:]]
        PhaseAudit().main()
    else:
        Tail().main()
