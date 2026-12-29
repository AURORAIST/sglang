"""Fail-closed evidence pipeline. No online writes, model launch or synthetic workload."""
import argparse
from collections import Counter
import csv, datetime, fcntl, json, os, subprocess, sys
from pathlib import Path

from real273 import Real273
ROOT = Real273.ROOT
LAB = Real273.LAB
WILD = Real273.WILD
OUT = Real273.OUT
EXPERIMENTS = Real273.EXPERIMENTS
TARGET = Real273.TARGET
PIN = Real273.PIN
CORPUS = Real273.CORPUS
PLAN = Real273.PLAN
audit_wild = Real273.audit_wild
rd = Real273.rd
sha = Real273.sha
save = Real273.save
records = Real273.records
require = Real273.require
halves = Real273.halves
from route273 import Route273
routes = Route273.audit
owner = Route273.owner
DAY_PLAN = Route273.DAY_PLAN
from ledger265 import Ledger265
loc = Ledger265.loc
MODES = Ledger265.MODES
fetch = Ledger265.fetch
ident = Ledger265.ident
by = Ledger265.by
from fair265 import Fair265
ARMS = Fair265.ARMS
tab = Fair265.tab
from extract_receipts272 import ExtractReceipts272
extract_trial = ExtractReceipts272.extract_trial
from windows273 import Windows273
windows = Windows273.run
BASE = Windows273.PLAN
MIXED = Windows273.CORPUS
CACHE = Windows273.CACHE

SPEC=ROOT/'docs/research/272-spec-goals'
DEFAULT=ROOT.parent/'dataset/mixed_trace_15k'
HERE=Path(__file__).resolve().parent
COUNTS=dict(batch_phase=20675,profile_observation=2431,transaction_begin=256,transaction_publish=256,
            fence=656,retire=656,notification_wait=23)


class RunSpec272:
    ExtractReceipts272 = ExtractReceipts272
    Fair265 = Fair265
    Ledger265 = Ledger265
    Real273 = Real273
    Route273 = Route273
    Windows273 = Windows273
    ARMS = ARMS
    BASE = BASE
    CACHE = CACHE
    CORPUS = CORPUS
    COUNTS = COUNTS
    Counter = Counter
    DAY_PLAN = DAY_PLAN
    DEFAULT = DEFAULT
    EXPERIMENTS = EXPERIMENTS
    HERE = HERE
    LAB = LAB
    MIXED = MIXED
    MODES = MODES
    OUT = OUT
    PIN = PIN
    PLAN = PLAN
    Path = Path
    ROOT = ROOT
    SPEC = SPEC
    TARGET = TARGET
    WILD = WILD
    argparse = argparse
    audit_wild = audit_wild
    by = by
    csv = csv
    datetime = datetime
    extract_trial = extract_trial
    fcntl = fcntl
    fetch = fetch
    halves = halves
    ident = ident
    json = json
    loc = loc
    os = os
    owner = owner
    rd = rd
    records = records
    require = require
    routes = routes
    save = save
    sha = sha
    subprocess = subprocess
    sys = sys
    tab = tab
    windows = windows

    @staticmethod
    def verify_manifest(path,external,required):
        RunSpec272.require(RunSpec272.sha(path/'manifest.json')==external,'manifest digest')
        doc=RunSpec272.rd(path/'manifest.json')
        RunSpec272.require(bool(required) and doc['hashes']==required,'file list, hash mismatch or empty manifest')
        for name,value in required.items():
            RunSpec272.require(RunSpec272.Path(name).name==name and RunSpec272.sha(path/name)==value,'pinned input drift: '+name)
        return doc



    @staticmethod
    def inputs(dataset,s,pins):
        RunSpec272.require(__debug__ and s['version']==3 and RunSpec272.Path(s['repository']).resolve()==RunSpec272.ROOT,'repository or version')
        cfg=s['dataset'];wild=s['wildchat']
        RunSpec272.require(dataset.resolve()==RunSpec272.Path(cfg['path']).resolve()==RunSpec272.DEFAULT.resolve(),'unexpected dataset')
        RunSpec272.require(set(cfg['hashes'])=={'corpus.jsonl','quality.jsonl','probe.json'} and
                cfg['hashes']['corpus.jsonl']==RunSpec272.MIXED and pins['hashes']==cfg['hashes'],'mixed input scope')
        x=RunSpec272.verify_manifest(dataset,cfg['manifest_sha256'],cfg['hashes'])
        RunSpec272.require(x['count']==cfg['expected_count']==15000 and x['parameters']['cases']==cfg['expected_cases']==160
                and sorted(x['sources'])==sorted(cfg['expected_sources']),'mixed metadata')
        RunSpec272.require(sum(1 for _ in (dataset/'corpus.jsonl').open())==15000 and
                sum(1 for _ in (dataset/'quality.jsonl').open())==160,'mixed row count')
        RunSpec272.require((RunSpec272.ROOT/wild['path']).resolve()==RunSpec272.WILD and wild['corpus_sha256']==RunSpec272.CORPUS and
                wild['plan_sha256']==RunSpec272.PIN==RunSpec272.sha(RunSpec272.PLAN/'plan.jsonl'),'wildchat identity')
        w=RunSpec272.verify_manifest(RunSpec272.WILD,wild['manifest_sha256'],{'corpus.jsonl':RunSpec272.CORPUS})
        RunSpec272.require(w['parameters']['count']==wild['sessions']==204 and s['baseline']['plan_sha256']==RunSpec272.BASE and
                cfg['day_plan_sha256']==RunSpec272.DAY_PLAN,'archive plans')
        RunSpec272.require(s['planner_contract']==dict(objective='slack_fit',slo_profile='fixed',ttft_base_ms=120,gap_ms=55,
                require_shared_guard=True,require_dispatch_delta=True),'unexpected policy contract')
        RunSpec272.require((s['baseline']['commit_tile'],s['baseline']['global_chunked_prefill'])==(128,-1),'chunk contract drift')
        res={v['id'] for v in s['resources']}
        RunSpec272.require({'resident_pool','candidate_pool','host_pool','execution_window','continuation_slot'}<=res and
                len(res)==len(s['resources']) and len(s['actions'])>=8 and all(v['requires_receipt'] and
                set(v['reads']+v['writes'])<=res for v in s['actions']),'resource/action mismatch')
        for name in ('SPEC.md','ADR-0001-unified-execution-window.md','AUTOMATION.md'):
            RunSpec272.require((RunSpec272.SPEC/name).stat().st_size>100,'incomplete spec '+name)
        RunSpec272.require((RunSpec272.ROOT/'CONTEXT.md').stat().st_size>100,'missing domain context')
        return dict(mixed=x['count'],wildchat=wild['sessions'],spec_sha256=RunSpec272.sha(RunSpec272.SPEC/'spec.json'),
                    pin_sha256=RunSpec272.sha(RunSpec272.SPEC/'archive_pins.json'))



    @staticmethod
    def raw_baseline(s,pins,refresh):
        d,o=RunSpec272.loc('268')
        RunSpec272.require(RunSpec272.sha(d/'config.json')==pins['wakeup268']['cfg'] and
                RunSpec272.sha(RunSpec272.LAB/'results/chunk271e/trial/config.json')==pins['chunk271e']['cfg'],'launch config changed')
        expected=s['baseline']['dual_pass']
        RunSpec272.require(expected==dict(zip(RunSpec272.ARMS,(44,48,49,49))) and s['baseline']['arms']==list(RunSpec272.ARMS),'baseline drift')
        ref=RunSpec272.tab(o,'metrics');RunSpec272.require(len(ref)==4 and {r['arm'] for r in ref}==set(RunSpec272.ARMS),'arm summary')
        outcomes={};keys=None
        for arm,m in zip(RunSpec272.ARMS,RunSpec272.MODES,strict=True):
            filenames={'events.jsonl','run.json','before.json','after.json','plan.jsonl'}
            RunSpec272.require(set(pins[arm])==filenames|{m+'.'+tag+'.json' for tag in ('batch','client','retire','fences','notice')},
                    'archive file set '+arm)
            for file,h in pins[arm].items():RunSpec272.require(RunSpec272.sha((d/m if file in filenames else d)/file)==h,'archive drift: '+file)
            queries=list(RunSpec272.by(RunSpec272.fetch(d/m)).values());ids={(RunSpec272.ident(r),r['tenant'],r['weight'],r['at_ms']) for r in queries}
            RunSpec272.require(len(ids)==len(queries)==164 and len({r['tenant'] for r in queries})==40 and
                    (keys is None or keys==ids),'query identity/weight/arrival mismatch')
            keys=ids
            n=sum(all(RunSpec272.halves(r)) for r in queries)
            reference=next(t for t in ref if t['arm']==arm)
            RunSpec272.require(n==expected[arm]==int(reference['joint120']) and int(reference['n'])==164,'strict results')
            outcomes[arm]=n
        rows=[];r=RunSpec272.extract_trial(d,rows)
        RunSpec272.require(r['counts']==RunSpec272.COUNTS and r['events']==len(rows)==sum(RunSpec272.COUNTS.values()),'receipt coverage')
        RunSpec272.require(all(x['event_type']=='profile_observation' or 0<int(x['start_ns'])<=int(x['end_ns']) for x in rows),
                'invalid receipt times')
        if refresh:
            RunSpec272.subprocess.run([RunSpec272.sys.executable,str(RunSpec272.HERE/'extract_receipts272.py')],check=True,stdout=RunSpec272.subprocess.DEVNULL)
        overlap=RunSpec272.tab(o,'execution_windows')
        hist=dict(pairs=len(overlap),physical_batches=len({(r['arm'],r['idx']) for r in overlap}),
                  query_rounds=len({(r['arm'],r['peer']) for r in overlap}),unique_queries=len({r['peer'] for r in overlap}),
                  covers_budget=sum(r['classify']=='covers_budget' for r in overlap),entire=sum(int(r['entire']) for r in overlap))
        RunSpec272.require(tuple(hist.values())==(294,131,239,70,251,285),'historical overlap denominator')
        return dict(strict=outcomes,physical_receipts=r['events'],long_query_overlaps=hist,causal_saves=None)



    @staticmethod
    def check_archives(pins):
        RunSpec272.require(len(pins['archives'])==25,'wildchat archive scope')
        for label,(ev,run) in pins['archives'].items():
            d=RunSpec272.EXPERIMENTS/('wildchat-merged-'+label)/'arrival'
            RunSpec272.require(RunSpec272.sha(d/'events.jsonl')==ev and RunSpec272.sha(d/'run.json')==run,'wildchat archive changed: '+label)
        w=RunSpec272.audit_wild();r=RunSpec272.routes()
        RunSpec272.require(r['snapshots']['archives']==w['complete']+9,'route coverage')
        return dict(archive_count=w['complete'],excluded=w['excluded'],wildchat=w['target'],day=r['day'],
                    participation=r['snapshots'],native_cpu_calls=r['cpu']['observed_delta'])



    @staticmethod
    def audit(dataset,refresh=False,check_gpu=False,native_cpu=False,stress=False):
        results=[];detail={}
        def step(name,status,summary,evidence=''):
            results.append(dict(gate=name,status=status,summary=summary,evidence=evidence))
        stage='G0'
        try:
            s=RunSpec272.rd(RunSpec272.SPEC/'spec.json');pins=RunSpec272.rd(RunSpec272.SPEC/'archive_pins.json')
            detail['inputs']=RunSpec272.inputs(dataset,s,pins)
            step('G0','pass','两套真实语料、计划、机器规范和资源引用一致','spec.json, archive_pins.json')
            stage='G0.source'
            files=RunSpec272.source_inventory()
            detail['source_inventory']=files
            step(stage,'pass',f"唯一维护目录 overlay 与运行树的 {files['verified_deployed_files']} 个文件及 Python 导入路径已核对。历史代码差异在 G2 单列。",'status.json')
            stage='G1' 
            detail['baseline']=RunSpec272.raw_baseline(s,pins,refresh)
            detail['other']=other=RunSpec272.check_archives(pins)
            step('G1','pass','归档服务基线复现。每轮 164 条，严格通过 44/48/49/49。另核对混合全天及 WildChat。','wildchat.json, mixed_day.json')
            stage='G2'
            v=RunSpec272.windows();t=v['totals']
            RunSpec272.require((t['gaps'],t['decode_batches'],t['denominator_groups'],t['fence_pairs'])==(37236,18244,50,656)
                    and all(a['route']==s['baseline']['route'] for a in v['arms']) and not v['hard_bound'],'window accounting')
            RunSpec272.require([v['stable'][k] for k in ('both','other_gap','other_first','gap_only_long_Q','variable','pass')]==
                    [s['failure_categories'][k] for k in ('persistent_both','other_persistent_gap','other_persistent_first',
                        'only_long_query_overlap','variable','pass')],'failure category drift')
            detail['windows']=dict(totals=t,risk=v['risk']['first_extend'],intervals_sha256=v['raw_table_sha256'])
            step('G2.observed','pass','37,236 个实测输出间隔守恒，分母、严格评分与终态一致。中间词元关联为串行重建。','window_model.json')
            step('route.cpu','pass','核对真实输入后调用 856 次原调度器接口。单队首测试不计入 GPU 对照。','route.json')
            stage='route.gpu'
            from joint_gate280 import JointGate280
            check_joint = JointGate280.run
            RunSpec272.require(s['native_evidence']['pin_sha256']==RunSpec272.sha(RunSpec272.SPEC/'joint_pins.json') and
                    s['native_evidence']['online_enabled'] is False,'joint evidence pins')
            evidence=check_joint();detail['joint_gpu']=evidence
            step('route.gpu','pass','4 轮重复观测与 4 轮确认窗口对照均有联合策略及原生派发回执。旧 34 份归档仍按原有路径单列。','joint_pins.json')
            step('G2.search','pass','4 轮重复观测的 9,597 次比较覆盖 24,216 个动作。165 次槽冲突和 130 次仅末次交付失约已逐项复核。','../279-unified-boundary/summary.json')
            step('G2.handoff','pass','同一服务内 ABBA 的达标数为 '+str(evidence['abba_pass'])+'。仅验证终态让行实验覆盖，未授予上线或收益结论。','../280-terminal-window/summary.json')
            stage='G2.clock'
            from gate282 import Gate282
            check_clocks = Gate282.run
            RunSpec272.require(s['arrival_study']['pin_sha256']==RunSpec272.sha(RunSpec272.SPEC/'arrival_pins.json') and
                    not s['arrival_study']['online_enabled'] and s['arrival_study']['terminal_all_arms'],'arrival identity')
            detail['clock_and_cost']=cl=check_clocks()
            step('G2.clock','pass','656 次查询按服务、控制、调度、交付逐项核对。四轮通过数 '+str(cl['strict'])+'。只核验计时与覆盖。','../281-arrival-clock/receipt_summary.json')
            step('G2.action','pass','512 笔提交逐笔核对共享执行和发布跨度。事务容量拒绝为 '+str(cl['transaction_capacity'])+'。','../282-shared-action/commit_wait.json')
            stage='G2.order'
            from retry283 import Retry283
            verify_order = Retry283.run
            order=s['admission_order']
            RunSpec272.require(RunSpec272.sha(RunSpec272.SPEC/'admission_pins.json')==order['pin_sha256'] and not order['online_enabled'] and
                    order['limit']==2 and not order['config_change'] and not order['current_trial_has_per_attempt_clocks'],
                    'trial timing coverage or contract changed')
            order_check=verify_order()
            RunSpec272.require(order_check['pins_sha256']==order['pin_sha256'] and not order_check['benefit_claim'] and
                    [v['section'] for v in order_check['sections']]==order['trial_sections'] and
                    [v['http429'] for v in order_check['sections']]==[23,731,None] and
                    all(x['with_unexpired_decode']==x['fee_plus_decode_exceeds']==x['no_pick_decode_allowed']
                        for x in order_check['pressure']) and
                    all(x['only_commit_head']==x['only_commit_higher_loss'] for x in order_check['pressure']),
                    'unexpected timer or decision evidence')
            detail['admission_order']=order_check
            step(stage,'pass','768 笔事务和历史 754 次拒绝已复核。第 281 节有 '+str(order_check['sections'][-1]['inversions'])+
                ' 对后到先准入，逐次退避仍未知。','../283-admission-order/summary.json')
            stage='G2.current_receipts'
            from gate291 import Gate291
            verify_current = Gate291.run
            replay=verify_current()
            detail['current_receipts']={k:replay[k] for k in ('physical_batches','risk','blocked','performance_claim')}
            for item in replay['tests']:
                step(item['gate'],item['status'],item['summary'],'../291-window-correction/gate.json')
            stage='G2.delivery_diagnostics'
            from gate295 import Gate295
            verify_delivery = Gate295.run
            checks=verify_delivery()
            detail['diagnostic_receipts']={k:checks[k] for k in ('blocked','summaries','sources','spec_sha256')}
            for item in checks['tests']:
                step(item['gate'],item['status'],item['summary'],item['evidence'])
            stage='G2.worker_receipts'
            from worker296 import Worker296
            verify_worker = Worker296.run
            worker_out = Worker296.OUT
            controls=verify_worker()
            groups=controls['groups']
            RunSpec272.require(set(groups)=={'c_control','c_handoff','e_clock','f_retry','g_preview'} and
                    not controls['joint290_worker_observed'] and controls['historical_only'] and
                    not controls['policy_changed'] and not controls['performance_claim'],'worker archive scope')
            RunSpec272.require(all(g['queries']==164*n for g,n in zip(
                [groups[k] for k in ('c_control','c_handoff','e_clock','f_retry','g_preview')],(2,2,4,4,2),strict=True)),
                'historical control scope')
            total=sum(g['queries'] for g in groups.values())
            schedule=sum(g['actual_opportunity'] for g in groups.values())
            hit=sum(g['both'] for g in groups.values())
            misses=sum(g['opportunity_without_signal'] for g in groups.values())
            RunSpec272.require(hit+misses==schedule and all(g['pending']['distinct_physical_batches']<=g['pending']['request_batch_pairs']
                    and sum(g['stages'].values())==g['actual_opportunity'] for g in groups.values()),'worker denominator')
            expired=sum(len(g['pending']['protected_then_expired_extensions']) for g in groups.values())
            detail['worker_archive']=dict(queries=total,opportunities=schedule,early_signal=hit,unpredicted=misses,
                observed_post_expiry_extensions=expired,report_sha256=RunSpec272.sha(worker_out/'summary.json'),
                code_sha256=RunSpec272.sha(RunSpec272.HERE/'worker296.py'),authorizes_release=False)
            step(stage,'pass',f'核对历史 {total} 次末词交付。{schedule} 次确认竞争中，生成前可标记 {hit} 次，另有 {misses} 次需生成后判断。','../296-worker-receipts/summary.json')
            step('G2.expiry','open',f'已让行、预算到期但确认未完成时又启动扩展的请求与批次记录有 {expired} 条。到期后仍须核对交付风险和实际回收。','../296-worker-receipts/report.md')
            # Attempt receipt validation does not execute the historical planner.
            stage='G2.attempts'
            from gate286 import Gate286
            verify_attempts = Gate286.verify_attempts
            _after_attempts = Gate286._after_attempts
            measured=verify_attempts(s['observed_costs'])
            diag0=dict(http429=measured['http429'],strict=[x['strict'] for x in measured['arm_stats']],
                       retried=sum(x['retried_tx'] for x in measured['arm_stats']))
            detail['attempt_receipts']=diag0
            step(stage,'pass','核对 '+str(diag0['http429'])+' 次事务拒绝和 256 笔发布。双达标数为 '+str(diag0['strict'])+'。仅历史回执。','../284-attempt-clock/attempt_summary.json')
            # An incompatible planner must still fail strict validation. Record the failing stage
            # correctly and keep independent archive/CPU diagnostics available.
            stage='G2.pricing_identity'
            from pricing285 import Pricing285
            price_module = Pricing285.MODULE
            pricedir = Pricing285.FOLDER
            current=RunSpec272.sha(RunSpec272.ROOT.parent/'sglang-0.5.16/python/sglang/srt/memory/scheduler/service_plan.py')
            captured={tag:RunSpec272.rd(pricedir/tag/'trial/loaded.json')['modules'][price_module] for tag in ('e','f','g')}
            expected=s['observed_costs']['planner_sha256']
            RunSpec272.require(set(captured.values())=={expected} and expected==s['planner_identity']['historical_replay_sha256'],
                    'pinned legacy planner changed')
            detail['historical_price_identity']=dict(current=current,recorded=captured,matched=current==expected)
            if current!=expected:
                step(stage,'error','历史 e/f/g 记录的 planner 为 '+expected[:12]+'，当前文件为 '+current[:12]+'。保留原始版本要求，禁止使用不同版本复算历史报价。','spec.json')
                step('G2.pricing','blocked','需与历史记录一致的原生 planner 源文件。','../285-pricing-units/summary.json')
                step('G2.preview','blocked','预览定价依赖相同版本的原生形状检查。','../286-native-preview/summary.json')
            else:
                diag=_after_attempts(s['observed_costs'],measured)
                detail['attempts_and_units']=diag
                step(stage,'pass','原生 planner 与历史 e/f/g 文件摘要一致。','spec.json')
                step('G2.pricing','pass','1,824 个首步成员按有效长度检查分组，'+str(diag['calibration_n'])+' 条单成员执行复核成本。','../285-pricing-units/summary.json')
                step('G2.preview','pass','选择前读取会话槽和版本，'+str(diag['confirmed'])+' 个首步与原生接纳一致。只验证所测路径。','../286-native-preview/summary.json')
            step('G2','open','窗口预测仍有误报、漏报和未知。必须保持时延、输出与版本门独立。','../295-terminal-queue/report.md')
            stage='history.274'
            from continuation274 import Continuation274
            recover = Continuation274.run
            from provenance274 import Provenance274
            provenance = Provenance274.run
            detail['runtime_archive']=provenance()
            hist=recover();old=[x for x in hist['arms'] if x['section']=='271']
            RunSpec272.require([x['strict'] for x in old]==[12,15,14,13] and all(x['fenced']==164 for x in hist['arms']),'fragmented run')
            detail['fragmented']={k:sum(x[k] for x in old) for k in ('q_pieces','fragmented','inter_slice','decode_due',
                                              'decode_between_when_due','commit_graph_batches','all_unknown_edges')}
            step('history.274','pass','核对八轮逻辑请求、批次总量、片间解码、输出差异和归档代码。不能证明原生偏移或收益。','reconstruction.json, runtime_identity.csv')
            stage='preflight.archive'
            from preflight276 import Preflight276
            preflight = Preflight276.run
            blocked=preflight()['historical_checks']
            RunSpec272.require(len(blocked)==8 and all(not r['eligible_for_review'] for r in blocked),'trial replay gate')
            step(stage,'pass','8 份历史短窗均被联合路径和逐请求回执验收拒绝。未提交工作负载。','preflight_archive.json')
            stage='G4.archive'
            from recovery275 import Recovery275
            recover_http = Recovery275.run
            detail['commit_retry']=recover_http()
            step(stage,'pass','512 个事务完成发布，核对 429、重试和连续版本。不能代替取消、迁移与物理回收验证。','recovery.json')
            if native_cpu:
                stage='interface.cpu'
                from native_cpu274 import NativeCpu274
                readback = NativeCpu274.run
                detail['native_readback']=readback()
                step(stage,'pass','真实首轮输入通过 SGLang Req 上限与范围读回。未在 GPU 派发。','native_cpu.json')
            if stress:
                stage='G2.transfer'
                from transfer275 import Transfer275
                transfer = Transfer275.run
                from shapes275 import Shapes275
                by_shape = Shapes275.run
                cross=transfer();paired=by_shape()
                RunSpec272.require(sum(x['query_rounds'] for x in cross['sections'])==2460 and paired['held_out_arms']==13 and
                        paired['n']==14126 and paired['common']==13957,'stress test identity')
                detail['cross_config']=dict(frozen_calibration=cross['calibration'],comparison=paired)
                step(stage,'pass','固定样本比较配置分桶并复核历史误报、漏报和未知。仅作风险检验。','graph_cost.json, metrics.csv')
        except Exception as exc:
            step(stage,'error',type(exc).__name__+' '+str(exc)[:260])
        if check_gpu:
            try:
                detail['resident']=RunSpec272.owner()
                step('runtime','pass','只读核对本方常驻父子进程、GPU 独占和服务快照。未切换服务。')
            except Exception as exc:
                step('runtime','error','常驻身份无法核实，禁止实验。'+type(exc).__name__+' '+str(exc)[:120])
        for name,why in [('G3','需核对原生请求级切片、单续片槽及 Commit 图路径不变'),
                         ('G4','需验证失败后的回执、幂等与无资源泄漏'),
                         ('G5','终态短窗仅属 G2。完整候选、独立重复和真实全天仍未验收'),
                         ('G6','论文证据与可复现开源包未验收')]:
            step(name,'pending',why)
        missing=[v for v in results if v['status']!='pass']
        errors=[t['gate'] for t in results if t['status']=='error']
        return dict(generated_at=RunSpec272.datetime.datetime.now(RunSpec272.datetime.timezone.utc).isoformat(),read_only=True,gpu_started=False,
            online_changes=False,dataset=str(dataset),next_gate=missing[0]['gate'],passed=sum(r['status']=='pass' for r in results),
            blocked=len(missing),errors=errors,paper_ready=False,open_source_ready=False,results=results,details=detail)



    @staticmethod
    def write(result,out):
        out.mkdir(parents=True,exist_ok=True)
        RunSpec272.save(out/'gate_results.csv',result['results'])
        lines=['# 三层统一建模验收','','生成于 '+result['generated_at'],'',
               '当前首个未通过项为 '+result['next_gate']+'。论文和开源均未验收。本次审计只读复算，没有启动 GPU 或更改服务。','',
               '| 检查 | 结果 | 证据与缺口 |','|---|---|---|']
        for x in result['results']:lines.append('| {gate} | {status} | {summary} |'.format(**x))
        (out/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
        pending=out/'status.tmp.json'
        RunSpec272.save(pending,result);RunSpec272.os.replace(pending,out/'status.json')



    @staticmethod
    def source_inventory():
        """Check live files against the sole overlay and report pinned historical identities separately."""
        import contextlib, importlib.util, io
        from proof293 import Proof293
        MODULES = Proof293.MODULES
        path=RunSpec272.ROOT/'tools/sync_overlay.py'
        spec=importlib.util.spec_from_file_location('memt_overlay_inventory',path)
        sync=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sync)
        tree=RunSpec272.ROOT.parent/'sglang-0.5.16'
        tracked=sync.verify_overlay()
        with contextlib.redirect_stdout(io.StringIO()):
            RunSpec272.require(sync.check_target(tree,tracked)==0,'deployment mismatch')
        binding=importlib.util.find_spec('sglang')
        RunSpec272.require(binding is not None and binding.origin and
                RunSpec272.Path(binding.origin).resolve()==(tree/'python/sglang/__init__.py').resolve(),'venv imports different tree')
        mods={}
        for k in MODULES:
            rel=(RunSpec272.Path('python')/RunSpec272.Path(*k.split('.')).with_suffix('.py')).as_posix()
            RunSpec272.require(rel in tracked,'module absent from overlay '+k)
            mods[k]=RunSpec272.sha(tracked[rel])
        cfg=RunSpec272.rd(RunSpec272.SPEC/'spec.json')
        index={}
        for f,key,tags in [('joint_pins.json',cfg['native_evidence']['pin_sha256'],'abc'),
                ('arrival_pins.json',cfg['arrival_study']['pin_sha256'],'e'),
                ('attempt_pins.json',cfg['observed_costs']['hashes']['attempt_pins.json'],'f'),
                ('preview_pins.json',cfg['observed_costs']['hashes']['preview_pins.json'],'g')]:
            RunSpec272.require(RunSpec272.sha(RunSpec272.SPEC/f)==key,'invalid historical source index '+f)
            document=RunSpec272.rd(RunSpec272.SPEC/f)
            if f=='joint_pins.json':document=document['files']
            for n in tags:index['joint277/'+n]=document[n]['trial/loaded.json']
        current=RunSpec272.SPEC.parent/'290-current-code/receipts.sha256.json'
        RunSpec272.require(RunSpec272.sha(current)==cfg['current_receipts']['pin_sha256'],'invalid repeat source index')
        index['joint290/a']=RunSpec272.rd(current)['files']['trial/loaded.json']
        groups={}
        for label,digest in index.items():
            receipt=RunSpec272.LAB/'results'/label/'trial/loaded.json'
            RunSpec272.require(RunSpec272.sha(receipt)==digest and not receipt.is_symlink(),'changed activation '+label)
            saved=RunSpec272.rd(receipt)['modules']
            RunSpec272.require(saved.keys()==mods.keys(),'different activation scope '+label)
            differing={k:{'archived':saved[k],'current':v} for k,v in mods.items() if v!=saved[k]}
            if label.startswith('joint277/'):
                RunSpec272.require(saved['sglang.srt.memory.scheduler.service_plan']==cfg['planner_identity']['historical_replay_sha256'],
                        'historical planner contract')
            signature=tuple(sorted(saved.items()))
            group=groups.setdefault(signature,dict(archives=[],mismatched_modules=differing))
            group['archives'].append(label)
        return dict(source='overlay/',runtime=str(tree),import_origin=binding.origin,
            manifest_sha256=RunSpec272.sha(RunSpec272.ROOT/'manifest.json'),verified_deployed_files=len(tracked),
            modules=mods,history=list(groups.values()),audit_entry=str(RunSpec272.Path(__file__).relative_to(RunSpec272.ROOT)),
            entry_sha256=RunSpec272.sha(RunSpec272.Path(__file__)),historical_identity_replaced=False,resident_bytecode_verified=False,
            gpu_started=False,online_changes=False,performance_claim=False)



    @staticmethod
    def print_inventory(result):
        old=[dict(archives=g['archives'],different={k.split('.')[-1]:v['archived'][:12]
                  for k,v in g['mismatched_modules'].items()}) for g in result['history']]
        print(RunSpec272.json.dumps(dict(overlay=result['source'],import_origin=result['import_origin'],
            deployed_files=result['verified_deployed_files'],entry=result['audit_entry'],
            current={k.split('.')[-1]:v[:12] for k,v in result['modules'].items()
                     if k.endswith(('.service','.service_plan'))},history=old,
            proof='disk and recorded module files only',gpu_started=False),ensure_ascii=False))



    @staticmethod
    def main():
        p=RunSpec272.argparse.ArgumentParser(description=__doc__)
        p.add_argument('--dataset',type=RunSpec272.Path,default=RunSpec272.DEFAULT)
        p.add_argument('--output',type=RunSpec272.Path)
        p.add_argument('--refresh-receipts',action='store_true')
        p.add_argument('--check-gpu',action='store_true')
        p.add_argument('--native-cpu',action='store_true')
        p.add_argument('--stress',action='store_true',help='check transfer on archived sections 265 through 268')
        p.add_argument('--strict',action='store_true')
        p.add_argument('--versions',action='store_true',help='only check overlay, deployment, venv and recorded file identities')
        p.add_argument('--recording',choices=('b','c','d','e'),help='verify a sealed GPU recording on CPU only')
        a=p.parse_args()
        if a.recording:
            if a.versions or a.check_gpu or a.native_cpu or a.stress or a.output or a.refresh_receipts:
                p.error('--recording must be used on its own')
            RunSpec272.os.environ['CUDA_VISIBLE_DEVICES']=''
            from evidence290 import Evidence290
            audit_live = Evidence290.audit_live
            H = Evidence290.H
            RunSpec272.CACHE.mkdir(exist_ok=True,parents=True)
            with (RunSpec272.CACHE/'audit.lock').open('a') as lock:
                RunSpec272.fcntl.flock(lock,RunSpec272.fcntl.LOCK_EX|RunSpec272.fcntl.LOCK_NB)
                report=audit_live(H.parent/a.recording,out=RunSpec272.SPEC.parent/'live-scheduler'/a.recording)
            print(RunSpec272.json.dumps({k:report[k] for k in ('source','modes','totals','performance_claim')},ensure_ascii=False))
            return 2 if a.strict and not report['release'] else 0
        if a.versions:
            if a.native_cpu or a.stress or a.check_gpu or a.refresh_receipts or a.output:
                p.error('--versions is the standalone inventory mode')
            RunSpec272.os.environ['CUDA_VISIBLE_DEVICES']=''
            val=RunSpec272.source_inventory()
            RunSpec272.print_inventory(val)
            return 2 if a.strict and any(g['mismatched_modules'] for g in val['history']) else 0
        RunSpec272.os.environ['CUDA_VISIBLE_DEVICES']=''  # only this audit process and its children
        RunSpec272.CACHE.mkdir(parents=True,exist_ok=True)
        with (RunSpec272.CACHE/'audit.lock').open('a') as lock:
            RunSpec272.fcntl.flock(lock,RunSpec272.fcntl.LOCK_EX|RunSpec272.fcntl.LOCK_NB)
            result=RunSpec272.audit(a.dataset,a.refresh_receipts,a.check_gpu,a.native_cpu,a.stress)
            RunSpec272.write(result,a.output or RunSpec272.SPEC/'runs/latest')
        print(RunSpec272.json.dumps({k:v for k,v in result.items() if k not in ('details','results')},ensure_ascii=False))
        for r in result['results']:
            if r['status']=='error':print(r,file=RunSpec272.sys.stderr)
        if result['errors']:return 1
        return 2 if a.strict and result['blocked'] else 0



if __name__=='__main__':raise SystemExit(RunSpec272.main())
