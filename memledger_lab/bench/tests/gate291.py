"""Reproduce 290/291 on CPU and report separate receipt, provenance and model gates."""
from collections import Counter
from pathlib import Path
import argparse, json, os, fcntl, tempfile
from real273 import Real273
sha = Real273.sha
rd = Real273.rd
require = Real273.require
save = Real273.save
ROOT = Real273.ROOT
LAB = Real273.LAB
from evidence290 import Evidence290 as repeats
from window291 import Window291 as windows
from delivery291 import Delivery291 as delivery

HERE=Path(__file__).resolve().parent
OUT=windows.OUT
SPEC=repeats.SPEC


class Gate291:
    Real273 = Real273
    Counter = Counter
    HERE = HERE
    LAB = LAB
    OUT = OUT
    Path = Path
    ROOT = ROOT
    SPEC = SPEC
    argparse = argparse
    delivery = delivery
    fcntl = fcntl
    json = json
    os = os
    rd = rd
    repeats = repeats
    require = require
    save = save
    sha = sha
    tempfile = tempfile
    windows = windows

    @staticmethod
    def run():
        Gate291.require(__debug__, 'checks disabled')
        contract=Gate291.rd(Gate291.SPEC/'spec.json')['current_receipts']
        Gate291.require(contract['pin_sha256']==Gate291.sha(Gate291.repeats.OUT/'receipts.sha256.json') and
                contract['plan']==Gate291.repeats.e.PLAN and contract['slo']==[120,55] and
                contract['query_treatment'] is False and contract['iterations']==4 and
                contract['min_support']==3 and contract['online_changed'] is False,'trial specification')
        tests=[]
        def add(gate,ok,title):
            tests.append(dict(gate=gate,status='pass' if ok else 'blocked',summary=title))
        with Gate291.tempfile.TemporaryDirectory(prefix='memt-audit-',dir=Gate291.OUT) as tmp:
            paths=[Gate291.Path(tmp)/'290',Gate291.Path(tmp)/'291']
            summary=Gate291.repeats.audit(paths[0])
            data=Gate291.windows.run(paths[1])
            terminal=Gate291.delivery.run(paths[1])['all']
            val=summary['total'];groups=data['groups'];q=groups['joint290'];limits=q['forecast']
            Gate291.require(len(data['arms'])==14 and len(summary['pairs'])==6 and
                    all(x['counts']['current_left']==0 and x['counts']['verified_decode_members']==x['counts']['official_gaps']
                        for x in data['arms']), 'native stream conservation')
            Gate291.require(val['n']==terminal['queries']==656 and val['commits']==256 and
                    val['tokens']==val['gaps']+val['n'] and
                    (val['batches'],val['gaps'],val['bad_gaps'])==tuple(q['counts'][k] for k in
                       ('batches','official_gaps','official_gap_misses')) and
                    terminal['isolated']==summary['terminal_only_with_good_first']==summary['only_gap_first_miss']['terminal']
                    and terminal['triggered']==terminal['triggered_on_time']+terminal['triggered_late']
                    and sum(q['first'][k]['missed'] for k in q['first'])==val['first_only']+val['both'],
                    'independent denominator mismatch')
            Gate291.require(all(x['query_steps']==x['split_queries']==0 and x['n']==164 and x['tenants']==40
                        and x['commit_steps']>x['commits'] and x['commit_graph']>0 for x in summary['arms'])
                    and not summary['benefit_claim'] and not summary['treatment_observed'],'repeat is not a treatment')
            physical=sum(x['counts']['batches'] for x in data['arms'])
            add('G2.repeat_receipts',True,'四次同计划重复，双达标 '+str(val['passed'])+'/'+str(val['n'])+'。同一批次只计一次。')
            add('G2.live_set',True,'核验 '+str(physical)+' 个物理批次，原生 Decode 成员逐项相等，终态活动流清零。')
            add('G2.delivery',True,'逐请求对齐最后生成、fence、status 和交付。只在末次交付失约 '+str(terminal['isolated'])+' 次。')
            ident=summary['identity']
            add('G2.planner290',ident['planner_matches_current'],'试验进程记录的 planner 文件与冻结摘要及当前两棵树比较。')
            add('G2.runtime290',ident['all_recorded_modules_match_disk'],'当前文件与试验记录差异 '+', '.join(ident['differences_vs_disk']))
            add('G2.controller290',ident['controller_pinned_before_run'],'旧清单仅记录 controller277。补记的 controller290 摘要不追溯授予事前身份。')
            same=summary['paired_identical_io_all']
            add('G2.output290',same==164,'四轮输入输出均一致 '+str(same)+'/164。仍需检查模型状态、数值路径和后续输入传播。')
            risk={k:dict(unknown=x.get('unknown',0),false_negative=x.get('clear_late',0),
                     false_positive=x.get('flag_ok',0)) for k,x in limits.items() if k.startswith('next')}
            add('G2.window_risk',False,'部分组合未知。保留漏报、误报和终态风险分支。尚未在当前代码选择前验证全部成本。')
            files={}
            for stage,dest in zip(paths,[Gate291.repeats.OUT,Gate291.OUT],strict=True):
                for f in sorted(stage.iterdir()):
                    files[str((dest/f.name).relative_to(Gate291.ROOT))]=Gate291.sha(f)
                    Gate291.os.replace(f,dest/f.name)
        result=dict(schema='gate291.v1',tests=tests,check_files=files,physical_batches=physical,
                    input_pins=data['raw_files_verified'],risk=risk,verified_dispatch='unmodified_query',
                    historical_identity_replaced=False,performance_claim=False,online_changes=False,
                    tested_gpu_recovery=False,full_day=False,paper_ready=False,open_source_ready=False,
                    source_hashes={name:Gate291.sha(Gate291.HERE/name) for name in ('evidence290.py','delivery291.py','window291.py',
                            'gate291.py','evidence277.py','window278.py','verify281.py','boundary279.py',
                            'packed288.py','batch287.py','real273.py','native274.py','controller290.py')})
        result['blocked']=[r['gate'] for r in tests if r['status']!='pass']
        Gate291.save(Gate291.OUT/'gate.pending.json',result);Gate291.os.replace(Gate291.OUT/'gate.pending.json',Gate291.OUT/'gate.json')
        return result



    @staticmethod
    def main():
        p=Gate291.argparse.ArgumentParser(description=__doc__)
        p.add_argument('--strict',action='store_true')
        a=p.parse_args()
        Gate291.os.environ['CUDA_VISIBLE_DEVICES']=''
        from windows273 import Windows273
        CACHE = Windows273.CACHE
        CACHE.mkdir(exist_ok=True,parents=True)
        with (CACHE/'audit.lock').open('a') as lock:
            Gate291.fcntl.flock(lock,Gate291.fcntl.LOCK_EX|Gate291.fcntl.LOCK_NB)
            r=Gate291.run()
        print(Gate291.json.dumps({k:r[k] for k in ('physical_batches','blocked','risk','performance_claim')},ensure_ascii=False))
        return 2 if a.strict and r['blocked'] else 0



if __name__=='__main__':raise SystemExit(Gate291.main())

