"""Verify the read-only 287/288 evidence package.

This gate validates recorded invariants and keeps the historical/current planner
identity mismatch as an explicit blocked gate. It never runs CUDA or the service.
"""
from __future__ import annotations
import argparse,json
from datetime import datetime,timezone
from pathlib import Path
from real273 import Real273
ROOT = Real273.ROOT
rd = Real273.rd
save = Real273.save
sha = Real273.sha
require = Real273.require

OUT=ROOT/'docs/research/288-shared-deadlines'
SPEC=ROOT/'docs/research/272-spec-goals'


class Gate288:
    Real273 = Real273
    OUT = OUT
    Path = Path
    ROOT = ROOT
    SPEC = SPEC
    argparse = argparse
    datetime = datetime
    json = json
    rd = rd
    require = require
    save = save
    sha = sha
    timezone = timezone

    @staticmethod
    def check():
        summary=Gate288.rd(Gate288.OUT/'summary.json')
        prov=Gate288.rd(Gate288.OUT/'provenance.json')
        tests=[]
        def add(name,status,detail):
            tests.append(dict(gate=name,status=('pass' if status else 'blocked'),detail=detail))
        add('P1.batch_conservation',
            summary['calibration_physical_batches']>0 and
            all(x['total']>=x['known'] for x in summary['evaluation']),
            '真实物理批次有校准且支持数不超过总数')
        add('P2.independent_holdout',
            summary['training']=='real joint277/e' and
            summary['checks']==['real joint277/f','real joint277/g'],
            '训练和检查回放身份分离')
        add('P3.window_conservation',
            all(x['unknown']>=0 and x['actual_p95_ns'] is not None for x in summary['evaluation']),
            '每批最多一个 first 和 next 最大直接间隔，未知项保留')
        ct=summary['candidate_total']
        add('P4.native_candidate',
            ct['options']==6944 and ct['accepted_mismatch']==0 and
            all(x['counts']['accepted_mismatch']==0 for x in summary['candidate_arms']),
            'g 选择前候选与真实批次关联')
        add('P5.refusal_explanation',
            ct['winner_refused']==ct['refusal_slot_conflict'] and
            ct['refusal_bad_reason']==0,
            'winner 延后均有可见占槽冲突解释')
        dm=summary['deadline_metrics']
        add('P6.terminal_and_delivery',
            all(x['first_missing']==0 and x['terminal_bad']==0 for x in dm),
            '首回调和终态失败分别统计，缺失为零')
        add('P7.planner_identity',
            bool(summary['current_source_matches_archived']),
            '历史 planner 与当前文件哈希必须一致')
        recovery=Gate288.rd(Gate288.OUT/'recovery_cpu.json')
        add('P8.recovery_contract',
            recovery['passed'] and recovery['returncode']==0 and not recovery['real_failure_trace'],
            'CPU 原子性和幂等性测试通过，真实 GPU 故障回放仍未覆盖')
        native=Gate288.rd(Gate288.ROOT/'docs/research/274-continuation/native_cpu.json')
        add('P9.native_request_interface',
            native['request_limit_readback']>0 and native['range_readback']>0 and
            native['accepted_gpu_slices']==0 and not native['native_dispatch_verified'] and
            not native['recovery_verified'],
            '原生 Req limit/range 读回通过，GPU 派发与恢复保持未验证')
        chronology=Gate288.rd(Gate288.OUT/'planner_process_observation.json')
        add('P10.process_chronology',
            chronology['process_started_before_source_rewrite'] and chronology['safe_read_only'] and
            chronology['status']=='stale_process_possible_not_proven',
            '常驻服务早于磁盘改写，但进程内存代码仍未直接证明')
        # Artifact identity must be current and reproducible.
        add('artifact.provenance',
            prov['scripts']['packed288.py']==Gate288.sha(Gate288.ROOT/'memledger_lab/bench/tests/packed288.py') and
            prov['scripts']['batch287.py']==Gate288.sha(Gate288.ROOT/'memledger_lab/bench/tests/batch287.py') and
            prov['scripts']['recovery_cpu289.py']==Gate288.sha(Gate288.ROOT/'memledger_lab/bench/tests/recovery_cpu289.py') and
            prov['scripts']['planner_identity289.py']==Gate288.sha(Gate288.ROOT/'memledger_lab/bench/tests/planner_identity289.py') and
            prov['protocol_sha256']==Gate288.sha(Gate288.ROOT/'docs/research/287-packed-steps/protocol.json'),
            '脚本和协议指纹一致')
        result=dict(schema='gate288.v1',generated_at=Gate288.datetime.now(Gate288.timezone.utc).isoformat(),
                    passed=sum(x['status']=='pass' for x in tests),
                    blocked=sum(x['status']!='pass' for x in tests),tests=tests,
                    paper_ready=False,open_source_ready=False)
        return result



    @staticmethod
    def main():
        p=Gate288.argparse.ArgumentParser()
        p.add_argument('--strict',action='store_true')
        p.add_argument('--output',type=Gate288.Path,default=Gate288.OUT/'gate.json')
        a=p.parse_args()
        r=Gate288.check();Gate288.save(a.output,r)
        print(Gate288.json.dumps(r,ensure_ascii=False,indent=2))
        return 2 if a.strict and r['blocked'] else 0


if __name__=='__main__':
    raise SystemExit(Gate288.main())
