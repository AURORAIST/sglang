"""CPU-only receipt gates. Fail a regression even when aggregate recall improves."""
import argparse, fcntl, json, os
from pathlib import Path
from real273 import Real273
ROOT = Real273.ROOT
require = Real273.require
sha = Real273.sha
rd = Real273.rd
save = Real273.save
from proof293 import Proof293 as proof293
from lineage292 import Lineage292 as lineage292
from risk294 import Risk294 as risk294
from queue295 import Queue295 as queue295

HERE=Path(__file__).resolve().parent
SPEC=ROOT/'docs/research/272-spec-goals'
OUT=queue295.OUT


class Gate295:
    Real273 = Real273
    HERE = HERE
    OUT = OUT
    Path = Path
    ROOT = ROOT
    SPEC = SPEC
    argparse = argparse
    fcntl = fcntl
    json = json
    lineage292 = lineage292
    os = os
    proof293 = proof293
    queue295 = queue295
    rd = rd
    require = require
    risk294 = risk294
    save = save
    sha = sha

    @staticmethod
    def run():
        Gate295.require(__debug__ and Gate295.os.environ.get('CUDA_VISIBLE_DEVICES')=='','checked CPU process required')
        cfg=Gate295.rd(Gate295.SPEC/'spec.json')['output_and_delivery']
        Gate295.require(cfg['scope']=='real archive diagnostics only' and not cfg['online_enabled'] and
                not cfg['performance_credit'] and cfg['slo_ms']==[120,55] and cfg['weights_enabled'] is False and
                cfg['protocols']=={'294':Gate295.risk294.PROTOCOL,'295':Gate295.queue295.PIN},'protocol drift')
        tests=[]
        def test(name,ok,summary,path):
            tests.append(dict(gate=name,status='pass' if ok else 'blocked',summary=summary,evidence=path))
        x=Gate295.lineage292.run()
        t=x['roles']['all']
        Gate295.require(sum(t[k] for k in ('stable','same_input_divergence','changed_input'))==t['pairs']==984 and
                x['verified_seed_prompts']==256 and x['verified_commit_payloads']==256 and
                t['stable_flips']+t['same_input_divergence_flips']+t['changed_input_flips']==t['new_miss']+t['recovered'] and
                x['logical']['n']==164 and not x['performance_claim'] and not x['native_mem_content_attested'],
                'output/commit accounting')
        test('G2.lineage',True,f"六组配对共 {t['pairs']} 项。同输入输出分歧 {t['same_input_divergence']}，后续输入不同 {t['changed_input']}，同输入同输出仍翻转 {t['stable_flips']}。",
             '../292-output-lineage/summary.json')
        y=Gate295.proof293.audit()
        Gate295.require(y['prevents_overwrite'] and y['verified_module_pairs']==15 and y['verified_files']>=23 and
                not y['actual_trial_started'] and not y['historical_identity_replaced'] and
                y['prior_activation_rejected']==bool(y['differences']),'missing prospective source check')
        test('G2.preflight_files',True,f"复查控制器及 {y['verified_files']} 份项目文件、15 对部署模块。只验证未来实验的文件校验入口，旧实验不追认。",
             '../293-source-contract/summary.json')
        a=Gate295.risk294.run()
        b=Gate295.queue295.run()
        Gate295.require(not a['independent_verification'] and not a['online_enabled'] and not a['release'] and
                not b['effect_estimated'] and not b['release'] and not b['pools_combined'] and not b['online'],
                'invalid performance claim')
        old,new=(a['metrics']['window/next_decode/'+k] for k in ('baseline291','cap_split'))
        check=b['per_group']['joint290_R34'];past=b['per_group']['joint277_c_handoff']
        test('G2.cap_risk',a['passes_non_regression'],
             f"窗口漏报 {old['clear_late']}→{new['clear_late']}，误报 {old['flag_ok']}→{new['flag_ok']}。按批次类型、逐间隔和未知数分别验收。",
             '../294-delivery-risk/summary.json')
        test('G2.queue_risk',b['passes_non_regression'],
             f"末次 Decode 前检查在排请求。R3、R4 漏报 {check['baseline']['clear_late']}→{check['candidate']['clear_late']}，新增误报 {check['change']['ok_to_flag']}。历史让行组新增误报 {past['change']['ok_to_flag']}。",
             '../295-terminal-queue/summary.json')
        source_files=('gate295.py','risk294.py','queue295.py','proof293.py','lineage292.py','controller290.py',
                      'gate291.py','window291.py','gate286.py','run_spec272.py','pricing285.py','batch287.py','packed288.py')
        outputs=[m.OUT/'summary.json' for m in (Gate295.lineage292,Gate295.proof293,Gate295.risk294,Gate295.queue295)]
        result=dict(schema='gate295.v1',tests=tests,blocked=[t['gate'] for t in tests if t['status']=='blocked'],
            sources={n:Gate295.sha(Gate295.HERE/n) for n in source_files},spec_sha256=Gate295.sha(Gate295.SPEC/'spec.json'),
            summaries={str(f.relative_to(Gate295.ROOT)):Gate295.sha(f) for f in outputs},
            prior_identity_replaced=False,no_policy_change=True,no_gpu_trial=True,full_day=False,
            paper_ready=False,open_source_ready=False)
        Gate295.save(Gate295.OUT/'gate.pending.json',result)
        Gate295.os.replace(Gate295.OUT/'gate.pending.json',Gate295.OUT/'gate.json')
        return result



if __name__=='__main__':
    from windows273 import Windows273
    CACHE = Windows273.CACHE
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--strict',action='store_true')
    args=arg.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=''
    CACHE.mkdir(exist_ok=True,parents=True)
    with (CACHE/'audit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        r=Gate295.run()
    print(json.dumps(dict(blocked=r['blocked'],reports=len(r['summaries']),no_gpu_trial=True)))
    if args.strict and r['blocked']:raise SystemExit(2)
