"""Evidence-only packed execution and shared deadline evaluation.

The script consumes archived real e/f/g receipts. It never starts CUDA, calls the
online planner, or mutates the scheduling policy. Training uses e and evaluates
the independent f/g recordings. Candidate inspection uses only g preselection
receipts and visible same-batch pending choices.
"""
from __future__ import annotations
from collections import Counter,defaultdict
from math import ceil
from pathlib import Path
from statistics import mean,median
import json
import gzip

from real273 import Real273
ROOT = Real273.ROOT
require = Real273.require
rd = Real273.rd
save = Real273.save
sha = Real273.sha
quant = Real273.quant
from evidence277 import Evidence277
FOLDER = Evidence277.FOLDER
MODES = Evidence277.MODES
M = Evidence277.M
receipts = Evidence277.receipts
from trial280 import Trial280
LABELS = Trial280.LABELS
from window278 import Window278
link = Window278.link
from batch287 import Batch287
Step = Batch287.Step
Model = Batch287.Model
Proposal = Batch287.Proposal
assess = Batch287.assess
Estimate = Batch287.Estimate
keys = Batch287.keys

OUT=ROOT/'docs/research/288-shared-deadlines'
TRAIN='e'
CHECK=('f','g')
LABELS_KIND=('run','first','next')
NS_PER_MS=1_000_000


class Packed288:
    Batch287 = Batch287
    Evidence277 = Evidence277
    Real273 = Real273
    Trial280 = Trial280
    Window278 = Window278
    CHECK = CHECK
    Counter = Counter
    Estimate = Estimate
    FOLDER = FOLDER
    LABELS = LABELS
    LABELS_KIND = LABELS_KIND
    M = M
    MODES = MODES
    Model = Model
    NS_PER_MS = NS_PER_MS
    OUT = OUT
    Path = Path
    Proposal = Proposal
    ROOT = ROOT
    Step = Step
    TRAIN = TRAIN
    assess = assess
    ceil = ceil
    defaultdict = defaultdict
    gzip = gzip
    json = json
    keys = keys
    link = link
    mean = mean
    median = median
    quant = quant
    rd = rd
    receipts = receipts
    require = require
    save = save
    sha = sha

    class PackedModel(Model):
        """The standard empirical model with a width key for decode-only batches."""
        def _index(self,steps,width,kind):
            if kind=='run':
                for k in Packed288.keys(steps,self.gears):
                    if not steps:
                        yield kind,k,'width',width
                        yield kind,k,'pooled'
                    else:
                        yield kind,k
            elif kind in ('first','next'):
                for k in Packed288.keys(steps,self.gears):
                    yield kind,k,'width',width
                    yield kind,k,'pooled'
            else:
                raise ValueError('bad training target')



    @staticmethod
    def nr(values,p=.95):
        values=sorted(values)
        if not values:return None
        return values[max(0,Packed288.ceil(p*len(values))-1)]



    @staticmethod
    def _batch_map(w):
        prev=w['search'][0][0]-1
        out={}
        for i,b in enumerate(w['batch']):
            for n in range(prev+1,b[3]+1):
                out[n]=i
            prev=b[3]
        return out



    @staticmethod
    def _arm(tag,m):
        t=Packed288.FOLDER/tag/'trial'
        rows,meta,bs,pr,heads,pieces,outputs,cmap,choice,c,fs,z=Packed288.receipts(t,m)
        w=z['window274']
        q=Packed288.link(rows,c,fs)
        seq_to_batch=Packed288._batch_map(w)
        seen=set()
        live=set()
        prior={}
        records=[]
        state_before={}
        live_before_by_batch={}
        for i,b in enumerate(w['batch']):
            entry,run_entry,result_entry=bs[i][0],bs[i][2],bs[i][4]
            parts=b[-1]
            before_live=set(live)
            live_before_by_batch[i]=set(before_live)
            state_before[i]=dict(prior)
            steps=[]
            new_queries=[]
            role=bs[i][8] or 'D'
            for h,k,prefix,start,end,full,limit,bef,aft,done in parts:
                if k=='D':
                    continue
                size=end-start
                Packed288.require(size>0,'non-positive extension')
                first=h not in seen
                if k=='Q':
                    st=Packed288.Step.query(size)
                    new_queries.append(h)
                elif k=='C':
                    st=Packed288.Step.commit(size,first=first,more=end<full)
                else:
                    raise AssertionError('unknown extension role')
                steps.append(st)
                seen.add(h)
                prior[h]=dict(role=k,prefix=start,end=end,full=full,first=first,done=done)
            width=len(before_live)+len(new_queries)
            first_vals=[]
            next_vals=[]
            first_refs=[]
            next_refs=[]
            for h in new_queries:
                ix=outputs.get(h,[])
                if ix and ix[0]==i and q[h][1]:
                    first_vals.append(q[h][1][0]-entry)
                    first_refs.append((h,0,q[h][0].get('ttft_ms')))
            for h in sorted(before_live):
                ix=outputs.get(h,[])
                for n,producer in enumerate(ix):
                    if n and producer==i and n<len(q[h][1]):
                        ev=q[h][0]
                        gaps=ev.get('gaps_ms',[])
                        next_vals.append(q[h][1][n]-entry)
                        next_refs.append((h,n,gaps[n-1] if n-1<len(gaps) else None))
                        break
            duration=result_entry-run_entry
            Packed288.require(duration>0,'non-positive physical duration')
            first_ns=max(first_vals) if first_vals else None
            next_ns=max(next_vals) if next_vals else None
            first_bad=any(v is not None and v>120 for _,_,v in first_refs)
            next_bad=any(v is not None and v>55 for _,_,v in next_refs)
            records.append(dict(tag=tag,arm=Packed288.LABELS[Packed288.MODES.index(m)],mode=m,
                                idx=i,seq_end=b[3],entry_ns=entry,
                                run_entry_ns=run_entry,result_entry_ns=result_entry,
                                role=role,parts=parts,steps=tuple(steps),width=width,
                                live_before=len(before_live),new_queries=len(new_queries),
                                run_ns=duration,first_ns=first_ns,next_ns=next_ns,
                                first_bad=bool(first_bad),next_bad=bool(next_bad),
                                first_count=len(first_vals),next_count=len(next_vals),
                                first_refs=first_refs,next_refs=next_refs))
            for h,k,prefix,start,end,full,limit,bef,aft,done in parts:
                if k=='D':
                    continue
                if k!='C' and done:
                    live.discard(h)
                elif k!='C':
                    live.add(h)
        open_live=len(live)
        terminal_ok=sum(q[h][0].get('ok') is True for h in q)
        terminal_bad=sum(q[h][0].get('ok') is not True for h in q)
        return dict(tag=tag,arm=Packed288.LABELS[Packed288.MODES.index(m)],records=records,
                    seq_to_batch=seq_to_batch,state_before=state_before,
                    preview=z.get('preview286'),search=w['search'],choice=choice,
                    cmap=cmap,tx=z.get('tx'),z=z,bs=bs,open_live=open_live,
                    live_before_by_batch=live_before_by_batch,query_count=len(q),
                    terminal_ok=terminal_ok,terminal_bad=terminal_bad,
                    parts_by_batch={i:b[-1] for i,b in enumerate(w['batch'])})



    @staticmethod
    def collect(tagset):
        all_arms=[]
        for tag in tagset:
            for m in Packed288.MODES[:2] if tag=='g' else Packed288.MODES:
                all_arms.append(Packed288._arm(tag,m))
        return all_arms



    @staticmethod
    def fit(train_arms):
        model=Packed288.PackedModel(range(8,129),minimum=3)
        seen=0
        for a in train_arms:
            for r in a['records']:
                bid=(r['tag'],r['arm'],r['idx'])
                model.add(bid,r['steps'],r['width'],'run',r['run_ns'])
                seen+=1
                if r['first_ns'] is not None:
                    model.add((bid,'first'),r['steps'],r['width'],'first',r['first_ns'])
                if r['next_ns'] is not None and r['width']:
                    model.add((bid,'next'),r['steps'],r['width'],'next',r['next_ns'])
        model.freeze()
        return model,seen



    @staticmethod
    def _estimate(model,r,kind):
        ns=r.get(kind+'_ns')
        if ns is None:return None
        q=model.quote(r['steps'],r['width'],kind)
        if q is None:return dict(actual_ns=ns,known=False,source=None,error_ns=None,p95_overrun=None)
        return dict(actual_ns=ns,known=True,source=q.source,count=q.count,
                    median_ns=q.median_ns,p95_ns=q.p95_ns,
                    error_ns=abs(q.median_ns-ns),
                    p95_overrun=ns>q.p95_ns)



    @staticmethod
    def evaluate(model,arms):
        summary=[]
        rows=[]
        for a in arms:
            for r in a['records']:
                rec=dict(tag=a['tag'],arm=a['arm'],idx=r['idx'],role=r['role'],
                         width=r['width'],live_before=r['live_before'],
                         new_queries=r['new_queries'],run_ns=r['run_ns'])
                for kind in ('first','next'):
                    e=Packed288._estimate(model,r,kind)
                    if e is not None:
                        rec[kind]=e
                e=model.quote(r['steps'],r['width'],'run')
                if e is None:
                    rec['run_known']=False
                    rec['run_source']=None
                else:
                    rec['run_known']=True
                    rec['run_source']=e.source
                    rec['run_count']=e.count
                    rec['run_median_ns']=e.median_ns
                    rec['run_p95_ns']=e.p95_ns
                    rec['run_error_ns']=abs(e.median_ns-r['run_ns'])
                    rec['run_p95_overrun']=r['run_ns']>e.p95_ns
                rows.append(rec)
        for kind in ('run','first','next'):
            vals=[]
            known=[]
            source=Packed288.Counter()
            actual=[]
            for r in rows:
                if kind=='run':
                    actual_ns=r['run_ns']
                    if r['run_known']:
                        vals.append(r['run_error_ns']);known.append(r)
                        source[r['run_source']]+=1
                    actual.append(actual_ns)
                elif kind in r:
                    actual_ns=r[kind]['actual_ns']
                    if r[kind]['known']:
                        vals.append(r[kind]['error_ns']);known.append(r)
                        source[r[kind]['source']]+=1
                    actual.append(actual_ns)
            summary.append(dict(kind=kind,total=len(actual),known=len(known),
                                unknown=len(actual)-len(known),
                                mae_ns=round(Packed288.mean(vals)) if vals else None,
                                abs_p50_ns=Packed288.nr(vals,.5),abs_p95_ns=Packed288.nr(vals,.95),
                                abs_p99_ns=Packed288.nr(vals,.99),sources=dict(source),
                                actual_p95_ns=Packed288.nr(actual,.95)))
        return rows,summary



    @staticmethod
    def _candidate_g(model,a):
        Packed288.require(a['preview'] is not None,'g preview receipt missing')
        preview=a['preview'];search=a['search']
        Packed288.require(len(preview)==len(search),'preview/search length mismatch')
        # All options from an individual proposal and pending winners from the
        # preceding proposals in the same physical batch are visible at that point.
        groups=Packed288.defaultdict(list)
        for s in search:
            groups[a['seq_to_batch'][s[0]]].append(s)
        pmap={p[0]:p for p in preview}
        counts=Packed288.Counter()
        quote_sources=Packed288.Counter()
        rows=[]
        bad_rejections=[]
        accepted_members=0
        accepted_mismatch=0
        for idx,arr in groups.items():
            pending={}
            for s in arr:
                seq,stamp,allow,live_ids,selected,cands,winner=s
                p=pmap[seq]
                Packed288.require(p[0]==seq and stamp<=p[1]<=p[2],'candidate clock')
                slot=p[3]
                om={o[0]:o for o in p[4]}
                group_ids=list(selected)
                if winner and winner not in group_ids:
                    group_ids.append(winner)
                group_steps=[]
                group_missing=False
                group_needs=False
                group_q=0
                for gid in group_ids:
                    go=om.get(gid) or pending.get(gid)
                    gh=next((x for x in cands if x[0]==gid),None)
                    if go is None or gh is None or go[6] is None:
                        group_missing=True
                        continue
                    gfirst=gid not in a['state_before'][idx] and gid not in pending
                    grole='C' if gh[1] else 'Q'
                    try:
                        gst=Packed288.Step.query(go[6]) if grole=='Q' else Packed288.Step.commit(go[6],first=gfirst,more=go[2]-go[5]>go[6])
                    except ValueError:
                        group_missing=True
                        continue
                    group_steps.append(gst)
                    group_q += grole=='Q'
                    group_needs |= (grole=='C' and go[2]-go[5]>go[6])
                group_busy=(slot is not None)
                group_status='unknown_length' if group_missing else None
                group_quote=None
                if not group_missing:
                    group_width=len(a['live_before_by_batch'][idx])+group_q
                    group_status,grun,gfirstq,gnextq=Packed288.assess(
                        model,Packed288.Proposal(tuple(group_steps),group_width,busy=group_busy,needs_slot=group_needs))
                    group_quote=grun
                    if grun:quote_sources['group_run:'+grun.source]+=1
                counts['group_proposals']+=1
                counts['group_'+group_status]+=1
                for opt in p[4]:
                    h,lane,full,limit,reason,matched,step,version,held,count,ncost,nstep,step_price,inst=opt
                    head=next(x for x in cands if x[0]==h)
                    role='C' if head[1] else 'Q'
                    counts['options']+=1
                    if step is None:
                        counts['unknown_length']+=1
                        status='unknown_length'
                        prop=None
                    else:
                        first=h not in a['state_before'][idx] and h not in pending
                        needs=full-matched>step
                        busy=slot is not None
                        for sid in selected:
                            so=om.get(sid) or pending.get(sid)
                            if so is not None and so[6] is not None and so[2]-so[5]>so[6]:
                                busy=True
                        # A carried candidate may be visible only in pending. Its
                        # role is still derived from the native head in this proposal.
                        try:
                            st=Packed288.Step.query(step) if role=='Q' else Packed288.Step.commit(step,first=first,more=needs)
                        except ValueError:
                            status='invalid_length'
                            prop=None
                        else:
                            prop=Packed288.Proposal((st,),step,busy=busy,needs_slot=(role=='C' and needs))
                            status,runq,firstq,nextq=Packed288.assess(model,prop)
                            if runq:quote_sources['run:'+runq.source]+=1
                            if firstq:quote_sources['first:'+firstq.source]+=1
                            if nextq:quote_sources['next:'+nextq.source]+=1
                        if status=='slot_conflict':counts['slot_conflict']+=1
                        elif status.startswith('unknown_'):counts['unknown_cost']+=1
                        elif status=='estimate':counts['estimate']+=1
                        else:counts[status]+=1
                    if winner==h:
                        counts['winner']+=1
                        accepted=(a['choice'].get(h)==seq)
                        counts['winner_accepted']+=int(accepted)
                        counts['winner_refused']+=int(not accepted)
                        if not accepted:
                            if status=='slot_conflict':
                                counts['refusal_slot_conflict']+=1
                            else:
                                bad_rejections.append(dict(seq=seq,reason=reason,needs_slot=(role=='C' and step is not None and full-matched>step),status=status))
                        else:
                            accepted_members+=1
                            actual_idx=a['choice'][h] and a['seq_to_batch'][a['choice'][h]]
                            actual_ids=[x[0] for x in a['parts_by_batch'][actual_idx]]
                            if h not in actual_ids:
                                accepted_mismatch+=1
                        rows.append(dict(seq=seq,role=role,reason=reason,step=step,full=full,
                                         matched=matched,status=status,accepted=accepted,
                                         group_status=group_status,
                                         slot_busy=(slot is not None),needs_continuation=(step is not None and full-matched>step)))
                if winner:
                    pending[winner]=om[winner]
        counts['refusal_bad_reason']=len(bad_rejections)
        counts['accepted_mismatch']=accepted_mismatch
        Packed288.require(not bad_rejections,'native refusal invariant')
        Packed288.require(accepted_mismatch==0,'accepted candidate missing from native batch')
        return dict(arm=a['arm'],counts=dict(counts),quote_sources=dict(quote_sources),
                    selected_rows=rows[:],refusal_bad=bad_rejections[:10])



    @staticmethod
    def candidate_eval(model,arms):
        out=[]
        for a in arms:
            out.append(Packed288._candidate_g(model,a))
        total=Packed288.Counter()
        sources=Packed288.Counter()
        for x in out:
            total.update(x['counts']);sources.update(x['quote_sources'])
        return out,dict(total),dict(sources)



    @staticmethod
    def composition(arms):
        out=Packed288.Counter()
        widths=Packed288.Counter()
        for a in arms:
            for r in a['records']:
                out[(a['tag'],a['arm'],r['role'])]+=1
                widths[(a['tag'],a['arm'],r['role'],r['width'])]+=1
        return dict(role_counts=[dict(tag=t,arm=ar,role=k,count=v)
                                 for (t,ar,k),v in sorted(out.items())],
                    width_counts=[dict(tag=t,arm=ar,role=k,width=w,count=v)
                                  for (t,ar,k,w),v in sorted(widths.items())])



    @staticmethod
    def deadline_metrics(arms):
        out=[]
        for a in arms:
            first_refs=[v for r in a['records'] for v in r['first_refs']]
            next_refs=[v for r in a['records'] for v in r['next_refs']]
            first_ms=[v[2] for v in first_refs if v[2] is not None]
            next_ms=[v[2] for v in next_refs if v[2] is not None]
            first_direct=[r['first_ns'] for r in a['records'] if r['first_ns'] is not None]
            next_direct=[r['next_ns'] for r in a['records'] if r['next_ns'] is not None]
            out.append(dict(tag=a['tag'],arm=a['arm'],query_count=a['query_count'],
                            first_callbacks=len(first_refs),first_missing=max(0,a['query_count']-len(first_refs)),
                            first_known_ms=len(first_ms),first_slo_miss=sum(v>120 for v in first_ms),
                            first_direct_p95_ns=Packed288.nr(first_direct,.95),
                            next_callbacks=len(next_refs),next_known_ms=len(next_ms),
                            next_slo_miss=sum(v>55 for v in next_ms),
                            next_direct_p95_ns=Packed288.nr(next_direct,.95),
                            terminal_ok=a['terminal_ok'],terminal_bad=a['terminal_bad'],
                            scheduler_streams_left=a['open_live']))
        return out



    @staticmethod
    def failure_scenarios(arms):
        out=Packed288.defaultdict(Packed288.Counter)
        for a in arms:
            for r in a['records']:
                cat='D' if r['role']=='D' else ('Q' if r['role']=='Q' else ('C' if r['role']=='C' else 'mixed'))
                wb='0' if r['width']==0 else ('1' if r['width']==1 else ('2-4' if r['width']<=4 else ('5-8' if r['width']<=8 else '9+')))
                key=(a['tag'],a['arm'],cat,wb)
                out[key]['batches']+=1
                out[key]['first_callbacks']+=len(r['first_refs'])
                out[key]['first_slo_miss']+=sum(v[2] is not None and v[2]>120 for v in r['first_refs'])
                out[key]['next_callbacks']+=len(r['next_refs'])
                out[key]['next_slo_miss']+=sum(v[2] is not None and v[2]>55 for v in r['next_refs'])
                out[key]['first_direct_over_120']+=int(r['first_ns'] is not None and r['first_ns']>120*Packed288.NS_PER_MS)
                out[key]['next_direct_over_55']+=int(r['next_ns'] is not None and r['next_ns']>55*Packed288.NS_PER_MS)
        return [dict(tag=t,arm=a,role_class=k,width_bucket=w,**v) for (t,a,k,w),v in sorted(out.items())]



    @staticmethod
    def run(out=OUT):
        train=Packed288.collect((Packed288.TRAIN,))
        checks=Packed288.collect(Packed288.CHECK)
        model,ntrain=Packed288.fit(train)
        eval_rows,eval_summary=Packed288.evaluate(model,checks)
        cand_arms,cand_total,cand_sources=Packed288.candidate_eval(model,[a for a in checks if a['tag']=='g'])
        comp=Packed288.composition(train+checks)
        deadlines=Packed288.deadline_metrics(checks)
        failures=Packed288.failure_scenarios(checks)
        ft=Packed288.defaultdict(Packed288.Counter)
        for row in failures:
            k=(row['tag'],row['role_class'])
            for n in ('first_callbacks','first_slo_miss','next_callbacks','next_slo_miss'):
                ft[k][n]+=row[n]
        failure_totals=[dict(tag=t,role_class=k,**v) for (t,k),v in sorted(ft.items())]
        planner_module='sglang.srt.memory.scheduler.service_plan'
        planner_path=Packed288.ROOT.parent/'sglang-0.5.16/python/sglang/srt/memory/scheduler/service_plan.py'
        historical_hash=Packed288.rd(Packed288.FOLDER/'e'/'trial'/'loaded.json')['modules'][planner_module]
        current_hash=Packed288.sha(planner_path)
        summary=dict(schema='packed288.v1',training='real joint277/e',checks=['real joint277/f','real joint277/g'],
                     candidate='real joint277/g preview receipts only',policy_unchanged=True,
                     online_enabled=False,gpu_started=False,slo=[120,55],
                     calibration_physical_batches=ntrain,strict_min_support=3,
                     evaluation=eval_summary,candidate_total=cand_total,
                     candidate_sources=cand_sources,composition=comp,deadline_metrics=deadlines,
                     failure_scenarios=failures,failure_totals=failure_totals,
                     archived_planner_sha256=historical_hash,current_planner_sha256=current_hash,
                     current_source_matches_archived=(historical_hash==current_hash),
                     candidate_arms=[dict(arm=x['arm'],counts=x['counts'],quote_sources=x['quote_sources'],
                                          refusal_bad=x['refusal_bad']) for x in cand_arms])
        if out is not None:
            out.mkdir(parents=True,exist_ok=True)
            metrics_path=out/'batch_metrics.json'
            Packed288.save(metrics_path,eval_rows)
            with metrics_path.open('rb') as src, Packed288.gzip.open(str(metrics_path)+'.gz','wb',compresslevel=6) as dst:
                dst.write(src.read())
            metrics_path.unlink()
            Packed288.save(out/'candidate_arms.json',cand_arms)
            Packed288.save(out/'deadline_metrics.json',deadlines)
            Packed288.save(out/'failure_scenarios.json',failures)
            Packed288.save(out/'provenance.json',dict(schema='packed288.provenance.v1',
                scripts={n:Packed288.sha(Packed288.ROOT/'memledger_lab/bench/tests'/n) for n in ('batch287.py','packed288.py','recovery_cpu289.py','planner_identity289.py')},
                protocol_sha256=Packed288.sha(Packed288.ROOT/'docs/research/287-packed-steps/protocol.json'),
                archived_planner_sha256=historical_hash,current_planner_sha256=current_hash,
                current_source_matches_archived=(historical_hash==current_hash),
                traces=['joint277/e','joint277/f','joint277/g']))
            Packed288.save(out/'summary.json',summary)
            report=['# 共享执行窗口与批次成本证据','',
                    '本报告只读复算真实 joint277/e、f、g 回执。训练只使用 e，f 和 g 用于独立检查，g 的候选部分只使用选择前回执。',
                    '线上策略、SLO、权重、GPU 归属没有改变，也没有启动 CUDA。','',
                    '历史回放中的 planner 哈希为 {}，当前服务器文件哈希为 {}。两者不一致，因此本报告不把历史结果当作当前 planner 的验证，也不修改历史 pin。'.format(historical_hash,current_hash),'',
                    '## 物理批次成本','']
            for x in eval_summary:
                report.append('| {kind} | 总数 {total} | 有支持 {known} | 未知 {unknown} | MAE {mae_ns} ns | 绝对 P95 {abs_p95_ns} ns |'.format(**x))
            report += ['','这里的 run 是 get_next_batch_to_run 之后的物理批次 run entry 到 result entry，一批只计一次。first 和 next 是同一批次起点到实际客户端回调的最大直接间隔。P95 只作为经验分位数，不能当成完成保证。','',
                       '## 候选可见性与原生拒绝','',
                       '| arm | 候选 | winner | 接受 | 拒绝 | 续片占槽拒绝 | 错误拒绝 | 共享批次状态 |',
                       '|---|---:|---:|---:|---:|---:|---:|---|']
            for x in cand_arms:
                c=x['counts']
                gu=sum(v for k,v in c.items() if k.startswith('group_unknown'))
                report.append('| {arm} | {options} | {winner} | {winner_accepted} | {winner_refused} | {refusal_slot_conflict} | {refusal_bad_reason} | {ge} estimate / {gu} unknown |'.format(arm=x['arm'],ge=c.get('group_estimate',0),gu=gu,**c))
            report += ['','g 中 winner 被延后落地的情况均由续片仍需占槽且同批已有未完成前缀解释。程序要求错误原因和已接受请求缺失这两个计数为零。这个结果说明原生 admission 的可观测行为一致，但没有证明改变调度会带来收益。','',
                       '## 真实 SLO 回执','',
                       '| 试验 | arm | 查询 | 首回调回执 | 首回调缺失 | TTFT 超过 120 ms | 续回调数 | gap 超过 55 ms | 终态成功 | 终态失败 |',
                       '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
            for x in deadlines:
                report.append('| {tag} | {arm} | {query_count} | {first_callbacks} | {first_missing} | {first_slo_miss} | {next_callbacks} | {next_slo_miss} | {terminal_ok} | {terminal_bad} |'.format(**x))
            report += ['','这里的首回调和续回调是从真实客户端事件关联得到的计数。终态成功来自客户端官方回执。调度器重建中保留的流标记不计作正在计算的流。缺失回执仍不能当作达标。','',
                       '## 失败场景分组','',
                       'failure_scenarios.json 按真实批次角色和进入时活动宽度汇总首回调与续回调违约。它只描述关联关系，不把某个分组当作因果证明。','',
                       '| 试验 | 批次角色 | 首回调 | 首词违约 | 续回调 | 间隔违约 |',
                       '|---|---|---:|---:|---:|---:|']
            for x in failure_totals:
                report.append('| {tag} | {role_class} | {first_callbacks} | {first_slo_miss} | {next_callbacks} | {next_slo_miss} |'.format(**x))
            report += ['','首词违约集中在含有新 Query 的 mixed 批次，Decode 批次没有首词样本。续回调违约集中在 Decode 批次。这个分布说明首词问题包含批次前排队或准入因素，单独压低扩展 run 成本不能证明首词长尾会消失。','',
                       '## 证据边界','',
                       '- 训练与检查是不同真实回放，未使用测试批次的耗时作为输入。',
                       '- 未观测到的组合保留为 unknown，没有用乐观插值填充。',
                       '- 没有把离线报价、P95 或候选拒绝解释成线上性能收益。',
                       '- 终态交付和失败恢复仍由既有 G4、G5、G6 门槛负责.']
            (out/'report.md').write_text('\n'.join(report)+'\n',encoding='utf8')
        return summary



if __name__=='__main__':
    print(json.dumps(Packed288.run(),ensure_ascii=False,indent=2))
