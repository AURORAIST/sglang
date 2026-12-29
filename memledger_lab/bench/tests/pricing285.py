"""Reconcile selected-step lookup and training lengths. Real observations only.
Replay native shape keys, never execute hypothetical requests or change service state.
"""
import importlib.util,sys
from collections import Counter,defaultdict
from statistics import median,mean
from real273 import Real273
ROOT = Real273.ROOT
require = Real273.require
sha = Real273.sha
rd = Real273.rd
save = Real273.save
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
from shape266 import Shape266
allowed = Shape266.allowed
OUT=ROOT/'docs/research/285-pricing-units'
MODULE='sglang.srt.memory.scheduler.service_plan'
KIND={'e':'calibration','f':'check'}


class Pricing285:
    Evidence277 = Evidence277
    Real273 = Real273
    Shape266 = Shape266
    Trial280 = Trial280
    Window278 = Window278
    Counter = Counter
    FOLDER = FOLDER
    KIND = KIND
    LABELS = LABELS
    M = M
    MODES = MODES
    MODULE = MODULE
    OUT = OUT
    ROOT = ROOT
    allowed = allowed
    defaultdict = defaultdict
    importlib = importlib
    link = link
    mean = mean
    median = median
    quant = quant
    rd = rd
    receipts = receipts
    require = require
    save = save
    sha = sha
    sys = sys

    @staticmethod
    def native():
        path=Pricing285.ROOT.parent/'sglang-0.5.16/python/sglang/srt/memory/scheduler/service_plan.py'
        dig=Pricing285.sha(path)
        for tag in Pricing285.KIND:
            info=Pricing285.rd(Pricing285.FOLDER/tag/'trial/loaded.json')['modules']
            Pricing285.require(info[Pricing285.MODULE]==dig,'actual loaded planner source differs')
        name='memt_measured_service_plan285'
        if name in Pricing285.sys.modules:
            mod=Pricing285.sys.modules[name]
            Pricing285.require(mod.__audit_digest__==dig,'loaded planner changed during audit')
            return mod.ServicePlanner,dig
        spec=Pricing285.importlib.util.spec_from_file_location(name,path)
        mod=Pricing285.importlib.util.module_from_spec(spec)
        Pricing285.sys.modules[name]=mod
        spec.loader.exec_module(mod)
        mod.__audit_digest__=dig
        return mod.ServicePlanner,dig



    class RoleIndex:
        """Join native request hashes to the observed merged-commit map."""
        def __init__(self,mapping,queries):
            self.mapping=mapping;self.queries=queries
        def is_commit(self,h):
            Pricing285.require((h in self.mapping)!=(h in self.queries),'missing or ambiguous role')
            return h in self.mapping



    @staticmethod
    def raw(tag,m,Planner):
        t=Pricing285.FOLDER/tag/'trial'
        rows,met,bs,pr,heads,pieces,outputs,cmap,choice,c,fs,z=Pricing285.receipts(t,m)
        q=Pricing285.link(rows,c,fs)
        planner=Planner(Pricing285.RoleIndex(cmap,q))
        gears=set(map(int,Pricing285.rd(t/'config.json')['MEMT_PREFILL_GRAPH_BS'].split()))
        Pricing285.require(gears==set(range(8,129)),'gear set')
        add={v[0]:v for v in z['adder278']}
        batch={x[0]:x[-1] for x in z['window274']['batch']}
        full={};initial={};cost={};pre={}
        for h,seq in choice.items():
            a=add[seq];v=next(r for r in heads[h] if r[0]==seq)
            raw_len=z['tx'][cmap[h]]['tokens'] if h in cmap else q[h][0]['input_tokens']
            Pricing285.require(a[1]==h and a[9] and a[5]==raw_len and raw_len>0,'input or handoff mismatch')
            i,n,limit=pieces[h][0]
            first=next(r for r in batch[i] if r[0]==h)
            Pricing285.require(first[2]==a[4] and first[3]==a[4] and first[5]==raw_len and first[4]-first[3]==n,'initial native span')
            expected=raw_len-a[4]
            Pricing285.require((h in cmap and limit==a[6]==128 and n==min(128,expected)) or
                (h not in cmap and limit is None and a[6] is None and expected==n),'unsupported initial extension')
            full[h]=raw_len;initial[h]=i;cost[h]=v[3];pre[h]=a[4]
        ans=[];members=[]
        for idx,p in sorted(pr.items()):
            native=batch[idx];b=bs[idx];roles=b[8];ids=[r[0] for r in native]
            Pricing285.require(roles==''.join(r[1] for r in native) and all(r[1] in ('C','Q') for r in native),'mixed decode')
            lengths=[r[4]-r[3] for r in native]
            Pricing285.require(all(n>0 for n in lengths) and sum(lengths)==b[9],'extension token total mismatch')
            first=[initial[h]==idx for h in ids]
            obs=planner._shape(ids,lengths)
            physical=round((b[4]-b[2])/Pricing285.M,6)
            Pricing285.require(physical>0,'batch clock')
            # Exact graph eligibility is checked against recorded configuration; gear is strictly an outcome.
            eligible=Pricing285.allowed(roles,sum(lengths),sum(lengths),gears,True,True)
            Pricing285.require(not p['gear'] or eligible,'graph replay outside eligibility')
            if len(ids)==1:
                h=ids[0]
                ans.append(dict(run=tag,arm=Pricing285.LABELS[Pricing285.MODES.index(m)],idx=idx,role=roles,first=first[0],full=full[h],
                      prefix=pre[h] if first[0] else None,tokens=lengths[0],key=obs,eligible=eligible,
                      gear=bool(p['gear']),duration_ms=physical,head_ms=cost[h]/Pricing285.M if first[0] else None))
            for h,n,is_new in zip(ids,lengths,first,strict=True):
                if not is_new:continue
                k_full=planner._shape([h],[full[h]])
                k_step=planner._shape([h],[n])
                kind='C' if h in cmap else 'Q'
                members.append(dict(run=tag,arm=Pricing285.LABELS[Pricing285.MODES.index(m)],role=kind,solo=len(ids)==1,
                    full=full[h],matched=pre[h],step=n,bucket_changed=k_step!=k_full,
                    input_bucket=k_full[-1],step_bucket=k_step[-1],
                    prefix_reused=pre[h]>0,needs_continuation=full[h]-pre[h]>n))
        Pricing285.require(len(members)==228 and sum(r['role']=='C' for r in members)==64,'coverage')
        return ans,members



    @staticmethod
    def estimates(train,test):
        # Only physical singleton expansion intervals supply labels. No decoding time is charged here.
        by=Pricing285.defaultdict(list);by_graph=Pricing285.defaultdict(list);by_first=Pricing285.defaultdict(list)
        for x in train:
            by[x['key']].append(x['duration_ms'])
            by_graph[x['key'],x['eligible']].append(x['duration_ms'])
            by_first[x['key'],x['eligible'],x['first']].append(x['duration_ms'])
        checks=[]
        for x in test:
            if not x['first']:continue
            k=x['key'];s=x['full'].bit_length();original=(k[0],1,s,s)
            vals=dict(full=by.get(original,[]),step=by.get(k,[]),step_graph=by_graph.get((k,x['eligible']),[]),
                      step_phase=by_first.get((k,x['eligible'],True),[]))
            out={a:x[a] for a in ('arm','idx','role','full','prefix','tokens','eligible','gear','duration_ms','head_ms')}
            out.update(key_mismatch=original!=k)
            for name,v in vals.items():
                out[name+'_count']=len(v)
                out[name+'_median']=round(Pricing285.median(v),6) if len(v)>=3 else None
                out[name+'_error']=round(abs(Pricing285.median(v)-x['duration_ms']),6) if len(v)>=3 else None
            checks.append(out)
        groups=[]
        for t in ('C','Q'):
            pieces=[v for v in checks if v['role']==t]
            for group,subset in [('all',pieces),('bucket_changed',[x for x in pieces if x['key_mismatch']]),
                        ('common',[x for x in pieces if min(x[k+'_count'] for k in ('full','step','step_graph','step_phase'))>=3]),
                        ('step_common',[x for x in pieces if min(x[k+'_count'] for k in ('step','step_graph','step_phase'))>=3])]:
                for variant in ('full','step','step_graph','step_phase'):
                    errors=[x[variant+'_error'] for x in subset if x[variant+'_error'] is not None]
                    groups.append(dict(role=t,scope=group,table=variant,total=len(subset),known=len(errors),
                        missing=len(subset)-len(errors),mae_ms=round(Pricing285.mean(errors),6) if errors else None,
                        abs_p50_ms=Pricing285.quant(errors,.5),abs_p95_ms=Pricing285.quant(errors,.95),abs_p99_ms=Pricing285.quant(errors)))
        return checks,groups



    @staticmethod
    def run(out=OUT):
        from gate282 import Gate282
        verify = Gate282.verify
        from attempt284 import Attempt284
        pinned = Attempt284.pinned
        SPEC = Attempt284.SPEC
        verify(Pricing285.rd(SPEC/'arrival_pins.json'));pinned()
        Planner,digest=Pricing285.native()
        arms=[];all_rows=[];members=[]
        for tag in Pricing285.KIND:
            for mode in Pricing285.MODES:
                rows,sel=Pricing285.raw(tag,mode,Planner);all_rows+=rows;members+=sel
                for t in ('C','Q'):
                    cases=[x for x in sel if x['role']==t]
                    arms.append(dict(run=tag,arm=Pricing285.LABELS[Pricing285.MODES.index(mode)],role=t,n=len(cases),
                        prefix_hits=sum(x['prefix_reused'] for x in cases),continues=sum(x['needs_continuation'] for x in cases),
                        input_step_mismatch=sum(x['full']!=x['step'] for x in cases),
                        bucket_changed=sum(x['bucket_changed'] for x in cases),solo=sum(x['solo'] for x in cases),
                        changed_solo=sum(x['bucket_changed'] and x['solo'] for x in cases),
                        changed_multi=sum(x['bucket_changed'] and not x['solo'] for x in cases)))
        checks,summary=Pricing285.estimates([x for x in all_rows if x['run']=='e'],[x for x in all_rows if x['run']=='f'])
        Pricing285.require(len(members)==8*228 and len(checks)==sum(v['solo'] for v in arms if v['run']=='f'),'calibration denominator')
        total=[]
        for t in ('Q','C'):
            selected=[v for v in arms if v['role']==t]
            total.append(dict(role=t,**{k:sum(v[k] for v in selected) for k in selected[0] if k not in ('role','arm','run')}))
        result=dict(native_source=digest,initial_members=total,calibration='e',check='f',same_plan=True,independent_trace=False,
                 single_first_checked=len(checks),eligible_fallback=sum(x['eligible'] and not x['gear'] for x in checks),
                 support=summary,preselection_prefix_available=False,estimator_only=True,online_performance_claim=False)
        if out is not None:
            Pricing285.save(out/'key_counts.csv',arms);Pricing285.save(out/'first_steps.csv',members);Pricing285.save(out/'singleton_check.csv',checks)
            Pricing285.save(out/'calibration.csv',summary);Pricing285.save(out/'summary.json',result)
        return result



if __name__=='__main__':
    r=Pricing285.run()
    print(r['initial_members'],r['single_first_checked'],r['eligible_fallback'])
    for x in r['support']:
        if x['scope']=='all':print(x['role'],x['table'],x['known'],x['missing'],x['mae_ms'],x['abs_p95_ms'])
