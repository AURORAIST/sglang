"""Closed-loop scheduler replay, no model execution or future scheduling information."""
import os,sys,json,hashlib,csv,heapq,time
from collections import Counter,defaultdict,deque
from types import SimpleNamespace as N
from pathlib import Path

from test_service223 import policy

from dataclasses import replace

class ReplayService223:
    Counter = Counter
    N = N
    Path = Path
    csv = csv
    defaultdict = defaultdict
    deque = deque
    hashlib = hashlib
    heapq = heapq
    json = json
    os = os
    policy = policy
    replace = replace
    sys = sys
    time = time

    @staticmethod
    def replay(folder,method, fixed_us=None, *, profile="fixed", gap_ms=55., trace=None, audit=None, placement=None):
        capacity = getattr(placement, "capacity", None)
        base=ReplayService223.Path(folder)
        meta=ReplayService223.json.loads((base/'plan.json').read_text())
        raw=(base/'plan.jsonl').read_bytes()
        assert ReplayService223.hashlib.sha256(raw).hexdigest()==meta['plan_sha256']
        streams=ReplayService223.defaultdict(ReplayService223.deque)
        for row in map(ReplayService223.json.loads,raw.splitlines()): streams[row['tenant']].append(row)
        for k in streams:streams[k]=ReplayService223.deque(sorted(streams[k],key=lambda x:x['arrival_ms']))
        assert method in {"joint", "previous", "joint218", "slo_first", "slack_fit","slot_fit"}
        p=ReplayService223.policy()
        p.params=ReplayService223.replace(p.params, objective=method if method in ("slo_first","slack_fit","slot_fit") else "joint218",
                         slo_profile=profile, gap_ms=gap_ms)
        from sglang.srt.memory.slo import ttft_budget_ms
        published={}
        budgets={}
        p.guard.params=p.params
        p._tenant_of=lambda sid:sid.split('#')[0]
        p._classify=lambda b:N(kind=b.kind,tokens=b.length)
        q=[];live=[];future=[];clock=0.;inc=0;ops=ReplayService223.Counter();stats=[];fees=ReplayService223.Counter()
        gpu={};host={};replica={};ver=ReplayService223.Counter();last={};freq=ReplayService223.Counter()
        def enqueue(k,i,at):
            nonlocal inc
            if not streams[k]:return
            row=streams[k][0];ev=row['events'][i]
            t=max(at,ev['at_ms']/1000)
            if ev.get('revisit_ms'): t=max(t,at+ev['revisit_ms']/1000.)
            inc+=1
            ReplayService223.heapq.heappush(future,(t,inc,k,i))
        for k in streams:enqueue(k,0,0.)
        def complete(r):
            k=r.tenant;s=r.sid
            assert gpu[s]==r.version
            if r.commit:
                ver[s]+=1;gpu[s]=ver[s];replica.pop(s,None)
                ops['commits']+=1
                published[s]=clock
            else:
                stats.append((k,r.rid,round(1000*(r.first-r.arrival),6),round(r.gap*1000,6)))
            if capacity is not None: capacity.release(r)
            p.on_abort(r);p.guard.on_abort(r)
            if trace:trace.done(r,clock)
            if r.i+1==len(streams[k][0]['events']):
                streams[k].popleft();gpu.pop(s);host.pop(s,None);replica.pop(s,None)
                enqueue(k,0,clock)
            else:enqueue(k,r.i+1,clock)
        def sample():
            p.set_clock(clock);p.guard.set_clock(clock)
            slots=ReplayService223.Counter(x.split('#')[0] for x in gpu)
            p.settle_resources(clock,slots,4,dict(fees));fees.clear()
            # Approximate KV holding with distinct 16-token blocks, no prefix aliases.
            pages={}
            for r in live:
                count=(r.n+len(r.output_ids)+15)//16
                pages.update({(r.rid,i):{r.tenant} for i in range(count)})
            p.pages.update(pages,16,clock,p)
        def advance(dt):
            nonlocal clock
            clock+=dt
            sample()
        def arrive():
            while future and future[0][0]<=clock+1e-10:
                a,idx,k,i=ReplayService223.heapq.heappop(future)
                row=streams[k][0];e=row['events'][i];sid=row['session_key']
                n=e['tokens'];r=ReplayService223.N(rid=f'{sid}@{i}',sid=sid,tenant=k,version=ver[sid],n=n,
                    origin_input_ids=range(n),output_ids=[],commit=e['op']=='commit',i=i,
                    gap=0.,arrival=a,priority=None)
                if not r.commit:
                    budgets[r.rid]=p.params.first_ms(r)
                if r.commit and i+1<len(row['events']):
                    nxt=row['events'][i+1]
                    if nxt['op']=='query' and not nxt.get('revisit_ms') and nxt['at_ms']/1000<=clock:
                        p.forecasts[sid]=([[r.version,1,1,n,120],[r.version+1,nxt['prompt_tokens'],64,0,int(ttft_budget_ms(nxt["tokens"],120,profile))]],"commit",None)
                        ops['version_plans']+=1
                p.arrival[r.rid]=a;p.guard.arrival[r.rid]=a
                q.append(r)
                if trace:trace.arrive(r,e,clock,published.get(sid),sid in gpu)
        def price():
            p.quotes={}
            held={r.sid for r in live}
            waiting={r.sid for r in q}
            candidates=[s for s in gpu if s not in held]
            def weight(s):
                return freq[s]/(freq[s]+1.)*.12/(.12+max(0.,clock-last.get(s,0.)))
            for r in q:
                s=r.sid
                if s in gpu:continue
                victim=None
                if len(gpu)>=4 and candidates:
                    victim=min(candidates,key=lambda x:(x in waiting,.02*(replica.get(x)!=gpu[x])+.02*weight(x),last.get(x,0.),x))
                blocked=len(gpu)>=4 and not candidates
                write=victim is not None and replica.get(victim)!=gpu[victim]
                p.quotes[r.rid]=dict(blocked=blocked,victim=victim,seconds=.02*(write+(s in host)))
        def decide():
            # Reproduce the former public schedule hooks, not a hand-coded surrogate.
            chosen=[]
            if not q:return chosen
            if method=='previous':
                p.order(q,plan_admission=True)
                for r in q:
                    if not p.admit(r,(*live,*chosen),q):continue
                    if p.protect_decode(live,chosen,r):break
                    chosen.append(r)
                    if len(chosen)==1:break
                for r in chosen:p.record_start(r)
            else:
                for r in p.planner.candidates(q,live,ReplayService223.N(can_run_list=chosen)):
                    chosen.append(r)
                    # One native extend per step in both arms. Actual GPU packing unknown.
                    break
                p.planner.dispatch(chosen or live,decode=not chosen)
            return chosen
        def observe(batch,kind,duration):
            b=ReplayService223.N(reqs=batch,kind=kind,length=max(r.n for r in batch))
            p.guard.observe_outputs(b,p)
            p.on_batch(b,duration)
        while future or q or live:
            if not q and not live:clock=max(clock,future[0][0])
            if q or future and future[0][0]<=clock+1e-10:sample();arrive()
            start=ReplayService223.time.perf_counter_ns();price()
            if placement is not None and q:
                placement.quote(p, clock, q, live, gpu, host, replica, freq, last)
            batch=decide()
            elapsed=ReplayService223.time.perf_counter_ns()-start
            if trace:trace.step(clock,q,live,batch,p.quotes,gpu,elapsed)
            ops['cpu_ns']+=elapsed;ops['decisions']+=1
            clock+=elapsed/1e9 if fixed_us is None else fixed_us/1e6
            if audit is not None:
                audit.begin(ops['decisions'], clock)
            if capacity is not None:
                capacity.account(q, batch, clock)
            if batch:
                r=batch[0];q.remove(r);s=r.sid
                if capacity is not None:
                    capacity.reserve(r, p.quotes.get(r.rid,{}), gpu, host, replica)
                if trace:trace.admit(r,clock)
                if s not in gpu:
                    if len(gpu)==4:
                        u=p.quotes[r.rid]['victim']
                        assert u in gpu and not any(x.sid==u for x in live)
                        if replica.get(u)!=gpu[u]:
                            advance(.02);fees[r.tenant]+=.02;ops['writes']+=1
                        if audit is not None:
                            audit.release(r, u, gpu[u], replica.get(u)!=gpu[u], clock)
                        host[u]=gpu.pop(u);replica.pop(u,None)
                        if capacity is not None: capacity.host_peak(host,replica)
                    if s in host:
                        assert host[s]==ver[s];advance(.02);replica[s]=host.pop(s);ops['reads']+=1
                        if audit is not None:
                            audit.action("restore", [r], clock)
                    gpu[s]=ver[s];sample()
                assert gpu[s]==r.version and len(gpu)<=4
                freq[s]+=1;last[s]=clock
                if trace:trace.start(r,clock)
                dt=.03 if getattr(r,"replay_extend_tokens",r.n)<=64 else .06
                advance(dt)
                if audit is not None:
                    audit.action("commit" if r.commit else "prefill", [r], clock)
                if r.commit:
                    observe([r],'commit',dt);advance(.02);p.ledger.charge(r.tenant,.02,clock)
                    if audit is not None:
                        audit.action("publish", [r], clock)
                    complete(r)
                else:
                    r.output_ids.append(0);r.first=r.last=clock;live.append(r)
                    observe([r],'prefill',dt)
                    if trace:trace.first(r,clock)
            elif live:
                advance(.012)
                if audit is not None:
                    audit.action("decode", live, clock)
                for r in live:
                    r.gap=max(r.gap,clock-r.last);r.last=clock;r.output_ids.append(0)
                observe(live,'decode',.012)
                for r in list(live):
                    if len(r.output_ids)==64:
                        live.remove(r);complete(r)
            else:
                if capacity is not None and future and capacity.can_wait(q):
                    # All queued sessions are new. Wait for an existing owner to
                    # resume, never force a spill or synthesize a missing event.
                    capacity.idle += 1
                    clock=max(clock,future[0][0])
                    continue
                if method!='previous':raise AssertionError(('stalled',len(q),clock,p.quotes))
                if not ops['empty_rounds']:ops['first_empty_ms']=round(clock*1000,4)
                ops['empty_rounds']+=1
                # Prior policy can reject the entire ready set. Recheck after one
                # millisecond of simulated scheduler time, without adding fake work.
                if ops['empty_rounds']>100000:raise AssertionError('no progress')
                advance(.001)
            assert len(live)<=8 and max(ReplayService223.Counter(r.tenant for r in live).values(),default=0)<=2
        if capacity is not None: capacity.finish(clock,replica)
        assert len(stats)==meta['counts']['query'] and ops['commits']==meta['counts']['commit']
        assert not q and not live and not gpu and not host
        assert sum(a>budgets[rid] or b>gap_ms for _,rid,a,b in stats)==sum(
            item["failed_queries"] for item in p.planner.service.values())
        return stats,dict(**ops,seconds=clock,slots=4,plan_sha256=meta['plan_sha256'],
            planner_counts=dict(p.planner.counters), observed_bad=sum(
                item["failed_queries"] for item in p.planner.service.values()),
            fixed_us=fixed_us, objective=p.params.objective, profile=profile, gap_ms=gap_ms,
            past_protection=p.planner.counters['past_protection'],
            collisions=p.planner.protected_collisions,search_ms=p.planner.snapshot()['search_ms'],accounted=len(stats))


    @staticmethod
    def comparison(folder,dest,fixed_us=None,arms=None):
        """Run one arm at a time. Use a new directory for every comparison."""
        folder,dest = ReplayService223.Path(folder), ReplayService223.Path(dest)
        dest.mkdir(parents=True,exist_ok=False)
        profiles=dict(strict=("slo_first","fixed",55.), gap=("slo_first","fixed",100.),
                      length=("slo_first","length",100.), fit=("slack_fit","length",100.),
                      strict_fit=("slack_fit","fixed",55.),
                      length120=("slo_first","length",120.), fit120=("slack_fit","length",120.))
        sequence=list(arms or profiles)
        for index,sc in enumerate(("day","skew","return")):
            # Reverse execution order in the middle scenario.
            for name in sequence if index%2==0 else sequence[::-1]:
                method,profile,gap=profiles[name]
                stats,t = ReplayService223.replay(folder/sc,method,fixed_us,profile=profile,gap_ms=gap)
                path=dest/(sc+"-"+name)
                with path.with_suffix(".csv").open("x",newline="") as f:
                    w=ReplayService223.csv.writer(f)
                    w.writerow(["tenant","id","ttft_ms","max_gap_ms"])
                    w.writerows(stats)
                path.with_suffix(".json").write_text(ReplayService223.json.dumps(t,indent=2))
                print(sc,name,len(stats)-t["observed_bad"],t["seconds"],flush=True)



    @staticmethod
    def main():
        if ReplayService223.sys.argv[1:2]==["--study"]:
            ReplayService223.comparison(*ReplayService223.sys.argv[2:4],float(ReplayService223.sys.argv[4]) if len(ReplayService223.sys.argv)>4 else None)
            return
        folder,dest=map(ReplayService223.Path,ReplayService223.sys.argv[1:3])
        dest.mkdir(parents=True,exist_ok=True)
        for scene in ['day','skew','return']:
            for method in ['joint218','slo_first']:
                stats,t=ReplayService223.replay(folder/scene,method,float(ReplayService223.sys.argv[3]) if len(ReplayService223.sys.argv)>3 else None)
                stem=dest/(scene+'-'+method)
                with stem.with_suffix('.csv').open('w',newline='') as f:
                    w=ReplayService223.csv.writer(f);w.writerow(['tenant','id','ttft_ms','max_gap_ms']);w.writerows(stats)
                stem.with_suffix('.json').write_text(ReplayService223.json.dumps(t,indent=2))
                print(scene,method,len(stats),sum(a<=120 and b<=55 for k,r,a,b in stats),t['seconds'],flush=True)

if __name__=='__main__':ReplayService223.main()

