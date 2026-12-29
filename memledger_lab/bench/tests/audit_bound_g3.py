"""Offline first-observation feasibility audit of two fixed CPU traces.

Historical outcomes are joined only after all lower bounds have been computed.
No logits or prompts, no scheduling feedback, no GPU access.
"""
import base64
import csv
import gzip
import hashlib
import io
import json
import math
from collections import Counter
from pathlib import Path
from sglang.srt.memory.scheduler.release_bound import first_token_floor
from sglang.srt.memory.slo import ttft_budget_ms


class AuditBoundG3:
    Counter = Counter
    Path = Path
    base64 = base64
    csv = csv
    first_token_floor = first_token_floor
    gzip = gzip
    hashlib = hashlib
    io = io
    json = json
    math = math
    ttft_budget_ms = ttft_budget_ms

    @staticmethod
    def read(path):
        with path.open() as f:
            return {r['id']:r for r in AuditBoundG3.csv.DictReader(f)}



    @staticmethod
    def audit(path):
        meta = AuditBoundG3.json.loads(path.with_suffix('.json').read_text())
        assert (meta['fixed_us'],meta['profile'],meta['gap_ms'],meta['objective']) == (
            10.,'length',120.,'slack_fit')
        events = AuditBoundG3.read(path.with_suffix('.events'))
        active, seen, first, waves, bound = {}, set(), {}, AuditBoundG3.Counter(), {}
        prev, occupancy, rounds = set(), AuditBoundG3.Counter(), 0
        # The only per-request metadata consumed at observation are release, n
        # and operation. Future measured latencies never enter the bound.
        with AuditBoundG3.gzip.open(path.with_suffix('.steps.gz'),'rt') as f:
            for row in AuditBoundG3.csv.DictReader(f):
                now = float(row['time'])
                live = row['live'].split()
                assert set(live) == set(active) and len(live)<=3
                blocked = set(row['blocked'].split())
                eligible = set(row['eligible'].split())
                assert not blocked & eligible
                if len(live)==3:
                    assert not eligible
                for rid in blocked | eligible:
                    r = events[rid]
                    if int(r['commit']):
                        continue
                    released = float(r['release'])
                    assert now + 1e-10 >= released
                    t = max(now,released)  # replay arrival tolerance
                    # Count only live non-preemptive owners. Idle cache is treated
                    # as instantly reclaimable. Omit all transfers and contention.
                    remaining = [64-active[x] for x in live]
                    floor = AuditBoundG3.first_token_floor(observed=t, released=released, service=.03001,
                        free=3-len(live), need=1, remaining=remaining, step=.01201,
                        nonpreemptive=True, synchronous=True)
                    assert floor is not None
                    budget = AuditBoundG3.ttft_budget_ms(int(r['n']),120,'length')
                    size = len(live)
                    if rid not in seen:
                        first[rid] = (budget, (t-released)*1000, size,
                            min(remaining) if size==3 else 0, floor*1000, now)
                        seen.add(rid)
                    if rid in blocked:
                        occupancy[size] += 1
                        waves[rid] += int(rid not in prev)
                    bound[rid] = max(bound.get(rid,0.),floor*1000)
                prev = blocked
                kind = row['action']
                if kind=='prefill':
                    assert row['batch'] not in active
                    active[row['batch']] = 1
                elif kind=='decode':
                    assert live and row['batch'].split()==live
                    for rid in live:
                        active[rid] += 1
                        if active[rid]==64:
                            del active[rid]
                else:
                    assert kind=='commit'
                rounds += 1
        assert not active and rounds==meta['decisions']
        results = AuditBoundG3.read(path.with_suffix('.csv'))
        assert set(results)==seen and len(results)==3584
        assert set(occupancy) <= {3}, occupancy
        p99 = sorted(float(r['ttft_ms']) for r in results.values())[AuditBoundG3.math.ceil(.99*len(results))-1]
        table, counts = {}, AuditBoundG3.Counter()
        for rid,r in results.items():
            budget,age,n,rounds0,lb,when = first[rid]
            assert abs(when-float(events[rid]['seen']))<1e-7
            ttft,gap = float(r['ttft_ms']),float(r['max_gap_ms'])
            assert bound[rid]<=ttft+1e-5, (rid, bound[rid], ttft)
            late,stall = ttft>budget, gap>120.
            impossible = lb>budget+1e-5
            assert not impossible or late
            if not late:
                why = 'gap_only' if stall else 'met'
            elif age+.03001*1000>budget+1e-5:
                why = 'visibility_service'
            elif impossible:
                why = 'pinned_at_first'
            elif n==3:
                why = 'open_bound_full'
            else:
                why = 'open_bound_other'
            counts[why] += 1
            counts['first_full'] += n==3
            counts['ttft_late'] += late
            counts['gap_late'] += stall
            counts['both_late'] += late and stall
            counts['miss'] += late or stall
            counts['blocked_ever'] += waves[rid]>0
            counts['reblocked'] += waves[rid]>1
            counts['ttft_reblocked'] += waves[rid]>1 and late
            if ttft>=p99:
                counts['tail_'+why] += 1
                counts['tail_reblocked'] += waves[rid]>1
                counts['tail_first_full'] += n==3
            table[rid]=(r['tenant'],budget,round(age,6),n,rounds0,round(lb,6),waves[rid],
                        ttft,gap,why,int(late or stall),int(ttft>=p99))
        assert counts['miss']==meta['observed_bad']
        return table, counts, meta['plan_sha256']



    @staticmethod
    def main(*, export=False):
        root = AuditBoundG3.Path('../experiment-runs/vdq249')
        buf=AuditBoundG3.io.StringIO(newline='')
        writer=AuditBoundG3.csv.writer(buf)
        cols='unseen_ms live min_rounds floor_ms block_waves ttft_ms gap_ms group miss tail'.split()
        writer.writerow(['scene','request','tenant','budget_ms']+
                        [arm+'_'+k for arm in ('control','joint') for k in cols]+['pair'])
        pairs = AuditBoundG3.Counter()
        for scene in ('day','skew','return'):
            a,ca,h1=AuditBoundG3.audit(root/'control'/scene)
            b,cb,h2=AuditBoundG3.audit(root/'joint'/scene)
            assert set(a)==set(b) and h1==h2
            for rid in sorted(a):
                assert a[rid][:2]==b[rid][:2]
                label={(1,0):'saved',(0,1):'lost',(0,0):'both_met',(1,1):'both_missed'}[
                    a[rid][-2],b[rid][-2]]
                pairs[label]+=1
                if label in ('saved','lost'):
                    pairs[label+'__'+(a if label=='saved' else b)[rid][-3]] += 1
                writer.writerow([scene,rid,*a[rid],*b[rid][2:],label])
            print('G3BOUND',AuditBoundG3.json.dumps(dict(scene=scene,control=ca,joint=cb,plan=h1),
                  sort_keys=True),flush=True)
        assert pairs['saved']==18 and pairs['lost']==17
        raw=buf.getvalue().encode()
        print('G3PAIRS',AuditBoundG3.json.dumps(pairs,sort_keys=True),AuditBoundG3.hashlib.sha256(raw).hexdigest())
        if export:
            print('G3DATA',AuditBoundG3.base64.b64encode(AuditBoundG3.gzip.compress(raw,mtime=0)).decode())

