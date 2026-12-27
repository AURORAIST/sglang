"""G2 CPU-only shadow. Replay ticks decide the trajectory. No write to the archive.

An instance here is a logical stream; no physical lease, instruction or peer
receipt can be recovered from a historical schedule. 'direct' means EXTEND
under the replay model only. A prerequisite is NOT an authorization to run it.
"""
import csv
import gzip
import hashlib
import io
import json
import math
import os
from collections import Counter
from sglang.srt.memory.scheduler.staged import Target, _recommend
from pathlib import Path
from types import SimpleNamespace as N

from retained236 import Retained, Trace, pages, replay, size
from sglang.srt.memory.resource.batch_capacity import Claim, Phase, sample
from sglang.srt.memory.scheduler.unified import Option, propose


def digest(data):
    return hashlib.sha256(data).hexdigest()


class TraceCheck(Trace):
    """Read the archive only to verify emitted steps, never to price a head."""
    def __init__(self, previous):
        self.rows = {}
        self.log = self
        self.reference = csv.reader(previous)
        assert next(self.reference)[-1] == 'cpu_ns'
        self.n = 0

    def writerow(self, values):
        self.n += 1
        old = next(self.reference)[:-1]
        current = list(map(str, values[:-1]))
        assert old == current, (self.n, old, current)


class Shadow(Retained):
    def __init__(self, scene, log):
        super().__init__('control', log)
        self.scene = scene
        self.c = Counter()
        self.cross = Counter()
        self.staged = Counter()
        self.staged_reasons = Counter()
        self.staged_hash = hashlib.sha256()
        self.paths = Counter()
        self.by_rid = {}
        self.sequence = hashlib.sha256()

    def quote(self, p, now, queue, live, gpu, host, replica, freq, last):
        super().quote(p, now, queue, live, gpu, host, replica, freq, last)
        if not hasattr(self, 'original'):
            self.original = p.planner._select
            p.planner._select = self.compare
        self.context = p, gpu, host, replica

    def snapshot(self, live):
        # Only counters represented by this historical executor: no native
        # request-row / PrefillAdder / auxiliary Mamba buffer assumptions.
        p, gpu, host, replica = self.context
        slots, kv = self.check()
        pinned = {r.sid for r in live}
        assert (self.limits.mamba, self.limits.kv, self.limits.host) == (3, 65536, 40)
        pool = N(max_published=4, max_commits=1,
                 snapshot=lambda: dict(free_slots=5-len(gpu),
                     published_allocated=len(gpu), candidate_allocated=0))
        mgr = N(active={}, pending_close=set(), cold=host, gpu=pool,
                host=N(max_slots=40, used_slots=lambda: len(host)+len(replica)))
        w = N(residency=mgr, has_active_request=pinned.__contains__, transactions={})
        holder = N(mamba_allocator=N(available_size=lambda: 3-slots))
        allocator = N(available_size=lambda: 65536-kv)
        cache = N(req_to_token_pool=holder, token_to_kv_pool_allocator=allocator)
        mem = N(_streaming_cache=lambda: cache, runtime=N(worker_sessions=w),
                publishing=set(), invalidation_pending=set(), pending_commit=set(),
                can_evict=lambda s: s not in pinned,
                get_published_version=lambda sid: gpu.get(sid, host.get(sid, 0)))
        barrier = N(instance_of=lambda sid: self.scene+'|'+sid, unsettled=set(),
                    scheduler=N(memory=mem))
        epoch = self.c['comparisons']
        return barrier, sample(mgr, epoch, holder=holder, kv=allocator)

    def option(self, h, b, snap):
        p, gpu, host, replica = self.context
        r, sid = h.req, h.session
        inst = b.instance_of(sid)
        assert r.version == b.scheduler.memory.get_published_version(sid)
        own = self.idle_state.get(sid) if not h.commit else None
        if own:
            assert own[0] == r.version and self.logical[sid] == own[:2]
        prior = pages(own[1]) if own else 0
        claim = Claim((sid, inst, r.rid), dict(kv=max(0, size(r)-prior), mamba=int(not own)))
        phase = Phase('extend', snap.epoch, {0:snap}, {0:[claim]})
        path = []
        # Order from the frozen serial executor. The plan can need multiple
        # actions. No held victim is added to the sample's free counters.
        if self.victims[r.rid]:
            path.append('reclaim')
        if sid not in gpu:
            if p.quotes.get(r.rid, {}).get('victim') is not None:
                path.append('evict')
            path.append('restore' if sid in host else 'materialize')
        if h.commit:
            path.append('begin')
        service = p.service_path(r)
        assert abs(service.total-h.charge) < 1e-12
        o = Option(h, inst, r.version, (phase,), service, bool(own), True,
                   dependency=path[0] if path else None,
                   transaction=("model:"+r.rid if h.commit else None))
        return o, tuple(path)

    def target(self, b, o):
        h = o.head
        sid = (self.victims[h.req.rid][0] if o.dependency == 'reclaim' else
               h.victim if o.dependency == 'evict' else h.session)
        return Target(sid, b.instance_of(sid), b.scheduler.memory.get_published_version(sid))

    def probe(self, b, o, target):
        # Model-level evidence only. The public native path never calls this.
        p, gpu, host, replica = self.context
        a, sid = o.dependency, target.session
        if a == 'reclaim':
            v,n,stamp = self.idle_state[sid]
            assert self.logical.get(sid) == (v,n) and v == target.version
            assert sid not in self.dropped and sid != o.head.session
            return ('model-idle', v, n, stamp), {}
        if a == 'evict':
            assert sid in gpu and sid != o.head.session
            write = replica.get(sid) != gpu[sid]
            return ('model-gpu', gpu[sid], write), {'host': int(write)}
        if a == 'restore':
            assert sid in host and sid not in gpu
            return ('model-host', host[sid]), {'device':1, 'published':1}
        if a == 'materialize':
            assert sid not in host and sid not in gpu
            return ('model-empty',), {'device':1, 'published':1}
        if a == 'begin':
            assert sid in gpu and o.head.commit
            return ('model-published', gpu[sid]), {'device':1, 'candidate':1}
        raise AssertionError(a)

    def compare(self, heads, live, selected, now, allow_decode):
        assert heads and not selected and allow_decode
        p, _, _, _ = self.context
        h = self.original(heads, live, selected, now, allow_decode)
        state = (p.planner.counters.copy(), dict(p.planner.last_score),
                 p.planner.protected_collisions, dict(p.planner.missed))
        c = self.c
        c['comparisons'] += 1
        c['head_visits'] += len(heads)
        b, snap = self.snapshot(live)
        options, paths = zip(*(self.option(x, b, snap) for x in heads))
        by_id = {o.head.req.rid: path for o, path in zip(options, paths)}
        out = propose(p.planner, b, options, ranks=(0,), epoch=snap.epoch,
                      now=now, live=live, decode_ready=True)
        staged = _recommend(p.planner, b, options, ranks=(0,), epoch=snap.epoch,
                            now=now, live=live, decode_ready=True, probe=self.probe,
                            targets={o.head.req.rid:self.target(b,o) for o in options
                                     if o.dependency})
        assert state == (p.planner.counters, p.planner.last_score,
                         p.planner.protected_collisions, p.planner.missed)
        assert len(out.reasons) == len(heads)
        for rid, reason in out.reasons:
            assert reason == (by_id[rid] or ('ready',))[0], (reason, by_id[rid])
        if out.selected:
            assert out.recheck(b, options, ranks=(0,), epoch=snap.epoch) == out
        expected = h.req.rid if h else None
        chosen = out.selected[2] if out.selected else None
        src = ('commit' if h.commit else 'prefill') if h else 'decode'
        kind = (by_id[expected] or ('direct',))[0] if h else 'decode'
        if h:
            self.by_rid[expected] = kind
            self.paths['>'.join(by_id[expected]) or 'direct'] += 1
            c['issued'] += 1
            c['multiple_prerequisites'] += int(len(by_id[expected]) > 1)
        proposed = staged.selected[2] if staged.selected else None
        want = kind if kind != 'direct' else src
        self.staged[staged.action] += 1
        for _, why in staged.reasons:
            self.staged_reasons[why] += 1
        c['staged_same_owner'] += int(proposed == expected)
        c['staged_same_step'] += int(proposed == expected and staged.action == want)
        c['staged_idle_wait'] += int(not live and staged.action == 'wait')
        c['staged_wrong_extend'] += int(staged.action in ('prefill','commit')
                                        and bool(by_id[proposed]))
        self.staged_hash.update(json.dumps([now,proposed,staged.action,staged.target,
                                           staged.witness],separators=(',',':')).encode())
        same = expected == chosen and src == out.outcome
        if not any(paths):
            assert same, (expected, chosen, src, out)
            c['all_direct'] += 1
        c['same_action'] += int(same)
        c['different_action'] += int(not same)
        c['no_live_wait'] += int(not live and out.outcome == 'wait')
        c['wait_with_live'] += int(bool(live) and out.outcome == 'wait')
        self.cross[kind, 'same' if same else out.outcome] += 1
        self.sequence.update(json.dumps([now,expected,src,chosen,out.outcome,
                                         out.reasons],separators=(',',':')).encode())
        return h


def compare_csv(path, fields, rows):
    buf = io.StringIO(newline='')
    w = csv.writer(buf)
    w.writerow(fields)
    w.writerows(rows)
    return verify(path, buf.getvalue().encode())


def verify(path, raw):
    assert raw == path.read_bytes(), path
    return digest(raw)


def run(scene, folder, ref):
    prior = json.loads(ref.with_suffix('.json').read_text())
    assert digest((folder/'plan.jsonl').read_bytes()) == prior['plan_sha256']
    assert (prior['objective'], prior['profile'], prior['gap_ms'], prior['fixed_us']) == (
        'slack_fit', 'length', 120., 10.)
    actions = io.StringIO(newline='')
    log = csv.writer(actions)
    log.writerow('trigger action session version prefix freed_tokens freed_slots'.split())
    s = Shadow(scene, log)
    with gzip.open(ref.with_suffix('.steps.gz'), 'rt') as prev:
        t = TraceCheck(prev)
        stats, m = replay(folder, 'slack_fit', 10., profile='length', gap_ms=120.,
                          trace=t, placement=s)
        assert next(t.reference, None) is None and t.n == prior['decisions']
    for k in ('planner_counts','observed_bad','seconds','commits','plan_sha256','decisions'):
        assert m[k] == prior[k], k
    fields = list(next(iter(t.rows.values())))
    hashes = dict(queries=compare_csv(ref.with_suffix('.csv'), ['tenant','id','ttft_ms','max_gap_ms'], stats),
                  events=compare_csv(ref.with_suffix('.events'), fields,
                      ([r[k] for k in fields] for r in t.rows.values())),
                  actions=verify(ref.with_suffix('.actions'), actions.getvalue().encode()))
    assert s.c['issued'] == len(s.by_rid) == len(t.rows) == 5000
    assert s.c['comparisons'] == prior['planner_counts']['slo_comparisons']
    assert s.c['wait_with_live'] == 0
    assert s.c['staged_same_step'] == s.c['comparisons']
    assert s.c['staged_idle_wait'] == s.c['staged_wrong_extend'] == 0
    assert s.staged_reasons == {'ready':s.c['head_visits']}
    # Tail audit only after the trajectory has been fixed and verified.
    blocked, tail_blocks = Counter(), Counter()
    for _, rid, ttft, _ in stats:
        by_reason = s.wait.get(rid,{})
        assert abs(sum(by_reason.values())-t.rows[rid]['capacity']) < 1e-7
        blocked.update({k: v*1000 for k,v in by_reason.items()})
    ordered = sorted(stats, key=lambda x: x[2])
    p99 = ordered[math.ceil(.99*len(ordered))-1][2]
    tail = [r for r in stats if r[2]>=p99]
    parts, kinds = Counter(), Counter()
    for _, rid, ttft, _ in tail:
        r = t.rows[rid]
        values = dict(unseen=r['seen']-r['release'], capacity=r['capacity'],
                      nonresident=r['placement'], ready=r['ready'], decision=r['decision'],
                      transfer=r['start']-r['admit'], compute=r['first']-r['start'])
        assert abs(1000*sum(values.values()) - ttft) < 1e-5
        assert abs(sum(r[k+'_wait'] for k in ('decode','prefill','commit')) -
                   sum(values[k] for k in ('capacity','nonresident','ready'))) < 1e-7
        parts.update({k:max(v,0.)*1000/len(tail) for k,v in values.items()})
        for k in ('decode','prefill','commit'):
            parts['by_'+k] += r[k+'_wait']*1000/len(tail)
        kinds[s.by_rid[rid]] += 1
        tail_blocks.update({k:v*1000/len(tail) for k,v in s.wait.get(rid,{}).items()})
    assert abs(parts['capacity'] - sum(tail_blocks.values())) < 1e-4
    row = dict(scene=scene, staged=s.staged, staged_reasons=s.staged_reasons,
               staged_hash=s.staged_hash.hexdigest(), tail_blocks_ms=tail_blocks,
               query_blocks_total_ms=blocked, plan=prior['plan_sha256'], hashes=hashes, stats=s.c,
               paths=s.paths, cross={'/'.join(k):v for k,v in s.cross.items()},
               sequence=s.sequence.hexdigest(), steps=t.n, queries=len(stats),
               p99_ms=p99, tail_n=len(tail), tail_mean_ms=sum(r[2] for r in tail)/len(tail),
               tail_ms=parts, tail_kind=kinds, historical_bad=m['observed_bad'])
    print('G2REAL',json.dumps(row,sort_keys=True),flush=True)


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or not __debug__:
        raise RuntimeError('Run CPU only, with assertions enabled')
    archive = Path('../experiment-runs/vdq249/control')
    for scene in ('day','skew','return'):
        ref = archive/scene
        needed = json.loads(ref.with_suffix('.json').read_text())['plan_sha256']
        plan = next(path.parent for path in sorted(archive.parent.parent.glob(
            'timeline-real-*/'+scene+'/plan.jsonl')) if digest(path.read_bytes()) == needed)
        run(scene, plan, ref)


if __name__ == '__main__':
    main()
