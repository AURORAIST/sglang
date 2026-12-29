"""TP1 experiment observer for the native continuation boundary. No CUDA calls."""
import json
from pathlib import Path
from time import monotonic_ns


def install(s, root):
    from sglang.srt.managers.schedule_policy import PrefillAdder
    from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import PrefillCudaGraphRunner

    planner = s.vdq.planner
    sessions = s.memory.runtime.worker_sessions
    runner = s.tp_worker.model_runner.prefill_cuda_graph_runner
    out = (Path(root) / "boundary.jsonl").open("x", buffering=1)
    left = 4096
    current = None
    original = PrefillAdder.add_chunked_req
    can = PrefillCudaGraphRunner.can_run_graph
    execute = PrefillCudaGraphRunner.execute
    run = s.run_batch
    old_hint = getattr(s, "_memt_prepare_probe", None)

    def record(row):
        nonlocal left
        if left < 0:
            return
        try:
            out.write(json.dumps(row if left else {"error":"limit"}, separators=(",",":")) + "\n")
            left -= 1
        except Exception:
            left = -1

    def before(adder, req):
        now = monotonic_ns()
        queued = [r.rid for r in s.waiting_queue if not s.vdq.is_commit(r)]
        pending = {}
        for i, rec in sessions.requests.items():
            if rec.request.operation != "query" or getattr(rec, "complete", False):
                continue
            times = planner.window_times.get(i)
            if times and times[1] is not None and times[2] is None and i not in queued:
                pending[i] = round(now - 1e9*times[1])
        return dict(kind="step", time=now, rid=req.rid, queued=queued, pending=pending,
                    merged=req.rid in s.memory._merged_commit, bound=req.chunk_tokens_limit,
                    total=len(req.full_untruncated_fill_ids), prefix=len(req.prefix_indices),
                    page=adder.page_size, batch_limit=adder.rem_chunk_tokens,
                    total_budget=int(adder.rem_total_tokens), hybrid=bool(adder.is_hybrid_swa),
                    graph_max=getattr(runner,"max_num_tokens",None),
                    active=[r.rid for r in s.running_batch.reqs] if getattr(s,"running_batch",None) else [])

    def add(adder, req):
        row = None
        if planner.decision_trace is not None and s.vdq.is_commit(req):
            try:
                row = before(adder,req)
            except Exception as exc:
                record({"error":repr(exc)})
        result = original(adder,req)
        if row is not None:
            row.update(added=any(x is req for x in adder.can_run_list),
                       used=getattr(req.extend_range,"length",None), continues=result is req)
            record(row)
        return result

    def hint(stamp, item, req, bound):
        if planner.decision_trace is not None:
            record(dict(kind="hint",time=stamp,rid=req.rid,query=item[0],prior_limit=bound,
                        age_ns=stamp-round(item[1]*1e9)))
        if old_hint is not None:
            old_hint(stamp,item,req,bound)

    def check(self, batch, *args, **kwargs):
        ok = can(self,batch,*args,**kwargs)
        if current is not None and self is runner:
            current["eligible"] = bool(ok)
        return ok

    def replay(self, batch, *args, **kwargs):
        if current is not None and self is runner:
            current["replay"] = True
        return execute(self,batch,*args,**kwargs)

    def launch(batch,*args,**kwargs):
        nonlocal current
        if planner.decision_trace is None or batch.forward_mode.is_decode():
            return run(batch,*args,**kwargs)
        current = dict(kind="path",eligible=None,replay=False)
        try:
            return run(batch,*args,**kwargs)
        finally:
            current["batch"] = batch.forward_iter
            record(current)
            current = None

    PrefillAdder.add_chunked_req = add
    PrefillCudaGraphRunner.can_run_graph = check
    PrefillCudaGraphRunner.execute = replay
    s._memt_prepare_probe = hint
    s.run_batch = launch
