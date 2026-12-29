"""One controlled GPU ablation. Keep the native continuation owner and adder."""
import json
from pathlib import Path


def preserve_limit(*, remaining, native, shortened, graph_limit, page, queued,
                   token_budget, batch_limit, hybrid):
    """Only undo an internal one-step reduction that adds a future launch."""
    if (not queued or hybrid or type(page) is not int or page <= 0 or
            type(native) is not int or type(shortened) is not int or
            shortened != graph_limit or not 0 < shortened < native < remaining or
            native % page or shortened % page or token_budget < native or
            (batch_limit is not None and batch_limit < native)):
        return False
    whole = (remaining + native - 1) // native
    split = 1 + (remaining - shortened + native - 1) // native
    return split > whole


def install(s, root, *, enabled):
    from sglang.srt.managers.schedule_policy import PrefillAdder

    if type(enabled) is not bool:
        raise ValueError("explicit ablation arm required")
    base = s._get_new_batch_prefill_raw
    add = PrefillAdder.add_chunked_req
    planner = s.vdq.planner
    graph = s.tp_worker.model_runner.prefill_cuda_graph_runner
    log = (Path(root) / "limit_trial.jsonl").open("x", buffering=1)
    log.write(json.dumps(dict(enabled=enabled)) + "\n")
    incoming = None

    def prefill(*a, **kw):
        nonlocal incoming
        req = s.chunked_req
        incoming = req, getattr(req, "chunk_tokens_limit", None)
        try:
            return base(*a, **kw)
        finally:
            incoming = None

    def step(adder, req):
        if incoming is None or incoming[0] is not req or planner.decision_trace is None:
            return add(adder, req)
        cap = incoming[1]
        limit = getattr(req, "chunk_tokens_limit", None)
        w = planner.execution_window
        if (w is None or not w.prepare_guard or cap != w.commit or limit != 128 or
                cap <= limit or not s.vdq.is_commit(req) or req.rid not in s.memory._merged_commit
                or adder.dllm_config is not None):
            return add(adder, req)
        queued = [r.rid for r in s.waiting_queue if not s.vdq.is_commit(r)
                  and not getattr(r, "to_finish", None) and not r.finished()]
        remaining = len(req.full_untruncated_fill_ids) - len(req.prefix_indices)
        applicable = preserve_limit(
            remaining=remaining, native=cap, shortened=limit,
            graph_limit=getattr(graph, "max_num_tokens", None), page=adder.page_size,
            queued=queued, token_budget=int(adder.rem_total_tokens),
            batch_limit=adder.rem_chunk_tokens, hybrid=adder.is_hybrid_swa)
        chosen = cap if enabled and applicable else limit
        req.chunk_tokens_limit = chosen
        try:
            result = add(adder, req)
        finally:
            req.chunk_tokens_limit = limit
        log.write(json.dumps(dict(rid=req.rid, native=cap, short=limit, remaining=remaining,
                                  queued=queued, applicable=applicable, chosen=chosen,
                                  used=req.extend_range.length, continues=result is req)) + "\n")
        return result

    s._get_new_batch_prefill_raw = prefill
    PrefillAdder.add_chunked_req = step
