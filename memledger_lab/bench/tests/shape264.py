"""Use an existing captured shape only for a single request with its full live length."""
from functools import wraps
from trace263 import Trace263 as trace263
from trace263 import Trace263
attach = Trace263.attach
class Shape264:
    Trace263 = Trace263
    attach = attach
    trace263 = trace263
    wraps = wraps

    @staticmethod
    def allowed(roles,valid,physical,gears,write_ok,query_ok):
        if type(valid)!=int or valid!=physical or valid<=0 or valid not in gears:return False
        if roles=='C':return bool(write_ok and valid==128)
        if roles=='Q':return bool(query_ok)
        return False


    @staticmethod
    def install(s,root):
        from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import PrefillCudaGraphRunner as Runner
        from sglang.srt.memory.runtime.prefill_graph import live_prefill_tokens
        Shape264.trace263.install(s,root)
        native=Runner.can_run_graph
        # A failed query-only proof may never change a measured query.
        # The probe label itself is allowed to exercise the isolated test path.
        existing=Shape264.trace263.route
        def route(label,roles,enabled):
            if label in Shape264.trace263.MODES and roles=='Q' and not (root/'query.ok').exists():return 'fallback'
            return existing(label,roles,enabled)
        Shape264.trace263.route=route
        @wraps(native)
        def gate(self,batch):
            if len(batch.rids or [])!=1:return False
            rid=batch.rids[0]
            wr=rid in s.memory._merged_commit
            roles='C' if wr else 'Q' if '|query|' in rid else '?'
            try:valid=live_prefill_tokens(batch)
            except ValueError:return False
            if not Shape264.allowed(roles,valid,len(batch.input_ids),self.capture_num_tokens,True,True):return False
            return native(self,batch)
        Runner.can_run_graph=gate

