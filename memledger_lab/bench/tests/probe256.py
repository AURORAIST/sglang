"""Explicit opt-in, one host-side recorder per isolated experiment rank."""
from collections import deque
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
import json, time, gc

class Probe256:
    Path = Path
    contextmanager = contextmanager
    deque = deque
    gc = gc
    json = json
    time = time
    wraps = wraps

    class Recorder:
        def __init__(self, rank, threshold_ms=250, clock=time.monotonic_ns,
                     cpu=time.thread_time_ns):
            if threshold_ms <= 0:
                raise ValueError("threshold must be positive")
            self.rank, self.threshold = int(rank), int(threshold_ms*1_000_000)
            self.clock, self.cpu = clock, cpu
            self.history, self.triggers, self.collections = Probe256.deque(maxlen=16), Probe256.deque(maxlen=32), Probe256.deque(maxlen=64)
            self.last = None
            self.total = self.errors = self.gc_count = 0
            self.anchor = (self.clock(),Probe256.time.time_ns(),self.clock())
            self.gc_start = None

        def gc_event(self, phase, info):
            now = self.clock()
            if phase == 'start':
                self.gc_start = now
            elif self.gc_start is not None:
                if now-self.gc_start >= 10_000_000:
                    self.collections.append((self.gc_start,now,info.get('generation')))
                    self.gc_count += 1
                self.gc_start = None

        def record(self, name, begin, end, cpu_ns, batch=None, error=False):
            fid = getattr(batch,'forward_iter',None)
            mode = getattr(getattr(batch,'forward_mode',None),'name',None)
            event = (name, begin, end, cpu_ns, fid if type(fid)==int else None,
                     mode[:32] if isinstance(mode,str) else None, error)
            idle = begin-self.last if self.last is not None else 0
            # Record both real work spans and time outside the instrumented calls.
            if max(end-begin,idle) >= self.threshold or error:
                self.triggers.append(dict(before=list(self.history),event=event,
                                          outside_ns=idle,after=[]))
                self.total += 1
            for incident in reversed(self.triggers):
                if len(incident['after']) == 8:
                    break
                if incident['event'] is not event:
                    incident['after'].append(event)
            self.history.append(event)
            self.last = end

        def dump(self, path):
            payload = dict(rank=self.rank,anchor=self.anchor,
                end_anchor=(self.clock(),Probe256.time.time_ns(),self.clock()),threshold_ns=self.threshold,
                fields=['phase','start_ns','end_ns','thread_cpu_ns','forward_iter','mode','error'],
                triggered=self.total,overwritten=self.total-len(self.triggers),errors=self.errors,
                windows=list(self.triggers),gc_spans=list(self.collections),gc_total=self.gc_count)
            raw = Probe256.json.dumps(payload,separators=(',',':'),allow_nan=False).encode()
            if len(raw)>524288:
                raise ValueError('trace budget exceeded')
            with Probe256.Path(path).open('xb') as f:
                f.write(raw)
            return len(raw)


    @staticmethod
    def _wrap(fn, phase, rec):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            begin = rec.clock()
            cpu = rec.cpu()
            error = True
            try:
                value = fn(*args, **kwargs)
                error = False
                return value
            finally:
                try:
                    end = rec.clock()
                    delta = rec.cpu()-cpu
                    batch = None
                    if phase in ('run_batch','process_batch_result'):
                        batch = args[0] if args else kwargs.get('batch')
                    rec.record(phase,begin,end,delta,batch,error)
                except Exception:
                    rec.errors += 1
        return wrapped


    @staticmethod
    def _slot_hook(obj,name,rec):
        cls=type(obj)
        original=getattr(cls,name)
        wrapped=Probe256._wrap(getattr(obj,name),name,rec)
        @wraps(original)
        def dispatch(instance,*args,**kwargs):
            if instance is obj:
                return wrapped(*args,**kwargs)
            return original(instance,*args,**kwargs)
        return cls,original,dispatch


    @staticmethod
    @contextmanager
    def observe(scheduler,rec):
        """Wrap an instance only. Always restore inherited/overridden methods."""
        undo = []
        callback = rec.gc_event
        try:
            for obj,name in [(scheduler.request_receiver,'recv_requests'),
                             (scheduler,'process_input_requests'),
                             (scheduler,'get_next_batch_to_run'),
                             (scheduler,'run_batch'),(scheduler,'process_batch_result')]:
                if hasattr(obj,'__dict__') and not hasattr(type(obj),'__dataclass_params__'):
                    original = getattr(obj,name)
                    hook = Probe256._wrap(original,name,rec)
                else:
                    obj,original,hook=Probe256._slot_hook(obj,name,rec)
                own = name in vars(obj)
                setattr(obj,name,hook)
                undo.append((obj,name,own,original,hook))
            Probe256.gc.callbacks.append(callback)
            yield rec
        finally:
            if callback in Probe256.gc.callbacks:
                Probe256.gc.callbacks.remove(callback)
            for obj,name,own,original,hook in reversed(undo):
                if getattr(obj,name,None) is hook:
                    if own: setattr(obj,name,original)
                    else: delattr(obj,name)

