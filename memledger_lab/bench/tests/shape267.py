"""Identical query shapes in all arms. Publish advisory hints after native chunk receipts."""
from functools import wraps
import socket,time
from shape266 import Shape266 as shape266
from shape266 import Shape266
attach = Shape266.attach
from route257 import Route257
key = Route257.key
class Shape267:
    Route257 = Route257
    Shape266 = Shape266
    attach = attach
    key = key
    shape266 = shape266
    socket = socket
    time = time
    wraps = wraps

    @staticmethod
    def install(s,root):
        from sglang.srt.memory.runtime.worker_sessions import WorkerSessions
        from trace263 import Trace263 as trace263
        Shape267.shape266.expanded=lambda phase:phase in trace263.MODES or phase=='probe_graph'
        Shape267.shape266.install(s,root)
        sock=Shape267.socket.socket(Shape267.socket.AF_UNIX,Shape267.socket.SOCK_DGRAM);sock.setblocking(False)
        path=str(root/'progress.sock')
        def emit(self,record):
            k=Shape267.key(self.transactions[record.request.session].id)
            rest=record.request.length-record.written
            try:sock.sendto(f'{k} {rest} {Shape267.time.monotonic_ns()}'.encode('ascii'),path)
            except (FileNotFoundError,BlockingIOError,ConnectionRefusedError):pass
        old=WorkerSessions.advance
        @wraps(old)
        def advance(self,rid,count):
            v=old(self,rid,count)
            record=self.requests[rid]
            if record.request.operation=='commit':emit(self,record)
            return v
        WorkerSessions.advance=advance
        back=WorkerSessions.rewind
        @wraps(back)
        def rewind(self,rid):
            v=back(self,rid)
            if rid in self.requests:emit(self,self.requests[rid])
            return v
        WorkerSessions.rewind=rewind

