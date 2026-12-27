"""Identical query shapes in all arms. Publish advisory hints after native chunk receipts."""
from functools import wraps
import socket,time
import shape266
from shape266 import attach
from route257 import key
def install(s,root):
    from sglang.srt.memory.runtime.worker_sessions import WorkerSessions
    import trace263
    shape266.expanded=lambda phase:phase in trace263.MODES or phase=='probe_graph'
    shape266.install(s,root)
    sock=socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM);sock.setblocking(False)
    path=str(root/'progress.sock')
    def emit(self,record):
        k=key(self.transactions[record.request.session].id)
        rest=record.request.length-record.written
        try:sock.sendto(f'{k} {rest} {time.monotonic_ns()}'.encode('ascii'),path)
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
