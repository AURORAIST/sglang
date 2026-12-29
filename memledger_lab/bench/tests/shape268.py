"""Notify only after the native transaction has been promoted and removed."""
import socket,time
from functools import wraps
from route257 import Route257
key = Route257.key
from shape266 import Shape266 as shape266
from shape266 import Shape266
attach = Shape266.attach
class Shape268:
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
        Shape268.shape266.expanded=lambda phase:phase in trace263.MODES or phase=='probe_graph'
        Shape268.shape266.install(s,root)
        sock=Shape268.socket.socket(Shape268.socket.AF_UNIX,Shape268.socket.SOCK_DGRAM);sock.setblocking(False)
        path=str(root/'notice.sock');old=WorkerSessions.publish
        @wraps(old)
        def publish(self,session,transaction):
            res=old(self,session,transaction)
            ts=Shape268.time.monotonic_ns()
            if session not in self.transactions and len(self.transactions)<2:
                try:sock.sendto(f'{Shape268.key(transaction)} {ts} {len(self.transactions)}'.encode('ascii'),path)
                except OSError:pass
            return res
        WorkerSessions.publish=publish

