"""Bounded drain at a query boundary. TP1 only, FIFO, no early dispatch."""
from time import monotonic_ns
import json,select

class Target259:
    json = json
    monotonic_ns = monotonic_ns
    select = select

    @staticmethod
    def match(items,pending,prefix):
        for item in items:
            rid=getattr(item,'rid',None)
            if not isinstance(rid,str) or not rid.startswith(prefix):continue
            try:e=Target259.json.loads(rid[len(prefix):])
            except (TypeError,ValueError):continue
            if not isinstance(e,dict) or e.get('action')!='fence':continue
            i=e.get('request_id')
            if isinstance(i,str) and i in pending and e.get('outcome')=='completed':
                pending.discard(i)


    @staticmethod
    def drain(receiver,sock,first,targets,prefix,deadline,clock=monotonic_ns,limit=12):
        queue=list(first)
        left=set(targets)
        Target259.match(first,left,prefix)
        n=0
        while left and n<limit and len(queue)<128:
            delta=deadline-clock()
            if delta<=0:break
            # ZMQ poll takes integer milliseconds. Keep submillisecond residuals bounded.
            if not sock.poll(max(1,delta//1000000),1):break
            if clock()>deadline:break
            more=receiver()
            n+=1
            if not more:break
            queue.extend(more)
            Target259.match(more,left,prefix)
        return queue,left,n

