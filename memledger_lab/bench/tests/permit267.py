"""Trial-only sender gate. Hints never change the server's slots, versions or ownership."""
import asyncio,os,socket,time
from functools import wraps
K=4*128
CLOCK=time.monotonic_ns

class Permit267:
    CLOCK = CLOCK
    K = K
    asyncio = asyncio
    os = os
    socket = socket
    time = time
    wraps = wraps

    @staticmethod
    def decision(active):
        if len(active)>=2:return 'capacity'
        if active and next(iter(active.values()))>Permit267.K:return 'early'
        return 'allow'


    class Gate:
        def __init__(self,enabled,age=1.0):
            self.enabled=enabled;self.age=age
            self.live={};self.rows={};self.order=[];self.failed=False
            self.changed=Permit267.asyncio.Event();self.hints=[];self.bad=0
        def signal(self):
            self.changed.set();self.changed=Permit267.asyncio.Event()
        def advance(self,k,n,ts):
            self.hints.append((k,n,ts,Permit267.CLOCK()))
            if k not in self.live:return
            if type(n)!=int or n<0 or n>self.live[k]:
                self.failed=True;self.bad+=1;self.signal()
                return
            self.live[k]=n;self.signal()
        def done(self,k,confirmed=True):
            if k in self.live:
                del self.live[k];self.rows[k]['done']=Permit267.CLOCK()
            if not confirmed:self.failed=True
            self.signal()
        async def enter(self,k,n):
            if k in self.rows:raise RuntimeError('duplicate intent')
            start=Permit267.CLOCK()
            row=self.rows[k]=dict(intent=start,tokens=n,order=len(self.rows),steps=[])
            self.order.append(k)
            try:
                while True:
                    elapsed=(Permit267.CLOCK()-start)/1e9
                    why=Permit267.decision(self.live) if self.order[0]==k else 'fifo'
                    if not self.enabled:how='reference'
                    elif self.failed:how='degraded'
                    elif why=='allow':how='ready'
                    elif elapsed>=self.age:how='native_timeout'
                    else:
                        if not row['steps'] or why!=row['steps'][-1][0]:
                            row['steps'].append((why,Permit267.CLOCK(),list(self.live.items())))
                        change=self.changed
                        try:await Permit267.asyncio.wait_for(change.wait(),timeout=max(0,self.age-elapsed))
                        except Permit267.asyncio.TimeoutError:pass
                        continue
                    row.update(cause=how,sent=Permit267.CLOCK(),ahead=list(self.live.items()))
                    self.live[k]=n
                    return
            finally:
                self.order.remove(k);self.signal()

    @staticmethod
    def listen(g,root):
        path=str(root/'progress.sock')
        sock=Permit267.socket.socket(Permit267.socket.AF_UNIX,Permit267.socket.SOCK_DGRAM)
        sock.setblocking(False);sock.bind(path);Permit267.os.chmod(path,0o600)
        def ondata():
            while True:
                try:raw=sock.recv(160)
                except BlockingIOError:return
                try:
                    k,v,t=raw.decode('ascii').split()
                    g.advance(k,int(v),int(t))
                except (ValueError,UnicodeError):
                    g.failed=True;g.bad+=1;g.signal()
        Permit267.asyncio.get_running_loop().add_reader(sock.fileno(),ondata)
        return sock


    @staticmethod
    def mount(client,g,root,key):
        begin0=client.Session.control
        commit0=client.Session.commit
        live={};holder=[]
        @wraps(commit0)
        async def commit(self,segments,**kw):
            assert self.id not in live and isinstance(segments,(tuple,list))
            if not holder:holder.append(Permit267.listen(g,root))
            scope=live[self.id]=[sum(len(t) for t in segments),None]
            ok=False
            try:
                ans=await commit0(self,segments,**kw)
                ok=(scope[1]==key(ans['transaction']) and ans['status'] in ('published','aborted'))
                return ans
            finally:
                if scope[1] is not None:g.done(scope[1],ok)
                del live[self.id]
        @wraps(begin0)
        async def control(self,action,**kw):
            if action=='begin':
                s=live[self.id];assert s[1] is None and s[0]>0
                s[1]=key(kw['transaction']);await g.enter(s[1],s[0])
            return await begin0(self,action,**kw)
        client.Session.control=control;client.Session.commit=commit
        def close():
            if holder:
                holder[0].close()
                (root/'progress.sock').unlink(missing_ok=True)
        return close

