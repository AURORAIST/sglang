"""CPU observation only. Separate slot occupancy, placement quotes and transfers."""
from joint248 import Joint248
Joint = Joint248.Joint
base = Joint248.base
Path = Joint248.Path
os = Joint248.os
csv = Joint248.csv
from collections import Counter,defaultdict
from closed230 import Closed230
size = Closed230.size

fields='queue resident cold new blocked blocked_resident blocked_cold blocked_new blocked_mem_full blocked_host_full blocked_replica blocked_victim_available blocked_write_quote blocked_live_full blocked_kv_short blocked_mem_denied reason_mamba'.split()
class Mem250:
    Closed230 = Closed230
    Joint248 = Joint248
    Counter = Counter
    Joint = Joint
    Path = Path
    base = base
    csv = csv
    defaultdict = defaultdict
    fields = fields
    os = os
    size = size

    class Observe:
        def __init__(self,*args):
            super().__init__(*args)
            self.periods=Mem250.defaultdict(Mem250.Counter)
            self.pending_view=[]
            self.starts={}
            self.totals=Mem250.Counter()

        def quote(self,p,now,queue,live,gpu,host,replica,freq,last):
            self.flush_view(now)
            super().quote(p,now,queue,live,gpu,host,replica,freq,last)
            self.qmap=p.quotes
            self.locs=gpu,host,replica
            self.active=tuple((r.rid,64-len(r.output_ids)) for r in live)
            self.kv_active=sum(self.held.values())
            self.kv_used=self.check()[1]

        def flush_view(self,now):
            for rid,stamp,attrs in self.pending_view:
                dt=now-stamp
                assert dt>=0
                row=self.periods[rid]
                for name in attrs:row[name]+=dt
            self.pending_view.clear()

        def account(self,queue,batch,clock):
            super().account(queue,batch,clock)
            if not queue:return
            gpu,host,replica=self.locs
            for r in queue:
                if batch and batch[0] is r:continue
                rid=r.rid
                q=self.qmap.get(rid,{})
                why=self.reasons.get(rid,'')
                loc='resident' if r.sid in gpu else 'cold' if r.sid in host else 'new'
                tags=['queue',loc]
                if why:
                    tags.extend(['blocked','blocked_'+loc])
                    if len(gpu)==4:tags.append('blocked_mem_full')
                    if len(host)+len(replica)>=self.limits.host:tags.append('blocked_host_full')
                    if r.sid in replica:tags.append('blocked_replica')
                    if q.get('victim') is not None:tags.append('blocked_victim_available')
                    if q.get('write'):tags.append('blocked_write_quote')
                    if len(self.active)>=self.limits.mamba:tags.append('blocked_live_full')
                    if self.kv_active+Mem250.size(r)>self.limits.kv:tags.append('blocked_kv_short')
                    if {'mem','host','scratch'}.intersection(why.split('+')):tags.append('blocked_mem_denied')
                    tags.append('reason_'+why)
                self.pending_view.append((rid,self.now,tags))
                if rid in self.track:
                    self.timeline.writerow([self.arm_name,self.scene,rid,self.now,why or 'pass',loc,
                        len(gpu),len(host),len(replica),int(r.sid in replica),q.get('victim',''),
                        int(q.get('write',False)),len(self.active),len(self.idle_state),self.kv_used,
                        min((n for _,n in self.active),default=0),batch[0].rid if batch else 'decode'])

        def reserve(self,r,q,gpu,host,replica):
            sid=r.sid
            v=q.get('victim')
            restore=sid in host
            write=v is not None and replica.get(v)!=gpu[v]
            assert write==bool(q.get('write',False))
            assert not restore or host[sid]==r.version
            assert sid not in gpu or gpu[sid]==r.version
            self.starts[r.rid]=(int(restore),int(write),int(v is not None and not write),
                                len(gpu),len(host),len(replica),int(sid in gpu))
            super().reserve(r,q,gpu,host,replica)

        def finish(self,now,replica):
            self.flush_view(now)
            super().finish(now,replica)
            assert len(self.starts)==5000
            for rid,info in self.starts.items():
                row=self.periods[rid]
                assert abs(row['blocked']-sum(self.wait[rid].values()))<1e-7
                assert abs(row['queue']-sum(row[x] for x in ['resident','cold','new']))<1e-7
                self.out.writerow([self.arm_name,self.scene,rid,*info,
                                   *(round(row[k]*1000,6) for k in Mem250.fields)])
            print('REASONS',self.arm_name,self.scene,sorted({k for x in self.periods.values() for k in x if k.startswith('reason_')}),flush=True)


if __name__=='__main__':
    root=Path(os.environ['V'])
    old=root.parent/'vdq249'
    losses=list(csv.DictReader((old/'lost.csv').open()))
    with (root/'all.csv').open('x') as f,(root/'timeline.csv').open('x') as g,open(os.devnull,'w') as null:
        Observe.out=csv.writer(f)
        Observe.out.writerow('arm scene id restore write reuse_replica mem_slots cold_slots replicas resident_at_start'.split()+[k+'_ms' for k in fields])
        Observe.timeline=csv.writer(g)
        Observe.timeline.writerow('arm scene id time reason location mem_slots cold_slots replicas own_replica victim write_quote mamba_active mamba_idle kv_used next_completion_steps selected'.split())
        Joint.writer=Joint.detail=Joint.receipts=csv.writer(null)
        for arm,model in [('control',base.Retained),('joint',Joint)]:
            class Audit(Observe,model):pass
            base.Retained=Audit
            Audit.arm_name=arm
            for sc in ('day','return','skew'):
                Audit.scene=sc
                Audit.track={x['id'] for x in losses if x['scene']==sc}
                base.run(root,Path(os.environ['PLAN'])/sc,arm)
                for suffix in ['.csv','.events','.actions']:
                    path=Path(arm)/(sc+suffix)
                    assert (root/path).read_bytes()==(old/path).read_bytes(),path
                print('MATCH',arm,sc,flush=True)

