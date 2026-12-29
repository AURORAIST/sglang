"""One bounded same-service run. Observe only, no retries or mutating service hooks."""
from pathlib import Path
from collections import Counter,defaultdict
import subprocess,sys,json,os,hashlib,urllib.request,time,re,runpy
ROOT=Path(__file__).resolve().parents[3]
LAB=ROOT/'memledger_lab'
service=LAB/'results/pause256/observe86'
plan=service.parent/'plan'
results=LAB/'results/receipt257'
out=results/'repeat'
log=service/'server.log'
url='http://127.0.0.1:31599'
class TraceReceipt257:
    Counter = Counter
    LAB = LAB
    Path = Path
    ROOT = ROOT
    defaultdict = defaultdict
    hashlib = hashlib
    json = json
    log = log
    os = os
    out = out
    plan = plan
    re = re
    results = results
    runpy = runpy
    service = service
    subprocess = subprocess
    sys = sys
    time = time
    url = url
    urllib = urllib

    @staticmethod
    def guard():
        for pid,name in [(1368244,'pid'),(1368444,'rank0.ready')]:
            assert int((TraceReceipt257.service/name).read_text())==pid
            assert TraceReceipt257.Path(f'/proc/{pid}/cwd').resolve()==TraceReceipt257.service
        assert TraceReceipt257.subprocess.check_output(['nvidia-smi','-i','4','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=8).split()==['1368444']
        with TraceReceipt257.urllib.request.urlopen(TraceReceipt257.url+'/memt/capabilities',timeout=5) as f: assert f.status==200
        with TraceReceipt257.urllib.request.urlopen(TraceReceipt257.url+'/memt/stats',timeout=5) as f: assert not TraceReceipt257.json.load(f)['sessions']
        assert TraceReceipt257.hashlib.sha256((TraceReceipt257.plan/'plan.jsonl').read_bytes()).hexdigest()=='cf341e61b242d0db3d21309594b926db3fa1c80378bb9b3a813434c737651f05'
        assert (TraceReceipt257.service/'short/plan.jsonl').read_bytes()==(TraceReceipt257.plan/'plan.jsonl').read_bytes()
        assert not TraceReceipt257.out.exists()
        assert TraceReceipt257.log.stat().st_size<10000000


    @staticmethod
    def main():
        TraceReceipt257.guard()
        TraceReceipt257.sys.path.insert(0,str(TraceReceipt257.LAB/'bench/python'))
        TraceReceipt257.sys.path.insert(0,str(TraceReceipt257.LAB))
        from client import Client as client
        TraceReceipt257.results.mkdir(exist_ok=True)
        logstart=TraceReceipt257.log.stat()
        def size():return TraceReceipt257.log.stat().st_size
        checks={}; pub={}; starts={}; hooks=TraceReceipt257.Counter(); fields=TraceReceipt257.Counter(); seen={}
        payload,check,control=client.Session.payload,client.check_result,client.Session.control
        def capture(self,*a,**kw):
            p=payload(self,*a,**kw)
            tx=p.get('memt_transaction')
            if tx: starts[p['rid']]=(tx,size())
            return p
        def receive(result,rid,*args,**kw):
            meta=check(result,rid,*args,**kw)
            if rid in starts:
                checks[rid]=size()
                hooks['commit_checked']+=1
            elif '|query|' in rid:
                m=result.get('meta_info',{})
                if m.get('finish_reason') is not None:
                    fields.update(m.keys())
                    hooks['terminal_frames']+=1
                    if not kw.get('terminal',True):
                        hooks['terminal_with_new']+=int(len(result['output_ids'])>seen.get(rid,0))
                        hooks['observed_final_frame']+=1
                if not kw.get('terminal',True):seen[rid]=len(result['output_ids'])
            return meta
        async def ctl(self,action,**kw):
            tx=kw.get('transaction')
            before=size() if action=='publish' else None
            result=await control(self,action,**kw)
            if action=='publish': pub[tx]=(before,size())
            if action in ('recover','abort'):hooks[action]+=1
            return result
        client.Session.payload,client.check_result,client.Session.control=capture,receive,ctl
        TraceReceipt257.sys.argv=[str(TraceReceipt257.LAB/'pipeline.py'),'run','--url',TraceReceipt257.url,'--trace',str(TraceReceipt257.ROOT.parent/'dataset/mixed_trace_15k'),
                  '--plan',str(TraceReceipt257.plan),'--out',str(TraceReceipt257.out),'--label','short']
        try:
            try:TraceReceipt257.runpy.run_path(TraceReceipt257.sys.argv[0],run_name='__main__')
            except SystemExit as ex:
                if ex.code not in (None,0):raise
        finally:
            client.Session.payload,client.check_result,client.Session.control=payload,check,control
        TraceReceipt257.time.sleep(2)
        assert TraceReceipt257.log.stat().st_ino==logstart.st_ino and 0<=size()-logstart.st_size<2000000
        found=TraceReceipt257.defaultdict(list)
        with TraceReceipt257.log.open('rb') as f:
            f.seek(logstart.st_size)
            for line in f:
                if b'but the state was deleted' not in line:continue
                m=TraceReceipt257.re.search(rb"rid='([^']+)'",line)
                if m:found[m[1].decode()].append(f.tell())
        phases=TraceReceipt257.Counter()
        for rid,(tx,start) in starts.items():
            if rid not in checks or tx not in pub:phases['incomplete']+=1; continue
            ack=checks[rid];before,after=pub[tx]
            assert start<=ack<=before<=after
            if len(found[rid])!=1:phases['missing_or_duplicate']+=1;continue
            n=found[rid][0]
            phases['preexisting' if n<=start else 'by_ack' if n<=ack else 'by_publish_start' if n<=before else 'by_publish_return' if n<=after else 'later']+=1
        data=dict(sent=len(starts),validated=len(checks),published=len(pub),warnings=sum(map(len,found.values())),
                  unrelated=len(set(found)-set(starts)),phases=phases,hooks=hooks,meta_keys=sorted(fields))
        with (TraceReceipt257.results/'receipt.json').open('x') as f:TraceReceipt257.json.dump(data,f,indent=2)
        print('AUDIT',TraceReceipt257.json.dumps(data))

if __name__=='__main__':TraceReceipt257.main()
