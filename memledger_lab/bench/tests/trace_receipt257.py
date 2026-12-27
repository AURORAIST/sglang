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
def guard():
    for pid,name in [(1368244,'pid'),(1368444,'rank0.ready')]:
        assert int((service/name).read_text())==pid
        assert Path(f'/proc/{pid}/cwd').resolve()==service
    assert subprocess.check_output(['nvidia-smi','-i','4','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=8).split()==['1368444']
    with urllib.request.urlopen(url+'/memt/capabilities',timeout=5) as f: assert f.status==200
    with urllib.request.urlopen(url+'/memt/stats',timeout=5) as f: assert not json.load(f)['sessions']
    assert hashlib.sha256((plan/'plan.jsonl').read_bytes()).hexdigest()=='cf341e61b242d0db3d21309594b926db3fa1c80378bb9b3a813434c737651f05'
    assert (service/'short/plan.jsonl').read_bytes()==(plan/'plan.jsonl').read_bytes()
    assert not out.exists()
    assert log.stat().st_size<10000000

def main():
    guard()
    sys.path.insert(0,str(LAB/'bench/python'))
    sys.path.insert(0,str(LAB))
    import client
    results.mkdir(exist_ok=True)
    logstart=log.stat()
    def size():return log.stat().st_size
    checks={}; pub={}; starts={}; hooks=Counter(); fields=Counter(); seen={}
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
    sys.argv=[str(LAB/'pipeline.py'),'run','--url',url,'--trace',str(ROOT.parent/'dataset/mixed_trace_15k'),
              '--plan',str(plan),'--out',str(out),'--label','short']
    try:
        try:runpy.run_path(sys.argv[0],run_name='__main__')
        except SystemExit as ex:
            if ex.code not in (None,0):raise
    finally:
        client.Session.payload,client.check_result,client.Session.control=payload,check,control
    time.sleep(2)
    assert log.stat().st_ino==logstart.st_ino and 0<=size()-logstart.st_size<2000000
    found=defaultdict(list)
    with log.open('rb') as f:
        f.seek(logstart.st_size)
        for line in f:
            if b'but the state was deleted' not in line:continue
            m=re.search(rb"rid='([^']+)'",line)
            if m:found[m[1].decode()].append(f.tell())
    phases=Counter()
    for rid,(tx,start) in starts.items():
        if rid not in checks or tx not in pub:phases['incomplete']+=1; continue
        ack=checks[rid];before,after=pub[tx]
        assert start<=ack<=before<=after
        if len(found[rid])!=1:phases['missing_or_duplicate']+=1;continue
        n=found[rid][0]
        phases['preexisting' if n<=start else 'by_ack' if n<=ack else 'by_publish_start' if n<=before else 'by_publish_return' if n<=after else 'later']+=1
    data=dict(sent=len(starts),validated=len(checks),published=len(pub),warnings=sum(map(len,found.values())),
              unrelated=len(set(found)-set(starts)),phases=phases,hooks=hooks,meta_keys=sorted(fields))
    with (results/'receipt.json').open('x') as f:json.dump(data,f,indent=2)
    print('AUDIT',json.dumps(data))
if __name__=='__main__':main()
