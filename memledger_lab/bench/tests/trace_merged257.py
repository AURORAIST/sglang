"""One bounded same-service run. Observe only, no retries or mutating service hooks."""
from pathlib import Path
from collections import Counter,defaultdict
import subprocess,sys,json,os,hashlib,urllib.request,time,re,runpy
ROOT=Path(__file__).resolve().parents[3]
LAB=ROOT/'memledger_lab'
service=LAB/'results/pause256/observe86'
plan=service.parent/'plan'
results=LAB/'results/receipt257'
out=results/'merged'
log=service/'server.log'
url='http://127.0.0.1:31599'
class TraceMerged257:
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
            assert int((TraceMerged257.service/name).read_text())==pid
            assert TraceMerged257.Path(f'/proc/{pid}/cwd').resolve()==TraceMerged257.service
        assert TraceMerged257.subprocess.check_output(['nvidia-smi','-i','4','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=8).split()==['1368444']
        with TraceMerged257.urllib.request.urlopen(TraceMerged257.url+'/memt/capabilities',timeout=5) as f: assert f.status==200
        with TraceMerged257.urllib.request.urlopen(TraceMerged257.url+'/memt/stats',timeout=5) as f: assert not TraceMerged257.json.load(f)['sessions']
        assert TraceMerged257.hashlib.sha256((TraceMerged257.plan/'plan.jsonl').read_bytes()).hexdigest()=='cf341e61b242d0db3d21309594b926db3fa1c80378bb9b3a813434c737651f05'
        assert (TraceMerged257.service/'short/plan.jsonl').read_bytes()==(TraceMerged257.plan/'plan.jsonl').read_bytes()
        assert not TraceMerged257.out.exists()
        assert TraceMerged257.log.stat().st_size<10000000


    @staticmethod
    def main():
        TraceMerged257.guard()
        TraceMerged257.sys.path.insert(0,str(TraceMerged257.LAB/'bench/python'))
        TraceMerged257.sys.path.insert(0,str(TraceMerged257.LAB))
        from client import Client as client
        TraceMerged257.results.mkdir(exist_ok=True)
        logstart=TraceMerged257.log.stat()
        def size():return TraceMerged257.log.stat().st_size
        checks={}; pub={}; starts={}; hooks=TraceMerged257.Counter(); fields=TraceMerged257.Counter(); seen={}; merged={}; lengths=TraceMerged257.Counter(); terminal={}; elapsed=[]
        payload,check,control=client.Session.payload,client.check_result,client.Session.control
        def capture(self,*a,**kw):
            p=payload(self,*a,**kw)
            tx=p.get('memt_transaction')
            if tx:
                starts[p['rid']]=(tx,size())
                lengths[tx]+=len(p['input_ids'])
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
                if not kw.get('terminal',True):
                    seen[rid]=len(result['output_ids'])
                    if m.get('finish_reason') is not None:terminal[rid]=(client.ms(),m.get('e2e_latency'))
            return meta
        original_stream=client.read_stream
        async def timed(response,rid,start):
            result,metrics=await original_stream(response,rid,start)
            if rid in terminal and terminal[rid][1] is not None and metrics['gaps_ms']:
                now,e2e=terminal[rid]
                elapsed.append((metrics['gaps_ms'][-1],now-start,1000*e2e))
            return result,metrics
        async def ctl(self,action,**kw):
            tx=kw.get('transaction')
            before=size() if action=='publish' else None
            result=await control(self,action,**kw)
            if action=='publish':
                pub[tx]=(before,size())
                nonce=TraceMerged257.hashlib.sha256(f"{self.id}\x00{tx}\x00commit-merge".encode()).hexdigest()[:32]
                merged[tx]=f"memt|{self.id}|commit:{lengths[tx]}|{nonce}"
            if action in ('recover','abort'):hooks[action]+=1
            return result
        client.Session.payload,client.check_result,client.Session.control=capture,receive,ctl
        client.read_stream=timed
        TraceMerged257.sys.argv=[str(TraceMerged257.LAB/'pipeline.py'),'run','--url',TraceMerged257.url,'--trace',str(TraceMerged257.ROOT.parent/'dataset/mixed_trace_15k'),
                  '--plan',str(TraceMerged257.plan),'--out',str(TraceMerged257.out),'--label','short']
        try:
            try:TraceMerged257.runpy.run_path(TraceMerged257.sys.argv[0],run_name='__main__')
            except SystemExit as ex:
                if ex.code not in (None,0):raise
        finally:
            client.Session.payload,client.check_result,client.Session.control=payload,check,control
            client.read_stream=original_stream
        TraceMerged257.time.sleep(2)
        assert TraceMerged257.log.stat().st_ino==logstart.st_ino and 0<=size()-logstart.st_size<2000000
        found=TraceMerged257.defaultdict(list)
        with TraceMerged257.log.open('rb') as f:
            f.seek(logstart.st_size)
            for line in f:
                if b'but the state was deleted' not in line:continue
                m=TraceMerged257.re.search(rb"rid='([^']+)'",line)
                if m:found[m[1].decode()].append(f.tell())
        phases=TraceMerged257.Counter()
        for rid,(tx,start) in starts.items():
            if rid not in checks or tx not in pub:phases['incomplete']+=1; continue
            ack=checks[rid];before,after=pub[tx]
            assert start<=ack<=before<=after
            if len(found[rid])!=1:phases['missing_or_duplicate']+=1;continue
            n=found[rid][0]
            phases['preexisting' if n<=start else 'by_ack' if n<=ack else 'by_publish_start' if n<=before else 'by_publish_return' if n<=after else 'later']+=1
        data=dict(sent=len(starts),validated=len(checks),published=len(pub),warnings=sum(map(len,found.values())),
                  unrelated=len(set(found)-set(starts)),phases=phases,hooks=hooks,meta_keys=sorted(fields))
        grouped=TraceMerged257.Counter()
        for tx,rid in merged.items():
            before,after=pub[tx]
            if len(found[rid])!=1:grouped['missing_or_duplicate']+=1;continue
            n=found[rid][0]
            grouped['early' if n<=before else 'during_publish' if n<=after else 'after_publish']+=1
        data.update(merged_exact=sum(len(found[x])==1 for x in merged.values()),
                    unknown_warnings=len({k for k,v in found.items() if v}-set(merged.values())-set(starts)),
                    merged_phases=grouped)
        from statistics import median
        def describe(a):
            return dict(n=len(a),min=round(min(a),3),median=round(median(a),3),max=round(max(a),3)) if a else dict(n=0)
        data['terminal_gap_ms']=describe([x for x,y,z in elapsed])
        data['client_minus_server_ms']=describe([y-z for x,y,z in elapsed])
        data['over120_residual_ms']=describe([y-z for x,y,z in elapsed if x>120])
        data['over120_tail_after_bound_ms']=describe([max(0,x-max(0,y-z)) for x,y,z in elapsed if x>120])
        with (TraceMerged257.results/'merged.json').open('x') as f:TraceMerged257.json.dump(data,f,indent=2)
        print('AUDIT',TraceMerged257.json.dumps(data))

if __name__=='__main__':TraceMerged257.main()
