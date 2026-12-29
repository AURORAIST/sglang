"""Offline stress of issued extends. No hypothetical choice feeds back into the schedule."""
from pathlib import Path
from collections import Counter
import json,sys,csv,gzip
from sglang.srt.memory.resource.admission import Free,Need,assess


class Pressure229:
    Counter = Counter
    Free = Free
    Need = Need
    Path = Path
    assess = assess
    csv = csv
    gzip = gzip
    json = json
    sys = sys

    @staticmethod
    def scan(path):
        rows={r['id']:r for r in Pressure229.csv.DictReader(path.with_suffix(".events").open())}
        sid=lambda rid:rid.rsplit('@',1)[0]
        pages=lambda n:-(-n//16)*16
        cold=set()
        copies=set()
        c=Pressure229.Counter()
        seen=[]
        with Pressure229.gzip.open(str(path)+".steps.gz","rt") as f:
            for step in Pressure229.csv.DictReader(f):
                if step['action']=='decode':
                    continue
                rid=step['batch']
                req=rows[rid]
                s=sid(rid)
                victim=req['victim']
                live=step['live'].split()
                resident=set(step['resident'].split())
                copies.intersection_update(resident)
                dirty=bool(victim and victim not in copies)
                restore=s in cold
                assert not (cold & resident)
                assert not victim or victim in resident and victim not in {sid(r) for r in live}
                assert (not victim or len(resident)==4) and s not in cold.intersection(resident)
                # A cold source remains allocated while the victim is written.
                c["write"]+=dirty
                c["read"]+=restore
                commit=bool(int(req['commit']))
                held=sum(pages(int(rows[r]['n'])+64) for r in live)
                need=Pressure229.Need(s not in resident,True,int(req['n'])+(0 if commit else 64),16,commit)
                peak_host=len(cold)+int(dirty)
                peak_kv=held+pages(need.kv_tokens)
                seen.append((len(live)+1,peak_kv,peak_host))
                for tag,mb,kv,host in (("wide",4,65536,40),("stress",3,2048,8)):
                    free=Pressure229.Free(4-len(resident),max(0,mb-len(live)),max(0,kv-held),1,
                              max(0,host-len(cold)-len(copies)),min(len(copies),max(0,host-len(cold))))
                    check=Pressure229.assess(free,need,victim=victim or None,write=dirty)
                    reasons=set(check.blocked)
                    if len(cold)>host:
                        reasons.add("host")
                    if reasons:
                        c[tag+"_blocked"]+=1
                    if len(reasons)>1:
                        c[tag+"_overlap"]+=1
                    for reason in reasons:
                        c[tag+"_"+reason]+=1
                    if dirty and restore and len(cold)==host:
                        c[tag+"_scratch_only"]+=1
                if victim:
                    copies.discard(victim)
                    cold.add(victim)
                if restore:
                    cold.remove(s)
                    copies.add(s)
                if commit:
                    copies.discard(s)
        meta=Pressure229.json.loads(path.with_suffix(".json").read_text())
        assert len(seen)==5000 and not cold
        assert c['write']==meta['writes'] and c['read']==meta['reads']
        return dict(file=str(path.name),mode=path.parents[1].name,extends=len(seen),
                    peaks=list(map(max,zip(*seen))),**c)



if __name__=="__main__":
    dest=Path(sys.argv[1])
    result=[Pressure229.scan(f.with_suffix("")) for f in sorted((dest/"study").glob("*/*/*.events"))]
    assert len(result)==12
    (dest/"pressure.json").write_text(json.dumps(result,indent=2))
    for r in result:
        print(r['mode'],r['file'],r['peaks'],r.get('wide_blocked',0),r.get('stress_blocked',0))
