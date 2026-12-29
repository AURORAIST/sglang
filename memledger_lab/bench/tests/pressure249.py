"""Read-only cross-check of observed blockers with live occupancy."""
import csv,os,gzip,collections
from pathlib import Path
class Pressure249:
    @staticmethod
    def main():
        root=Path(os.environ['V'])
        lost=list(csv.DictReader((root/'lost.csv').open()))
        out=[]
        for scene in ['day','skew','return']:
            for arm in ['control','joint']:
                p=root/arm/scene
                events={r['id']:r for r in csv.DictReader(p.with_suffix('.events').open())}
                waits=collections.defaultdict(collections.Counter)
                previous=None
                with gzip.open(p.with_suffix('.steps.gz'),'rt') as f:
                    for row in csv.DictReader(f):
                        if previous:
                            dt=float(row['time'])-float(previous['time'])
                            live=previous['live'].split()
                            assert len(live)<=3 and dt>=0
                            for rid in previous['blocked'].split():
                                req=events[rid]
                                kv=sum(((int(events[x]['n'])+64+15)//16)*16 for x in live)
                                kv+=((int(req['n'])+(0 if int(req['commit']) else 64)+15)//16)*16
                                reason=('mamba' if len(live)==3 else 'other')+('+kv' if kv>65536 else '')
                                waits[rid][reason]+=dt
                        previous=row
                assert not previous['blocked']
                for rid,e in events.items():
                    assert abs(sum(waits[rid].values())-float(e['capacity']))<1e-7
                for r in lost:
                    if r['scene']!=scene:continue
                    w=waits[r['id']]
                    out.append(dict(scene=scene,arm=arm,id=r['id'],full_mamba_only_vs_kv_ms=round(1000*w['mamba'],6),
                        full_mamba_and_kv_ms=round(1000*w['mamba+kv'],6),
                        other_ms=round(1000*(w['other']+w['other+kv']),6)))
                print(scene,arm,collections.Counter(k for w in waits.values() for k in w if w[k]>0))
        with (root/'pressure.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=out[0]);writer.writeheader();writer.writerows(out)
        for key in list(out[0])[3:]:
            print(key,round(sum(x[key]*(1 if x['arm']=='joint' else -1) for x in out),4))


Pressure249.main()
