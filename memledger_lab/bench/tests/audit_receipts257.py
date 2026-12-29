"""Bounded consistency and excess audit for section 257."""
from pathlib import Path
from collections import Counter
import csv,json,hashlib
from excess257 import Excess257
audit = Excess257.audit
metrics = Excess257.metrics
ROOT=Path(__file__).resolve().parents[3]
base=ROOT/'memledger_lab/results'
dirs={'baseline':base/'pause256/observe86/short','repeat':base/'receipt257/repeat','merged':base/'receipt257/merged'}
KEY=('tenant','session_key','turn','op')
FIELDS=('input_tokens','output_tokens','cached_tokens','coalesced','finish','ok','prefills','published_version')
class AuditReceipts257:
    Excess257 = Excess257
    Counter = Counter
    FIELDS = FIELDS
    KEY = KEY
    Path = Path
    ROOT = ROOT
    audit = audit
    base = base
    csv = csv
    dirs = dirs
    hashlib = hashlib
    json = json
    metrics = metrics

    @staticmethod
    def rows(p):
        return [AuditReceipts257.json.loads(x) for x in (p/'events.jsonl').read_text().splitlines()]

    @staticmethod
    def idx(xs):
        z={(tuple(x.get(k) for k in AuditReceipts257.KEY)):x for x in xs}
        assert len(z)==len(xs)
        return z

    @staticmethod
    def main():
        allrows={k:AuditReceipts257.rows(p) for k,p in AuditReceipts257.dirs.items()}
        ix={k:AuditReceipts257.idx(v) for k,v in allrows.items()}
        basekeys=set(ix['baseline'])
        assert all(set(z)==basekeys for z in ix.values())
        diffs=AuditReceipts257.Counter()
        for key in sorted(basekeys):
            b=ix['baseline'][key]
            for label in ('repeat','merged'):
                x=ix[label][key]
                for field in AuditReceipts257.FIELDS:
                    if b.get(field)!=x.get(field):diffs[(label,field)]+=1
        for label,xs in allrows.items():
            assert all(r['ok'] for r in xs)
        receipt=AuditReceipts257.json.loads((AuditReceipts257.base/'receipt257/merged.json').read_text())
        assert receipt['merged_exact']==receipt['warnings']==receipt['published']==64
        assert receipt['unknown_warnings']==0
        summary=[AuditReceipts257.metrics(allrows[k],k) for k in ('baseline','repeat','merged')]
        excess=[AuditReceipts257.audit(allrows[k],k,t) for k in ('baseline','repeat','merged') for t in (55,120,250,350)]
        out=AuditReceipts257.base/'receipt257';out.mkdir(exist_ok=True)
        with (out/'consistency.json').open('x') as f:
            AuditReceipts257.json.dump({'rows':len(basekeys),'all_ok':True,'field_differences':{'%s/%s'%k:v for k,v in diffs.items()},
                       'internal_merge':{k:receipt[k] for k in ('sent','validated','published','warnings','merged_exact','unknown_warnings')},
                       'summary':summary},f,indent=2)
        for name,data in [('metrics.csv',summary),('excess.csv',excess)]:
            with (out/name).open('x',newline='') as f:
                w=AuditReceipts257.csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
        print(AuditReceipts257.json.dumps({'rows':len(basekeys),'diffs':{'%s/%s'%k:v for k,v in diffs.items()},'summary':summary},separators=(',',':')))

if __name__=='__main__':AuditReceipts257.main()
